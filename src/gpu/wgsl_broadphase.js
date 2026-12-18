// 100% GPU Multi-Level Spatial Hash Broadphase (`src/gpu/wgsl_broadphase.js`).
// - Handles 10^5x size ratios (1 mm micro-bricks + 28 m ground slabs + 102,400 Gyroid bricks) in O(N).
// - Each body inserts into at most ONE cell at its natural power-of-4 level L in {0,1,2,3},
//   or into the compact `giant_list` if max_extent > 64 * c_0.
// - Emits canonical pairs (min(a,b), max(a,b)) with zero duplicates and GPU `no_collide` filtering.

import { sweepEndpointWgsl, WGSL_COMMON, WGSL_SPLIT_ORIGINS } from './wgsl_common.js';
import { WGSL_IDS, wgslBindings } from './wgsl_bindings.js';

export const COUNTER_BROAD_PAIRS = 0;
export const COUNTER_POLISH_PAIRS = 1;
export const COUNTER_BNB_PAIRS = 2;
export const COUNTER_CONTACTS = 3;
export const COUNTER_GIANT_BODIES = 4;
export const COUNTER_LEVEL_MASK = 5;
export const COUNTER_OVERFLOW = 6;
export const COUNTER_COLOR_CONFLICTS = 7;
export const COUNTER_BNB_SEEDS = 8;
export const COUNTER_SWEPT_PAIRS = 9;
export const COUNTER_BNB_ACT = 10;
export const INDIRECT_BNB_SEEDS_SLOT = 36;
export const INDIRECT_BNB_EMIT_SLOT = 37;
export const INDIRECT_SWEPT_SLOT = 38;
export const INDIRECT_MANIFOLD_SLOT = 39;
export const MAX_SWEPT_QUEUE = 16384; // initial swept-queue capacity; grows with demand (engine._growBuffers)
export const MAX_GIANTS_INITIAL = 1024;
// Bits of the COUNTER_OVERFLOW word, one per structure, so the engine grows only what ran out.
export const OV_PAIRS = 1;
export const OV_CONTACTS = 2;
export const OV_SWEPT = 4;
export const OV_BNB_ACT = 8;
export const OV_BNB_SEEDS = 16;
export const OV_GIANTS = 32;
// Live counters [0, 11), first failed step + 1 and its counters. The
// latter survive the next clear, including an overflow between polls.
export const FAULT_STEP = 11;
export const FAULT_COUNTERS = FAULT_STEP + 1;
export const PAIR_WS_HEADER_U32 = 24;

// The broad candidates are dead after classification. Reuse their storage
// for a range per classified pair, in polish-then-search order. Endpoints
// are still in their respective queues. No new storage or counter needed.
// A 48-byte hot row in a <= 2 GiB binding needs at most 26 address bits.
export const WGSL_MANIFOLDS = /* wgsl */ `
struct Manifold {
  a: u32, b: u32, first: u32, count: u32, dynamic: u32,
}

// One slot per classified pair, including empty searches. Small
// workgroups loop over the same range as INDIRECT_MANIFOLD_SLOT.
fn manifold_count() -> u32 {
  return min(pair_ws_ro[${COUNTER_POLISH_PAIRS}u] + pair_ws_ro[${COUNTER_BNB_PAIRS}u], params.caps0.y);
}

fn read_manifold(i: u32) -> Manifold {
  let n = pair_ws_ro[${COUNTER_POLISH_PAIRS}u];
  if (i >= n + pair_ws_ro[${COUNTER_BNB_PAIRS}u]) { return Manifold(); }
  let range = pair_ws_ro[${PAIR_WS_HEADER_U32}u + i];
  if (range == 0u) { return Manifold(); }
  let first = range & 0x03ffffffu;
  let count = (range >> 26u) & 15u;
  let polish = ${PAIR_WS_HEADER_U32}u + 2u * params.caps0.y;
  let search = polish + 3u * params.caps0.y;
  let src = select(search + 4u * (i - n), polish + 3u * i, i < n);
  return Manifold(pair_ws_ro[src], pair_ws_ro[src + 1u], first, count, range >> 30u);
}
`;

export function buildBroadphaseWgsl({
  bodyLayout, maxSwept = MAX_SWEPT_QUEUE, maxGiants = MAX_GIANTS_INITIAL, subgroups = false, polishWidth = 1, emitWidth = 1,
  groupPairs = false, splitOrigins = false,
} = {}) {
  const grouped = subgroups && groupPairs;
  return /* wgsl */ `${subgroups ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : ''}
${splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${WGSL_IDS}

// body_grid (vec4<u32>): [bi * 2] = (next_ptr, level, motion_code, 0), [bi * 2 + 1] = the cell (ix, iy, iz, 0) as
//   i32 bits (full 32-bit signed cell coordinates), [num_bodies * 2 + g] = (giant body index, 0, 0, 0), g < MAX_GIANTS.
// pair_ws (u32): counter header, then the broad pairs (a, b). indirect_args: (gx, gy, gz, count) per slot.
${wgslBindings(`U params, r body_static, r world_aabbs, r no_collide_table, s hash_head, s body_grid, s pair_ws,
  s indirect_args`, bodyLayout)}

const EMPTY_NODE: u32 = 0xffffffffu;
const MAX_GIANTS: u32 = ${maxGiants}u;

fn hash_cell(ix: i32, iy: i32, iz: i32, level: u32, mask: u32) -> u32 {
  let ux = bitcast<u32>(ix) * 73856093u;
  let uy = bitcast<u32>(iy) * 19349663u;
  let uz = bitcast<u32>(iz) * 83492791u;
  let ul = (level + 1u) * 2654435761u;
  return (ux ^ uy ^ uz ^ ul) & mask;
}

fn is_no_collide(a: u32, b: u32) -> bool {
  let n_excl_mask = no_collide_table[0].x;
  if (n_excl_mask == 0u) { return false; }
  let lo = min(a, b);
  let hi = max(a, b);
  var slot = ((lo * 2654435761u) ^ (hi * 2246822519u)) & n_excl_mask;
  for (var p = 0u; p <= n_excl_mask; p = p + 1u) {
    let entry = no_collide_table[1u + slot];
    if (entry.x == EMPTY_NODE) { return false; }
    if (entry.x == lo && entry.y == hi) { return true; }
    slot = (slot + 1u) & n_excl_mask;
  }
  return false;
}

fn aabb_overlaps(lo_a: vec3<f32>, hi_a: vec3<f32>, lo_b: vec3<f32>, hi_b: vec3<f32>) -> bool {
  return all(hi_a >= lo_b) && all(lo_a <= hi_b);
}

fn write_pair(idx: u32, a: u32, b: u32) {
  if (idx >= params.caps0.y) {
    atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_PAIRS}u);
    return;
  }
  let base = ${PAIR_WS_HEADER_U32}u + idx * 2u;
  atomicStore(&pair_ws[base + 0u], a);
  atomicStore(&pair_ws[base + 1u], b);
}

${grouped ? `// Each invocation queries one body in Morton order. Keep the first
// few partners together through culling, polish and CSR construction.
// Extra partners take the ordinary per-pair reservation immediately.
var<private> neighbors: vec4u;
var<private> collected: u32;
fn flush_pairs(bi: u32) {
  let offset = subgroupExclusiveAdd(collected);
  let count = subgroupAdd(collected);
  var base = 0u;
  if (subgroupElect() && count > 0u) {
    base = atomicAdd(&pair_ws[${COUNTER_BROAD_PAIRS}u], count);
  }
  let start = subgroupBroadcastFirst(base) + offset;
  for (var j = 0u; j < collected; j++) {
    let bj = neighbors[j];
    write_pair(start + j, min(bi, bj), max(bi, bj));
  }
}
` : ''}
${splitOrigins ? sweepEndpointWgsl(true) : ''}
fn emit_broad_pair(bi: u32, bj: u32) {
  let a = min(bi, bj);
  let b = max(bi, bj);
  if (is_no_collide(a, b)) { return; }${splitOrigins ? `
  // The hash bounds include world-space rounding allowance. Retest
  // both sweeps relative to the same home used by narrowphase.
  let origin = world_aabbs[2u * params.counts0.x + 3u * a].xyz;
  if (!aabb_overlaps(sweep_endpoint(a, 0u, origin), sweep_endpoint(a, 1u, origin),
                     sweep_endpoint(b, 0u, origin), sweep_endpoint(b, 1u, origin))) { return; }` : ''}
${grouped ? `  if (collected < 4u) {
    neighbors[collected] = bj;
    collected++;
    return;
  }
` : ''}  write_pair(atomicAdd(&pair_ws[${COUNTER_BROAD_PAIRS}u], 1u), a, b);
}

@compute @workgroup_size(256)
fn clear_broadphase(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = (wg.wid.x + wg.wid.y * 32768u) * 256u + lid.x;
  if (tid < ${FAULT_STEP}u) {
    atomicStore(&pair_ws[tid], 0u);
  }
  let hash_size = params.caps0.x + 1u;
  if (tid < hash_size) {
    atomicStore(&hash_head[tid], EMPTY_NODE);
  }
}

@compute @workgroup_size(64)
fn insert_spatial_hash(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  let num_bodies = params.counts0.x;
  if (bi >= num_bodies) { return; }

  let lo = world_aabbs[bi * 2u + 0u].xyz;
  let hi = world_aabbs[bi * 2u + 1u].xyz;
  let ext = hi - lo;
  let max_ext = max(ext.x, max(ext.y, ext.z));
  let c0 = params.broadphase0.x;
  let motion_code = (body_props(bi).info.y >> 16u) & 0xffu;

  var level = 4u;
  var cell_w = c0;
  if (max_ext <= c0) {
    level = 0u; cell_w = c0;
  } else if (max_ext <= 4.0 * c0) {
    level = 1u; cell_w = 4.0 * c0;
  } else if (max_ext <= 16.0 * c0) {
    level = 2u; cell_w = 16.0 * c0;
  } else if (max_ext <= 64.0 * c0) {
    level = 3u; cell_w = 64.0 * c0;
  }

  if (level == 4u) {
    // Giant body (e.g. 28m ground slab, 20m car track, large bin walls)
    let g_idx = atomicAdd(&pair_ws[${COUNTER_GIANT_BODIES}u], 1u);
    if (g_idx < MAX_GIANTS) {
      body_grid[num_bodies * 2u + g_idx] = vec4<u32>(bi, motion_code, 0u, 0u);
    } else {
      atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_GIANTS}u);
    }
    body_grid[bi * 2u + 0u] = vec4<u32>(EMPTY_NODE, 4u, motion_code, 0u);
    body_grid[bi * 2u + 1u] = vec4<u32>(0u);
    return;
  }

  let center = 0.5 * (lo + hi);
  let inv_w = 1.0 / cell_w;
  let ijk = vec3<i32>(floor(center * inv_w));
  let slot = hash_cell(ijk.x, ijk.y, ijk.z, level, params.caps0.x);
  let prev_head = atomicExchange(&hash_head[slot], bi);

  body_grid[bi * 2u + 0u] = vec4<u32>(prev_head, level, motion_code, 0u);
  body_grid[bi * 2u + 1u] = bitcast<vec4<u32>>(vec4<i32>(ijk, 0));
${subgroups ? `  let levels = subgroupOr(1u << level);
  if (subgroupElect()) { atomicOr(&pair_ws[${COUNTER_LEVEL_MASK}u], levels); }` :
  `  atomicOr(&pair_ws[${COUNTER_LEVEL_MASK}u], 1u << level);`}
}

// 13 positive half-space neighbor offsets for same-level (L == L) queries
const HALF_OFFSETS = array<vec3<i32>, 13>(
  vec3<i32>(1, -1, -1), vec3<i32>(1, -1, 0), vec3<i32>(1, -1, 1),
  vec3<i32>(1,  0, -1), vec3<i32>(1,  0, 0), vec3<i32>(1,  0, 1),
  vec3<i32>(1,  1, -1), vec3<i32>(1,  1, 0), vec3<i32>(1,  1, 1),
  vec3<i32>(0,  1, -1), vec3<i32>(0,  1, 0), vec3<i32>(0,  1, 1),
  vec3<i32>(0,  0,  1)
);

// Emits (bi, b) for every body b >= min_b listed in cell q at that level whose box overlaps [lo_a, hi_a]; static
// bodies only when bi is dynamic. Hash collisions are filtered by the stored cell and level.
fn scan_cell(bi: u32, q: vec3<i32>, level: u32, mask: u32, min_b: u32, dyn_a: bool, lo_a: vec3<f32>, hi_a: vec3<f32>) {
  var cur = atomicLoad(&hash_head[hash_cell(q.x, q.y, q.z, level, mask)]);
  while (cur != EMPTY_NODE) {
    let m_cur = body_grid[cur * 2u + 0u];
    if (cur >= min_b && m_cur.y == level && (dyn_a || m_cur.z == 0u)) {
      let ijk_b = bitcast<vec4<i32>>(body_grid[cur * 2u + 1u]).xyz;
      if (all(q == ijk_b)) {
        let lo_b = world_aabbs[cur * 2u + 0u].xyz;
        let hi_b = world_aabbs[cur * 2u + 1u].xyz;
        if (aabb_overlaps(lo_a, hi_a, lo_b, hi_b)) {
          emit_broad_pair(bi, cur);
        }
      }
    }
    cur = m_cur.x;
  }
}

@compute @workgroup_size(64)
fn query_spatial_hash(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  let num_bodies = params.counts0.x;
  if (bi >= num_bodies || atomicLoad(&pair_ws[${FAULT_STEP}u]) != 0u) { return; }

  let meta_a = body_grid[bi * 2u + 0u];
  let level_a = meta_a.y;
  let dyn_a = meta_a.z == 0u;
  let lo_a = world_aabbs[bi * 2u + 0u].xyz;
  let hi_a = world_aabbs[bi * 2u + 1u].xyz;

  // 1. Test against giant bodies (level == 4):
  //    - Non-giant bodies test against ALL giant bodies.
  //    - Giant bodies test only against higher-index giant bodies (avoiding duplicates).
  let n_giants = min(atomicLoad(&pair_ws[${COUNTER_GIANT_BODIES}u]), MAX_GIANTS);
  for (var g = 0u; g < n_giants; g = g + 1u) {
    let g_entry = body_grid[num_bodies * 2u + g];
    let bj = g_entry.x;
    let dyn_b = g_entry.y == 0u;
    if (level_a == 4u && bj <= bi) { continue; }
    if (!dyn_a && !dyn_b) { continue; }
    let lo_b = world_aabbs[bj * 2u + 0u].xyz;
    let hi_b = world_aabbs[bj * 2u + 1u].xyz;
    if (aabb_overlaps(lo_a, hi_a, lo_b, hi_b)) {
      emit_broad_pair(bi, bj);
    }
  }

  if (level_a == 4u) { ${grouped ? 'flush_pairs(bi); ' : ''}return; }

  let mask = params.caps0.x;
  let ijk_a = bitcast<vec4<i32>>(body_grid[bi * 2u + 1u]).xyz;

  // 2a. Same-level self cell (bj > bi), then 2b. the 13 positive half-space neighbor cells
  scan_cell(bi, ijk_a, level_a, mask, bi + 1u, dyn_a, lo_a, hi_a);
  for (var n = 0u; n < 13u; n = n + 1u) {
    scan_cell(bi, ijk_a + HALF_OFFSETS[n], level_a, mask, 0u, dyn_a, lo_a, hi_a);
  }

  // 3. A coarse neighbor extends at most half a coarse cell from its
  // center. Scan only cells intersecting this expansion of the fine box.
  // Pad for f32 rounding, falling back to the full neighborhood far away.
  let occ_mask = atomicLoad(&pair_ws[${COUNTER_LEVEL_MASK}u]);
  let center_a = 0.5 * (lo_a + hi_a);
  let c0 = params.broadphase0.x;

  for (var lb = level_a + 1u; lb < 4u; lb = lb + 1u) {
    if ((occ_mask & (1u << lb)) == 0u) { continue; }
    let scale_lb = select(select(4.0, 16.0, lb == 2u), 64.0, lb == 3u);
    let inv = 1.0 / (c0 * scale_lb);
    let grid = center_a * inv;
    let ijk_coarse = vec3i(floor(grid));
    let pad = vec3f(0.50001) + 5e-7 * abs(grid);
    let low = clamp(vec3i(floor(lo_a * inv - pad)) - ijk_coarse, vec3i(-1), vec3i(0));
    let high = clamp(vec3i(floor(hi_a * inv + pad)) - ijk_coarse, vec3i(0), vec3i(1));
    for (var dx = low.x; dx <= high.x; dx++) {
      for (var dy = low.y; dy <= high.y; dy++) {
        for (var dz = low.z; dz <= high.z; dz++) {
          scan_cell(bi, ijk_coarse + vec3<i32>(dx, dy, dz), lb, mask, 0u, dyn_a, lo_a, hi_a);
        }
      }
    }
  }${grouped ? '\n  flush_pairs(bi);' : ''}
}

fn write_2d_indirect(slot_vec4: u32, groups: u32) {
  let base = slot_vec4 * 4u;
  if (groups == 0u) {
    indirect_args[base + 0u] = 0u;
    indirect_args[base + 1u] = 0u;
    indirect_args[base + 2u] = 0u;
    indirect_args[base + 3u] = 0u;
    return;
  }
  let gx = select(32768u, groups, groups <= 65535u); // rows of 32768, as flat_id assumes
  let gy = select((groups + 32767u) / 32768u, 1u, groups <= 65535u);
  indirect_args[base + 0u] = gx;
  indirect_args[base + 1u] = gy;
  indirect_args[base + 2u] = 1u;
  indirect_args[base + 3u] = groups;
}

// Slot 0 of indirect_args: Narrowphase Pass 1 (64 threads per group over broad_pairs)
@compute @workgroup_size(1)
fn prepare_narrow_pass1_indirect() {
  let n_broad = min(atomicLoad(&pair_ws[${COUNTER_BROAD_PAIRS}u]), params.caps0.y);
  let groups = (n_broad + 63u) / 64u;
  write_2d_indirect(0u, groups);
}

// Slot 1: Narrowphase Pass 2 (polishWidth lanes per pair)
// Slot 2: Narrowphase Pass 3a (1 workgroup of 64 threads per pair in bnb_queue)
// Slot 21: Narrowphase Pass 3c (emitWidth lanes per pair)
@compute @workgroup_size(1)
fn prepare_narrow_pass23_indirect() {
  let n_pol = min(atomicLoad(&pair_ws[${COUNTER_POLISH_PAIRS}u]), params.caps0.y);
  let n_bnb = min(atomicLoad(&pair_ws[${COUNTER_BNB_PAIRS}u]), params.caps0.y);
  let n_swept = min(atomicLoad(&pair_ws[${COUNTER_SWEPT_PAIRS}u]), ${maxSwept}u);
  write_2d_indirect(1u, (n_pol * ${polishWidth}u + 63u) / 64u);
  write_2d_indirect(2u, min(n_bnb, 2048u));
  write_2d_indirect(${INDIRECT_BNB_EMIT_SLOT}u, (n_bnb * ${emitWidth}u + 63u) / 64u);
  write_2d_indirect(${INDIRECT_SWEPT_SLOT}u, n_swept);
}

// Slot 20: Narrowphase Pass 3b (64 threads/wg over compact queued B&B polish seeds)
@compute @workgroup_size(1)
fn prepare_narrow_bnb_seeds_indirect() {
  let n_seeds = min(atomicLoad(&pair_ws[${COUNTER_BNB_SEEDS}u]), params.counts1.z);
  write_2d_indirect(${INDIRECT_BNB_SEEDS_SLOT}u, (n_seeds + 63u) / 64u);
}

// Slot 3: Contact rows (64 threads/wg over active contacts_hot)
@compute @workgroup_size(1)
fn prepare_contact_indirect() {
  if (atomicLoad(&pair_ws[${COUNTER_OVERFLOW}u]) != 0u && atomicLoad(&pair_ws[${FAULT_STEP}u]) == 0u) {
    atomicStore(&pair_ws[${FAULT_STEP}u], params.counts1.y + 1u);
    for (var i = 0u; i < ${FAULT_STEP}u; i++) {
      atomicStore(&pair_ws[${FAULT_COUNTERS}u + i], atomicLoad(&pair_ws[i]));
    }
    // The failed step cannot use an incomplete manifold or a partly
    // written row. Keep it out of CSR, the solver and cache writeback.
    atomicStore(&pair_ws[${COUNTER_CONTACTS}u], 0u);
    atomicStore(&pair_ws[${COUNTER_BNB_PAIRS}u], 0u);
    atomicStore(&pair_ws[${COUNTER_POLISH_PAIRS}u], 0u);
  }
  let n_con = min(atomicLoad(&pair_ws[${COUNTER_CONTACTS}u]), params.caps0.z);
  write_2d_indirect(3u, (n_con + 63u) / 64u);
  let n_pairs = atomicLoad(&pair_ws[${COUNTER_POLISH_PAIRS}u]) + atomicLoad(&pair_ws[${COUNTER_BNB_PAIRS}u]);
  write_2d_indirect(${INDIRECT_MANIFOLD_SLOT}u, (min(n_pairs, params.caps0.y) + 63u) / 64u);
}
`;
}
