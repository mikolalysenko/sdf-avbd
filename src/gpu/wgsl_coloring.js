// 100% GPU Constraint CSR Adjacency Builder, Parallel Blelloch Prefix Sum,
// Persistent Bitmask Graph Coloring (<= 16 colors), and Per-Color Bucket Compaction.
// Zero CPU readback: writes per-color indirect dispatch dimensions directly on the GPU.

import { WGSL_COMMON, unionFindWgsl } from './wgsl_common.js';
import { WGSL_SUPPORT_FLAGS } from './wgsl_support.js';
import { RIGID_STRIDE, WGSL_RIGID_CURSOR } from './rigid_row.js';
import { COUNTER_CONTACTS, WGSL_MANIFOLDS } from './wgsl_broadphase.js';
import { WGSL_IDS, wgslBindings, wgslCallableKernels } from './wgsl_bindings.js';

export const MAX_COLORS = 28;
// Indirect buffer slot layout (vec4<u32> per slot):
//   0: narrow pass 1
//   1: narrow pass 2
//   2: narrow pass 3
//   3: active contacts (64 threads/wg)
//   4 .. 35: color buckets 0 .. 31 (0 .. activeColors-2 = independent sets, activeColors-1 = serial overflow)
export const INDIRECT_COLOR_BASE_SLOT = 4;

// Five body arrays, followed by one prefix sum per 512-body block.
export function adjacencyBase(bodyStride) {
  const blocks = bodyStride / 512;
  return 128 + 5 * bodyStride + Math.ceil(blocks / 1024) * 1024;
}

// Invocations per body in a per-colour primal dispatch of the general solver (prepare_color_offsets_and_indirect sizes
// the dispatch with it, primal_body_sweep maps invocations to bodies with it): about 8k invocations per colour.
export const WGSL_COLOUR_LANES = /* wgsl */ `
fn colour_lanes(cnt: u32, max_lanes: u32) -> u32 {
  var l = max_lanes;
  while (l > 1u && cnt * l > 8192u) { l = l >> 1u; }
  return l;
}`;

export function buildColoringWgsl(cfg) {
  const {
    jointOffsetVec4,     // in scene_tables
    couplingOffsetVec4,  // in scene_tables
    bodyStride,          // padded body stride
    csrBaseU32,          // start of CSR items in solver_ws
    maxAdjItems,         // capacity of CSR items
    colorListOffsetU32,  // offset relative to csrBaseU32 where compacted color body indices live
    activeColors = MAX_COLORS,
    multiLaneRigid = false,
    hasModes = false,
    elasticContacts = false,
    orderedContacts = false,
    lanes = 1,
    smallBook = false,   // add the single-workgroup adjacency and colouring kernels (scenes of one scan block of bodies)
    fusedGraph = false,
    subgroupScan = false,
    groupColors = false,
  } = cfg;
  // For a one-subgroup graph the body neighbourhood fits in a register.
  // Preordered lists use the same neighbour keys at every subgroup width.
  const maskBodies = subgroupScan ? 32 : fusedGraph && cfg.bodyCount <= 128 ? cfg.bodyCount : 0;
  const maskScan = maskBodies > 0 && lanes >= 32;
  const rankRows = subgroupScan && !hasModes && !orderedContacts;
  // The multi-block scan can outgrow the nine-bit neighbour key. Use
  // the full ID while sorting its short contact lists after scatter.
  const wideContacts = !smallBook && !multiLaneRigid && !orderedContacts && cfg.hasJointRows === false;
  const maxColIdx = Math.max(1, activeColors - 1);
  const freeColorMask = ((1 << maxColIdx) - 1) >>> 0;
  const hotStride = multiLaneRigid ? RIGID_STRIDE : 5;
  // The rigid batch path breaks ties during degree counting. Chains and
  // pressure patches have separate block solves, so the number of rows
  // also does a poor job of predicting their local cost.
  const degreePriority = !multiLaneRigid && !cfg.ballChains && !cfg.smallRigid;

  const code = /* wgsl */ `
${groupColors || subgroupScan || maskScan ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);' : ''}
${WGSL_COMMON}
${WGSL_IDS}

${wgslBindings(`U params, r body_static, ${elasticContacts ? 's' : 'r'} contacts_hot: array<vec4<u32>>, r scene_tables, r pair_ws_ro,
  s solver_ws: array<atomic<u32>>${elasticContacts ? ', r poses_pred, s contacts_cold' : ''}${cfg.seedLayers ? ', r poses_prev' : ''}`, cfg.bodyLayout)}

@group(1) @binding(0) var<uniform> pass_params: vec4<u32>;
@group(2) @binding(0) var<storage, read_write> indirect_args: array<u32>;

${cfg.supportFlags ? WGSL_SUPPORT_FLAGS : ''}
const JOINT_OFF_V4: u32 = ${jointOffsetVec4}u;
const COUPLING_OFF_V4: u32 = ${couplingOffsetVec4}u;
const BODY_STRIDE: u32 = ${bodyStride}u;
const CSR_BASE_U32: u32 = ${csrBaseU32}u;
const HOT_STRIDE: u32 = ${hotStride}u;
// Rigid headers carry a witness count above the contact index.
const CONTACT_INDEX_MASK = (1u << ${multiLaneRigid ? 26 : 29}u) - 1u;
const MAX_ADJ_ITEMS: u32 = ${maxAdjItems}u;
const COLOR_LIST_U32: u32 = ${csrBaseU32 + colorListOffsetU32}u;
const MAX_COL_IDX: u32 = ${maxColIdx}u;
const FREE_COL_MASK: u32 = ${freeColorMask}u;

// Item tag encoding in solver_ws[CSR_BASE_U32 + k] (32-bit u32):
//   bits [31..30] = type: 0 = contact (side 0=A, 1=B in bit 29, index in bits 0..28)
//                         1 = spatial joint (side 0=A, 1=B in bit 29, joint_idx in bits 0..28)
//                         2 = coord_coupling (coupling_idx in bits 0..29)

fn deg_idx(bi: u32) -> u32 { return 128u + 0u * BODY_STRIDE + bi; }
fn off_idx(bi: u32) -> u32 { return 128u + 1u * BODY_STRIDE + bi; }
fn cur_idx(bi: u32) -> u32 { return 128u + 2u * BODY_STRIDE + bi; }
fn col_idx(bi: u32) -> u32 { return 128u + 3u * BODY_STRIDE + bi; }
fn ncol_idx(bi: u32) -> u32 { return 128u + 4u * BODY_STRIDE + bi; }
fn blk_idx(b: u32) -> u32 { return 128u + 5u * BODY_STRIDE + b; }
${maskBodies ? `
// One bit per neighbouring dynamic body. Count each row for the CSR,
// but check a colour conflict only once across an entire manifold.
const MASK_BODIES = ${maskBodies}u;
const MASK_WORDS = (MASK_BODIES + 31u) / 32u;
var<workgroup> neighbours: array<atomic<u32>, MASK_BODIES * MASK_WORDS>;
var<workgroup> previous_colour: array<u32, MASK_BODIES>;
${subgroupScan ? '' : `var<workgroup> colours: array<u32, 2u * MASK_BODIES>;
var<workgroup> pending_round: atomic<u32>;`}

fn add_neighbour(i: u32, j: u32) {
  atomicOr(&neighbours[i * MASK_WORDS + (j >> 5u)], 1u << (j & 31u));
}` : ''}
${elasticContacts ? `
// Before the first colour round, the next-colour array is available for contact connectivity.
// Node bi+1 represents body bi. Root zero represents contact with any free elastic material.
// The degree scan writes word 1 between union and scatter. Keep the root separate.
fn contact_parent(i: u32) -> u32 { return select(ncol_idx(i - 1u), 2u, i == 0u); }
${unionFindWgsl((i) => `solver_ws[contact_parent(${i})]`)}
` : ''}

fn is_body_dynamic(bi: u32) -> bool {
  // ScenarioData puts all dynamic bodies first in Morton-sorted scenes.
  return ${multiLaneRigid ? 'bi < params.counts0.y' : '((body_props(bi).info.y >> 16u) & 0xffu) == 0u'};
}

// A rigid link with only ball-chain rows is solved entirely by tree_solve.
// Keep it in adjacency and colouring, but leave its unused lanes available
// to other bodies during the local sweeps. Count and scatter must agree.
fn needs_local_sweep(bi: u32) -> bool {
  if (bi >= params.counts0.x || !is_body_dynamic(bi)) { return false; }
${cfg.ballChains ? `  let chain_degree = (body_props(bi).info.w >> 27u) & 3u;
  return chain_degree == 0u || atomicLoad(&solver_ws[deg_idx(bi)]) != chain_degree;` : '  return true;'}
}

fn unpack_hot_ab_fl(m: vec4<u32>) -> vec3<u32> {
  let packed = (m.x & 0x00800000u) != 0u;
  return vec3<u32>(
    select(m.x, m.x & 0x007fffffu, packed),
    select(m.y, m.y & 0x007fffffu, packed),
    select(m.w, (m.x >> 24u) & 0xdfu, packed)
  );
}

fn body_prio(bi: u32, round_seed: u32) -> u32 {
  var h = (bi ^ round_seed) * 2654435761u;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let tie = h ^ (h >> 13u);
  ${degreePriority ? `let degree = min(255u, atomicLoad(&solver_ws[deg_idx(bi)]));
  return (degree << 24u) | (tie & 0xffffffu);` : 'return tie;'}
}

// Neighbour o outranks a body of priority my_p (index bi) in this step's fixed Jones-Plassmann order.
fn outranks(o: u32, bi: u32, my_p: u32, seed: u32) -> bool {
  let op = body_prio(o, seed);
  return op > my_p || (op == my_p && o > bi);
}

${rankRows ? `
// One bit per possible row, in ascending tag order. Four 32-bit
// words for each contact side, one for each joint side and one for
// couplings. add_joint_items emits a coupling only once per body.
var<workgroup> incident: array<atomic<u32>, 32 * 11>;

fn rank_rows() -> bool {
  return atomicLoad(&solver_ws[0u]) <= 128u && max(params.counts0.w, params.counts1.x) <= 32u;
}

// The general path also leaves high-degree lists in scatter order.
fn ranked_list(degree: u32) -> bool {
  return degree <= 64u && rank_rows();
}

// The count pass sets membership. Once all words are visible, the
// number of preceding bits gives a unique destination without a cursor.
fn ranked_item(bi: u32, tag: u32, scatter: bool) {
  let side = tag >> 29u;
  let item = tag & 0x1fffffffu;
  let word = select(side * 4u + (item >> 5u), 6u + side, side >= 2u);
  let bit = 1u << (item & 31u);
  let base = bi * 11u;
  if (!scatter) {
    atomicOr(&incident[base + word], bit);
    return;
  }
  var rank = countOneBits(atomicLoad(&incident[base + word]) & (bit - 1u));
  for (var j = 0u; j < word; j++) {
    rank += countOneBits(atomicLoad(&incident[base + j]));
  }
  let dst = atomicLoad(&solver_ws[off_idx(bi)]) + rank;
  if (dst < MAX_ADJ_ITEMS) { atomicStore(&solver_ws[CSR_BASE_U32 + dst], tag); }
}
` : ''}
${orderedContacts || wideContacts ? `fn contact_neighbour(tag: u32) -> u32 {
  let pair = unpack_hot_ab_fl(contacts_hot[(tag & CONTACT_INDEX_MASK) * HOT_STRIDE]);
  return select(pair.y, pair.x, (tag & 0x20000000u) != 0u);
}
` : ''}
// One CSR item of dynamic body bi: counted into its degree (scatter = false) or stored at its next slot.
fn add_item(bi: u32, tag: u32, scatter: bool) {
  if (!scatter) {
    atomicAdd(&solver_ws[deg_idx(bi)], 1u);${maskBodies ? `
    // The contact pass already has both endpoints in registers.
    if ((tag >> 30u) != 0u) {
      for (var t = 0u; t < item_terms(tag); t++) {
        let other = item_other(bi, tag, t, true);
        if (other != 0xffffffffu) { add_neighbour(bi, other); }
      }
    }` : ''}${rankRows ? `
    if (rank_rows()) { ranked_item(bi, tag, false); }` : ''}
    return;
  }${rankRows ? `
  if (ranked_list(atomicLoad(&solver_ws[deg_idx(bi)]))) {
    ranked_item(bi, tag, true);
    return;
  }` : ''}${orderedContacts ? `
  // Concurrent insertions into short lists. Each slot retains its
  // smaller key and forwards the larger one, so every row arrives
  // exactly once, independent of the order of the atomic operations.
  // Avoid quadratic work at high degree.
  let count = atomicLoad(&solver_ws[deg_idx(bi)]);
  if (count <= 64u) {
    // At most 512 bodies and 8 witnesses per pair. Sort by neighbour,
    // then by the pair's local row order. On graphs with <= 128 bodies
    // contact keys stay below the joint and coordinate coupling tags.
    var key = tag;
    if ((tag >> 30u) == 0u) {
      let ci = tag & 0x1fffffffu;
      let other = contact_neighbour(tag);
      key = (other << 23u) | ((tag >> 7u) & 0x400000u) | ci;
    }
    let start = CSR_BASE_U32 + atomicLoad(&solver_ws[off_idx(bi)]);
    for (var j = 0u; j < count; j++) {
      let old = atomicMin(&solver_ws[start + j], key);
      if (old == 0xffffffffu) { break; }
      key = max(key, old);
    }
    return;
  }` : ''}
  let dst = atomicAdd(&solver_ws[cur_idx(bi)], 1u);
  if (dst < MAX_ADJ_ITEMS) { atomicStore(&solver_ws[CSR_BASE_U32 + dst], tag); }
}

// The items of joint / coordinate coupling idx, one per distinct dynamic body (tags in the encoding above).
fn add_joint_items(idx: u32, scatter: bool) {
  if (idx < params.counts0.w) {
    let ji = bitcast<vec4<i32>>(scene_tables[JOINT_OFF_V4 + idx * 10u + 0u]);
    if (ji.x >= 0 && is_body_dynamic(u32(ji.x))) { add_item(u32(ji.x), (1u << 30u) | idx, scatter); }
    if (ji.y >= 0 && is_body_dynamic(u32(ji.y))) { add_item(u32(ji.y), (1u << 30u) | (1u << 29u) | idx, scatter); }
  }
  if (idx < params.counts1.x) {
    let cb = COUPLING_OFF_V4 + idx * 4u;
    let n_terms = bitcast<vec4<u32>>(scene_tables[cb + 0u]).x;
    let bodies_u = bitcast<vec4<u32>>(scene_tables[cb + 1u]);
    let b_arr = array<u32, 4>(bodies_u.x, bodies_u.y, bodies_u.z, bodies_u.w);
    for (var t = 0u; t < n_terms; t = t + 1u) {
      let bt = b_arr[t];
      var dup = false;
      for (var p = 0u; p < t; p = p + 1u) {
        if (b_arr[p] == bt) { dup = true; }
      }
      if (!dup && is_body_dynamic(bt)) { add_item(bt, (2u << 30u) | idx, scatter); }
    }
  }
}

// Bodies a CSR item links bi to: 1, or a coupling's term count.
fn item_terms(item: u32) -> u32 {
  if ((item >> 30u) < 2u) { return 1u; }
  return bitcast<vec4<u32>>(scene_tables[COUPLING_OFF_V4 + (item & 0x3fffffffu) * 4u + 0u]).x;
}

// The dynamic body other than bi that term t of a CSR item links it to, or 0xffffffff. A contact's other side is
// dynamic by the flags of its row (use_flags) or by the body's motion code.
fn item_other(bi: u32, item: u32, t: u32, use_flags: bool) -> u32 {
  let kind = item >> 30u;
  let side = (item >> 29u) & 1u;
  var other = 0u;
  if (kind == 0u) {
    let m = unpack_hot_ab_fl(contacts_hot[(item & CONTACT_INDEX_MASK) * HOT_STRIDE + 0u]);
    other = select(m.y, m.x, side == 1u);
    if (use_flags) {
      let other_dyn = select((m.z & 128u) != 0u, (m.z & 64u) != 0u, side == 1u);
      return select(0xffffffffu, other, other != bi && other_dyn);
    }
  } else if (kind == 1u) {
    let ji = bitcast<vec4<i32>>(scene_tables[JOINT_OFF_V4 + (item & 0x1fffffffu) * 10u + 0u]);
    let other_i = select(ji.y, ji.x, side == 1u);
    if (other_i < 0) { return 0xffffffffu; }
    other = u32(other_i);
  } else {
    let bu = bitcast<vec4<u32>>(scene_tables[COUPLING_OFF_V4 + (item & 0x3fffffffu) * 4u + 1u]);
    other = array<u32, 4>(bu.x, bu.y, bu.z, bu.w)[t];
  }
  return select(0xffffffffu, other, other != bi && is_body_dynamic(other));
}

@compute @workgroup_size(64)
fn clear_adjacency(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = flat_id(wg, lid);
  if (tid == 0u) {
    let nc = min(pair_ws_ro[${COUNTER_CONTACTS}u], params.caps0.z);
    atomicStore(&solver_ws[0u], nc);${cfg.mixedHinges ? `
    atomicStore(&solver_ws[3u], 0u);` : ''}${cfg.supportFlags ? `
    atomicStore(&solver_ws[3u], select(0u, ROWS_PRESENT, nc != 0u));` : ''}${elasticContacts ? `
    atomicStore(&solver_ws[contact_parent(0u)], 0u);` : ''}
  }
  if (tid < 32u) {
    atomicStore(&solver_ws[16u + tid], 0u);
    atomicStore(&solver_ws[80u + tid], 0u);
  }
  let nb = params.counts0.x;
  if (tid < nb) {
    atomicStore(&solver_ws[deg_idx(tid)], 0u);${elasticContacts ? `
    let st = body_props(tid);
    let modes = (1u << ((st.info.y >> 8u) & 255u)) - 1u;
    let free = modes & ~(st.info.y >> 24u) & ~((st.info.w >> 23u) & 15u);
    let elastic = is_body_dynamic(tid) && st.lame_vol.x > 0.0 && free != 0u;
    atomicStore(&solver_ws[ncol_idx(tid)], select(tid + 1u, 0u, elastic));` : ''}
    ${multiLaneRigid ? `let mc = atomicLoad(&solver_ws[col_idx(tid)]);
    var init_c = select(mc, 0xffffffffu, params.counts1.y == 0u || mc >= MAX_COL_IDX);${cfg.seedLayers ? `
    // In dense batches, neighbouring courses usually form two large
    // independent sets. Start with alternating colours one projected
    // body height apart. Use the first centre as a local origin.
    // Before the first round, the contact pass uncolours one endpoint
    // of each conflicting edge, including contacts within a layer.
    if (params.counts1.y == 0u && tid < params.counts0.y) {
      let p = poses_prev[tid];
      let up = -normalize(params.gravity.xyz);
      let height = 2.0 * dot(abs(q_rot_inv(p.quat, up)), body_props(tid).bbox_h_feat.xyz);
      let offset = dot(body_rel_pos(p, poses_prev[0u]), up);
      let level = floor(offset / max(height, 1e-12) + 0.5);
      init_c = u32(abs(level)) & 1u;
    }` : ''}
    atomicStore(&solver_ws[col_idx(tid)], init_c);
    atomicStore(&solver_ws[ncol_idx(tid)], init_c);` : `if (params.counts1.y == 0u) {
      atomicStore(&solver_ws[col_idx(tid)], 0xffffffffu);
    }`}${maskBodies ? `
    previous_colour[tid] = atomicLoad(&solver_ws[col_idx(tid)]);` : ''}
  }
}

${multiLaneRigid ? `${WGSL_MANIFOLDS}
// One atomic reservation per side of a pair keeps all its witnesses
// contiguous in the incident list. Greedy colouring needs only the
// first row of each pair. Fill in the remaining rows before solving.
${WGSL_RIGID_CURSOR}
fn scatter_range(body: u32, first: u32, n: u32, fixed: bool) {
  // No carry from the address into the count. A count wrapping at 32
  // cannot affect the isolated support check (degree <= 16).
  let inc = n | select(0u, n << CURSOR_BITS, fixed) | MANIFOLD_INC;
  let dst = atomicAdd(&solver_ws[cur_idx(body)], inc) & CURSOR_MASK;
  atomicStore(&solver_ws[CSR_BASE_U32 + dst], first | ((n - 1u) << 26u));
}

// Atomic reservations put neighbouring pairs in GPU arrival order.
// Different orders change the rounding of the summed forces and can
// change which of two supports lifts first. Put the manifolds in
// neighbour order before assigning witnesses to reduction lanes.
//
// A 48-byte hot row in a <= 2 GiB buffer needs 26 address bits. Carry
// count-1 (0..7) in bits 26..28 and leave the endpoint in bit 29.
fn patch_length(header: u32) -> u32 {
  return 1u + ((header >> 26u) & 7u);
}

fn patch_neighbour(header: u32) -> u32 {
  let m = contacts_hot[(header & CONTACT_INDEX_MASK) * HOT_STRIDE];
  return select(m.y, m.x, (header & 0x20000000u) != 0u) & 0x007fffffu;
}

fn expand_manifolds(bi: u32) {
  let degree = atomicLoad(&solver_ws[deg_idx(bi)]);
  if (degree <= 1u) { return; }
  let start = CSR_BASE_U32 + atomicLoad(&solver_ws[off_idx(bi)]);
  let end = start + degree;

  // Compact forward so every header is read before we reuse its slot.
  var top = start;
  var previous = 0u;
  var ordered = true;
  for (var i = start; i < end;) {
    let header = atomicLoad(&solver_ws[i]);
    let other = patch_neighbour(header);
    ordered = ordered && previous <= other;
    previous = other;
    if (top < i) { atomicStore(&solver_ws[top], header); }
    top++;
    i += patch_length(header);
  }

  if (!ordered) {
    // One insertion pass for small neighbourhoods. Shellsort longer
    // lists in place, with no degree limit or extra scratch buffer.
    var gap = 1u;
    while (3u * gap + 1u < (top - start) / 2u) { gap = 3u * gap + 1u; }
    for (; gap > 0u; gap /= 3u) {
      for (var i = start + gap; i < top; i++) {
        let entry = atomicLoad(&solver_ws[i]);
        let key = patch_neighbour(entry);
        var j = i;
        while (j >= start + gap) {
          let before = atomicLoad(&solver_ws[j - gap]);
          if (patch_neighbour(before) <= key) { break; }
          atomicStore(&solver_ws[j], before);
          j -= gap;
        }
        if (j != i) { atomicStore(&solver_ws[j], entry); }
      }
    }
  } else if (top == end) {
    return;
  }

  // Expand backwards. The unused prefix always has room for its
  // remaining headers, even when every patch contains just one row.
  var dst = end;
  while (top > start) {
    top--;
    let header = atomicLoad(&solver_ws[top]);
    let tag = header & (CONTACT_INDEX_MASK | (1u << 29u));
    let count = patch_length(header);
    dst -= count;
    for (var i = 0u; i < count; i++) {
      atomicStore(&solver_ws[dst + i], tag + i);
    }
  }
}` : ''}

@compute @workgroup_size(64)
fn count_adjacency_contacts(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let ci = flat_id(wg, lid);
${multiLaneRigid ? `  let m = read_manifold(ci);
  if (m.count == 0u) { return; }
  let a = m.a;
  let b = m.b;
  if ((m.dynamic & 1u) != 0u) { atomicAdd(&solver_ws[deg_idx(a)], m.count); }
  if ((m.dynamic & 2u) != 0u) { atomicAdd(&solver_ws[deg_idx(b)], m.count); }
  if (m.dynamic == 3u && a != b) {
    let ca = atomicLoad(&solver_ws[col_idx(a)]);
    if (ca < MAX_COL_IDX && ca == atomicLoad(&solver_ws[col_idx(b)])) {
      let seed = params.counts1.y * 17u + 1u;
      let loser = select(a, b, outranks(a, b, body_prio(b, seed), seed));
      atomicStore(&solver_ws[ncol_idx(loser)], 0xffffffffu);
    }
  }` : `  let nc = atomicLoad(&solver_ws[0u]);
  if (ci >= nc) { return; }
  let m = unpack_hot_ab_fl(contacts_hot[ci * HOT_STRIDE + 0u]);
  let a = m.x;
  let b = m.y;${cfg.mixedHinges ? `
  // Only a live contact between a free body and a bearing couples
  // the full rigid and one-dimensional hinge blocks.
  if ((m.z & 192u) == 192u && ((body_props(a).info.w ^ body_props(b).info.w) & 0x20000u) != 0u) {
    atomicStore(&solver_ws[3u], 1u);
  }` : ''}${cfg.supportFlags ? `
  // The pressure solve needs a path to a fixed body. Collect the
  // necessary contact directions here, with a wider cone than the
  // exact per-body tests. Rocking also needs a dynamic upper layer.
  let kind = m.z & 192u;
  if (kind != 0u) {
    let h = bitcast<vec4f>(contacts_hot[ci * HOT_STRIDE + 2u]);
    let cosine = dot(h.xyz, -normalize(params.gravity.xyz));
    var flags = 0u;
    if (kind == 192u) {
      if (abs(cosine) > 0.98) { flags |= LEVEL_PAIR; }
      if (abs(cosine) >= 0.4) { flags |= LOADED_PAIR; }
      if (h.w == 0.) { flags |= FREE_PAIR; }
    } else {
      let up = select(cosine, -cosine, kind == 128u);
      flags = FIXED_FACE;
      if (up > 0.999) { flags |= GRAVITY_NORMAL; }
      if (up > 0.98) { flags |= LEVEL_BASE; }
    }
    if (flags != 0u) { atomicOr(&solver_ws[3u], flags); }
  }` : ''}${elasticContacts ? `
  if ((m.z & 192u) == 192u) { unite(a + 1u, b + 1u); }` : ''}
${maskBodies ? `  if ((m.z & 192u) == 192u && a != b) {
    add_neighbour(a, b);
    add_neighbour(b, a);
  }
` : ''}  if ((m.z & 64u) != 0u) { add_item(a, ci, false); }
  if ((m.z & 128u) != 0u) { add_item(b, (1u << 29u) | ci, false); }`}
}

@compute @workgroup_size(64)
fn count_adjacency_joints(@builtin(global_invocation_id) gid: vec3<u32>) {
  add_joint_items(gid.x, false);
}

// ---------------------------------------------------------------------------
// 2-Level Exclusive Prefix Sum over deg[0 .. num_bodies - 1]
// Block size = 512 (256 threads x 2 items)
// ---------------------------------------------------------------------------

var<workgroup> scan_sh: array<u32, 512>;

// Exclusive Blelloch scan of scan_sh by 256 threads; the total goes to solver_ws[total_idx].
fn scan_shared(tid: u32, total_idx: u32) {
  var offset = 1u;
  for (var d = 256u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      scan_sh[bi] = scan_sh[bi] + scan_sh[ai];
    }
    offset = offset << 1u;
  }

  if (tid == 0u) {
    atomicStore(&solver_ws[total_idx], scan_sh[511u]);
    scan_sh[511u] = 0u;
  }

  for (var d = 1u; d < 512u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      let t = scan_sh[ai];
      scan_sh[ai] = scan_sh[bi];
      scan_sh[bi] = scan_sh[bi] + t;
    }
  }
  workgroupBarrier();
}

@compute @workgroup_size(256)
fn prefix_scan_blocks(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let blk = wid.x;
  let tid = lid.x;
  let nb = params.counts0.x;
  let i0 = blk * 512u + tid * 2u;
  let i1 = i0 + 1u;

  var v0 = 0u;
  if (i0 < nb) { v0 = atomicLoad(&solver_ws[deg_idx(i0)]); }
  var v1 = 0u;
  if (i1 < nb) { v1 = atomicLoad(&solver_ws[deg_idx(i1)]); }
  scan_sh[tid * 2u + 0u] = v0;
  scan_sh[tid * 2u + 1u] = v1;

  scan_shared(tid, blk_idx(blk));

  if (i0 < nb) { atomicStore(&solver_ws[off_idx(i0)], scan_sh[tid * 2u + 0u]); }
  if (i1 < nb) { atomicStore(&solver_ws[off_idx(i1)], scan_sh[tid * 2u + 1u]); }
}

@compute @workgroup_size(256)
fn prefix_scan_top(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n_blocks = (params.counts0.x + 511u) / 512u;
  // Scan a consecutive run of block totals in each lane. The top
  // workgroup then scans just the 256 run totals, even if more than
  // 512 blocks are needed.
  const span = ${Math.ceil(bodyStride / (512 * 256))}u;
  let first = tid * span;
  var offsets: array<u32, span>;
  var total = 0u;
  for (var i = 0u; i < span; i++) {
    offsets[i] = total;
    if (first + i < n_blocks) { total += atomicLoad(&solver_ws[blk_idx(first + i)]); }
  }
  scan_sh[tid] = total;
  scan_sh[tid + 256u] = 0u;
  scan_shared(tid, 1u);
  for (var i = 0u; i < span && first + i < n_blocks; i++) {
    atomicStore(&solver_ws[blk_idx(first + i)], scan_sh[tid] + offsets[i]);
  }
}

@compute @workgroup_size(256)
fn prefix_scan_add(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let blk = wid.x;
  let tid = lid.x;
  let nb = params.counts0.x;
  let blk_off = atomicLoad(&solver_ws[blk_idx(blk)]);
  let i0 = blk * 512u + tid * 2u;
  let i1 = i0 + 1u;${orderedContacts && !smallBook ? `
  // Like build_adjacency, initialise the short-list insertion keys
  // after scanning. The packed neighbour keys fit one 512-body block.
  let total = atomicLoad(&solver_ws[1u]);
  for (var j = tid; j < total; j += 256u) {
    atomicStore(&solver_ws[CSR_BASE_U32 + j], 0xffffffffu);
  }` : ''}
  if (i0 < nb) {
    let o0 = atomicLoad(&solver_ws[off_idx(i0)]) + blk_off;
    atomicStore(&solver_ws[off_idx(i0)], o0);
    atomicStore(&solver_ws[cur_idx(i0)], o0);
  }
  if (i1 < nb) {
    let o1 = atomicLoad(&solver_ws[off_idx(i1)]) + blk_off;
    atomicStore(&solver_ws[off_idx(i1)], o1);
    atomicStore(&solver_ws[cur_idx(i1)], o1);
  }
}

// ---------------------------------------------------------------------------
// Scatter Incident Constraints into CSR
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn scatter_adjacency_contacts(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let ci = flat_id(wg, lid);
${multiLaneRigid ? `  let m = read_manifold(ci);
  if (m.count == 0u) { return; }
  if ((m.dynamic & 1u) != 0u) { scatter_range(m.a, m.first, m.count, m.dynamic == 1u); }
  if ((m.dynamic & 2u) != 0u) { scatter_range(m.b, (1u << 29u) | m.first, m.count, m.dynamic == 2u); }` : `  let nc = atomicLoad(&solver_ws[0u]);
  if (ci >= nc) { return; }

  let m = unpack_hot_ab_fl(contacts_hot[ci * HOT_STRIDE + 0u]);
  if ((m.z & 64u) != 0u) { add_item(m.x, ci, true); }
  if ((m.z & 128u) != 0u) { add_item(m.y, (1u << 29u) | ci, true); }`}${elasticContacts ? `

  // An inside-surface contact can transmit tension between bodies. The general AVBD ramp estimates
  // supported mass from force / gravity. At a stretch stop, a transient force then raises its own
  // penalty before the neighbouring bodies have equilibrated. Bound the penalty in units of
  // effective mass / dt². The normal multiplier can still carry the full load.
  let dynamic_pair = (m.z & 192u) == 192u;
  let swept = (m.z & 1u) != 0u;
  if (!dynamic_pair || swept || find(m.x + 1u) != 0u) { return; }
  let sa = body_props(m.x);
  let sb = body_props(m.y);
  if (((sa.info.w | sb.info.w) & 0x20000u) != 0u) { return; } // world bearing
  let a = poses_pred[m.x];
  let b = poses_pred[m.y];
  let hot = ci * HOT_STRIDE;
  let cold = ci * 4u;
  let p = bitcast<vec3<f32>>(contacts_hot[hot + 1u].xyz); // relative to a.home
  let n = bitcast<vec3<f32>>(contacts_hot[hot + 2u].xyz); // B to A
  let arm_a = p - a.delta.xyz - q_rot(a.quat, sa.com_mass.xyz);
  let arm_b = (a.home.xyz - b.home.xyz) + p - b.delta.xyz - q_rot(b.quat, sb.com_mass.xyz);
  if (dot(arm_a, n) > 0.0 && dot(arm_b, n) < 0.0) {
    let max_k = 16.0 * params.inv_dt2 / max(contacts_cold[cold].w, 1e-9);
    contacts_cold[cold + 2u].w = min(contacts_cold[cold + 2u].w, max_k);
    contacts_hot[hot + 4u].w = bitcast<u32>(min(bitcast<f32>(contacts_hot[hot + 4u].w), max_k));
    contacts_cold[cold + 3u].w = min(contacts_cold[cold + 3u].w, 0.5 * max_k);
  }` : ''}
}

@compute @workgroup_size(64)
fn scatter_adjacency_joints(@builtin(global_invocation_id) gid: vec3<u32>) {
  add_joint_items(gid.x, true);
}

// ---------------------------------------------------------------------------
// Persistent parallel bitmask graph colouring
// ---------------------------------------------------------------------------

${orderedContacts ? `fn restore_contact_tags(bi: u32) {
  // Restore the ordinary side bit and row index before any consumer
  // visits this body's list, including first-time colour assignment.
  let count = atomicLoad(&solver_ws[deg_idx(bi)]);
  if (count <= 64u) {
    let first = CSR_BASE_U32 + atomicLoad(&solver_ws[off_idx(bi)]);
    for (var j = 0u; j < count; j++) {
      let key = atomicLoad(&solver_ws[first + j]);${cfg.hasJointRows ? `
      if ((key >> 30u) != 0u) { continue; }` : ''}
      atomicStore(&solver_ws[first + j], ((key & 0x400000u) << 7u) | (key & 0x3fffffu));
    }
  }
}
` : ''}
@compute @workgroup_size(64)
fn color_round_eval(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  let nb_total = params.counts0.x;
  if (bi >= nb_total || !is_body_dynamic(bi)) { return; }

  let round_id = pass_params.x;
${multiLaneRigid || smallBook ? `  // Alternate input and output. The first round reads col and
  // writes ncol. The rigid batch did this while counting degrees.
  let odd = (round_id & 1u) != 0u;
  let src = select(col_idx(0u), ncol_idx(0u), odd);
  let dst = select(ncol_idx(bi), col_idx(bi), odd);
  let my_col = atomicLoad(&solver_ws[src + bi]);` : `  let my_col = atomicLoad(&solver_ws[col_idx(bi)]);
  let src = col_idx(0u);
  let dst = ncol_idx(bi);`}
  // Fixed priority DAG across all rounds of a step for guaranteed conflict-free Jones-Plassmann independent sets!
  let seed = params.counts1.y * 17u + 1u;

  // Round 0 keeps compact, conflict-free colours from the last step.
  if (round_id == 0u) {${orderedContacts ? `
    restore_contact_tags(bi);` : ''}
    if (my_col >= MAX_COL_IDX) {
      atomicStore(&solver_ws[ncol_idx(bi)], 0xffffffffu);
      return;
    }
    let my_p = body_prio(bi, seed);
    let start = atomicLoad(&solver_ws[off_idx(bi)]);
    let deg = atomicLoad(&solver_ws[deg_idx(bi)]);
    let end = min(start + deg, MAX_ADJ_ITEMS);
    // A disappearing edge may leave a body stranded in a high colour.
    // Re-enter the parallel greedy rounds if a lower colour is available.
    // Moving into the gap immediately could create another conflict.
    var used = 0u;
    var drop = false;
    for (var k = start; k < end && !drop; k = k + 1u) {
      let item = atomicLoad(&solver_ws[CSR_BASE_U32 + k]);${multiLaneRigid ? `
      k += patch_length(item) - 1u;` : ''}
      for (var t = 0u; t < item_terms(item) && !drop; t = t + 1u) {
        let other = item_other(bi, item, t, true);
        if (other == 0xffffffffu) { continue; }
        let prior = atomicLoad(&solver_ws[col_idx(other)]);
        if (prior < my_col) { used |= 1u << prior; }
        drop = prior == my_col && outranks(other, bi, my_p, seed);
      }
    }
    let gap = used != (1u << my_col) - 1u;
    ${cfg.smallRigid ? `// Preserve the order of a two-colour pressure solve when a
    // neighbour briefly lifts. Isolated bodies can return to colour zero.
    drop = drop || (gap && (my_col > 1u || deg == 0u));` : 'drop = drop || gap;'}
    atomicStore(&solver_ws[ncol_idx(bi)], select(my_col, 0xffffffffu, drop));
    return;
  }

  // Rounds 1..R = COLOR_ROUND: already-colored bodies keep their color; uncolored local priority maxima take the
  // lowest free color
  if (my_col != 0xffffffffu) {
    atomicStore(&solver_ws[dst], my_col);
    return;
  }

  let my_p = body_prio(bi, seed);
  let start = atomicLoad(&solver_ws[off_idx(bi)]);
  let deg = atomicLoad(&solver_ws[deg_idx(bi)]);
  let end = min(start + deg, MAX_ADJ_ITEMS);

  // multi-lane rows hold contacts only, and their flags say which side is dynamic
  var used_mask = 0u;
  for (var k = start; k < end; k = k + 1u) {
    let item = atomicLoad(&solver_ws[CSR_BASE_U32 + k]);${multiLaneRigid ? `
    k += patch_length(item) - 1u;` : ''}
    for (var t = 0u; t < item_terms(item); t = t + 1u) {
      let other = item_other(bi, item, t, ${multiLaneRigid});
      if (other == 0xffffffffu) { continue; }
      let oc = atomicLoad(&solver_ws[src + other]);
      if (oc == 0xffffffffu) {
        if (outranks(other, bi, my_p, seed)) {
          atomicStore(&solver_ws[dst], 0xffffffffu);
          return;
        }
      } else if (oc < MAX_COL_IDX) {
        used_mask = used_mask | (1u << oc);
      }
    }
  }

  let free_mask = (~used_mask) & FREE_COL_MASK;
  let next_c = select(MAX_COL_IDX, countTrailingZeros(free_mask), free_mask != 0u);
  atomicStore(&solver_ws[dst], next_c);
}

@compute @workgroup_size(64)
fn color_round_commit(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_body_dynamic(bi)) { return; }
  ${multiLaneRigid ? 'if (atomicLoad(&solver_ws[col_idx(bi)]) != 0xffffffffu) { return; }' : ''}
  let nc = atomicLoad(&solver_ws[ncol_idx(bi)]);
  atomicStore(&solver_ws[col_idx(bi)], nc);
}

// ---------------------------------------------------------------------------
// Per-Color Bucket Compaction + Indirect Dispatch Generation
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn count_color_buckets(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (!needs_local_sweep(bi)) { return; }${multiLaneRigid ? `
  expand_manifolds(bi);` : ''}
  ${wideContacts || (!multiLaneRigid && !hasModes && !orderedContacts) ? `let e0 = atomicLoad(&solver_ws[off_idx(bi)]);
  let e1 = min(atomicLoad(&solver_ws[cur_idx(bi)]), MAX_ADJ_ITEMS);
  let deg = select(0u, e1 - e0, e1 > e0);
  if (deg > 1u && deg <= 64u${rankRows ? ' && !rank_rows()' : ''}) {
    for (var i = 1u; i < deg; i = i + 1u) {
      let v = atomicLoad(&solver_ws[CSR_BASE_U32 + e0 + i]);${wideContacts ? `
      let other = contact_neighbour(v);` : ''}
      var j = i;
      loop {
        if (j == 0u) { break; }
        let vp = atomicLoad(&solver_ws[CSR_BASE_U32 + e0 + j - 1u]);
        ${wideContacts ? `let prev = contact_neighbour(vp);
        if (prev < other || (prev == other && vp <= v)) { break; }` : 'if (vp <= v) { break; }'}
        atomicStore(&solver_ws[CSR_BASE_U32 + e0 + j], vp);
        j = j - 1u;
      }
      atomicStore(&solver_ws[CSR_BASE_U32 + e0 + j], v);
    }
  }` : ''}
  let c = min(atomicLoad(&solver_ws[col_idx(bi)]), MAX_COL_IDX);
  atomicAdd(&solver_ws[16u + c], 1u);
}

${WGSL_COLOUR_LANES}

@compute @workgroup_size(1)
fn prepare_color_offsets_and_indirect() {
  var running = 0u;
  for (var c = 0u; c < 32u; c = c + 1u) {
    let cnt = atomicLoad(&solver_ws[16u + c]);
    atomicStore(&solver_ws[48u + c], running);
    atomicStore(&solver_ws[80u + c], running);
    running = running + cnt;

    let lanes = ${multiLaneRigid
      ? 'select(select(select(1u, 2u, cnt < 65536u), 4u, cnt < 22528u), 8u, cnt < 512u)'
      : `colour_lanes(cnt, ${lanes}u)`};
    let raw_groups = select(0u, (cnt * lanes + 63u) / 64u, cnt > 0u);
    let groups = select(raw_groups, select(0u, 1u, cnt > 0u), c == MAX_COL_IDX);
    let slot_base = (${INDIRECT_COLOR_BASE_SLOT}u + c) * 4u;
    if (groups == 0u) {
      indirect_args[slot_base + 0u] = 0u;
      indirect_args[slot_base + 1u] = 0u;
      indirect_args[slot_base + 2u] = 0u;
      indirect_args[slot_base + 3u] = 0u;
    } else {
      let gx = select(32768u, groups, groups <= 65535u); // rows of 32768, as flat_id assumes
      let gy = select((groups + 32767u) / 32768u, 1u, groups <= 65535u);
      indirect_args[slot_base + 0u] = gx;
      indirect_args[slot_base + 1u] = gy;
      indirect_args[slot_base + 2u] = 1u;
      indirect_args[slot_base + 3u] = cnt;
    }
  }
}

@compute @workgroup_size(64)
fn scatter_color_buckets(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (!needs_local_sweep(bi)) { return; }
  let c = min(atomicLoad(&solver_ws[col_idx(bi)]), MAX_COL_IDX);
${groupColors ? `  // In the busiest buckets preserve the ordering of nearby bodies.
  // Prefix only lanes of the same colour. Other buckets still reserve
  // one slot per body, including the serial overflow bucket.
  var pos = 0u;
  for (var g = 0u; g < 2u; g++) {
    if (c == g) {
      let count = subgroupAdd(1u);
      let offset = subgroupExclusiveAdd(1u);
      var first = 0u;
      if (subgroupElect()) { first = atomicAdd(&solver_ws[80u + c], count); }
      pos = subgroupBroadcastFirst(first) + offset;
    }
  }
  if (c >= 2u) { pos = atomicAdd(&solver_ws[80u + c], 1u); }` :
  '  let pos = atomicAdd(&solver_ws[80u + c], 1u);'}
  atomicStore(&solver_ws[COLOR_LIST_U32 + pos], bi);
}
${multiLaneRigid ? `
// The first full sweep wrote a refinement flag over each body's spent
// adjacency cursor. The colour cursors now point one past their buckets.
// Fill the scratch colour array backwards, keeping the full lists for
// velocity-free projection. Overflow remains serial in its original order.
@compute @workgroup_size(64)
fn compact_refinements(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.y || atomicLoad(&solver_ws[cur_idx(bi)]) == 0u) { return; }
  let c = atomicLoad(&solver_ws[col_idx(bi)]);
  if (c >= MAX_COL_IDX) { return; }
  let pos = atomicSub(&solver_ws[80u + c], 1u) - 1u;
  atomicStore(&solver_ws[ncol_idx(pos)], bi);
}` : ''}
`;
  return smallBook ? `${smallBookCallables(code)}${smallBookWgsl({ ...cfg, rankRows, maskBodies, maskScan })}` : code;
}

// The per-item kernels the single-workgroup kernels below run; the colour round takes its round as a parameter.
function smallBookCallables(code) {
  const out = wgslCallableKernels(code, [
    'clear_adjacency', 'count_adjacency_contacts', 'color_round_eval', 'color_round_commit', 'count_color_buckets',
    'scatter_adjacency_contacts', 'scatter_color_buckets',
  ]);
  const swaps = [
    ['fn color_round_eval_at(bi: u32) {', 'fn color_round_eval_at(bi: u32, round_id: u32) {'],
    ['  let round_id = pass_params.x;\n', ''],
    ['color_round_eval_at(flat_id(wg, lid));', 'color_round_eval_at(flat_id(wg, lid), pass_params.x);'],
  ];
  return swaps.reduce((c, [from, to]) => {
    if (c.split(from).length !== 2) throw new Error(`smallBookCallables: expected one "${from}"`);
    return c.replace(from, to);
  }, out);
}

// Greedy colouring can stay entirely in one subgroup, or use a pair
// of shared colour arrays across the subgroups of a larger graph.
function maskedColours({ smallRigid, orderedContacts, subgroupScan }) {
  return /* wgsl */ `
  // A degree count records a snapshot of the old colours. Visit each
  // neighbour once to check conflicts and identify any lower vacancy.
  // The same priority order applies to all subsequent greedy rounds.
  let dynamic = tid < nb && is_body_dynamic(tid);
  let seed = params.counts1.y * 17u + 1u;
  let priority = body_prio(tid, seed);
  var col = MAX_COL_IDX;${subgroupScan ? `
  var adjacent = 0u;
  var higher = 0u;` : ''}
  if (dynamic) {
${orderedContacts ? '    restore_contact_tags(tid);\n' : ''}    let my_col = min(MAX_COL_IDX, previous_colour[tid]);
    var drop = my_col == MAX_COL_IDX;
    var lower = 0u;
    for (var word = 0u; word < MASK_WORDS; word++) {
      let mask = atomicLoad(&neighbours[tid * MASK_WORDS + word]);${subgroupScan ? '\n      adjacent = mask;' : ''}
      for (var bits = mask; bits != 0u; bits &= bits - 1u) {
        let other = 32u * word + countTrailingZeros(bits);
        let prior = previous_colour[other];
        if (prior < my_col) { lower |= 1u << prior; }
        if (outranks(other, tid, priority, seed)) {${subgroupScan ? '\n          higher |= 1u << other;' : ''}
          drop = drop || prior == my_col;
        }
      }
    }
    // Match round zero of the general graph, including its exception
    // for two-colour pressure solves when a contact briefly unloads.
    let gap = lower != (1u << my_col) - 1u;
    drop = drop || ${smallRigid ? '(gap && (my_col > 1u || atomicLoad(&solver_ws[deg_idx(tid)]) == 0u))' : 'gap'};
    col = select(my_col, 0xffffffffu, drop);${subgroupScan ? '' : `
    if (drop) { atomicMax(&pending_round, 1u); }
    colours[tid] = col;`}
  }
${subgroupScan ? `  if (tid < nb) {
    let bit = 1u << tid;
    var unset = subgroupOr(select(0u, bit, col == 0xffffffffu));
    for (var r = 1u; r < rounds && unset != 0u; r++) {
      // All lanes contribute the colours of the preceding round.
      var used = 0u;
      for (var k = 0u; k < MAX_COL_IDX; k++) {
        let peers = subgroupOr(select(0u, bit, col == k));
        if ((adjacent & peers) != 0u) { used |= 1u << k; }
      }
      if (col == 0xffffffffu && (higher & unset) == 0u) {
        let free = (~used) & FREE_COL_MASK;
        col = select(MAX_COL_IDX, countTrailingZeros(free), free != 0u);
      }
      unset = subgroupOr(select(0u, bit, col == 0xffffffffu));
    }
  }` : `  for (var r = 1u; r < rounds; r++) {
    // The uniform load synchronizes the preceding colour writes. Only
    // a vertex blocked by a higher-priority neighbour needs another round.
    if (workgroupUniformLoad(&pending_round) < r) { break; }
    if (dynamic) {
      let src = MASK_BODIES * ((r - 1u) & 1u);
      if (col == 0xffffffffu) {
        var blocked = false;
        var used = 0u;
        for (var word = 0u; word < MASK_WORDS; word++) {
          let mask = atomicLoad(&neighbours[tid * MASK_WORDS + word]);
          for (var bits = mask; bits != 0u; bits &= bits - 1u) {
            let other = 32u * word + countTrailingZeros(bits);
            let prior = colours[src + other];
            if (prior < MAX_COL_IDX) { used |= 1u << prior; }
            if (prior == 0xffffffffu && outranks(other, tid, priority, seed)) { blocked = true; }
          }
        }
        if (blocked) {
          atomicMax(&pending_round, r + 1u);
        } else {
          let free = (~used) & FREE_COL_MASK;
          col = select(MAX_COL_IDX, countTrailingZeros(free), free != 0u);
        }
      }
      colours[MASK_BODIES * (r & 1u) + tid] = col;
    }
  }`}
  if (dynamic) { atomicStore(&solver_ws[col_idx(tid)], col); }`;
}

// The device probe certifies contiguous blocks of 32 lanes, even if
// the hardware subgroup is wider. Keep the butterfly within each block
// and read at most three preceding partial sums from shared storage.
const WGSL_MASK_SCAN = /* wgsl */ `
  let degree = select(0u, atomicLoad(&solver_ws[deg_idx(tid)]), tid < nb);
  var offset = 0u;
  var partial = degree;
  for (var stride = 1u; stride < 32u; stride *= 2u) {
    let peer = subgroupShuffleXor(partial, stride);
    offset += select(0u, peer, (tid & stride) != 0u);
    partial += peer;
  }
  if (tid % 32u == 0u) { scan_sh[tid / 32u] = partial; }
  workgroupBarrier();
  if (tid < nb) {
    for (var block = 0u; block < tid / 32u; block++) { offset += scan_sh[block]; }
    if (tid + 1u == nb) { atomicStore(&solver_ws[1u], offset + degree); }
    atomicStore(&solver_ws[off_idx(tid)], offset);
    atomicStore(&solver_ws[cur_idx(tid)], offset);
  }`;

// Up to 512 bodies fit in one degree scan. Small contact graphs can
// also scatter both lists within this workgroup. Preserve the barrier
// between contact and joint rows and the existing ordering of each list.
function smallBookWgsl(cfg) {
  const { orderedContacts, multiLaneRigid, fusedGraph, subgroupScan, rankRows, maskBodies, maskScan } = cfg;
  // A full block scans two bodies per lane. For subgroup scans,
  // leave additional lanes available for parallel row scatter.
  const width = subgroupScan ? 128 : 256;
  return /* wgsl */ `
// clear_adjacency, both degree counts and the three scan kernels (the top scan of a single block leaves that block's
// offset 0 and the total in word 1)
fn build_adjacency(tid: u32) {
  let nb = params.counts0.x;
  for (var i = tid; i < max(nb, 32u); i = i + ${width}u) { clear_adjacency_at(i); }
  storageBarrier();
  let nc = ${multiLaneRigid ? 'manifold_count()' : 'atomicLoad(&solver_ws[0u])'};
  for (var ci = tid; ci < nc; ci = ci + ${width}u) { count_adjacency_contacts_at(ci); }
  let nj = max(params.counts0.w, params.counts1.x);
  for (var j = tid; j < nj; j = j + ${width}u) { add_joint_items(j, false); }
  storageBarrier();

${subgroupScan ? `  workgroupBarrier();
  // The device probe verified that the entire body list lies in
  // one subgroup in local ID order. Extra subgroups store no offsets.
  let degree = select(0u, atomicLoad(&solver_ws[deg_idx(tid)]), tid < nb);
  let offset = subgroupExclusiveAdd(degree);
  let total_degree = subgroupAdd(degree);
  if (tid == 0u) { atomicStore(&solver_ws[1u], total_degree); }
  if (tid < nb) {
    atomicStore(&solver_ws[off_idx(tid)], offset);
    atomicStore(&solver_ws[cur_idx(tid)], offset${rankRows ? ' + select(0u, degree, ranked_list(degree))' : ''});
  }` : maskScan ? WGSL_MASK_SCAN : `  let i0 = tid * 2u;
  let i1 = i0 + 1u;
  var v0 = 0u;
  if (i0 < nb) { v0 = atomicLoad(&solver_ws[deg_idx(i0)]); }
  var v1 = 0u;
  if (i1 < nb) { v1 = atomicLoad(&solver_ws[deg_idx(i1)]); }
  scan_sh[i0] = v0;
  scan_sh[i1] = v1;
  scan_shared(tid, 1u);
  if (i0 < nb) {
    atomicStore(&solver_ws[off_idx(i0)], scan_sh[i0]);
    atomicStore(&solver_ws[cur_idx(i0)], scan_sh[i0]);
  }
  if (i1 < nb) {
    atomicStore(&solver_ws[off_idx(i1)], scan_sh[i1]);
    atomicStore(&solver_ws[cur_idx(i1)], scan_sh[i1]);
  }`}
  if (tid == 0u) { atomicStore(&solver_ws[blk_idx(0u)], 0u); }${orderedContacts ? `
  storageBarrier();
  let total = atomicLoad(&solver_ws[1u]);
  for (var j = tid; j < total; j += ${width}u) {
    atomicStore(&solver_ws[CSR_BASE_U32 + j], 0xffffffffu);
  }` : ''}
}

fn build_colours(tid: u32) {
  let nb = params.counts0.x;
  let rounds = pass_params.x;${maskBodies && !subgroupScan && !maskScan ? '\n  workgroupBarrier();' : ''}
${maskBodies ? maskedColours(cfg) : `  // After an even number of rounds the persistent colour array
  // already contains the result. Copy at most once per step.
  for (var r = ${multiLaneRigid ? 1 : 0}u; r < rounds; r = r + 1u) {
    for (var bi = tid; bi < nb; bi = bi + ${width}u) { color_round_eval_at(bi, r); }
    storageBarrier();
  }${multiLaneRigid ? '' : `
  if ((rounds & 1u) != 0u) {
    for (var bi = tid; bi < nb; bi = bi + ${width}u) { color_round_commit_at(bi); }
    storageBarrier();
  }`}`}
  for (var bi = tid; bi < nb; bi = bi + ${width}u) { count_color_buckets_at(bi); }
  storageBarrier();
  if (tid < 32u) {
    // Counts above the overflow colour are zero, so their offsets are the total.
${maskScan ? `    let running = subgroupExclusiveAdd(atomicLoad(&solver_ws[16u + tid]));` : `    var running = 0u;
    for (var c = 0u; c < min(tid, MAX_COL_IDX + 1u); c = c + 1u) { running = running + atomicLoad(&solver_ws[16u + c]); }`}
    atomicStore(&solver_ws[48u + tid], running);
    atomicStore(&solver_ws[80u + tid], running);
  }
}

${fusedGraph ? `@compute @workgroup_size(${width})
fn adjacency_and_colour(@builtin(local_invocation_index) tid: u32) {
  build_adjacency(tid);
  storageBarrier();
  let nc = atomicLoad(&solver_ws[0u]);
  for (var ci = tid; ci < nc; ci += ${width}u) { scatter_adjacency_contacts_at(ci); }
  storageBarrier();
${cfg.singleRigid != null ? `  // Static endpoints never conflict. Keep the normal CSR ordering,
  // including the per-body sort on devices without subgroup ranks.
  if (tid == 0u) {
    let bi = ${cfg.singleRigid}u;
${orderedContacts ? '    restore_contact_tags(bi);\n' : ''}    atomicStore(&solver_ws[col_idx(bi)], 0u);
    count_color_buckets_at(bi);
    atomicStore(&solver_ws[COLOR_LIST_U32], bi);
  }
  if (tid < 32u) {
    atomicStore(&solver_ws[48u + tid], u32(tid != 0u));
    atomicStore(&solver_ws[80u + tid], 1u);
  }` : `  let nj = max(params.counts0.w, params.counts1.x);
  for (var j = tid; j < nj; j += ${width}u) { add_joint_items(j, true); }
  storageBarrier();
  build_colours(tid);
  storageBarrier();
  if (tid < params.counts0.x) { scatter_color_buckets_at(tid); }`}
}` : `@compute @workgroup_size(${width})
fn adjacency_small(@builtin(local_invocation_index) tid: u32) {
  build_adjacency(tid);
}

@compute @workgroup_size(${width})
fn colour_small(@builtin(local_invocation_index) tid: u32) {
  build_colours(tid);
}`}
`;
}
