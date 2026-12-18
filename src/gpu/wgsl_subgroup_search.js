// A 32-lane workgroup can keep a bounded octree frontier in registers. Eight
// groups of four lanes cover 64 cells, with two cells per lane. Interleave
// octants across groups on the first level so a thin overlap confined to
// one side can still use the entire frontier. Refine each group's best cell
// and retain the lower bound of everything left behind.
import { COUNTER_BNB_ACT, COUNTER_BNB_SEEDS, COUNTER_OVERFLOW, OV_BNB_SEEDS } from './wgsl_broadphase.js';

export const WGSL_FACE_PROBE = /* wgsl */ `
fn octant_sign(index: u32) -> vec3<f32> {
  return 2.0 * vec3<f32>(vec3<u32>(index, index >> 1u, index >> 2u) & vec3<u32>(1u)) - 1.0;
}

// Four radii along each of eight directions. The workgroup fallback
// compares these same samples in registers without subgroup shuffles.
fn face_probe(lane: u32, ia: u32, ib: u32, idA: u32, idB: u32,
              origin: vec4f, low: vec3f, extent: vec3f, basis: mat3x3f,
              ma: mat3x3f, mb: mat3x3f, ac: vec3f, bc: vec3f, time: f32) -> vec4f {
  let g = abs(transpose(basis) * normalize(params.gravity.xyz));
  let axis = nearest_axis(g);
  let uv = octant_sign(lane).xy;
  let dir = select(vec2f(uv.x + uv.y, uv.x - uv.y) * 0.5, uv, (lane & 4u) == 0u);
  // Center the rays on the moving body over a fixed support, or on
  // the upper body's projected center of mass in a stack.
  // Scale their positive and negative sides independently within
  // the overlap so an eccentric load retains supports on both sides.
  let ca = transpose(ma) * (body_props(ia).com_mass.xyz - ac);
  let cb = transpose(mb) * (body_props(ib).com_mass.xyz - bc);
  let com = select(ca, cb, dot(basis * (ca - cb), params.gravity.xyz) > 0. && ib < params.counts0.y);
  let range = 0.5 * extent;
  let center = low + range;
  let root = clamp((com - center) * (vec3f(1) - axis), -range, range);
  let direction = axis.zxy * dir.x + axis.yzx * dir.y;
  let r = 0.40 - 0.075 * f32(lane >> 3u);
  let probe = center + root + 2. * direction * (range - direction * root) * r;
  let a = eval_shape(idA, ac + ma * probe, vec4f(0), time);
  let b = eval_shape(idB, bc + mb * probe, vec4f(0), time);
  let score = max(a, b) - 0.0002 * r * origin.w;
  let point = origin.xyz + basis * probe;
  return vec4f(point, score);
}
`;

export function subgroupSearchWgsl(grid) {
  return /* wgsl */ `
@compute @workgroup_size(32)
fn narrow_bnb_search(wg: Wg, @builtin(local_invocation_index) lane: u32${grid ? '' : ', @builtin(num_workgroups) nwg: vec3<u32>'}) {
  let start = wg.wid.x + wg.wid.y * 32768u;
  let stride = ${grid ? `${grid}u` : 'max(nwg.x * nwg.y, 1u)'};
  let count = min(atomicLoad(&pair_ws[${COUNTER_BNB_ACT}u]), MAX_BNB_ACT);
  for (var i = start; i < count; i += stride) {
    let ctx = BNB_CTX_OFF + i * 28u;
    // Load the context coalesced, then broadcast from each lane's register.
    let row = bnb_scratch[ctx + min(lane, 27u)];
    let origin = subgroupBroadcast(row, 0u);
    let low = subgroupBroadcast(row, 1u);
    let extent = subgroupBroadcast(row, 2u);
    let rx = subgroupBroadcast(row, 3u);
    let ry = subgroupBroadcast(row, 4u);
    let rz = subgroupBroadcast(row, 5u);
    let ax = subgroupBroadcast(row, 6u);
    let ay = subgroupBroadcast(row, 7u);
    let az = subgroupBroadcast(row, 8u);
    let bx = subgroupBroadcast(row, 9u);
    let by = subgroupBroadcast(row, 10u);
    let bz = subgroupBroadcast(row, 11u);
    let ac = subgroupBroadcast(row, 12u);
    let bc = subgroupBroadcast(row, 13u);
    let idA = u32(subgroupBroadcast(row.w, 14u));
    let idB = u32(subgroupBroadcast(row.w, 15u));
    let pair = subgroupBroadcast(bitcast<vec4<u32>>(row), 26u);
    let config = vec4<u32>(subgroupBroadcast(row, 27u));
    let queue = pair.w;
    let cache = pair.z;
    let swept = (config.w & 2u) != 0u;
    let support = (config.w & 4u) != 0u;
    let carried = config.y;
    let band = rx.w;
    let basis = mat3x3<f32>(rx.xyz, ry.xyz, rz.xyz);
    let ma = mat3x3<f32>(ax.xyz, ay.xyz, az.xyz);
    let mb = mat3x3<f32>(bx.xyz, by.xyz, bz.xyz);

    // Don't collapse the frontier while a root cell is wide enough to
    // hide a separate feature. Subdivide it once more before reduction.
    // Periodically revisit the full set of children on moving contacts.
    // A carried patch can screen a second feature from the coarse search.
    let revisit = carried > 0u && ay.w >= 0.01 * origin.w &&
      (params.counts1.y + pair.x + pair.y) % 3u == 0u;
    let wide = max(extent.x, max(extent.y, extent.z)) > 6.0 * origin.w || revisit;
    var half = 0.25 * extent.xyz;
    let stride4 = 1u + ((params.counts1.y * 2u) & 6u);
    let octant = (lane >> 2u) ^ (((lane & 3u) * stride4) & 7u);
    // Stagger the three split planes. Resize both sides around each
    // plane, keeping the entire parent covered and each radius exact.
    let key = (params.counts1.y + pair.x * 17u + pair.y * 47u) * 0x9e3779b9u;
    // A deeper refinement resolves both sides of the patch. Keep the
    // root cells balanced so a change of IDs cannot bias the lever arms.
    let offset = select(unpack4x8snorm(key).xyz * 0.38, vec3f(0), support || config.x > 2u);
    let side = octant_sign(octant);
    half *= 1.0 - side * offset;
    var center = low.xyz + 0.5 * extent.xyz * (1.0 + offset) + side * half;
    let corner = octant_sign(lane & 3u);
    var upper = 1e30;
    var lower = rz.w;
    var value = 1e30;
    var seed = vec3<f32>(0.0);
    var deepest = 1e30;
    var deepest_seed = seed;
    var live = true;
    for (var level = 0u; level <= config.x; level++) {
      half *= 0.5;
      let coarse = half;
      let split = wide && level == 0u;
      if (split) { half *= 0.5; }
      let radius2 = 2.0 * length(half);
      var best = 1e30;
      var other = 1e30;
      var sum = 1e30;
      if (live) {
        for (var k = 0u; k < select(2u, 16u, split); k++) {
          let sign = corner + vec3<f32>(0.0, 0.0, 2.0 * f32(k & 1u));
          let p = center + sign * coarse + select(vec3<f32>(0.0), octant_sign(k >> 1u) * half, split);
          let da = eval_shape(idA, ac.xyz + ma * p, vec4<f32>(0.0), by.w) / az.w;
          let db = eval_shape(idB, bc.xyz + mb * p, vec4<f32>(0.0), by.w) / bx.w;
          let t = 2.0 * max(da, db);
          if (t < best) {
            other = best;
            best = t;
            sum = da + db;
            seed = p;
          } else {
            other = min(other, t);
          }
        }
      }
      if (best < deepest) { deepest = best; deepest_seed = seed; }
      upper = min(upper, subgroupMin(best));
      // T = 2 max(fA/LA, fB/LB) is 2-Lipschitz. Only a cell with
      // T(center) - 2 radius below the contact band can contain a witness.
      let limit = select(min(band, upper + ry.w), band, swept);
      let keep = best - radius2 <= limit;
      lower = min(lower, other - radius2);
      if (level == config.x || !subgroupAny(keep)) {
        lower = min(lower, best - radius2);
        let balanced = best <= 0.0 || best - sum <= 1.3 * radius2 + 0.02 * origin.w;
        value = select(1e30, mix(sum, best, 0.6), keep && balanced && sum <= limit + 0.55 * radius2);
        break;
      }
      // A strict ordering by distance then lane makes ties reproducible.
      var pick = (enc_f32(best) & 0xfffffffcu) | (lane & 3u);
      pick = min(pick, subgroupShuffleXor(pick, 1u));
      pick = min(pick, subgroupShuffleXor(pick, 2u));
      let source = (lane & ~3u) | (pick & 3u);
      center = subgroupShuffle(seed, source);
      half = subgroupShuffle(half, source);
      live = subgroupShuffle(best - radius2, source) <= limit;
      if (lane != source || !live) { lower = min(lower, best - radius2); }
    }
    let lb = subgroupMin(lower);
    let poseA = BodyPose(subgroupBroadcast(row, 20u), subgroupBroadcast(row, 21u), subgroupBroadcast(row, 22u), vec4<f32>(0.0));
    let poseB = BodyPose(subgroupBroadcast(row, 23u), subgroupBroadcast(row, 24u), subgroupBroadcast(row, 25u), vec4<f32>(0.0));
    var prior = vec3<f32>(0.0);
    if (lane < carried) {
      let header = cache * CACHE_STRIDE;
      let w = witness_start(header, bitcast<u32>(pair_cache[header].w)) + lane * WITNESS_STRIDE;
      prior = 0.5 * (body_world_pos(poseA) + q_rot(poseA.quat, pair_cache[w].xyz)
                   + body_world_pos(poseB) + q_rot(poseB.quat, pair_cache[w + 1u].xyz));
    }
    // A parent may sample a common interior that all its children's
    // centres miss. Preserve one such seed regardless of the final level.
    let winner = subgroupMin(select(32u, lane, deepest == upper));
    // The sample at the search time can be clear even when the
    // remaining travel crosses a fixed support. Give the best sample
    // a full polish before ruling out this speculative contact.
    let fast_fixed = max(pair.x, pair.y) >= params.counts0.y && ay.w > 0.2 * origin.w;
    let retain = lane == winner && (upper < 0.04 * origin.w || fast_fixed);
    if (retain) { seed = deepest_seed; value = upper; }
    let world = origin.xyz + basis * seed;
    let minsep = 0.07 * low.w;
    var sep2 = 1e30;
    for (var k = 0u; k < carried; k++) {
      let delta = world - subgroupShuffle(prior, k);
      sep2 = min(sep2, dot(delta, delta));
    }
    // Deepest basin first, then spread across the near-minimum band.
    var selected = vec3<f32>(0.0);
    var n = 0u;
    for (var k = 0u; k < select(config.z, 1u, support); k++) {
      // A nearby carried witness can be on the other side of a crease.
      // Always polish the deepest fresh seed independently.
      let valid = value < 1e29 && (k == 0u || sep2 >= minsep * minsep);
      let tier = select(0.0, 1.0, value <= min(band, upper + ry.w)) + select(0.0, 1.0, value <= 0.016 * origin.w);
      let spread = tier * dot(extent.xyz, extent.xyz) + sep2 - 0.45 * length(extent.xyz) * value;
      let rank = select(spread, select(-value, 1e30, retain), k == 0u);
      let score = select(-1e30, rank, valid);
      let win = subgroupMax(score);
      if (win < -1e29) { break; }
      let j = subgroupMin(select(32u, lane, score == win));
      let p = subgroupShuffle(world, j);
      if (lane == n) { selected = p; }
      n++;
      sep2 = min(sep2, dot(world - p, world - p));
    }
    if (support && n != 0u) {
      // A thin contact patch has many nearly equal minima. Retain
      // the deepest one, then sample across the patch in eight
      // directions. Prefer an outer point only for near ties. All
      // candidates still pass through the usual SDF witness polish.
      let central = subgroupBroadcast(selected, 0u);
      let probe = face_probe(lane, pair.x, pair.y, idA, idB, origin, low.xyz, extent.xyz,
                             basis, ma, mb, ac.xyz, bc.xyz, by.w);
      var score = probe.w;
      var point = probe.xyz;
      for (var j = 16u; j > 4u; j /= 2u) {
        let other = subgroupShuffleXor(score, j);
        let p = subgroupShuffleXor(point, j);
        if (other < score) { score = other; point = p; }
      }
      let d = length(point - central);
      let closest = subgroupMin(d);
      let replace = subgroupMin(select(32u, lane, d == closest));
      selected = select(point, central, lane == replace);
      n = 8u;
    }
    let total = n + carried;
    var first = 0u;
    if (lane == 0u) {
      if (total > 0u) { first = atomicAdd(&pair_ws[${COUNTER_BNB_SEEDS}u], total); }
      if (total == 0u || first + total > params.counts1.z) {
        bnb_scratch[queue * 2u] = vec4<f32>(0.0);
        if (total > 0u) {
          atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_BNB_SEEDS}u);
        } else if (!swept) {
          record_empty_bnb_cache(pair.x, poseA, pair.y, poseB, cache, lb, band);
        }
      } else {
        var normal = 0.0;
        if (cache != EMPTY_U32) { normal = pair_cache[cache * CACHE_STRIDE + 3u].w; }
        let packed = seed_range(first, total, config.w);
        bnb_scratch[queue * 2u] = bitcast<vec4<f32>>(vec4<u32>(pair.xy, cache, packed));
        bnb_scratch[queue * 2u + 1u] = vec4<f32>(bz.w, lb, select(upper, ac.w, swept), normal);
      }
    }
    let base = subgroupBroadcast(first, 0u);
    let point = select(selected, subgroupShuffle(prior, (lane - n) & 31u), lane >= n);
    if (lane < total && base + total <= params.counts1.z) {
      let tag = queue | (select(0u, lane - n + 1u, lane >= n) << 26u);
      bnb_scratch[BNB_SEED_OFF + 4u * (base + lane)] = vec4<f32>(point, bitcast<f32>(tag));
    }
  }
}
`;
}
