// Free-island momentum projection and energy cap.
//
// Islands are the connected groups of dynamic bodies joined by this step's contact rows and joints. An island is
// - HARD-ANCHORED when something outside it can do work on it or store energy: a member touches a kinematic or driven
//   body, or is driven, moded, world-pinned, motor-driven or parametric, or in a coordinate coupling;
// - STATIC-ANCHORED when it is not hard-anchored and some member touches a static body;
// - FREE otherwise.
//
// 1. Momentum projection (after the solve, before velocity recovery). Contact impulses inside a free island sum to zero,
//    so the island's mass-weighted displacement from its contact-free prediction must vanish: sum_i m_i d_i = 0, where
//    d_i is body i's centre-of-mass displacement from its predicted pose. Coloured Gauss-Seidel does not get there with
//    stiff rows: the first-updated body of a stiff contact takes most of the correction, and the island's common
//    translation is a near-null mode of the stiff system that converges at about m / (h^2 k) per sweep. It shows as
//    momentum made at an impact (one gyroid pair: 19 % of a body's momentum in the step the walls meet, sign set by the
//    colour order). Every body of the island is translated by -sum(m d) / sum(m). A common translation changes no gap
//    inside the island, so the solved rows are untouched; only the spurious common motion goes.
//    Parallel frictionless static rows leave two translations free. Project the correction and the velocity used
//    as the origin of the energy cap onto their tangent plane. Any other external row disables this projection.
//
// 2. Energy cap (after velocity recovery), for free and static-anchored islands with passive rows. The step projects the
//    contact-free prediction onto the linearized rows, which hold at the start pose; that projection is non-expansive in
//    the mass metric, and rows without restitution (static partners included) can only take kinetic energy out. A solve
//    that ends with more kinetic energy than the prediction has made energy: an infeasible stiff row set whose
//    multipliers grew without bound did this (interlocked gyroids struck at 26 mm per step left at 50-500 m/s; a shaken
//    torus chain hanging from a static link whipped to 40 m/s behind a 2 m/s handle). The excess is removed by scaling
//    velocities back to the predicted energy: about the island's mean velocity for a free island (measured in its
//    centre-of-mass frame, momentum kept; after the projection its momentum equals the predicted one because velocity
//    recovery is linear in d), about rest for a static-anchored one. A converged solve never triggers it.
//    For passive rigid islands on fixed supports also charge the actual change in gravitational potential. A contact
//    correction can lift the COM even when the kinetic energy never exceeded that of the free prediction.
//
// Determinism: union-find splices paths toward lower indices with atomicMin, so every island ends rooted
// at its smallest body index whatever the thread order. Island sums are fixed-point integer atomics with a per-island
// power-of-two scale from the island's largest term (atomicMax on the float bits) and size, so no sum depends on the
// order of the additions.
import { WGSL_COMMON, unionFindWgsl } from './wgsl_common.js';
import { WGSL_MANIFOLDS } from './wgsl_broadphase.js';
import { WGSL_IDS, wgslBindings, wgslCallableKernels } from './wgsl_bindings.js';
import { WGSL_RIGID_RECOVERY } from './wgsl_predictor.js';

export const ISLAND_WORDS_PER_BODY = 17;
export const RIGID_ISLAND_WORDS_PER_BODY = ISLAND_WORDS_PER_BODY + 3;

// A frictionless wall leaves two free translations. The projection
// and gravity reductions then run simultaneously, so they need
// separate sums, the incoming energy and budget per member and
// the common wall normal.
export function islandWordsPerBody(rigidRecovery, freeSliding) {
  if (!rigidRecovery) return ISLAND_WORDS_PER_BODY;
  return RIGID_ISLAND_WORDS_PER_BODY + (freeSliding ? 9 : 0);
}

function islandLayoutWgsl(islandStride, freeSliding, rigidRecovery, postBeforeIslands = false) {
  return /* wgsl */ `
const NS: u32 = ${islandStride}u;
const ANCH: u32 = 1u;      // hard anchor
const JOINTED: u32 = 4u;
const SANCH: u32 = 8u;     // touches a static body
const PASSIVE_TREE: u32 = 16u;
const BLOCK_SLIDE: u32 = 32u;

fn i_parent(i: u32) -> u32 { return 0u * NS + i; }
fn i_flags(i: u32) -> u32 { return 1u * NS + i; }
fn i_cnt(i: u32) -> u32 { return 2u * NS + i; }
fn i_maxd(i: u32) -> u32 { return 3u * NS + i; }   // largest |m d| component
fn i_maxm(i: u32) -> u32 { return 4u * NS + i; }   // largest mass
fn i_maxp(i: u32) -> u32 { return 5u * NS + i; }   // largest |m v_pred| component
fn i_maxk(i: u32) -> u32 { return 6u * NS + i; }   // largest relative kinetic energy term
fn i_root(i: u32) -> u32 { return 7u * NS + i; }
fn i_sum(i: u32, k: u32) -> u32 { return (8u + k) * NS + i; }   // 0..2 sum m d, 3 sum m, 4..6 sum m v_pred
fn i_ke(i: u32, k: u32) -> u32 { return (15u + k) * NS + i; }   // 0 after, 1 predicted
// The extra displacement vector follows both energy counters in the rigid workspace.
const POST_SUM: u32 = ${ISLAND_WORDS_PER_BODY - 8}u;
${rigidRecovery ? `const BUDGET: u32 = POST_SUM + ${freeSliding ? '3u' : '0u'};
// A fixed support without free sliding leaves the island mass and
// momentum sums unused. The first two words hold the incoming energy
// of the island, the third holds the term for each member.
const INITIAL: u32 = ${freeSliding ? 'BUDGET + 6u' : '3u'};
${freeSliding ? `const PLANE: u32 = BUDGET + 2u;
fn i_budget(i: u32) -> u32 { return i_sum(i, PLANE + 3u); }` :
  '// Without sliding, a fixed support has no free displacement.\nfn i_budget(i: u32) -> u32 { return i_maxd(i); }'}` : ''}

fn is_dyn(bi: u32) -> bool { return ((body_props(bi).info.y >> 16u) & 0xffu) == 0u && body_props(bi).com_mass.w > 0.0; }

// Choose a power of two with |term| * count * scale <= 2^29. Normalize
// before multiplying by the count, since the unscaled sum need not fit
// in f32. Keep the scale itself normal even for a zero or tiny term.
fn fixed_scale(max_term: f32, cnt: u32) -> f32 {
  let term = frexp(max(max_term, 0x1p-97f));
  let total = frexp(term.fract * f32(max(cnt, 1u)));
  let e = term.exp + total.exp - select(0, 1, total.fract == 0.5);
  return ldexp(1.0, clamp(29 - e, -126, 126));
}

// A rigid island needs its mass and momentum even when the
// dynamic solve is exact. The post sweep can still move its members.
fn free_translation(r: u32) -> bool {
  let f = atomicLoad(&isl[i_flags(r)]);
  let free = (f & (ANCH | SANCH)) == 0u;
${freeSliding ? `  let sliding = (f & (ANCH | SANCH | JOINTED | PASSIVE_TREE | BLOCK_SLIDE)) == SANCH;
  if (sliding && ((f >> 6u) & (f >> 9u) & 7u) == 0u) { return true; }
` : ''}  return free && atomicLoad(&isl[i_cnt(r)]) >= 2u${rigidRecovery ? '' : ' && atomicLoad(&isl[i_maxd(r)]) != 0u'};
}

fn island_vec(r: u32, k0: u32, scale: f32) -> vec3<f32> {
  return vec3<f32>(
    f32(bitcast<i32>(atomicLoad(&isl[i_sum(r, k0)]))),
    f32(bitcast<i32>(atomicLoad(&isl[i_sum(r, k0 + 1u)]))),
    f32(bitcast<i32>(atomicLoad(&isl[i_sum(r, k0 + 2u)])))
  ) / scale;
}

fn island_mass(r: u32) -> f32 {
  let sm = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxm(r)])), atomicLoad(&isl[i_cnt(r)]));
  return f32(bitcast<i32>(atomicLoad(&isl[i_sum(r, 3u)]))) / sm;
}

fn add_fixed(slot: u32, x: f32, scale: f32) {
  atomicAdd(&isl[slot], bitcast<u32>(i32(round(x * scale))));
}

fn com_disp(bi: u32) -> vec3<f32> {
  let st = body_props(bi);
  var p = poses_curr[bi];
  let q = poses_pred[bi];
${postBeforeIslands ? `  // Measure momentum from the saved dynamic pose. The energy pass
  // will balance any additional displacement from post projection.
  if (q.home.w >= 0. && any(p.s != vec4f(0))) {
    p.delta = q.s;
    p.quat = p.s;
  }` : ''}
  // Home-relative: the current and predicted poses share this step's home.
  return (p.delta.xyz - q.delta.xyz) + (q_rot(p.quat, st.com_mass.xyz) - q_rot(q.quat, st.com_mass.xyz));
}

fn max3(v: vec3<f32>) -> f32 { return max(abs(v.x), max(abs(v.y), abs(v.z))); }
`;
}

// small: add the single-workgroup kernel for scenes of at most 512 bodies (see SMALL_BOOK_WGSL in wgsl_coloring.js)
export function buildIslandWgsl({
  bodyLayout, jointOffsetVec4, couplingOffsetVec4, hotStride, islandStride, multiLaneRigid,
  rigidRecovery = multiLaneRigid, small = false, freeSliding = false, postBeforeIslands = false,
}) {
  const code = /* wgsl */ `
${WGSL_COMMON}
${WGSL_IDS}

// multiLane: the post sweeps rebuild poses from body_step's displacement-from-prediction, so the shift goes there too.
${wgslBindings(`U params, r body_static, r ${multiLaneRigid ? 'pair_ws_ro' : 'contacts_hot: array<vec4<u32>>'}, r scene_tables, ${postBeforeIslands ? 's' : 'r'} poses_pred, s poses_curr,
  s isl, r solver_ws_ro, r vels_pred${multiLaneRigid ? ', s body_step' : ''}`, bodyLayout)}
${multiLaneRigid ? WGSL_MANIFOLDS : ''}

const JOINT_OFF_V4: u32 = ${jointOffsetVec4}u;
const COUPLING_OFF_V4: u32 = ${couplingOffsetVec4}u;
const HOT_STRIDE: u32 = ${hotStride}u;

${islandLayoutWgsl(islandStride, freeSliding, rigidRecovery, postBeforeIslands)}

// Prescribed in part (driven coordinates, a program or kinematic path, a motor, a world pin, a free shape parameter) or
// carrying modes: not free.
fn intrinsic_anchor(bi: u32) -> bool {
  let st = body_props(bi);
  let driven = ((st.info.y >> 24u) & 0xffu) != 0u;
  let modes = ((st.info.y >> 8u) & 0xffu) != 0u;
  let prog = (st.info.w & 0xffffu) != 0u;
  // On a tree the joint classifies connections to the world. Internal
  // motors can do work (JOINTED disables the energy cap), but cannot
  // change the island's total linear momentum.
  let chain = ((st.info.w >> 27u) & 3u) != 0u;
  let flags = (st.info.w >> 16u) & select(0x7ffu, 0x7f9u, chain);
  return driven || modes || prog || flags != 0u;
}

${unionFindWgsl((i) => `isl[i_parent(${i})]`)}

fn com_vel_pred(bi: u32) -> vec3<f32> {
  let v = vels_pred[bi];
  return v.v.xyz + cross(v.w.xyz, q_rot(poses_pred[bi].quat, body_props(bi).com_mass.xyz));
}

@compute @workgroup_size(64)
fn island_init(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x) { return; }
  atomicStore(&isl[i_parent(bi)], bi);
  // The small rigid post pass can discover a secondary impact with
  // a fixed wall after the graph was built. Include its support here.
  let flags = ${postBeforeIslands ? 'select(0u, SANCH | BLOCK_SLIDE, poses_pred[bi].home.w > 0.)' : '0u'};
  atomicStore(&isl[i_flags(bi)], select(flags, ANCH, !is_dyn(bi) || intrinsic_anchor(bi)));
  atomicStore(&isl[i_cnt(bi)], 0u);
  atomicStore(&isl[i_maxd(bi)], 0u);
  atomicStore(&isl[i_maxm(bi)], 0u);
  atomicStore(&isl[i_maxp(bi)], 0u);${freeSliding ? '\n  atomicStore(&isl[i_ke(bi, 0u)], 0u); // temporary plane key' : ''}
}

// Every row joins its two dynamic bodies, and a row with a non-dynamic partner anchors the dynamic side, whatever its
// multiplier: a row at zero force can still push in the fixed-multiplier polish sweeps.
fn partner_anchor(bi: u32) -> u32 {
  if (bi >= params.counts0.x) { return ANCH; }
  let st = body_props(bi);
  // A static body only does no work if nothing about it moves: driven coordinates (a wave floor, a sliding hole),
  // modes, programs or special flags can push bodies, so such a body anchors its island hard and caps nothing.
  let is_static = ((st.info.y >> 16u) & 0xffu) == 2u && !intrinsic_anchor(bi);
  return select(ANCH, SANCH, is_static);
}

${freeSliding ? `// The energy sums are unused until after island_apply. Temporarily
// store one contact index + 1 per body, then per root. All normals
// must agree up to sign, including rows with zero current impulse.
fn wall_plane(key: u32) -> vec4f {
  return bitcast<vec4f>(contacts_hot[(key - 1u) * HOT_STRIDE + 2u]);
}

fn different(a: vec3f, b: vec3f) -> u32 {
  let bits = select(vec3u(0), vec3u(1, 2, 4), a != b);
  return bits.x | bits.y | bits.z;
}

fn merge_plane(i: u32, key: u32) {
  let plane = wall_plane(key);
  let old = atomicMax(&isl[i_ke(i, 0u)], key);
  var flags = select(0u, BLOCK_SLIDE, plane.w != 0.0);
  if (old != 0u) {
    // Test agreement componentwise on two grids offset by half a
    // cell. Analytic and refreshed gradients can straddle a boundary
    // even if they differ by one ulp. Each grid detects disagreement
    // independently of insertion order. Require at least one common
    // bin per component across the whole island.
    let n = wall_plane(old).xyz;
    let a = select(n, -n, dot(n, plane.xyz) < 0.0) * 262144.0;
    let b = plane.xyz * 262144.0;
    flags |= (different(round(a), round(b)) << 6u) | (different(trunc(a), trunc(b)) << 9u);
  }
  if (flags != 0u) { atomicOr(&isl[i_flags(i)], flags); }
}
` : ''}

@compute @workgroup_size(64)
fn island_hook_contacts(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let ci = flat_id(wg, lid);
${multiLaneRigid ? `  let m = read_manifold(ci);
  if (m.count == 0u) { return; }
  let a = m.a;
  let b = m.b;
  let dyn_a = (m.dynamic & 1u) != 0u;
  let dyn_b = (m.dynamic & 2u) != 0u;` : `  if (ci >= solver_ws_ro[0u]) { return; }
  let m = contacts_hot[ci * HOT_STRIDE];
  let packed = (m.x & 0x00800000u) != 0u;
  let a = select(m.x, m.x & 0x007fffffu, packed);
  let b = m.y;
  let fl = select(m.w, (m.x >> 24u) & 0xdfu, packed);
  let dyn_a = (fl & 64u) != 0u && a < params.counts0.x && is_dyn(a);
  let dyn_b = (fl & 128u) != 0u && b < params.counts0.x && is_dyn(b);`}
  if (dyn_a && dyn_b) {
    unite(a, b);
  } else if (dyn_a) {
    atomicOr(&isl[i_flags(a)], partner_anchor(b));
${freeSliding ? '    merge_plane(a, ci + 1u);\n' : ''}  } else if (dyn_b) {
    atomicOr(&isl[i_flags(b)], partner_anchor(a));
${freeSliding ? '    merge_plane(b, ci + 1u);\n' : ''}  }
}

@compute @workgroup_size(64)
fn island_hook_joints(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < params.counts0.w) {
    let ji = bitcast<vec4<i32>>(scene_tables[JOINT_OFF_V4 + idx * 10u + 0u]);
    let a_ok = ji.x >= 0 && is_dyn(u32(max(ji.x, 0)));
    let b_ok = ji.y >= 0 && is_dyn(u32(max(ji.y, 0)));
    let passive = ji.z <= 3 && ji.w == 8;
    let joint_flag = select(JOINTED, PASSIVE_TREE, passive);
    if (a_ok) { atomicOr(&isl[i_flags(u32(ji.x))], joint_flag); }
    if (b_ok) { atomicOr(&isl[i_flags(u32(ji.y))], joint_flag); }
    if (a_ok && b_ok) {
      unite(u32(ji.x), u32(ji.y));
    } else if (a_ok) {
      let kind = select(partner_anchor(u32(ji.y)), SANCH, ji.y < 0);
      atomicOr(&isl[i_flags(u32(ji.x))], select(ANCH, kind, passive));
    } else if (b_ok) {
      let kind = select(partner_anchor(u32(ji.x)), SANCH, ji.x < 0);
      atomicOr(&isl[i_flags(u32(ji.y))], select(ANCH, kind, passive));
    }
  }
  if (idx < params.counts1.x) {
    let cb = COUPLING_OFF_V4 + idx * 4u;
    let n_terms = bitcast<vec4<u32>>(scene_tables[cb + 0u]).x;
    let bu = bitcast<vec4<u32>>(scene_tables[cb + 1u]);
    let b_arr = array<u32, 4>(bu.x, bu.y, bu.z, bu.w);
    for (var t = 0u; t < min(n_terms, 4u); t = t + 1u) {
      if (b_arr[t] < params.counts0.x) { atomicOr(&isl[i_flags(b_arr[t])], ANCH); }
    }
  }
}

@compute @workgroup_size(64)
fn island_flatten(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_dyn(bi)) { return; }
  let r = find(bi);
  atomicStore(&isl[i_root(bi)], r);
  // Sums are addressed by root and first used in later dispatches.
  // Only one lane per component has to initialise them, even when
  // previously connected bodies have just split into separate islands.
  if (bi == r) {
    atomicStore(&isl[i_maxk(r)], 0u);
    for (var k = 0u; k < 7u; k++) { atomicStore(&isl[i_sum(r, k)], 0u); }
${freeSliding ? '' : '    atomicStore(&isl[i_ke(r, 0u)], 0u);\n'}    atomicStore(&isl[i_ke(r, 1u)], 0u);
  }
  let f = atomicLoad(&isl[i_flags(bi)]);
  if (f != 0u) { atomicOr(&isl[i_flags(r)], f); }
${freeSliding ? `  let key = atomicLoad(&isl[i_ke(bi, 0u)]);
  if (bi != r && key != 0u) { merge_plane(r, key); }` : ''}
  atomicAdd(&isl[i_cnt(r)], 1u);
  // Anchor flags only accumulate. Once the root has lost every free
  // translation, its displacement, mass and momentum scales are unused.
  // A late anchor can only leave extra work on earlier lanes. The count
  // and all energy reductions still include every member.
  if ((atomicLoad(&isl[i_flags(r)]) & ${freeSliding ? 'ANCH' : '(ANCH | SANCH)'}) != 0u) { return; }
  let m = body_props(bi).com_mass.w;
  atomicMax(&isl[i_maxd(r)], bitcast<u32>(m * max3(com_disp(bi))));
  atomicMax(&isl[i_maxm(r)], bitcast<u32>(m));
  atomicMax(&isl[i_maxp(r)], bitcast<u32>(m * max3(com_vel_pred(bi))));
}

@compute @workgroup_size(64)
fn island_sum(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_dyn(bi)) { return; }
  let r = atomicLoad(&isl[i_root(bi)]);
  if (!free_translation(r)) { return; }
  let cnt = atomicLoad(&isl[i_cnt(r)]);
  let sd = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxd(r)])), cnt);
  let sm = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxm(r)])), cnt);
  let sp = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxp(r)])), cnt);
  let m = body_props(bi).com_mass.w;
  var md = m * com_disp(bi);
  var mv = m * com_vel_pred(bi);
${freeSliding ? `  if ((atomicLoad(&isl[i_flags(r)]) & SANCH) != 0u) {
    let normal = wall_plane(atomicLoad(&isl[i_ke(r, 0u)])).xyz;
    md -= normal * dot(normal, md);
    mv -= normal * dot(normal, mv);
  }` : ''}
  add_fixed(i_sum(r, 0u), md.x, sd);
  add_fixed(i_sum(r, 1u), md.y, sd);
  add_fixed(i_sum(r, 2u), md.z, sd);
  add_fixed(i_sum(r, 3u), m, sm);
  add_fixed(i_sum(r, 4u), mv.x, sp);
  add_fixed(i_sum(r, 5u), mv.y, sp);
  add_fixed(i_sum(r, 6u), mv.z, sp);
}

@compute @workgroup_size(64)
fn island_apply(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_dyn(bi)) { return; }
  let r = atomicLoad(&isl[i_root(bi)]);
${freeSliding && rigidRecovery ? `  if (bi == r && (atomicLoad(&isl[i_flags(r)]) & SANCH) != 0u && free_translation(r)) {
    let n = bitcast<vec3u>(wall_plane(atomicLoad(&isl[i_ke(r, 0u)])).xyz);
    atomicStore(&isl[i_sum(r, PLANE)], n.x);
    atomicStore(&isl[i_sum(r, PLANE + 1u)], n.y);
    atomicStore(&isl[i_sum(r, PLANE + 2u)], n.z);
  }
` : ''}${freeSliding ? '  atomicStore(&isl[i_ke(bi, 0u)], 0u);\n' : ''}  if (!free_translation(r)) { return; }
  let M = island_mass(r);
  if (!(M > 0.0)) { return; }
  let sd = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxd(r)])), atomicLoad(&isl[i_cnt(r)]));
  let shift = -island_vec(r, 0u, sd) / M;
  var p = poses_curr[bi];
  p.delta = vec4<f32>(p.delta.xyz + shift, p.delta.w);
  poses_curr[bi] = p;
  ${postBeforeIslands ? `if (poses_pred[bi].home.w >= 0. && any(p.s != vec4f(0))) {
    let d = poses_pred[bi].s;
    poses_pred[bi].s = vec4f(d.xyz + shift, d.w);
  }` : ''}
  ${multiLaneRigid ? 'let bs2 = body_step[bi * 4u + 2u];\n  body_step[bi * 4u + 2u] = vec4<f32>(bs2.xyz + shift, bs2.w);' : ''}
}
`;
  if (!small) return code;
  const kernels = ['island_init', 'island_hook_contacts', 'island_hook_joints', 'island_flatten', 'island_sum', 'island_apply'];
  return /* wgsl */ `${wgslCallableKernels(code, kernels)}
// The six island kernels as one workgroup, each stage the same function on the same items.
@compute @workgroup_size(256)
fn island_small(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let nb = params.counts0.x;
  for (var bi = tid; bi < nb; bi = bi + 256u) { island_init_at(bi); }
  storageBarrier();
  let nc = ${multiLaneRigid ? 'manifold_count()' : 'solver_ws_ro[0u]'};
  for (var ci = tid; ci < nc; ci = ci + 256u) { island_hook_contacts_at(ci); }
  storageBarrier();
  let nj = max(params.counts0.w, params.counts1.x);
  for (var j = tid; j < nj; j = j + 256u) { island_hook_joints_at(j); }
  storageBarrier();
  for (var bi = tid; bi < nb; bi = bi + 256u) { island_flatten_at(bi); }
  storageBarrier();
  for (var bi = tid; bi < nb; bi = bi + 256u) { island_sum_at(bi); }
  storageBarrier();
  for (var bi = tid; bi < nb; bi = bi + 256u) { island_apply_at(bi); }
}
`;
}

const WGSL_KINETIC = /* wgsl */ `
fn com_vel(v: BodyVel, p: BodyPose, st: BodyStatic) -> vec3<f32> {
  return v.v.xyz + cross(v.w.xyz, q_rot(p.quat, st.com_mass.xyz));
}

fn rel_ke(st: BodyStatic, v: BodyVel, p: BodyPose, vbar: vec3<f32>) -> f32 {
  let dv = com_vel(v, p, st) - vbar;
  let wp = q_rot_inv(q_mul(p.quat, st.q_principal), v.w.xyz);
  return 0.5 * st.com_mass.w * dot(dv, dv) + 0.5 * dot(st.eig_mu.xyz * wp, wp);
}

fn scaled_velocity(st: BodyStatic, p: BodyPose, old: BodyVel, vbar: vec3f, s: f32) -> BodyVel {
  var v = old;
  let rc = q_rot(p.quat, st.com_mass.xyz);
  let vc = vbar + s * (com_vel(v, p, st) - vbar);
  let w = s * v.w.xyz;
  v.v = vec4<f32>(vc - cross(w, rc), v.v.w);
  v.w = vec4<f32>(w, v.w.w);
  return v;
}
`;

function rigidKinematics(multiLaneRigid) {
  return /* wgsl */ `
fn recover_rigid(bi: u32, st: BodyStatic, pose_n: BodyPose, pose_p: BodyPose, vel_p: BodyVel) -> BodyVel {
  // The pressure solve stores the outgoing velocity in the unused
  // rigid mode slot. Travel before impact contributes no rebound.
  // A pivot also carries a new angular velocity in the current pose.
  if (pose_p.home.w == -2.) { return BodyVel(vec4f(pose_p.s.xyz, 0), pose_n.s, vec4f(0)); }
${multiLaneRigid ? `  if (pose_p.home.w < 0.) { return BodyVel(vec4f(pose_p.s.xyz, 0), vec4f(vel_p.w.xyz, 0), vec4f(0)); }
  let dc = pose_n.delta.xyz - pose_p.delta.xyz;` :
  '  let dc = (pose_n.delta.xyz - pose_p.delta.xyz) - normalize(params.gravity.xyz) * pose_n.home.w;'}
  // A fused multiply-add in q * conj(q) can otherwise create spin
  // during a torque-free fall at constant orientation.
  let dtheta = select(q_diff_world(pose_n.quat, pose_p.quat), vec3f(0), all(pose_n.quat == pose_p.quat));
  if (dot(dc, dc) < 1e-26 && dot(dtheta, dtheta) < 1e-26) { return vel_p; }
  let inv_dt = params.inv_dt;
  let g_vec = params.gravity.xyz;
  let g_len2 = dot(g_vec, g_vec);
  let vel_0 = vels_curr[bi];
  var w_grav_next = 1.0;
  var vn = vec3<f32>(0.0);
  var wn = vel_p.w.xyz + dtheta * inv_dt;
${WGSL_RIGID_RECOVERY}
  // Preserve the size of this impact for the next swept query.
  return BodyVel(vec4<f32>(vn, w_grav_next), vec4<f32>(wn, length(dc)), vec4<f32>(0.0));
}

fn projected_velocity(bi: u32, st: BodyStatic, p: BodyPose, q: BodyPose) -> BodyVel {
  // Recover from the dynamic pose. A post rotation changes the
  // offset from the body origin to its COM. Carry the COM velocity
  // unchanged and evaluate the energy cap in the final orientation.
${multiLaneRigid ? '' : '  poses_curr[bi].home.w = 0.;\n'}  var solved = p;
  let projected = q.home.w >= 0. && any(p.s != vec4f(0));
  if (q.home.w == -2.) { poses_curr[bi].s = vec4f(0); }
  if (projected) {
    solved.delta = vec4f(q.s.xyz, p.delta.w);
    solved.quat = p.s;
    poses_curr[bi].s = vec4f(0);
  }
  var v = recover_rigid(bi, st, solved, q, vels_pred[bi]);
  if (projected) {
    let dr = q_rot(solved.quat, st.com_mass.xyz) - q_rot(p.quat, st.com_mass.xyz);
    v.v = vec4f(v.v.xyz + cross(v.w.xyz, dr), v.v.w);
  }
  return v;
}

fn supported_budget(bi: u32, st: BodyStatic, p: BodyPose, q: BodyPose, vbar: vec3f) -> vec2f {
  let prev = poses_prev[bi];
  let travel = (p.delta.xyz - prev.delta.xyz) +
               (q_rot(p.quat, st.com_mass.xyz) - q_rot(prev.quat, st.com_mass.xyz));
  // Undo just the gravitational kick. The free prediction also
  // includes the work done by an interactive grab, including torque.
  let g = params.gravity.xyz;
  // Measure work and kinetic energy in the same translating
  // frame. For a sliding island vbar is the free tangent velocity.
  let initial = rel_ke(st, vels_pred[bi], q, vbar + params.dt * g);
  return vec2f(initial, initial + st.com_mass.w * dot(g, travel - params.dt * vbar));
}

// A velocity cap can exhaust the available energy without undoing
// potential energy created by the position solve. When the total
// budget is negative, backtrack the island along the line between
// the old and trial COM positions. Leave free sliding translations
// alone. In this frame the work by gravity is linear in the fraction.
fn limit_rise(bi: u32, p: BodyPose, prev: BodyPose, cm: vec3f, mean: vec3f, fraction: f32) {
  let end_q = select(-p.quat, p.quat, dot(p.quat, prev.quat) >= 0.);
  // Do not lock an unstable pivot when the translational budget
  // vanishes. Retain at most half a milliradian beyond what the
  // line search allowed. This is at most 0.05% of a radius at the
  // surface. The COM work is unchanged by the choice of turn.
  let turn = 2. * length(end_q - prev.quat);
  // When the gravity kick spans a significant part of a feature,
  // even a tiny unbudgeted rotation can move a tip off a support.
  let angle = select(max(fraction, min(1., 5e-4 / max(1e-20, turn))), fraction, params.counts1.w >= 1u);
  let q = q_norm(mix(prev.quat, end_q, angle));
  let drive = params.dt * mean;
  let old = q_rot(prev.quat, cm);
  let step = (p.delta.xyz - prev.delta.xyz - drive) + (q_rot(p.quat, cm) - old);
  var d = prev.delta.xyz + drive + fraction * step + (old - q_rot(q, cm));
${multiLaneRigid ? `  // A gravitational line search can strand a compressed support
  // at zero kinetic energy. Keep the part of the rejected ascent
  // which recovers its prior overlap. Do not credit the kinetic
  // budget or allow any extra rotation.
  let release = -poses_pred[bi].s.w;
  if (release > 0. && poses_pred[bi].home.w >= 0. && dot(params.gravity.xyz, params.gravity.xyz) > 1e-12) {
    let up = -normalize(params.gravity.xyz);
    d += up * min(release, max(0., (1. - fraction) * dot(up, step)));
  }` : ''}
  poses_curr[bi].delta = vec4f(d, p.delta.w);
  poses_curr[bi].quat = q;
}

`;
}

// With one passive rigid body and only fixed, frictional walls, the
// island is either in free flight or supported. The total CSR degree
// counts actual rows, excluding unused slots in carried manifolds.
// Both kinetic energies and the signed work are already scalar totals.
function singleBodyEnergy(bodyLayout, bi) {
  return /* wgsl */ `
${WGSL_COMMON}
${wgslBindings('U params, r body_static, s poses_curr, r poses_pred, s vels_curr, r vels_pred, r solver_ws_ro, r poses_prev', bodyLayout)}
${WGSL_KINETIC}
${rigidKinematics(false)}

@compute @workgroup_size(1)
fn energy_small() {
  let bi = ${bi}u;
  let p = poses_curr[bi];
  let q = poses_pred[bi];
  let st = body_props(bi);
  var v = projected_velocity(bi, st, p, q);
  if (solver_ws_ro[1u] != 0u) {
    let rest = vec3f(0);
    let budget = supported_budget(bi, st, p, q, rest);
    let before = rel_ke(st, vels_pred[bi], q, rest);
    let available = min(before, max(0., budget.y));
    if (budget.y < 0.) {
      limit_rise(bi, p, poses_prev[bi], st.com_mass.xyz, rest, budget.x / (budget.x - budget.y));
    }
    let after = rel_ke(st, v, p, rest);
    if (after > available * 1.000005) {
      v = scaled_velocity(st, p, v, rest, sqrt(available / after));
    }
  }
  vels_curr[bi] = v;
}
`;
}

// Once the energy sum is complete the non-root endpoint owns both
// velocities of an isolated pair. All other islands retain the
// general cap. The modal slots are unused in a passive rigid batch.
const WGSL_PAIR_MOMENTUM = /* wgsl */ `
fn inertia_at(st: BodyStatic, q: vec4f) -> mat3x3f {
  let r = q_to_mat(q_mul(q, st.q_principal));
  let d = st.eig_mu.xyz;
  return mat3x3f(r[0]*d.x, r[1]*d.y, r[2]*d.z) * transpose(r);
}

fn pair_momentum(b: u32) {
  if (b >= params.counts0.x || !is_dyn(b)) { return; }
  let a = atomicLoad(&isl[i_root(b)]);
  if (a == b || atomicLoad(&isl[i_cnt(a)]) != 2u || !island_capped(a) ||
      (atomicLoad(&isl[i_flags(a)]) & SANCH) != 0u) { return; }
  let sa = body_props(a);
  let sb = body_props(b);
  let ma = sa.com_mass.w;
  let mb = sb.com_mass.w;
  let f = ma / (ma + mb);
  let m = mb * f;
  let pa = poses_pred[a];
  let pb = poses_pred[b];
  let va = vels_pred[a];
  let vb = vels_pred[b];
  let x0 = body_rel_pos(pa, pb) + q_rot(pa.quat, sa.com_mass.xyz) - q_rot(pb.quat, sb.com_mass.xyz);
  let ua = com_vel(va, pa, sa);
  let ub = com_vel(vb, pb, sb);
  let v0 = ua - ub;
  let wa = inertia_at(sa, pa.quat) * va.w.xyz;
  let wb = inertia_at(sb, pb.quat) * vb.w.xyz;
  let L = m * cross(x0, v0) + (wa + wb);
  let K = m * dot(v0, v0) + dot(wa, va.w.xyz) + dot(wb, vb.w.xyz);

  let ca = poses_curr[a];
  let cb = poses_curr[b];
  let da = q_rot(ca.quat, sa.com_mass.xyz);
  let db = q_rot(cb.quat, sb.com_mass.xyz);
  let x = body_rel_pos(ca, cb) + da - db;
  let ia = inertia_at(sa, ca.quat);
  let ib = inertia_at(sb, cb.quat);
  // The inertia of a common rotation includes orbital motion.
  // Scale before taking cofactors so small physical units cannot
  // underflow the determinant.
  let S = mat3x3f(vec3f(0,x.z,-x.y),vec3f(-x.z,0,x.x),vec3f(x.y,-x.x,0));
  let I = ia + ib + m * (transpose(S) * S);
  let scale = max(I[0].x, max(I[1].y, I[2].z));
  let A = I * (1. / scale);
  let B = mat3x3f(cross(A[1], A[2]), cross(A[2], A[0]), cross(A[0], A[1]));
  let det = dot(A[0], B[0]);
  if (det <= 1e-8) { return; }
  let inv = B * (1. / (det * scale));
  var va1 = vels_curr[a];
  var vb1 = vels_curr[b];
  let v = com_vel(va1, ca, sa) - com_vel(vb1, cb, sb);
  let l = m * cross(x, v) + ia * va1.w.xyz + ib * vb1.w.xyz;
  // Split off the minimum-energy motion with the specified angular
  // momentum. Scaling the orthogonal remainder preserves both P and L.
  let old = inv * l;
  let turn = inv * L;
  let dv = v - cross(old, x);
  let aw = va1.w.xyz - old;
  let bw = vb1.w.xyz - old;
  let budget = K - dot(L, turn);
  if (budget <= 0.) { return; }
  let actual = m * dot(dv, dv) + dot(aw, ia * aw) + dot(bw, ib * bw);
  // Sustained sliding on a smooth surface does no work. Require
  // consecutive, nearly tangential and consistent impulses against
  // the same endpoint. Never extrapolate across an impact or a
  // sudden change in the normal.
  let correction = v - v0;
  let prior = va.sdot.xyz - vb.sdot.xyz;
  let spread = length(correction - prior);
  let strength = length(correction);
  let sustained = va.sdot.w == f32(b + 1u) && vb.sdot.w == f32(a + 1u) &&
    min(sa.eig_mu.w, sb.eig_mu.w) == 0. && strength > 0. &&
    spread < 0.2 * strength && strength < 0.2 * length(v0) &&
    abs(dot(prior, v0)) < 0.1 * strength * length(v0);
  let gain = sqrt(budget / max(1e-30, actual));
  // In an inelastic projection the change of velocity cannot do
  // positive work on the outgoing motion in the admissible cone.
  let power = m * dot(v0, dv) + dot(wa, aw) + dot(wb, bw);
  let impact = clamp(power / max(1e-30, actual), 0., 1.);
  let t = select(min(impact, gain), gain, sustained && gain < 1.02);
  let un = cross(turn, x) + t * dv;
  let an = turn + t * aw;
  let bn = turn + t * bw;
  let dv1 = un - v0;
  va1.w = vec4f(an, va1.w.w);
  vb1.w = vec4f(bn, vb1.w.w);
  va1.v = vec4f(ua + (mb / (ma + mb)) * dv1 - cross(an, da), va1.v.w);
  vb1.v = vec4f(ub - f * dv1 - cross(bn, db), vb1.v.w);
  va1.sdot = vec4f((mb / (ma + mb)) * dv1, f32(b + 1u));
  vb1.sdot = vec4f(-f * dv1, f32(a + 1u));
  vels_curr[a] = va1;
  vels_curr[b] = vb1;
}
`;

export function buildIslandEnergyWgsl({
  bodyLayout, islandStride, small = false, multiLaneRigid = false, rigidRecovery = multiLaneRigid,
  freeSliding = false, singleRigid = null, freePairs = false,
}) {
  if (singleRigid != null) return singleBodyEnergy(bodyLayout, singleRigid);
  const code = /* wgsl */ `
${WGSL_COMMON}
${WGSL_IDS}

${wgslBindings(`U params, r body_static, ${rigidRecovery ? 's' : 'r'} poses_curr, r poses_pred, s vels_curr, r vels_pred, s isl` +
    (rigidRecovery ? ', r poses_prev' : ''), bodyLayout)}

${islandLayoutWgsl(islandStride, freeSliding, rigidRecovery)}

fn island_capped(r: u32) -> bool {
  let f = atomicLoad(&isl[i_flags(r)]);
  return (f & (ANCH | JOINTED)) == 0u && ((f & SANCH) != 0u || free_translation(r));
}

// Mean predicted velocity along the island's free translations.
fn mean_vel(r: u32) -> vec3<f32> {
  if (!free_translation(r)) { return vec3<f32>(0.0); }
  let sp = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxp(r)])), atomicLoad(&isl[i_cnt(r)]));
  return island_vec(r, 4u, sp) / max(island_mass(r), 1e-30);
}

${WGSL_KINETIC}

// With one fast body and many slow ones, rounding each scaled term
// to an integer can lose the entire contribution of the slow bodies.
// Retain 32 fractional bits. Each wrap of a low word contributes one
// carry, independent of invocation order. Readers run after the barrier.
fn add_energy(r: u32, scaled: vec2f) {
  let lo = vec2u(fract(scaled) * 0x1p32f);
  let old = vec2u(atomicAdd(&isl[i_parent(r)], lo.x), atomicAdd(&isl[i_sum(r, 2u)], lo.y));
  let hi = vec2u(scaled) + select(vec2u(0), vec2u(1), old + lo < old);
  atomicAdd(&isl[i_ke(r, 0u)], hi.x);
  atomicAdd(&isl[i_ke(r, 1u)], hi.y);
}

fn read_energy(r: u32) -> vec2f {
  let hi = vec2u(atomicLoad(&isl[i_ke(r, 0u)]), atomicLoad(&isl[i_ke(r, 1u)]));
  let lo = vec2u(atomicLoad(&isl[i_parent(r)]), atomicLoad(&isl[i_sum(r, 2u)]));
  return vec2f(hi) + vec2f(lo) * 0x1p-32f;
}
${rigidRecovery ? `
// A free island keeps its predicted COM. A fixed support can instead
// take up some or all of the gravitational impulse without doing work.
// Sum the available kinetic energy over the entire island in the
// same fixed-point units as read_energy.
fn needs_work_sum(r: u32) -> bool {
  return dot(params.gravity.xyz, params.gravity.xyz) > 0. && (atomicLoad(&isl[i_flags(r)]) & SANCH) != 0u;
}

fn add_signed(r: u32, field: u32, scaled: f32) {
  // One member may rise at the expense of another. Negate both
  // words with a borrow and clamp only after summing the island.
  let lo = u32(fract(abs(scaled)) * 0x1p32f);
  let hi = u32(abs(scaled));
  let low = select(lo, 0u - lo, scaled < 0.);
  let high = select(hi, 0u - hi - u32(lo != 0u), scaled < 0.);
  let old = atomicAdd(&isl[i_sum(r, field)], low);
  atomicAdd(&isl[i_sum(r, field + 1u)], high + u32(old + low < old));
}

fn add_budget(r: u32, scaled: f32) {
  add_signed(r, BUDGET, scaled);
}

fn read_signed(r: u32, field: u32) -> f32 {
  let hi = atomicLoad(&isl[i_sum(r, field + 1u)]);
  let lo = atomicLoad(&isl[i_sum(r, field)]);
  if (hi < 0x80000000u) { return f32(hi) + f32(lo) * 0x1p-32f; }
  return -f32(0u - hi - u32(lo != 0u)) - f32(0u - lo) * 0x1p-32f;
}

fn read_budget(r: u32) -> f32 {
  return max(0., read_signed(r, BUDGET));
}

${rigidKinematics(multiLaneRigid)}
` : ''}

@compute @workgroup_size(64)
fn energy_max(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_dyn(bi)) { return; }
  let r = atomicLoad(&isl[i_root(bi)]);
${rigidRecovery ? `  var p = poses_curr[bi];
  let q = poses_pred[bi];
  let st = body_props(bi);
  var work = 0.;
${multiLaneRigid ? `  if (params.counts1.w > 0u && q.home.w >= 0. && island_capped(r) && needs_work_sum(r)) {
    // A velocity-free projection can lift the whole stack enough to
    // exhaust its kinetic energy, even as an unsupported body tips.
    // Remove the upward part of that correction, preserving existing
    // overlap repair and the COM's dynamic displacement.
    let start = poses_prev[bi];
    let cm = st.com_mass.xyz;
    let g = length(params.gravity.xyz);
    let up = -params.gravity.xyz / g;
    let end = p.delta.xyz + q_rot(p.quat, cm);
    let dynamic = select(end, q.s.xyz + q_rot(p.s, cm), any(p.s != vec4f(0)));
    let lift = dot(up, (end - start.delta.xyz) - q_rot(start.quat, cm));
    let post = dot(up, end - dynamic);
    // A pivoting patch can only spend its allowance on the post
    // displacement. The dynamic ascent still costs kinetic energy.
    let allowed = select(lift, min(post, lift), params.counts1.w == 1u);
    let repair = max(0., min(allowed, -q.s.w));
    // At a fixed support the dynamic solve itself can add clearance.
    // Preserve the possible ballistic rise from incoming momentum.
    let vup = max(0., dot(com_vel(vels_pred[bi], q, st), up) + g * params.dt);
    let climb = vup * vup / (2. * g);
    let cap = 0.5 * g * params.dt * params.dt;
    let extra = select(0., min(cap, lift - climb), q.s.w > 0.);
    let trim = max(0., min(lift, max(post, extra)) - repair);
    p.delta = vec4f(p.delta.xyz - trim * up, p.delta.w);
    poses_curr[bi].delta = p.delta;
    // A required overlap repair does not consume kinetic energy.
    // A downward position correction does not release any either.
    work = g * st.com_mass.w * (repair + min(0., max(lift, post)));
  }
` : ''}  let v = projected_velocity(bi, st, p, q);
  vels_curr[bi] = v;` : ''}
${freePairs ? '  vels_curr[bi].sdot = vec4f(0);' : ''}
  if (!island_capped(r)) { return; }
  let vbar = mean_vel(r);
${rigidRecovery ? `  // The post sweep can translate a free island even when its
  // dynamic correction was zero. Reuse the mass sum and enlarge
  // the displacement scale to include the post poses.
  var budget = vec2f(0);
  if (free_translation(r)) {
    atomicMax(&isl[i_maxd(r)], bitcast<u32>(st.com_mass.w * max3(com_disp(bi))));
    if (bi == r) {
      for (var k = 0u; k < 3u; k++) { atomicStore(&isl[i_sum(r, POST_SUM + k)], 0u); }
    }
  }
  if (needs_work_sum(r)) {
    budget = supported_budget(bi, st, p, q, vbar);
    budget.y += work;
    atomicStore(&isl[i_budget(bi)], bitcast<u32>(budget.y));
    atomicStore(&isl[i_sum(bi, INITIAL + 2u)], bitcast<u32>(budget.x));
    if (bi == r) {
      atomicStore(&isl[i_sum(r, INITIAL)], 0u);
      atomicStore(&isl[i_sum(r, INITIAL + 1u)], 0u);
      atomicStore(&isl[i_sum(r, BUDGET)], 0u);
      atomicStore(&isl[i_sum(r, BUDGET + 1u)], 0u);
    }
  }` : ''}
  let after = rel_ke(body_props(bi), ${rigidRecovery ? 'v' : 'vels_curr[bi]'}, poses_curr[bi], vbar);
  let before = rel_ke(body_props(bi), vels_pred[bi], poses_pred[bi], vbar);
  // Parent links and displacement sums are dead after island_apply.
  // Keep the flattened roots, mass and momentum for the free-island mean.
  atomicStore(&isl[i_parent(bi)], 0u);
  atomicStore(&isl[i_sum(bi, 2u)], 0u);
  atomicStore(&isl[i_sum(bi, 0u)], bitcast<u32>(after));
  atomicStore(&isl[i_sum(bi, 1u)], bitcast<u32>(before));
  atomicMax(&isl[i_maxk(r)], bitcast<u32>(${rigidRecovery ? 'max(max(budget.x, abs(budget.y)), max(after, before))' : 'max(after, before)'}));
}

@compute @workgroup_size(64)
fn energy_sum(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_dyn(bi)) { return; }
  let r = atomicLoad(&isl[i_root(bi)]);
  if (!island_capped(r)) { return; }
${rigidRecovery ? `  if (free_translation(r)) {
    let sd = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxd(r)])), atomicLoad(&isl[i_cnt(r)]));
    var md = body_props(bi).com_mass.w * com_disp(bi);
${freeSliding ? `    if ((atomicLoad(&isl[i_flags(r)]) & SANCH) != 0u) {
      let n = bitcast<vec3f>(vec3u(
        atomicLoad(&isl[i_sum(r, PLANE)]),
        atomicLoad(&isl[i_sum(r, PLANE + 1u)]),
        atomicLoad(&isl[i_sum(r, PLANE + 2u)])));
      md -= dot(md, n) * n;
    }` : ''}
    add_fixed(i_sum(r, POST_SUM), md.x, sd);
    add_fixed(i_sum(r, POST_SUM + 1u), md.y, sd);
    add_fixed(i_sum(r, POST_SUM + 2u), md.z, sd);
  }` : ''}
  let mk = bitcast<f32>(atomicLoad(&isl[i_maxk(r)]));
  if (!(mk > 0.0)) { return; }
  let sk = fixed_scale(mk, atomicLoad(&isl[i_cnt(r)]));
  let after = bitcast<f32>(atomicLoad(&isl[i_sum(bi, 0u)]));
  let before = bitcast<f32>(atomicLoad(&isl[i_sum(bi, 1u)]));
  add_energy(r, vec2f(after, before) * sk);${rigidRecovery ? `
  if (needs_work_sum(r)) {
    add_budget(r, bitcast<f32>(atomicLoad(&isl[i_budget(bi)])) * sk);
    add_signed(r, INITIAL, bitcast<f32>(atomicLoad(&isl[i_sum(bi, INITIAL + 2u)])) * sk);
  }` : ''}
}

@compute @workgroup_size(64)
fn energy_apply(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x || !is_dyn(bi)) { return; }
  let r = atomicLoad(&isl[i_root(bi)]);
  if (!island_capped(r)) { return; }
${rigidRecovery ? `  if (free_translation(r)) {
    let sd = fixed_scale(bitcast<f32>(atomicLoad(&isl[i_maxd(r)])), atomicLoad(&isl[i_cnt(r)]));
    let shift = -island_vec(r, POST_SUM, sd) / max(island_mass(r), 1e-30);
    let d = poses_curr[bi].delta;
    poses_curr[bi].delta = vec4f(d.xyz + shift, d.w);
  }` : ''}
  let mk = bitcast<f32>(atomicLoad(&isl[i_maxk(r)]));
  if (!(mk > 0.0)) { return; }
  let cnt = atomicLoad(&isl[i_cnt(r)]);
  // Keep both energies in the same fixed-point units. Their ratio is
  // independent of scale, including when the physical totals overflow.
  var ke = read_energy(r);${rigidRecovery ? `
  if (needs_work_sum(r)) {
    let budget = read_signed(r, BUDGET);
    if (params.counts1.w >= 1u && ke.x > budget * 1.000005 + 0x1p-31f * f32(cnt) && ke.x > 0.) {
      let initial = max(0., read_signed(r, INITIAL));
      // If the velocity is rescaled while all the trial displacement
      // survives, even an exhausted island can keep sliding sideways.
      // The same fraction of both must satisfy a*a*K <= K0 + a*W.
      // Pick the positive root without cancellation on an ascent.
      let work = budget - initial;
      let disc = sqrt(work * work + 4. * ke.x * initial);
      let limit = sqrt(max(0., ke.y) / ke.x);
      let bound = select(2. * initial / max(1e-30, disc - work),
                         (work + disc) * 0.5 / ke.x, work >= 0.);
      let fraction = min(1., min(bound, limit));
      let st = body_props(bi);
      let mean = mean_vel(r);
      let p = poses_curr[bi];
      let v = vels_curr[bi];
      limit_rise(bi, p, poses_prev[bi], st.com_mass.xyz, mean, fraction);
      // Preserve the scaled spin in principal coordinates. Rebuild
      // origin velocity from the COM at the accepted orientation.
      let q = poses_curr[bi].quat;
      let w = fraction * q_rot(q, q_rot_inv(p.quat, v.w.xyz));
      let vc = mean + fraction * (com_vel(v, p, st) - mean);
      vels_curr[bi].v = vec4f(vc - cross(w, q_rot(q, st.com_mass.xyz)), v.v.w);
      vels_curr[bi].w = vec4f(w, v.w.w);
      return;
    }
    if (budget < 0.) {
      let initial = read_signed(r, INITIAL);
      limit_rise(bi, poses_curr[bi], poses_prev[bi], body_props(bi).com_mass.xyz, mean_vel(r), initial / (initial - budget));
    }
    ke.y = min(ke.y, max(0., budget));
  }` : ''}
  // Errors compound over persistent contacts and bilateral constraints.
  // Allow five ppm for f32 arithmetic and two low bits per body.
  if (!(ke.x > ke.y * 1.000005 + 0x1p-31f * f32(cnt))) { return; }
  let s = sqrt(ke.y / ke.x);
  vels_curr[bi] = scaled_velocity(body_props(bi), poses_curr[bi], vels_curr[bi], mean_vel(r), s);
}
`;
  if (!small) return code + (freePairs ? WGSL_PAIR_MOMENTUM + `
@compute @workgroup_size(64)
fn energy_pairs(wg: Wg, @builtin(local_invocation_id) lid: vec3u) {
  pair_momentum(flat_id(wg, lid));
}
` : '');
  return /* wgsl */ `${freePairs ? WGSL_PAIR_MOMENTUM : ''}
${wgslCallableKernels(code, ['energy_max', 'energy_sum', 'energy_apply'])}
// The three energy-cap kernels as one workgroup.
@compute @workgroup_size(256)
fn energy_small(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let nb = params.counts0.x;
  for (var bi = tid; bi < nb; bi = bi + 256u) { energy_max_at(bi); }
  storageBarrier();
  for (var bi = tid; bi < nb; bi = bi + 256u) { energy_sum_at(bi); }
  storageBarrier();
  for (var bi = tid; bi < nb; bi = bi + 256u) { energy_apply_at(bi); }${freePairs ? `
  storageBarrier();
  for (var bi = tid; bi < nb; bi += 256u) { pair_momentum(bi); }` : ''}
}
`;
}
