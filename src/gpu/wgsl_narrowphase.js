// 100% GPU Scalable 3-Pass General SDF Narrowphase + Swept Thin-Shell Crossing Guard.
// Zero primitive-pair shortcuts: every colliding pair runs through the unified compiled SDF DAG:
//   Pass 1  (`narrow_cull_and_classify`): 2-probe Lipschitz reject + 8-way persistent pair cache + motion/certificate gate
//   Pass 2  (`narrow_polish_carried`): 1-thread carried material-witness (XA, XB) curvature-filtered Newton polish
//   Pass 3a (`narrow_bnb_search`): 32/64-thread workgroup swept guard + 2-Lipschitz octree B&B + seed pick
//           (`narrow_bnb_search_wide`: the same search on 256 threads for steps with few queued pairs, small scenes)
//   Pass 3b (`narrow_bnb_polish`): 100%-SIMD-utilized 1-thread-per-seed mollified tetrahedral crease polish + ptrue
//   Pass 3c (`narrow_bnb_emit`): zero-SDF 1-thread-per-pair CARRY_DEEPER + manifold spread + warm handover + row emit.

import { WGSL_FACE_PROBE, subgroupSearchWgsl } from './wgsl_subgroup_search.js';
import { pairPosesWgsl, sweepEndpointWgsl, WGSL_COMMON, WGSL_FREE_PARAM_HELPERS, WGSL_SPLIT_ORIGINS } from './wgsl_common.js';
import {
  COUNTER_BROAD_PAIRS,
  COUNTER_POLISH_PAIRS,
  COUNTER_BNB_PAIRS,
  COUNTER_CONTACTS,
  COUNTER_OVERFLOW,
  COUNTER_BNB_SEEDS,
  COUNTER_SWEPT_PAIRS,
  COUNTER_BNB_ACT,
  MAX_SWEPT_QUEUE,
  PAIR_WS_HEADER_U32,
  OV_PAIRS,
  OV_CONTACTS,
  OV_SWEPT,
  OV_BNB_ACT,
  OV_BNB_SEEDS,
} from './wgsl_broadphase.js';
import { WGSL_IDS, wgslBindings } from './wgsl_bindings.js';
import { RIGID_STRIDE, WGSL_RIGID_ROW, WGSL_SUPPORT_AXIS } from './rigid_row.js';

// A 2 GiB scratch buffer holds fewer than 2^25 64-byte seeds, since the
// per-pair records precede the seeds. Store a one-based offset so zero
// denotes an empty pair. Counts 1..16 and three flags fill the high bits.
// Flags are entry pose (1), swept crossing (2), extra support seeds (4).
export const WGSL_SEED_RANGE = /* wgsl */ `
fn seed_range(first: u32, count: u32, flags: u32) -> u32 {
  return (first + 1u) | ((count - 1u) << 25u) | (flags << 29u);
}
fn seed_first(word: u32) -> u32 { return (word & 0x01ffffffu) - 1u; }
fn seed_count(word: u32) -> u32 { return ((word >> 25u) & 15u) + 1u; }
fn seed_flags(word: u32) -> u32 { return word >> 29u; }
`;

function buildNarrowSharedHelpersWgsl(cfg) {
  const {
    kMax,
    cacheStrideVec4,
    polishOffsetU32,
    bnbOffsetU32,
    stampOffsetU32,
    sweptOffsetU32,
    numCacheSets,
    maxSwept = MAX_SWEPT_QUEUE,
  } = cfg;

  return /* wgsl */ `
const EMPTY_U32: u32 = 0xffffffffu;
const COARSE_SEARCH = ${Boolean(cfg.largeScene)};
const K_MAX: u32 = ${kMax}u;
const CACHE_STRIDE: u32 = ${cacheStrideVec4}u;
const POLISH_OFF: u32 = ${polishOffsetU32}u;
const BNB_OFF: u32 = ${bnbOffsetU32}u;
const STAMP_OFF: u32 = ${stampOffsetU32}u;
const SWEPT_OFF: u32 = ${sweptOffsetU32}u;
const MAX_SWEPT: u32 = ${maxSwept}u;
const CACHE_SET_MASK: u32 = ${numCacheSets - 1}u;
${WGSL_SEED_RANGE}

// Stamps live in pair_ws. The high two tag bits describe the pose and
// certificate. Rigid pairs use the other bits to locate the previous
// contiguous contact span. Emit geometry into the opposite bank while
// reading old contacts. The dual bank can be reused after narrowphase.
const WITNESS_STRIDE = ${cfg.multiLaneRigid ? 4 : 5}u;
${cfg.multiLaneRigid ? `const CACHE_ROWS = ${cfg.cacheRows}u;
const HEADERS = ${numCacheSets * 8 * cacheStrideVec4}u;

fn geometry_bank(parity: u32) -> u32 {
  return HEADERS + (parity & 1u) * CACHE_ROWS * WITNESS_STRIDE;
}

fn witness_dual(wb: u32) -> vec4f {
  let row = (wb - geometry_bank(params.counts1.y)) / WITNESS_STRIDE;
  return pair_cache[HEADERS + 2u * WITNESS_STRIDE * CACHE_ROWS + row];
}

// The sign of the normal multiplier selects the tangent basis before
// octahedral quantization. The penalty sign carries the sticking bit.
fn unpack_friction(du: vec4f, packed_normal: f32) -> vec4f {
  let n = oct_unpack_f32(packed_normal);
  let ref_v = select(vec3f(1, 0, 0), vec3f(0, 0, 1), du.x > 0.0);
  let t = normalize(cross(n, ref_v));
  return vec4f(du.z * t + du.w * cross(n, t), select(0.0, 1.0, du.y < 0.0));
}
` : ''}
fn witness_start(header: u32, tag: u32) -> u32 {
  return ${cfg.multiLaneRigid ? 'geometry_bank(params.counts1.y) + WITNESS_STRIDE * (tag & 0x3fffffffu)' : 'header + 4u'};
}

fn witness_header(a: u32, b: u32, count: u32, tag: u32, first: u32) -> vec4<f32> {
${cfg.multiLaneRigid ? `  if (first + count > ${cfg.cacheRows}u) {
    return bitcast<vec4<f32>>(vec4<u32>(a, b, 0u, 0u));
  }
  let flags = (tag & 0xc0000000u) | first;` : '  let flags = tag;'}
  return bitcast<vec4<f32>>(vec4<u32>(a, b, count, flags));
}

fn hash_pair_set(a: u32, b: u32) -> u32 {
  var h = (a * 2654435761u) ^ (b * 2246822519u);
  h = (h ^ (h >> 15u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return (h ^ (h >> 16u)) & CACHE_SET_MASK;
}

// A rigid pair without a cache slot still collides, but it loses the
// patch's material anchors and pressure on every step. Give crowded
// sets three alternate homes. An odd step visits distinct sets in
// the power-of-two table, with the same probe order on both passes.
const CACHE_PROBES = ${cfg.multiLaneRigid ? 32 : 8}u;

fn pair_slot(home: u32, jump: u32, probe: u32) -> u32 {
  let set_index = (home + (probe >> 3u) * jump) & CACHE_SET_MASK;
  return set_index * 8u + (probe & 7u);
}

fn build_tangent_basis(n: vec3<f32>) -> vec3<f32> {
  let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.x) > 0.85);
  return normalize(cross(n, ref_v));
}

fn void_unused(_x: f32) {}

fn is_free_deform(st: BodyStatic) -> bool {
  return (st.info.z > 0u) && (((st.info.y >> 16u) & 0xffu) == 0u) && (((st.info.y >> 24u) & 0xffu) == 0u);
}
${cfg.diagonalContacts ? `
// Bound the change of every material point from the diagonal map and
// the rest-space radius. A large rigid neighbour (e.g. a floor) cannot
// contribute to this deformation bound.
fn stretch_travel(st: BodyStatic, s0: f32, s1: f32) -> f32 {
  if (st.info.z == 0u) { return 0.0; }
  let g = map_mode_info(st.info.y & 255u, 0u).xyz;
  let d = abs(exp(g * s1) - exp(g * s0));
  return max(d.x, max(d.y, d.z)) * st.bbox_c_r.w;
}

// Search at the known start pose for a small strain increment. This
// prevents the unconstrained predictor from moving a resting witness
// across a crease. Project both material points to the trial pose below.
fn use_stretch_start(st_a: BodyStatic, a0: BodyPose, a1: BodyPose, st_b: BodyStatic, b0: BodyPose, b1: BodyPose) -> bool {
  let ds = stretch_travel(st_a, a0.s.x, a1.s.x) + stretch_travel(st_b, b0.s.x, b1.s.x);
  return ds < 0.25 * min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
}
` : ''}

fn is_thin_geom(st: BodyStatic) -> bool {
  let h = st.bbox_h_feat.xyz;
  let feat = st.bbox_h_feat.w;
  let min_h = min(h.x, min(h.y, h.z));
  let max_h = max(h.x, max(h.y, h.z));
  let mid_h = (h.x + h.y + h.z) - min_h - max_h;
  return (min_h < 0.22 * mid_h) || (feat < 0.20 * (2.0 * min_h));
}

${cfg.multiLaneRigid ? `// Project onto the initial line of centres. If the leader is arrested,
// the follower can close the common travel (x). A search at time t must
// also undo t times the opening of the *free* chord (y).
fn catch_up_travel(da: f32, db: f32) -> vec2f {
  return select(vec2f(0), vec2f(min(abs(da), abs(db)), max(0., db - da)), da * db > 0.);
}

fn shared_travel(a0: BodyPose, a1: BodyPose, b0: BodyPose, b1: BodyPose) -> vec2f {
  let dc = body_rel_pos(b0, a0);
  let axis = dc / max(length(dc), 1e-7);
  let da = dot(a1.delta.xyz - a0.delta.xyz, axis);
  let db = dot(b1.delta.xyz - b0.delta.xyz, axis);
  return catch_up_travel(da, db);
}
` : ''}
fn compute_spec_band(
  pose_a: BodyPose, prev_a: BodyPose, st_a: BodyStatic,
  pose_b: BodyPose, prev_b: BodyPose, st_b: BodyStatic,
  s_pair: f32
) -> f32 {
  let da_v = pose_a.delta.xyz - prev_a.delta.xyz;
  let db_v = pose_b.delta.xyz - prev_b.delta.xyz;
  let rot_a = length(q_diff_world(pose_a.quat, prev_a.quat)) * st_a.bbox_c_r.w;
  let rot_b = length(q_diff_world(pose_b.quat, prev_b.quat)) * st_b.bbox_c_r.w;
  let grav_step = length(params.gravity.xyz) * params.dt * params.dt;
  let L_cap = max(s_pair, min(st_a.bbox_c_r.w, st_b.bbox_c_r.w));
  let rel_ab = body_rel_pos(prev_b, prev_a);
  let rel_len = length(rel_ab);
  let u_ab = select(vec3<f32>(0.0), rel_ab / rel_len, rel_len > 1e-6);
  let shock_app = max(0.0, dot(da_v - db_v, u_ab));
  let arrest_app = max(0.0, max(dot(da_v, u_ab), dot(-db_v, u_ab)));
  let lin_band = max(1.45 * length(da_v - db_v) + 0.30 * shock_app, 1.15 * arrest_app);
  let static_sp = (pose_a.delta.w == 0.0) || (pose_b.delta.w == 0.0);
${cfg.multiLaneRigid ? `  // Allow a rebound gap against a fixed support. A second impact
  // can reverse an opening free chord before the end of the step.
  let support_band = select(0.14, 0.16, params.counts0.y > 32768u);
  let base_spec = max(0.015 * s_pair, select(0.01, support_band, static_sp) * L_cap);
  let band = select(0.68, 0.75, params.counts0.y > 32768u) * (lin_band + (rot_a + rot_b));
  let reach = catch_up_travel(dot(da_v, u_ab), dot(db_v, u_ab));
  let catch_up = select(0., reach.x + reach.y, reach.x > 0.20 * s_pair);
  // After the first impact the moving body can be much slower than
  // the column behind it. Preserve a speculative support plane through
  // that second impact, fading out the extra reach at rest.
  let rebound = select(0., 0.70 * L_cap * smoothstep(0., 0.50, (lin_band + rot_a + rot_b) / L_cap), static_sp);
  // The incident body can still be outside this pair. Even a slow,
  // separating chord may reverse before the end of the solve. Reserve
  // a fraction of a feature against a fixed surface in that case too.
  let reserve = select(0., 0.6 * s_pair, static_sp);
  let push = max(reserve - rebound, max(pose_a.home.w, pose_b.home.w));
  return clamp(base_spec + max(max(band, catch_up), rebound) + push + grav_step, 5e-5, 1.60 * L_cap);` : `  let base_spec = clamp(0.05 * s_pair, 5e-5, 0.003);
  return clamp(base_spec + lin_band + 1.25 * (rot_a + rot_b) + grav_step${cfg.diagonalContacts ?
    ' + stretch_travel(st_a, prev_a.s.x, pose_a.s.x) + stretch_travel(st_b, prev_b.s.x, pose_b.s.x)' : ''}, 5e-5, 1.60 * L_cap);`}
}

fn interp_pose(p0: BodyPose, p1: BodyPose, tau: f32) -> BodyPose {
  var q1 = p1.quat;
  if (dot(p0.quat, q1) < 0.0) { q1 = -q1; }
  return BodyPose(
    p0.home,
    vec4<f32>(mix(p0.delta.xyz, p1.delta.xyz, tau), p1.delta.w),
    q_norm(mix(p0.quat, q1, tau)),
    mix(p0.s, p1.s, tau)
  );
}
`;
}

function buildNarrowEmitHelpersWgsl(cfg) {
  const { multiLaneRigid = false } = cfg;
  return /* wgsl */ `
${multiLaneRigid ? `
${WGSL_RIGID_ROW}
// Called once per rigid pair, after all of its contacts have been selected.
// See read_manifold in wgsl_broadphase.js. Clamp before packing on overflow.
fn write_manifold(idx: u32, first: u32, count: u32, inv_a: f32, inv_b: f32) {
  let n = min(count, params.caps0.z - min(first, params.caps0.z));
  let dyn = select(0u, 1u << 30u, inv_a > 0.0) | select(0u, 1u << 31u, inv_b > 0.0);
  atomicStore(&pair_ws[${PAIR_WS_HEADER_U32}u + idx], select(0u, first | (n << 26u) | dyn, n > 0u));
}` : ''}

fn compute_effective_inv_mass_3(
  pose_a: BodyPose, st_a: BodyStatic,
  pose_b: BodyPose, st_b: BodyStatic,
  p_world: vec3<f32>, n0: vec3<f32>, n1: vec3<f32>, n2: vec3<f32>
) -> vec3<f32> {
  var w = vec3<f32>(0.0);
  if (pose_a.delta.w > 0.0) {
    let pinned_a = ((st_a.info.w >> 17u) & 1u) != 0u;
    let rca = p_world - (body_world_pos(pose_a) + q_rot(pose_a.quat, st_a.com_mass.xyz));
    let q_wp = q_mul(pose_a.quat, st_a.q_principal);
    let inv_I = 1.0 / max(st_a.eig_mu.xyz, vec3<f32>(1e-20));
    let rp0 = q_rot_inv(q_wp, cross(rca, n0));
    let rp1 = q_rot_inv(q_wp, cross(rca, n1));
    let rp2 = q_rot_inv(q_wp, cross(rca, n2));
    let rw = vec3<f32>(dot(rp0 * rp0, inv_I), dot(rp1 * rp1, inv_I), dot(rp2 * rp2, inv_I));
    let im = vec3<f32>(pose_a.delta.w);
    w = w + select(im + rw, max(rw, 0.02 * im), vec3<bool>(pinned_a));
  }
  if (pose_b.delta.w > 0.0) {
    let pinned_b = ((st_b.info.w >> 17u) & 1u) != 0u;
    let rcb = p_world - (body_world_pos(pose_b) + q_rot(pose_b.quat, st_b.com_mass.xyz));
    let q_wp = q_mul(pose_b.quat, st_b.q_principal);
    let inv_I = 1.0 / max(st_b.eig_mu.xyz, vec3<f32>(1e-20));
    let rp0 = q_rot_inv(q_wp, cross(rcb, n0));
    let rp1 = q_rot_inv(q_wp, cross(rcb, n1));
    let rp2 = q_rot_inv(q_wp, cross(rcb, n2));
    let rw = vec3<f32>(dot(rp0 * rp0, inv_I), dot(rp1 * rp1, inv_I), dot(rp2 * rp2, inv_I));
    let im = vec3<f32>(pose_b.delta.w);
    w = w + select(im + rw, max(rw, 0.02 * im), vec3<bool>(pinned_b));
  }
  return max(w, vec3<f32>(1e-9));
}

fn emit_contact_row_at(
  c_idx: u32,
  a: u32, pose_a: BodyPose, st_a: BodyStatic,
  b: u32, pose_b: BodyPose, st_b: BodyStatic,
  qa_eval: vec4<f32>, qb_eval: vec4<f32>,
  cache_witness_idx: u32,
  flags_in: u32,
  p_world: vec3<f32>,
  n_ba: vec3<f32>,
  gap_raw: f32,
  g_ref_in: f32,
  XA: vec3<f32>,
  XB: vec3<f32>,
  XA_stick: vec3<f32>,
  XB_stick: vec3<f32>,
  ft_world_warm: vec3<f32>,
  was_sticking: f32,
  lam_n_warm: f32,
  pen_k_warm: f32,
  manifold_cnt: f32
) {
  if (c_idx >= params.caps0.z) {
    atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_CONTACTS}u);
    return;
  }

  let mu_a = st_a.eig_mu.w;
  let mu_b = st_b.eig_mu.w;
  let mu = select(0.0, sqrt(mu_a * mu_b), mu_a > 0.0 && mu_b > 0.0);
  let t1 = build_tangent_basis(n_ba);
  let t2 = cross(n_ba, t1);

  let w_all = compute_effective_inv_mass_3(pose_a, st_a, pose_b, st_b, p_world, n_ba, t1, t2);
  let w_eff = w_all.x;
  let kt_ratio = clamp(w_eff / max(sqrt(w_all.y * w_all.z), 1e-9), 0.1, 4.0);
  let m_eff = 1.0 / w_eff;
  let is_swept = (flags_in & 1u) != 0u;
  let is_spin_lock = (flags_in & 8u) != 0u;
  let m_share = m_eff / max(1.0, 0.5 * manifold_cnt);
  let is_pers = (flags_in & 2u) != 0u;
  let driven_pair = (((st_a.info.y | st_b.info.y) >> 24u) & 0xffu) != 0u || ((st_a.info.w | st_b.info.w) & 0xffffu) != 0u;
  let any_deform_em = is_free_deform(st_a) || is_free_deform(st_b);
  let s_pair_em = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);

  // Split start-of-step overlap strictly out of dynamic Cn (g_ref < 0 => overlap, g_ref > 0 => SPEC corner-skim raise)!
  let g_ref = select(g_ref_in, 0.0, is_swept);
  let is_spawn_overlap = ${multiLaneRigid ? '(params.counts1.y == 0u) && !is_swept && (g_ref < -0.10 * s_pair_em) && (abs(lam_n_warm) < 1e-12)' : '(params.counts1.y == 0u || length(params.gravity.xyz) < 1e-4) && !is_swept && (g_ref < -0.02 * s_pair_em) && (abs(lam_n_warm) < 1e-12)'};
  let has_init_pen = ${multiLaneRigid ? 'params.counts1.w <= 1u && !is_spawn_overlap && !is_swept && !any_deform_em && (g_ref < -0.002 * s_pair_em)' : 'false'};
  let world_pinned_em = (((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u;
  let has_motor_em = (((st_a.info.w | st_b.info.w) >> 18u) & 1u) != 0u;
  let big_deform_pile = any_deform_em && (params.counts0.y > 50u);
  let static_bound_em = ((pose_a.delta.w == 0.0) || (pose_b.delta.w == 0.0)) && (params.counts0.y > 32768u);
${multiLaneRigid ? `  // Use a stiff first iterate on shallow supports. A large free
  // residual needs room to redistribute load before the penalty ramp.
  // Short gravity ticks already increase the base through inv_dt2.
  let large_gap = params.counts0.y <= 32768u && abs(gap_raw) > 0.20 * s_pair_em;
  let broad_base = select(select(18.0, 8.0, large_gap), 64.0, static_bound_em);
  let k_norm_base = select(broad_base, 4., params.counts1.w > 1u);` :
  `  let k_norm_base = select(${cfg.smallRigid ? '14.0' : 'select(12.0, 16.0, world_pinned_em)'}, ${cfg.diagonalContacts ? '12.0' : 'select(0.5, 4.0, big_deform_pile)'}, any_deform_em);`}
  let k_norm_max = select(${multiLaneRigid ? 'rigid_penalty_limit(params)' : '1024.0'}, select(128.0, 512.0, big_deform_pile), any_deform_em);
  let k_base_mul = select(select(k_norm_base, 76.0, has_init_pen), 0.25, is_spawn_overlap);
  let k_max_mul = select(k_norm_max, 4.0, is_spawn_overlap);
  let k_swept_mul = select(16.0, 20.0, is_spin_lock);
  let m_row_scale = ${multiLaneRigid ? 'm_eff' : 'select(m_eff, m_share, is_spawn_overlap || world_pinned_em)'};
  var k_min = select(k_base_mul * m_row_scale, k_swept_mul * m_share, is_swept) * params.inv_dt2;
  var k_max = select(k_max_mul * m_row_scale, 512.0 * m_share, is_swept) * params.inv_dt2;${multiLaneRigid ? `
  // Several simultaneous contacts must be able to move the light
  // endpoints before they arrest the heavy one. Retain the bound on
  // warm rows when the closing speed drops. Exclude fixed surfaces.
  let inv_heavy = min(pose_a.delta.w, pose_b.delta.w);
  // If both endpoints advance by more than a radius, braking can
  // travel back up a column in one sweep. An inherited stiff row
  // could then reverse the leader before the follower catches up.
  let together = shared_travel(poses_prev[a], pose_a, poses_prev[b], pose_b).x;
  let limited = inv_heavy > 0. && (together > min(st_a.bbox_c_r.w, st_b.bbox_c_r.w) ||
      max(pose_a.delta.w, pose_b.delta.w) >= IMPACT_PENALTY_LIMIT * inv_heavy);
  if (limited) {
    k_max = min(k_max, IMPACT_PENALTY_LIMIT * m_eff * params.inv_dt2);
    k_min = min(k_min, k_max);
  }` : ''}

${cfg.mixedHinges ? `  // A free endpoint reacts in six coordinates, a bearing in one.
  // A stiff penalty accelerates the first colour before the other can
  // respond. Limit the entire manifold to one effective mass per h²
  // and let the additional dual updates carry the remaining impulse.
  if (min(pose_a.delta.w, pose_b.delta.w) > 0.0 && ((st_a.info.w ^ st_b.info.w) & 0x20000u) != 0u) {
    k_min = m_eff * params.inv_dt2 / max(1.0, manifold_cnt);
    k_max = k_min;
  }
` : ''}  let alpha = params.broadphase0.z;
  let gamma = params.broadphase0.w;
  // Retain the support load on sticking patches. A sliding patch can
  // move to a different side of a crease and needs a shorter memory.
  let is_low_slip_stick = was_sticking > 0.5 && !driven_pair && gap_raw <= 0.003 * s_pair_em;
  let stick_n_keep = ${cfg.diagonalContacts ? 'select(0.25, 1.0, is_low_slip_stick)' :
    `select(alpha * gamma, ${multiLaneRigid ? '0.995' : '0.995 * 0.999'}, is_low_slip_stick && (!any_deform_em || big_deform_pile))`};
  let n_decay = select(stick_n_keep, 0.0, !is_pers || (gap_raw > 0.015 * s_pair_em));
  let lam_n = min(0.0, lam_n_warm * n_decay);
  let max_ft = mu * abs(lam_n);
  let keep_stick_t = is_pers && was_sticking > 0.5 && !driven_pair;
  let soft_slide_t = has_motor_em || (!world_pinned_em && length(params.gravity.xyz) < 1e-4) || (any_deform_em && !big_deform_pile && !driven_pair);
  let t_decay = ${cfg.diagonalContacts ? 'select(0.25, 1.0, keep_stick_t)' :
    // Between short gravity ticks, a sliding contact still carries
    // friction. Fade it with the normal load and reproject onto the disk.
    multiLaneRigid ? 'select(select(0., n_decay, params.counts1.w > 1u), 0.995, keep_stick_t)' : 'select(0.0, select(alpha * gamma, 0.995, keep_stick_t), n_decay > 0.0 && (keep_stick_t || !soft_slide_t))'};
  var lt = vec2<f32>(dot(t1, ft_world_warm), dot(t2, ft_world_warm)) * t_decay;
  let lt_len = length(lt);
  if (lt_len > max_ft && lt_len > 1e-20) {
    lt = lt * (max_ft / lt_len);
  }
  let k_decay = select(gamma, 0.999, is_low_slip_stick);
  // A row that pushed with no force at the end of the last step and is clearly apart (beyond the touching bound used for
  // sticking above) restarts at the minimum stiffness. Carrying a stiffness ramped to the cap onto such a row holds the
  // body hovering at a small gap and turns each re-contact into a one-step spike (a lugged wheel then chatters); the
  // in-step ramp raises it again on real penetration.
  let relax_k = lam_n_warm == 0.0 && gap_raw > 0.003 * s_pair_em;
  let pen_k = clamp(max(k_min, pen_k_warm * select(k_decay, 0.0, relax_k)), k_min, k_max);

  let flags = flags_in
            | select(0u, 4u, was_sticking > 0.5 && !is_swept)
            | select(0u, 64u, pose_a.delta.w > 0.0)
            | select(0u, 128u, pose_b.delta.w > 0.0);
  let p_rel_home_a = p_world - pose_a.home.xyz;
  let kt_base_k = ${multiLaneRigid ? 'select(max(k_min, min(pen_k, 16.0 * m_eff * params.inv_dt2)), pen_k, keep_stick_t)' : 'select(pen_k, k_min, soft_slide_t && !keep_stick_t)'};
  let kt_init = kt_base_k * ${cfg.diagonalContacts ? '0.25' : '0.5'} * kt_ratio;

  let hot_base = c_idx * ${multiLaneRigid ? RIGID_STRIDE : 5}u;
${multiLaneRigid ? `  let rel_pred_ab = body_rel_pos(pose_a, pose_b);
  let g_free = select(dot(n_ba, rel_pred_ab + q_rot(qa_eval, XA) - q_rot(qb_eval, XB)),
                      gap_raw, (flags_in & TURNING_PLANE) != 0u);
  // The large rigid solve holds the tangent plane fixed for a whole step.
  // Reserve up to three stencil radii against linearization error at impact.
  // This vanishes at rest. A swept row already uses the first impact plane.
  let margin = rigid_margin(g_ref, g_free, s_pair_em, params, false);
  let g_pred = g_free - select(margin, 0.0, is_swept);
  let d_st_pred = rel_pred_ab + q_rot(qa_eval, XA_stick) - q_rot(qb_eval, XB_stick);
  var ct_pred_n = vec2<f32>(dot(t1, d_st_pred), dot(t2, d_st_pred)) / (4.0 * max(s_pair_em, 1e-6));
  let ct_n_len = length(ct_pred_n);
  if (ct_n_len > 0.48) { ct_pred_n = ct_pred_n * (0.48 / ct_n_len); }
  let ct_packed = pack2x16float(ct_pred_n);
  let sqrt_m = sqrt(clamp(m_eff, 1e-8, 1e9));
  let mu_meff_packed = pack2x16float(vec2f(mu, select(sqrt_m, -sqrt_m, limited)));
  let kt_mul_init = clamp(kt_init / max(sqrt_m * sqrt_m * params.inv_dt2, 1e-12), 1e-4, 60000.0);
  let extent = abs(p_rel_home_a);
  let e = min(254u, 1u + (bitcast<u32>(max(extent.x, max(extent.y, extent.z))) >> 23u));
  let point = p_rel_home_a / bitcast<f32>(e << 23u);
  let z_kt = (pack2x16snorm(vec2f(point.z, 0)) & 65535u) | pack2x16float(vec2f(0, kt_mul_init));
  let lt_snorm = select(0u, pack2x16snorm(clamp(lt / max(max_ft, 1e-20), vec2<f32>(-1.0), vec2<f32>(1.0))), max_ft > 1e-12);
  let radius = 0.09 * s_pair_em;
  let sa = XA_stick - XA;
  let sb = XB_stick - XB;
  let near = max(dot(sa, sa), dot(sb, sb)) <= radius * radius;
  let packed_a_flags = select(0u, 0x20000000u, near) | 0x00800000u | ((flags & 0xdfu) << 24u) | (a & 0x007fffffu);
  let packed_b = b | (e << 24u) | select(0u, 0x00800000u, abs(n_ba.x) > 0.85);
  contacts_hot[hot_base] = vec4u(packed_a_flags, packed_b, ct_packed, mu_meff_packed);
  contacts_hot[hot_base + 1u] = vec4u(pack2x16snorm(point.xy), bitcast<u32>(g_pred), rigid_normal_code(n_ba), bitcast<u32>(g_ref));
  contacts_hot[hot_base + 2u] = vec4u(bitcast<u32>(lam_n), lt_snorm, z_kt, bitcast<u32>(pen_k));` : `  contacts_hot[hot_base + 0u] = bitcast<vec4<f32>>(vec4<u32>(a, b, cache_witness_idx, flags));
  contacts_hot[hot_base + 1u] = vec4<f32>(p_rel_home_a, s_pair_em);
  contacts_hot[hot_base + 2u] = vec4<f32>(n_ba, mu);
  contacts_hot[hot_base + 3u] = vec4<f32>(t1, gap_raw);
  contacts_hot[hot_base + 4u] = vec4<f32>(lam_n, lt.x, lt.y, pen_k);`}

${multiLaneRigid ? `  if (c_idx < CACHE_ROWS) {
    let wb = geometry_bank(params.counts1.y + 1u) + c_idx * WITNESS_STRIDE;
    pair_cache[wb + 0u] = vec4f(XA, 0.0);
    pair_cache[wb + 1u] = vec4f(XB, g_ref);
    pair_cache[wb + 2u] = vec4f(XA_stick, oct_pack_f32(q_rot_inv(poses_prev[a].quat, n_ba)));
    pair_cache[wb + 3u] = vec4f(XB_stick, oct_pack_f32(n_ba));
    return;
  }
  let cold_base = (c_idx - CACHE_ROWS) * 4u;` : '  let cold_base = c_idx * 4u;'}
  contacts_cold[cold_base + 0u] = vec4<f32>(XA, w_eff);
  contacts_cold[cold_base + 1u] = vec4<f32>(XB, g_ref);
  contacts_cold[cold_base + 2u] = vec4<f32>(XA_stick, k_max);
  contacts_cold[cold_base + 3u] = vec4<f32>(XB_stick, kt_init);
}
`;
}

function buildNarrowPolishHelpersWgsl(cfg = {}, enableHessMode1 = true) {
  const { hasModes = true } = cfg;
  const useSecant = cfg.multiLaneRigid || cfg.dampedElastic || cfg.drivenBoundary || cfg.smallRigid;
  return /* wgsl */ `
// Regular unit tetrahedron vertices v_0..v_3 (|v_a| = 1, sum v_a = 0, (3/4) sum v_a v_a^T = I)
const TET_S: f32 = 0.57735026919;
const TET_V0 = vec3<f32>( TET_S,  TET_S,  TET_S);
const TET_V1 = vec3<f32>( TET_S, -TET_S, -TET_S);
const TET_V2 = vec3<f32>(-TET_S,  TET_S, -TET_S);
const TET_V3 = vec3<f32>(-TET_S, -TET_S,  TET_S);
const TET_VERTS = array<vec3<f32>, 4>(TET_V0, TET_V1, TET_V2, TET_V3);

// Fast Lipschitz lower-bound world signed distance (1 scalar eval_shape_lb call with early-cutoff)
fn eval_body_lower_bound(bi: u32, pose: BodyPose, st: BodyStatic, p_world: vec3<f32>, t: f32, d_cut: f32) -> f32 {
  let shape_id = st.info.x;
  let meta_y = st.info.y;
  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;
  let lip = max(st.lame_vol.w, 1.0);

  let Y = q_rot_inv(pose.quat, p_world - body_world_pos(pose));
  if (m_modes == 0u) {
    return eval_shape_lb(shape_id, Y, pose.s, t, d_cut * lip) / lip;
  }
  let X = map_inverse(mode_group, Y, pose.s);
  let a_exp = map_exp_diag(mode_group, pose.s);
  let min_stretch = min(a_exp.x, min(a_exp.y, a_exp.z));
  let f0 = eval_shape(shape_id, X, pose.s, t);
  let scale = select(min_stretch / (lip * 1.35), max(a_exp.x, max(a_exp.y, a_exp.z)) * 1.35, f0 < 0.0);
  return f0 * scale;
}

struct WorldSdfGrad {
  d_tilde: f32,
  n_out: vec3<f32>,
  inv_gn: f32,
  X_rest: vec3<f32>,
  Finv: mat3x3<f32>,
};

// Exact slope-normalized world SDF and analytic forward-AD gradient
fn eval_body_sdf_grad_pose(bi: u32, pose: BodyPose, st: BodyStatic, p_world: vec3<f32>, t: f32) -> WorldSdfGrad {
  let shape_id = st.info.x;
  let meta_y = st.info.y;
  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;

  let Y = q_rot_inv(pose.quat, p_world - body_world_pos(pose));
  let X = select(map_inverse(mode_group, Y, pose.s), Y, m_modes == 0u);
  let vg = eval_shape_grad(shape_id, X, pose.s, t);
  var g_body = vg.yzw;
  var Finv = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
  if (m_modes > 0u) {
    let Fm = map_F(mode_group, X, pose.s);
    Finv = sdp_inv3(Fm);
    g_body = vec3<f32>(dot(Finv[0], g_body), dot(Finv[1], g_body), dot(Finv[2], g_body));
  }
  let g_world = q_rot(pose.quat, g_body);
  let raw_len = length(g_world);
  let lip = max(st.lame_vol.w, 1.0);
  let near_w = clamp(abs(vg.x) / max(0.08 * st.bbox_h_feat.w * lip, 1e-5), 0.0, 1.0);
  let floor_gn = mix(0.65 * lip, lip, near_w);
  let gn = select(max(raw_len, 0.25), clamp(raw_len, floor_gn, lip), m_modes == 0u && st.lame_vol.w > 1.01);
  let inv_gn = 1.0 / gn;
  let n_out = select(vec3<f32>(0.0, 0.0, 1.0), g_world / raw_len, raw_len > 1e-12);
  var d_tilde = vg.x * inv_gn;
  if (m_modes == 0u && d_tilde < 0.0) {
    let min_h = min(st.bbox_h_feat.x, min(st.bbox_h_feat.y, st.bbox_h_feat.z));
    d_tilde = max(d_tilde, -min_h);
  }
  return WorldSdfGrad(d_tilde, n_out, inv_gn, X, Finv);
}

struct TetSample {
  d_bar: f32,
  d_raw: f32,
  g_tet: vec3<f32>,
  n_ad: vec3<f32>,
  inv_gn: f32,
  X_rest: vec3<f32>,
  Finv: mat3x3<f32>,
};

struct TetFast {
  d_bar: f32,
  g_tet: vec3<f32>,
  f_raw: f32,
  g_raw: vec3<f32>,
};

// 4-point tetrahedral mollified field & crease-safe gradient at stencil radius eps_s
// Uses 1 center forward-AD evaluation + 4 pure scalar eval_shape samples scaled by fixed center inv_gn!
fn eval_tet_mollified(bi: u32, pose: BodyPose, st: BodyStatic, p: vec3<f32>, eps_s: f32, t: f32) -> TetSample {
  let c_ev = eval_body_sdf_grad_pose(bi, pose, st, p, t);
  let ign = c_ev.inv_gn;
  let shape_id = st.info.x;
  let m_modes = (st.info.y >> 8u) & 0xffu;
  let min_h = min(st.bbox_h_feat.x, min(st.bbox_h_feat.y, st.bbox_h_feat.z));
  let q_inv = q_conj(pose.quat);
  var d_sum = 0.0;
  var g_sum = vec3<f32>(0.0);
  for (var vi = 0u; vi < 4u; vi = vi + 1u) {
    let tv = TET_VERTS[vi];
    let dY = q_rot(q_inv, eps_s * tv);
    var dv = 0.0;
    if (m_modes == 0u) {
      dv = max(eval_shape(shape_id, c_ev.X_rest + dY, pose.s, t) * ign, -min_h);
    } else {
      dv = eval_shape(shape_id, c_ev.X_rest + c_ev.Finv * dY, pose.s, t) * ign;
    }
    d_sum = d_sum + dv;
    g_sum = g_sum + dv * tv;
  }
  let d_bar = 0.25 * d_sum;
  let g_tet = (0.75 / max(eps_s, 1e-8)) * g_sum;
  return TetSample(d_bar, c_ev.d_tilde, g_tet, c_ev.n_out, ign, c_ev.X_rest, c_ev.Finv);
}

// Lightweight 4-scalar tetrahedral stencil evaluator on rigid bodies (zero Dual3 forward-AD calls!)
fn eval_tet_step(bi: u32, pose: BodyPose, st: BodyStatic, p: vec3<f32>, eps_s: f32, t: f32) -> TetFast {
${hasModes ? `  let m_modes = (st.info.y >> 8u) & 0xffu;
  if (m_modes > 0u) {
    let tm = eval_tet_mollified(bi, pose, st, p, eps_s, t);
    return TetFast(tm.d_bar, tm.g_tet, tm.d_bar, tm.g_tet);
  }` : '  void_unused(f32(bi));'}
  let shape_id = st.info.x;
  let lip = max(st.lame_vol.w, 1.0);
  let X_c = q_rot_inv(pose.quat, p - body_world_pos(pose));
  let q_inv = q_conj(pose.quat);
  var f_sum = 0.0;
  var g_sum = vec3<f32>(0.0);
  for (var vi = 0u; vi < 4u; vi = vi + 1u) {
    let tv = TET_VERTS[vi];
    let fk = eval_shape(shape_id, X_c + q_rot(q_inv, eps_s * tv), pose.s, t);
    f_sum = f_sum + fk;
    g_sum = g_sum + fk * tv;
  }
  let f_bar = 0.25 * f_sum;
  let g_raw = (0.75 / max(eps_s, 1e-8)) * g_sum;
  let inv_sc = select(1.0, 1.0 / clamp(length(g_raw), 0.72 * lip, lip), st.lame_vol.w > 1.001);
  let min_h = min(st.bbox_h_feat.x, min(st.bbox_h_feat.y, st.bbox_h_feat.z));
  return TetFast(max(f_bar * inv_sc, -min_h), g_raw * inv_sc, f_bar, g_raw);
}

// Single-call-site register-slim rigid pair tetrahedral evaluator (precomputed Rt & zero BodyStatic copies!)
fn eval_tet_pair_rigid(
  pos_a: vec3<f32>, Rt_a: mat3x3<f32>, s_a: vec4<f32>, sid_a: u32, lip_a: f32, minh_a: f32,
  pos_b: vec3<f32>, Rt_b: mat3x3<f32>, s_b: vec4<f32>, sid_b: u32, lip_b: f32, minh_b: f32,
  p: vec3<f32>, eps_s: f32, t: f32
) -> array<TetFast, 2> {
  var out: array<TetFast, 2>;
  let h_s3 = eps_s * 0.5773502691896258;
  let g_s3 = 0.4330127018922193 / max(eps_s, 1e-8);
  for (var side = 0u; side < 2u; side = side + 1u) {
    var X_c = Rt_a * (p - pos_a);
    var Rt = Rt_a;
    var sv = s_a;
    var sid = sid_a;
    var lip = lip_a;
    var minh = minh_a;
    if (side == 1u) {
      X_c = Rt_b * (p - pos_b);
      Rt = Rt_b;
      sv = s_b;
      sid = sid_b;
      lip = lip_b;
      minh = minh_b;
    }
    let c0 = Rt[0] * h_s3;
    let c1 = Rt[1] * h_s3;
    let c2 = Rt[2] * h_s3;
    var f0 = 0.0; var f1 = 0.0; var f2 = 0.0; var f3 = 0.0;
    for (var vi = 0u; vi < 4u; vi = vi + 1u) {
      let d01 = select(c0 - c1, c0 + c1, (vi & 3u) == 0u || (vi & 3u) == 3u);
      let off = select(-d01 + select(-c2, c2, vi == 3u), d01 + select(c2, -c2, vi == 1u), vi < 2u);
      let fk = eval_shape(sid, X_c + off, sv, t);
      if (vi == 0u) { f0 = fk; } else if (vi == 1u) { f1 = fk; } else if (vi == 2u) { f2 = fk; } else { f3 = fk; }
    }
    let f_bar = 0.25 * (f0 + f1 + f2 + f3);
    let g_raw = vec3<f32>((f0 + f1) - (f2 + f3), (f0 + f2) - (f1 + f3), (f0 + f3) - (f1 + f2)) * g_s3;
    let inv_sc = select(1.0, 1.0 / clamp(length(g_raw), 0.72 * lip, lip), lip > 1.001);
    out[side] = TetFast(max(f_bar * inv_sc, -minh), g_raw * inv_sc, f_bar, g_raw);
  }
  return out;
}

fn eval_tet_inner_mean(pose: BodyPose, st: BodyStatic, X_center: vec3<f32>, Finv: mat3x3<f32>, eps_inner: f32, ign: f32, t: f32) -> f32 {
  let shape_id = st.info.x;
  let m_modes = (st.info.y >> 8u) & 0xffu;
  let min_h = min(st.bbox_h_feat.x, min(st.bbox_h_feat.y, st.bbox_h_feat.z));
  let Rt_in = transpose(q_to_mat(pose.quat));
  let h_in = eps_inner * 0.5773502691896258;
  let c0 = Rt_in[0] * h_in;
  let c1 = Rt_in[1] * h_in;
  let c2 = Rt_in[2] * h_in;
  var d_sum = 0.0;
  for (var vi = 0u; vi < 4u; vi = vi + 1u) {
    let d01 = select(c0 - c1, c0 + c1, (vi & 3u) == 0u || (vi & 3u) == 3u);
    let dY = select(-d01 + select(-c2, c2, vi == 3u), d01 + select(c2, -c2, vi == 1u), vi < 2u);
    if (m_modes == 0u) {
      d_sum = d_sum + max(eval_shape(shape_id, X_center + dY, pose.s, t) * ign, -min_h);
    } else {
      d_sum = d_sum + eval_shape(shape_id, X_center + Finv * dY, pose.s, t) * ign;
    }
  }
  return 0.25 * d_sum;
}

struct PolishedContact {
  valid: bool,
  medial_cand: bool,
  p_world: vec3<f32>,
  n_ba: vec3<f32>,
  gap: f32,
  XA: vec3<f32>,
  XB: vec3<f32>,
};

struct SubgradHess2 {
  v1: vec3<f32>,
  v2: vec3<f32>,
  k: vec2<f32>,
};

fn pmin_sub(ga: vec3<f32>, gb: vec3<f32>) -> vec3<f32> {
  let d = ga - gb;
  return mix(ga, gb, clamp(dot(ga, d) / max(dot(d, d), 1e-12), 0.0, 1.0));
}

// 2-probe symmetric tangential Hessian of pmin_sub(g_tet_A, g_tet_B) (1 loop over 2 directions!)
fn eval_pmin_hess2(
  a: u32, pose_a: BodyPose, st_a: BodyStatic,
  b: u32, pose_b: BodyPose, st_b: BodyStatic,
  p: vec3<f32>, eps_s: f32, ph: f32, gs: vec3<f32>, nd: vec3<f32>, t: f32
) -> SubgradHess2 {
  let ln = length(nd);
  if (!(ln > 1e-6)) {
    return SubgradHess2(vec3<f32>(0.0), vec3<f32>(0.0), vec2<f32>(0.0));
  }
  let nw = nd / ln;
  let u1 = build_tangent_basis(nw);
  let u2 = cross(nw, u1);

  var dg0 = vec3<f32>(0.0);
  var dg1 = vec3<f32>(0.0);
  for (var dir_i = 0u; dir_i < 2u; dir_i = dir_i + 1u) {
    let u_dir = select(u1, u2, dir_i == 1u);
    let pq = p + ph * u_dir;
    let taq = eval_tet_step(a, pose_a, st_a, pq, eps_s, t);
    let tbq = eval_tet_step(b, pose_b, st_b, pq, eps_s, t);
    let dgk = (pmin_sub(taq.g_tet, tbq.g_tet) - gs) / ph;
    if (dir_i == 0u) { dg0 = dgk; } else { dg1 = dgk; }
  }

  let h11 = dot(u1, dg0);
  let h22 = dot(u2, dg1);
  let h12 = 0.5 * (dot(u1, dg1) + dot(u2, dg0));
  let hm = 0.5 * (h11 + h22);
  let hd = 0.5 * (h11 - h22);
  let hr = sqrt(hd * hd + h12 * h12);
  var v = select(vec2<f32>(h12, hr - hd), vec2<f32>(hr + hd, h12), hd > 0.0);
  let lv = length(v);
  v = select(vec2<f32>(1.0, 0.0), v / lv, lv > 1e-9 * (abs(hm) + hr) && lv > 0.0);
  let v1 = v.x * u1 + v.y * u2;
  return SubgradHess2(v1, cross(nw, v1), vec2<f32>(hm + hr, hm - hr));
}

// Unified Crease-Safe Mollified Polish + pmin Principal-Curvature Newton + Envelope Zero-Stencil Extrapolation
// pol_mode: 0u = balance-only (deform/wave carried), 1u = carried rigid curvature-filtered Newton, 2u = full B&B Barzilai-Borwein
fn polish_witness_pair(
  a: u32, pose_a: BodyPose, st_a: BodyStatic,
  b: u32, pose_b: BodyPose, st_b: BodyStatic,
  p_init: vec3<f32>,
  s_pair: f32,
  eps_s: f32,
  iters: u32,
  pol_mode: u32,
  swept_patch: bool,
  swept_impact: bool,
  t: f32,
  max_gap_keep: f32
) -> PolishedContact {
  var p = p_init;
  let pos_a_p = body_world_pos(pose_a);
  let pos_b_p = body_world_pos(pose_b);
  let Rt_a_p = transpose(q_to_mat(pose_a.quat));
  let Rt_b_p = transpose(q_to_mat(pose_b.quat));
  let sid_a_p = st_a.info.x;
  let sid_b_p = st_b.info.x;
  let lip_a_p = select(1.0, max(st_a.lame_vol.w, 1.0), st_a.lame_vol.w > 1.001);
  let lip_b_p = select(1.0, max(st_b.lame_vol.w, 1.0), st_b.lame_vol.w > 1.001);
  let minh_a_p = min(st_a.bbox_h_feat.x, min(st_a.bbox_h_feat.y, st_a.bbox_h_feat.z));
  let minh_b_p = min(st_b.bbox_h_feat.x, min(st_b.bbox_h_feat.y, st_b.bbox_h_feat.z));
  let sa_p = pose_a.s;
  let sb_p = pose_b.s;
${hasModes ? `  let rigid_pair_p = (((st_a.info.y | st_b.info.y) >> 8u) & 0xffu) == 0u;
  var fa: TetFast;
  var fb: TetFast;
  if (rigid_pair_p) {
    let f0 = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, p, eps_s, t);
    fa = f0[0]; fb = f0[1];
  } else {
    fa = eval_tet_step(a, pose_a, st_a, p, eps_s, t);
    fb = eval_tet_step(b, pose_b, st_b, p, eps_s, t);
  }` : `  let f0 = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, p, eps_s, t);
  var fa = f0[0];
  var fb = f0[1];`}
  var gs = pmin_sub(fa.g_tet, fb.g_tet);
  var n0 = vec3<f32>(0.0, 0.0, 1.0);

  var newton = false;
  var tang = pol_mode == 2u;
  var V1 = vec3<f32>(0.0);
  var V2 = vec3<f32>(0.0);
  var ik = vec2<f32>(0.0);
  var sc = 1.0;

${enableHessMode1 ? `  if (pol_mode == 1u) {
    let smooth_seed = (dot(fa.g_tet, fa.g_tet) > 0.97) && (dot(fb.g_tet, fb.g_tet) > 0.97);
    if (smooth_seed) {
      let L_curv = min(st_a.bbox_c_r.w, st_b.bbox_c_r.w);
      let kt = 0.38 / max(L_curv, 1e-6);
      let ph = max(eps_s, 0.02 * s_pair);
      let H = eval_pmin_hess2(a, pose_a, st_a, b, pose_b, st_b, p, eps_s, ph, gs, fa.g_tet - fb.g_tet, t);
      if (dot(H.v1, H.v1) > 0.0) {
        V1 = H.v1;
        V2 = H.v2;
        ik = select(vec2<f32>(0.0), 1.0 / max(H.k, vec2<f32>(1e-6)), H.k > vec2<f32>(kt));
        newton = true;
        tang = ik.x > 0.0 || ik.y > 0.0;
      }
    } else {
      tang = false;
    }
  }` : ''}

  // On a swept shell the thickness bounds normal motion, but can be
  // much too short for the search along the tangent plane. Resolve the
  // extremum before using its moment arm for the impact impulse.
  let radius = min(st_a.bbox_c_r.w, st_b.bbox_c_r.w);
  let thin_span = select(s_pair, max(s_pair, 0.5 * radius), swept_patch);
  let L_pol = select(max(s_pair, 0.60 * radius), thin_span, is_thin_geom(st_a) || is_thin_geom(st_b));
  void_unused(max_gap_keep);
  var st = select(eps_s / max(length(gs), 1e-3), 0.14 * L_pol, pol_mode == 2u);

${cfg.smallRigid ? '  var limit = iters;\n' : ''}  for (var it = 0u; it < ${cfg.smallRigid ? 'limit' : 'iters'}; it = it + 1u) {
    var nn = fa.g_tet - fb.g_tet;
    let l_nn = length(nn);
    if (l_nn > 1e-6) { nn = nn / l_nn; } else { nn = n0; }
    n0 = nn;

    var dt = select(vec3<f32>(0.0), -gs * st, tang);
    let max_dt = select(0.35 * s_pair, 0.22 * L_pol, pol_mode == 2u);
    if (newton && tang) {
      dt = -sc * (ik.x * dot(gs, V1) * V1 + ik.y * dot(gs, V2) * V2);
    }
    let l_dt = length(dt);
    if (l_dt > max_dt && l_dt > 1e-12) {
      dt = dt * (max_dt / l_dt);
    }

    let bal_cap = select(0.35 * s_pair, 0.22 * L_pol, pol_mode == 2u);
    let bal = clamp((fb.d_bar - fa.d_bar) / max(l_nn, 0.5), -bal_cap, bal_cap) * nn;
    var y = p + bal + dt;
    if (pol_mode == 2u) {
      let off_seed = y - p_init;
      let l_off = length(off_seed);
      let max_rad_seed = ${cfg.multiLaneRigid ? '0.42' : '0.28'} * L_pol;
      if (l_off > max_rad_seed && l_off > 1e-12) {
        y = p_init + off_seed * (max_rad_seed / l_off);
      }
    }
${hasModes ? `    var fay: TetFast;
    var fby: TetFast;
    if (rigid_pair_p) {
      let fy = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, y, eps_s, t);
      fay = fy[0]; fby = fy[1];
    } else {
      fay = eval_tet_step(a, pose_a, st_a, y, eps_s, t);
      fby = eval_tet_step(b, pose_b, st_b, y, eps_s, t);
    }` : `    let fy = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, y, eps_s, t);
    let fay = fy[0];
    let fby = fy[1];`}
    let gy = pmin_sub(fay.g_tet, fby.g_tet);

    var ok = max(fay.d_bar, fby.d_bar) <= max(fa.d_bar, fb.d_bar) + 1e-7 * s_pair;
    if (newton && tang) {
      let m0 = vec2<f32>(dot(gs, V1), dot(gs, V2)) * sign(ik);
      let m1 = vec2<f32>(dot(gy, V1), dot(gy, V2)) * sign(ik);
      ok = dot(m1, m1) <= dot(m0, m0);
    }
    let dy = y - p;
${useSecant ? '    let secant = gy - gs;' : ''}
    if (ok) {
      p = y;
      fa = fay;
      fb = fby;
      gs = gy;
    }
    let conv_tol2 = select(4e-9, 2e-6, COARSE_SEARCH && !swept_patch) * s_pair * s_pair;
    if (ok && dot(dy, dy) < conv_tol2) {
      break;
    }
${cfg.smallRigid ? `    // A seed near intersecting creases may still report daylight
    // while both bodies overlap. Continue only a fresh, unconverged
    // search within the seed trust radius, including moving pairs.
    if (it + 1u == iters && pol_mode == 2u && !swept_impact) {
      let d = max(fa.d_bar, fb.d_bar);
      if (d > 0. && d < 0.28 * L_pol) { limit = max(limit, 36u); }
    }
` : ''}
    if (pol_mode == 2u) {
      let d2 = dot(dt, dt);
      let c_sec = dot(dt, ${useSecant ? 'secant' : 'gy - gs'});
      var sn = select(2.0 * st, d2 / max(c_sec, 1e-18), c_sec * L_pol > d2);
      if (!ok) {
        sn = min(sn, 0.25 * st);
      }
      st = min(sn, select(0.5, 2.0, swept_patch) * L_pol);
    } else if (!ok) {
      sc = sc * 0.5;
    }
  }

  if (COARSE_SEARCH && (fa.d_bar + fb.d_bar) > max_gap_keep + 0.08 * s_pair) {
    return PolishedContact(false, false, p, vec3<f32>(0.0, 0.0, 1.0), fa.d_bar + fb.d_bar, vec3<f32>(0.0), vec3<f32>(0.0));
  }

  // Guarded final medial balance step (never jump off an outer rib into a hollow pore!)
  if (abs(fb.d_bar - fa.d_bar) > select(0.0, 0.20 * eps_s, COARSE_SEARCH)) {
    let nn_f = fa.g_tet - fb.g_tet;
    let l_f = length(nn_f);
    let dir_f = select(n0, nn_f / l_f, l_f > 1e-6);
    let bal_lim_f = select(0.10 * s_pair, 0.25 * s_pair, iters == 0u);
    let bal_f = clamp((fb.d_bar - fa.d_bar) / max(l_f, 0.5), -bal_lim_f, bal_lim_f) * dir_f;
    let p_f = p + bal_f;
${hasModes ? `    var faf: TetFast;
    var fbf: TetFast;
    if (rigid_pair_p) {
      let ff = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, p_f, eps_s, t);
      faf = ff[0]; fbf = ff[1];
    } else {
      faf = eval_tet_step(a, pose_a, st_a, p_f, eps_s, t);
      fbf = eval_tet_step(b, pose_b, st_b, p_f, eps_s, t);
    }` : `    let ff = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, p_f, eps_s, t);
    let faf = ff[0];
    let fbf = ff[1];`}
    if (max(faf.d_bar, fbf.d_bar) <= max(fa.d_bar, fb.d_bar) + 1e-6 * s_pair) {
      p = p_f;
      fa = faf;
      fb = fbf;
    }
  }
${!hasModes && Boolean(cfg.largeScene) ? `  let X_ca_f = Rt_a_p * (p - pos_a_p);
  let X_cb_f = Rt_b_p * (p - pos_b_p);
  let inv_gn_a = select(1.0, 1.0 / clamp(length(fa.g_raw), 0.72 * lip_a_p, lip_a_p), lip_a_p > 1.001);
  let inv_gn_b = select(1.0, 1.0 / clamp(length(fb.g_raw), 0.72 * lip_b_p, lip_b_p), lip_b_p > 1.001);
  let d_raw_a = max(eval_shape(sid_a_p, X_ca_f, sa_p, t) * inv_gn_a, -minh_a_p);
  let d_raw_b = max(eval_shape(sid_b_p, X_cb_f, sb_p, t) * inv_gn_b, -minh_b_p);
  let ga_l0 = length(fa.g_tet);
  let gb_l0 = length(fb.g_tet);
  let Id3 = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
  let ta = TetSample(fa.d_bar, d_raw_a, fa.g_tet, select(vec3<f32>(0.0, 0.0, -1.0), fa.g_tet / ga_l0, ga_l0 > 1e-6), inv_gn_a, X_ca_f, Id3);
  let tb = TetSample(fb.d_bar, d_raw_b, fb.g_tet, select(vec3<f32>(0.0, 0.0,  1.0), fb.g_tet / gb_l0, gb_l0 > 1e-6), inv_gn_b, X_cb_f, Id3);` : !hasModes ? `  let ca_ev = eval_body_sdf_grad_pose(a, pose_a, st_a, p, t);
  let cb_ev = eval_body_sdf_grad_pose(b, pose_b, st_b, p, t);
  var ta = TetSample(max(fa.f_raw * ca_ev.inv_gn, -minh_a_p), ca_ev.d_tilde, fa.g_raw * ca_ev.inv_gn, ca_ev.n_out, ca_ev.inv_gn, ca_ev.X_rest, ca_ev.Finv);
  if (fa.f_raw * ca_ev.inv_gn <= -0.8 * minh_a_p) { ta = eval_tet_mollified(a, pose_a, st_a, p, eps_s, t); }
  var tb = TetSample(max(fb.f_raw * cb_ev.inv_gn, -minh_b_p), cb_ev.d_tilde, fb.g_raw * cb_ev.inv_gn, cb_ev.n_out, cb_ev.inv_gn, cb_ev.X_rest, cb_ev.Finv);
  if (fb.f_raw * cb_ev.inv_gn <= -0.8 * minh_b_p) { tb = eval_tet_mollified(b, pose_b, st_b, p, eps_s, t); }` : `  let ta = eval_tet_mollified(a, pose_a, st_a, p, eps_s, t);
  let tb = eval_tet_mollified(b, pose_b, st_b, p, eps_s, t);`}

  let ga_len = length(ta.g_tet);
  let gb_len = length(tb.g_tet);
  let ga_tet_u = select(vec3<f32>(0.0, 0.0, -1.0), ta.g_tet / ga_len, ga_len > 1e-6);
  let gb_tet_u = select(vec3<f32>(0.0, 0.0,  1.0), tb.g_tet / gb_len, gb_len > 1e-6);

  // Smooth-patch exact bypass (RESEARCH_NOTES §1.1): |1 - |g|^2| < 0.015 => smooth C1 patch (rejects C0 slope jumps too!)
  let var_a = abs(1.0 - ga_len * ga_len);
  let var_b = abs(1.0 - gb_len * gb_len);
${cfg.smallRigid ? `  // The outer stencil can straddle the rim of a smooth patch.
  // At an already stationary pair of opposing normals, the center
  // values give the zero-radius limit directly. Require both stencils
  // to see the same faces so an unrelated branch cannot take over.
  let stationary = max(abs(ta.d_raw), abs(tb.d_raw)) < eps_s &&
      length(ta.n_ad + tb.n_ad) < 1e-5 &&
      min(dot(ga_tet_u, ta.n_ad), dot(gb_tet_u, tb.n_ad)) > 0.98;
` : ''}  let smooth_a = ${cfg.smallRigid ? 'stationary || ' : ''}((var_a < 0.015) && (abs(ta.d_bar - ta.d_raw) < 0.08 * eps_s));
  let smooth_b = ${cfg.smallRigid ? 'stationary || ' : ''}((var_b < 0.015) && (abs(tb.d_bar - tb.d_raw) < 0.08 * eps_s));
  var ga_u = select(ga_tet_u, ta.n_ad, smooth_a);
  var gb_u = select(gb_tet_u, tb.n_ad, smooth_b);

  // Continuous gradient-variance normal weighting (pnormal §2.1)
  let w_a = 1.0 / (var_a + 1e-3);
  let w_b = 1.0 / (var_b + 1e-3);
  var n_vec = w_b * gb_u - w_a * ga_u;
  let n_len = length(n_vec);
  if (n_len < 0.25 * (w_a + w_b)) {
    let feat_a = st_a.bbox_h_feat.w;
    let feat_b = st_b.bbox_h_feat.w;
    if (feat_b > 2.5 * feat_a && gb_len > 1e-5) {
      n_vec = gb_u;
    } else if (feat_a > 2.5 * feat_b && ga_len > 1e-5) {
      n_vec = -ga_u;
    } else {
      let dc = body_rel_pos(pose_a, pose_b);
      let d_loc = q_rot_inv(pose_a.quat, dc);
      let inv_h2 = 1.0 / max(st_a.bbox_h_feat.xyz * st_a.bbox_h_feat.xyz, vec3<f32>(1e-10));
      let n_ellip = q_rot(pose_a.quat, d_loc * inv_h2);
      n_vec = select(vec3<f32>(0.0, 0.0, 1.0), normalize(n_ellip), length(n_ellip) > 1e-8);
    }
  } else {
    n_vec = n_vec / n_len;
    if (!COARSE_SEARCH && ga_len > 1e-6 && gb_len > 1e-6 && max(var_a, var_b) < 0.10 && max(ta.d_bar, tb.d_bar) <= 0.05 * s_pair) {
      var dis = ga_u + gb_u;
      dis = dis - dot(dis, n_vec) * n_vec;
      let ld = length(dis);
      if (ld > 1e-3) {
        let p_pr = p + eps_s * (dis / ld);
${hasModes ? `        var tap: TetFast;
        var tbp: TetFast;
        if (rigid_pair_p) {
          let fp = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, p_pr, eps_s, t);
          tap = fp[0]; tbp = fp[1];
        } else {
          tap = eval_tet_step(a, pose_a, st_a, p_pr, eps_s, t);
          tbp = eval_tet_step(b, pose_b, st_b, p_pr, eps_s, t);
        }` : `        let fp = eval_tet_pair_rigid(pos_a_p, Rt_a_p, sa_p, sid_a_p, lip_a_p, minh_a_p, pos_b_p, Rt_b_p, sb_p, sid_b_p, lip_b_p, minh_b_p, p_pr, eps_s, t);
        let tap = fp[0];
        let tbp = fp[1];`}
        let pa = length(tap.g_tet);
        let pb = length(tbp.g_tet);
        if (pa > 1e-6 && pb > 1e-6) {
          let ha = length(tap.g_tet / pa - ga_tet_u) / eps_s;
          let hb = length(tbp.g_tet / pb - gb_tet_u) / eps_s;
          let eps_c = 1e-3 * (ha + hb) + 1e-3 / max(s_pair, 1e-6);
          let m_n = (ha + eps_c) * gb_u - (hb + eps_c) * ga_u;
          let lm = length(m_n);
          if (lm > 1e-6 * (ha + hb + 2.0 * eps_c)) {
            n_vec = normalize(mix(n_vec, m_n / lm, smoothstep(1e-3, 4e-3, ld)));
          }
        }
      }
    }
  }

  // Stationary Envelope-Theorem Zero-Stencil Gap Extrapolation (ptrue §1.2)
  let dg_opt = ta.g_tet - tb.g_tet;
  let t_opt = clamp(dot(ta.g_tet, dg_opt) / max(dot(dg_opt, dg_opt), 1e-12), 0.0, 1.0);
  let g_sub_f = (1.0 - t_opt) * ta.g_tet + t_opt * tb.g_tet;
  let g_sub_tan_len = length(g_sub_f - dot(g_sub_f, n_vec) * n_vec);

  var gap = 0.0;
  var da_eff = select(ta.d_bar, ta.d_raw, smooth_a);
  var db_eff = select(tb.d_bar, tb.d_raw, smooth_b);
  if (smooth_a && smooth_b) {
    gap = ta.d_raw + tb.d_raw;
${cfg.drivenBoundary || cfg.undampedElastic ? `    // Balance alone can leave a ring of probes around a single
    // smooth minimum. On rebound even an unloaded probe contributes
    // stiffness at the wrong moment arm. Follow the analytic normal
    // mismatch, accepting only downhill steps on the same patch.
${cfg.undampedElastic ? `    let refine = !swept_impact &&
        ((is_free_deform(st_a) && st_a.lame_vol.x > 0. && all(st_a.sp_d == vec4f(0))) ||
         (is_free_deform(st_b) && st_b.lame_vol.x > 0. && all(st_b.sp_d == vec4f(0))));`
      : `    // A passive support can share a graph with a moving boundary.
    // Locate the smooth minimum to the same accuracy.
    let fixed = (st_a.info.y >> 8u) == (2u << 8u) || (st_b.info.y >> 8u) == (2u << 8u);
    let refine = fixed || ((st_a.info.y | st_b.info.y) & 0xff000000u) != 0u ||
                 ((st_a.info.w | st_b.info.w) & 0x1ffffu) != 0u;`}
    // A moving surface may already have closed a substantial part of
    // a feature in the predictor. Resolve the entire smooth basin
    // before choosing pressure points, including on the first impact.
    for (var j = 0u; j < 3u; j++) {
      if (!refine || abs(gap) >= 0.25 * s_pair || dot(ga_u, gb_u) >= -0.8) { break; }
      let axis_n = normalize(gb_u - ga_u);
      let mismatch = ga_u + gb_u;
      let tangent = mismatch - axis_n * dot(mismatch, axis_n);
      let residual = length(tangent);
      if (residual < ${cfg.undampedElastic ? '1e-7' : '1e-6'}) {
        n_vec = axis_n;
      } else {
        let axis = tangent / residual;
        let y = p + eps_s * axis;
        let ha = dot(eval_body_sdf_grad_pose(a, pose_a, st_a, y, t).n_out - ga_u, axis);
        let hb = dot(eval_body_sdf_grad_pose(b, pose_b, st_b, y, t).n_out - gb_u, axis);
        if (ha + hb >= 1e-5 && max(abs(ha), abs(hb)) <= 0.25) {
          n_vec = normalize(ha * gb_u - hb * ga_u);
          let slide = -axis * min(0.30 * s_pair, eps_s * residual / (ha + hb));
          let trial = p + slide + 0.5 * (da_eff - db_eff) * axis_n;
          let qa = eval_body_sdf_grad_pose(a, pose_a, st_a, trial, t);
          let qb = eval_body_sdf_grad_pose(b, pose_b, st_b, trial, t);
          let next_gap = qa.d_tilde + qb.d_tilde;
          if (length(qa.n_out + qb.n_out) <= residual && next_gap <= gap + 1e-5 * s_pair) {
            p = trial;
            gap = next_gap;
            ga_u = qa.n_out;
            gb_u = qb.n_out;
            da_eff = qa.d_tilde;
            db_eff = qb.d_tilde;
            n_vec = normalize(gb_u - ga_u);
            continue;
          }
        }
      }
      break;
    }` : ''}
  } else {
    let max_eff = max(da_eff, db_eff);
    let free_wheel_g = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
    let thin_plate_g = !free_wheel_g && (((st_a.info.y | st_b.info.y) & 0xff00u) == 0u) && (is_thin_geom(st_a) || is_thin_geom(st_b));
    let base_gap = select(2.0 * max_eff, min(2.0 * max_eff, da_eff + db_eff), max_eff <= 0.0 && (${cfg.multiLaneRigid ? 'true' : '!thin_plate_g'}));
    var dv = 0.0;
    var gamma_crease = 0.0;
    if (max_eff <= 3.0 * eps_s) {
      let eps_in = 0.75 * eps_s;
      if (!smooth_a && (1.0 - t_opt) > 0.0) {
        let da_in = eval_tet_inner_mean(pose_a, st_a, ta.X_rest, ta.Finv, eps_in, ta.inv_gn, t);
        dv = dv + 4.0 * (1.0 - t_opt) * (ta.d_bar - da_in);
      }
      if (!smooth_b && t_opt > 0.0) {
        let db_in = eval_tet_inner_mean(pose_b, st_b, tb.X_rest, tb.Finv, eps_in, tb.inv_gn, t);
        dv = dv + 4.0 * t_opt * (tb.d_bar - db_in);
      }
      gamma_crease = clamp(abs(dv) / max(0.02 * eps_s, 1e-8) - 1.0, 0.0, 1.0);
    }
    gap = base_gap - 2.0 * gamma_crease * dv;
  }

  let mode_a = st_a.info.y & 0xffu;
  let m_a = (st_a.info.y >> 8u) & 0xffu;
  let mode_b = st_b.info.y & 0xffu;
  let m_b = (st_b.info.y >> 8u) & 0xffu;

${cfg.freeSliding ? `  // A smooth fixed wall defines the entire frictionless reaction
  // direction. Averaging with the moving surface's normal at a
  // slightly tilted edge would introduce a tangential impulse.
  // A swept hit already has a common impact normal and moment arm.
  if (!swept_impact && min(st_a.eig_mu.w, st_b.eig_mu.w) == 0.0) {
    if (pose_a.delta.w == 0.0 && smooth_a && dot(-ga_u, n_vec) > 0.98) { n_vec = -ga_u; }
    if (pose_b.delta.w == 0.0 && smooth_b && dot(gb_u, n_vec) > 0.98) { n_vec = gb_u; }
  }` : ''}
${cfg.multiLaneRigid ? `  // Deep inside two ridges the nearest faces can be on the *back*
  // of both ridges. The local normal then drives the solids farther
  // into one another. Never reinterpret a swept entry, a fixed wall,
  // or two faces with a well defined common normal.
  let overlap = max(ta.d_raw, tb.d_raw) < -0.001 * s_pair;
  if (overlap && gap < -0.02 * s_pair && !swept_impact &&
      min(pose_a.delta.w, pose_b.delta.w) > 0.0 && dot(ga_u, gb_u) > -0.98) {
    let ca = q_rot(pose_a.quat, st_a.bbox_c_r.xyz);
    let cb = q_rot(pose_b.quat, st_b.bbox_c_r.xyz);
    let dc = body_rel_pos(pose_a, pose_b) + ca - cb;
    let dist = length(dc);
    let outward = dc / max(dist, 1e-12);
    if (dist > 0.5 * (st_a.bbox_c_r.w + st_b.bbox_c_r.w) && dot(outward, n_vec) < 0.2) {
      // Only try an outward escape on exterior contacts. The witness
      // must be towards both facing ends and neither centre can be
      // inside the opposing box (including a small clearance).
      let ha = st_a.bbox_h_feat.xyz;
      let hb = st_b.bbox_h_feat.xyz;
      let extent_a = dot(abs(Rt_a_p * outward), ha);
      let extent_b = dot(abs(Rt_b_p * outward), hb);
      if (any(abs(Rt_a_p * dc) > 1.1 * ha) && any(abs(Rt_b_p * dc) > 1.1 * hb) &&
          dot((pos_a_p - p) + ca, outward) > 0.4 * extent_a &&
          dot((p - pos_b_p) - cb, outward) > 0.4 * extent_b) {
        // Test both exits in each SDF at the feature scale. Hooks and
        // other re-entrant surfaces can legitimately point inwards.
        let local_a = eval_shape(sid_a_p, Rt_a_p * (p - pos_a_p - s_pair * n_vec), sa_p, t);
        let local_b = eval_shape(sid_b_p, Rt_b_p * (p - pos_b_p + s_pair * n_vec), sb_p, t);
        let exit_a = eval_shape(sid_a_p, Rt_a_p * (p - pos_a_p - s_pair * outward), sa_p, t);
        let exit_b = eval_shape(sid_b_p, Rt_b_p * (p - pos_b_p + s_pair * outward), sb_p, t);
        if (exit_a > local_a && exit_b > local_b) { n_vec = outward; }
      }
    }
  }` : ''}
  var p_on_a = p + 0.5 * gap * n_vec;
  var p_on_b = p - 0.5 * gap * n_vec;
  if (${cfg.multiLaneRigid ? '(m_a + m_b) > 0u' : 'true'}) {
    let pa_surf = p - clamp(da_eff, -0.5 * s_pair, 0.5 * s_pair) * ga_u;
    let pb_surf = p - clamp(db_eff, -0.5 * s_pair, 0.5 * s_pair) * gb_u;
    let gap_corr = 0.5 * (gap - dot(pa_surf - pb_surf, n_vec)) * n_vec;
    p_on_a = pa_surf + gap_corr;
    p_on_b = pb_surf - gap_corr;
  }

  let Ya = q_rot_inv(pose_a.quat, p_on_a - body_world_pos(pose_a));
  let Yb = q_rot_inv(pose_b.quat, p_on_b - body_world_pos(pose_b));
  let XA = select(map_inverse(mode_a, Ya, pose_a.s), Ya, m_a == 0u);
  let XB = select(map_inverse(mode_b, Yb, pose_b.s), Yb, m_b == 0u);

  let any_grad = ga_len > 1e-5 || gb_len > 1e-5;
${cfg.multiLaneRigid ? `  // If both smooth surfaces are still clear, a large tangential
  // derivative means the point is on the way to a minimum. The rim
  // of a sliding patch can otherwise supply a false braking normal
  // when its free chord crosses the tangent plane of a fixed surface.
  let skimming = !swept_impact && min(pose_a.delta.w, pose_b.delta.w) == 0. &&
                 smooth_a && smooth_b && min(ta.d_raw, tb.d_raw) > 0. &&
                 gap > eps_s && g_sub_tan_len > 0.5;
  // A point inside both solids already proves overlap even if the two
  // local gradients turn across a crease during the last polish step.
  let valid_pol = any_grad && !skimming &&
      (overlap || dot(ga_u, gb_u) < 0.25 || dot(ga_tet_u, gb_tet_u) < 0.25 || min(ga_len, gb_len) < 0.35);
  let medial_cand = (gap <= 0.0) && !valid_pol;` : `  let motor_pol = (((st_a.info.w | st_b.info.w) >> 18u) & 1u) != 0u;
  let lax_pol_pair = motor_pol || (params.counts0.y > 20u && (is_free_deform(st_a) || is_free_deform(st_b)));
  let lax_opp = (dot(ga_u, gb_u) < 0.25 || dot(ga_tet_u, gb_tet_u) < 0.25 || min(ga_len, gb_len) < 0.35);
  let zero_g_pol = ((((st_a.info.w | st_b.info.w) >> 17u) & 1u) == 0u) && length(params.gravity.xyz) < 1e-4;
  let opposed_ok = (dot(ga_u, gb_u) < -0.50) || (max(var_a, var_b) >= 0.015 && dot(ga_tet_u, gb_tet_u) < 0.05);
  let valid_pol = any_grad && (${cfg.worldHinges ? 'lax_opp || ' : ''}select((gap <= 0.0 && (lax_opp || zero_g_pol)) || (opposed_ok && g_sub_tan_len < 0.30), lax_opp && ((gap <= 2.0 * eps_s) || (g_sub_tan_len < 0.35)), lax_pol_pair));
  let medial_cand = (gap <= 0.0) && !valid_pol && (is_thin_geom(st_a) && is_thin_geom(st_b)) && (ta.d_bar <= 0.0 && tb.d_bar <= 0.0);`}
  return PolishedContact(valid_pol, medial_cand, p, n_vec, gap, XA, XB);
}

// Thin-plate medial crossing guard: protects both thin-plate pairs (card-on-card) AND thin-plate-on-slab (card-on-table)
fn stabilize_thin_plate_pair(
  pose_a: BodyPose, pose_a0: BodyPose, st_a: BodyStatic,
  pose_b: BodyPose, pose_b0: BodyPose, st_b: BodyStatic,
  prev_pair_n_code: f32,
  pol_in: PolishedContact
) -> PolishedContact {
  var pol = pol_in;
  if (!pol.valid && !pol.medial_cand) { return pol; }
  if (((st_a.info.y | st_b.info.y) & 0xff00u) != 0u) { return pol; }
  if ((((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u) { return pol; }
  let ha = st_a.bbox_h_feat.xyz;
  let hb = st_b.bbox_h_feat.xyz;
  let min_a = min(ha.x, min(ha.y, ha.z));
  let max_a = max(ha.x, max(ha.y, max(ha.z, 1e-8)));
  let mid_a = (ha.x + ha.y + ha.z) - min_a - max_a;
  let min_b = min(hb.x, min(hb.y, hb.z));
  let max_b = max(hb.x, max(hb.y, max(hb.z, 1e-8)));
  let mid_b = (hb.x + hb.y + hb.z) - min_b - max_b;

  let thin_a = min_a < 0.10 * mid_a;
  let thin_b = min_b < 0.10 * mid_b;
  let flat_a = min_a < 0.25 * mid_a;
  let flat_b = min_b < 0.25 * mid_b;
  if (!((thin_a && flat_b) || (thin_b && flat_a))) {
    return pol;
  }

  let ax_loc = select(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), ha.y <= ha.x && ha.y <= ha.z), vec3<f32>(1.0, 0.0, 0.0), ha.x <= ha.y && ha.x <= ha.z);
  let bx_loc = select(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), hb.y <= hb.x && hb.y <= hb.z), vec3<f32>(1.0, 0.0, 0.0), hb.x <= hb.y && hb.x <= hb.z);
  let u_a = q_rot(pose_a.quat, ax_loc);
  let u_b = q_rot(pose_b.quat, bx_loc);
  let coplanar = abs(dot(u_a, u_b)) > 0.92;
  if (!(thin_a && thin_b) && !coplanar) {
    return pol;
  }

  let ca0 = body_world_pos(pose_a0) + q_rot(pose_a0.quat, st_a.bbox_c_r.xyz);
  let cb0 = body_world_pos(pose_b0) + q_rot(pose_b0.quat, st_b.bbox_c_r.xyz);
  let u_ref0 = select(q_rot(pose_b0.quat, bx_loc), q_rot(pose_a0.quat, ax_loc), thin_a);
  let u_ref = select(u_b, u_a, thin_a);
  let proj0 = dot(ca0 - cb0, u_ref0);
  let lat0 = length((ca0 - cb0) - proj0 * u_ref0);
  if (lat0 > 0.95 * (max_a + max_b)) {
    return pol;
  }

  var sgn0 = select(-1.0, 1.0, proj0 >= 0.0);
  if (prev_pair_n_code > 0.5) {
    let np_prev = oct_unpack_f32(prev_pair_n_code);
    let dp_prev = dot(np_prev, u_ref);
    if (abs(dp_prev) > 0.30) {
      sgn0 = select(-1.0, 1.0, dp_prev >= 0.0);
    }
  }
  let n_entry = sgn0 * u_ref;
  if (coplanar && prev_pair_n_code <= 0.5 && abs(proj0) <= 0.35 * (min_a + min_b) && lat0 > 0.70 * (mid_a + mid_b)) {
    return pol;
  }
  let nd = dot(pol.n_ba, n_entry);

  if (coplanar) {
    if (nd >= 0.85) {
      if (!pol.valid) { return pol; }
      pol.n_ba = n_entry;
      var xa_w_s = body_world_pos(pose_a) + q_rot(pose_a.quat, pol.XA);
      var xb_w_s = body_world_pos(pose_b) + q_rot(pose_b.quat, pol.XB);
      let corr_s = 0.5 * (pol.gap - dot(n_entry, xa_w_s - xb_w_s)) * n_entry;
      xa_w_s = xa_w_s + corr_s;
      xb_w_s = xb_w_s - corr_s;
      pol.XA = q_rot_inv(pose_a.quat, xa_w_s - body_world_pos(pose_a));
      pol.XB = q_rot_inv(pose_b.quat, xb_w_s - body_world_pos(pose_b));
      return pol;
    }
    if (nd >= 0.0 || pol.gap > 0.0) {
      pol.valid = false;
      return pol;
    }
  } else {
    if (nd >= 0.35) {
      return pol;
    }
    if (pol.gap > 0.0) {
      pol.valid = false;
      return pol;
    }
  }

  pol.valid = true;
  pol.n_ba = n_entry;
  var xa_l = q_rot_inv(pose_a.quat, pol.p_world - body_world_pos(pose_a));
  var xb_l = q_rot_inv(pose_b.quat, pol.p_world - body_world_pos(pose_b));
  let a_sgn = select(-1.0, 1.0, dot(u_a, n_entry) >= 0.0);
  let b_sgn = select(-1.0, 1.0, dot(u_b, n_entry) >= 0.0);
  xa_l = xa_l + (-a_sgn * min_a - dot(xa_l - st_a.bbox_c_r.xyz, ax_loc)) * ax_loc;
  xb_l = xb_l + ( b_sgn * min_b - dot(xb_l - st_b.bbox_c_r.xyz, bx_loc)) * bx_loc;
  pol.XA = xa_l;
  pol.XB = xb_l;
  let xa_w = body_world_pos(pose_a) + q_rot(pose_a.quat, xa_l);
  let xb_w = body_world_pos(pose_b) + q_rot(pose_b.quat, xb_l);
  pol.gap = dot(n_entry, xa_w - xb_w);
  pol.p_world = 0.5 * (xa_w + xb_w);
  return pol;
}

// Universal material-point thin-wall normal-flip guard (RESEARCH_NOTES §5)
fn apply_prev_normal_guard(
  pose_a: BodyPose, prev_a: BodyPose, st_a: BodyStatic,
  pose_b: BodyPose, prev_b: BodyPose, st_b: BodyStatic,
  xa_prev_rest: vec3<f32>, xb_prev_rest: vec3<f32>,
  prev_code_f: f32, s_pair: f32, pol_in: PolishedContact
) -> PolishedContact {
  var pol = pol_in;
  if ((!pol.valid && !pol.medial_cand) || prev_code_f < 0.5 || is_free_deform(st_a) || is_free_deform(st_b)) {
    return pol;
  }
  let n_prev = oct_unpack_f32(prev_code_f);
${cfg.freeSliding ? `  // An octahedrally quantized plane can leak velocity along a
  // frictionless wall. Keep the freshly evaluated gradient when
  // both normals agree to the precision of the cache.
  if (min(st_a.eig_mu.w, st_b.eig_mu.w) == 0.0 &&
      min(pose_a.delta.w, pose_b.delta.w) == 0.0 && length(pol.n_ba - n_prev) < 0.004) { return pol; }` : ''}
${cfg.smallRigid ? `  // At a crease the normal is set-valued. Keep the last supporting
  // plane while both material points agree with the polished gap
  // to one stencil radius. Reconstruct its lever arm at this pose.
  // Tangential motion, opening or a change of side releases the row.
  // During a straight landing the free prediction can put the midpoint
  // closer to a rim than the supporting face. Neither material arm
  // turned. Require the same stencil agreement before reusing them.
  let straight = length(pose_a.quat - prev_a.quat) + length(pose_b.quat - prev_b.quat) < 1e-6;
  let near = pol.gap < 0.025 * s_pair && pol.gap > -select(0.025, 0.12, straight) * s_pair;
  if (dot(pol.n_ba, n_prev) > 0.25 && near) {
    let arm_a = q_rot(pose_a.quat, xa_prev_rest);
    let arm_b = q_rot(pose_b.quat, xb_prev_rest);
    let delta = body_rel_pos(pose_a, pose_b) + arm_a - arm_b;
    let gap = dot(delta, n_prev);
    let midpoint = body_world_pos(pose_a) + arm_a - 0.5 * delta;
    if (length(delta - gap * n_prev) < 0.005 * s_pair && abs(gap - pol.gap) < 0.008 * s_pair) {
      return PolishedContact(pol.valid, pol.medial_cand, midpoint, n_prev, gap, xa_prev_rest, xb_prev_rest);
    }
  }` : ''}
  if (dot(pol.n_ba, n_prev) >= -0.30) {
    return pol;
  }
  let mode_a = st_a.info.y & 0xffu;
  let mode_b = st_b.info.y & 0xffu;
  let d0 = body_rel_pos(prev_a, prev_b) + q_rot(prev_a.quat, map_phi(mode_a, xa_prev_rest, prev_a.s)) - q_rot(prev_b.quat, map_phi(mode_b, xb_prev_rest, prev_b.s));
  let xa1_w = body_world_pos(pose_a) + q_rot(pose_a.quat, map_phi(mode_a, xa_prev_rest, pose_a.s));
  let xb1_w = body_world_pos(pose_b) + q_rot(pose_b.quat, map_phi(mode_b, xb_prev_rest, pose_b.s));
  let d1 = xa1_w - xb1_w;
  let g0 = dot(n_prev, d0);
  let g_lin = dot(n_prev, d1);
  let slip_step = length((d1 - g_lin * n_prev) - (d0 - g0 * n_prev));
${cfg.multiLaneRigid ? `  // A different face can become the deeper constraint at a crease.
  // Keep the old crossing plane only if the new witness is invalid or
  // the old plane accounts for its depth to within one stencil radius.
  let covered = !pol.valid || pol.gap >= g_lin - 0.008 * s_pair;
` : ''}  if (slip_step < 0.25 * s_pair && g_lin <= 0.0${cfg.multiLaneRigid ? ' && covered' : ''}) {
    pol.valid = true;
    pol.n_ba = n_prev;
    pol.gap = g_lin;
    pol.XA = xa_prev_rest;
    pol.XB = xb_prev_rest;
    pol.p_world = 0.5 * (xa1_w + xb1_w);
  }
  return pol;
}
`;
}

// Project both endpoints onto the SAME axes. With the rotation chord
// allowance, separation to the same side at both ends excludes contact
// at every intermediate time, even when the swept guard would trigger.
const WGSL_CHORD_CULL = /* wgsl */ `
fn projection_extent(m: mat3x3f, h: vec3f) -> vec3f {
  return abs(m[0])*h.x + abs(m[1])*h.y + abs(m[2])*h.z;
}

fn chord_separated(
  q0: vec4f, q1: vec4f, d0: vec3f, d1: vec3f, ha: vec3f, hb: vec3f,
  a0: mat3x3f, a1: mat3x3f, b0: mat3x3f, b1: mat3x3f, pad: f32,
  disp_a: vec3f, disp_b: vec3f
) -> bool {
  let proj = transpose(q_to_mat(q1 + select(q0, -q0, dot(q0, q1) < 0.0)));
  let p0 = proj * d0;
  let p1 = proj * d1;
  let r0 = projection_extent(proj * a0, ha) + projection_extent(proj * b0, hb) + vec3f(pad);
  let r1 = projection_extent(proj * a1, ha) + projection_extent(proj * b1, hb) + vec3f(pad);
  // Include the two mixed endpoints (A stops or B stops). Only the
  // common part of the travel is missing from the relative chord.
  let ta = proj * disp_a;
  let tb = proj * disp_b;
  let extra = select(vec3f(0), min(abs(ta), abs(tb)), ta * tb > vec3f(0));
  return any(min(p0 - r0, p1 - r1) > extra) || any(max(p0 + r0, p1 + r1) < -extra);
}
`;

export function buildNarrowphasePass12Wgsl(shapeWgsl, mapWgsl, cfg) {
  const PL = cfg.polishLanes ?? 1;
  const width = cfg.polishWidth ?? 1;
  return /* wgsl */ `${PL > 1 ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : ''}
${cfg.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${WGSL_IDS}
${shapeWgsl}
${mapWgsl}

${wgslBindings(`U params, r poses_curr, r poses_prev, r body_static, r world_aabbs, s pair_ws, s pair_cache,
  s contacts_hot: array<${cfg.multiLaneRigid ? 'vec4<u32>' : 'vec4<f32>'}>, s contacts_cold`, cfg.bodyLayout)}

${buildNarrowSharedHelpersWgsl(cfg)}
${buildNarrowPolishHelpersWgsl(cfg, true)}
${buildNarrowEmitHelpersWgsl(cfg)}
${cfg.multiLaneRigid ? WGSL_CHORD_CULL : ''}

// ===========================================================================
// PASS 1: Two-Probe Lipschitz Reject + 8-Way Pair Cache Lookup + Motion Gate
// ===========================================================================

@compute @workgroup_size(64)
fn narrow_cull_and_classify(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let pid = flat_id(wg, lid);
  let n_broad = min(atomicLoad(&pair_ws[${COUNTER_BROAD_PAIRS}u]), params.caps0.y);
  if (pid >= n_broad) { return; }

  let p_base = ${PAIR_WS_HEADER_U32}u + pid * 2u;
  let a = atomicLoad(&pair_ws[p_base + 0u]);
  let b = atomicLoad(&pair_ws[p_base + 1u]);

${pairPosesWgsl(cfg)}
  let st_a = body_props(a);
  let st_b = body_props(b);
  void_unused(world_aabbs[0].x);

  let feat_a = st_a.bbox_h_feat.w;
  let feat_b = st_b.bbox_h_feat.w;
  let s_pair = min(feat_a, feat_b);

  let disp_a = pose_a.delta.xyz - prev_a.delta.xyz;
  let disp_b = pose_b.delta.xyz - prev_b.delta.xyz;
  let rot_a = length(q_diff_world(pose_a.quat, prev_a.quat)) * st_a.bbox_c_r.w;
  let rot_b = length(q_diff_world(pose_b.quat, prev_b.quat)) * st_b.bbox_c_r.w;
  let lin_step_disp = length(disp_a - disp_b);
  let rel_step_disp = lin_step_disp + rot_a + rot_b;
${cfg.hasDiagonalScale ? `  // The two diagonal maps need not have parallel principal axes.
  let da = abs(map_exp_diag(st_a.info.y & 255u, pose_a.s) - map_exp_diag(st_a.info.y & 255u, prev_a.s));
  let db = abs(map_exp_diag(st_b.info.y & 255u, pose_b.s) - map_exp_diag(st_b.info.y & 255u, prev_b.s));
  let deformation = max(da.x, max(da.y, da.z)) * st_a.bbox_c_r.w
                  + max(db.x, max(db.y, db.z)) * st_b.bbox_c_r.w;` : '  let deformation = 0.0;'}
  let needs_swept = lin_step_disp > 0.35 * s_pair || rel_step_disp + deformation > 0.65 * s_pair;
  let m_ab_p1 = ((st_a.info.y >> 8u) & 0xffu) + ((st_b.info.y >> 8u) & 0xffu);
  let param_p1 = (((st_a.info.w >> 16u) & 1u) != 0u) || (((st_b.info.w >> 16u) & 1u) != 0u);
  let driven_p1 = (((st_a.info.y | st_b.info.y) >> 24u) & 0xffu) != 0u || ((st_a.info.w | st_b.info.w) & 0xffffu) != 0u;
  let motor_wheel_p1 = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
${cfg.smallRigid ? `  // On a short, straight approach to a fixed support the overlap at
  // the free endpoint can deflect the contact normal onto a rim. Work
  // from the starting surface and predict both ends of each witness.
  let use_entry_pose = min(pose_a.delta.w, pose_b.delta.w) == 0. && rot_a + rot_b < 1e-6 * s_pair &&
    rel_step_disp > 0.025 * s_pair && rel_step_disp < 0.35 * s_pair &&
    length(cross(disp_a - disp_b, normalize(params.gravity.xyz))) < 1e-6 * s_pair;` :
  `  let use_entry_pose = ${cfg.diagonalContacts ? 'use_stretch_start(st_a, prev_a, pose_a, st_b, prev_b, pose_b)' :
    cfg.multiLaneRigid ? '(m_ab_p1 == 0u) && !param_p1 && !driven_p1' : 'motor_wheel_p1 && (m_ab_p1 == 0u) && !param_p1 && !driven_p1'};`}

  let t1 = params.time + params.dt;
  let t_eval_p1 = select(t1, params.time, use_entry_pose);
  let grav_step_p1 = length(params.gravity.xyz) * params.dt * params.dt;
  let keep_band_p1 = compute_spec_band(pose_a, prev_a, st_a, pose_b, prev_b, st_b, s_pair);
  let aabb_pad_p1 = max(0.02 * s_pair, 0.60 * keep_band_p1 + grav_step_p1);
  let end_reach_p1 = keep_band_p1;
  let delta_reach = max(end_reach_p1, 1.25 * rel_step_disp + grav_step_p1);

  ${cfg.multiLaneRigid ? '' : 'if (!needs_swept) '}{
    let m_a = (st_a.info.y >> 8u) & 0xffu;
    let m_b = (st_b.info.y >> 8u) & 0xffu;
    var c_pa = pose_a;
    var c_pb = pose_b;
    if (use_entry_pose) {
      c_pa = prev_a;
      c_pb = prev_b;
    }
    let Ra_p1 = q_to_mat(c_pa.quat);
    let Rb_p1 = q_to_mat(c_pb.quat);
    let ca_w = body_world_pos(c_pa) + Ra_p1 * st_a.bbox_c_r.xyz;
    let cb_w = body_world_pos(c_pb) + Rb_p1 * st_b.bbox_c_r.xyz;
    if (m_a == 0u && m_b == 0u && !param_p1) {
      let ha_b = st_a.bbox_h_feat.xyz;
      let hb_b = st_b.bbox_h_feat.xyz;

      let Ra0 = q_to_mat(prev_a.quat);
      let Rb0 = q_to_mat(prev_b.quat);
      let Ra1 = q_to_mat(pose_a.quat);
      let Rb1 = q_to_mat(pose_b.quat);

${cfg.multiLaneRigid ? `      let d0 = body_rel_pos(prev_b, prev_a) + Rb0 * st_b.bbox_c_r.xyz - Ra0 * st_a.bbox_c_r.xyz;
      let d1 = body_rel_pos(pose_b, pose_a) + Rb1 * st_b.bbox_c_r.xyz - Ra1 * st_a.bbox_c_r.xyz;
      let support = pose_a.delta.w == 0.0 || pose_b.delta.w == 0.0;
      let pad = 0.70 * max(pose_a.home.w, pose_b.home.w)
              + max(0.04 * s_pair, select(0.20, 0.90, support) * keep_band_p1) + grav_step_p1
              + rotation_chord_pad(prev_a.quat, pose_a.quat, st_a.bbox_c_r)
              + rotation_chord_pad(prev_b.quat, pose_b.quat, st_b.bbox_c_r);
      if (chord_separated(prev_a.quat, pose_a.quat, d0, d1, ha_b, hb_b, Ra0, Ra1, Rb0, Rb1, pad, disp_a, disp_b) ||
          chord_separated(prev_b.quat, pose_b.quat, d0, d1, ha_b, hb_b, Ra0, Ra1, Rb0, Rb1, pad, disp_a, disp_b)) { return; }` :
      `      let d0 = (body_world_pos(prev_b) + Rb0 * st_b.bbox_c_r.xyz) - (body_world_pos(prev_a) + Ra0 * st_a.bbox_c_r.xyz);
      let d1 = (body_world_pos(pose_b) + Rb1 * st_b.bbox_c_r.xyz) - (body_world_pos(pose_a) + Ra1 * st_a.bbox_c_r.xyz);

      // Swept [t0, t1] 6-axis local OBB separating-interval test with per-axis relative motion margin!
      let base_pad = max(0.04 * s_pair, 0.55 * keep_band_p1) + 0.40 * (rot_a + rot_b) + grav_step_p1;
      let dA0 = vec3<f32>(dot(Ra0[0], d0), dot(Ra0[1], d0), dot(Ra0[2], d0));
      let dA1 = vec3<f32>(dot(Ra1[0], d1), dot(Ra1[1], d1), dot(Ra1[2], d1));
      let pad_A = vec3<f32>(base_pad) + 0.60 * abs(dA1 - dA0);
      let M0 = transpose(Ra0) * Rb0;
      let M1 = transpose(Ra1) * Rb1;
      let rA0 = ha_b + abs(M0[0]) * hb_b.x + abs(M0[1]) * hb_b.y + abs(M0[2]) * hb_b.z + pad_A;
      let rA1 = ha_b + abs(M1[0]) * hb_b.x + abs(M1[1]) * hb_b.y + abs(M1[2]) * hb_b.z + pad_A;
      if (any(min(dA0 - rA0, dA1 - rA1) > vec3<f32>(0.0)) || any(max(dA0 + rA0, dA1 + rA1) < vec3<f32>(0.0))) { return; }

      let dB0 = vec3<f32>(dot(Rb0[0], d0), dot(Rb0[1], d0), dot(Rb0[2], d0));
      let dB1 = vec3<f32>(dot(Rb1[0], d1), dot(Rb1[1], d1), dot(Rb1[2], d1));
      let pad_B = vec3<f32>(base_pad) + 0.60 * abs(dB1 - dB0);
      let rB0 = hb_b + abs(vec3<f32>(M0[0][0], M0[1][0], M0[2][0])) * ha_b.x
                     + abs(vec3<f32>(M0[0][1], M0[1][1], M0[2][1])) * ha_b.y
                     + abs(vec3<f32>(M0[0][2], M0[1][2], M0[2][2])) * ha_b.z + pad_B;
      let rB1 = hb_b + abs(vec3<f32>(M1[0][0], M1[1][0], M1[2][0])) * ha_b.x
                     + abs(vec3<f32>(M1[0][1], M1[1][1], M1[2][1])) * ha_b.y
                     + abs(vec3<f32>(M1[0][2], M1[1][2], M1[2][2])) * ha_b.z + pad_B;
      if (any(min(dB0 - rB0, dB1 - rB1) > vec3<f32>(0.0)) || any(max(dB0 + rB0, dB1 + rB1) < vec3<f32>(0.0))) { return; }`}
    } else if (m_a == 0u && m_b == 0u) {
      let ha_p1 = st_a.bbox_h_feat.xyz + vec3<f32>(aabb_pad_p1);
      let hb_p1 = st_b.bbox_h_feat.xyz + vec3<f32>(aabb_pad_p1);
      let wha = abs(Ra_p1[0]) * ha_p1.x + abs(Ra_p1[1]) * ha_p1.y + abs(Ra_p1[2]) * ha_p1.z;
      let whb = abs(Rb_p1[0]) * hb_p1.x + abs(Rb_p1[1]) * hb_p1.y + abs(Rb_p1[2]) * hb_p1.z;
      if (any(min(ca_w + wha, cb_w + whb) < max(ca_w - wha, cb_w - whb))) { return; }
    }
    let ra = st_a.bbox_c_r.w * select(1.0, 1.35 + 0.5 * length(c_pa.s), m_a > 0u);
    let rb = st_b.bbox_c_r.w * select(1.0, 1.35 + 0.5 * length(c_pb.s), m_b > 0u);
    let da_at_b = eval_body_lower_bound(a, c_pa, st_a, cb_w, t_eval_p1, rb + delta_reach + 1e-4);
    if (da_at_b > rb + delta_reach) { return; }
    let db_at_a = eval_body_lower_bound(b, c_pb, st_b, ca_w, t_eval_p1, ra + delta_reach + 1e-4);
    if (db_at_a > ra + delta_reach) { return; }
  }

  let set_idx = hash_pair_set(a, b);
  let jump = (a * 0x9e3779b9u + b * 0x85ebca6bu) | 1u;
  let cur_stamp = params.counts1.y + 2u;
  var cache_slot = EMPTY_U32;
  var cache_hit = false;

  // Stamps, unlike headers, are atomic. Only read immutable entries from
  // the preceding step. Another invocation can already be writing a new
  // header in any older slot. Keep the previous bank intact until all
  // pairs have consumed their witnesses.
  for (var probe = 0u; probe < CACHE_PROBES; probe++) {
    let slot = pair_slot(set_idx, jump, probe);
    let stamp = atomicLoad(&pair_ws[STAMP_OFF + slot]);
    if (stamp + 1u != cur_stamp) { continue; }
    let hdr = bitcast<vec4<u32>>(pair_cache[slot * CACHE_STRIDE]);
    if (hdr.x == a && hdr.y == b) {
      cache_slot = slot;
      atomicStore(&pair_ws[STAMP_OFF + slot], cur_stamp);
      cache_hit = true;
      break;
    }
  }

  if (!cache_hit) {
    for (var probe = 0u; probe < CACHE_PROBES; probe++) {
      let slot = pair_slot(set_idx, jump, probe);
      let old_st = atomicLoad(&pair_ws[STAMP_OFF + slot]);
      if (old_st + 1u < cur_stamp) {
        let res = atomicCompareExchangeWeak(&pair_ws[STAMP_OFF + slot], old_st, cur_stamp);
        if (res.exchanged) {
          cache_slot = slot;
          pair_cache[slot * CACHE_STRIDE] = bitcast<vec4<f32>>(vec4<u32>(a, b, 0u, 0u));
          pair_cache[slot * CACHE_STRIDE + 3u] = vec4<f32>(-1e30, 1e30, 0.0, 0.0);
          break;
        }
      }
    }
  }

  var can_skip_bnb = false;
  if (cache_hit && !needs_swept) {
    let c_base = cache_slot * CACHE_STRIDE;
    let hdr = bitcast<vec4<u32>>(pair_cache[c_base + 0u]);
    let n_wit = hdr.z;
    let m_a_c = (st_a.info.y >> 8u) & 0xffu;
    let m_b_c = (st_b.info.y >> 8u) & 0xffu;
    let param_a = ((st_a.info.w >> 16u) & 1u) != 0u;
    let param_b = ((st_b.info.w >> 16u) & 1u) != 0u;
    let driven_a = (((st_a.info.y >> 24u) & 0xffu) != 0u) || ((st_a.info.w & 0xffffu) != 0u);
    let driven_b = (((st_b.info.y >> 24u) & 0xffu) != 0u) || ((st_b.info.w & 0xffffu) != 0u);
    let stagger_mask = 15u;
    let stagger = ((params.counts1.y + a * 7u + b * 13u) & stagger_mask) == 0u;
    let has_cert = (hdr.w & 0x80000000u) != 0u;
    let has_pose = (hdr.w & 0x40000000u) != 0u;

    if ((n_wit > 0u || has_cert || has_pose) && !param_a && !param_b && !driven_a && !driven_b) {
      let last_p = pair_cache[c_base + 1u];
      let last_q = pair_cache[c_base + 2u];
      let cert_v = pair_cache[c_base + 3u];

      var ref_pa_c = pose_a;
      var ref_pb_c = pose_b;
      if (use_entry_pose) {
        ref_pa_c = prev_a;
        ref_pb_c = prev_b;
      }
      let cur_rel_p = q_rot_inv(ref_pa_c.quat, body_rel_pos(ref_pb_c, ref_pa_c));
      let cur_rel_q = q_mul(q_conj(ref_pa_c.quat), ref_pb_c.quat);
      let ang = length(q_diff_world(cur_rel_q, last_q));
      let tA_cur = q_rot_inv(cur_rel_q, -cur_rel_p);
      let tA_old = q_rot_inv(last_q, -last_p.xyz);
${cfg.diagonalContacts ? `      // Two independent scalar coordinates fit in the existing header.
      let ds = stretch_travel(st_a, last_p.w, ref_pa_c.s.x) + stretch_travel(st_b, cert_v.z, ref_pb_c.s.x)
             + stretch_travel(st_a, prev_a.s.x, pose_a.s.x) + stretch_travel(st_b, prev_b.s.x, pose_b.s.x);` :
  `      let cur_s_sig = dot(ref_pa_c.s, vec4<f32>(1.0, 1.37, 1.79, 2.23)) + dot(ref_pb_c.s, vec4<f32>(2.69, 3.13, 3.59, 4.09));
      let ds = (abs(cur_s_sig - last_p.w) + length(pose_a.s - prev_a.s) + length(pose_b.s - prev_b.s)) * max(st_a.bbox_c_r.w, st_b.bbox_c_r.w);`}

      let cert_reach_p1 = end_reach_p1;
      let d_in_a = vec2<f32>(length(cur_rel_p - last_p.xyz), ang * (st_b.bbox_c_r.w + cert_reach_p1));
      let d_in_b = vec2<f32>(length(tA_cur - tA_old), ang * (st_a.bbox_c_r.w + cert_reach_p1));
      let delta = min(d_in_a.x + d_in_a.y, d_in_b.x + d_in_b.y) + ds;
      let step_delta = ${cfg.multiLaneRigid ? '0.0' : `select(0.0, rel_step_disp, ${!cfg.hasModes ? '!COARSE_SEARCH' : 'params.counts0.y <= 16u'} && !motor_wheel_p1)`};

      let LB = cert_v.x;
      let U_prev = cert_v.y;
      let max_lip_c = max(max(st_a.lame_vol.w, st_b.lame_vol.w), 1.0);
      let L_skip = min(st_a.bbox_c_r.w, st_b.bbox_c_r.w);
      let band_c = max(0.015 * s_pair, 1.2 * clamp(0.008 * s_pair, 4e-7, 0.15 * s_pair));
      let world_pin_p1 = (((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u && (m_a_c + m_b_c == 0u) && length(params.gravity.xyz) < 1e-4;
      let deform_crowd_p1 = ${!cfg.hasModes ? 'COARSE_SEARCH' : 'params.counts0.y > 24u'} || motor_wheel_p1;
      // Bound both translation and angular travel by 0.5% of the smaller
      // body's diameter. The Lipschitz certificate uses their sum above.
      let skip_thr = ${cfg.multiLaneRigid ? 'min(0.005 * (2.0 * L_skip), 0.12 * s_pair)' : 'select(select(min(0.005 * L_skip, 0.08 * s_pair), 0.005 * s_pair, world_pin_p1), min(0.010 * L_skip, 0.12 * s_pair), deform_crowd_p1)'};
      if (n_wit == 0u) {
        // Only the lower bound over the *entire* previous search can
        // certify separation. The smallest sampled gap is an upper
        // bound, even if polishing produced no rows.
        let cert_empty_ok = has_cert && (m_a_c + m_b_c == 0u) && (LB - 2.0 * delta >= cert_reach_p1);
        if (!stagger && (cert_empty_ok${cfg.multiLaneRigid ? '' : ' || max(delta, rel_step_disp) < select(2e-5, 3e-4, deform_crowd_p1) * s_pair'})) {
          return;
        }
      } else {
        let cert_act_ok = ${cfg.multiLaneRigid ? 'has_cert && (m_a_c + m_b_c == 0u) && (delta < 0.20 * L_skip) && (LB - 2.0 * delta >= min(cert_reach_p1, U_prev + band_c))' : 'deform_crowd_p1 && has_cert && (m_a_c + m_b_c == 0u) && (delta < 0.20 * L_skip) && (LB - 2.0 * delta >= min(cert_reach_p1, U_prev + band_c))'};
        let stat_ok = ${cfg.multiLaneRigid ? 'min(max(d_in_a.x, d_in_a.y), max(d_in_b.x, d_in_b.y)) + ds' : 'max(delta, step_delta)'} < skip_thr;
        let static_p1 = (pose_a.delta.w == 0.0) || (pose_b.delta.w == 0.0);
        let need_full_support = ${cfg.multiLaneRigid ? '(params.counts0.y > 32768u) && static_p1 && (n_wit < 4u)' : 'false'};
        // A frictionless row only constrains one component of the
        // relative twist. A new ridge can carry a different moment
        // before the cached normal sees any change in its own gap.
        let free_slide = !static_p1 && (m_a_c + m_b_c == 0u) &&
            min(st_a.eig_mu.w, st_b.eig_mu.w) <= 0. &&
            max(delta, rel_step_disp) >= 0.005 * s_pair;
        if (!need_full_support && !free_slide && !stagger && (stat_ok || cert_act_ok)) {
          can_skip_bnb = true;
        }
      }
    }
  }

  if (can_skip_bnb) {
    let q_idx = atomicAdd(&pair_ws[${COUNTER_POLISH_PAIRS}u], 1u);
    if (q_idx < params.caps0.y) {
      let dst = POLISH_OFF + q_idx * 3u;
      atomicStore(&pair_ws[dst + 0u], a);
      atomicStore(&pair_ws[dst + 1u], b);
      atomicStore(&pair_ws[dst + 2u], cache_slot);
    } else {
      atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_PAIRS}u);
    }
  } else {
    let q_idx = atomicAdd(&pair_ws[${COUNTER_BNB_PAIRS}u], 1u);
    if (q_idx < params.caps0.y) {
      let dst = BNB_OFF + q_idx * 4u;
      let bnb_flags = select(0u, 1u, needs_swept) | select(0u, 2u, use_entry_pose);
      atomicStore(&pair_ws[dst + 0u], a);
      atomicStore(&pair_ws[dst + 1u], b);
      atomicStore(&pair_ws[dst + 2u], cache_slot);
      atomicStore(&pair_ws[dst + 3u], bnb_flags);
      if (needs_swept) {
        let sw_idx = atomicAdd(&pair_ws[${COUNTER_SWEPT_PAIRS}u], 1u);
        if (sw_idx < MAX_SWEPT) {
          atomicStore(&pair_ws[SWEPT_OFF + sw_idx], q_idx);
        } else {
          atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_SWEPT}u);
        }
      }
    } else {
      atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_PAIRS}u);
    }
  }
}

// ===========================================================================
// PASS 2: one thread per carried material witness. A pair occupies a
// power-of-two group of adjacent lanes. Preserve witness order even
// when some lanes reject their witnesses in a round.
// ===========================================================================

@compute @workgroup_size(64)
fn narrow_polish_carried(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>${PL > 1 ? ', @builtin(subgroup_invocation_id) sid: u32' : ''}) {
  let tid = flat_id(wg, lid);
  let n_pol = min(atomicLoad(&pair_ws[${COUNTER_POLISH_PAIRS}u]), params.caps0.y);
  var pl = ${width}u;${PL > width ? `
  while (pl < ${PL}u && n_pol * pl * 2u <= ${cfg.laneWidth}u) { pl = pl * 2u; }` : ''}
  let idx = tid / pl;
  let lane = tid % pl;
  if (idx >= n_pol) { return; }

  let src = POLISH_OFF + idx * 3u;
  let a = atomicLoad(&pair_ws[src + 0u]);
  let b = atomicLoad(&pair_ws[src + 1u]);
  let cache_slot = atomicLoad(&pair_ws[src + 2u]);

${pairPosesWgsl(cfg)}
  let st_a = body_props(a);
  let st_b = body_props(b);

  let s_pair = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
  let eps_s = clamp(0.008 * s_pair, 4e-7, 0.15 * s_pair);
  let keep_band = compute_spec_band(pose_a, prev_a, st_a, pose_b, prev_b, st_b, s_pair);
  let t1 = params.time + params.dt;
  let t0 = params.time;

${cfg.multiLaneRigid ? `  // Rigid batches exclude moving fields, programs and shape
  // coordinates. Polish both witnesses on the incoming surfaces.
  let mode_a = 0u;
  let mode_b = 0u;
  let m_a = 0u;
  let m_b = 0u;
  let param_p2 = false;
  let driven_p2 = false;` : `  let mode_a = st_a.info.y & 0xffu;
  let m_a = (st_a.info.y >> 8u) & 0xffu;
  let mode_b = st_b.info.y & 0xffu;
  let m_b = (st_b.info.y >> 8u) & 0xffu;
  let param_p2 = (((st_a.info.w >> 16u) & 1u) != 0u) || (((st_b.info.w >> 16u) & 1u) != 0u);
  let driven_p2 = (((st_a.info.y | st_b.info.y) >> 24u) & 0xffu) != 0u || ((st_a.info.w | st_b.info.w) & 0xffffu) != 0u;`}
  let pol_mode_p2 = ${cfg.multiLaneRigid ? '2u' : 'select(1u, 0u, (m_a + m_b) > 0u || param_p2 || driven_p2)'};
  let stick_rad_p2 = select(${cfg.multiLaneRigid ? '0.08' : '0.22'} * s_pair, 0.015 * s_pair, driven_p2);

  let c_base = cache_slot * CACHE_STRIDE;
  let hdr = bitcast<vec4<u32>>(pair_cache[c_base + 0u]);
  let n_wit = min(hdr.z, K_MAX);
  let prev_c3_p2 = pair_cache[c_base + 3u];
  let prev_pair_n_p2 = prev_c3_p2.w;

  let motor_wheel_p2 = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
  let use_t0_p2 = ${cfg.diagonalContacts ? 'use_stretch_start(st_a, prev_a, pose_a, st_b, prev_b, pose_b)' :
    cfg.multiLaneRigid ? '(m_a + m_b == 0u) && !param_p2 && !driven_p2' : 'motor_wheel_p2 && (m_a + m_b == 0u) && !param_p2 && !driven_p2'};
  var pa_ev_p2 = pose_a;
  var pb_ev_p2 = pose_b;
  if (use_t0_p2) {
    pa_ev_p2 = prev_a;
    pb_ev_p2 = prev_b;
  }
  let t_ev_p2 = select(t1, t0, use_t0_p2);

  var base_c_p2 = 0u;
  if (pl == 1u) {
    if (n_wit > 0u) {
      base_c_p2 = atomicAdd(&pair_ws[${COUNTER_CONTACTS}u], n_wit);
    }
  }${PL > 1 ? ` else {
    // Reserve once per subgroup. The prefix and first surviving witness
    // are addressed relative to this pair's first lane in the subgroup.
    let lead_n = select(0u, n_wit, lane == 0u);
    let pre = subgroupExclusiveAdd(lead_n);
    let tot = subgroupAdd(lead_n);
    var b0 = 0u;
    if (subgroupElect() && tot > 0u) { b0 = atomicAdd(&pair_ws[${COUNTER_CONTACTS}u], tot); }
    base_c_p2 = subgroupBroadcastFirst(b0) + subgroupShuffle(pre, sid - lane);
  }` : ''}
  var emitted_p2 = 0u;
  var min_gap_p2 = 1e30;
  var first_n_p2 = vec3<f32>(0.0, 0.0, 1.0);
  for (var w_r = 0u; w_r < n_wit; w_r = w_r + pl) {
    // lane l polishes witness w_r + l (lanes past the last witness repeat it and keep nothing)
    let w = min(w_r + lane, n_wit - 1u);
    let wb = witness_start(c_base, hdr.w) + w * WITNESS_STRIDE;
    let w0 = pair_cache[wb + 0u];
    let w1 = pair_cache[wb + 1u];
    let w3 = pair_cache[wb + WITNESS_STRIDE - 2u];
    let w4 = pair_cache[wb + WITNESS_STRIDE - 1u];
${cfg.multiLaneRigid ? `    let du = witness_dual(wb);
    let w2 = unpack_friction(du, w4.w);` : '    let w2 = pair_cache[wb + 2u];'}

    let xa_w = body_world_pos(pa_ev_p2) + q_rot(pa_ev_p2.quat, map_phi(mode_a, w0.xyz, pa_ev_p2.s));
    let xb_w = body_world_pos(pb_ev_p2) + q_rot(pb_ev_p2.quat, map_phi(mode_b, w1.xyz, pb_ev_p2.s));
    let p_seed = 0.5 * (xa_w + xb_w);
    let step_disp_p2 = length((pose_a.delta.xyz - prev_a.delta.xyz) - (pose_b.delta.xyz - prev_b.delta.xyz))
                     + length(q_diff_world(pose_a.quat, prev_a.quat)) * st_a.bbox_c_r.w
                     + length(q_diff_world(pose_b.quat, prev_b.quat)) * st_b.bbox_c_r.w;

${cfg.multiLaneRigid ? `    // Project the carried endpoints onto a common normal line. The
    // normal rotates with the pair even in rapid common motion. Only
    // accept the linear correction when both material points are still
    // on the zero sets to within a fraction of a stencil radius.
    let qa = pa_ev_p2.quat;
    let qb = pb_ev_p2.quat;
    let n_old = q_rot(qa, oct_unpack_f32(w3.w));
    let delta = body_rel_pos(pa_ev_p2, pb_ev_p2) + q_rot(qa, w0.xyz) - q_rot(qb, w1.xyz);
    let along = dot(delta, n_old);
    let offset = 0.5 * (delta - along * n_old);
    let ca = w0.xyz - q_rot_inv(qa, offset);
    let cb = w1.xyz + q_rot_inv(qb, offset);
    let fa = eval_shape(st_a.info.x, ca, pa_ev_p2.s, t_ev_p2);
    let fb = eval_shape(st_b.info.x, cb, pb_ev_p2.s, t_ev_p2);
    var pol_raw: PolishedContact;
    if (max(abs(fa), abs(fb)) < 0.08 * eps_s && w3.w > 0.0) {
      pol_raw = PolishedContact(true, false, p_seed + (0.5 * (fa - fb)) * n_old, n_old,
        along + fa + fb, ca + q_rot_inv(qa, fa * n_old), cb - q_rot_inv(qb, fb * n_old));
    } else {
      // A carried point can roll off a rib. Use the same bounded
      // tangential secant step as a new seed if the line test fails.
      pol_raw = polish_witness_pair(a, pa_ev_p2, st_a, b, pb_ev_p2, st_b, p_seed, s_pair, eps_s, 3u, pol_mode_p2, false, false, t_ev_p2, keep_band + step_disp_p2 + 0.05 * s_pair);
    }` : `    let pol_raw = polish_witness_pair(a, pa_ev_p2, st_a, b, pb_ev_p2, st_b, p_seed, s_pair, eps_s, 3u, pol_mode_p2, false, false, t_ev_p2, keep_band + step_disp_p2 + 0.05 * s_pair);`}
    let pol_g = apply_prev_normal_guard(pa_ev_p2, prev_a, st_a, pb_ev_p2, prev_b, st_b, w0.xyz, w1.xyz, w4.w, s_pair, pol_raw);
    let pol = stabilize_thin_plate_pair(pa_ev_p2, prev_a, st_a, pb_ev_p2, prev_b, st_b, prev_pair_n_p2, pol_g);

    var p_emit = pol.p_world;
    var gap_emit = pol.gap;
    let XA_p2 = pol.XA;
    let XB_p2 = pol.XB;
    var spec_raise_p2 = 0.0;
    if (use_t0_p2 && pol.valid) {
      let xa_0_p2 = body_world_pos(prev_a) + q_rot(prev_a.quat, map_phi(mode_a, XA_p2, prev_a.s));
      let xb_0_p2 = body_world_pos(prev_b) + q_rot(prev_b.quat, map_phi(mode_b, XB_p2, prev_b.s));
      let xa_1 = body_world_pos(pose_a) + q_rot(pose_a.quat, map_phi(mode_a, XA_p2, pose_a.s));
      let xb_1 = body_world_pos(pose_b) + q_rot(pose_b.quat, map_phi(mode_b, XB_p2, pose_b.s));
      gap_emit = dot(pol.n_ba, xa_1 - xb_1);
      let d_move_p2 = (xa_1 - xb_1) - (xa_0_p2 - xb_0_p2);
      let slip_t_p2 = length(d_move_p2 - dot(d_move_p2, pol.n_ba) * pol.n_ba);
      // SPEC corner-skim guard + universal separation & quarter-step pore/wall guard (sdf-contact kernels.js:1624,1817):
      if (pol.gap > 0.0 && slip_t_p2 >= 0.20 * s_pair && gap_emit < min(pol.gap, 0.002 * s_pair)) {
        let mid_1 = 0.5 * (xa_1 + xb_1);
        var v_1 = eval_tet_step(a, pose_a, st_a, mid_1, eps_s, t1).d_bar
                + eval_tet_step(b, pose_b, st_b, mid_1, eps_s, t1).d_bar;
        if (m_a == 0u && m_b == 0u) {
          let db_xa1 = eval_shape(st_b.info.x, q_rot_inv(pose_b.quat, xa_1 - body_world_pos(pose_b)), pose_b.s, t1) / max(st_b.lame_vol.w, 1.0);
          let da_xb1 = eval_shape(st_a.info.x, q_rot_inv(pose_a.quat, xb_1 - body_world_pos(pose_a)), pose_a.s, t1) / max(st_a.lame_vol.w, 1.0);
          v_1 = min(v_1, min(db_xa1, da_xb1));
        }
        if (v_1 > gap_emit + 0.015 * s_pair) {
          for (var qk = 1u; qk <= 3u; qk = qk + 1u) {
            let s_q = 0.25 * f32(qk);
            let pa_q = interp_pose(prev_a, pose_a, s_q);
            let pb_q = interp_pose(prev_b, pose_b, s_q);
            let t_q = t0 + s_q * params.dt;
            let xa_q = body_world_pos(pa_q) + q_rot(pa_q.quat, map_phi(mode_a, XA_p2, pa_q.s));
            let xb_q = body_world_pos(pb_q) + q_rot(pb_q.quat, map_phi(mode_b, XB_p2, pb_q.s));
            let mid_q = 0.5 * (xa_q + xb_q);
            let v_q = eval_tet_step(a, pa_q, st_a, mid_q, eps_s, t_q).d_bar
                    + eval_tet_step(b, pb_q, st_b, mid_q, eps_s, t_q).d_bar;
            if (v_q <= 0.0) {
              v_1 = -1e30;
              break;
            }
            v_1 = min(v_1, v_q);
          }
        }
        spec_raise_p2 = max(0.0, v_1 - gap_emit);
      }
      p_emit = 0.5 * (xa_1 + xb_1);
    }

    let gap_eff_p2 = gap_emit + spec_raise_p2;
    let keep_w = w_r + lane < n_wit && pol.valid && (pol.gap <= keep_band || gap_eff_p2 <= keep_band) && gap_eff_p2 <= keep_band + 0.015 * s_pair;
    var keep_mask = select(0u, 1u << lane, keep_w);
    var gap_k = select(1e30, pol.gap, keep_w);${PL > 1 ? `
    for (var m = 1u; m < pl; m = m << 1u) {
      keep_mask = keep_mask | subgroupShuffleXor(keep_mask, m);
      gap_k = min(gap_k, subgroupShuffleXor(gap_k, m));
    }` : ''}
    // the pair's tallies in witness order: first kept normal, smallest kept gap, slots so far
    if (emitted_p2 == 0u && keep_mask != 0u) { first_n_p2 = ${PL > 1 ? 'subgroupShuffle(pol.n_ba, sid - lane + countTrailingZeros(keep_mask))' : 'pol.n_ba'}; }
    min_gap_p2 = min(min_gap_p2, gap_k);
    let slot_w = emitted_p2 + countOneBits(keep_mask & ((1u << lane) - 1u));
    emitted_p2 = emitted_p2 + countOneBits(keep_mask);
    if (keep_w) {
      let ya_prev = q_rot(prev_a.quat, map_phi(mode_a, XA_p2, prev_a.s));
      let yb_prev = q_rot(prev_b.quat, map_phi(mode_b, XB_p2, prev_b.s));

${cfg.multiLaneRigid ? `      let p_mid_prev = 0.5 * ((body_world_pos(prev_a) + ya_prev) + (body_world_pos(prev_b) + yb_prev));
      let Ya_ref = q_rot_inv(prev_a.quat, p_mid_prev - body_world_pos(prev_a));
      let Yb_ref = q_rot_inv(prev_b.quat, p_mid_prev - body_world_pos(prev_b));
      var XA_st = select(map_inverse(mode_a, Ya_ref, prev_a.s), Ya_ref, m_a == 0u);
      var XB_st = select(map_inverse(mode_b, Yb_ref, prev_b.s), Yb_ref, m_b == 0u);` : `      let pa_prev_w = body_world_pos(prev_a) + ya_prev;
      let pb_prev_w = body_world_pos(prev_b) + yb_prev;
      let d0_ab_p2 = pa_prev_w - pb_prev_w;
      let d0_t_p2 = d0_ab_p2 - dot(d0_ab_p2, pol.n_ba) * pol.n_ba;
      let drv_a_p2 = (((st_a.info.y >> 24u) & 0xffu) != 0u) || ((st_a.info.w & 0xffffu) != 0u);
      let drv_b_p2 = (((st_b.info.y >> 24u) & 0xffu) != 0u) || ((st_b.info.w & 0xffffu) != 0u);
      let pa_st_init_p2 = select(select(pa_prev_w - 0.5 * d0_t_p2, pa_prev_w, drv_a_p2), pb_prev_w, drv_b_p2 && !drv_a_p2);
      let pb_st_init_p2 = select(select(pb_prev_w + 0.5 * d0_t_p2, pa_prev_w, drv_a_p2), pb_prev_w, drv_b_p2 && !drv_a_p2);
      let Ya_ref = q_rot_inv(prev_a.quat, pa_st_init_p2 - body_world_pos(prev_a));
      let Yb_ref = q_rot_inv(prev_b.quat, pb_st_init_p2 - body_world_pos(prev_b));
      var XA_st = select(select(map_inverse(mode_a, Ya_ref, prev_a.s), Ya_ref, m_a == 0u), XA_p2, drv_a_p2);
      var XB_st = select(select(map_inverse(mode_b, Yb_ref, prev_b.s), Yb_ref, m_b == 0u), XB_p2, drv_b_p2 && !drv_a_p2);`}
      var stick_flag = w2.w;
      var ft_warm_p2 = w2.xyz;
      if (stick_flag > 0.5) {
        let pa_st_w = body_world_pos(pa_ev_p2) + q_rot(pa_ev_p2.quat, map_phi(mode_a, w3.xyz, pa_ev_p2.s));
        let pb_st_w = body_world_pos(pb_ev_p2) + q_rot(pb_ev_p2.quat, map_phi(mode_b, w4.xyz, pb_ev_p2.s));
        let p_seat_p2 = pol.p_world;
        let da_t = (pa_st_w - p_seat_p2) - dot(pa_st_w - p_seat_p2, pol.n_ba) * pol.n_ba;
        let db_t = (pb_st_w - p_seat_p2) - dot(pb_st_w - p_seat_p2, pol.n_ba) * pol.n_ba;
        let max_drift = max(length(da_t), length(db_t));
        if (max_drift < stick_rad_p2) {
          if (!driven_p2 && max_drift > ${cfg.multiLaneRigid ? '0.004' : '0.06'} * s_pair) {
            let d_st = pa_st_w - pb_st_w;
            let dd_t = d_st - dot(d_st, pol.n_ba) * pol.n_ba;
            let Ya_ns = q_rot_inv(pa_ev_p2.quat, (p_seat_p2 + 0.5 * dd_t) - body_world_pos(pa_ev_p2));
            let Yb_ns = q_rot_inv(pb_ev_p2.quat, (p_seat_p2 - 0.5 * dd_t) - body_world_pos(pb_ev_p2));
            XA_st = select(map_inverse(mode_a, Ya_ns, pa_ev_p2.s), Ya_ns, m_a == 0u);
            XB_st = select(map_inverse(mode_b, Yb_ns, pb_ev_p2.s), Yb_ns, m_b == 0u);
          } else {
            XA_st = w3.xyz;
            XB_st = w4.xyz;
          }
        } else {
          stick_flag = 0.0;
          ft_warm_p2 = ft_warm_p2 * 0.25;
        }
      }

      var g_start_p2 = dot(pol.n_ba, body_rel_pos(prev_a, prev_b) + ya_prev - yb_prev);
      if (param_p2) {
        g_start_p2 = eval_body_sdf_grad_pose(a, prev_a, st_a, pol.p_world, t0).d_tilde
                   + eval_body_sdf_grad_pose(b, prev_b, st_b, pol.p_world, t0).d_tilde;
      }
      let g_ref_p2 = select(min(g_start_p2, 0.0), spec_raise_p2, spec_raise_p2 > 0.0);

      emit_contact_row_at(
        base_c_p2 + slot_w,
        a, pose_a, st_a,
        b, pose_b, st_b,
        pose_a.quat, pose_b.quat,
        cache_slot * K_MAX + slot_w,
        2u${cfg.dampedElastic ? ' | (u32(w3.w) << 8u)' : ''},
        p_emit,
        pol.n_ba,
        gap_emit,
        g_ref_p2,
        XA_p2,
        XB_p2,
        XA_st,
        XB_st,
        ft_warm_p2,
        stick_flag,
        ${cfg.multiLaneRigid ? '-abs(du.x), abs(du.y)' : 'w0.w, w1.w'},
        f32(n_wit)
      );
    }
  }
  if (lane != 0u) { return; }
${cfg.multiLaneRigid ? '  write_manifold(idx, base_c_p2, emitted_p2, pose_a.delta.w, pose_b.delta.w);' : ''}
  for (var rem = emitted_p2; rem < n_wit; rem = rem + 1u) {
    let noop_c = base_c_p2 + rem;
    if (noop_c < params.caps0.z) {
      contacts_hot[noop_c * ${cfg.multiLaneRigid ? RIGID_STRIDE : 5}u + 0u] = ${cfg.multiLaneRigid ? 'vec4<u32>(0u)' : 'vec4<f32>(0.0)'};
    }
  }
  if (${cfg.multiLaneRigid ? 'true' : 'emitted_p2 < n_wit'}) {
    pair_cache[c_base] = witness_header(a, b, emitted_p2, hdr.w, base_c_p2);
  }
  if (emitted_p2 == 0u) {
    pair_cache[c_base + 3u] = vec4<f32>(prev_c3_p2.x, 1e30, prev_c3_p2.z, prev_c3_p2.w);
  } else {
    let max_lip_p2 = max(max(st_a.lame_vol.w, st_b.lame_vol.w), 1.0);
    let u_lb_p2 = min(prev_c3_p2.y, min_gap_p2 / max_lip_p2);
    pair_cache[c_base + 3u] = vec4<f32>(prev_c3_p2.x, u_lb_p2, prev_c3_p2.z, oct_pack_f32(first_n_p2));
  }
}
`;
}

// ===========================================================================
// SWEPT GUARD: Dedicated 64-Thread Crossing Guard (0 workgroups when n_swept == 0!)
// ===========================================================================

export function buildNarrowphaseSweptWgsl(shapeWgsl, mapWgsl, cfg) {
  const bracket = cfg.smallRigid || cfg.hasModes || cfg.multiLaneRigid;
  return /* wgsl */ `
${cfg.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${WGSL_IDS}
${shapeWgsl}
${mapWgsl}

${wgslBindings(
  'U params, r poses_curr, r poses_prev, r body_static, r world_aabbs, s pair_ws, s pair_cache,' +
  ' s bnb_scratch',
  cfg.bodyLayout
)}

${buildNarrowSharedHelpersWgsl(cfg)}

const PROBE_DIRS_11 = array<vec3<f32>, 11>(
  vec3<f32>( 0.0,  0.0,  0.0),
  vec3<f32>( 1.0,  0.0,  0.0), vec3<f32>(-1.0,  0.0,  0.0),
  vec3<f32>( 0.0,  1.0,  0.0), vec3<f32>( 0.0, -1.0,  0.0),
  vec3<f32>( 0.0,  0.0,  1.0), vec3<f32>( 0.0,  0.0, -1.0),
  vec3<f32>( 0.65,  0.65, 0.0), vec3<f32>(-0.65,  0.65, 0.0),
  vec3<f32>( 0.65, -0.65, 0.0), vec3<f32>(-0.65, -0.65, 0.0)
);

var<workgroup> wg_swept_g: array<vec4<f32>, 64>;
var<workgroup> wg_swept_pi: array<u32, 64>;
var<workgroup> wg_swept_hit_k: atomic<u32>;
var<workgroup> wg_sw_hdr: vec4<u32>;
${cfg.multiLaneRigid ? 'var<workgroup> wg_swept_local: array<vec4<f32>, 11>;' : ''}

fn eval_swept_grad(pose: BodyPose, st: BodyStatic, p_world: vec3<f32>, t: f32) -> vec4<f32> {
  let shape_id = st.info.x;
  let meta_y = st.info.y;
  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;
  let Y = q_rot_inv(pose.quat, p_world - body_world_pos(pose));
  let X = select(map_inverse(mode_group, Y, pose.s), Y, m_modes == 0u);
  let vg = eval_shape_grad(shape_id, X, pose.s, t);
  var g_body = vg.yzw;
  if (m_modes > 0u) {
    let Finv = sdp_inv3(map_F(mode_group, X, pose.s));
    g_body = vec3<f32>(dot(Finv[0], g_body), dot(Finv[1], g_body), dot(Finv[2], g_body));
  }
  let g_world = q_rot(pose.quat, g_body);
  let raw_len = length(g_world);
  let gn = select(1.0, max(raw_len, 0.25), raw_len > 1e-6);
  let n_out = select(vec3<f32>(0.0, 0.0, 1.0), g_world / raw_len, raw_len > 1e-12);
  return vec4<f32>(n_out, vg.x / gn);
}

@compute @workgroup_size(64)
fn narrow_swept_guard(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let sw_idx = wg.wid.x + wg.wid.y * 32768u;
  let tid = lid.x;

  if (tid == 0u) {
    void_unused(world_aabbs[0].x);
    let n_swept = min(atomicLoad(&pair_ws[${COUNTER_SWEPT_PAIRS}u]), MAX_SWEPT);
    if (sw_idx >= n_swept) {
      wg_sw_hdr = vec4<u32>(0u, 0u, 0u, 0u);
    } else {
      let q_idx = atomicLoad(&pair_ws[SWEPT_OFF + sw_idx]);
      let src = BNB_OFF + q_idx * 4u;
      let pa = atomicLoad(&pair_ws[src + 0u]);
      let pb = atomicLoad(&pair_ws[src + 1u]);
      wg_sw_hdr = vec4<u32>(pa, pb, q_idx, 1u);
    }
    atomicStore(&wg_swept_hit_k, 1000u);
  }

  let hdr = workgroupUniformLoad(&wg_sw_hdr);
  if (hdr.w == 0u) { return; }

  let a = hdr.x;
  let b = hdr.y;
  let q_idx = hdr.z;

${pairPosesWgsl(cfg, true)}
  let st_a = body_props(a);
  let st_b = body_props(b);

  let s_pair = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
  let disp_ab_w = (pose_a1.delta.xyz - pose_a0.delta.xyz) - (pose_b1.delta.xyz - pose_b0.delta.xyz);

${cfg.multiLaneRigid ? `  // Keep all 64 times for thin shells and long chords. For shorter
  // rigid sweeps space samples at most a feature/8 apart and spend
  // the spare lanes on independent probes at the same instant.
  let travel = length(disp_ab_w) + st_a.bbox_c_r.w * length(q_diff_world(pose_a1.quat, pose_a0.quat))
    + st_b.bbox_c_r.w * length(q_diff_world(pose_b1.quat, pose_b0.quat));
  let intervals = 8.0 * travel / s_pair;
  let width = select(select(8u, 4u, intervals > 7.0), select(2u, 1u, intervals > 31.0), intervals > 15.0);
  let lanes = select(width, 1u, is_thin_geom(st_a) || is_thin_geom(st_b));` : '  let lanes = 1u;'}
  let sample_id = tid / lanes;
  let last = 64u / lanes - 1u;
  let tau_k = f32(sample_id) / f32(last);
  let t_k = params.time + tau_k * params.dt;
  let pa_k = interp_pose(pose_a0, pose_a1, tau_k);
  let pb_k = interp_pose(pose_b0, pose_b1, tau_k);

  let a_smaller = st_a.bbox_c_r.w <= st_b.bbox_c_r.w;
  var sm_pose = pb_k;
  var lg_pose = pa_k;
  var sm_st = st_b;
  var lg_st = st_a;
  if (a_smaller) {
    sm_pose = pa_k;
    lg_pose = pb_k;
    sm_st = st_a;
    lg_st = st_b;
  }

${cfg.multiLaneRigid ? `  // The smaller rigid body's own field at a material probe is
  // invariant along the chord. Share one evaluation across all times.
  if (tid < 11u) {
    let x = sm_st.bbox_c_r.xyz + PROBE_DIRS_11[tid] * (sm_st.bbox_h_feat.xyz * 0.98);
    let vg = eval_shape_grad(sm_st.info.x, x, vec4<f32>(0.0), params.time);
    let len = length(vg.yzw);
    wg_swept_local[tid] = vec4<f32>(x, vg.x / select(1.0, max(len, 0.25), len > 1e-6));
  }
  workgroupBarrier();
` : ''}  let sm_mode = sm_st.info.y & 255u;
  let sm_c = body_world_pos(sm_pose) + q_rot(sm_pose.quat, map_phi(sm_mode, sm_st.bbox_c_r.xyz, sm_pose.s));
  let rl_center = eval_swept_grad(lg_pose, lg_st, sm_c, t_k);
  let d_center = rl_center.w - sm_st.bbox_c_r.w;
  var min_g = 1e10;
  var best_gl = rl_center.xyz;
  var best_pi = 0u;
  if ((sm_st.info.y & 0xff00u) != 0u || d_center <= max(0.5 * s_pair, 0.006)) {
${cfg.multiLaneRigid ? `    for (var pi = tid % lanes; pi < 11u; pi += lanes) {
      let probe = wg_swept_local[pi];
      let ds = probe.w;
      let x = q_rot_inv(lg_pose.quat, body_rel_pos(sm_pose, lg_pose) + q_rot(sm_pose.quat, probe.xyz));
      let vg = eval_shape_grad(lg_st.info.x, x, vec4<f32>(0.0), t_k);
      let len = length(vg.yzw);
      let rl = vec4<f32>(q_rot(lg_pose.quat, vg.yzw / max(len, 1e-12)),
        vg.x / select(1.0, max(len, 0.25), len > 1e-6));` : `    let bh = sm_st.bbox_h_feat.xyz * 0.98;
    for (var pi = 0u; pi < 11u; pi = pi + 1u) {
      let loc_p = sm_st.bbox_c_r.xyz + PROBE_DIRS_11[pi] * bh;
      let wp = body_world_pos(sm_pose) + q_rot(sm_pose.quat, map_phi(sm_mode, loc_p, sm_pose.s));
      let ds = eval_swept_grad(sm_pose, sm_st, wp, t_k).w;
      let rl = eval_swept_grad(lg_pose, lg_st, wp, t_k);`}
      let g_tot = ds + rl.w;
      if (g_tot < min_g) {
        min_g = g_tot;
        best_gl = rl.xyz;
        best_pi = pi;
      }
    }
    if (min_g <= 0.12 * s_pair) {
      atomicMin(&wg_swept_hit_k, sample_id);
    }
  }
  wg_swept_g[tid] = vec4<f32>(best_gl, min_g);
  wg_swept_pi[tid] = best_pi;
  workgroupBarrier();

  if (tid == 0u) {
    let fk = atomicLoad(&wg_swept_hit_k);
    if (fk ${bracket ? '<=' : '<'} last) {
      var win = fk * lanes;
      for (var l = 1u; l < lanes; l++) {
        let k = fk * lanes + l;
        if (wg_swept_g[k].w < wg_swept_g[win].w) { win = k; }
      }
      let g_fk = wg_swept_g[win].w;
      let n_fk = wg_swept_g[win].xyz;
      let pi_fk = wg_swept_pi[win];
      var sm_p1 = pose_b1;
      var lg_p1 = pose_a1;
      if (a_smaller) {
        sm_p1 = pose_a1;
        lg_p1 = pose_b1;
      }
      let t_end = params.time + params.dt;
      let loc_fk = sm_st.bbox_c_r.xyz + PROBE_DIRS_11[pi_fk] * (sm_st.bbox_h_feat.xyz * 0.98);
      let wp1 = body_world_pos(sm_p1) + q_rot(sm_p1.quat, map_phi(sm_mode, loc_fk, sm_p1.s));
      let ds1 = eval_swept_grad(sm_p1, sm_st, wp1, t_end).w;
      let rl1 = eval_swept_grad(lg_p1, lg_st, wp1, t_end);
      let g_end = ds1 + rl1.w;
      let n_end = rl1.xyz;

      let swept_n_ba = select(-n_fk, n_fk, a_smaller);
      let disp_len = length(disp_ab_w);
      // The origins can be stationary while an extremity crosses the
      // entire obstacle. Test the relative twist at the winning probe.
      let tau_hit = f32(fk) / f32(last);
      let a_hit = interp_pose(pose_a0, pose_a1, tau_hit);
      let b_hit = interp_pose(pose_b0, pose_b1, tau_hit);
      let ba_hit = body_rel_pos(b_hit, a_hit);
      let y_hit = map_phi(sm_mode, loc_fk, select(b_hit.s, a_hit.s, a_smaller));
      let arm_a = select(ba_hit + q_rot(b_hit.quat, y_hit), q_rot(a_hit.quat, y_hit), a_smaller);
      let twist = cross(q_diff_world(pose_a1.quat, pose_a0.quat), arm_a)
                - cross(q_diff_world(pose_b1.quat, pose_b0.quat), arm_a - ba_hit);
${cfg.hasModes ? `      // Follow the two material points coincident at the sampled hit.
      let sm_s0 = select(pose_b0.s, pose_a0.s, a_smaller);
      let strain = map_phi(sm_mode, loc_fk, sm_p1.s) - map_phi(sm_mode, loc_fk, sm_s0);
      var stretch = select(-q_rot(b_hit.quat, strain), q_rot(a_hit.quat, strain), a_smaller);
      if ((lg_st.info.y & 0xff00u) != 0u) {
        let lg_mode = lg_st.info.y & 255u;
        let lg_q = select(a_hit.quat, b_hit.quat, a_smaller);
        let arm = select(arm_a, arm_a - ba_hit, a_smaller);
        let xi = map_inverse(lg_mode, q_rot_inv(lg_q, arm), select(a_hit.s, b_hit.s, a_smaller));
        let lg_s0 = select(pose_a0.s, pose_b0.s, a_smaller);
        let other = q_rot(lg_q, map_phi(lg_mode, xi, lg_p1.s) - map_phi(lg_mode, xi, lg_s0));
        stretch += select(other, -other, a_smaller);
      }` :
        '      let stretch = vec3f(0);'}
      let closing = disp_ab_w + stretch + twist;
      let rot_entry = fk > 0u && (dot(n_end, n_fk) < 0.94 || g_end < 0.0)
        && dot(swept_n_ba, twist + stretch) < -0.10 * s_pair && length(twist + stretch) > 0.35 * disp_len
        && dot(swept_n_ba, closing) < -0.10 * length(closing);
      // A glancing hit can end inside the surface, already tangent to it.
      // Its end normal then misses the incoming normal velocity entirely.
      // Use the entry plane for a newly closing probe that turned >20 deg.
      let turned_inside = fk > 0u && disp_len > 0.5 * s_pair && g_end <= 0.0 && dot(n_fk, n_end) < 0.94;
${cfg.multiLaneRigid ? `      let valid_entry_dir = disp_len > 1e-6 && dot(swept_n_ba, disp_ab_w) < -0.20 * disp_len;
      let any_thin_sw = is_thin_geom(st_a) || is_thin_geom(st_b);
      let rel_c0 = body_world_pos(pose_a0) - body_world_pos(pose_b0);
      let rel_c1 = body_world_pos(pose_a1) - body_world_pos(pose_b1);
      let centers_crossed = dot(rel_c0, rel_c1) <= 0.0;
      let solid_outward_sw = (disp_len > 0.22 * s_pair) && (ds1 <= 0.03 * s_pair) && (dot(swept_n_ba, rel_c0) > 0.30 * length(rel_c0));
      let crossed_medial = (any_thin_sw || centers_crossed || solid_outward_sw) && g_fk <= 0.12 * s_pair && dot(n_end, n_fk) < -0.25 && (fk > 0u || g_end < g_fk || disp_len > 1.5 * s_pair);` : `      let free_wheel_sw = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
      let valid_entry_dir = free_wheel_sw || (disp_len > 1e-6 && dot(swept_n_ba, disp_ab_w) < -0.15 * disp_len);
      let crossed_medial = g_fk <= 0.12 * s_pair && dot(n_end, n_fk) < -0.25 && (fk > 0u || (!free_wheel_sw && g_end < g_fk) || disp_len > select(1.5, 1.2, free_wheel_sw) * s_pair);`}
      let exited_far = fk > 0u && g_fk <= 0.08 * s_pair && g_end > max(0.05 * s_pair, g_fk + 0.15 * s_pair) && dot(n_end, n_fk) < 0.5;
${bracket ? `      // A thin body can be completely submerged before reaching the
      // obstacle's medial axis. The end gradient is unchanged, but the
      // end pose no longer offers a pair of opposing surface witnesses.
      // Include the final sample for fast translation. A body rolling
      // across a pivot needs the endpoint patch as its face turns.
      let advance = -dot(swept_n_ba, disp_ab_w);
      let turn = st_a.bbox_c_r.w * length(q_diff_world(pose_a1.quat, pose_a0.quat))
               + st_b.bbox_c_r.w * length(q_diff_world(pose_b1.quat, pose_b0.quat));
      // Batches can resolve whole layers by pressure projection at
      // the endpoint. Keep the patch when the chord still fits
      // within the column solver's travel bound.
      let submerged = g_end < 0.0 && advance > ${cfg.multiLaneRigid ? '1.25' : '0.35'} * s_pair && turn < 0.5 * advance;` :
      '      let submerged = false;'}
      if ((fk < last && rot_entry) || (valid_entry_dir && (crossed_medial || exited_far || turned_inside || submerged))) {
${bracket ? `        // The spacing between samples may exceed the whole thickness.
        // Backtrack the probe to just outside the entry plane, within
        // the interval that bracketed the hit. B&B rechecks both SDFs.
        let approach = max(1e-12, -dot(swept_n_ba, closing));
        let entry = clamp(tau_hit + (g_fk - 0.015 * s_pair) / approach, max(0., tau_hit - 1. / f32(last)), tau_hit);${cfg.multiLaneRigid ? `
        // The linear backtrack underestimates a long rotational
        // arc. Keep the quarter-interval lead for rotating impacts.
        let search_tau = select(entry, max(0., (f32(fk) - 0.25) / f32(last)), rot_entry);` :
        '        let search_tau = entry;'}` :
        '        let search_tau = max(0.0, (f32(fk) - 0.25) / f32(last));'}
        bnb_scratch[q_idx * 2u + 1u] = vec4<f32>(search_tau, 0.0, oct_pack_f32(swept_n_ba), 0.0);
        // A swept search starts a new patch and cannot warm start
        // from the old one. Retire its header even if the search
        // ends before emission (empty overlap or zero seeds).
        // Otherwise the live stamp can refer to an unrelated pair
        // when the rigid geometry banks swap.
        let slot = atomicLoad(&pair_ws[BNB_OFF + q_idx * 4u + 2u]);
        if (slot != EMPTY_U32) {
          pair_cache[slot * CACHE_STRIDE] = bitcast<vec4f>(vec4u(a, b, 0u, 0u));
        }
        atomicOr(&pair_ws[BNB_OFF + q_idx * 4u + 3u], 4u);
      }
    }
  }
}
`;
}

// ===========================================================================
// PASS 3a: High-Occupancy 64-Thread Workgroup Octree B&B + Seed Queueing
// (Zero forward-AD & zero polish_witness_pair -> tiny VGPRs & max GPU occupancy!)
// ===========================================================================

export function buildNarrowphaseBnbSearchWgsl(shapeWgsl, mapWgsl, cfg) {
  const { bnbSeedOffsetVec4, bnbCtxOffsetVec4 = 0, maxBnbAct = 0, bbCap = 512, hasModes = true, bnbGrid = 0 } = cfg;
  // A moving contact may form on a different patch by the end of the
  // step. Search about the middle of the chord, then evaluate both ends
  // using the same material witnesses. Swept rows keep their entry pose.
  const subgroup = cfg.multiLaneRigid && cfg.laneWidth === 32;
  const searchPose = cfg.multiLaneRigid ? `// A convoy with little relative motion can stop at a third
    // body. Keep its original support patch when both shapes are thick.
    let common_motion = shared_travel(pose_a0, pose_a1, pose_b0, pose_b1);
    let together = common_motion.x > 0.2 * s_pair && length(disp_ab_w) < 0.4 * s_pair;
    // On a fast approach the midpoint can already be inside a
    // recess, with its closest normal pointing out the far side.
    // Use the original patch for comparable solids with small
    // features. A glancing pass still needs the midpoint. An actual
    // swept crossing has already selected its own entry pose.
    let start = body_rel_pos(pose_a0, pose_b0);
    let radius = min(st_a.bbox_c_r.w, st_b.bbox_c_r.w);
    let closing = s_pair < 0.5 * radius && max(st_a.bbox_c_r.w, st_b.bbox_c_r.w) < 2.0 * radius
               && dot(start, disp_ab_w) < -0.45 * s_pair * length(start);
    let solid = !is_thin_geom(st_a) && !is_thin_geom(st_b);
    search_tau = select(select(0.5, 0., solid && (together || closing)), patch_time, support_patch);
    pose_a = interp_pose(pose_a0, pose_a1, search_tau);
    pose_b = interp_pose(pose_b0, pose_b1, search_tau);` : `search_tau = 0.0;
    pose_a = pose_a0;
    pose_b = pose_b0;`;
  // The cell order of a level's survivors is defined by a WG_REF-lane workgroup: reference lane v owns cells
  // v, v + WG_REF, v + 2 WG_REF, ... and writes its survivors after those of lanes < v. A wider workgroup
  // (cfg.wgBnb, a multiple of WG_REF) splits each reference lane's cells into wgBnb / WG_REF contiguous runs, one
  // per real lane, so the survivors land in the same slots and the search returns the same seeds bit for bit.
  // A changing implicit boundary can expose a new support between the cached material witnesses.
  // Sample the candidate cells one level finer before polishing those witnesses.
  const refineParametric = cfg.hasParametricShapes ? ' + select(0u, 1u, param_a_s || param_b_s)' : '';
  const wgRef = !hasModes ? 32 : 64;
  const wgBnb = cfg.wgBnb ?? wgRef;
  if (wgBnb % wgRef !== 0) throw new Error(`wgBnb ${wgBnb} must be a multiple of ${wgRef}`);
  const rSub = wgBnb / wgRef;
  // cfg.bnbSplit = { max, wide }: two pipelines share the queue; the wide one searches only when at most max pairs are
  // queued (latency-bound steps), the WG_REF one only above that (throughput-bound). Same seeds either way.
  const split = cfg.bnbSplit;
  const entry = split?.wide ? 'narrow_bnb_search_wide' : 'narrow_bnb_search';
  if (bbCap > 1023) throw new Error(`bbCap ${bbCap}: wg_lane_cnt packs 10-bit counts`);
  const selLoop = rSub === 1 ? 'for (var e = tid; e < n_cur; e = e + WG_BNB) {' :
    `for (var j_sel = j_sel_lo; j_sel < j_sel_hi; j_sel = j_sel + 1u) {
      let e = v_sel + ${wgRef}u * j_sel;`;

  const header = /* wgsl */ `${subgroup ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);' : ''}
${cfg.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${WGSL_IDS}
${shapeWgsl}
${mapWgsl}

${wgslBindings(
  'U params, r poses_curr, r poses_prev, r body_static, r world_aabbs, s pair_ws, s pair_cache,' +
  ' s bnb_scratch',
  cfg.bodyLayout
)}

${buildNarrowSharedHelpersWgsl(cfg)}

${sweepEndpointWgsl(cfg.splitOrigins)}
const BB_CAP: u32 = ${bbCap}u;
const BNB_SEED_OFF: u32 = ${bnbSeedOffsetVec4}u;
const BNB_CTX_OFF: u32 = ${bnbCtxOffsetVec4}u;
const MAX_BNB_ACT: u32 = ${maxBnbAct}u;

var<workgroup> wg_la: array<u32, ${bbCap}>;
var<workgroup> wg_lb: array<u32, ${bbCap}>;
const WG_BNB: u32 = ${wgBnb}u;
var<workgroup> wg_ta: array<f32, ${bbCap}>;
var<workgroup> wg_tb: array<f32, ${bbCap}>;
var<workgroup> wg_lane_cnt: array<u32, ${wgBnb}>;
var<workgroup> wg_sel_seeds: array<vec4<f32>, 24>;
${!hasModes ? 'var<workgroup> wg_ctx: array<vec4<f32>, 28>;' : ''}

var<workgroup> wg_na: atomic<u32>;
var<workgroup> wg_bestU: atomic<u32>;
var<workgroup> wg_lbU: atomic<u32>;
var<workgroup> wg_leafU: atomic<u32>;
var<workgroup> wg_deepU: atomic<u32>;
var<workgroup> wg_pick: atomic<u32>;
var<workgroup> wg_ccnt: atomic<u32>;

${hasModes ? 'var<workgroup> wg_pair_hdr: vec4<u32>;' : ''}
var<workgroup> wg_ctrl4: vec4<u32>;
var<workgroup> wg_u_val: u32;
var<workgroup> wg_wpick: u32;
var<workgroup> wg_nsel: u32;
var<workgroup> wg_wlo: f32;
var<workgroup> wg_whi: f32;
var<workgroup> wg_wmid: f32;

fn eval_body_lb_s(pose: BodyPose, st: BodyStatic, p_world: vec3<f32>, t: f32, d_cut: f32) -> f32 {
  let shape_id = st.info.x;
  let lip = max(st.lame_vol.w, 1.0);
  let Y = q_rot_inv(pose.quat, p_world - body_world_pos(pose));
${hasModes ? `  let meta_y = st.info.y;
  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;
  if (m_modes > 0u) {
    let X = map_inverse(mode_group, Y, pose.s);
    let a_exp = map_exp_diag(mode_group, pose.s);
    let min_stretch = min(a_exp.x, min(a_exp.y, a_exp.z));
    let f0 = eval_shape(shape_id, X, pose.s, t);
    let scale = select(min_stretch / (lip * 1.35), max(a_exp.x, max(a_exp.y, a_exp.z)) * 1.35, f0 < 0.0);
    return f0 * scale;
  }` : ''}
  let param_s = ((st.info.w >> 16u) & 1u) != 0u;
  if (!param_s && d_cut > 0.0) {
    let q_obb = max(abs(Y - st.bbox_c_r.xyz) - st.bbox_h_feat.xyz, vec3<f32>(0.0));
    let d_obb = dot(q_obb, q_obb);
    if (d_obb >= d_cut * d_cut) {
      return sqrt(d_obb);
    }
  }
  let f_cut = select(1e30, d_cut * lip, d_cut < 1e20);
  return eval_shape_lb(shape_id, Y, pose.s, t, f_cut) / lip;
}

// Single-call-site pair evaluator with exact signed-OBB & leaf sum/balance pruning (driver inlines shape AST only once!)
fn eval_pair_lb(pose_a: BodyPose, st_a: BodyStatic, pose_b: BodyPose, st_b: BodyStatic, xc: vec3<f32>, t: f32, thr_skip: f32) -> vec2<f32> {
  var out = vec2<f32>(0.0);
  let d_cut = select(1e30, 0.5 * thr_skip, thr_skip > 0.0 && thr_skip < 1e20);
  for (var side = 0u; side < 2u; side = side + 1u) {
    var p_s = pose_a;
    var st_s = st_a;
    if (side == 1u) {
      p_s = pose_b;
      st_s = st_b;
      if (2.0 * out.x >= thr_skip) {
        out.y = out.x;
        break;
      }
    }
    let v = eval_body_lb_s(p_s, st_s, xc, t, d_cut);
    if (side == 0u) { out.x = v; } else { out.y = v; }
  }
  return out;
}

fn enc_f32(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, f < 0.0);
}

fn dec_f32(u: u32) -> f32 {
  return bitcast<f32>(select(~u, u ^ 0x80000000u, (u & 0x80000000u) != 0u));
}

fn bnb_cell_center(c: u32, n_div: vec3<u32>, ov_lo: vec3<f32>, ext0: vec3<f32>) -> vec3<f32> {
  let ijk = vec3<f32>(f32(c & 1023u), f32((c >> 10u) & 1023u), f32(c >> 20u));
  return ov_lo + (ijk + 0.5) * (ext0 / vec3<f32>(n_div));
}

fn record_empty_bnb_cache(a: u32, pose_a1: BodyPose, b: u32, pose_b1: BodyPose, cache_slot: u32, lb_cert: f32, keep_band_in: f32) {
  if (cache_slot == EMPTY_U32) { return; }
  let c_base = cache_slot * CACHE_STRIDE;
  let fl_cert = select(0x40000000u, 0xc0000000u, lb_cert > -1e20);
  pair_cache[c_base + 0u] = bitcast<vec4<f32>>(vec4<u32>(a, b, 0u, fl_cert | (params.counts1.y & 0x3fffffffu)));
  let cur_rel_p = q_rot_inv(pose_a1.quat, body_rel_pos(pose_b1, pose_a1));
  let cur_rel_q = q_mul(q_conj(pose_a1.quat), pose_b1.quat);
  let cur_s_sig = dot(pose_a1.s, vec4<f32>(1.0, 1.37, 1.79, 2.23)) + dot(pose_b1.s, vec4<f32>(2.69, 3.13, 3.59, 4.09));
  pair_cache[c_base + 1u] = vec4<f32>(cur_rel_p, ${cfg.diagonalContacts ? 'pose_a1.s.x' : 'cur_s_sig'});
  pair_cache[c_base + 2u] = cur_rel_q;
  pair_cache[c_base + 3u] = vec4<f32>(lb_cert, 1e30, ${cfg.diagonalContacts ? 'pose_b1.s.x' : 'keep_band_in'}, pair_cache[c_base + 3u].w);
}

${subgroup ? `// Intersect two padded bounds in both local frames. Projecting the
// clipped portion of each box back into the other removes empty corners
// that would otherwise consume much of the first octree level.
fn clip_extent(bounds: mat2x3f, R: mat3x3f, offset: vec3f, tol: f32) -> mat2x3f {
  let m = offset + 0.5 * (R * (bounds[0] + bounds[1]));
  let r = 0.5 * max(vec3f(0.0), bounds[1] - bounds[0]);
  let e = abs(R[0])*r.x + abs(R[1])*r.y + abs(R[2])*r.z + vec3f(tol);
  return mat2x3f(m - e, m + e);
}

// Each slab |axis . (p - offset)| <= h[i] bounds travel along each
// coordinate. Give the other two coordinates their entire available
// range, so this never clips a point in the common volume. Include a
// roundoff allowance even for nearly parallel planes.
fn clip_slabs(bounds: mat2x3f, R: mat3x3f, offset: vec3f, h: vec3f, tol: f32) -> mat2x3f {
  var lo = bounds[0];
  var hi = bounds[1];
  for (var i = 0u; i < 3u; i++) {
    let axis = R[i];
    let m = 0.5 * (lo + hi);
    let r = 0.5 * max(vec3f(0.0), hi - lo);
    let d = dot(axis, m - offset);
    let span = dot(abs(axis), r) + h[i] + tol;
    let allowance = select(vec3f(-d), vec3f(d), axis > vec3f(0.0));
    let inv = 1.0 / max(abs(axis), vec3f(1e-12));
    let old_lo = lo;
    lo = max(lo, hi - (span + allowance) * inv);
    hi = min(hi, old_lo + (span - allowance) * inv);
  }
  return mat2x3f(lo, hi);
}
` : ''}
${cfg.multiLaneRigid ? WGSL_SUPPORT_AXIS + WGSL_FACE_PROBE : ''}
${cfg.multiLaneRigid ? `// Faces near their projected bounds need tangential coverage
// both at rest and during a vertical landing. This only selects seeds. The
// ordinary field evaluations and polishing decide actual contact.
// Negative time leaves the seed placement to the general search.
fn support_patch_time(a: BodyStatic, b: BodyStatic, a0: BodyPose, b0: BodyPose,
                       a1: BodyPose, b1: BodyPose, size: f32) -> f32 {
  let g = params.gravity.xyz;
  let tol = 1e-5 * size;
  if (dot(g, g) < 1e-12 || length(a0.quat - a1.quat) > 1e-6 || length(b0.quat - b1.quat) > 1e-6) { return -1.; }
  let up = support_axis(a0.quat, -normalize(g));
  let da = a1.delta.xyz - a0.delta.xyz;
  let db = b1.delta.xyz - b0.delta.xyz;
  let slide = max(length(cross(da, up)), length(cross(db, up))) > tol;
  if (max(dot(da, up), dot(db, up)) > tol) { return -1.; }
  let u = abs(q_rot_inv(a0.quat, up));
  let v = abs(q_rot_inv(b0.quat, up));
  if (min(max(u.x, max(u.y, u.z)), max(v.x, max(v.y, v.z))) < 0.99999) { return -1.; }
  let reach = dot(u, a.bbox_h_feat.xyz) + dot(v, b.bbox_h_feat.xyz);
  let d = body_rel_pos(a0, b0) + q_rot(a0.quat, a.bbox_c_r.xyz) - q_rot(b0.quat, b.bbox_c_r.xyz);
  let height = abs(dot(up, d)) - reach;
  if (slide) {
    let radius = select(a.bbox_c_r.w, b.bbox_c_r.w, a1.delta.w == 0.);
    return select(-1., 0., (a1.delta.w == 0. || b1.delta.w == 0.) && abs(height) <= 0.00015 * size &&
           max(length(da), length(db)) <= min(0.6 * size, 0.6 * radius));
  }
  if (height < -tol) { return -1.; }
  if (height <= 0.4 * size) { return 0.; }
  // The initial gap on a long approach can exceed even the speculative
  // band. Align the search with the approaching bounds, reserving a
  // fraction of the feature size for polishing before they overlap.
  let closing = sign(dot(up, d)) * dot(up, db - da);
  if (closing < height) { return -1.; }
  return (height - 0.15 * size) / closing;
}
` : ''}
${!hasModes ? `@compute @workgroup_size(64)
fn narrow_bnb_setup(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let q_idx = flat_id(wg, lid);
  let n_bnb = min(atomicLoad(&pair_ws[${COUNTER_BNB_PAIRS}u]), params.caps0.y);
  if (q_idx >= n_bnb) {
    void_unused(world_aabbs[0].x);
    return;
  }

  let src = BNB_OFF + q_idx * 4u;
  let a = atomicLoad(&pair_ws[src + 0u]);
  let b = atomicLoad(&pair_ws[src + 1u]);
  let cache_slot = atomicLoad(&pair_ws[src + 2u]);
  let flags_in = atomicLoad(&pair_ws[src + 3u]);
  let swept_triggered = (flags_in & 4u) != 0u;
  let entry_pose_mode = !swept_triggered && ((flags_in & 2u) != 0u);

${pairPosesWgsl(cfg, true)}
  let st_a = body_props(a);
  let st_b = body_props(b);
  let bcr_a = st_a.bbox_c_r;
  let bhf_a = st_a.bbox_h_feat;
  let inf_a = st_a.info;
  let lip_a = max(st_a.lame_vol.w, 1.0);
  let bcr_b = st_b.bbox_c_r;
  let bhf_b = st_b.bbox_h_feat;
  let inf_b = st_b.info;
  let lip_b = max(st_b.lame_vol.w, 1.0);

  let s_pair = min(bhf_a.w, bhf_b.w);
  let L_span = max(s_pair, min(bcr_a.w, bcr_b.w));
  let eps_s = clamp(0.008 * s_pair, 4e-7, 0.15 * s_pair);
  let keep_band = compute_spec_band(pose_a1, pose_a0, st_a, pose_b1, pose_b0, st_b, s_pair);
  let grav_step_p3 = length(params.gravity.xyz) * params.dt * params.dt;
  var n_pr = 0u;
  if (cache_slot != EMPTY_U32 && !swept_triggered) {
    n_pr = min(bitcast<vec4<u32>>(pair_cache[cache_slot * CACHE_STRIDE + 0u]).z, K_MAX);
  }
  let mg_cert = select(0.03 * L_span, 0.06 * L_span, !COARSE_SEARCH);
  let reach = max(max(0.06 * s_pair, 1.05 * keep_band + grav_step_p3), 1e-4);
  let disp_ab_w = (pose_a1.delta.xyz - pose_a0.delta.xyz) - (pose_b1.delta.xyz - pose_b0.delta.xyz);
  // A bracketed entry only needs a local search. Padding by an
  // unbounded fraction of travel buries the impact patch in empty cells.
  let swept_pad = ${cfg.smallRigid ? 'clamp(length(disp_ab_w) * 0.025, 0.25 * s_pair, 0.5 * s_pair)' :
    'max(0.25 * s_pair, length(disp_ab_w) * 0.025)'};

${cfg.multiLaneRigid ? '  let patch_time = support_patch_time(st_a, st_b, pose_a0, pose_b0, pose_a1, pose_b1, s_pair);\n  let support_patch = entry_pose_mode && patch_time >= 0.;' : ''}
  var search_tau = 1.0;
  var swept_n_code = 0.0;
  var pose_a = pose_a1;
  var pose_b = pose_b1;
  if (swept_triggered) {
    let sw_info = bnb_scratch[q_idx * 2u + 1u];
    search_tau = sw_info.x;
    swept_n_code = sw_info.z;
    pose_a = interp_pose(pose_a0, pose_a1, search_tau);
    pose_b = interp_pose(pose_b0, pose_b1, search_tau);
  } else if (entry_pose_mode) {
    ${searchPose}
  }
  let t_eval = params.time + search_tau * params.dt;
  let pos_a_w = body_world_pos(pose_a);
  let pos_b_w = body_world_pos(pose_b);
  let Ra_c = q_to_mat(pose_a.quat);
  let Rb_c = q_to_mat(pose_b.quat);
  let param_a_s = ((inf_a.w >> 16u) & 1u) != 0u;
  let param_b_s = ((inf_b.w >> 16u) & 1u) != 0u;
  let obb_ok_a = !param_a_s;
  let obb_ok_b = !param_b_s;

  let base_prune_p3 = select(reach, keep_band, entry_pose_mode);
  let cert_pad_p3 = select(min(0.10 * s_pair, 1.6 * mg_cert), 0.015 * s_pair, COARSE_SEARCH);
  let prune_band = select(base_prune_p3 + cert_pad_p3, swept_pad, swept_triggered);
  // Limit extra padding by the feature size. On high aspect ratio
  // bodies even a small fraction of the radius can cover many layers.
${cfg.multiLaneRigid ? `  // The speculative reach limits pruning. Using it all for box
  // padding would coarsen the samples on a sliding support. The bridge
  // below still spans the actual separation of disjoint boxes.
  let fixed_patch = entry_pose_mode && (pose_a1.delta.w == 0. || pose_b1.delta.w == 0.);
  let sample_band = select(base_prune_p3, min(base_prune_p3, 0.25 * s_pair), fixed_patch);` : ''}
  let r_grow_p3 = select(${cfg.multiLaneRigid ? '0.20 * sample_band + 0.25 * mg_cert' :
    cfg.smallRigid ? '0.5 * base_prune_p3 + min(mg_cert, 0.5 * s_pair)' : '0.5 * base_prune_p3 + mg_cert'}, swept_pad, swept_triggered);

  var orig_bnb = vec3<f32>(0.0);
  var R_bnb = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
  var ov_lo = vec3<f32>(0.0);
  var ov_hi = vec3<f32>(0.0);
  var ov_empty = false;
  var d_mink_cert = prune_band + mg_cert;

  if (!param_a_s && !param_b_s) {
    let Ra_t = transpose(Ra_c);
    let Rb_t = transpose(Rb_c);
    let wca = pos_a_w + Ra_c * bcr_a.xyz;
    let wcb = pos_b_w + Rb_c * bcr_b.xyz;
    let dc_w = wcb - wca;
    let R_ab = Ra_t * Rb_c;
    let cb_in_a = Ra_t * dc_w;
    let hb_raw_a = abs(R_ab[0]) * bhf_b.x + abs(R_ab[1]) * bhf_b.y + abs(R_ab[2]) * bhf_b.z;
    let R_ba = transpose(R_ab);
    let ca_in_b = -(Rb_t * dc_w);
    let ha_raw_b = abs(R_ba[0]) * bhf_a.x + abs(R_ba[1]) * bhf_a.y + abs(R_ba[2]) * bhf_a.z;
    let q_mink_a = max(abs(cb_in_a) - (bhf_a.xyz + hb_raw_a), vec3<f32>(0.0));
    let q_mink_b = max(abs(ca_in_b) - (bhf_b.xyz + ha_raw_b), vec3<f32>(0.0));
    let d_mink = max(length(q_mink_a), length(q_mink_b));
    d_mink_cert = d_mink;

${cfg.multiLaneRigid ? `    // Only bridge the actual box separation. Padding by the full
    // free travel would coarsen the search on an already touching face.
    // Even on an opening chord, a third body can close this gap
    // before the solve finishes. Split it between both search boxes.
    let bridge = 0.5 * min(keep_band, d_mink) + 0.25 * mg_cert;
    // A swept probe brackets contact before the first hit. Rotation
    // can leave more than two stencil pads between the boxes there.
    // Keep the tight swept bounds when they already intersect.
    let separated_entry = swept_triggered && d_mink > 2.0 * r_grow_p3;
    let pad_v = vec3f(select(r_grow_p3, max(r_grow_p3, bridge), entry_pose_mode || separated_entry));` :
    '    let pad_v = vec3<f32>(r_grow_p3);'}
    let ha_a = bhf_a.xyz + pad_v;
    let hb_in_a = hb_raw_a + pad_v;
    let hb_b = bhf_b.xyz + pad_v;
    let ha_in_b = ha_raw_b + pad_v;
    var bounds_a = mat2x3f(max(-ha_a, cb_in_a - hb_in_a), min(ha_a, cb_in_a + hb_in_a));
    var bounds_b = mat2x3f(max(-hb_b, ca_in_b - ha_in_b), min(hb_b, ca_in_b + ha_in_b));
${subgroup ? `    // Aligned frames and large support surfaces already have a tight
    // search box. Leave swept contacts in their full entry envelope.
    let aligned = min(abs(R_ab[0].x), min(abs(R_ab[1].y), abs(R_ab[2].z)));
    if (!swept_triggered && aligned < 0.996 && max(bcr_a.w, bcr_b.w) < 2.0 * min(bcr_a.w, bcr_b.w)) {
      let tol = 6e-6 * (bcr_a.w + bcr_b.w + r_grow_p3);
      let ab = clip_extent(bounds_b, R_ab, cb_in_a, tol);
      bounds_a = mat2x3f(max(ab[0], bounds_a[0]), min(ab[1], bounds_a[1]));
      let ba = clip_extent(bounds_a, R_ba, ca_in_b, tol);
      bounds_b = mat2x3f(max(ba[0], bounds_b[0]), min(ba[1], bounds_b[1]));
      bounds_a = clip_slabs(bounds_a, R_ab, cb_in_a, hb_b, tol);
      bounds_b = clip_slabs(bounds_b, R_ba, ca_in_b, ha_a, tol);
    }` : ''}
    let lo_in_a = bounds_a[0];
    let hi_in_a = bounds_a[1];
    let lo_in_b = bounds_b[0];
    let hi_in_b = bounds_b[1];
    let ok_a = all(hi_in_a >= lo_in_a);
    let ext_a = max(hi_in_a - lo_in_a, vec3<f32>(0.0));
    let vol_a = ext_a.x * ext_a.y * ext_a.z;

    let ok_b = all(hi_in_b >= lo_in_b);
    let ext_b = max(hi_in_b - lo_in_b, vec3<f32>(0.0));
    let vol_b = ext_b.x * ext_b.y * ext_b.z;
    ov_empty = !ok_a || !ok_b || (!swept_triggered && d_mink > 2.0 * pad_v.x);
${subgroup ? `    // Alternate comparable frames to sample narrow basins which
    // fall between the cells of a body-aligned grid.
    let flip = !support_patch && ((params.counts1.y + a + b) & 1u) == 0u && min(vol_a, vol_b) > 0.6 * max(vol_a, vol_b);
    let use_b_f = select((vol_b < vol_a), (vol_b > vol_a), flip);` : '    let use_b_f = vol_b < vol_a;'}
    orig_bnb = select(wca, wcb, use_b_f);
    R_bnb = mat3x3<f32>(select(Ra_c[0], Rb_c[0], use_b_f), select(Ra_c[1], Rb_c[1], use_b_f), select(Ra_c[2], Rb_c[2], use_b_f));
    ov_lo = select(lo_in_a, lo_in_b, use_b_f);
    ov_hi = select(hi_in_a, hi_in_b, use_b_f);
  } else {
    var lo_a = sweep_endpoint(a, 0u, pair_origin);
    var hi_a = sweep_endpoint(a, 1u, pair_origin);
    var lo_b = sweep_endpoint(b, 0u, pair_origin);
    var hi_b = sweep_endpoint(b, 1u, pair_origin);
    let pad_w = vec3<f32>(r_grow_p3);
    if (swept_triggered || !param_a_s) {
      let wca = pos_a_w + Ra_c * bcr_a.xyz;
      let wha = abs(Ra_c[0]) * bhf_a.x + abs(Ra_c[1]) * bhf_a.y + abs(Ra_c[2]) * bhf_a.z + pad_w;
      lo_a = wca - wha; hi_a = wca + wha;
    }
    if (swept_triggered || !param_b_s) {
      let wcb = pos_b_w + Rb_c * bcr_b.xyz;
      let whb = abs(Rb_c[0]) * bhf_b.x + abs(Rb_c[1]) * bhf_b.y + abs(Rb_c[2]) * bhf_b.z + pad_w;
      lo_b = wcb - whb; hi_b = wcb + whb;
    }
    ov_lo = max(lo_a, lo_b);
    ov_hi = min(hi_a, hi_b);
    ov_empty = any(ov_hi < ov_lo);
  }

  let cert_cap = 2.0 * r_grow_p3;
  if (ov_empty) {
    bnb_scratch[q_idx * 2u + 0u] = vec4<f32>(0.0);
    if (!swept_triggered) {
      let empty_cert = select(cert_cap, max(d_mink_cert, cert_cap), !param_a_s && !param_b_s);
      record_empty_bnb_cache(a, pose_a, b, pose_b, cache_slot, empty_cert, keep_band);
    }
    return;
  }

  let ext0 = max(ov_hi - ov_lo, vec3<f32>(1e-5));
  let act_idx = atomicAdd(&pair_ws[${COUNTER_BNB_ACT}u], 1u);
  if (act_idx >= MAX_BNB_ACT) {
    atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_BNB_ACT}u);
    bnb_scratch[q_idx * 2u + 0u] = vec4<f32>(0.0);
    return;
  }

  let band_bnb = select(max(0.10 * s_pair, 2.0 * eps_s), max(0.045 * s_pair, 2.0 * eps_s), COARSE_SEARCH);
  let max_ext0 = max(ext0.x, max(ext0.y, max(ext0.z, 1e-6)));
  let max_r_pair = max(bcr_a.w, bcr_b.w);
  let deep_oct = max_ext0 > 2.4 * L_span || ((!obb_ok_a || !obb_ok_b) && max_r_pair > 3.5 * L_span) || swept_triggered || !COARSE_SEARCH;
  let small_ov = max_ext0 <= 0.25 * s_pair;
  let app_p3 = length(disp_ab_w);

  var ndiv_v = select(vec3<u32>(3u, 3u, 3u), vec3<u32>(4u, 4u, 4u), deep_oct);
  let motor_s = ((inf_a.w & 0x60000u) == 0x40000u) || ((inf_b.w & 0x60000u) == 0x40000u);
  let world_pin_s = (((inf_a.w | inf_b.w) >> 17u) & 1u) != 0u;
  var flat_ov_s = false;
  // On thin overlaps spend the root cells across the contact patch.
  // Subdividing the short axis first can fill the frontier with ties
  // on one side and leave the resultant outside the support polygon.
  if (${cfg.smallRigid ? '' : 'deep_oct && world_pin_s && '}(((inf_a.y | inf_b.y) & 0xff00u) == 0u) && !COARSE_SEARCH) {
    let limit = ${cfg.smallRigid ? '8.0' : '1.8'} * s_pair;
    if (ext0.z <= 0.16 * min(ext0.x, ext0.y) && ext0.z <= limit) { ndiv_v = vec3<u32>(8u, 8u, 1u); flat_ov_s = true; }
    else if (ext0.x <= 0.16 * min(ext0.y, ext0.z) && ext0.x <= limit) { ndiv_v = vec3<u32>(1u, 8u, 8u); flat_ov_s = true; }
    else if (ext0.y <= 0.16 * min(ext0.x, ext0.z) && ext0.y <= limit) { ndiv_v = vec3<u32>(8u, 1u, 8u); flat_ov_s = true; }
  }
${cfg.worldHinges ? `  // Independent bearings can only respond to a contact along their
  // tangents. Cover the full depth of the overlap before reducing seeds,
  // including near-parallel faces whose normals give no useful torque.
  ndiv_v = vec3<u32>(6u);
` : ''}  let top_iters_s = select(5u, 4u, !world_pin_s && length(params.gravity.xyz) < 1e-4);
  let rigid_pair_s = (((inf_a.y | inf_b.y) & 0xff00u) == 0u) && !motor_s && !flat_ov_s && (max(lip_a, lip_b) > 1.25 || params.counts0.y <= 4u) && !COARSE_SEARCH;
  let deep_iters_s = select(select(select(3u, 2u, flat_ov_s), 4u, !flat_ov_s && !motor_s && !COARSE_SEARCH && max_ext0 > 5.0 * s_pair), top_iters_s, (rigid_pair_s || world_pin_s) && max_ext0 > 5.0 * s_pair);
  var n_iters_init = select(select(2u, 1u, small_ov), deep_iters_s, deep_oct)${refineParametric};
${cfg.smallRigid ? `  if (flat_ov_s) { n_iters_init = select(1u, 0u, L_span > 4.0 * s_pair); }
  // Padding for speculative contacts can make a touching face look
  // thick. Keep that padding in the search bounds but spend the next
  // subdivision across the face. Splitting along its normal moves all
  // samples off the contact plane and loses the outer moment arms.
  // Swept impacts need the same coverage at the entry pose.
  let span = ext0 - 2.0 * r_grow_p3;
  let width = min(span.yzx, span.zxy);
  // On a straight approach under gravity, the end overlap can be a
  // significant fraction of the face width. Preserve the moment arms
  // before the base stops and the speculative upper levels land.
  let up = -normalize(params.gravity.xyz);
  let straight = length(pose_a0.quat - pose_a1.quat) < 1e-6 && length(pose_b0.quat - pose_b1.quat) < 1e-6 &&
    length(cross(disp_ab_w, up)) < 1e-6 * s_pair;
  let shallow = (abs(span) < select(0.025, 0.20, straight) * width) &
                (vec3f(r_grow_p3) < select(0.2, 0.5, straight) * width);
  if (any(shallow)) {
    ndiv_v = select(vec3u(16u), vec3u(1u), shallow);
    n_iters_init = 0u;
  } else if (min(pose_a1.delta.w, pose_b1.delta.w) > 0. && all(span > vec3f(0.2 * s_pair))) {
    // Two moving bodies can overlap in all three directions while
    // touching on opposite walls of a recess. Cover its interior
    // before pruning, then resolve each wall to the full depth.
    ndiv_v = vec3u(6u);
    n_iters_init = top_iters_s;
  }` : ''}
${subgroup ? `  let wide = max_ext0 > 6.0 * s_pair;
  // Refine the surviving cells twice. With just one subdivision a
  // thin feature can lie between seeds while the pair's other contact
  // patches keep polishing successfully.
  // A frictionless contact needs the other normal directions to
  // arrest rotation. On a wide overlap resolve two extra levels
  // before selecting witnesses from competing local minima.
  let free_patch = wide && min(st_a.eig_mu.w, st_b.eig_mu.w) == 0. &&
      min(pose_a1.delta.w, pose_b1.delta.w) > 0. && !swept_triggered;
  n_iters_init = select(2u, 4u, free_patch);
  let pk_u = min(select(select(6u, 4u, params.counts0.y > 32768u), 12u, wide), 16u - n_pr);`
    : `  let pk_u = select(min(6u, 16u - n_pr), min(${cfg.worldHinges ? 12 : 8}u, 16u - n_pr), deep_oct);`}
  let ndiv_packed = ndiv_v.x | (ndiv_v.y << 5u) | (ndiv_v.z << 10u);
  let Ma_s = transpose(Ra_c) * R_bnb;
  let Mb_s = transpose(Rb_c) * R_bnb;
  let Ya_s = transpose(Ra_c) * (orig_bnb - pos_a_w);
  let Yb_s = transpose(Rb_c) * (orig_bnb - pos_b_w);
  let mina_s = min(bhf_a.x, min(bhf_a.y, bhf_a.z));
  let mida_s = (bhf_a.x + bhf_a.y + bhf_a.z) - mina_s - max(bhf_a.x, max(bhf_a.y, bhf_a.z));
  let minb_s = min(bhf_b.x, min(bhf_b.y, bhf_b.z));
  let midb_s = (bhf_b.x + bhf_b.y + bhf_b.z) - minb_s - max(bhf_b.x, max(bhf_b.y, bhf_b.z));
  let thin_card_s = !world_pin_s && !motor_s && (((inf_a.y | inf_b.y) & 0xff00u) == 0u) && ((pose_a1.delta.w > 0.0 && mina_s < 0.08 * mida_s) || (pose_b1.delta.w > 0.0 && minb_s < 0.08 * midb_s));
  let cbits = select(0u, 1u, obb_ok_a)
            | select(0u, 2u, obb_ok_b)
            | select(0u, 4u, deep_oct)
            | select(0u, 8u, world_pin_s)
            | select(0u, 16u, motor_s)
            | select(0u, 32u, thin_card_s)
            | ((inf_a.y & 0xffu) << 8u)
            | ((inf_b.y & 0xffu) << 16u);
  let fl_bits = select(0u, 1u, entry_pose_mode) | select(0u, 2u, swept_triggered)${cfg.multiLaneRigid ? ' | select(0u, 4u, support_patch)' : ''};

  let dst = BNB_CTX_OFF + act_idx * 28u;
  bnb_scratch[dst + 0u]  = vec4<f32>(orig_bnb, s_pair);
  bnb_scratch[dst + 1u]  = vec4<f32>(ov_lo, L_span);
  bnb_scratch[dst + 2u]  = vec4<f32>(ext0, eps_s);
  bnb_scratch[dst + 3u]  = vec4<f32>(R_bnb[0], prune_band);
  bnb_scratch[dst + 4u]  = vec4<f32>(R_bnb[1], band_bnb);
  bnb_scratch[dst + 5u]  = vec4<f32>(R_bnb[2], cert_cap);
  bnb_scratch[dst + 6u]  = vec4<f32>(Ma_s[0], keep_band);
  bnb_scratch[dst + 7u]  = vec4<f32>(Ma_s[1], app_p3);
  bnb_scratch[dst + 8u]  = vec4<f32>(Ma_s[2], lip_a);
  bnb_scratch[dst + 9u]  = vec4<f32>(Mb_s[0], lip_b);
  bnb_scratch[dst + 10u] = vec4<f32>(Mb_s[1], t_eval);
  bnb_scratch[dst + 11u] = vec4<f32>(Mb_s[2], search_tau);
  bnb_scratch[dst + 12u] = vec4<f32>(Ya_s, swept_n_code);
  bnb_scratch[dst + 13u] = vec4<f32>(Yb_s, max_ext0);
  bnb_scratch[dst + 14u] = vec4<f32>(bcr_a.xyz, f32(inf_a.x));
  bnb_scratch[dst + 15u] = vec4<f32>(bcr_b.xyz, f32(inf_b.x));
  bnb_scratch[dst + 16u] = vec4<f32>(bhf_a.xyz, ${cfg.multiLaneRigid ? 'f32(cbits)' : 'bitcast<f32>(cbits)'});
  bnb_scratch[dst + 17u] = vec4<f32>(bhf_b.xyz, f32(ndiv_packed));
  bnb_scratch[dst + 18u] = pose_a.s;
  bnb_scratch[dst + 19u] = pose_b.s;
  bnb_scratch[dst + 20u] = pose_a.home;
  bnb_scratch[dst + 21u] = pose_a.delta;
  bnb_scratch[dst + 22u] = pose_a.quat;
  bnb_scratch[dst + 23u] = pose_b.home;
  bnb_scratch[dst + 24u] = pose_b.delta;
  bnb_scratch[dst + 25u] = pose_b.quat;
  bnb_scratch[dst + 26u] = bitcast<vec4<f32>>(vec4<u32>(a, b, cache_slot, q_idx));
  bnb_scratch[dst + 27u] = vec4<f32>(f32(n_iters_init), f32(n_pr), f32(pk_u), f32(fl_bits));
}
` : ''}

`;
  if (subgroup) return header + subgroupSearchWgsl(bnbGrid);
  return header + /* wgsl */ `@compute @workgroup_size(${wgBnb})
fn ${entry}(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>${bnbGrid ? '' : ', @builtin(num_workgroups) nwg: vec3<u32>'}) {
  let tid = lid.x;
  let wg_id = wg.wid.x + wg.wid.y * 32768u;
  // direct dispatch of bnbGrid workgroups, or one per queued pair (at most 2048) from the indirect slot
  let wg_stride = ${bnbGrid ? `${bnbGrid}u` : 'max(nwg.x * nwg.y, 1u)'};
  if (tid == 0u) {
    wg_u_val = ${!hasModes ? `min(atomicLoad(&pair_ws[${COUNTER_BNB_ACT}u]), MAX_BNB_ACT)` : `min(atomicLoad(&pair_ws[${COUNTER_BNB_PAIRS}u]), params.caps0.y)`};
  }
${!split ? '  let n_bnb_tot = workgroupUniformLoad(&wg_u_val);' : `  let n_bnb_q = workgroupUniformLoad(&wg_u_val);
  let n_bnb_tot = select(0u, n_bnb_q, n_bnb_q ${split.wide ? '<=' : '>'} ${split.max}u);`}
${!hasModes ? `  if (n_bnb_tot == 0xffffffffu) {
    void_unused(poses_curr[0].home.x + poses_prev[0].home.x + body_props(0).bbox_c_r.x + world_aabbs[0].x);
  }
  for (var act_idx = wg_id; act_idx < n_bnb_tot; act_idx = act_idx + wg_stride) {
    if (act_idx > wg_id) { workgroupBarrier(); }
    if (tid < 28u) {
      wg_ctx[tid] = bnb_scratch[BNB_CTX_OFF + act_idx * 28u + tid];
    }
    workgroupBarrier();
    let ndp_r = u32(wg_ctx[17u].w);
    var n_div = vec3<u32>(ndp_r & 31u, (ndp_r >> 5u) & 31u, (ndp_r >> 10u) & 31u);
    let n_root0 = n_div.x * n_div.y * n_div.z;
    if (tid == 0u) {
      let c27 = wg_ctx[27u];
      atomicStore(&wg_na, n_root0);
      atomicStore(&wg_bestU, enc_f32(1e30));
      atomicStore(&wg_leafU, enc_f32(1e30));
      atomicStore(&wg_deepU, enc_f32(1e30));
      atomicStore(&wg_lbU, enc_f32(wg_ctx[5u].w));
      wg_nsel = 0u;
      wg_ctrl4 = vec4<u32>(n_root0, u32(c27.x), u32(c27.y), u32(c27.z) | (u32(c27.w) << 16u));
    }
    let ctrl0 = workgroupUniformLoad(&wg_ctrl4);
    let n_bnb_iters = ctrl0.y;
    let n_prev_reserved = ctrl0.z;
    let goal_tot = ctrl0.w & 0xffffu;
    let fl_u = ctrl0.w >> 16u;
    let entry_pose_mode = (fl_u & 1u) != 0u;
    let swept_triggered = (fl_u & 2u) != 0u;
    let c26 = bitcast<vec4<u32>>(wg_ctx[26u]);
    let a = c26.x;
    let b = c26.y;
    let cache_slot = c26.z;
    let q_idx = c26.w;
    let cap_lvl = BB_CAP;
` : `  for (var q_idx = wg_id; q_idx < n_bnb_tot; q_idx = q_idx + wg_stride) {
    if (tid == 0u) {
      let src = BNB_OFF + q_idx * 4u;
      let pa = atomicLoad(&pair_ws[src + 0u]);
      let pb = atomicLoad(&pair_ws[src + 1u]);
      let cs = atomicLoad(&pair_ws[src + 2u]);
      let fl = atomicLoad(&pair_ws[src + 3u]);
      wg_pair_hdr = vec4<u32>(pa, pb, cs, 1u | (fl << 1u));
    }

    let hdr_u = workgroupUniformLoad(&wg_pair_hdr);

  let a = hdr_u.x;
  let b = hdr_u.y;
  let cache_slot = hdr_u.z;
  let flags_in = hdr_u.w >> 1u;
  let swept_triggered = (flags_in & 4u) != 0u;
  var entry_pose_mode = !swept_triggered && ((flags_in & 2u) != 0u);
${pairPosesWgsl(cfg, true)}
  let st_a = body_props(a);
  let st_b = body_props(b);

  let s_pair = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
  let L_span = max(s_pair, min(st_a.bbox_c_r.w, st_b.bbox_c_r.w));
  let eps_s = clamp(0.008 * s_pair, 4e-7, 0.15 * s_pair);
  let keep_band = compute_spec_band(pose_a1, pose_a0, st_a, pose_b1, pose_b0, st_b, s_pair);
  let grav_step_p3 = length(params.gravity.xyz) * params.dt * params.dt;
  var n_pr = 0u;
  if (cache_slot != EMPTY_U32 && !swept_triggered) {
    n_pr = min(bitcast<vec4<u32>>(pair_cache[cache_slot * CACHE_STRIDE + 0u]).z, K_MAX);
  }
  let reach = max(max(0.06 * s_pair, 1.05 * keep_band + grav_step_p3), 1e-4);
  let disp_ab_w = (pose_a1.delta.xyz - pose_a0.delta.xyz) - (pose_b1.delta.xyz - pose_b0.delta.xyz);
  let swept_pad = max(0.25 * s_pair, length(disp_ab_w) * 0.025);

  let mode_a = st_a.info.y & 0xffu;
  let m_a = (st_a.info.y >> 8u) & 0xffu;
  let mode_b = st_b.info.y & 0xffu;
  let m_b = (st_b.info.y >> 8u) & 0xffu;

  var search_tau = 1.0;
  var swept_n_code = 0.0;
  var pose_a = pose_a1;
  var pose_b = pose_b1;
  var rel_disp_p3 = 0.0;

  if (swept_triggered) {
    let sw_info = bnb_scratch[q_idx * 2u + 1u];
    search_tau = sw_info.x;
    swept_n_code = sw_info.z;
    pose_a = interp_pose(pose_a0, pose_a1, search_tau);
    pose_b = interp_pose(pose_b0, pose_b1, search_tau);
  } else if (entry_pose_mode) {
    ${searchPose}
    let rot_ab = length(q_diff_world(pose_a1.quat, pose_a0.quat)) * st_a.bbox_c_r.w
               + length(q_diff_world(pose_b1.quat, pose_b0.quat)) * st_b.bbox_c_r.w;
    rel_disp_p3 = length(disp_ab_w) + rot_ab;
  }
  let t_eval = params.time + search_tau * params.dt;

  let pos_a_w = body_world_pos(pose_a);
  let pos_b_w = body_world_pos(pose_b);
  let Ra_c = q_to_mat(pose_a.quat);
  let Rb_c = q_to_mat(pose_b.quat);
  let param_a_s = ((st_a.info.w >> 16u) & 1u) != 0u;
  let param_b_s = ((st_b.info.w >> 16u) & 1u) != 0u;
  let obb_ok_a = (m_a == 0u) && !param_a_s;
  let obb_ok_b = (m_b == 0u) && !param_b_s;

${cfg.diagonalContacts ? `  let axis = normalize(params.gravity.xyz);
  let ax = abs(transpose(Ra_c) * axis);
  let bx = abs(transpose(Rb_c) * axis);
  let aligned = !swept_triggered && max(ax.x, max(ax.y, ax.z)) > 0.999999 && max(bx.x, max(bx.y, bx.z)) > 0.999999;` :
    '  let aligned = false;'}
  let mg_cert = select(0.03 * L_span, 0.06 * L_span, !aligned && !COARSE_SEARCH);
  var prune_band = select(reach, swept_pad, swept_triggered);
  if (entry_pose_mode) {
    prune_band = keep_band;
  }
  let r_grow_p3 = select(0.5 * prune_band + mg_cert, swept_pad, swept_triggered);
  var dir_pad_p3 = vec3<f32>(r_grow_p3);

  var orig_bnb = vec3<f32>(0.0);
  var R_bnb = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
  var ov_lo = max(sweep_endpoint(a, 0u, pair_origin), sweep_endpoint(b, 0u, pair_origin));
  var ov_hi = min(sweep_endpoint(a, 1u, pair_origin), sweep_endpoint(b, 1u, pair_origin));
  var ov_empty = any(ov_hi < ov_lo);

  // A pure diagonal stretch maps an entire bounding box to another
  // box in the same frame. Use the map at the search instant, including
  // the offset of its center, on parallel support faces.
  // Driven SDF coordinates can move the surface without stretching
  // its box. Keep those bounds in the original material frame.
  let da_box = ${cfg.hasDiagonalScale ? 'map_exp_diag(mode_a, pose_a.s)' : 'vec3f(1)'};
  let db_box = ${cfg.hasDiagonalScale ? 'map_exp_diag(mode_b, pose_b.s)' : 'vec3f(1)'};
  if (aligned || (obb_ok_a && obb_ok_b)) {
    let Ra_t = transpose(Ra_c);
    let Rb_t = transpose(Rb_c);
    let wca = pos_a_w + Ra_c * (da_box * st_a.bbox_c_r.xyz);
    let wcb = pos_b_w + Rb_c * (db_box * st_b.bbox_c_r.xyz);
    let dc_w = wcb - wca;

    let ha_a = da_box * st_a.bbox_h_feat.xyz + vec3<f32>(r_grow_p3);
    let hb_b = db_box * st_b.bbox_h_feat.xyz + vec3<f32>(r_grow_p3);

    let R_ab = Ra_t * Rb_c;
    let cb_in_a = Ra_t * dc_w;
    let hb_in_a = abs(R_ab[0]) * hb_b.x + abs(R_ab[1]) * hb_b.y + abs(R_ab[2]) * hb_b.z;
    let lo_in_a = max(-ha_a, cb_in_a - hb_in_a);
    let hi_in_a = min( ha_a, cb_in_a + hb_in_a);
    let ok_a = all(hi_in_a >= lo_in_a);
    let ext_a = max(hi_in_a - lo_in_a, vec3<f32>(0.0));
    let vol_a = ext_a.x * ext_a.y * ext_a.z;

    let R_ba = transpose(R_ab);
    let ca_in_b = -(Rb_t * dc_w);
    let ha_in_b = abs(R_ba[0]) * ha_a.x + abs(R_ba[1]) * ha_a.y + abs(R_ba[2]) * ha_a.z;
    let lo_in_b = max(-hb_b, ca_in_b - ha_in_b);
    let hi_in_b = min( hb_b, ca_in_b + ha_in_b);
    let ok_b = all(hi_in_b >= lo_in_b);
    let ext_b = max(hi_in_b - lo_in_b, vec3<f32>(0.0));
    let vol_b = ext_b.x * ext_b.y * ext_b.z;

    ov_empty = !ok_a || !ok_b;
    let use_b_f = vol_b < vol_a;
    orig_bnb = select(wca, wcb, use_b_f);
    R_bnb = mat3x3<f32>(
      select(Ra_c[0], Rb_c[0], use_b_f),
      select(Ra_c[1], Rb_c[1], use_b_f),
      select(Ra_c[2], Rb_c[2], use_b_f)
    );
    ov_lo = select(lo_in_a, lo_in_b, use_b_f);
    ov_hi = select(hi_in_a, hi_in_b, use_b_f);
  } else {
    var lo_a = sweep_endpoint(a, 0u, pair_origin);
    var hi_a = sweep_endpoint(a, 1u, pair_origin);
    var lo_b = sweep_endpoint(b, 0u, pair_origin);
    var hi_b = sweep_endpoint(b, 1u, pair_origin);
    let pad_w = dir_pad_p3;
    let diagonal_a = ${cfg.diagonalContacts ? 'true' : 'm_a == 0u || (st_a.info.w & (1u << 29u)) != 0u'};
    let diagonal_b = ${cfg.diagonalContacts ? 'true' : 'm_b == 0u || (st_b.info.w & (1u << 29u)) != 0u'};
    if ((swept_triggered && diagonal_a) || obb_ok_a) {
      let wca = pos_a_w + Ra_c * (da_box * st_a.bbox_c_r.xyz);
      let half_a = da_box * st_a.bbox_h_feat.xyz;
      let wha = abs(Ra_c[0]) * half_a.x + abs(Ra_c[1]) * half_a.y + abs(Ra_c[2]) * half_a.z + pad_w;
      lo_a = wca - wha; hi_a = wca + wha;
    }
    if ((swept_triggered && diagonal_b) || obb_ok_b) {
      let wcb = pos_b_w + Rb_c * (db_box * st_b.bbox_c_r.xyz);
      let half_b = db_box * st_b.bbox_h_feat.xyz;
      let whb = abs(Rb_c[0]) * half_b.x + abs(Rb_c[1]) * half_b.y + abs(Rb_c[2]) * half_b.z + pad_w;
      lo_b = wcb - whb; hi_b = wcb + whb;
    }
    ov_lo = max(lo_a, lo_b);
    ov_hi = min(hi_a, hi_b);
    ov_empty = any(ov_hi < ov_lo);
  }

  let lb_box_cap = 2.0 * r_grow_p3;
  let cert_cap = select(prune_band + mg_cert, min(prune_band + 2.0 * mg_cert, lb_box_cap), m_a == 0u && m_b == 0u && !param_a_s && !param_b_s && !swept_triggered);
  let band_bnb = max(0.10 * s_pair, 2.0 * eps_s);
  let ext0 = max(ov_hi - ov_lo, vec3<f32>(1e-5));
  let max_ext0 = max(ext0.x, max(ext0.y, max(ext0.z, 1e-6)));
  let min_ext0 = min(ext0.x, min(ext0.y, ext0.z));
  let max_r_pair = max(st_a.bbox_c_r.w, st_b.bbox_c_r.w);
  let deep_oct = max_ext0 > 2.4 * L_span || max_r_pair > 3.5 * L_span || swept_triggered || !COARSE_SEARCH;
  let small_ov = max_ext0 <= 0.25 * s_pair;
  var n_div = vec3u(4);
${cfg.diagonalContacts ? `  // Cover the two long axes of a shallow intersection. Repeated
  // isotropic subdivision can otherwise leave all the material
  // witnesses of a flat patch on one side of the center of pressure.
  if (aligned) {
    // The speculative band may be wider than the patch at long
    // timesteps. Test the physical overlap before adding that band.
    let dir = abs(transpose(R_bnb) * axis);
    let span = ext0 - 2.0 * r_grow_p3;
    if (dir.z > 0.999 && span.z < 0.1 * min(ext0.x, ext0.y)) { n_div = vec3u(8, 8, 1); }
    if (dir.x > 0.999 && span.x < 0.1 * min(ext0.y, ext0.z)) { n_div = vec3u(1, 8, 8); }
    if (dir.y > 0.999 && span.y < 0.1 * min(ext0.x, ext0.z)) { n_div = vec3u(8, 1, 8); }
  }` : ''}
  let m_init = select(n_div.x * n_div.y * n_div.z, 0u, ov_empty);
  let app_p3 = length(disp_ab_w);

  if (tid == 0u) {
    let motor_m = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
    let world_pin_m = (((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u;
    let top_iters_m = select(5u, 4u, !world_pin_m && length(params.gravity.xyz) < 1e-4);
    let deep_iters_m = select(select(3u, 4u, !motor_m && params.counts0.y <= 32u && max_ext0 > 5.0 * s_pair), top_iters_m, params.counts0.y <= 4u && max_ext0 > 5.0 * s_pair);
    let depth = select(select(2u, 1u, small_ov), deep_iters_m, deep_oct)${refineParametric};
    let n_iters_init = ${cfg.diagonalContacts ? 'select(depth, 1u, n_div.x != 4u)' : 'depth'};
    atomicStore(&wg_na, m_init);
    atomicStore(&wg_bestU, enc_f32(1e30));
    atomicStore(&wg_leafU, enc_f32(1e30));
    atomicStore(&wg_deepU, enc_f32(1e30));
    atomicStore(&wg_lbU, enc_f32(cert_cap));
    wg_nsel = 0u;
    let gt_u = select(6u, 8u, deep_oct);
    let pk_u = min(gt_u, 16u - n_pr);
    wg_ctrl4 = vec4<u32>(m_init, n_iters_init, n_pr, pk_u);
    if (m_init == 0u) {
      bnb_scratch[q_idx * 2u + 0u] = vec4<f32>(0.0);
      if (!swept_triggered) {
        record_empty_bnb_cache(a, pose_a, b, pose_b, cache_slot, cert_cap, keep_band);
      }
    }
  }
  let ctrl0 = workgroupUniformLoad(&wg_ctrl4);
  if (ctrl0.x == 0u) { continue; }
  let n_bnb_iters = ctrl0.y;
  let n_prev_reserved = ctrl0.z;
  let goal_tot = ctrl0.w;
  let cap_lvl = BB_CAP;
  let Ma_bnb = transpose(Ra_c) * R_bnb;
  let Mb_bnb = transpose(Rb_c) * R_bnb;
  let shape_id_a = st_a.info.x;
  let shape_id_b = st_b.info.x;
  let lip_a = max(st_a.lame_vol.w, 1.0);
  let lip_b = max(st_b.lame_vol.w, 1.0);
  let ca_loc = st_a.bbox_c_r.xyz;
  let cb_loc = st_b.bbox_c_r.xyz;
  let ha_loc = st_a.bbox_h_feat.xyz;
  let hb_loc = st_b.bbox_h_feat.xyz;
  let sa_eval = pose_a.s;
  let sb_eval = pose_b.s;
  let Ya_orig = transpose(Ra_c) * (orig_bnb - pos_a_w);
  let Yb_orig = transpose(Rb_c) * (orig_bnb - pos_b_w);`}

  var m_eval = ctrl0.x;
  var lev = 0u;
  var leaf_ready = false;
  for (var it = 0u; it <= n_bnb_iters; it = it + 1u) {
    if (m_eval == 0u) { break; }
    let cell_sz = (${!hasModes ? 'wg_ctx[2u].xyz' : 'ext0'}) / vec3<f32>(n_div);
    let two_rad = length(cell_sz);
    {
      let hw_cell = 0.5 * cell_sz;
${!hasModes ? `      let cbits_r0 = ${cfg.multiLaneRigid ? 'u32(wg_ctx[16u].w)' : 'bitcast<u32>(wg_ctx[16u].w)'};
      let obb_ok_a = (cbits_r0 & 1u) != 0u;
      let obb_ok_b = (cbits_r0 & 2u) != 0u;
      let ha_loc = wg_ctx[16u].xyz;
      let hb_loc = wg_ctx[17u].xyz;
      let Ma0_r = wg_ctx[6u].xyz;
      let Ma1_r = wg_ctx[7u].xyz;
      let Ma2_r = wg_ctx[8u].xyz;
      let Mb0_r = wg_ctx[9u].xyz;
      let Mb1_r = wg_ctx[10u].xyz;
      let Mb2_r = wg_ctx[11u].xyz;
      let rYa = abs(Ma0_r) * hw_cell.x + abs(Ma1_r) * hw_cell.y + abs(Ma2_r) * hw_cell.z;
      let rYb = abs(Mb0_r) * hw_cell.x + abs(Mb1_r) * hw_cell.y + abs(Mb2_r) * hw_cell.z;
      let prune_band = wg_ctx[3u].w;
      let band_bnb = wg_ctx[4u].w;
      let cert_cap = wg_ctx[5u].w;
      let ov_lo_r = wg_ctx[1u].xyz;
      let ext0_r = wg_ctx[2u].xyz;
      let Ya0_r = wg_ctx[12u].xyz;
      let Yb0_r = wg_ctx[13u].xyz;
      let ca_loc_r = wg_ctx[14u].xyz;
      let cb_loc_r = wg_ctx[15u].xyz;
      let sid_a_r = u32(wg_ctx[14u].w);
      let sid_b_r = u32(wg_ctx[15u].w);
      let lip_a_r = wg_ctx[8u].w;
      let lip_b_r = wg_ctx[9u].w;
      let t_eval_r = wg_ctx[10u].w;` : `      let rYa = abs(Ma_bnb[0]) * hw_cell.x + abs(Ma_bnb[1]) * hw_cell.y + abs(Ma_bnb[2]) * hw_cell.z;
      let rYb = abs(Mb_bnb[0]) * hw_cell.x + abs(Mb_bnb[1]) * hw_cell.y + abs(Mb_bnb[2]) * hw_cell.z;`}
      let ha_exp = ha_loc + rYa;
      let hb_exp = hb_loc + rYb;
      let is_leaf_lvl = it == n_bnb_iters;
      let thr_eval = select(min(prune_band, dec_f32(atomicLoad(&wg_bestU)) + band_bnb), prune_band, swept_triggered || it == 0u);
      let thr_skip_ch = min(cert_cap, thr_eval) + select(two_rad, 0.5 * two_rad, is_leaf_lvl);
      let d_cut_s = select(1e30, 0.5 * thr_skip_ch, thr_skip_ch > 0.0 && thr_skip_ch < 1e20);
      var best_l = 1e30;
      var min_lb0 = 1e30;
      let nd_xy0 = n_div.x * n_div.y;
      for (var e = tid; e < m_eval; e = e + WG_BNB) {
        let c0_e = (e % n_div.x) | (((e / n_div.x) % n_div.y) << 10u) | ((e / nd_xy0) << 20u);
        let c_ch = select(wg_lb[e], c0_e, it == 0u);
${!hasModes ? `        let p_loc = bnb_cell_center(c_ch, n_div, ov_lo_r, ext0_r);
        let Ya = Ya0_r + Ma0_r * p_loc.x + Ma1_r * p_loc.y + Ma2_r * p_loc.z;
        let Yb = Yb0_r + Mb0_r * p_loc.x + Mb1_r * p_loc.y + Mb2_r * p_loc.z;
        let YaOff = abs(Ya - ca_loc_r);
        let YbOff = abs(Yb - cb_loc_r);` : `        let p_loc = bnb_cell_center(c_ch, n_div, ov_lo, ext0);
        let Ya = Ya_orig + Ma_bnb * p_loc;
        let Yb = Yb_orig + Mb_bnb * p_loc;
        let YaOff = abs(Ya - ca_loc);
        let YbOff = abs(Yb - cb_loc);`}
        var lb_obb = -1e30;
        if (obb_ok_a) {
          let da_ex = length(max(YaOff - ha_exp, vec3<f32>(0.0)));
          if (da_ex > 0.0) { lb_obb = da_ex; }
        }
        if (obb_ok_b && (swept_triggered || 2.0 * lb_obb < thr_eval)) {
          let db_ex = length(max(YbOff - hb_exp, vec3<f32>(0.0)));
          if (db_ex > 0.0) { lb_obb = max(lb_obb, db_ex); }
        }
        let lb_cell_T = 2.0 * lb_obb;
        var Tv = lb_cell_T + two_rad;
        var Sv = 1e30;
        if (swept_triggered || lb_cell_T < thr_eval) {
          var dv = vec2<f32>(0.0);
${hasModes ? `          if (m_a > 0u || m_b > 0u) {
            let xc = orig_bnb + R_bnb * p_loc;
            dv = eval_pair_lb(pose_a, st_a, pose_b, st_b, xc, t_eval, thr_skip_ch);
          } else {
            let qa_m = max(YaOff.x - ha_loc.x, max(YaOff.y - ha_loc.y, YaOff.z - ha_loc.z));
            let qb_m = max(YbOff.x - hb_loc.x, max(YbOff.y - hb_loc.y, YbOff.z - hb_loc.z));
            let b_first = qb_m > qa_m;
            var d_first = 0.0;
            for (var pass_s = 0u; pass_s < 2u; pass_s = pass_s + 1u) {
              if (pass_s == 1u && 2.0 * d_first >= thr_skip_ch) {
                dv = vec2<f32>(d_first, d_first);
                break;
              }
              let do_b = select(b_first, !b_first, pass_s == 1u);
              let Y_s = select(Ya, Yb, do_b);
              let off_s = select(YaOff, YbOff, do_b);
              let h_s = select(ha_loc, hb_loc, do_b);
              let obb_s = select(obb_ok_a, obb_ok_b, do_b);
              var v_s = 0.0;
              var hit_obb = false;
              if (obb_s && d_cut_s < 1e20) {
                let q_s = max(off_s - h_s, vec3<f32>(0.0));
                let d2_s = dot(q_s, q_s);
                if (d2_s >= d_cut_s * d_cut_s) {
                  v_s = sqrt(d2_s);
                  hit_obb = true;
                }
              }
              if (!hit_obb) {
                let sid_s = select(shape_id_a, shape_id_b, do_b);
                let lip_s = select(lip_a, lip_b, do_b);
                let s_vec = select(sa_eval, sb_eval, do_b);
                let fc_s = select(1e30, d_cut_s * lip_s, d_cut_s < 1e20);
                v_s = eval_shape_lb(sid_s, Y_s, s_vec, t_eval, fc_s) / lip_s;
              }
              if (pass_s == 0u) { d_first = v_s; }
              if (do_b) { dv.y = v_s; } else { dv.x = v_s; }
            }
          }` : `          {
            let qa_box = max(YaOff.x - ha_loc.x, max(YaOff.y - ha_loc.y, YaOff.z - ha_loc.z));
            let qb_box = max(YbOff.x - hb_loc.x, max(YbOff.y - hb_loc.y, YbOff.z - hb_loc.z));
            let swap_ab = qb_box > qa_box;
            let leaf_sum_cap = prune_band + 0.44 * two_rad;
            var d1_v = 0.0;
            var d2_v = 0.0;
            for (var sk = 0u; sk < 2u; sk = sk + 1u) {
              if (sk == 1u && 2.0 * d1_v >= thr_skip_ch) {
                d2_v = d1_v;
                break;
              }
              let use_b_s = select(swap_ab, !swap_ab, sk == 1u);
              let Y_k = select(Ya, Yb, use_b_s);
              let Off_k = select(YaOff, YbOff, use_b_s);
              let h_k = select(ha_loc, hb_loc, use_b_s);
              let obb_k = select(obb_ok_a, obb_ok_b, use_b_s);
              let sid_k = select(sid_a_r, sid_b_r, use_b_s);
              let lip_k = select(lip_a_r, lip_b_r, use_b_s);
              let dc_k = select(d_cut_s, min(d_cut_s, leaf_sum_cap - d1_v), sk == 1u && is_leaf_lvl && !swept_triggered);
              var dk_v = 0.0;
              var hit_k = false;
              if (obb_k && dc_k > 0.0 && dc_k < 1e20) {
                let q_k = max(Off_k - h_k, vec3<f32>(0.0));
                let d2_k = dot(q_k, q_k);
                if (d2_k >= dc_k * dc_k) {
                  dk_v = sqrt(d2_k);
                  hit_k = true;
                }
              }
              if (!hit_k) {
                let fc_k = select(1e30, dc_k * lip_k, dc_k < 1e20);
                dk_v = eval_shape_lb(sid_k, Y_k, vec4<f32>(0.0), t_eval_r, fc_k) / lip_k;
              }
              if (sk == 0u) { d1_v = dk_v; } else { d2_v = dk_v; }
            }
            dv = select(vec2<f32>(d1_v, d2_v), vec2<f32>(d2_v, d1_v), swap_ab);
          }`}
          let Tv_raw = 2.0 * max(dv.x, dv.y);
          Tv = select(max(Tv_raw, lb_cell_T + two_rad), Tv_raw, is_leaf_lvl);
          Sv = dv.x + dv.y;
          best_l = min(best_l, Tv_raw);
          min_lb0 = min(min_lb0, max(lb_cell_T, Tv_raw - two_rad));
        } else {
          min_lb0 = min(min_lb0, lb_cell_T);
        }
        wg_la[e] = c_ch;
        wg_ta[e] = Tv;
        wg_tb[e] = Sv;
      }
      atomicMin(&wg_bestU, enc_f32(best_l));
      if (it <= 1u) {
        atomicMin(&wg_deepU, enc_f32(min_lb0));
      }
    }

    if (it == n_bnb_iters && it > 1u) {
      leaf_ready = true;
      break;
    }

    let max_csz = max(cell_sz.x, max(cell_sz.y, cell_sz.z));
    let sp = vec3<u32>(
      select(1u, 2u, cell_sz.x > 0.51 * max_csz),
      select(1u, 2u, cell_sz.y > 0.51 * max_csz),
      select(1u, 2u, cell_sz.z > 0.51 * max_csz)
    );
    let n_ch = sp.x * sp.y * sp.z;

    workgroupBarrier();
    if (tid == 0u) {
${!hasModes ? `      let prune_band = wg_ctx[3u].w;
      let s_pair = wg_ctx[0u].w;
      let keep_band = wg_ctx[6u].w;
      let app_p3 = wg_ctx[7u].w;
      let deep_oct = (${cfg.multiLaneRigid ? 'u32(wg_ctx[16u].w)' : 'bitcast<u32>(wg_ctx[16u].w)'} & 4u) != 0u;` : ''}
      let u_it = dec_f32(atomicLoad(&wg_bestU));
      var ctrl_it = 0u;
      if (it <= 1u) {
        let lb_it = dec_f32(atomicLoad(&wg_deepU));
        let prune_it = !swept_triggered && (lb_it >= prune_band);
        let air_stop_cert = lb_it > max(0.05 * s_pair, 1.2 * keep_band);
        let air_stop_heur = (COARSE_SEARCH) && (u_it > 0.40 * s_pair) && (u_it > 0.90 * app_p3);
        let air_stop_it = (it == 1u) && (it < n_bnb_iters) && !swept_triggered && !deep_oct && (air_stop_cert || air_stop_heur);
        ctrl_it = select(select(0u, 2u, air_stop_it), 1u, prune_it);
        if (prune_it) {
          atomicStore(&wg_na, 0u);
          atomicMin(&wg_lbU, enc_f32(lb_it));
        } else if (air_stop_it) {
          atomicMin(&wg_lbU, enc_f32(lb_it));
        }
        atomicStore(&wg_deepU, enc_f32(1e30));
      }
      let n_cur_t0 = min(atomicLoad(&wg_na), cap_lvl);
      let large_cap_ok = COARSE_SEARCH && !swept_triggered && !deep_oct;
      let air_cap_ok = large_cap_ok && (it <= 1u && (u_it - two_rad) > 0.02 * s_pair);
      let leaf_cap = select(cap_lvl, 160u, it >= 1u);
      let cur_cap = select(cap_lvl, select(min(cap_lvl, leaf_cap), min(cap_lvl, 64u), air_cap_ok), large_cap_ok);
      let need_bi = select(0u, 1u, n_cur_t0 * n_ch > cur_cap);
      atomicStore(&wg_ccnt, 0u);
      wg_ctrl4 = vec4<u32>(ctrl_it, need_bi | (n_cur_t0 << 16u), cur_cap, bitcast<u32>(u_it));
    }
    let c_it = workgroupUniformLoad(&wg_ctrl4);
    if (c_it.x == 1u) { break; }
    if (c_it.x == 2u) { leaf_ready = true; break; }
    if (it == n_bnb_iters) { leaf_ready = true; break; }

    let U_cur = bitcast<f32>(c_it.w);
    let thr = select(min(${!hasModes ? 'wg_ctx[3u].w' : 'prune_band'}, U_cur + ${!hasModes ? 'wg_ctx[4u].w' : 'band_bnb'}), ${!hasModes ? 'wg_ctx[3u].w' : 'prune_band'}, swept_triggered);
    let n_cur = c_it.y >> 16u;
    let eff_cap_lvl = c_it.z;
    var cut = 1e30;
    if ((c_it.y & 1u) != 0u) {
      var mine = 0u;
      for (var e = tid; e < n_cur; e = e + WG_BNB) {
        if (wg_ta[e] - two_rad < thr) { mine = mine + 1u; }
      }
      atomicAdd(&wg_ccnt, mine);
      workgroupBarrier();
      if (tid == 0u) {
        let ov = atomicLoad(&wg_ccnt) * n_ch > eff_cap_lvl;
        wg_u_val = select(0u, 1u, ov);
        wg_wlo = select(1e30, U_cur, ov);
        wg_whi = thr + two_rad;
        wg_wmid = 0.5 * (wg_wlo + wg_whi);
        atomicStore(&wg_ccnt, 0u);
      }
      if (workgroupUniformLoad(&wg_u_val) == 1u) {
        let max_bi = select(5u, 3u, COARSE_SEARCH);
        for (var r_bi = 0u; r_bi < max_bi; r_bi = r_bi + 1u) {
          let mid_v = wg_wmid;
          var c_bel = 0u;
          for (var e = tid; e < n_cur; e = e + WG_BNB) {
            if (wg_ta[e] < mid_v) { c_bel = c_bel + 1u; }
          }
          atomicAdd(&wg_ccnt, c_bel);
          workgroupBarrier();
          if (tid == 0u) {
            if (atomicLoad(&wg_ccnt) * n_ch <= eff_cap_lvl) { wg_wlo = mid_v; } else { wg_whi = mid_v; }
            wg_wmid = 0.5 * (wg_wlo + wg_whi);
            atomicStore(&wg_ccnt, 0u);
          }
          workgroupBarrier();
        }
      }
      cut = wg_wlo;
    }

    var own = vec2<u32>(0u, 0u);
    var own_tie = 0u;
    let tie_thr = U_cur + 1e-3 * two_rad;
    var lower = 1e30;
${rSub === 1 ? '' : `    let v_sel = tid / ${rSub}u;
    let n_sel = select(0u, (n_cur - v_sel + ${wgRef - 1}u) / ${wgRef}u, n_cur > v_sel);
    let j_sel_lo = (n_sel * (tid % ${rSub}u)) / ${rSub}u;
    let j_sel_hi = (n_sel * (tid % ${rSub}u + 1u)) / ${rSub}u;
`}    ${selLoop}
      let ta_e = wg_ta[e];
      let bnd = ta_e - two_rad;
      if (bnd >= thr) {
        lower = min(lower, bnd);
      } else {
        if (ta_e <= tie_thr) { own_tie = own_tie + 1u; }
        let cls = select(0u, 1u, ta_e >= cut);
        own[cls] = own[cls] + 1u;
      }
    }
    atomicMin(&wg_lbU, enc_f32(lower));
    wg_lane_cnt[tid] = (own.x & 0x3ffu) | ((own.y & 0x3ffu) << 10u) | ((own_tie & 0x3ffu) << 20u);
    workgroupBarrier();

    var pref_p = 0u;
    var tot_p_u = 0u;
    for (var k = 0u; k < WG_BNB; k = k + 1u) {
      let lc = wg_lane_cnt[k];
      tot_p_u = tot_p_u + lc;
      if (k < tid) { pref_p = pref_p + lc; }
    }
    let pref = vec2<u32>(pref_p & 0x3ffu, (pref_p >> 10u) & 0x3ffu);
    let tot = vec2<u32>(tot_p_u & 0x3ffu, (tot_p_u >> 10u) & 0x3ffu);
    var tie_rk = (pref_p >> 20u) & 0x3ffu;
    let tot_tie = (tot_p_u >> 20u) & 0x3ffu;
    let cap_p = eff_cap_lvl / n_ch;
    let s_pair_tie = ${!hasModes ? 'wg_ctx[0u].w' : 's_pair'};
    let flat_min_tie = (cap_p >= 64u) && (U_cur <= 0.08 * s_pair_tie) && (tot_tie > cap_p);
    var next_out = n_ch * (pref + vec2<u32>(0u, tot.x));
    let children = n_ch * (tot.x + tot.y);
    let m_out = select(min(children, eff_cap_lvl), cap_p * n_ch, flat_min_tie);
    if (tid == 0u) {
      atomicStore(&wg_na, m_out);
      wg_u_val = m_out;
    }

    var drop_lb = 1e30;
    ${selLoop}
      let ta_e = wg_ta[e];
      if (ta_e - two_rad >= thr) { continue; }
      var st_i = 0u;
      if (flat_min_tie) {
        if (ta_e > tie_thr) {
          drop_lb = min(drop_lb, ta_e - two_rad);
          continue;
        }
        let rk = tie_rk;
        tie_rk = rk + 1u;
        let q0 = (rk * cap_p) / tot_tie;
        let q1 = ((rk + 1u) * cap_p) / tot_tie;
        if (q0 >= q1) {
          drop_lb = min(drop_lb, ta_e - two_rad);
          continue;
        }
        st_i = q0 * n_ch;
      } else {
        let cls = select(0u, 1u, ta_e >= cut);
        st_i = next_out[cls];
        next_out[cls] = st_i + n_ch;
        if (st_i + n_ch > eff_cap_lvl) {
          drop_lb = min(drop_lb, ta_e - two_rad);
          continue;
        }
      }
      let par_c = wg_la[e];
      let px = (par_c & 1023u) * sp.x;
      let py = ((par_c >> 10u) & 1023u) * sp.y;
      let pz = (par_c >> 20u) * sp.z;
      var k_out = 0u;
      for (var kz = 0u; kz < sp.z; kz = kz + 1u) {
        for (var ky = 0u; ky < sp.y; ky = ky + 1u) {
          for (var kx = 0u; kx < sp.x; kx = kx + 1u) {
            wg_lb[st_i + k_out] = (px + kx) | ((py + ky) << 10u) | ((pz + kz) << 20u);
            k_out = k_out + 1u;
          }
        }
      }
    }
    atomicMin(&wg_lbU, enc_f32(drop_lb));
    m_eval = workgroupUniformLoad(&wg_u_val);

    n_div = n_div * sp;
    lev = lev + 1u;
  }

  if (tid < n_prev_reserved) {
    let header = cache_slot * CACHE_STRIDE;
    let wb = witness_start(header, bitcast<u32>(pair_cache[header].w)) + tid * WITNESS_STRIDE;
    let pw_c0 = pair_cache[wb + 0u];
${!hasModes ? `    let pose_a_r = BodyPose(wg_ctx[20u], wg_ctx[21u], wg_ctx[22u], wg_ctx[18u]);
    let pose_b_r = BodyPose(wg_ctx[23u], wg_ctx[24u], wg_ctx[25u], wg_ctx[19u]);
    let cbits_r = ${cfg.multiLaneRigid ? 'u32(wg_ctx[16u].w)' : 'bitcast<u32>(wg_ctx[16u].w)'};
    let xa_w = body_world_pos(pose_a_r) + q_rot(pose_a_r.quat, map_phi((cbits_r >> 8u) & 0xffu, pw_c0.xyz, pose_a_r.s));
    let xb_w = body_world_pos(pose_b_r) + q_rot(pose_b_r.quat, map_phi((cbits_r >> 16u) & 0xffu, pair_cache[wb + 1u].xyz, pose_b_r.s));` : `    let xa_w = body_world_pos(pose_a) + q_rot(pose_a.quat, map_phi(mode_a, pw_c0.xyz, pose_a.s));
    let xb_w = body_world_pos(pose_b) + q_rot(pose_b.quat, map_phi(mode_b, pair_cache[wb + 1u].xyz, pose_b.s));`}
    let enc_slot = f32(tid + 1u) + select(0.0, 64.0, pw_c0.w < -1e-9);
    wg_sel_seeds[16u + tid] = vec4<f32>(0.5 * (xa_w + xb_w), enc_slot);
  }
  workgroupBarrier();
  if (tid == 0u) {
    let n_leaves_raw = select(0u, min(atomicLoad(&wg_na), BB_CAP), leaf_ready);
    let u_fin_t0 = dec_f32(atomicLoad(&wg_bestU));
    let s_pair_f0 = ${!hasModes ? 'wg_ctx[0u].w' : 's_pair'};
    let keep_b_f0 = ${!hasModes ? 'wg_ctx[6u].w' : 'keep_band'};
    let pk_goal = select(goal_tot, min(goal_tot, 2u), COARSE_SEARCH && !swept_triggered && u_fin_t0 > max(0.38 * s_pair_f0, 0.85 * keep_b_f0));
    wg_ctrl4 = vec4<u32>(n_leaves_raw, select(0u, pk_goal, n_leaves_raw > 0u), bitcast<u32>(u_fin_t0), 0u);
    atomicStore(&wg_pick, 0xffffffffu);
    atomicStore(&wg_deepU, enc_f32(1e30));
  }

  let leaf_ctrl = workgroupUniformLoad(&wg_ctrl4);
  let n_leaves = leaf_ctrl.x;
  let n_picks_goal = leaf_ctrl.y;
  let U_fin = bitcast<f32>(leaf_ctrl.z);

  if (n_leaves > 0u) {
    let ext_leaf_v = ${!hasModes ? 'wg_ctx[2u].xyz' : 'ext0'};
    let lspan_leaf_v = ${!hasModes ? 'wg_ctx[1u].w' : 'L_span'};
    let spair_leaf_v = ${!hasModes ? 'wg_ctx[0u].w' : 's_pair'};
    let rad_leaf = 0.5 * length(ext_leaf_v / vec3<f32>(n_div));
    let world_pin_lv = ${!hasModes ? `(${cfg.multiLaneRigid ? 'u32(wg_ctx[16u].w)' : 'bitcast<u32>(wg_ctx[16u].w)'} & 8u) != 0u` : '(((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u'};
    let sep_scale_leaf = select(select(lspan_leaf_v, max(spair_leaf_v, min(lspan_leaf_v, 0.5 * length(ext_leaf_v))), world_pin_lv), lspan_leaf_v, COARSE_SEARCH);
    let minsep = ${cfg.worldHinges ? '0.03' : '0.0625'} * sep_scale_leaf;
    {
      let prune_b_f = ${!hasModes ? 'wg_ctx[3u].w' : 'prune_band'};
      let band_b_f = ${!hasModes ? 'wg_ctx[4u].w' : 'band_bnb'};
      let s_pair_f = ${!hasModes ? 'wg_ctx[0u].w' : 's_pair'};
      let motor_lv = ${!hasModes ? `(${cfg.multiLaneRigid ? 'u32(wg_ctx[16u].w)' : 'bitcast<u32>(wg_ctx[16u].w)'} & 16u) != 0u` : '((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u)'};
      let tight_leaf_b = ${!hasModes ? 'COARSE_SEARCH' : 'params.counts0.y > 24u'} || motor_lv;
      let rad_mul_p = select(2.0, 0.85, tight_leaf_b);
      let rad_mul_u = select(2.0, 1.15, tight_leaf_b);
      let thr_fin = select(min(prune_b_f + rad_mul_p * rad_leaf, U_fin + band_b_f + rad_mul_u * rad_leaf), prune_b_f + rad_mul_p * rad_leaf, swept_triggered);
      let bal_tol = 2.5 * rad_leaf + 0.02 * s_pair_f;
      var leaf_bound = 1e30;
      for (var e = tid; e < n_leaves; e = e + WG_BNB) {
        let t_leaf_v = wg_ta[e];
        // Include the surviving leaves too. They can all be polished
        // away, or disappear during a later material witness update.
        leaf_bound = min(leaf_bound, t_leaf_v - 2.0 * rad_leaf);
        let s_leaf_v = wg_tb[e];
        let cand = (s_leaf_v < thr_fin) && ((t_leaf_v <= 0.0) || ((t_leaf_v - s_leaf_v) < bal_tol));
        var d_c = select(-1.0, 1e30, cand);
        if (cand) {
${!hasModes ? `          let pc_e = bnb_cell_center(wg_la[e], n_div, wg_ctx[1u].xyz, wg_ctx[2u].xyz);
          let pe = wg_ctx[0u].xyz + wg_ctx[3u].xyz * pc_e.x + wg_ctx[4u].xyz * pc_e.y + wg_ctx[5u].xyz * pc_e.z;` : `          let pe = orig_bnb + R_bnb * bnb_cell_center(wg_la[e], n_div, ov_lo, ext0);`}
          for (var k = 0u; k < n_prev_reserved; k = k + 1u) {
            let cs_k = wg_sel_seeds[16u + k];
            if (cs_k.w >= 64.0) {
              d_c = min(d_c, length(pe - cs_k.xyz));
            }
          }
          atomicMin(&wg_leafU, enc_f32(s_leaf_v));
        }
        wg_ta[e] = d_c;
      }
      if (tid < n_leaves) { atomicMin(&wg_lbU, enc_f32(leaf_bound)); }
    }
    workgroupBarrier();

    if (n_prev_reserved > 0u) {
      for (var e = tid; e < n_leaves; e = e + WG_BNB) {
        if (wg_ta[e] >= minsep) {
          atomicMin(&wg_deepU, enc_f32(wg_tb[e]));
        }
      }
      workgroupBarrier();
    }

    let UL = atomicLoad(&wg_leafU);
    let DU = atomicLoad(&wg_deepU);
    for (var e = tid; e < n_leaves; e = e + WG_BNB) {
      let dc_e = wg_ta[e];
      let se_u = enc_f32(wg_tb[e]);
      let first_ok = (n_prev_reserved == 0u && dc_e > 0.0 && se_u == UL) ||
                     (n_prev_reserved > 0u && dc_e >= minsep && se_u == DU);
      if (first_ok) {
        atomicMin(&wg_pick, e);
      }
    }
    workgroupBarrier();
    if (tid == 0u) { wg_wpick = atomicLoad(&wg_pick); }

    for (var r_pk = 0u; r_pk < n_picks_goal; r_pk = r_pk + 1u) {
      let w_idx = workgroupUniformLoad(&wg_wpick);
      if (w_idx >= n_leaves) { break; }
      {
        let pw_loc = bnb_cell_center(wg_la[w_idx], n_div, ${!hasModes ? 'wg_ctx[1u].xyz, wg_ctx[2u].xyz' : 'ov_lo, ext0'});
        if (tid == 0u) {
          let pw = ${!hasModes ? 'wg_ctx[0u].xyz + wg_ctx[3u].xyz * pw_loc.x + wg_ctx[4u].xyz * pw_loc.y + wg_ctx[5u].xyz * pw_loc.z' : 'orig_bnb + R_bnb * pw_loc'};
          let cur_ns = wg_nsel;
          wg_sel_seeds[cur_ns] = vec4<f32>(pw, 0.0);
          wg_nsel = cur_ns + 1u;
          atomicStore(&wg_pick, 0u);
        }
        for (var e = tid; e < n_leaves; e = e + WG_BNB) {
          let dc_cur = wg_ta[e];
          if (dc_cur >= 0.0) {
            wg_ta[e] = min(dc_cur, length(bnb_cell_center(wg_la[e], n_div, ${!hasModes ? 'wg_ctx[1u].xyz, wg_ctx[2u].xyz' : 'ov_lo, ext0'}) - pw_loc));
          }
        }
      }
      if (r_pk + 1u < n_picks_goal) {
        workgroupBarrier();
        let thr_deep = min(${!hasModes ? 'wg_ctx[3u].w' : 'prune_band'}, U_fin + ${!hasModes ? 'wg_ctx[4u].w' : 'band_bnb'}) + 0.35 * rad_leaf;
        let eps_s_f = ${!hasModes ? 'wg_ctx[2u].w' : 'eps_s'};
        let max_ext0_f = ${!hasModes ? 'wg_ctx[13u].w' : 'max_ext0'};
        var bestv = 0u;
        let motor_pk = ${!hasModes ? `(${cfg.multiLaneRigid ? 'u32(wg_ctx[16u].w)' : 'bitcast<u32>(wg_ctx[16u].w)'} & 16u) != 0u` : '((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u)'};
        let zero_g_pk = !world_pin_lv && length(params.gravity.xyz) < 1e-4;
        for (var e = tid; e < n_leaves; e = e + WG_BNB) {
          let dc_cur = wg_ta[e];
          if (dc_cur >= minsep) {
            let s_ev = wg_tb[e];
            let use_touch_tier = ${cfg.multiLaneRigid ? 'true' : 'r_pk == 0u || motor_pk || zero_g_pk'};
${cfg.smallRigid ? `            // At a shallow minimum prefer the actual support polygon
            // over farther, speculative witnesses in the padded band.
            // A negative upper bound matters here. A shallower point
            // inside the rounded rim need not have a supporting normal.
            let coplanar = any(n_div == vec3u(1)) && s_ev < U_fin + 0.25 * eps_s_f;
            // Farthest-point sampling can replace a corner by a point
            // halfway along the edge. Preserve the outer moment arms.
            let pc = bnb_cell_center(wg_la[e], n_div, wg_ctx[1u].xyz, ext_leaf_v);
            let span = length(pc - (wg_ctx[1u].xyz + 0.5 * ext_leaf_v));
            let distance = select(dc_cur, 0.5 * (dc_cur + span), any(n_div == vec3u(1)));` : ''}
            let tier = select(select(0u, 1u, s_ev <= thr_deep), 2u, ${cfg.smallRigid ? 'coplanar || ' : ''}(use_touch_tier && s_ev < -0.5 * eps_s_f));
            let q_dist = min(u32((${cfg.smallRigid ? 'distance' : 'dc_cur'} / max_ext0_f) * 1024.0), 1023u);
            bestv = max(bestv, (tier << 29u) | (q_dist << 19u) | e);
          }
        }
        if (bestv != 0u) { atomicMax(&wg_pick, bestv); }
        workgroupBarrier();
        if (tid == 0u) {
          let pv = atomicLoad(&wg_pick);
          wg_wpick = select(0xffffffffu, pv & 0x7ffffu, pv != 0u);
        }
      }
    }
    workgroupBarrier();
  }

${cfg.multiLaneRigid ? `  if ((fl_u & 4u) != 0u) {
    // Use the free half of the seed list before appending the carried
    // material points. Replace the closest ray by the best B&B seed.
    if (tid < 8u) {
      let basis = mat3x3f(wg_ctx[3u].xyz, wg_ctx[4u].xyz, wg_ctx[5u].xyz);
      let ma = mat3x3f(wg_ctx[6u].xyz, wg_ctx[7u].xyz, wg_ctx[8u].xyz);
      let mb = mat3x3f(wg_ctx[9u].xyz, wg_ctx[10u].xyz, wg_ctx[11u].xyz);
      var best = vec4f(1e30);
      for (var k = tid; k < 32u; k += 8u) {
        let sample = face_probe(k, a, b, u32(wg_ctx[14u].w), u32(wg_ctx[15u].w),
                                wg_ctx[0u], wg_ctx[1u].xyz, wg_ctx[2u].xyz,
                                basis, ma, mb, wg_ctx[12u].xyz, wg_ctx[13u].xyz, wg_ctx[10u].w);
        if (sample.w < best.w) { best = sample; }
      }
      wg_sel_seeds[8u + tid] = vec4f(best.xyz, 0);
    }
    workgroupBarrier();
    if (tid == 0u && wg_nsel > 0u) {
      let central = wg_sel_seeds[0u];
      var replace = 0u;
      var nearest = 1e30;
      for (var k = 0u; k < 8u; k++) {
        let point = wg_sel_seeds[8u + k];
        let d = length(point.xyz - central.xyz);
        if (d < nearest) { nearest = d; replace = k; }
        wg_sel_seeds[k] = point;
      }
      wg_sel_seeds[replace] = central;
      wg_nsel = 8u;
    }
  }
` : ''}
  if (tid == 0u) {
${cfg.diagonalContacts ? `    var level_patch = false;
    // For a unit vector with nonnegative components dot(v,v.yzx)
    // bounds the transverse tilt near any principal axis.
    if (aligned && wg_nsel > 0u && dot(ax, ax.yzx) < 1e-5 && dot(bx, bx.yzx) < 1e-5) {
      let ha = da_box * st_a.bbox_h_feat.xyz;
      let hb = db_box * st_b.bbox_h_feat.xyz;
      let ra = dot(ha, ax);
      let rb = dot(hb, bx);
      let ca = pos_a_w + Ra_c * (da_box * st_a.bbox_c_r.xyz);
      let cb = pos_b_w + Rb_c * (db_box * st_b.bbox_c_r.xyz);
      let sep = dot(cb - ca, axis);
      if (abs(abs(sep) - ra - rb) < 0.01 * s_pair) {
        // Keep the first B&B seeds and all the carried witnesses.
        // Use up to six more slots around the smaller footprint to
        // span a centered load. Each goes through full SDF polishing.
        let first = min(wg_nsel, 16u - n_prev_reserved - 6u);
        level_patch = true;
        let center = select(cb, ca, st_a.bbox_c_r.w < st_b.bbox_c_r.w);
        let mid = center + axis * (dot(ca - center, axis) + 0.5 * (sep + sign(sep) * (ra - rb)));
        let h = min(ha, hb);
        let radius = 0.72 * min(h.x, min(h.y, h.z));
        let u = radius * normalize(cross(axis, select(vec3f(1,0,0), vec3f(0,1,0), abs(axis.x) > 0.7)));
        let v = cross(axis, u);
        for (var j = 0u; j < 6u; j++) {
          let angle = 6.2831853 * f32(j) / 6.0;
          wg_sel_seeds[first + j] = vec4f(mid + cos(angle) * u + sin(angle) * v, 0);
        }
        wg_nsel = first + 6u;
      }
    }
` : ''}    let ns = wg_nsel;
    for (var w = 0u; w < n_prev_reserved; w = w + 1u) {
      wg_sel_seeds[ns + w] = wg_sel_seeds[16u + w];
    }
    let tot_p = ns + n_prev_reserved;
    let valid_cert = !swept_triggered;
    let cert_cap_f = ${!hasModes ? 'wg_ctx[5u].w' : 'cert_cap'};
    let lb_cert = select(-1e30, min(dec_f32(atomicLoad(&wg_lbU)), cert_cap_f), valid_cert);

    if (tot_p == 0u) {
      bnb_scratch[q_idx * 2u + 0u] = vec4<f32>(0.0);
      wg_ctrl4 = vec4<u32>(0u, 0u, 0u, 0u);
      if (!swept_triggered) {
${!hasModes ? `        let pose_a_e = BodyPose(wg_ctx[20u], wg_ctx[21u], wg_ctx[22u], wg_ctx[18u]);
        let pose_b_e = BodyPose(wg_ctx[23u], wg_ctx[24u], wg_ctx[25u], wg_ctx[19u]);
        record_empty_bnb_cache(a, pose_a_e, b, pose_b_e, cache_slot, lb_cert, wg_ctx[3u].w);` : `        record_empty_bnb_cache(a, pose_a, b, pose_b, cache_slot, lb_cert, prune_band);`}
      }
    } else {
      let sb = atomicAdd(&pair_ws[${COUNTER_BNB_SEEDS}u], tot_p);
      if (sb + tot_p > params.counts1.z) {
        atomicOr(&pair_ws[${COUNTER_OVERFLOW}u], ${OV_BNB_SEEDS}u);
        bnb_scratch[q_idx * 2u + 0u] = vec4<f32>(0.0);
        wg_ctrl4 = vec4<u32>(0u, 0u, 0u, 0u);
      } else {
        var prev_pair_n = 0.0;
        if (cache_slot != EMPTY_U32) {
          prev_pair_n = pair_cache[cache_slot * CACHE_STRIDE + 3u].w;
        }
        let flags_meta = ${cfg.multiLaneRigid ? 'fl_u' :
          'select(0u, 1u, entry_pose_mode) | select(0u, 2u, swept_triggered)' +
          (cfg.diagonalContacts ? ' | select(0u, 4u, level_patch)' : '')};
        let packed_w = seed_range(sb, tot_p, flags_meta);
        bnb_scratch[q_idx * 2u + 0u] = bitcast<vec4<f32>>(vec4<u32>(a, b, cache_slot, packed_w));
        bnb_scratch[q_idx * 2u + 1u] = vec4<f32>(${!hasModes ? 'wg_ctx[11u].w' : 'search_tau'}, lb_cert, select(U_fin, ${!hasModes ? 'wg_ctx[12u].w' : 'swept_n_code'}, swept_triggered), prev_pair_n);
        wg_ctrl4 = vec4<u32>(tot_p, sb, 0u, 0u);
      }
    }
  }
  let out_ctrl = workgroupUniformLoad(&wg_ctrl4);
  let total_polish = out_ctrl.x;
  let seed_base = out_ctrl.y;
  if (tid < total_polish) {
    let seed_item = wg_sel_seeds[tid];
    let w_slot_plus1 = u32(seed_item.w + 0.5) & 63u;
    let packed_seed_id = (q_idx & 0x03ffffffu) | (w_slot_plus1 << 26u);
    bnb_scratch[BNB_SEED_OFF + (seed_base + tid) * 4u + 0u] = vec4<f32>(seed_item.xyz, bitcast<f32>(packed_seed_id));
  }
  }
}
`;
}

// ===========================================================================
// PASS 3b: 1-Thread-Per-Seed Mollified Tetrahedral Crease Polish
// (100% SIMD lane utilization, zero workgroup shared memory!)
// ===========================================================================

export function buildNarrowphaseBnbPolishWgsl(shapeWgsl, mapWgsl, cfg) {
  const { bnbSeedOffsetVec4 } = cfg;
  const explicitRate = cfg.hasParametricShapes;
  const touchIters = cfg.drivenBoundary ? 3 : cfg.worldHinges ? 4 : cfg.dampedElastic ? 6 : 10;

  return /* wgsl */ `
${cfg.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${WGSL_IDS}
${shapeWgsl}
${mapWgsl}
${cfg.hasFreeParam ? WGSL_FREE_PARAM_HELPERS : ''}

${wgslBindings(
  'U params, r poses_curr, r poses_prev, r body_static, r world_aabbs, s pair_ws, s pair_cache,' +
  ' s bnb_scratch',
  cfg.bodyLayout
)}

${buildNarrowSharedHelpersWgsl(cfg)}
${buildNarrowPolishHelpersWgsl(cfg, !cfg.largeScene)}

const BNB_SEED_OFF: u32 = ${bnbSeedOffsetVec4}u;

${explicitRate ? `// Displacement from the explicit part of the boundary rate,
// -dt * (df/dt + df/ds . s_dot) / |grad f|. Hold the material stencil
// fixed so the map motion already in XA/XB is counted only once. A
// backward difference close to the end of the step follows the active
// branch of a moving CSG edge, even when a branch changed mid-step.
fn boundary_shift(bi: u32, st: BodyStatic, prev: BodyPose, pose: BodyPose, p: vec3f, eps: f32) -> f32 {
  if ((st.info.w & 65536u) == 0u) { return 0.0; }
  let t = params.time + params.dt;
  let sample = eval_body_sdf_grad_pose(bi, pose, st, p, t);
  let driven = (vec4u(st.info.y >> 24u) & vec4u(1, 2, 4, 8)) != vec4u(0);
  let s0 = select(pose.s, mix(pose.s, prev.s, 0.125), driven);
  let t0 = t - 0.125 * params.dt;
  var change = 0.0;
  var g = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let v = TET_VERTS[k];
    let x = sample.X_rest + sample.Finv * q_rot_inv(pose.quat, eps * v);
    let f = eval_shape(st.info.x, x, pose.s, t);
    g += v * f;
    change += eval_shape(st.info.x, x, s0, t0) - f;
  }
  return (2.0 * change) / max(0.25, 0.75 * length(g) / eps);
}` : ''}

@compute @workgroup_size(64)
fn narrow_bnb_polish(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let s_idx = flat_id(wg, lid);
  let n_seeds = atomicLoad(&pair_ws[${COUNTER_BNB_SEEDS}u]);
  // An allocation that straddled capacity did not initialize its tail.
  // The replay pass will retry the step with more room.
  if (s_idx >= n_seeds || n_seeds > params.counts1.z) { return; }
  void_unused(world_aabbs[0].x);

  let s_off = BNB_SEED_OFF + s_idx * 4u;
  let seed_in = bnb_scratch[s_off + 0u];
  let best_seed = seed_in.xyz;
  let packed_id = bitcast<u32>(seed_in.w);
  let q_idx = packed_id & 0x03ffffffu;
  let w_slot_plus1 = packed_id >> 26u;
  let from_bnb = w_slot_plus1 == 0u;

  let m0 = bitcast<vec4<u32>>(bnb_scratch[q_idx * 2u + 0u]);
  let m1 = bnb_scratch[q_idx * 2u + 1u];
  let a = m0.x;
  let b = m0.y;
  let cache_slot = m0.z;
  let entry_pose_mode = (seed_flags(m0.w) & 1u) != 0u;
  let swept_triggered = (seed_flags(m0.w) & 2u) != 0u;
  let search_tau = m1.x;
  let swept_n_ba = oct_unpack_f32(m1.z);
  let prev_pair_n_p3 = m1.w;

${pairPosesWgsl(cfg, true)}
  let st_a = body_props(a);
  let st_b = body_props(b);

  var pose_a = pose_a1;
  var pose_b = pose_b1;
  if (swept_triggered || entry_pose_mode) {
    pose_a = interp_pose(pose_a0, pose_a1, search_tau);
    pose_b = interp_pose(pose_b0, pose_b1, search_tau);
  }
  let t_eval = params.time + search_tau * params.dt;

  let s_pair = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
  let eps_s = clamp(0.008 * s_pair, 4e-7, 0.15 * s_pair);
  let keep_band = compute_spec_band(pose_a1, pose_a0, st_a, pose_b1, pose_b0, st_b, s_pair);

  let m_a = (st_a.info.y >> 8u) & 0xffu;
  let m_b = (st_b.info.y >> 8u) & 0xffu;
  let param_p3 = (((st_a.info.w >> 16u) & 1u) != 0u) || (((st_b.info.w >> 16u) & 1u) != 0u);
  let driven_p3 = (((st_a.info.y | st_b.info.y) >> 24u) & 0xffu) != 0u || ((st_a.info.w | st_b.info.w) & 0xffffu) != 0u;
  let large_scn_p3 = COARSE_SEARCH;
  let carried_mode_p3 = select(1u, 0u, large_scn_p3 || (m_a + m_b) > 0u || param_p3 || driven_p3);

  let is_air_seed = !swept_triggered && (m1.z > select(max(0.12 * s_pair, 1.5 * keep_band), 0.30 * s_pair, large_scn_p3));
  let touch_iters = ${cfg.multiLaneRigid ? 'select(4u, 3u, params.counts0.y > 32768u)' : `select(${touchIters}u, 5u, large_scn_p3)`};
  let air_iters = select(4u, 2u, large_scn_p3);
  let bnb_iters = select(touch_iters, air_iters, is_air_seed);
${cfg.multiLaneRigid ? `  // A moving pair can roll off a crease between full searches. When
  // both endpoints move, let the old seed follow the new local minimum
  // with the same tangent steps as a fresh seed. This runs only on the
  // full search, leaving the cheap material-witness pass unchanged.
  let mobile_seed = params.counts0.y <= 32768u && min(pose_a1.delta.w, pose_b1.delta.w) > 0.0;
  let car_iters = select(1u, 4u, mobile_seed);`
  : '  let car_iters = select(select(3u, 2u, is_air_seed), 1u, large_scn_p3);'}
  let swept_patch = ${cfg.multiLaneRigid ? 'swept_triggered && (is_thin_geom(st_a) || is_thin_geom(st_b))' : 'false'};
  // Two independent driven modes can move a support patch tangentially
  // even while its body origin is stationary. Balance along the old
  // normal alone would let the witness trail the moving low point.
  // Give it the same tangent search and stencil as a fresh seed.
  let moving_material = ${cfg.hasModes ? `((pose_a1.delta.w > 0. && countOneBits(st_a.info.y >> 24u) >= 2u) ||
                           (pose_b1.delta.w > 0. && countOneBits(st_b.info.y >> 24u) >= 2u))` : 'false'};
  let pol_iters = select(select(car_iters, bnb_iters, from_bnb), 10u, moving_material || swept_patch);
${cfg.hasFreeParam ? `  // A carried witness of a body with free shape coordinates follows the surface with the curvature-filtered Newton step
  // (mode 1). In mode 0 it never moves sideways and the search may not seed a new point next to it, so a sliding rounded
  // feature leaves its witness behind and sinks into the other body by lag^2 / (2 r).
` : ''}  let p_mode = select(${cfg.hasFreeParam ? 'select(carried_mode_p3, 1u, !large_scn_p3 && !driven_p3 && (((st_a.info.w | st_b.info.w) >> 19u) & 0xfu) != 0u)' : 'carried_mode_p3'}, 2u, moving_material || from_bnb${cfg.multiLaneRigid ? ' || mobile_seed' : ''});
  let step_disp_p3 = select(
    0.0,
    length((pose_a1.delta.xyz - pose_a0.delta.xyz) - (pose_b1.delta.xyz - pose_b0.delta.xyz))
      + length(q_diff_world(pose_a1.quat, pose_a0.quat)) * st_a.bbox_c_r.w
      + length(q_diff_world(pose_b1.quat, pose_b0.quat)) * st_b.bbox_c_r.w,
    entry_pose_mode
  );
  let max_gap_keep_p3 = select(keep_band + step_disp_p3 + 0.05 * s_pair, max(keep_band, 0.35 * s_pair) + 0.05 * s_pair, swept_triggered);

  // A swept impulse acts once, so a stencil-sized tangential bias in
  // the lever arm can leave persistent spin. Keep the original support
  // scale on thin shells. The rigid batch already spends ten iterations
  // refining swept impacts and can use the fine stencil throughout.
  let fine_impact = swept_triggered && !is_thin_geom(st_a) && !is_thin_geom(st_b);
${cfg.multiLaneRigid ? `  let entry_eps = select(eps_s, max(4e-7, eps_s / 16.0), fine_impact);
  var pol_raw = polish_witness_pair(a, pose_a, st_a, b, pose_b, st_b, best_seed, s_pair, entry_eps, pol_iters, p_mode, swept_patch, swept_triggered, t_eval, max_gap_keep_p3);
` : `  // Keep the same stencil throughout the general search and the
  // carried search. Refine at the actual contact, after locating the
  // minimum on the smoothed field. Preserve a valid crease witness if
  // the smaller stencil loses one of the two faces.
  var pol_raw = polish_witness_pair(a, pose_a, st_a, b, pose_b, st_b, best_seed, s_pair, eps_s, pol_iters, p_mode, swept_patch, swept_triggered, t_eval, max_gap_keep_p3);
  if (fine_impact && pol_raw.valid) {
    let fine = polish_witness_pair(a, pose_a, st_a, b, pose_b, st_b, pol_raw.p_world, s_pair,
      max(4e-7, eps_s / 16.0), 4u, p_mode, swept_patch, swept_triggered, t_eval, max_gap_keep_p3);
    if (fine.valid && dot(fine.n_ba, swept_n_ba) >= 0.0) { pol_raw = fine; }
  }
`}
  if (!from_bnb && !swept_triggered && cache_slot != EMPTY_U32) {
    let w_slot_g = w_slot_plus1 - 1u;
    let header = cache_slot * CACHE_STRIDE;
    let wb_g = witness_start(header, bitcast<u32>(pair_cache[header].w)) + w_slot_g * WITNESS_STRIDE;
    pol_raw = apply_prev_normal_guard(pose_a, pose_a0, st_a, pose_b, pose_b0, st_b, pair_cache[wb_g + 0u].xyz, pair_cache[wb_g + 1u].xyz, pair_cache[wb_g + WITNESS_STRIDE - 1u].w, s_pair, pol_raw);
  }
  let pol = stabilize_thin_plate_pair(pose_a, pose_a0, st_a, pose_b, pose_b0, st_b, prev_pair_n_p3, pol_raw);

  let is_carried_f = select(1.0, 0.0, from_bnb);
  if (entry_pose_mode) {
    if (pol.valid) {
      let mode_a_e = st_a.info.y & 0xffu;
      let mode_b_e = st_b.info.y & 0xffu;
      let XA_e = pol.XA;
      let XB_e = pol.XB;
      let xa_0_e = body_world_pos(pose_a0) + q_rot(pose_a0.quat, map_phi(mode_a_e, XA_e, pose_a0.s));
      let xb_0_e = body_world_pos(pose_b0) + q_rot(pose_b0.quat, map_phi(mode_b_e, XB_e, pose_b0.s));
      let xa_1 = body_world_pos(pose_a1) + q_rot(pose_a1.quat, map_phi(mode_a_e, XA_e, pose_a1.s));
      let xb_1 = body_world_pos(pose_b1) + q_rot(pose_b1.quat, map_phi(mode_b_e, XB_e, pose_b1.s));
      let gap_pred = dot(pol.n_ba, xa_1 - xb_1);
      let gap_begin = ${cfg.multiLaneRigid ? 'dot(pol.n_ba, xa_0_e - xb_0_e)' : 'pol.gap'};
      let d_move_e = (xa_1 - xb_1) - (xa_0_e - xb_0_e);
      let slip_t_e = length(d_move_e - dot(d_move_e, pol.n_ba) * pol.n_ba);
      var spec_raise = 0.0;
      // SPEC corner-skim guard + universal separation & quarter-step pore/wall guard (sdf-contact kernels.js:1624,1817):
      if (gap_begin > 0.0 && slip_t_e >= 0.20 * s_pair && gap_pred < min(gap_begin, 0.002 * s_pair)) {
        let mid_1 = 0.5 * (xa_1 + xb_1);
        let t1_e = params.time + params.dt;
        var v_1 = eval_tet_step(a, pose_a1, st_a, mid_1, eps_s, t1_e).d_bar
                + eval_tet_step(b, pose_b1, st_b, mid_1, eps_s, t1_e).d_bar;
        if (m_a == 0u && m_b == 0u) {
          let db_xa1 = eval_shape(st_b.info.x, q_rot_inv(pose_b1.quat, xa_1 - body_world_pos(pose_b1)), pose_b1.s, t1_e) / max(st_b.lame_vol.w, 1.0);
          let da_xb1 = eval_shape(st_a.info.x, q_rot_inv(pose_a1.quat, xb_1 - body_world_pos(pose_a1)), pose_a1.s, t1_e) / max(st_a.lame_vol.w, 1.0);
          v_1 = min(v_1, min(db_xa1, da_xb1));
        }
        if (v_1 > gap_pred + 0.015 * s_pair) {
          for (var qk = 1u; qk <= 3u; qk = qk + 1u) {
            let s_q = 0.25 * f32(qk);
            let pa_q = interp_pose(pose_a0, pose_a1, s_q);
            let pb_q = interp_pose(pose_b0, pose_b1, s_q);
            let t_q = params.time + s_q * params.dt;
            let xa_q = body_world_pos(pa_q) + q_rot(pa_q.quat, map_phi(mode_a_e, XA_e, pa_q.s));
            let xb_q = body_world_pos(pb_q) + q_rot(pb_q.quat, map_phi(mode_b_e, XB_e, pb_q.s));
            let mid_q = 0.5 * (xa_q + xb_q);
            let v_q = eval_tet_step(a, pa_q, st_a, mid_q, eps_s, t_q).d_bar
                    + eval_tet_step(b, pb_q, st_b, mid_q, eps_s, t_q).d_bar;
            if (v_q <= 0.0) {
              v_1 = -1e30;
              break;
            }
            v_1 = min(v_1, v_q);
          }
        }
        spec_raise = max(0.0, v_1 - gap_pred);
      }
      let gap_eff = gap_pred + spec_raise;
      if ((gap_begin <= keep_band || gap_eff <= keep_band) && gap_eff <= keep_band + 0.015 * s_pair) {
        bnb_scratch[s_off + 0u] = vec4<f32>(0.5 * (xa_1 + xb_1), gap_eff);
        bnb_scratch[s_off + 1u] = vec4<f32>(pol.n_ba, gap_begin);
        bnb_scratch[s_off + 2u] = vec4<f32>(XA_e, is_carried_f);
        bnb_scratch[s_off + 3u] = vec4<f32>(XB_e, spec_raise);
        return;
      }
    }
    bnb_scratch[s_off + 0u] = vec4<f32>(0.0, 0.0, 0.0, 1e10);
    bnb_scratch[s_off + 1u] = vec4<f32>(0.0, 0.0, 0.0, pol.gap);
    return;
  }

  let max_keep = select(keep_band, max(keep_band, 0.35 * s_pair), swept_triggered);
  var swept_ok = !swept_triggered || dot(pol.n_ba, swept_n_ba) >= 0.0;
${cfg.multiLaneRigid ? `  // A tumbling solid can have a second closing face away from
  // the first impact plane. A thin shell must keep its entry side.
  if (!swept_ok && !swept_patch) {
    let rel = (pose_a1.delta.xyz - pose_a0.delta.xyz) - (pose_b1.delta.xyz - pose_b0.delta.xyz);
    let du = rel + q_rot(pose_a1.quat, pol.XA) - q_rot(pose_a0.quat, pol.XA)
                 - q_rot(pose_b1.quat, pol.XB) + q_rot(pose_b0.quat, pol.XB);
    swept_ok = dot(pol.n_ba, du) < -0.001 * s_pair;
  }` : ''}

  if (pol.valid && swept_ok && pol.gap <= max_keep) {
    // The accepted-overlap seed is the solver row's own value at the start pose: the emit adds the start-pose witness
    // separation; a body with free shape coordinates adds the row's field shift from its reference coordinates back to
    // the start-of-step ones (the same free_param_row the solve uses), which only this pass can evaluate.
    var g_start_fp = 0.0;
${explicitRate ? `    if (!swept_triggered && param_p3) {
      g_start_fp = boundary_shift(a, st_a, pose_a0, pose_a1, pol.p_world, eps_s)
                 + boundary_shift(b, st_b, pose_b0, pose_b1, pol.p_world, eps_s);
    }` : ''}
${cfg.hasFreeParam ? `    if (!swept_triggered && (((st_a.info.w | st_b.info.w) >> 19u) & 0xfu) != 0u) {
      let t_fp = params.time + params.dt;
      g_start_fp += free_param_row(st_a, pose_a0.s, free_param_s_ref(st_a, pose_a1.s, pose_a0.s), pol.XA, t_fp, false).shift
                 + free_param_row(st_b, pose_b0.s, free_param_s_ref(st_b, pose_b1.s, pose_b0.s), pol.XB, t_fp, false).shift;
    }` : ''}
${cfg.multiLaneRigid ? `    // All points at first impact can be almost tangent. Rank the
    // incoming patch by predicted compression so the face that would
    // move furthest through its partner survives manifold reduction.
    // Thin geometry keeps the common entry plane. Store its actual
    // gap separately for the turning-plane calculation below.
    var priority = pol.gap;
    if (swept_triggered && !is_thin_geom(st_a) && !is_thin_geom(st_b)) {
      let d1 = body_rel_pos(pose_a1, pose_b1) + q_rot(pose_a1.quat, pol.XA) - q_rot(pose_b1.quat, pol.XB);
      priority = min(pol.gap, dot(pol.n_ba, d1));
    }` : ''}
    bnb_scratch[s_off + 0u] = vec4<f32>(pol.p_world, ${cfg.multiLaneRigid ? 'priority' : 'pol.gap'});
    bnb_scratch[s_off + 1u] = vec4<f32>(pol.n_ba, g_start_fp);
    bnb_scratch[s_off + 2u] = vec4<f32>(pol.XA, is_carried_f);
    bnb_scratch[s_off + 3u] = vec4<f32>(pol.XB, pol.gap);
  } else {
    bnb_scratch[s_off + 0u] = vec4<f32>(0.0, 0.0, 0.0, 1e10);
    bnb_scratch[s_off + 1u] = vec4<f32>(0.0, 0.0, 0.0, pol.gap);
  }
}
`;
}

// ===========================================================================
// PASS 3c: Zero-SDF Manifold Selection, Handover & Emit
// ===========================================================================

// In a rigid batch one lane visits the new patch in selection order.
// Splitting a witness must never copy its full force to multiple rows.
// Measure distance in both material frames and reject a change of face.
export const WGSL_RIGID_MATCH = /* wgsl */ `
fn take_rigid_witness(start: u32, count: u32, xa: vec3f, xb: vec3f, n: vec3f,
                      radius2: f32, claimed: ptr<function, u32>) -> u32 {
  var best = K_MAX;
  var best_d2 = radius2;
  for (var w = 0u; w < count; w++) {
    if ((*claimed & (1u << w)) != 0u) { continue; }
    let wb = start + w * WITNESS_STRIDE;
    let old_n = oct_unpack_f32(pair_cache[wb + WITNESS_STRIDE - 1u].w);
    if (dot(old_n, n) <= 0.8) { continue; }
    let da = xa - pair_cache[wb].xyz;
    let db = xb - pair_cache[wb + 1u].xyz;
    let d2 = max(dot(da, da), dot(db, db));
    if (d2 < best_d2) {
      best_d2 = d2;
      best = w;
    }
  }
  if (best < K_MAX) { *claimed |= 1u << best; }
  return best;
}
`;

export function buildNarrowphaseBnbEmitWgsl(mapWgsl, cfg) {
  const { bnbSeedOffsetVec4 } = cfg;
  const EL = cfg.emitLanes ?? 1;
  const width = cfg.emitWidth ?? 1;
  // reductions over the lanes of one pair (adjacent, a power of two, inside one subgroup)
  const grp = (body) => (EL > 1 ? `
  for (var m = 1u; m < pl; m = m << 1u) {${body}
  }` : '');

  return /* wgsl */ `${EL > 1 ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : ''}
${cfg.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${WGSL_IDS}
${mapWgsl}

${wgslBindings(`U params, r poses_curr, r poses_prev, r body_static, s pair_ws, s pair_cache,
  s contacts_hot: array<${cfg.multiLaneRigid ? 'vec4<u32>' : 'vec4<f32>'}>, s contacts_cold, r bnb_scratch`, cfg.bodyLayout)}

${buildNarrowSharedHelpersWgsl(cfg)}
${buildNarrowEmitHelpersWgsl(cfg)}

const BNB_SEED_OFF: u32 = ${bnbSeedOffsetVec4}u;
${cfg.multiLaneRigid ? WGSL_RIGID_MATCH : ''}
fn get_sel4(pk: u32, m: u32) -> u32 { return (pk >> (m * 4u)) & 0xfu; }
fn set_sel4(pk: u32, m: u32, val: u32) -> u32 {
  let sh = m * 4u;
  return (pk & ~(0xfu << sh)) | ((val & 0xfu) << sh);
}

// Share a pair's seeds and selected contacts over adjacent lanes. Picks
// use the serial loop's tie order, so contacts land in the same slots.
@compute @workgroup_size(64)
fn narrow_bnb_emit(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>${EL > 1 ? ', @builtin(subgroup_invocation_id) sid: u32' : ''}) {
  let tid = flat_id(wg, lid);
  let n_bnb = min(atomicLoad(&pair_ws[${COUNTER_BNB_PAIRS}u]), params.caps0.y);
  var pl = ${width}u;${EL > width ? `
  while (pl < ${EL}u && n_bnb * pl * 2u <= ${cfg.laneWidth}u) { pl = pl * 2u; }` : ''}
  let q_idx = tid / pl;
  let lane = tid % pl;
  if (q_idx >= n_bnb) { return; }

${cfg.multiLaneRigid ? `  let manifold = atomicLoad(&pair_ws[${COUNTER_POLISH_PAIRS}u]) + q_idx;
  if (lane == 0u) { atomicStore(&pair_ws[${PAIR_WS_HEADER_U32}u + manifold], 0u); }` : ''}
  let m0 = bitcast<vec4<u32>>(bnb_scratch[q_idx * 2u + 0u]);
  if (m0.w == 0u || atomicLoad(&pair_ws[${COUNTER_BNB_SEEDS}u]) > params.counts1.z) { return; }

  let a = m0.x;
  let b = m0.y;
  let cache_slot = m0.z;
  let seed_base = seed_first(m0.w);
  let total_polish = seed_count(m0.w);
  let entry_pose_mode = (seed_flags(m0.w) & 1u) != 0u;
  let swept_triggered = (seed_flags(m0.w) & 2u) != 0u;
  let valid_cert = !swept_triggered;

  let sb_base = BNB_SEED_OFF + seed_base * 4u;
  var valid_mask = 0u;
  var car_mask = 0u;
  for (var i = lane; i < total_polish; i = i + pl) {
    let cp_i = bnb_scratch[sb_base + i * 4u + 0u];
    if (cp_i.w < 1e8) {
      valid_mask = valid_mask | (1u << i);
      if (bnb_scratch[sb_base + i * 4u + 2u].w > 0.5) {
        car_mask = car_mask | (1u << i);
      }
    }
  }${grp(`
    valid_mask = valid_mask | subgroupShuffleXor(valid_mask, m);
    car_mask = car_mask | subgroupShuffleXor(car_mask, m);`)}
  if (valid_mask == 0u && cache_slot == EMPTY_U32) {
    void_unused(poses_curr[0].home.x + poses_prev[0].home.x + body_props(0).bbox_c_r.x);
    return;
  }

  let m1 = bnb_scratch[q_idx * 2u + 1u];
  let search_tau = m1.x;
  let lb_cert = m1.y;

${pairPosesWgsl(cfg, true)}
  let st_a = body_props(a);
  let st_b = body_props(b);

  let s_pair = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
  let keep_band = compute_spec_band(pose_a1, pose_a0, st_a, pose_b1, pose_b0, st_b, s_pair);

  if (valid_mask == 0u) {
    if (lane != 0u) { return; }
    let c_base_e = cache_slot * CACHE_STRIDE;
    let fl_pose_e = select(0u, 0x40000000u, !swept_triggered);
    let stamp_flag_e = fl_pose_e | select(params.counts1.y & 0x3fffffffu, 0x80000000u | (params.counts1.y & 0x3fffffffu), valid_cert);
    pair_cache[c_base_e + 0u] = bitcast<vec4<f32>>(vec4<u32>(a, b, 0u, stamp_flag_e));
    var cert_pa_e = pose_a1;
    var cert_pb_e = pose_b1;
    if (entry_pose_mode) {
      cert_pa_e = ${cfg.multiLaneRigid ? 'interp_pose(pose_a0, pose_a1, search_tau)' : 'pose_a0'};
      cert_pb_e = ${cfg.multiLaneRigid ? 'interp_pose(pose_b0, pose_b1, search_tau)' : 'pose_b0'};
    }
    let cur_rel_p_e = q_rot_inv(cert_pa_e.quat, body_rel_pos(cert_pb_e, cert_pa_e));
    let cur_rel_q_e = q_mul(q_conj(cert_pa_e.quat), cert_pb_e.quat);
    let cur_s_sig_e = dot(cert_pa_e.s, vec4<f32>(1.0, 1.37, 1.79, 2.23)) + dot(cert_pb_e.s, vec4<f32>(2.69, 3.13, 3.59, 4.09));
    pair_cache[c_base_e + 1u] = vec4<f32>(cur_rel_p_e, ${cfg.diagonalContacts ? 'cert_pa_e.s.x' : 'cur_s_sig_e'});
    pair_cache[c_base_e + 2u] = cur_rel_q_e;
    pair_cache[c_base_e + 3u] = vec4<f32>(lb_cert, select(1e30, m1.z, !swept_triggered), ${cfg.diagonalContacts ? 'cert_pb_e.s.x' : 'keep_band'}, pair_cache[c_base_e + 3u].w);
    return;
  }

  let mode_a = st_a.info.y & 0xffu;
  let m_a = (st_a.info.y >> 8u) & 0xffu;
  let mode_b = st_b.info.y & 0xffu;
  let m_b = (st_b.info.y >> 8u) & 0xffu;
  let param_p3 = (((st_a.info.w >> 16u) & 1u) != 0u) || (((st_b.info.w >> 16u) & 1u) != 0u);
  let driven_p3 = (((st_a.info.y | st_b.info.y) >> 24u) & 0xffu) != 0u || ((st_a.info.w | st_b.info.w) & 0xffffu) != 0u;
  let eps_s = clamp(0.008 * s_pair, 4e-7, 0.15 * s_pair);
  let L_span = max(s_pair, min(st_a.bbox_c_r.w, st_b.bbox_c_r.w));
  let span_p3 = 2.0 * min(max(st_a.bbox_h_feat.x, max(st_a.bbox_h_feat.y, st_a.bbox_h_feat.z)), max(st_b.bbox_h_feat.x, max(st_b.bbox_h_feat.y, st_b.bbox_h_feat.z)));

  let world_pin_p3 = (((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u;
  ${cfg.drivenBoundary ? `// Distinct supports can be closer together than 1/16 of the
  // radius. A prescribed boundary can sweep through that whole
  // region, so keep the position and pressure matches local too.
  let support_span = select(L_span, min(L_span, 4.0 * s_pair), param_p3 || driven_p3);` :
    'let support_span = L_span;'}
  let basin_ref_p3 = ${cfg.multiLaneRigid ? 'L_span' : 'select(support_span, min(L_span, 4.0 * s_pair), world_pin_p3 && (m_a + m_b == 0u) && length(params.gravity.xyz) < 1e-4)'};
  let basin_r2 = (0.0625 * basin_ref_p3) * (0.0625 * basin_ref_p3);
  let use_car_bias = ${cfg.multiLaneRigid ? 'true' : '!param_p3 && !driven_p3'};
  let noise_tol = select(0.0, 1e-3 * s_pair, use_car_bias);
  ${cfg.multiLaneRigid ? `// A carried midpoint drifts across a fixed surface during slip.
  // On a level patch prefer a fresh sample in the same basin before
  // that midpoint leaves the moving face and rolls onto the rim.
  let fixed_patch = entry_pose_mode && search_tau == 0. && pose_b1.delta.w == 0.;
  let carry_bias = select(noise_tol, -1e-4 * s_pair, fixed_patch);` : 'let carry_bias = noise_tol;'}
  var kill_mask = 0u;
  for (var i = lane; i < total_polish; i = i + pl) {
    if ((valid_mask & (1u << i)) == 0u) { continue; }
    let i_off = sb_base + i * 4u;
    let my_cp = bnb_scratch[i_off + 0u];
    let my_cn = bnb_scratch[i_off + 1u].xyz;
    let i_car = use_car_bias && ((car_mask & (1u << i)) != 0u);
    for (var j = 0u; j < total_polish; j = j + 1u) {
      if (j == i || (valid_mask & (1u << j)) == 0u) { continue; }
      let j_off = sb_base + j * 4u;
      let jp = bnb_scratch[j_off + 0u];
      let dp = my_cp.xyz - jp.xyz;
      if (dot(dp, dp) < basin_r2 && dot(my_cn, bnb_scratch[j_off + 1u].xyz) > 0.90) {
        let j_car = use_car_bias && ((car_mask & (1u << j)) != 0u);
        var j_wins = false;
        if (i_car && !j_car) {
          j_wins = jp.w < my_cp.w - carry_bias;
        } else if (!i_car && j_car) {
          j_wins = jp.w <= my_cp.w + carry_bias;
        } else {
          j_wins = (jp.w < my_cp.w) || (jp.w == my_cp.w && j < i);
        }
        if (j_wins) {
          kill_mask = kill_mask | (1u << i);
          break;
        }
      }
    }
  }${grp(`
    kill_mask = kill_mask | subgroupShuffleXor(kill_mask, m);`)}
  valid_mask = valid_mask & ~kill_mask;

${cfg.multiLaneRigid ? `  let both_bulky_p3 = !is_thin_geom(st_a) && !is_thin_geom(st_b) && (max(st_a.bbox_c_r.w, st_b.bbox_c_r.w) < 1.8 * min(st_a.bbox_c_r.w, st_b.bbox_c_r.w));
  let dc_ab0 = body_rel_pos(pose_a0, pose_b0);
  let dc_ab0_len = length(dc_ab0);
  if (both_bulky_p3 && !swept_triggered && dc_ab0_len > 0.45 * L_span) {
    let u_ba0 = dc_ab0 / dc_ab0_len;
    var has_sep_seed = false;
    for (var i = 0u; i < total_polish; i = i + 1u) {
      if ((valid_mask & (1u << i)) == 0u) { continue; }
      // A speculative point on an outer face cannot rule out a real
      // contact with the back of a recess. Resolve conflicting normals
      // only if the separating patch itself reaches contact.
      if (bnb_scratch[sb_base + i * 4u].w <= 0.0 &&
          dot(bnb_scratch[sb_base + i * 4u + 1u].xyz, u_ba0) > 0.45) {
        has_sep_seed = true;
        break;
      }
    }
    if (has_sep_seed) {
      for (var i = 0u; i < total_polish; i = i + 1u) {
        if ((valid_mask & (1u << i)) == 0u) { continue; }
        if (dot(bnb_scratch[sb_base + i * 4u + 1u].xyz, u_ba0) < -0.45) {
          valid_mask = valid_mask & ~(1u << i);
        }
      }
    }
  }` : ''}

  var sel_packed = 0u;
  var sel_cnt = 0u;
  var deepest_i = 64u;
  var deepest_g = 1e9;
  var eff_deep_g = 1e9;
  for (var i = lane; i < total_polish; i = i + pl) {
    if ((valid_mask & (1u << i)) == 0u) { continue; }
    let g = bnb_scratch[sb_base + i * 4u + 0u].w;
    if (g < deepest_g) {
      deepest_g = g;
      deepest_i = i;
    }
  }${grp(`
    let o_g = subgroupShuffleXor(deepest_g, m);
    let o_i = subgroupShuffleXor(deepest_i, m);
    if (o_g < deepest_g || (o_g == deepest_g && o_i < deepest_i)) {
      deepest_g = o_g;
      deepest_i = o_i;
    }`)}

  let spin_lock_pair = swept_triggered && (is_thin_geom(st_a) || is_thin_geom(st_b)) && (span_p3 <= 6.5 * s_pair)${cfg.smallRigid ? `
    // A translating patch can balance its normal impulse with several
    // witnesses. Collapsing it to a single point loses that pressure.
    // Quaternion normalization can change the last bit at zero spin.
    && (countOneBits(valid_mask) < 3u || length(pose_a0.quat - pose_a1.quat) > 1e-6 || length(pose_b0.quat - pose_b1.quat) > 1e-6)` : ''};

  if (deepest_i < 64u) {
    let static_pair_p3 = (pose_a1.delta.w == 0.0) || (pose_b1.delta.w == 0.0);
    let fast_app_p3 = (params.counts0.y > 32768u) && (static_pair_p3 || (keep_band > 0.35 * s_pair) || (deepest_g < -0.015 * s_pair));
${cfg.spreadContacts ? `    // Several near-minimizers on one ridge give almost the same
    // moment arm. Reserve room for the other side of the patch. Keep
    // close neighbours at fixed boundaries and during rapid motion,
    // where a second feature can catch a sliding or turning corner.
    let da = pose_a1.delta.xyz - pose_a0.delta.xyz;
    let db = pose_b1.delta.xyz - pose_b0.delta.xyz;
    let turn = max(length(pose_a1.quat - pose_a0.quat), length(pose_b1.quat - pose_b0.quat));
    let dense = static_pair_p3 || max(length(da), length(db)) > 0.75 * s_pair ||
        length(da - db) > 0.35 * s_pair || turn > 0.04;
    let min_sep = select(min(0.25 * L_span, 0.8 * s_pair), 0.065 * L_span, dense);` :
    `    let min_sep = ${cfg.worldHinges ? '0.2 * s_pair'
      : `select(${cfg.multiLaneRigid ? '0.065' : '0.025'}, select(0.085, 0.055, fast_app_p3), params.counts0.y > 32768u) * support_span`};`}
${cfg.multiLaneRigid && !cfg.spreadContacts ? `    // On slow internal patches reserve a lever arm across the ridge.
    // Keep the close witnesses at walls and for incipient impacts.
    let spread = params.counts1.w == 1u && !static_pair_p3 && keep_band <= 0.35 * s_pair && !swept_triggered;
    let spacing = select(min_sep, max(min_sep, min(0.25 * support_span, 0.8 * s_pair)), spread);
    let min_sep2 = spacing * spacing;` : '    let min_sep2 = min_sep * min_sep;'}
    let ha_m = st_a.bbox_h_feat.xyz;
    let hb_m = st_b.bbox_h_feat.xyz;
    let min_am = min(ha_m.x, min(ha_m.y, ha_m.z));
    let mid_am = (ha_m.x + ha_m.y + ha_m.z) - min_am - max(ha_m.x, max(ha_m.y, ha_m.z));
    let min_bm = min(hb_m.x, min(hb_m.y, hb_m.z));
    let mid_bm = (hb_m.x + hb_m.y + hb_m.z) - min_bm - max(hb_m.x, max(hb_m.y, hb_m.z));
    let unpinned_rigid_m = ((((st_a.info.w | st_b.info.w) >> 17u) & 1u) == 0u) && (((st_a.info.y | st_b.info.y) & 0xff00u) == 0u);
    let free_wheel_p3 = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
    let has_motor_p3 = (((st_a.info.w | st_b.info.w) >> 18u) & 1u) != 0u;
    let any_def_p3 = params.counts0.y > 20u && ((m_a + m_b) > 0u);
    let any_thin_plate_m = unpinned_rigid_m && !free_wheel_p3 && ((pose_a1.delta.w > 0.0 && min_am < 0.08 * mid_am) || (pose_b1.delta.w > 0.0 && min_bm < 0.08 * mid_bm));
    let active_band_cap = ${cfg.multiLaneRigid ? 'keep_band' : 'select(keep_band, max(deepest_g, 0.0) + clamp(0.025 * s_pair, 8e-5, 0.0012), deepest_g <= 0.0004 && !swept_triggered && !any_thin_plate_m && !has_motor_p3 && !any_def_p3)'};
    let d_n4 = bnb_scratch[sb_base + deepest_i * 4u + 1u];
    let n0_deep = d_n4.xyz;
${cfg.multiLaneRigid ? `    // Keep more independent supports on the ground, at high approach
    // speeds and for deep contacts. Quiet dynamic pairs can use fewer.
    let compact = params.counts0.y > 32768u && !fast_app_p3;
    // Give a starting patch the full normal budget unless both
    // endpoints are travelling together.
    let catch_up = shared_travel(pose_a0, pose_a1, pose_b0, pose_b1).x > 0.2 * s_pair;
    let support_patch = entry_pose_mode && search_tau == 0. && !catch_up;
    let max_sel = select(select(select(6u, 2u, compact), K_MAX, static_pair_p3 || support_patch), 1u, spin_lock_pair);` : `    let max_sel = select(select(K_MAX, select(4u, 6u, fast_app_p3), params.counts0.y > 32768u && !static_pair_p3), 1u, spin_lock_pair);`}

    eff_deep_g = select(deepest_g, min(deepest_g, d_n4.w), entry_pose_mode);
    if (eff_deep_g <= select(active_band_cap, max(active_band_cap, 0.35 * s_pair), swept_triggered)) {
      sel_packed = set_sel4(sel_packed, 0u, deepest_i);
      sel_cnt = 1u;
    }

    // Reconsider the full set of near-minimizers when refreshing a support patch.
    // Reserving slots in index order can gradually replace all the far
    // corners with adjacent points on a flat patch.
    let max_car_keep = ${cfg.smallRigid ? '1u' : cfg.multiLaneRigid ? 'select(min(max_sel, 3u), 1u, support_patch)'
      : cfg.diagonalContacts ? 'select(select(5u, 4u, any_thin_plate_m), 1u, (seed_flags(m0.w) & 4u) != 0u)'
      : 'select(min(max_sel, 5u), min(max_sel, 4u), any_thin_plate_m)'};
    let car_sep2 = select(min_sep2, (0.26 * L_span) * (0.26 * L_span), ${cfg.multiLaneRigid ? 'false' : 'any_thin_plate_m'});
    if (!spin_lock_pair) {
      for (var i = 0u; i < total_polish; i = i + 1u) {
        if (sel_cnt >= max_car_keep) { break; }
        if ((valid_mask & (1u << i)) == 0u || (car_mask & (1u << i)) == 0u) { continue; }
        let i_off = sb_base + i * 4u;
        let cp = bnb_scratch[i_off + 0u];
        let cn = bnb_scratch[i_off + 1u];
        let g = cp.w;
        let g_t0 = select(g, cn.w, entry_pose_mode);
        if (g_t0 > 2.0 * eps_s) { continue; }
        var is_dup = false;
        for (var m = 0u; m < sel_cnt; m = m + 1u) {
          let j = get_sel4(sel_packed, m);
          let j_off = sb_base + j * 4u;
          let dp = cp.xyz - bnb_scratch[j_off + 0u].xyz;
          if (j == i || (dot(dp, dp) < car_sep2 && dot(cn.xyz, bnb_scratch[j_off + 1u].xyz) > 0.92)) { is_dup = true; break; }
        }
        if (!is_dup) {
          sel_packed = set_sel4(sel_packed, sel_cnt, i);
          sel_cnt = sel_cnt + 1u;
        }
      }
    }

    ${cfg.multiLaneRigid ? `// A wide closing patch needs a support polygon even while its free
    // gap is positive. One speculative corner would act as a pivot.
    // Three speculative corners can leave the center on a diagonal
    // outside their triangle. Keep the fourth on a support patch.
    let wide_patch = static_pair_p3 || fast_app_p3 || support_patch;
    let air_near_cap = select(select(3u, 4u, wide_patch), 5u, catch_up);
    let air_far_cap = select(select(1u, 4u, wide_patch), 5u, catch_up);` :
    `let air_near_cap = select(min(max_sel, select(3u, 4u, fast_app_p3)), max_sel, !COARSE_SEARCH);
    let air_far_cap = select(min(max_sel, select(1u, 4u, fast_app_p3)), max_sel, !COARSE_SEARCH);`}
    for (var k = sel_cnt; k < max_sel; k = k + 1u) {
      var best_i = 64u;
      var best_score = -1e9;
      for (var i = lane; i < total_polish; i = i + pl) {
        if ((valid_mask & (1u << i)) == 0u) { continue; }
        let i_off = sb_base + i * 4u;
        let cp = bnb_scratch[i_off + 0u];
        let cn = bnb_scratch[i_off + 1u];
        let g = cp.w;
        let g_chk = select(g, min(g, cn.w), entry_pose_mode);
        if (g_chk > active_band_cap) { continue; }
        if (sel_cnt >= air_far_cap && g_chk > 0.12 * s_pair) { continue; }
        if (sel_cnt >= air_near_cap && g_chk > 0.03 * s_pair) { continue; }
        if (swept_triggered && ${cfg.multiLaneRigid ? '(is_thin_geom(st_a) || is_thin_geom(st_b)) && ' : ''}dot(cn.xyz, n0_deep) < 0.5) { continue; }
        var min_d2 = 1e10;
        var min_ndot = 1.0;
        var is_dup = false;
        for (var m = 0u; m < sel_cnt; m = m + 1u) {
          let j = get_sel4(sel_packed, m);
          if (i == j) { is_dup = true; break; }
          let j_off = sb_base + j * 4u;
          let dp = cp.xyz - bnb_scratch[j_off + 0u].xyz;
          let d2 = dot(dp, dp);
          let nd = dot(cn.xyz, bnb_scratch[j_off + 1u].xyz);
          if (d2 < min_sep2 && nd > 0.92) { is_dup = true; break; }
          min_d2 = min(min_d2, d2);
          min_ndot = min(min_ndot, nd);
        }
        if (is_dup) { continue; }
        let touch_prio = select(0.0, ${cfg.multiLaneRigid ? '4.0, g <= select(2.0 * eps_s, 1e-5 * s_pair, support_patch)' : 'select(4.0, 0.35, any_thin_plate_m), g <= 2.0 * eps_s'});
        let dist_bonus = sqrt(min_d2) / max(L_span, 1e-6);
        let norm_bonus = 0.5 * (1.0 - min_ndot);
        // A feature can remain buried while the most widely spaced
        // points are all clear. In the short rigid solve a penetration
        // of one tenth of the feature size should compete with moving
        // a witness by 0.3 radii along the patch.
        let depth_bonus = -${cfg.multiLaneRigid ? '3.0' : '0.5'} * g / max(s_pair, 1e-6);
        ${cfg.multiLaneRigid ? `// The first four support probes sample the diagonal rays.
        // Prefer their long moment arms when they reach the surface.
        let corner = support_patch && fixed_patch && i < 4u && g <= 1e-5 * s_pair;
        let score = touch_prio + dist_bonus + 0.6 * norm_bonus + depth_bonus + select(0., 0.4, corner);` :
          'let score = touch_prio + dist_bonus + 0.6 * norm_bonus + depth_bonus;'}
        if (score > best_score) {
          best_score = score;
          best_i = i;
        }
      }${grp(`
        let o_s = subgroupShuffleXor(best_score, m);
        let o_i = subgroupShuffleXor(best_i, m);
        if (o_s > best_score || (o_s == best_score && o_i < best_i)) {
          best_score = o_s;
          best_i = o_i;
        }`)}
      if (best_i >= 64u) { break; }
      sel_packed = set_sel4(sel_packed, sel_cnt, best_i);
      sel_cnt = sel_cnt + 1u;
    }

    if (!spin_lock_pair && ${cfg.multiLaneRigid ? 'true' : '!any_thin_plate_m'} && sel_cnt == max_sel) {
      for (var i = 0u; i < total_polish; i = i + 1u) {
        if ((valid_mask & (1u << i)) == 0u) { continue; }
        let i_off = sb_base + i * 4u;
        let cp = bnb_scratch[i_off + 0u];
        let g = cp.w;
        if (g > active_band_cap) { continue; }
        let ni = bnb_scratch[i_off + 1u].xyz;
        var is_dup = false;
        var sh_m = 0u;
        var sh_g = bnb_scratch[sb_base + get_sel4(sel_packed, 0u) * 4u + 0u].w;
        for (var m = 0u; m < sel_cnt; m = m + 1u) {
          let j = get_sel4(sel_packed, m);
          if (i == j) { is_dup = true; break; }
          let j_off = sb_base + j * 4u;
          let jp = bnb_scratch[j_off + 0u];
          let dp = cp.xyz - jp.xyz;
          if (dot(dp, dp) < min_sep2 && dot(ni, bnb_scratch[j_off + 1u].xyz) > 0.92) { is_dup = true; break; }
          if (jp.w > sh_g) {
            sh_g = jp.w;
            sh_m = m;
          }
        }
        if (!is_dup && g < sh_g - noise_tol) {
${cfg.smallRigid ? `          // A point on another side of a recess can be the only row
          // resisting a twist between bodies. Preserve that
          // direction when the gap improvement is below the stencil
          // radius. The deepest row is already in the first slot.
          let selected = get_sel4(sel_packed, sh_m);
          let prior_n = bnb_scratch[sb_base + selected * 4u + 1u].xyz;
          if (sh_g - g < eps_s && dot(prior_n, ni) < 0.) { continue; }
` : ''}          sel_packed = set_sel4(sel_packed, sh_m, i);
        }
      }
    }
  }

  var old_cnt = 0u;
  var old_start = 0u;
  let c_base = cache_slot * CACHE_STRIDE;
  if (cache_slot != EMPTY_U32) {
    let hdr = bitcast<vec4<u32>>(pair_cache[c_base]);
    old_cnt = min(hdr.z, K_MAX);
    old_start = witness_start(c_base, hdr.w);
  }

  let match_r2 = (0.20 * support_span) * (0.20 * support_span);
  let stick_rad_p3 = select(${cfg.multiLaneRigid ? '0.08' : '0.22'} * s_pair, 0.015 * s_pair, driven_p3);
  var min_emitted_g = 1e30;

  var ref_pa = pose_a0;
  var ref_pb = pose_b0;
  if (swept_triggered) {
    ref_pa = interp_pose(pose_a0, pose_a1, search_tau);
    ref_pb = interp_pose(pose_b0, pose_b1, search_tau);
  }

  var base_c_p3 = 0u;
  if (pl == 1u) {
    if (sel_cnt > 0u) {
      base_c_p3 = atomicAdd(&pair_ws[${COUNTER_CONTACTS}u], sel_cnt);
    }
  }${EL > 1 ? ` else {
    // one atomicAdd for the subgroup's pairs, split in pair order as per-pair adds in lane order are
    let lead_n = select(0u, sel_cnt, lane == 0u);
    let pre = subgroupExclusiveAdd(lead_n);
    let tot = subgroupAdd(lead_n);
    var b0 = 0u;
    if (subgroupElect() && tot > 0u) { b0 = atomicAdd(&pair_ws[${COUNTER_CONTACTS}u], tot); }
    base_c_p3 = subgroupBroadcastFirst(b0) + subgroupShuffle(pre, sid - lane);
  }` : ''}
${cfg.multiLaneRigid ? `  if (lane == 0u && sel_cnt > 0u) {
    write_manifold(manifold, base_c_p3, sel_cnt, pose_a1.delta.w, pose_b1.delta.w);
  }
  var claimed = 0u;` : ''}
  for (var m = lane; m < sel_cnt; m = m + pl) {
    let ci = get_sel4(sel_packed, m);
    let c_off = sb_base + ci * 4u;
    let cp = bnb_scratch[c_off + 0u];
    let cn = bnb_scratch[c_off + 1u];
    let cxa = bnb_scratch[c_off + 2u];
    let cxb = bnb_scratch[c_off + 3u];
    let XA = cxa.xyz;
    let XB = cxb.xyz;
    let spec_raise_p3 = select(0.0, cxb.w, entry_pose_mode);
    var n_ba = cn.xyz;
    var p_w = cp.xyz;
    var gap_now = cp.w - spec_raise_p3;
    var flags = 0u;

    if (swept_triggered) {
      let qa_s = select(pose_a1.quat, pose_a0.quat, spin_lock_pair);
      let qb_s = select(pose_b1.quat, pose_b0.quat, spin_lock_pair);
      let xa_1 = body_world_pos(pose_a1) + q_rot(qa_s, map_phi(mode_a, XA, pose_a1.s));
      let xb_1 = body_world_pos(pose_b1) + q_rot(qb_s, map_phi(mode_b, XB, pose_b1.s));
      gap_now = dot(n_ba, xa_1 - xb_1);
      // A large tangential sweep separates the two predicted material
      // points. Minimize the inverse-inertia-weighted lever-arm error at
      // one shared witness. Against fixed geometry this is the moving
      // body's own point, independent of endpoint ordering.
      let wa = pose_a1.delta.w / max(1e-12, st_a.bbox_c_r.w * st_a.bbox_c_r.w);
      let wb = pose_b1.delta.w / max(1e-12, st_b.bbox_c_r.w * st_b.bbox_c_r.w);
${cfg.multiLaneRigid ? `      // The impulse acts at entry. Carry its arm with the predicted
      // COM, without rotating through the remainder of the free step.
      // Using the end orientation here amplifies small spin errors
      // on a second hit against the same plane.
      let ca = st_a.com_mass.xyz;
      let cb = st_b.com_mass.xyz;
      let xa_hit = body_world_pos(pose_a1) + q_rot(pose_a1.quat, ca) + q_rot(ref_pa.quat, XA - ca);
      let xb_hit = body_world_pos(pose_b1) + q_rot(pose_b1.quat, cb) + q_rot(ref_pb.quat, XB - cb);
      p_w = mix(xb_hit, xa_hit, wa / max(wa + wb, 1e-20));` :
      '      p_w = mix(xb_1, xa_1, wa / max(wa + wb, 1e-20));'}
      flags = 1u | select(0u, 8u, spin_lock_pair);

      // A rapidly rotating witness can leave its entry plane again
      // before the step ends. Linearize the remaining arc at impact
      // and carry the plane with the dominant rotation. Estimate the
      // fraction of the turn left after a normal impulse from the
      // translational share of the contact's inverse effective mass.
      let ta = q_diff_world(pose_a1.quat, ref_pa.quat);
      let tb = q_diff_world(pose_b1.quat, ref_pb.quat);
      let ra = cp.xyz - body_world_pos(ref_pa);
      let rb = cp.xyz - body_world_pos(ref_pb);
      let da = pose_a1.delta.xyz - ref_pa.delta.xyz;
      let db = pose_b1.delta.xyz - ref_pb.delta.xyz;
      let turn_a = dot(n_ba, cross(ta, ra));
      let turn_b = dot(n_ba, cross(tb, rb));
      let closing = turn_a - turn_b;
      if (m_a + m_b == 0u && max(length(ta), length(tb)) > 0.1 &&
          closing < -0.35 * length(da - db) && dot(n_ba, da - db) + closing < 0.0) {
        let spin = select(tb, ta, abs(turn_a) >= abs(turn_b));
        let t = build_tangent_basis(n_ba);
        let den = compute_effective_inv_mass_3(ref_pa, st_a, ref_pb, st_b, cp.xyz, n_ba, t, cross(n_ba, t)).x;
        let fraction = clamp((pose_a1.delta.w + pose_b1.delta.w) / den, 0.0, 1.0);
        let turn = q_from_rotvec(spin * (0.85 * fraction));
        let weight = wa / max(wa + wb, 1e-20);
        let r = select(rb, ra, wa >= wb);
        let pad = abs(dot(r, n_ba)) * (1.0 - cos(length(spin) * fraction));
        p_w = cp.xyz + mix(db, da, weight) + mix(q_rot(turn, rb) - rb, q_rot(turn, ra) - ra, weight);
        n_ba = q_rot(turn, n_ba);
        gap_now = cxb.w + dot(n_ba, da - db) + closing - min(pad, -0.3 * closing);
        flags = 1u | TURNING_PLANE;
      }
    }
${cfg.multiLaneRigid ? `    let best_old = take_rigid_witness(old_start, old_cnt, XA, XB, n_ba, match_r2, &claimed);` :
  `    var best_old = K_MAX;
    var best_d2 = match_r2;
    for (var w = 0u; w < old_cnt; w = w + 1u) {
      let wb_old = old_start + w * WITNESS_STRIDE;
      let old_n = oct_unpack_f32(pair_cache[wb_old + WITNESS_STRIDE - 1u].w);
      if (dot(old_n, n_ba) <= 0.0) { continue; }
      let da = XA - pair_cache[wb_old + 0u].xyz;
      let db = XB - pair_cache[wb_old + 1u].xyz;
      let free_match = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u) || (params.counts0.y > 50u && (m_a + m_b) > 0u);
      let d2 = select(0.5 * (dot(da, da) + dot(db, db)), min(dot(da, da), dot(db, db)), free_match);
      if (d2 < best_d2) {
        best_d2 = d2;
        best_old = w;
      }
    }`}

    let ya_0 = q_rot(ref_pa.quat, map_phi(mode_a, XA, ref_pa.s));
    let yb_0 = q_rot(ref_pb.quat, map_phi(mode_b, XB, ref_pb.s));
    let d0_rel_ab = body_rel_pos(ref_pa, ref_pb) + ya_0 - yb_0;
    var g_start = 0.0;
    if (!swept_triggered) {
      // entry-pose entries carry the start-pose field gap in cn.w; the others carry the free-coordinate start shift (0 without one)
      g_start = select(dot(n_ba, d0_rel_ab) + select(cn.w, 0.0, entry_pose_mode), cn.w, param_p3 && entry_pose_mode);
    }
    min_emitted_g = min(min_emitted_g, select(gap_now, g_start, entry_pose_mode));

${cfg.multiLaneRigid ? `    let p_mid_ref = 0.5 * ((body_world_pos(ref_pa) + ya_0) + (body_world_pos(ref_pb) + yb_0));
    let Ya_ref = q_rot_inv(ref_pa.quat, p_mid_ref - body_world_pos(ref_pa));
    let Yb_ref = q_rot_inv(ref_pb.quat, p_mid_ref - body_world_pos(ref_pb));
    var XA_st = select(map_inverse(mode_a, Ya_ref, ref_pa.s), Ya_ref, m_a == 0u);
    var XB_st = select(map_inverse(mode_b, Yb_ref, ref_pb.s), Yb_ref, m_b == 0u);` : `    let pa_ref_w = body_world_pos(ref_pa) + ya_0;
    let pb_ref_w = body_world_pos(ref_pb) + yb_0;
    let d0_ab_p3 = pa_ref_w - pb_ref_w;
    let d0_t_p3 = d0_ab_p3 - dot(d0_ab_p3, n_ba) * n_ba;
    let drv_a_p3 = (((st_a.info.y >> 24u) & 0xffu) != 0u) || ((st_a.info.w & 0xffffu) != 0u);
    let drv_b_p3 = (((st_b.info.y >> 24u) & 0xffu) != 0u) || ((st_b.info.w & 0xffffu) != 0u);
    let pa_st_init_p3 = select(select(pa_ref_w - 0.5 * d0_t_p3, pa_ref_w, drv_a_p3), pb_ref_w, drv_b_p3 && !drv_a_p3);
    let pb_st_init_p3 = select(select(pb_ref_w + 0.5 * d0_t_p3, pa_ref_w, drv_a_p3), pb_ref_w, drv_b_p3 && !drv_a_p3);
    let Ya_ref = q_rot_inv(ref_pa.quat, pa_st_init_p3 - body_world_pos(ref_pa));
    let Yb_ref = q_rot_inv(ref_pb.quat, pb_st_init_p3 - body_world_pos(ref_pb));
    var XA_st = select(select(map_inverse(mode_a, Ya_ref, ref_pa.s), Ya_ref, m_a == 0u), XA, drv_a_p3);
    var XB_st = select(select(map_inverse(mode_b, Yb_ref, ref_pb.s), Yb_ref, m_b == 0u), XB, drv_b_p3 && !drv_a_p3);`}

    var ft_w_warm = vec3<f32>(0.0);
    var was_stick = 0.0;
    var lam_n_w = 0.0;
    var pen_k_w = 0.0;
    let g_ref_seed = select(select(min(g_start, 0.0), spec_raise_p3, spec_raise_p3 > 0.0), 0.0, swept_triggered);

    if (best_old < K_MAX && !swept_triggered) {
      let wb_old = old_start + best_old * WITNESS_STRIDE;
      let anchor_a = pair_cache[wb_old + WITNESS_STRIDE - 2u];
      let anchor_b = pair_cache[wb_old + WITNESS_STRIDE - 1u];
${cfg.multiLaneRigid ? `      let du = witness_dual(wb_old);
      let oc2 = unpack_friction(du, anchor_b.w);
      lam_n_w = -abs(du.x);
      pen_k_w = abs(du.y);` : `      let oc2 = pair_cache[wb_old + 2u];
      lam_n_w = pair_cache[wb_old + 0u].w;
      pen_k_w = pair_cache[wb_old + 1u].w;`}
      ft_w_warm = oc2.xyz;
      was_stick = oc2.w;
      flags = flags | 2u${cfg.dampedElastic ? ' | (u32(anchor_a.w) << 8u)' : ''};
      let cand_xa_s = anchor_a.xyz;
      let cand_xb_s = anchor_b.xyz;
      if (was_stick > 0.5) {
        var seat_pa = pose_a1;
        var seat_pb = pose_b1;
        var p_seat_p3 = p_w;
        if (entry_pose_mode) {
          seat_pa = ref_pa;
          seat_pb = ref_pb;
          p_seat_p3 = 0.5 * ((body_world_pos(ref_pa) + ya_0) + (body_world_pos(ref_pb) + yb_0));
        }
        let pa_st_w = body_world_pos(seat_pa) + q_rot(seat_pa.quat, map_phi(mode_a, cand_xa_s, seat_pa.s));
        let pb_st_w = body_world_pos(seat_pb) + q_rot(seat_pb.quat, map_phi(mode_b, cand_xb_s, seat_pb.s));
        let da_t = (pa_st_w - p_seat_p3) - dot(pa_st_w - p_seat_p3, n_ba) * n_ba;
        let db_t = (pb_st_w - p_seat_p3) - dot(pb_st_w - p_seat_p3, n_ba) * n_ba;
        let max_drift = max(length(da_t), length(db_t));
        if (max_drift < stick_rad_p3) {
          if (!driven_p3 && max_drift > ${cfg.multiLaneRigid ? '0.004' : '0.06'} * s_pair) {
            let d_st = pa_st_w - pb_st_w;
            let dd_t = d_st - dot(d_st, n_ba) * n_ba;
            let Ya_ns = q_rot_inv(seat_pa.quat, (p_seat_p3 + 0.5 * dd_t) - body_world_pos(seat_pa));
            let Yb_ns = q_rot_inv(seat_pb.quat, (p_seat_p3 - 0.5 * dd_t) - body_world_pos(seat_pb));
            XA_st = select(map_inverse(mode_a, Ya_ns, seat_pa.s), Ya_ns, m_a == 0u);
            XB_st = select(map_inverse(mode_b, Yb_ns, seat_pb.s), Yb_ns, m_b == 0u);
          } else {
            XA_st = cand_xa_s;
            XB_st = cand_xb_s;
          }
        } else {
          was_stick = 0.0;
          ft_w_warm = ft_w_warm * 0.25;
        }
      }
    }

    let cw_idx = select(EMPTY_U32, cache_slot * K_MAX + m, cache_slot != EMPTY_U32);
    let qa_em = select(pose_a1.quat, pose_a0.quat, (flags & 8u) != 0u);
    let qb_em = select(pose_b1.quat, pose_b0.quat, (flags & 8u) != 0u);
    emit_contact_row_at(
      base_c_p3 + m,
      a, pose_a1, st_a,
      b, pose_b1, st_b,
      qa_em, qb_em,
      cw_idx,
      flags,
      p_w,
      n_ba,
      gap_now,
      g_ref_seed,
      XA,
      XB,
      XA_st,
      XB_st,
      ft_w_warm,
      was_stick,
      lam_n_w,
      pen_k_w,
      f32(sel_cnt)
    );
  }${grp(`
    min_emitted_g = min(min_emitted_g, subgroupShuffleXor(min_emitted_g, m));`)}

  if (cache_slot != EMPTY_U32 && lane == 0u) {
    let fl_pose = select(0u, 0x40000000u, !swept_triggered);
    let stamp_flag = fl_pose | select(params.counts1.y & 0x3fffffffu, 0x80000000u | (params.counts1.y & 0x3fffffffu), valid_cert);
    pair_cache[c_base] = witness_header(a, b, sel_cnt, stamp_flag, base_c_p3);
    var cert_pa = pose_a1;
    var cert_pb = pose_b1;
    if (entry_pose_mode) {
      cert_pa = ${cfg.multiLaneRigid ? 'interp_pose(pose_a0, pose_a1, search_tau)' : 'pose_a0'};
      cert_pb = ${cfg.multiLaneRigid ? 'interp_pose(pose_b0, pose_b1, search_tau)' : 'pose_b0'};
    }
    let cur_rel_p = q_rot_inv(cert_pa.quat, body_rel_pos(cert_pb, cert_pa));
    let cur_rel_q = q_mul(q_conj(cert_pa.quat), cert_pb.quat);
    let cur_s_sig = dot(cert_pa.s, vec4<f32>(1.0, 1.37, 1.79, 2.23)) + dot(cert_pb.s, vec4<f32>(2.69, 3.13, 3.59, 4.09));
    pair_cache[c_base + 1u] = vec4<f32>(cur_rel_p, ${cfg.diagonalContacts ? 'cert_pa.s.x' : 'cur_s_sig'});
    pair_cache[c_base + 2u] = cur_rel_q;
    var n_code_out = pair_cache[c_base + 3u].w;
    if (deepest_i < 64u && sel_cnt > 0u) {
      n_code_out = oct_pack_f32(bnb_scratch[sb_base + deepest_i * 4u + 1u].xyz);
    }
    let u_cert_out = select(min_emitted_g, m1.z, !swept_triggered);
    pair_cache[c_base + 3u] = vec4<f32>(lb_cert, u_cert_out, ${cfg.diagonalContacts ? 'cert_pb.s.x' : 'keep_band'}, n_code_out);
  }
}
`;
}
