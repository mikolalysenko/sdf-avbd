// 100% GPU Colored Primal AVBD Solver + Live Curved SDF Refresh + Parallel Dual Update
// + Velocity-Free Translational Post-Stabilization + Persistent Pair Cache Warm Writeback.
//
// Solves the coupled (6 + m) x (6 + m) SPD primal block system per body in registers
// (zero stack array spills on Metal/Vulkan!) around COM-centered coordinates.

import { commonWgsl, pairPosesWgsl, WGSL_COMMON, WGSL_FREE_PARAM_HELPERS } from './wgsl_common.js';
import { deformHelpersWgsl } from './wgsl_deform.js';
import { WGSL_IDS, wgslBindings } from './wgsl_bindings.js';
import { WGSL_COLOUR_LANES } from './wgsl_coloring.js';
import { WGSL_HINGE_PRIMAL } from './wgsl_hinge.js';
import { WGSL_IMPACT } from './wgsl_impact.js';
import { WGSL_PIVOT, WGSL_FIXED_CONTACTS, WGSL_FIXED_PLANE, planeGuardWgsl } from './wgsl_pivot.js';
import { fixedMotionWgsl } from './wgsl_fixed_motion.js';
import { RIGID_STRIDE, WGSL_RIGID_ROW, WGSL_SUPPORT_AXIS } from './rigid_row.js';
import { WGSL_STRETCH_CONTACT } from './wgsl_stretch_contact.js';
import { elasticSupportWgsl } from './wgsl_elastic_support.js';
import { WGSL_PRESSURE, WGSL_STATIC_POINT, WGSL_SUPPORT, WGSL_SUPPORT_FLAGS, WGSL_FREE_IMPACT } from './wgsl_support.js';
import { WGSL_LAYER_PROJECTION } from './wgsl_layers.js';
import { WGSL_ROCKING } from './wgsl_rocking.js';

// Solve the two-coordinate Schur complement with stops. The second coordinate's
// optimum after eliminating x is clamped to its interval. If its conditional x
// violates a stop, that edge must be active by convexity. Minimize y on that
// edge (it may now leave its original stop). A prescribed mode has lo = hi = 0.
export const WGSL_BOX2 = /* wgsl */ `
fn solve_box2(S: vec3f, rhs: vec2f, lo: vec2f, hi: vec2f) -> vec2f {
  let l = S.y / S.x;
  let y0 = (rhs.y - l * rhs.x) / max(S.z - l * S.y, 1e-6 * S.z);
  let x = clamp((rhs.x - S.y * clamp(y0, lo.y, hi.y)) / S.x, lo.x, hi.x);
  let y = clamp((rhs.y - S.y * x) / S.z, lo.y, hi.y);
  return vec2f(x, y);
}

// Minimize the same quadratic with one additional linear relation
// w . ds + gap >= 0 (or = 0 for a bilateral link). A violated inequality
// is active by convexity. Eliminate the coordinate with the larger
// weight, so the slope of the remaining line segment is at most one.
fn solve_link2(S: vec3f, rhs: vec2f, lo: vec2f, hi: vec2f, row: vec4f) -> vec2f {
  let d = solve_box2(S, rhs, lo, hi);
  if (all(row.xy == vec2f(0)) || (row.w > 0.0 && dot(row.xy, d) + row.z >= 0.0)) { return d; }
  let rev = abs(row.y) > abs(row.x);
  let w = select(row.xy, row.yx, rev);
  let h = select(S, S.zyx, rev);
  let r = select(rhs, rhs.yx, rev);
  let l = select(lo, lo.yx, rev);
  let u = select(hi, hi.yx, rev);
  let x0 = -row.z / w.x;
  let m = -w.y / w.x;
  // (x, y) = (x0, 0) + y p. First minimize along p, then clip
  // to both intervals. If the link is infeasible, the closest end
  // of the box still respects both stops and any prescribed mode.
  let p = vec2f(m, 1);
  let q = vec2f(dot(p, h.xy), dot(p, h.yz));
  let free = (dot(r, p) - x0 * q.x) / max(dot(p, q), 1e-7 * h.z);
  var y = clamp(free, l.y, u.y);
  if (m != 0.0) {
    let a = (l.x - x0) / m;
    let b = (u.x - x0) / m;
    y = clamp(clamp(y, min(a, b), max(a, b)), l.y, u.y);
  }
  let x = clamp(x0 + m * y, l.x, u.x);
  return select(vec2f(x, y), vec2f(y, x), rev);
}
`;

export const WGSL_CHOL6_HELPERS = /* wgsl */ `
struct Chol6Factors {
  l1_c0: vec3<f32>,
  l1_c1: vec3<f32>,
  l1_c2: vec3<f32>,
  c0: vec3<f32>,
  c1: vec3<f32>,
  c2: vec3<f32>,
  l2_c0: vec3<f32>,
  l2_c1: vec3<f32>,
  l2_c2: vec3<f32>,
};

// Position, rotation and constraint blocks can have entirely different
// units. A fixed absolute pivot floor both swamps small inertias and
// lets cancellation in stiff constraints amplify roundoff without bound.
const CHOL_EPS = 4.76837158203125e-7;  // four f32 ulps at 1
fn chol_diag(M: mat3x3f) -> vec3f {
  return vec3f(M[0][0], M[1][1], M[2][2]);
}
fn chol_pad(M: mat3x3f, scale: f32) -> mat3x3f {
  var R = M;
  R[0][0] *= scale;
  R[1][1] *= scale;
  R[2][2] *= scale;
  return R;
}
fn chol3_core(M: mat3x3f, diagonal: vec3f) -> mat3x3f {
  let eps = max(vec3f(1.175494351e-38), diagonal * CHOL_EPS);
  let l00 = sqrt(max(M[0][0], eps.x));
  let inv00 = 1.0 / l00;
  let l10 = M[0][1] * inv00;
  let l20 = M[0][2] * inv00;
  let l11 = sqrt(max(M[1][1] - l10 * l10, eps.y));
  let inv11 = 1.0 / l11;
  let l21 = (M[1][2] - l20 * l10) * inv11;
  let l22 = sqrt(max(M[2][2] - l20 * l20 - l21 * l21, eps.z));
  return mat3x3<f32>(
    vec3<f32>(l00, l10, l20),
    vec3<f32>(0.0, l11, l21),
    vec3<f32>(0.0, 0.0, l22)
  );
}

fn chol3_factor(M: mat3x3f) -> mat3x3f {
  let A = chol_pad(M, 1.0 + CHOL_EPS);
  return chol3_core(A, chol_diag(A));
}

fn chol3_forward(L: mat3x3<f32>, b: vec3<f32>) -> vec3<f32> {
  let y0 = b.x / L[0].x;
  let y1 = (b.y - L[0].y * y0) / L[1].y;
  let y2 = (b.z - L[0].z * y0 - L[1].z * y1) / L[2].z;
  return vec3<f32>(y0, y1, y2);
}

fn chol3_backward(L: mat3x3<f32>, y: vec3<f32>) -> vec3<f32> {
  let x2 = y.z / L[2].z;
  let x1 = (y.y - L[1].z * x2) / L[1].y;
  let x0 = (y.x - L[0].y * x1 - L[0].z * x2) / L[0].x;
  return vec3<f32>(x0, x1, x2);
}

// Compare the trace to the inertial contribution within each block.
// Leave ordinary body solves unchanged. In stiff systems and reduced
// trees (unknown inertia, indicated by zero), add a relative diagonal
// before elimination to protect both pivots and off-diagonal updates.
fn chol6_body(A0: mat3x3f, B: mat3x3f, D0: mat3x3f, mass: f32, inertia: f32) -> Chol6Factors {
  let a = chol_diag(A0);
  let d = chol_diag(D0);
  let stiff = (a.x + a.y + a.z) * 1e-5 > mass || (d.x + d.y + d.z) * 1e-5 > inertia;
  let scale = select(1.0, 1.0 + CHOL_EPS, stiff);
  let A = chol_pad(A0, scale);
  let D = chol_pad(D0, scale);
  let L1 = chol3_core(A, chol_diag(A));
  let c0 = chol3_forward(L1, B[0]);
  let c1 = chol3_forward(L1, B[1]);
  let c2 = chol3_forward(L1, B[2]);
  let S = mat3x3<f32>(
    D[0] - vec3<f32>(dot(c0, c0), dot(c1, c0), dot(c2, c0)),
    D[1] - vec3<f32>(dot(c0, c1), dot(c1, c1), dot(c2, c1)),
    D[2] - vec3<f32>(dot(c0, c2), dot(c1, c2), dot(c2, c2))
  );
  // Use the diagonal before the Schur subtraction, which can lose
  // every significant bit when two constraint rows are dependent.
  let L2 = chol3_core(S, d);
  return Chol6Factors(L1[0], L1[1], L1[2], c0, c1, c2, L2[0], L2[1], L2[2]);
}

fn chol6_factor(A: mat3x3f, B: mat3x3f, D: mat3x3f) -> Chol6Factors {
  return chol6_body(A, B, D, 0.0, 0.0);
}

// Solves [A B; B^T D] [dx; dtheta] = [rx; rtheta]
fn chol6_solve(f: Chol6Factors, rx: vec3<f32>, rtheta: vec3<f32>) -> mat2x3<f32> {
  let L1 = mat3x3<f32>(f.l1_c0, f.l1_c1, f.l1_c2);
  let L2 = mat3x3<f32>(f.l2_c0, f.l2_c1, f.l2_c2);
  let yx = chol3_forward(L1, rx);
  let rt_red = rtheta - vec3<f32>(dot(f.c0, yx), dot(f.c1, yx), dot(f.c2, yx));
  let yt = chol3_forward(L2, rt_red);
  let dt = chol3_backward(L2, yt);
  let dx = chol3_backward(L1, yx - (f.c0 * dt.x + f.c1 * dt.y + f.c2 * dt.z));
  return mat2x3<f32>(dx, dt);
}

fn outer3(a: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> {
  return mat3x3<f32>(a * b.x, a * b.y, a * b.z);
}
`;

// Sums over the adjacent subgroup invocations that share a body (butterfly: every lane gets the same sum).
// Without subgroups the solver runs one invocation per body and the sums are the identity.
function laneSumWgsl(maxLanes) {
  const xor = (t) => (maxLanes > 1 ? `
  var r = v;
  for (var m = 1u; m < lanes; m = m << 1u) { r = r + subgroupShuffleXor(r, m); }
  return r;` : `
  return v;`);
  const uxor = (op, close = '') => (maxLanes > 1 ? `
  var r = v;
  for (var m = 1u; m < lanes; m = m << 1u) { r = ${op}subgroupShuffleXor(r, m)${close}; }
  return r;` : `
  return v;`);
  return /* wgsl */ `
fn lane_sum2(v: vec2<f32>, lanes: u32) -> vec2<f32> {${xor()}
}
fn lane_sum3(v: vec3<f32>, lanes: u32) -> vec3<f32> {${xor()}
}
fn lane_sum4(v: vec4<f32>, lanes: u32) -> vec4<f32> {${xor()}
}
fn lane_sum_m3(M: mat3x3<f32>, lanes: u32) -> mat3x3<f32> {
  return mat3x3<f32>(lane_sum3(M[0], lanes), lane_sum3(M[1], lanes), lane_sum3(M[2], lanes));
}
fn lane_or_u(v: u32, lanes: u32) -> u32 {${uxor('r | ')}
}
// The lanes a body's rows are shared out among: enough for one row each, at most all of the body's lanes. Only the
// first row_lanes(...) lanes hold rows, and they add up to the body's sum in lane 0.
fn row_lanes(rows: u32, lanes: u32) -> u32 {
  var l = 1u;
  while (l < lanes && l < rows) { l = l << 1u; }
  return l;
}
fn lane_any(b: bool, lanes: u32) -> bool {
  return lane_or_u(select(0u, 1u, b), lanes) != 0u;
}`;
}

// One butterfly loop for several lane sums: each value is reduced exactly as lane_sum3 / lane_sum_m3 / lane_any
// reduce it (same partners, same order), but the loop and its shuffle latency are paid once instead of per value.
// Reduce matrices and scalars/vectors by sum, flags by OR and maxima by max.
function laneSumsWgsl(maxLanes, rl, { mats = [], vecs = [], anys = [], maxima = [] }, indent) {
  if (maxLanes <= 1) return '';
  const i1 = indent + '  ';
  const sx = (e) => `subgroupShuffleXor(${e}, m)`;
  const body = [
    ...mats.map((M) => `${M} = mat3x3<f32>(${[0, 1, 2].map((c) => `${M}[${c}] + ${sx(`${M}[${c}]`)}`).join(', ')});`),
    ...vecs.map((v) => `${v} = ${v} + ${sx(v)};`),
    ...maxima.map((v) => `${v} = max(${v}, ${sx(v)});`),
    ...anys.map((b) => `${b}_u = ${b}_u | ${sx(`${b}_u`)};`),
  ];
  return [
    ...anys.map((b) => `${indent}var ${b}_u = select(0u, 1u, ${b});`),
    `${indent}for (var m = 1u; m < ${rl}; m = m << 1u) {`,
    ...body.map((l) => i1 + l),
    `${indent}}`,
    ...anys.map((b) => `${indent}${b} = ${b}_u != 0u;`),
  ].join('\n');
}

// The multi-lane rigid sweeps, standalone dual and cache writeback
// share one multiplier and stiffness update.
const rigidDualWgsl = ({ shortTicks }) => /* wgsl */ `
${WGSL_RIGID_ROW}

// Colour keys are bounded by the body count (23-bit IDs).
const BALANCED_KEY = -16777216.;
const SLIDING_KEY = -16777215.;

// Split penetration recovery between the moving solve and the velocity-free
// projection. A bounded Baumgarte term prevents drift under a sustained load.
// Ignore roundoff at rest and leave large initial overlaps to the projection.
fn dynamic_gap(gap: f32, reference: f32, scale: f32) -> f32 {
  let dense = params.counts0.y > 32768u;
  let bias = clamp(-reference - 0.001 * scale, 0.0, select(0.18, 0.05, dense) * scale);
  // A resolved feature has a separate position projection at each
  // gravity substep. A single step over a wide support patch needs
  // little velocity bias. Too much lift can arrest an unstable pivot.
  let gain = select(select(0.22, 0.14, dense),
                    select(0.0125, select(0.003, 0.008, dense), params.counts1.w == 1u),
                    params.counts1.w >= 1u);
${shortTicks ? '  return gap + abs(reference) - gain * bias;' : `  // A small overlap under sustained load can keep a whole column
  // creeping down. Spend a fraction of a gravity kick on recovery,
  // never more than the overlap left after the roundoff band.
  let support = dense && params.counts1.w == 1u;
  let recovery = min(bias, 0.02 * length(params.gravity.xyz) * params.dt * params.dt);
  return gap + abs(reference) - max(gain * bias, select(0., recovery, support));`}
}

struct MlDualRow {
  changed: bool,
  h3: vec4<u32>,
}

// Use the same product order for the torque arm in the standalone
// and fused passes. A different contraction inside cross() is enough
// to change the next dual on a stiff, almost balanced row.
fn rigid_point_change(d: vec3f, w: vec3f, r: vec3f) -> vec3f {
  return d + fma(r.zxy, w.yzx, -r.yzx * w.zxy);
}

fn ml_dual_row(m_u: vec4u, h2: vec4f, g_ref: f32, h3_u: vec4u, du_ab: vec3f, flags: u32, s_pair: f32) -> MlDualRow {
  let gap_raw = h2.w + dot(h2.xyz, du_ab);
  let is_swept_d = (flags & 1u) != 0u;
  let is_spawn_c = (params.counts1.y == 0u) && !is_swept_d && (g_ref < -0.10 * s_pair);
  let Cn = dynamic_gap(gap_raw, g_ref, s_pair);
  let lam_n = bitcast<f32>(h3_u.x);
  let pen_k_old = bitcast<f32>(h3_u.w);
  var pen_k = pen_k_old;
  let un_d = lam_n + pen_k * Cn;
  if (un_d >= 0.0 && lam_n == 0.0) {
    return MlDualRow(false, h3_u);
  }

  let lam_n_new = min(0.0, un_d);
  let mu_sm = unpack2x16float(m_u.w);
  let mu = mu_sm.x;
  let m_eff_c = mu_sm.y * mu_sm.y;
  let kt_scale = m_eff_c * params.inv_dt2;
  var kt_cur = unpack2x16float(h3_u.z).y * kt_scale;
  let f_max_old = mu * abs(lam_n);
  let f_max = mu * abs(lam_n_new);
  let is_spawn_ov = is_spawn_c && (pen_k <= 4.01 * kt_scale);
  let upper = select(select(rigid_penalty_limit(params), 512.0, is_swept_d), 4.0, is_spawn_ov);
  let k_max = select(upper, min(upper, IMPACT_PENALTY_LIMIT), mu_sm.y < 0.) * kt_scale;
  let old_lt_snorm = h3_u.y;
  var new_lt_snorm = 0u;
  var slip_in = false;
  var Ct = vec2<f32>(0.0);
  if (f_max > 1e-12) {
    let t1 = rigid_tangent(h2.xyz, m_u.y);
    let t2 = cross(h2.xyz, t1);
    let ct_u = unpack2x16float(m_u.z);
    let ct_pred = ct_u * (4.0 * s_pair);
    Ct = ct_pred + vec2<f32>(dot(t1, du_ab), dot(t2, du_ab));
    let lam_t_old = unpack2x16snorm(old_lt_snorm) * f_max_old;
    let ft_try = lam_t_old + kt_cur * Ct;
    let ft_len = length(ft_try);
    slip_in = ft_len <= f_max;
    let lam_t = select(ft_try, ft_try * (f_max / ft_len), !slip_in && ft_len > 1e-20);
    new_lt_snorm = pack2x16snorm(clamp(lam_t / f_max, vec2<f32>(-1.0), vec2<f32>(1.0)));
  }
  if (un_d < 0.0 && Cn < -1e-7 * s_pair) {
    let dk_add = 10000.0 * (abs(Cn) / max(s_pair, 1e-6)) * kt_scale;
    pen_k = min(min(pen_k + dk_add, 4.0 * pen_k), k_max);
  }
  var z_kt = h3_u.z;
  if (slip_in && length(Ct) > 1e-7 * s_pair) {
    let dkt_add = 5000.0 * (length(Ct) / max(s_pair, 1e-6)) * kt_scale;
    kt_cur = min(min(kt_cur + dkt_add, 4.0 * kt_cur), 0.5 * k_max);
    z_kt = (z_kt & 65535u) | pack2x16float(vec2f(0, clamp(kt_cur / max(kt_scale, 1e-12), 1e-4, 60000.0)));
  }
  let changed = lam_n_new != lam_n || new_lt_snorm != old_lt_snorm || z_kt != h3_u.z || pen_k != pen_k_old;
  return MlDualRow(changed, vec4u(bitcast<u32>(lam_n_new), new_lt_snorm, z_kt, bitcast<u32>(pen_k)));
}

// Update one live row. The standalone pass and the last dual fused
// into cache writeback see the same pre-projection displacements.
fn update_rigid_dual(hb: u32, m_u: vec4<u32>, keep_hot: bool) -> vec4<u32> {
  let h3_u = contacts_hot[hb + 2u];
  let a = m_u.x & 0x007fffffu;
  let b = m_u.y & 0x007fffffu;
  let flags = (m_u.x >> 24u) & 0xdfu;
  let ba = a * 4u;
  let bb = b * 4u;
  let bs_a0 = body_step[ba + 0u];
  let bs_a1 = body_step[ba + 1u];
  let bs_a2 = body_step[ba + 2u];
  let bs_a3 = body_step[ba + 3u];
  let bs_b0 = body_step[bb + 0u];
  let bs_b1 = body_step[bb + 1u];
  let bs_b2 = body_step[bb + 2u];
  let bs_b3 = body_step[bb + 3u];
  if (min(bs_a3.w, bs_b3.w) <= SLIDING_KEY) { return h3_u; }

  let geom = contacts_hot[hb + 1u];
  let point = rigid_point(m_u.y, geom.x, h3_u.z);
  let h2 = vec4f(rigid_normal(geom.z), bitcast<f32>(geom.y));
  let g_ref = bitcast<f32>(geom.w);
  let is_spin_lock_d = (flags & 8u) != 0u;
  let r_p_a = point - bs_a1.xyz;
  let r_p_b = (bs_a0.xyz - bs_b0.xyz) + point - bs_b1.xyz;
  let th_a = select(bs_a3.xyz, vec3<f32>(0.0), is_spin_lock_d);
  let th_b = select(bs_b3.xyz, vec3<f32>(0.0), is_spin_lock_d);
  let du_ab = rigid_point_change(bs_a2.xyz, th_a, r_p_a) - rigid_point_change(bs_b2.xyz, th_b, r_p_b);

  let dr = ml_dual_row(m_u, h2, g_ref, h3_u, du_ab, flags, min(bs_a2.w, bs_b2.w));
  // For the compact post-solve only active endpoints need another hot
  // copy. All cached rows still return the final dual to writeback.
  if (dr.changed && (keep_hot || bs_a3.w > 0.0 || bs_b3.w > 0.0)) {
    contacts_hot[hb + 2u] = dr.h3;
  }
  return dr.h3;
}
`;

// Approximate the pressure patch of a damped elastic contact with a
// Hertz radius. Use the bounding radius as a curvature scale, clamping
// the patch before the small-indentation approximation breaks down.
// The moment acts against relative rotation, with opposite signs on the
// two bodies. It vanishes with the contact force.
const patchWgsl = (diagonal, coarseStretch) => /* wgsl */ `
fn patch_compliance(st: BodyStatic) -> f32 {
  let g = st.lame_vol.x;
  // (1 - nu^2) / E, expressed through the two Lamé coefficients.
  return select(0.0, 0.25 * (1.0 + g / max(g + st.lame_vol.y, 1e-10)) / max(g, 1e-10), g > 0.0);
}

fn patch_response(a: BodyStatic, b: BodyStatic, ia: f32, ib: f32, load: f32, inertial: f32) -> vec2f {
  let ra = select(1e8, 0.58 * a.bbox_c_r.w, ia > 0.0);
  let rb = select(1e8, 0.58 * b.bbox_c_r.w, ib > 0.0);
  let re = 1.0 / (1.0 / ra + 1.0 / rb);
  let inv_e = patch_compliance(a) + patch_compliance(b);
  let radius = clamp(pow(0.75 * abs(load) * inv_e * re, 1.0 / 3.0), 0.02 * min(ra, rb), 0.7 * min(ra, rb));
  let mu = sqrt(a.eig_mu.w * b.eig_mu.w);
${diagonal ? `  // Resolve a small rolling displacement before rounding the warm
  // moment. Limit the penalty in the softest principal direction of
  // either endpoint. A fixed surface contributes no inverse inertia.
  let inv_a = select(0., 1. / max(min(a.eig_mu.x, min(a.eig_mu.y, a.eig_mu.z)), 1e-30), ia > 0.);
  let inv_b = select(0., 1. / max(min(b.eig_mu.x, min(b.eig_mu.y, b.eig_mu.z)), 1e-30), ib > 0.);
  // With an extra sweep on coarse steps the block can resolve a
  // stiffer restoring moment before the projection onto the disk.
  let angular = ${coarseStretch ? '3.' : '2.'} * params.inv_dt2 / max(inv_a + inv_b, 1e-30);
  let penalty = min(angular, 32. * radius * radius * inertial);` :
    '  let penalty = 2. * radius * radius * inertial;'}
  // Multiplied by the tangential force limit below. Never exceed
  // normal force times patch radius, even for high-friction material.
  return vec2f(min(1.75, 1.0 / max(1e-14, mu)) * radius, penalty);
}

// Three normalized torque components in the spare bytes of the row's
// flags. Bias the top byte to 2..126 so no bit pattern is NaN or Inf
// when the row goes through a vec4f storage binding. Zero means cold.
fn unpack_moment(flags: u32) -> vec3f {
  if ((flags >> 8u) == 0u) { return vec3f(0); }
  let v = unpack4x8snorm(flags >> 8u);
  return vec3f(v.xy, (v.z * 127.0 - 64.0) / 62.0);
}
fn pack_moment(moment: vec3f) -> u32 {
  return pack4x8snorm(vec4f(moment.xy, (64.0 + 62.0 * moment.z) / 127.0, 0.0)) << 8u;
}
`;

export function buildAvbdWgsl(shapeWgsl, mapWgsl, cfg) {
  const {
    deformOffsetVec4,
    jointOffsetVec4,
    couplingOffsetVec4,
    bodyStride,
    csrBaseU32,
    maxAdjItems,
    colorListOffsetU32,
    jointDualOffsetU32,
    couplingDualOffsetU32,
    activeColors = 16,
    mlGrid = 512,
    phases = [{ entry: 'primal_body_sweep' }],
    hasDeform = true,
    hasJoints = true,
    axisTrees = false,
    axisOnly = false,
    multiLaneRigid = false,
    treeWgsl = '',
    enableCurvedRefresh = true,
    hasFreeParam = false,
    dampedElastic = false,
    singleDampedMap = false,
    diagonalContacts = false,
    drivenBoundary = false,
    smallRigid = false,
    fuse = null,
    lanes: maxLanes = 1,
  } = cfg;
  const maxColIdx = Math.max(1, activeColors - 1);
  const rigidContacts = drivenBoundary || smallRigid;
  const localStep = dampedElastic || rigidContacts;
  // Fine steps of a single damped diagonal mode have no bilateral or
  // algebraic rows. Use the motion of the entire material domain for
  // convergence. Coarser steps need all three pressure updates.
  const checkStretch = diagonalContacts && !cfg.coarseStretch;
  const checkCorrection = (smallRigid || checkStretch) && fuse && fuse.numDual > 1;
  // Each lane owns one body in the contact graph. Keep the elastic
  // factorization below 16 KiB, including the shared color counters.
  const elasticSupport = diagonalContacts && fuse && !fuse.cycleStop && fuse.nb <= Math.min(128, fuse.width);
  const stretchPoint = cfg.freeStretch && cfg.predictsFree && fuse && !dampedElastic;
  const staticPoint = drivenBoundary && fuse;
  const pointSupport = stretchPoint || staticPoint;
  const support = smallRigid && fuse && fuse.nb <= 64;
  const rigidSupport = support || (cfg.mixedSupport && fuse);
  // Skip the application and its barriers together. Every invocation
  // uses the same mask from the graph pass. Mixed graphs keep the
  // unconditional calls.
  const guardSupport = (mask, name, sync = true) => {
    const lines = [name + '(lid.x);'];
    if (sync) lines.push('workgroupBarrier();');
    lines.push('storageBarrier();');
    if (!cfg.supportFlags) return lines.join('\n  ');
    return `if ((row_flags & ${mask}) == ${mask}) {
    ${lines.join('\n    ')}
  }`;
  };
  // A rotation can bring another feature through a wall even when
  // every transported witness is separated.
  const skipPost = (overlap, free) => cfg.fixedMotion ? `if (lane != 0u) { return; }
    if (!${overlap}) {
      project_rigid(bi, p_gs, p_gs.delta.xyz, p_gs.quat, ${free});
      return;
    }` : `if (!${overlap} || lane != 0u) { return; }`;
  const rocking = support && cfg.hasBase && fuse.nb >= 3;
  const independentChains = cfg.ballChains && rigidSupport && !fuse.jointDual && fuse.numDual === 4;
  const directChains = cfg.ballChains && fuse && !fuse.jointDual && cfg.predictsFree;
  const directTest = independentChains ? 'contact_class(lid.x) == 0u' : 'no_contact_rows(lid.x)';
  // These bodies just assemble blocks. No one writes poses until
  // tree_solve, so the entire colour list can be gathered together.
  const gatherTree = axisOnly && fuse;
  const single = fuse?.singleRigid;
  const serialTail = fuse && !gatherTree && fuse.solveColors > maxColIdx;
  // Only material coordinates with at most one mobile axis have a
  // scalar Schur complement. Free shape parameters can activate
  // additional unilateral coupling rows during the solve.
  const scalarMode = hasDeform && cfg.deformMaxM === 1 && !hasFreeParam;
  const twoModes = hasDeform && cfg.deformMaxM === 2 && !hasFreeParam;
  const modeCount = scalarMode ? '1u' : twoModes && cfg.deformMinM === 2 ? '2u' : 'm_modes';
  // Reduce the independent entries of the symmetric modal block in
  // the same butterfly as the six rigid variables. Only the lower
  // triangle is used in the one- and two-coordinate Schur solves.
  const gradientTerms = ['g_x', 'g_t'];
  if (scalarMode || twoModes) gradientTerms.push('g_s.x', 'H_ss[0][0]', 'E_x[0]', 'E_t[0]');
  if (twoModes) gradientTerms.push('g_s.y', 'H_ss[1][1]', 'H_ss[1][0]', 'E_x[1]', 'E_t[1]');

  const deformAdapted = hasDeform
    ? deformHelpersWgsl(cfg.deformMaxB, cfg.deformMaxM, cfg.linearMode, diagonalContacts, cfg.freeStretch).replaceAll(
        'deform_data[',
        `scene_tables[${deformOffsetVec4}u + `
      )
    : '';

  return /* wgsl */ `${maxLanes > 1 ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);' : ''}
${commonWgsl(smallRigid || diagonalContacts, cfg.splitOrigins)}
${WGSL_IDS}
${enableCurvedRefresh || multiLaneRigid ? shapeWgsl : ''}
${mapWgsl}

${wgslBindings(`U params, s poses_curr, s poses_pred, r poses_prev, r body_static,
  r ${multiLaneRigid || cfg.fixedMotion ? 'vels_pred' : 'scene_tables'},
  s contacts_hot: array<${multiLaneRigid ? 'vec4<u32>' : 'vec4<f32>'}>,
  s ${multiLaneRigid ? 'body_step' : 'contacts_cold'}, s solver_ws${cfg.fusedWriteback ? ', s pair_cache' : ''}`, cfg.bodyLayout)}

@group(1) @binding(0) var<uniform> pass_params: vec4<u32>;

${deformAdapted}
${cfg.fusedWriteback ? contactWritebackWgsl(cfg) : ''}
${twoModes ? WGSL_BOX2 : ''}
${WGSL_CHOL6_HELPERS}${
    hasFreeParam
      ? `${WGSL_FREE_PARAM_HELPERS}`
      : ''
  }

const JOINT_OFF_V4: u32 = ${jointOffsetVec4}u;
${treeWgsl}
const COUPLING_OFF_V4: u32 = ${couplingOffsetVec4}u;
const BODY_STRIDE: u32 = ${bodyStride}u;
const CSR_BASE_U32: u32 = ${csrBaseU32}u;
const MAX_ADJ_ITEMS: u32 = ${maxAdjItems}u;
const COLOR_LIST_U32: u32 = ${csrBaseU32 + colorListOffsetU32}u;
const JOINT_DUAL_U32: u32 = ${csrBaseU32 + jointDualOffsetU32}u;
const COUPLING_DUAL_U32: u32 = ${csrBaseU32 + couplingDualOffsetU32}u;
const MAX_COL_IDX: u32 = ${maxColIdx}u;
${laneSumWgsl(maxLanes)}

fn sm_deg(bi: u32) -> u32 { return solver_ws[128u + 0u * BODY_STRIDE + bi]; }
fn sm_off(bi: u32) -> u32 { return solver_ws[128u + 1u * BODY_STRIDE + bi]; }
fn sm_col_cnt(c: u32) -> u32 { return solver_ws[16u + c]; }
fn sm_col_off(c: u32) -> u32 { return solver_ws[48u + c]; }

// Independent bodies can be scattered in any order. The overflow
// bucket may contain neighbours, so the first body to move changes
// the next body's residual. Keep the serial sweep in body ID order.
// Knuth's gaps bound the cost of sorting a long list of conflicts.
fn order_serial_bucket(lid: u32, count: u32) {
  if (lid == 0u) {
    let base = COLOR_LIST_U32 + sm_col_off(MAX_COL_IDX);
    var gap = 1u;
    while (gap < count / 3u) { gap = 3u * gap + 1u; }
    while (gap != 0u) {
      for (var i = gap; i < count; i++) {
        let body = solver_ws[base + i];
        var j = i;
        while (j >= gap && solver_ws[base + j - gap] > body) {
          solver_ws[base + j] = solver_ws[base + j - gap];
          j -= gap;
        }
        if (j != i) { solver_ws[base + j] = body; }
      }
      gap /= 3u;
    }
  }
  storageBarrier();
}

fn jd_read(idx: u32) -> f32 { return bitcast<f32>(solver_ws[JOINT_DUAL_U32 + idx]); }
fn jd_write(idx: u32, v: f32) { solver_ws[JOINT_DUAL_U32 + idx] = bitcast<u32>(v); }
fn cd_read(idx: u32) -> f32 { return bitcast<f32>(solver_ws[COUPLING_DUAL_U32 + idx]); }
fn cd_write(idx: u32, v: f32) { solver_ws[COUPLING_DUAL_U32 + idx] = bitcast<u32>(v); }

// Solve up to 4x4 SPD modal Schur system S_ss * ds = rhs_s
fn solve_spd_4x4(S: mat4x4<f32>, rhs: vec4<f32>, m: u32, driven_mask: u32) -> vec4<f32> {
  var r = array<f32, 4>(rhs.x, rhs.y, rhs.z, rhs.w);
  var A = array<f32, 16>(
    S[0][0], S[1][0], S[2][0], S[3][0],
    S[0][1], S[1][1], S[2][1], S[3][1],
    S[0][2], S[1][2], S[2][2], S[3][2],
    S[0][3], S[1][3], S[2][3], S[3][3]
  );
  for (var k = 0u; k < 4u; k = k + 1u) {
    if (k >= m || (driven_mask & (1u << k)) != 0u) {
      for (var j = 0u; j < 4u; j = j + 1u) {
        A[k * 4u + j] = 0.0;
        A[j * 4u + k] = 0.0;
      }
      A[k * 4u + k] = 1.0;
      r[k] = 0.0;
    } else {
      A[k * 4u + k] = max(A[k * 4u + k], 1e-12);
    }
  }
  var L = array<f32, 16>();
  for (var z = 0u; z < 16u; z = z + 1u) { L[z] = 0.0; }
  for (var i = 0u; i < 4u; i = i + 1u) {
    for (var j = 0u; j <= i; j = j + 1u) {
      var sum = A[i * 4u + j];
      for (var p = 0u; p < j; p = p + 1u) {
        sum = sum - L[i * 4u + p] * L[j * 4u + p];
      }
      if (i == j) {
        L[i * 4u + i] = sqrt(max(sum, 1e-18));
      } else {
        L[i * 4u + j] = sum / L[j * 4u + j];
      }
    }
  }
  var y = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var i = 0u; i < 4u; i = i + 1u) {
    var sum = r[i];
    for (var p = 0u; p < i; p = p + 1u) { sum = sum - L[i * 4u + p] * y[p]; }
    y[i] = sum / L[i * 4u + i];
  }
  var x = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var ii = 0u; ii < 4u; ii = ii + 1u) {
    let i = 3u - ii;
    var sum = y[i];
    for (var p = i + 1u; p < 4u; p = p + 1u) { sum = sum - L[p * 4u + i] * x[p]; }
    x[i] = sum / L[i * 4u + i];
  }
  return vec4<f32>(x[0], x[1], x[2], x[3]);
}

fn is_free_deform(st: BodyStatic) -> bool {
  return (st.info.z > 0u) && (((st.info.y >> 16u) & 0xffu) == 0u) && (((st.info.y >> 24u) & 0xffu) == 0u);
}

// For a turning entry plane, the narrowphase has integrated the
// predicted motion at the first impact. Apply only the corrections
// to that prediction at the shared witness, as in the packed solve.
fn turning_displacement(
  pa: BodyPose, pb: BodyPose, ta: BodyPose, tb: BodyPose,
  ya: vec3f, yb: vec3f, p_local_a: vec3f
) -> vec3f {
  let da = q_rot(ta.quat, ya);
  let db = q_rot(tb.quat, yb);
  let xa = (pa.delta.xyz - ta.delta.xyz) + (q_rot(pa.quat, ya) - da);
  let xb = (pb.delta.xyz - tb.delta.xyz) + (q_rot(pb.quat, yb) - db);
  let ra = p_local_a - ta.delta.xyz - da;
  let rb = p_local_a + (ta.home.xyz - tb.home.xyz) - tb.delta.xyz - db;
  return (xa + cross(q_diff_world(pa.quat, ta.quat), ra)) - (xb + cross(q_diff_world(pb.quat, tb.quat), rb));
}

// Helper: hinge angle matching verify.py lines 1261-1270
fn compute_hinge_angle(qa: vec4<f32>, qb: vec4<f32>, axis_a_loc: vec3<f32>, ref_a_loc: vec3<f32>, ref_b_loc: vec3<f32>) -> vec4<f32> {
  let ua = normalize(q_rot(qa, axis_a_loc));
  var ra = q_rot(qa, ref_a_loc);
  var rb = q_rot(qb, ref_b_loc);
  ra = ra - dot(ra, ua) * ua;
  rb = rb - dot(rb, ua) * ua;
  let na = max(length(ra), 1e-12);
  let nb = max(length(rb), 1e-12);
  ra = ra / na;
  rb = rb / nb;
  let ang = atan2(dot(ua, cross(ra, rb)), clamp(dot(ra, rb), -1.0, 1.0));
  return vec4<f32>(ang, ua);
}

fn wrap_pi(a: f32) -> f32 {
  return atan2(sin(a), cos(a));
}

// ===========================================================================
// COLORED PRIMAL BODY SWEEP (Dynamic & Velocity-Free Post-Stabilization Modes)
// pass_params.x: low 8 bits = color_id, bit 8 (256u) = is_post_stab
// ===========================================================================

${multiLaneRigid ? `struct LaneBlock {
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
  x: vec4<f32>,
  y: vec4<f32>,
  z: vec4<f32>,
  g: vec4<f32>,
  lift: f32,
};
// An opposing row anywhere on the patch can veto a lift.
const NO_LIFT = 1e30;
var<workgroup> wg_part: array<LaneBlock, 64>;
var<workgroup> wg_col_cnt: u32;

${rigidDualWgsl(cfg)}
${WGSL_IMPACT}
${cfg.packedMotion ? fixedMotionWgsl(true) : ''}

// After a large impact, the already recovered slip and momentum are
// fixed. Project the remaining normal overlap about the current state.
// Slow supports retain their static-friction and load-bearing rows.
fn impact_projection(post: bool, bi: u32, travel: f32, dx: vec3f) -> bool {
  return post && max(travel, length(dx)) > 0.1 * impact_size(bi);
}

fn accum_rigid_csr_slice(
  bi: u32,
  bs_me0: vec4<f32>,
  bs_me1: vec4<f32>,
  bs_me2: vec4<f32>,
  bs_me3: vec4<f32>,
  lane: u32,
  lanes: u32,
  is_avbd_post: bool,
  fuse_dual: bool
) -> LaneBlock {
  if (bs_me3.w == BALANCED_KEY || (!is_avbd_post && bs_me3.w == SLIDING_KEY)) { return LaneBlock(); }
  let inv_dt2 = params.inv_dt2;
  var hxx0 = vec3<f32>(0.0);
  var hxx1 = vec3<f32>(0.0);
  var htt0 = vec3<f32>(0.0);
  var htt1 = vec3<f32>(0.0);
  var hxt0 = vec3<f32>(0.0);
  var hxt1 = vec3<f32>(0.0);
  var hxt2 = vec3<f32>(0.0);
  var g_x = vec3<f32>(0.0);
  var g_t = vec3<f32>(0.0);
  // A positive value also marks a row for velocity-free projection.
  // Keep the strongest incoming motion per lane. Its squared length
  // shares the reduction with the last three entries of the gradient.
  var incoming2 = 0.0;
  var lift = 0.;
  let th_me = bs_me3.xyz;
  let project = impact_projection(is_avbd_post, bi, bs_me1.w, bs_me2.xyz);
  let start = sm_off(bi);
  let end = min(start + sm_deg(bi), MAX_ADJ_ITEMS);
  for (var idx_csr = start + lane; idx_csr < end; idx_csr = idx_csr + lanes) {
    let item = solver_ws[CSR_BASE_U32 + idx_csr];
    if ((item >> 30u) != 0u) { continue; }
    let is_b = ((item >> 29u) & 1u) != 0u;
    let ci = item & 0x1fffffffu;
    let hb = ci * ${RIGID_STRIDE}u;

    let m_u = contacts_hot[hb + 0u];
    let a = m_u.x & 0x007fffffu;
    let b = m_u.y & 0x007fffffu;
    let flags = (m_u.x >> 24u) & 0xdfu;
    let other = select(b, a, is_b);
    // A lane strides over up to eight witnesses of the same pair.
    // Its next row generally belongs to a different neighbour.
    let ob = other * 4u;
    let bs_ot0 = body_step[ob + 0u];
    let bs_ot1 = body_step[ob + 1u];
    let bs_ot2 = body_step[ob + 2u];
    let bs_ot3 = body_step[ob + 3u];
    let th_ot = bs_ot3.xyz;
    let key_ot = bs_ot3.w;

    let bs_a0 = select(bs_me0, bs_ot0, is_b);
    let bs_a1 = select(bs_me1, bs_ot1, is_b);
    let bs_a2 = select(bs_me2, bs_ot2, is_b);
    let bs_b0 = select(bs_ot0, bs_me0, is_b);
    let bs_b1 = select(bs_ot1, bs_me1, is_b);
    let bs_b2 = select(bs_ot2, bs_me2, is_b);

    let geom = contacts_hot[hb + 1u];
    var h3_u = contacts_hot[hb + 2u];
    let point = rigid_point(m_u.y, geom.x, h3_u.z);
    let h2 = vec4f(rigid_normal(geom.z), bitcast<f32>(geom.y));

    let mu_sm = unpack2x16float(m_u.w);
    let mu = mu_sm.x;
    let m_eff_row = mu_sm.y * mu_sm.y;
    let n_ba = h2.xyz;
    let g_pred = h2.w;
    let g_ref = bitcast<f32>(geom.w);
    let s_pair_c = min(bs_a2.w, bs_b2.w);

    let is_swept_c = (flags & 1u) != 0u;
    let is_spin_lock_c = (flags & 8u) != 0u;
    let r_p_a = point - bs_a1.xyz;
    let r_p_b = (bs_a0.xyz - bs_b0.xyz) + point - bs_b1.xyz;
    let th_a = select(select(th_me, th_ot, is_b), vec3<f32>(0.0), is_spin_lock_c);
    let th_b = select(select(th_ot, th_me, is_b), vec3<f32>(0.0), is_spin_lock_c);
    let du_ab = rigid_point_change(bs_a2.xyz, th_a, r_p_a) - rigid_point_change(bs_b2.xyz, th_b, r_p_b);

    // Fused dual update: the previous iteration's multiplier update of this contact, applied by whichever of its
    // bodies moves first in this sweep (lower colour-list key; a static partner has key 0). Neither body has moved
    // since the last sweep, so this sees the same state the separate dual pass would, and the later body reads the
    // updated row.
    // A negative key is a converged partner. In the compact sweeps
    // the remaining endpoint owns its dual regardless of colour order.
    let only_endpoint = (pass_params.x & 8192u) != 0u && key_ot < 0.0;
    if (fuse_dual && (key_ot == 0.0 || only_endpoint || abs(bs_me3.w) < abs(key_ot))) {
      let dr = ml_dual_row(m_u, h2, g_ref, h3_u, du_ab, flags, s_pair_c);
      if (dr.changed) {
        contacts_hot[hb + 2u] = dr.h3;
        h3_u = dr.h3;
      }
    }
    let lam_n = bitcast<f32>(h3_u.x);
    let pen_k = bitcast<f32>(h3_u.w);

    let gap_raw = g_pred + dot(n_ba, du_ab);
    let sign_body = select(1.0, -1.0, is_b);
    let r_p_me = select(r_p_a, r_p_b, is_b);
    let r_arm = select(r_p_me - select(vec3<f32>(0.0), bs_me2.xyz, (flags & 16u) != 0u), vec3<f32>(0.0), is_spin_lock_c);

    // Preserve projection for overlaps even if the first Newton correction
    // was small. Build clearance only at compressed contacts, after velocity
    // recovery. The margin vanishes at rest.
    let dense = params.counts0.y > 32768u;
    // Use a common decision on both endpoints of an incoming impact.
    // One body can move very little on the first sweep (e.g. a mass
    // imbalance), then need to react to its partner's friction impulse.
    // In a stack discount the free fall of a resting body over one step.
    let fall_scale = select(1.4, 2., params.counts1.w > 1u);
    let impact_gap = max(0.005 * s_pair_c, fall_scale * length(params.gravity.xyz) * params.dt * params.dt);
    let isolated_hit = g_pred + abs(g_ref) < 0.0 && other < params.counts0.y &&
                       sm_deg(bi) == 1u && sm_deg(other) == 1u;
    // Shared pressure can leave a small compression between slow
    // contacts in a stack. A body with only one supporting patch
    // can still tip, so keep its tighter overlap trigger.
    let multiple_patches = sm_deg(bi) > ${cfg.kMax}u;
    let slow_pair = params.counts1.w == 1u && max(bs_me1.w, bs_ot1.w) < impact_gap &&
                    max(bs_me0.w, bs_ot0.w) < 0.001;
    // On a slow multi-patch support measure the new compression.
    // The first sweep already applied the sustained pressure and
    // dynamic_gap still repairs overlap on every step. Retain an
    // absolute guard so compression cannot grow unchecked.
    let supported = slow_pair && multiple_patches;
    // Only a full manifold can spread the load over the patch.
    // Compact rows keep their tighter overlap bound. With full rows
    // allow the step's gravity correction, up to 10% of a feature.
    let patch_tol = select(clamp(1.5 * impact_gap, 0.04 * s_pair_c, 0.1 * s_pair_c),
                           0.05 * s_pair_c, dense);
    let prior = select(select(0.015, 0.025, dense) * s_pair_c, patch_tol, supported);
    let closing_gap = g_pred - select(0., min(g_ref, 0.), supported);
    if (is_swept_c || g_ref < -prior || closing_gap < -impact_gap || isolated_hit) {
      // Limit the other body's contribution to the closing part of
      // the free chord. An off-centre hit only transfers the fraction
      // of its impulse that acts on translation.
      let closing = min(bs_ot1.w, max(0., -g_pred - abs(g_ref)));
      let incoming = closing * min(1., m_eff_row / body_props(bi).com_mass.w);
      incoming2 = max(incoming2, max(incoming * incoming, 1e-20));
    }
    // Reserve a positional repair for compression present before this
    // step. A fixed support has no moving neighbour to share its load.
    // It can unload by translating alone, unless a second face blocks
    // the ascent. On a moving patch require the turn to open every row
    // and weight the lift by the translational part of the effective mass.
    // A compressed fixed face needs a release at any step size,
    // including a fine step with no extra gravity ticks.
    let fixed_load = poses_pred[bi].s.w == 1. && dot(params.gravity.xyz, params.gravity.xyz) > 1e-12;
    if (is_avbd_post && (params.counts1.w == 1u || fixed_load) && g_ref < 0.015 * s_pair_c) {
      let up = -normalize(params.gravity.xyz);
      let normal = sign_body * n_ba;
      let load = dot(normal, up);
      let opening = dot(cross(th_me, r_arm), normal);
      if (fixed_load) {
        if (load < 0.) {
          lift = NO_LIFT;
        } else if (!project && !is_swept_c && load > 0.5) {
          lift = max(lift, load * (-g_ref - 0.0002 * s_pair_c));
        }
      } else if (load <= 0.0 || opening <= 0.1 * length(th_me) * s_pair_c) {
        lift = NO_LIFT;
      } else if (!is_swept_c && other < params.counts0.y && g_ref < -0.005 * s_pair_c) {
        let depth = -g_ref - 0.005 * s_pair_c;
        let share = min(1., m_eff_row / body_props(bi).com_mass.w);
        lift = max(lift, share * load * min(depth, -gap_raw));
      }
    }
    let compressed = smoothstep(select(0.006, 0.001, project) * s_pair_c,
      select(0.025, 0.01, project) * s_pair_c, -min(min(g_ref, g_pred), gap_raw));
    // Add clearance only for deep overlap carried into the step. Start
    // after the ordinary compression ramp ends so slight compression
    // under load cannot repeatedly separate a resting stack.
    let carried = smoothstep(0.025 * s_pair_c, 0.05 * s_pair_c, -g_ref);
    let clearance = (select(select(0.015, 0.008, dense), 0.004, project)
                   + select(0.015, 0.006, project) * carried) * s_pair_c;
    // Extra space allows for a neighbour moving later in this sweep.
    // On a slow patch with only fixed neighbours that space can lift a
    // tipping body against gravity and consume its entire energy budget.
    let fixed_patch = other >= params.counts0.y && bs_me1.w < 0.35 * s_pair_c;
    let support = fixed_patch && poses_pred[bi].s.w == 1.;
    let weight = select(1., smoothstep(impact_gap, 2. * impact_gap, -min(g_pred, g_ref)), params.counts1.w >= 1u);
    let post_gap = gap_raw + max(g_ref, 0.0) - select(clearance * compressed * weight, 0., support);
    var Cn = select(dynamic_gap(gap_raw, g_ref, s_pair_c), post_gap, is_avbd_post);
    if (is_avbd_post && bs_me3.w == SLIDING_KEY) {
      // Check every row after slip, including the unloaded rim. For a
      // planar translation use the physical gap without impact padding.
      Cn = gap_raw + rigid_margin(g_ref, g_pred, s_pair_c, params, true) + 0.0005 * s_pair_c;
      if (Cn < 0. && other >= params.counts0.y) {
        Cn = max(Cn, slide_gap_bound(bi, other, sign_body * n_ba));
      }
    }
    if (project && Cn >= 0.0) { continue; }
    let k_support = select(pen_k, max(pen_k, 64.0 * m_eff_row * inv_dt2), is_avbd_post && Cn < 0.0);
    // Fixed endpoints never receive a reciprocal correction. Weight
    // their projection more strongly under a column of incoming bodies.
    let projection_k = select(12.0, 48.0, other >= params.counts0.y);
    let k_row = select(k_support, projection_k * m_eff_row * inv_dt2, project);
    let fn_trial = select(lam_n, 0.0, project) + k_row * Cn;
    let fn_tot = min(0.0, fn_trial);
    // A fixed patch that could not balance its moment must be able
    // to tip. Even a tiny first step can unload half the patch.
    // Retain the conservative impact Hessian for rapid approach.
    if (support && Cn < 0.005 * s_pair_c) { incoming2 = max(incoming2, 1e-20); }
    var kn_eff = k_row;
    if (fn_tot == 0.0 && (support || Cn >= 0.015 * s_pair_c)) {
      kn_eff = min(k_row, 0.5 * m_eff_row * inv_dt2);
      // Releasing a braking correction can cross a currently inactive
      // row. Use the secant of min(0, lambda + k C) along the release.
      // At a fixed support even a fraction of one gravity step can
      // reopen a loaded row. Include the motion of its moment arm.
      // The force stays zero on the open side.
      let fixed_support = support && !is_swept_c && params.counts1.w >= 1u;
      let opening = select(sign_body * dot(n_ba, bs_me2.xyz), dot(n_ba, du_ab), fixed_support);
      let tolerance = select(0.1 * min(s_pair_c, impact_size(bi)), 1e-7 * s_pair_c, fixed_support);
      if (!is_avbd_post && opening > tolerance) {
        kn_eff = max(kn_eff, k_row - fn_trial / opening);
      }
    }

    if (fn_tot < 0.0 || kn_eff > 0.0) {
      let jx = sign_body * n_ba;
      let jt = cross(r_arm, jx);
      g_x = g_x + fn_tot * jx;
      g_t = g_t + fn_tot * jt;
      let kjx = kn_eff * jx;
      let kjt = kn_eff * jt;
      hxx0 = hxx0 + kjx.x * jx;
      hxx1 = hxx1 + vec3<f32>(kjx.y * jx.y, kjx.y * jx.z, kjx.z * jx.z);
      htt0 = htt0 + kjt.x * jt;
      htt1 = htt1 + vec3<f32>(kjt.y * jt.y, kjt.y * jt.z, kjt.z * jt.z);
      hxt0 = hxt0 + kjx * jt.x;
      hxt1 = hxt1 + kjx * jt.y;
      hxt2 = hxt2 + kjx * jt.z;
    }

    let f_max = mu * abs(lam_n);
    if (!project && mu > 0.0 && (f_max > 1e-12 || (!support && Cn < 0.005 * s_pair_c))) {
      let t1 = rigid_tangent(n_ba, m_u.y);
      let t2 = cross(n_ba, t1);
      let lam_t = unpack2x16snorm(h3_u.y) * f_max;
      let ct_u = unpack2x16float(m_u.z);
      let ct_pred = ct_u * (4.0 * s_pair_c);
      let Ct = ct_pred + vec2<f32>(dot(t1, du_ab), dot(t2, du_ab));
      let kt_act = unpack2x16float(h3_u.z).y * m_eff_row * inv_dt2;
      let ft_raw = lam_t + kt_act * Ct;
      let ft_len = length(ft_raw);
      var ratio = 1.0;
      if (ft_len > f_max) {
        ratio = select(0.0, f_max / ft_len, ft_len > 1e-20);
      }
      let ft_proj = ft_raw * ratio;
      let ft_s = sign_body * (ft_proj.x * t1 + ft_proj.y * t2);
      g_x = g_x + ft_s;
      g_t = g_t + cross(r_arm, ft_s);


${cfg.shortTicks ? `      // A patch refreshed several times per step can carry a rolling
      // moment between two moving bodies. Use the relative turn so
      // the moments oppose each other and common spin costs nothing.
      // Bound the couple by friction and the shorter moment arm.
      if (other < params.counts0.y && !is_spin_lock_c && !is_avbd_post && f_max > 1e-12 &&
          max(bs_me1.w, bs_ot1.w) < 0.35 * s_pair_c) {
        let r = 0.15 * min(min(length(r_p_a), length(r_p_b)), 4. * s_pair_c);
        let angle = (vels_pred[bi].w.xyz - vels_pred[other].w.xyz) * params.dt + (th_me - th_ot);
        let k = min(8. * min(kt_act, 8. * m_eff_row * inv_dt2) * r * r,
                    f_max * r / max(1e-12, length(angle)));
        g_t += k * angle;
        htt0 += k * vec3f(1,0,0);
        htt1 += k * vec3f(1,0,1);
      }
` : ''}      // An isolated exact roll has already returned in balance_point.
      // The moment of a rough patch survives a collision with another
      // body and the transition back to a single loaded row. Use the
      // same radius fraction as the full rigid solve. A distributed
      // fixed support also resists rotation through its moment arms.
      if (fixed_patch && !is_spin_lock_c && !is_avbd_post) {
        let r = select(0.09, 0.03, support && end > start + 1u) * min(length(r_arm), 4. * s_pair_c);
        let angle = vels_pred[bi].w.xyz * params.dt + th_me;
        let k = min(12. * min(kt_act, 8. * m_eff_row * inv_dt2) * r * r,
                    f_max * r / max(1e-12, length(angle)));
        g_t += k * angle;
        htt0 += k * vec3f(1,0,0);
        htt1 += k * vec3f(1,0,1);
      }
      let jx1 = sign_body * t1;
      let jt1 = cross(r_arm, jx1);
      let jx2 = sign_body * t2;
      let jt2 = cross(r_arm, jx2);
      // The disk projection has maximum slope f_max / |ft_raw|
      // outside the disk. An unloaded row has no friction stiffness.
      let kt_eff = kt_act * select(1., ratio, support);
      let kjx1 = kt_eff * jx1;
      let kjt1 = kt_eff * jt1;
      let kjx2 = kt_eff * jx2;
      let kjt2 = kt_eff * jt2;
      hxx0 = hxx0 + kjx1.x * jx1 + kjx2.x * jx2;
      hxx1 = hxx1 + vec3<f32>(kjx1.y * jx1.y + kjx2.y * jx2.y, kjx1.y * jx1.z + kjx2.y * jx2.z, kjx1.z * jx1.z + kjx2.z * jx2.z);
      htt0 = htt0 + kjt1.x * jt1 + kjt2.x * jt2;
      htt1 = htt1 + vec3<f32>(kjt1.y * jt1.y + kjt2.y * jt2.y, kjt1.y * jt1.z + kjt2.y * jt2.z, kjt1.z * jt1.z + kjt2.z * jt2.z);
      hxt0 = hxt0 + kjx1 * jt1.x + kjx2 * jt2.x;
      hxt1 = hxt1 + kjx1 * jt1.y + kjx2 * jt2.y;
      hxt2 = hxt2 + kjx1 * jt1.z + kjx2 * jt2.z;
    }
  }
  return LaneBlock(
    vec4<f32>(hxx0, hxx1.x),
    vec4<f32>(hxx1.yz, htt0.xy),
    vec4<f32>(htt0.z, htt1),
    vec4<f32>(hxt0, g_x.x),
    vec4<f32>(hxt1, g_x.y),
    vec4<f32>(hxt2, g_x.z),
    vec4<f32>(g_t, incoming2), lift
  );
}

fn finish_rigid_cholesky(
  bi: u32,
  bs0: vec4<f32>,
  bs1: vec4<f32>,
  bs2: vec4<f32>,
  bs3: vec4<f32>,
  s: LaneBlock,
  is_avbd_post: bool,
  order: u32,
  color_flags: u32
) {
  if (bs3.w == BALANCED_KEY || (!is_avbd_post && bs3.w == SLIDING_KEY)) {
    solver_ws[path_index(bi)] = u32(bs3.w == SLIDING_KEY);
    return;
  }
  let inv_dt2 = params.inv_dt2;
  var H_xx = mat3x3<f32>(s.a.xyz, vec3<f32>(s.a.y, s.a.w, s.b.x), vec3<f32>(s.a.z, s.b.x, s.b.y));
  var H_tt = mat3x3<f32>(vec3<f32>(s.b.z, s.b.w, s.c.x), vec3<f32>(s.b.w, s.c.y, s.c.z), vec3<f32>(s.c.x, s.c.z, s.c.w));
  let H_xt = mat3x3<f32>(s.x.xyz, s.y.xyz, s.z.xyz);
  var g_x = vec3<f32>(s.x.w, s.y.w, s.z.w);
  var g_t = s.g.xyz;
  let needs_projection = s.g.w > 0.0;

  let com_mass = body_props(bi).com_mass;
  let eig_inertia = body_props(bi).eig_mu.xyz;
  let q_princ = body_props(bi).q_principal;
  let b_rad = body_props(bi).bbox_c_r.w;
  let b_feat = body_props(bi).bbox_h_feat.w;
  let pred_quat = poses_pred[bi].quat;
  let dx_inert = bs2.xyz;
  let dth_inert = bs3.xyz;
  // Rigid rows use total corrections in the predictor's tangent
  // space. Keep the inertia in that same frame throughout the solve.
  let m_inv_h2 = com_mass.w * inv_dt2;
  let q_wp = q_mul(pred_quat, q_princ);
  let R_wp = q_to_mat(q_wp);
  let Ip_h2 = eig_inertia * inv_dt2;
  let H_tt_inert = Ip_h2.x * outer3(R_wp[0], R_wp[0]) + Ip_h2.y * outer3(R_wp[1], R_wp[1]) + Ip_h2.z * outer3(R_wp[2], R_wp[2]);

  H_xx[0][0] = H_xx[0][0] + m_inv_h2;
  H_xx[1][1] = H_xx[1][1] + m_inv_h2;
  H_xx[2][2] = H_xx[2][2] + m_inv_h2;
  H_tt = H_tt + H_tt_inert;
  let project = impact_projection(is_avbd_post, bi, bs1.w, dx_inert);
  if (!project) {
    g_x = g_x + m_inv_h2 * dx_inert;
    g_t = g_t + H_tt_inert * dth_inert;
  }

  let f6 = chol6_body(H_xx, H_xt, H_tt, m_inv_h2, min(Ip_h2.x, min(Ip_h2.y, Ip_h2.z)));
  let sol = chol6_solve(f6, -g_x, -g_t);
  let relaxation = select(1., 1.2, project);
  var dx_com = relaxation * sol[0];
  var dtheta = relaxation * sol[1];

  let step_travel = bs1.w;
  let max_dx_dyn = max(max(b_rad, 0.01), select(1.5, 2.5, needs_projection) * step_travel);
  let max_dx = select(max_dx_dyn, max(0.35 * b_feat, 1e-4), is_avbd_post);
  var max_dth = select(select(0.35, 0.15, params.counts0.y > 32768u), select(0.15, 0.08, params.counts0.y > 32768u), is_avbd_post);
  if (is_avbd_post && !project && params.counts1.w > 0u) {
    // At low speeds do not turn a body through the full depth
    // of the contact patch in a velocity-free projection. Bound
    // surface travel by the incoming and solved motion. Refit the
    // translation below for any clipped angular increment.
    let drop = length(params.gravity.xyz) * params.dt * params.dt;
    let sweep = max(0., step_travel - drop) / max(1e-12, b_rad);
    max_dth = min(max_dth, 0.250 * (bs0.w + length(dth_inert) + sweep));
  }
  let dt_len = length(dtheta);
  if (dt_len > max_dth) {
    dtheta = dtheta * (max_dth / dt_len);
  }

  // Compose once from the total tangent correction. Re-logging a
  // sequence of finite rotations mixes the axes of anisotropic bodies.
  var tot_dth = dth_inert + dtheta;
  let tot_dth_len = length(tot_dth);
  // The linearized witness rotation has error at most R |theta|^2 / 2.
  // Budget half a polishing stencil (0.004 of the impact scale) per
  // endpoint so two rotating bodies share one stencil of error.
  var max_tot_dth = min(sqrt(0.008 * impact_size(bi) / max(1e-12, b_rad)),
                        select(0.24, 0.22, params.counts0.y > 32768u));
  // Permit cancellation of an arbitrarily fast incoming spin only
  // along the component opposing this correction. For a correction u
  // outside the trust radius this enforces u.(free_turn + u) <= 0.
  if (bs0.w > max_tot_dth && tot_dth_len > max_tot_dth) {
    let free_turn = q_diff_world(pred_quat, poses_prev[bi].quat);
    max_tot_dth = max(max_tot_dth, -dot(free_turn, tot_dth) / tot_dth_len);
  }
  if (tot_dth_len > max_tot_dth) {
    tot_dth = tot_dth * (max_tot_dth / tot_dth_len);
  }
  if (dt_len > max_dth || tot_dth_len > max_tot_dth) {
    // The old translation solved for a different rotation. Reuse the
    // leading Cholesky block to enforce force balance at the clipped one.
    let L1 = mat3x3f(f6.l1_c0, f6.l1_c1, f6.l1_c2);
    dx_com = chol3_backward(L1, chol3_forward(L1, -g_x - H_xt * (tot_dth - dth_inert)));
  }
  let dx_len = length(dx_com);
  if (dx_len > max_dx) { dx_com = dx_com * (max_dx / dx_len); }
  var dx_from_pred_new = bs2.xyz + dx_com;
  if (is_avbd_post && (color_flags & 32768u) == 0u && poses_pred[bi].s.w != 0.) {
    let half_box = body_props(bi).bbox_h_feat.xyz;
    let travel = max(max(step_travel, bs0.w * b_rad), max(length(dx_inert), length(tot_dth) * b_rad));
    let check_turn = b_feat < min(half_box.x, min(half_box.y, half_box.z)) && travel > 0.02 * impact_size(bi);
    if (project || check_turn || params.counts1.w > 1u) {
      dx_from_pred_new = project_fixed_impact(bi, bs0.xyz, bs1.xyz, dx_from_pred_new, tot_dth,
                                               b_feat, project, check_turn);
    }
  }
  if (is_avbd_post && s.lift > 0. && s.lift < NO_LIFT) {
    let fall = length(params.gravity.xyz) * params.dt * params.dt;
    poses_pred[bi].s.w = min(poses_pred[bi].s.w, -min(s.lift, fall));
  }
  // Several simultaneous impacts can reverse a slow body's path.
  // Limiting each Newton step separately still lets their sum cross
  // an entire unsearched support. Bound the accumulated translation
  // from the start pose, allowing the free chord, rotational sweep
  // and transferred motion. Scale the residual by the same impact
  // size as the rotation bound. Half a thick feature can otherwise
  // move the body back through a contact that was opening freely.
  // A single row has its own swept constraint.
  let free_bound = max(1.15 * step_travel, bs0.w * b_rad);
  let reach = max(max(free_bound, 0.55 * impact_size(bi)), 1.25 * sqrt(s.g.w));
  if (length(dx_from_pred_new) + step_travel > reach && sm_deg(bi) > 1u) {
    let motion = dx_from_pred_new + free_travel(bi);
    let distance = length(motion);
    if (distance > reach) { dx_from_pred_new -= motion * ((distance - reach) / distance); }
  }
  let bb = bi * 4u;
  // Colour order resolves ownership of the next fused dual. Within
  // the serial overflow bucket each body also needs a distinct key.
  // A static neighbour retains the predictor's zero key.
  var key = select(f32(order + 1u), SLIDING_KEY, bs3.w == SLIDING_KEY);
  // Subsequent sweeps read body_step directly. A full pose is needed
  // only at the end of the dynamic solve and after the last projection.
  if ((color_flags & 32768u) != 0u) {
    body_step[bb + 2u] = vec4f(dx_from_pred_new, bs2.w);
    body_step[bb + 3u] = vec4f(tot_dth, key);
    return;
  }
  // Preserve a free turn bit for bit. A second normalization alone
  // can change a quaternion even with zero contact torque.
  let q_new = select(q_norm(q_mul(q_from_rotvec(tot_dth), pred_quat)), pred_quat, all(tot_dth == vec3f(0)));
  if ((color_flags & 16384u) != 0u && (color_flags & 255u) < ${maxColIdx}u) {
    // Bound motion at any point of the body by translation + R * angle.
    // Test both the Newton correction and the whole step. Every body
    // re-enters the full solve on the very next step, including at rest.
    let change = length(dx_com) + length(dtheta) * b_rad;
    let dense = params.counts0.y > 32768u;
    let limit = select(0.09, 0.06, dense) * b_feat;
    // Scale the residual by the gravity kick for a slow approach.
    // Keep the tighter bound on compact manifolds and on impact.
    let kick = length(params.gravity.xyz) * params.dt * params.dt;
    let calm = !dense && params.counts1.w == 1u && bs0.w < 0.001 && bs1.w < 1.4 * kick;
    let tol = select(select(0.012, 0.02, dense) * b_feat,
                     clamp(1.25 * kick, 0.012 * b_feat, 0.04 * b_feat), calm);
    var refine = needs_projection || change > tol;
    // The triangle inequality bounds both the translation and the
    // rotation distance. Only fetch the start pose if that bound
    // leaves the decision open.
    let bound = bs1.w + length(dx_from_pred_new) + (bs0.w + length(tot_dth)) * b_rad;
    if (!refine && bound > limit) {
      let pre = poses_prev[bi];
      let travel = length(poses_pred[bi].delta.xyz - pre.delta.xyz + dx_from_pred_new)
                 + length(q_diff_world(q_new, pre.quat)) * b_rad;
      refine = travel > limit;
    }
    refine = sm_deg(bi) > 0u && refine;
    solver_ws[128u + 2u * BODY_STRIDE + bi] = u32(refine);
    key = select(-key, key, refine);
  }
  body_step[bb + 2u] = vec4<f32>(dx_from_pred_new, bs2.w);
  body_step[bb + 3u] = vec4<f32>(tot_dth, key);
  if ((color_flags & 16384u) != 0u && key > 0.0) { return; }

  let c_new_delta = (bs1.xyz + dx_from_pred_new) - q_rot(q_new, com_mass.xyz);
${cfg.packedMotion ? `  // A converged body can skip projection. In either case apply
  // the tangent reduction once, when the final pose is available.
  if ((is_avbd_post || key < 0.) && poses_pred[bi].s.w != 0. && sm_deg(bi) >= 5u &&
      fixed_motion(bi, c_new_delta, q_new)) { return; }
` : ''}  // Keep the dynamic pose for velocity recovery across all post
  // sweeps. Rigid bodies have no mode slots in use here, except
  // for the support flag or a prescribed outgoing pressure velocity.
  var dynamic_turn = vec4f(0);
  if (is_avbd_post && poses_pred[bi].home.w >= 0.) {
    let old = poses_curr[bi];
    dynamic_turn = old.s;
    if (all(dynamic_turn == vec4f(0))) {
      dynamic_turn = old.quat;
      poses_pred[bi].s = vec4f(old.delta.xyz, poses_pred[bi].s.w);
    }
  }
  poses_curr[bi] = BodyPose(vec4f(bs0.xyz, 0.0), vec4f(c_new_delta, poses_pred[bi].delta.w), q_new, dynamic_turn);
}

fn rigid_colour_sweep(wg: Wg, lid: vec3u, color_flags: u32, grid: u32) {
  let color_id = color_flags & 0xffu;
  let is_avbd_post = (color_flags & 2048u) != 0u;
  let fuse_dual = (color_flags & 4096u) != 0u;
  let refine = (color_flags & 8192u) != 0u;
  let begin = select(sm_col_off(color_id), solver_ws[80u + color_id], refine);
  let base = select(COLOR_LIST_U32, 128u + 4u * BODY_STRIDE, refine) + begin;
  ${maxLanes > 1 ? `let col_cnt = sm_col_off(color_id) + sm_col_cnt(color_id) - begin;
  // With few bodies in a colour, long contact lists can leave most
  // of the GPU idle. Use a whole subgroup per body in those buckets.
  // Recompute after compaction. Every lane still strides the full CSR.
  let lanes = select(8u, ${maxLanes}u, col_cnt < 256u);` : `if (lid.x == 0u) {
    wg_col_cnt = sm_col_off(color_id) + sm_col_cnt(color_id) - begin;
  }
  let col_cnt = workgroupUniformLoad(&wg_col_cnt);
  let lanes = select(select(select(1u, 2u, col_cnt < 65536u), 4u, col_cnt < 22528u), 8u, col_cnt < 512u);`}
  if (col_cnt == 0u) { return; }
  let bpw = 64u / lanes;
  let slot = lid.x / lanes;
  let lane = lid.x % lanes;
  let first_idx = (wg.wid.x + wg.wid.y * 32768u) * bpw;
  let stride = grid * bpw;
${maxLanes > 1 ? `  // Each butterfly leaves a complete block in *every* lane. Save the
  // result from subsets of the same colour in successive lanes, then
  // factor up to four independent blocks together. Space the subsets
  // by the full grid so a small colour can still use every workgroup.
  let batch = min(4u, lanes);
  for (var blk = first_idx; blk < col_cnt; blk += batch * stride) {
    var block: LaneBlock;
    for (var j = 0u; j < batch; j++) {
      let group = blk + j * stride;
      if (group >= col_cnt) { break; }
      let i = group + slot;
      var s: LaneBlock;
      if (i < col_cnt) {
        let bi = solver_ws[base + i];
        let bb = bi * 4u;
        s = accum_rigid_csr_slice(bi, body_step[bb], body_step[bb + 1u], body_step[bb + 2u], body_step[bb + 3u],
                                  lane, lanes, is_avbd_post, fuse_dual);
      }
${laneSumsWgsl(maxLanes, 'lanes', {
    vecs: ['s.a', 's.b', 's.c', 's.x', 's.y', 's.z', 's.g'], maxima: ['s.lift'],
  }, '      ')}
      if (j == lane) { block = s; }
    }
    let i = blk + lane * stride + slot;
    if (lane < batch && i < col_cnt) {
      let bi = solver_ws[base + i];
      let bb = bi * 4u;
      finish_rigid_cholesky(bi, body_step[bb], body_step[bb + 1u], body_step[bb + 2u], body_step[bb + 3u],
                            block, is_avbd_post, color_id, color_flags);
    }
  }` : `  // A uniform workgroup loop keeps the fallback barriers convergent.
  for (var blk = first_idx; blk < col_cnt; blk += stride) {
    if (blk > first_idx) { workgroupBarrier(); }
    let local_idx = blk + slot;
    let valid = local_idx < col_cnt;

    var bi: u32;
    var bs0: vec4f;
    var bs1: vec4f;
    var bs2: vec4f;
    var bs3: vec4f;
    var s: LaneBlock;
    if (valid) {
      bi = solver_ws[base + local_idx];
      let bb = bi * 4u;
      bs0 = body_step[bb + 0u];
      bs1 = body_step[bb + 1u];
      bs2 = body_step[bb + 2u];
      bs3 = body_step[bb + 3u];
      s = accum_rigid_csr_slice(bi, bs0, bs1, bs2, bs3, lane, lanes, is_avbd_post, fuse_dual);
    }
    if (lanes > 1u) {
      wg_part[lid.x] = s;
      workgroupBarrier();
      if (valid && lane == 0u) {
        let first = slot * lanes;
        s = wg_part[first];
        for (var j = 1u; j < lanes; j = j + 1u) {
          let p = wg_part[first + j];
          s.a = s.a + p.a; s.b = s.b + p.b; s.c = s.c + p.c;
          s.x = s.x + p.x; s.y = s.y + p.y; s.z = s.z + p.z; s.g = s.g + p.g;
          s.lift = max(s.lift, p.lift);
        }
      }
    }
    if (valid && lane == 0u) {
      finish_rigid_cholesky(bi, bs0, bs1, bs2, bs3, s, is_avbd_post, color_id, color_flags);
    }
  }`}
}

${phases.map(({ entry, flags }) => `@compute @workgroup_size(64)
fn ${entry}(wg: Wg, @builtin(local_invocation_id) lid: vec3u) {
  rigid_colour_sweep(wg, lid, ${flags == null ? 'pass_params.x' : `(pass_params.x & 255u) | ${flags}u`}, ${mlGrid}u);
}`).join('\n\n')}

var<workgroup> wg_tail: vec2u;

@compute @workgroup_size(64)
fn primal_overflow_sweep(wg: Wg, @builtin(local_invocation_id) lid: vec3u) {
  let first = pass_params.x & 255u;
  let flags = pass_params.x & ~255u;
  let color_id = MAX_COL_IDX;
  if (lid.x == 0u) {
    wg_tail = vec2u(sm_col_off(color_id) - sm_col_off(first), sm_col_cnt(color_id));
  }
  let tail = workgroupUniformLoad(&wg_tail);
  // A single workgroup can visit sparse independent sets in colour
  // order. Keep the same bucket, lanes and reduction as the full grid.
  // Its stride is one workgroup even for unexpectedly long buckets.
${maxLanes > 1 ? `  if (tail.x != 0u) {
    for (var c = first; c < color_id; c++) {
      rigid_colour_sweep(wg, lid, flags | c, 1u);
      storageBarrier();
    }
  }
` : ''}  // Overflow may contain adjacent bodies. Serialize them as before.
  let color_flags = flags | color_id;
  let is_avbd_post = (color_flags & 2048u) != 0u;
  let fuse_dual = (color_flags & 4096u) != 0u;
  let col_cnt = tail.y;
  if (col_cnt == 0u) { return; }

  if (col_cnt > 1u && (flags & (4096u | 2048u)) == 0u) {
    order_serial_bucket(lid.x, col_cnt);
  }
  let col_base = COLOR_LIST_U32 + sm_col_off(color_id);
  for (var pass_i = 0u; pass_i < col_cnt; pass_i = pass_i + 1u) {
    let bi = solver_ws[col_base + pass_i];
    let bb = bi * 4u;
    let bs0 = body_step[bb + 0u];
    let bs1 = body_step[bb + 1u];
    let bs2 = body_step[bb + 2u];
    let bs3 = body_step[bb + 3u];
    wg_part[lid.x] = accum_rigid_csr_slice(bi, bs0, bs1, bs2, bs3, lid.x, 64u, is_avbd_post, fuse_dual);
    workgroupBarrier();
    if (lid.x == 0u) {
      var s = wg_part[0u];
      for (var j = 1u; j < 64u; j = j + 1u) {
        let p = wg_part[j];
        s.a = s.a + p.a; s.b = s.b + p.b; s.c = s.c + p.c;
        s.x = s.x + p.x; s.y = s.y + p.y; s.z = s.z + p.z; s.g = s.g + p.g;
        s.lift = max(s.lift, p.lift);
      }
      finish_rigid_cholesky(bi, bs0, bs1, bs2, bs3, s, is_avbd_post, color_id + pass_i, color_flags);
    }
    storageBarrier();
    workgroupBarrier();
  }
}` : `var<workgroup> overflow_count: u32;
@compute @workgroup_size(64)
fn primal_body_sweep(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let color = pass_params.x & 0xffu;
  if (color == MAX_COL_IDX) {
    if (lid.x == 0u) { overflow_count = sm_col_cnt(color); }
    let count = workgroupUniformLoad(&overflow_count);
    if (count > 1u && pass_params.x == color) { order_serial_bucket(lid.x, count); }
    for (var i = 0u; i < count; i++) {
      if (lid.x < ${maxLanes}u) { primal_body_fn(i, pass_params.x, lid.x, ${maxLanes}u); }
      storageBarrier();
    }
    return;
  }
  let lanes = colour_lanes(sm_col_cnt(color), ${maxLanes}u);
  let t = flat_id(wg, lid);
  primal_body_fn(t / lanes, pass_params.x, t & (lanes - 1u), lanes);
}
${WGSL_COLOUR_LANES}
${dampedElastic ? patchWgsl(diagonalContacts, cfg.coarseStretch) : ''}
${diagonalContacts ? `
// A projected position correction moves material anchors without
// changing velocity. Enforce this step's slip and reduce the inherited
// offset gradually, preserving both original anchors while sticking.
fn stick_residual(now: vec3f, a: BodyPose, b: BodyPose, ma: u32, mb: u32, xa: vec3f, xb: vec3f) -> vec3f {
  let before = body_rel_pos(a, b) + q_rot(a.quat, map_phi(ma, xa, a.s)) - q_rot(b.quat, map_phi(mb, xb, b.s));
  return now - 0.95 * before;
}
` : ''}
${rigidSupport || pointSupport ? 'const CLOSED_SUPPORT = 512u;' : ''}
${stretchPoint ? WGSL_STRETCH_CONTACT : ''}
${staticPoint ? WGSL_STATIC_POINT : ''}
${rigidSupport || elasticSupport || cfg.fixedMotion ? WGSL_PRESSURE : ''}
${cfg.fixedMotion ? WGSL_SUPPORT_AXIS + WGSL_PIVOT + WGSL_FIXED_CONTACTS + fixedMotionWgsl(false) : ''}
${rigidSupport ? `const INCREMENTAL_SUPPORT = ${Boolean(support)};
${WGSL_SUPPORT}
${rocking ? WGSL_ROCKING : ''}
${cfg.planarSupport ? WGSL_FIXED_PLANE + planeGuardWgsl(cfg.staticWalls, cfg.exclusions) : ''}
${cfg.layerProjection ? WGSL_LAYER_PROJECTION : ''}
${cfg.frictionless ? WGSL_FREE_IMPACT : ''}` : ''}
${elasticSupport ? elasticSupportWgsl(fuse.nb) : ''}
${checkCorrection ? 'var<workgroup> repeat_sweep: atomic<u32>;' : ''}

${smallRigid ? `
// A rigid body gets one post sweep. A solved pose is still the
// current one until that body's colour runs. Retain changed poses
// in the unused mode fields for free-pair symmetry and recovery.
fn solved_rigid(i: u32) -> BodyPose {
  var p = poses_curr[i];
  if (any(p.s != vec4f(0)) && poses_pred[i].home.w >= 0.) {
    p.delta = poses_pred[i].s;
    p.quat = p.s;
    p.s = vec4f(0);
  }
  return p;
}

fn project_rigid(i: u32, p: BodyPose, candidate: vec3f, q: vec4f, free: bool) {
  let d = ${cfg.planarSupport ? 'guard_fixed_plane(i, p, candidate, q, free)' : 'candidate'};
${cfg.fixedMotion ? '  if (!free && all(d == candidate) && fixed_motion(i, d, q)) { return; }' : ''}
  if (all(d == p.delta.xyz) && all(q == p.quat)) { return; }
  var s = p.s;
  if (poses_pred[i].home.w >= 0.) {
    poses_pred[i].s = p.delta;
    s = p.quat;
  }
  poses_curr[i] = BodyPose(p.home, vec4f(d, p.delta.w), q, s);
}
` : ''}

${cfg.worldHinges ? WGSL_HINGE_PRIMAL : ''}
${cfg.worldHinges && !cfg.mixedHinges ? `
fn primal_body_fn(local_idx: u32, pass_x: u32, lane: u32, lanes: u32) {
  let col = pass_x & 255u;
  if (local_idx >= sm_col_cnt(col)) { return; }
  let bi = solver_ws[COLOR_LIST_U32 + sm_col_off(col) + local_idx];
  hinge_primal(bi, (pass_x & 256u) != 0u, lane, lanes);
}` : `
// One body per \`lanes\` adjacent invocations of a subgroup: its constraint rows are shared out among them and the
// partial sums added across the lanes. Lane 0 takes the post pass and writes the body.
fn primal_body_fn(local_idx_in: u32, pass_x: u32, lane: u32, lanes: u32) {
${cfg.mixedHinges && !fuse ? '  if ((pass_x & 4096u) != 0u && solver_ws[3u] == 0u) { return; }\n' : ''}  let color_flags = pass_x;
  let color_id = color_flags & 0xffu;
  let is_post = (color_flags & 256u) != 0u;

  let local_idx = local_idx_in;
  let col_cnt = ${single != null ? '1u' : gatherTree ? 'params.counts0.y' : 'sm_col_cnt(color_id)'};
  if (local_idx >= col_cnt) { return; }

  let bi = ${single != null ? single + 'u' : 'solver_ws[COLOR_LIST_U32 + sm_col_off(color_id) + local_idx]'};
  let st = body_props(bi);
${cfg.mixedHinges ? `  if ((st.info.w & 0x20000u) != 0u) {
    hinge_primal(bi, is_post, lane, lanes);
    return;
  }
` : ''}  let meta_y = st.info.y;
  // mode_group is used only inside elastic branches.
  let mode_group = ${singleDampedMap ? '1u' : 'meta_y & 0xffu'};
  let m_modes = ${diagonalContacts ? '1u' : '(meta_y >> 8u) & 0xffu'};
  let motion_code = (meta_y >> 16u) & 0xffu;
  let driven_mask = ${singleDampedMap ? '0u' : '(meta_y >> 24u) & 0xffu'};
  if (motion_code != 0u) { return; }
${cfg.contactsOnly || cfg.freeStretch ? `  // Preserve the predictor exactly on isolated bodies. A redundant
  // Newton solve can integrate roundoff into an unrelated free rotor.
  if (${cfg.contactsOnly ? '' : 'free_stretch(st) && '}sm_deg(bi) == 0u) {
    if (!is_post && lane == 0u) { poses_curr[bi] = poses_pred[bi]; }
    return;
  }` : ''}
${elasticSupport ? '  if (!is_post && eliminated[bi]) { return; }' : ''}
${rigidSupport && !pointSupport ? '  if (!is_post && closed_support[bi]) { return; }' : ''}
${rigidSupport || pointSupport ? `  // Every row of a closed support is marked, so testing the first one
  // suffices, including in the post pass with fresh workgroup storage.
  if (${pointSupport ? '' : 'is_post && '}sm_deg(bi) > 0u && sm_off(bi) < MAX_ADJ_ITEMS) {
    let first = solver_ws[CSR_BASE_U32 + sm_off(bi)];
    if ((first >> 30u) == 0u &&
        (bitcast<vec4u>(contacts_hot[5u * (first & 0x1fffffffu)]).w & CLOSED_SUPPORT) != 0u) { return; }
  }` : ''}
  let pose = poses_curr[bi];
  let mass = st.com_mass.w;
  let inv_dt = params.inv_dt;
  let inv_dt2 = params.inv_dt2;
  let m_inv_h2 = mass * inv_dt2;
  let min_I_h2 = min(st.eig_mu.x, min(st.eig_mu.y, st.eig_mu.z)) * inv_dt2;

  // -------------------------------------------------------------------------
  // Coupled (6 + m) x (6 + m) Velocity-Free Post-Stabilization Pass (RESEARCH_NOTES §6.2):
  // - Preserves exact simultaneous Jacobi translational symmetry on isolated free pairs (09 conservation oracles!)
  // - Solves full colored Gauss-Seidel (dx_com, dtheta, ds) block-Cholesky on all supported/stacked/jointed bodies
  //   (both rigid and deformable!) so rotational & deformational overlaps vanish quietly after velocity recovery!
  // -------------------------------------------------------------------------
  if (is_post) {
    let p_gs = poses_curr[bi];
    let p_snap = ${smallRigid ? 'p_gs' : 'poses_pred[bi]'};

    let start_p = sm_off(bi);
    let deg_p = sm_deg(bi);
    let end_p = min(start_p + deg_p, MAX_ADJ_ITEMS);
    let rl = row_lanes(end_p - start_p, lanes);

${axisOnly ? '' : `    // A single free pair needs the same snapshot at both endpoints.
    // Test the partner range with just the row headers. A joint or a
    // fixed neighbour spans the whole range, so only isolated pairs
    // need to assemble and reduce the translational system below.
    var lo = 0xffffffffu;
    var hi = 0u;
    for (var j = start_p + lane; j < end_p; j += rl) {
      let item = solver_ws[CSR_BASE_U32 + j];
      let kind = item >> 30u;
      if (kind == 0u) {
        let row = bitcast<vec4u>(contacts_hot[5u * (item & 0x1fffffffu)]);
        if ((row.w & 192u) == 192u) {
          let other = select(row.y, row.x, (item & 0x20000000u) != 0u);
          lo = min(lo, other);
          hi = max(hi, other);
          continue;
        }
      } else if (kind != 1u) { continue; }
      lo = 0u;
      hi = 0xffffffffu;
      break;
    }
${maxLanes > 1 ? `    for (var m = 1u; m < rl; m <<= 1u) {
      lo = min(lo, subgroupShuffleXor(lo, m));
      hi = max(hi, subgroupShuffleXor(hi, m));
    }
` : ''}    if (lo == 0xffffffffu) { return; }
    if (lo == hi) {
      var has_iso_overlap = false;
      var H_iso = mat3x3<f32>(
        vec3<f32>(m_inv_h2, 0.0, 0.0),
        vec3<f32>(0.0, m_inv_h2, 0.0),
        vec3<f32>(0.0, 0.0, m_inv_h2)
      );
      var g_iso = vec3<f32>(0.0);
      if (lane != 0u) { H_iso = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }

      for (var j = start_p + lane; j < end_p; j += rl) {
        let item = solver_ws[CSR_BASE_U32 + j];
        if ((item >> 30u) != 0u) { continue; }
        let is_b_c = (item & 0x20000000u) != 0u;
        let ci_c = item & 0x1fffffffu;
        let hb_c = ci_c * 5u;
        let cb_c = ci_c * 4u;
        let mu_c = bitcast<vec4u>(contacts_hot[hb_c]);
        let a_c = mu_c.x;
        let b_c = mu_c.y;
        let pa_s = ${smallRigid ? 'solved_rigid(a_c)' : 'poses_pred[a_c]'};
        let pb_s = ${smallRigid ? 'solved_rigid(b_c)' : 'poses_pred[b_c]'};
        let other_im = select(pb_s.delta.w, pa_s.delta.w, is_b_c);
        let sta_c = body_props(a_c);
        let stb_c = body_props(b_c);
        let n_c = contacts_hot[hb_c + 2u].xyz;
        let c0_c = contacts_cold[cb_c + 0u];
        let c1_c = contacts_cold[cb_c + 1u];
        let ya_s = q_rot(pa_s.quat, map_phi(sta_c.info.y & 0xffu, c0_c.xyz, pa_s.s));
        let yb_s = q_rot(pb_s.quat, map_phi(stb_c.info.y & 0xffu, c1_c.xyz, pb_s.s));
        let sp_c = min(sta_c.bbox_h_feat.w, stb_c.bbox_h_feat.w);
        let g_c = dot(n_c, body_rel_pos(pa_s, pb_s) + ya_s - yb_s);
        let tol_c = max(1e-8, 0.00001 * sp_c);
        if (g_c < -tol_c) {
          has_iso_overlap = true;
          let jx_c = select(1.0, -1.0, is_b_c) * n_c;
          let sh_c = clamp(p_snap.delta.w / max(p_snap.delta.w + other_im, 1e-12), 0.0, 1.0);
          let kp_c = 48.0 * m_inv_h2;
          g_iso = g_iso + (kp_c * sh_c * max(g_c + 0.5 * tol_c, -0.02 * sp_c)) * jx_c;
          H_iso = H_iso + kp_c * outer3(jx_c, jx_c);
        }
      }
${laneSumsWgsl(maxLanes, 'rl', { mats: ['H_iso'], vecs: ['g_iso'], anys: ['has_iso_overlap'] }, '      ')}
      ${skipPost('has_iso_overlap', 'true')}
      let L_iso = chol3_factor(H_iso);
      var dx_iso = chol3_backward(L_iso, chol3_forward(L_iso, -g_iso)) * 0.85;
      let max_iso = max(0.45 * st.bbox_h_feat.w, 1e-3);
      if (length(dx_iso) > max_iso) { dx_iso = dx_iso * (max_iso / length(dx_iso)); }
      ${smallRigid ? 'project_rigid(bi, p_gs, p_gs.delta.xyz + dx_iso, p_gs.quat, true);' :
        'poses_curr[bi] = BodyPose(p_snap.home, vec4<f32>(p_snap.delta.xyz + dx_iso, p_snap.delta.w), p_snap.quat, p_snap.s);'}
      return;
    }`}
    // 6-DOF Rigid-Frame Colored Gauss-Seidel Post-Stabilization (evaluates deformed COM & inertia at p_gs.s)
    var H_xx_p = mat3x3<f32>(
      vec3<f32>(m_inv_h2, 0.0, 0.0),
      vec3<f32>(0.0, m_inv_h2, 0.0),
      vec3<f32>(0.0, 0.0, m_inv_h2)
    );
    var H_xt_p = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var H_tt_p: mat3x3<f32>;
    var g_x_p = vec3<f32>(0.0);
    var g_t_p = vec3<f32>(0.0);
    var y_com_p = st.com_mass.xyz;
    let R_p = q_to_mat(p_gs.quat);

    if (m_modes == 0u) {
      let q_wp_p = q_mul(p_gs.quat, st.q_principal);
      let R_wp_p = q_to_mat(q_wp_p);
      let Ip_h2_p = st.eig_mu.xyz * inv_dt2;
      H_tt_p = Ip_h2_p.x * outer3(R_wp_p[0], R_wp_p[0]) + Ip_h2_p.y * outer3(R_wp_p[1], R_wp_p[1]) + Ip_h2_p.z * outer3(R_wp_p[2], R_wp_p[2]);
    }${hasDeform ? ` else {
      let arch_p = st.info.z - 1u;
      let dk_p = eval_deform_sweep_fused(arch_p, mode_group, m_modes, mass, p_gs.s, poses_prev[bi].s);
      y_com_p = dk_p.y_com;
      H_tt_p = inv_dt2 * ((R_p * dk_p.I_com) * transpose(R_p));
    }` : ''}

    let x_com_gs = body_world_pos(p_gs) + q_rot(p_gs.quat, y_com_p);
    let I_iso_p = (H_tt_p[0][0] + H_tt_p[1][1] + H_tt_p[2][2]) * 0.3333333;
    var has_overlap = false;
    if (lane != 0u) {
      H_xx_p = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
      H_tt_p = H_xx_p;
    }

    for (var idx_csr = start_p + lane; idx_csr < end_p; idx_csr = idx_csr + rl) {
      let item = solver_ws[CSR_BASE_U32 + idx_csr];
      let p_kind = item >> 30u;
      if (p_kind == 0u) {
        let is_b = ((item >> 29u) & 1u) != 0u;
        let ci = item & 0x1fffffffu;
        let hb = ci * 5u;
        let cb = ci * 4u;

        let m_u = bitcast<vec4<u32>>(contacts_hot[hb + 0u]);
        let a = m_u.x;
        let b = m_u.y;
        let pose_a = poses_curr[a];
        let pose_b = poses_curr[b];
        let st_a = body_props(a);
        let st_b = body_props(b);
        let mg_a = st_a.info.y & 0xffu;
        let mg_b = st_b.info.y & 0xffu;
        let n_ba = contacts_hot[hb + 2u].xyz;
        let c0 = contacts_cold[cb + 0u];
        let c1 = contacts_cold[cb + 1u];

        let is_spin_lock_p = (m_u.w & 8u) != 0u;
        let qa_p = select(pose_a.quat, poses_prev[a].quat, is_spin_lock_p);
        let qb_p = select(pose_b.quat, poses_prev[b].quat, is_spin_lock_p);
        let wa_o = body_world_pos(pose_a);
        let wb_o = body_world_pos(pose_b);
        let rel_ab = body_rel_pos(pose_a, pose_b);
        let ya_w = q_rot(qa_p, map_phi(mg_a, c0.xyz, pose_a.s));
        let yb_w = q_rot(qb_p, map_phi(mg_b, c1.xyz, pose_b.s));
        let s_p = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
${
          hasFreeParam
            ? `        var fp_shift_p = 0.0;
        if ((((st_a.info.w | st_b.info.w) >> 19u) & 0xfu) != 0u) {
          let t_fp = params.time + params.dt;
          fp_shift_p = free_param_row(st_a, pose_a.s, free_param_s_ref(st_a, poses_pred[a].s, poses_prev[a].s), c0.xyz, t_fp, false).shift
                     + free_param_row(st_b, pose_b.s, free_param_s_ref(st_b, poses_pred[b].s, poses_prev[b].s), c1.xyz, t_fp, false).shift;
        }
`
            : ''
        }        let gap_raw = max(dot(n_ba, rel_ab + ya_w - yb_w) + max(c1.w, 0.0)${hasFreeParam ? ' + fp_shift_p' : ''}, -0.25 * s_p);
        let tol_p = max(1e-8, ${diagonalContacts ? '0.0001' : '0.00001'} * s_p);

        if (gap_raw < 0.015 * s_p) {
          let w_eff = max(c0.w, 1e-9);
          let m_eff_p = 1.0 / w_eff;
          let other_inv_m = select(pose_b.delta.w, pose_a.delta.w, is_b);
          let share_p = select(clamp(p_gs.delta.w / max(p_gs.delta.w + other_inv_m, 1e-12), 0.1, 1.0), 1.0, other_inv_m == 0.0);
          let any_def_p = is_free_deform(st_a) || is_free_deform(st_b);
          let ha_p = st_a.bbox_h_feat.xyz;
          let hb_p = st_b.bbox_h_feat.xyz;
          let mina_p = min(ha_p.x, min(ha_p.y, ha_p.z));
          let mida_p = (ha_p.x + ha_p.y + ha_p.z) - mina_p - max(ha_p.x, max(ha_p.y, ha_p.z));
          let minb_p = min(hb_p.x, min(hb_p.y, hb_p.z));
          let midb_p = (hb_p.x + hb_p.y + hb_p.z) - minb_p - max(hb_p.x, max(hb_p.y, hb_p.z));
          let free_wheel_p = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
          let world_pin_cp = (((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u;
          let stiff_post_p = !any_def_p && !free_wheel_p && !world_pin_cp && ((pose_a.delta.w > 0.0 && mina_p < 0.08 * mida_p) || (pose_b.delta.w > 0.0 && minb_p < 0.08 * midb_p));
          let k_post = select(select(select(32.0, 64.0, stiff_post_p), 12.0, any_def_p), select(select(96.0, 128.0, stiff_post_p), 24.0, any_def_p), other_inv_m == 0.0) * m_eff_p * inv_dt2;
          let jx = select(1.0, -1.0, is_b) * n_ba;
${cfg.splitOrigins ? `          let span = (yb_w - ya_w) - rel_ab;
          let midpoint = select(ya_w, yb_w, is_b) + select(0.5, -0.5, is_b) * span;
          let arm = midpoint - q_rot(p_gs.quat, y_com_p);` :
`          let p_mid_p = 0.5 * ((wa_o + ya_w) + (wb_o + yb_w));
          let arm = p_mid_p - x_com_gs;`}
          let r_arm_p = select(arm, vec3f(0.), is_spin_lock_p);
          let jt = cross(r_arm_p, jx);

          // Always include active/resting row stiffness in Hessian so body pivots cleanly without sinking into supports!
          H_xx_p = H_xx_p + k_post * outer3(jx, jx);
          H_xt_p = H_xt_p + k_post * outer3(jx, jt);
          H_tt_p = H_tt_p + k_post * outer3(jt, jt);

          if (gap_raw < -tol_p) {
            has_overlap = true;
            let fn_p = k_post * share_p * (gap_raw + 0.5 * tol_p);
            g_x_p = g_x_p + fn_p * jx;
            g_t_p = g_t_p + fn_p * jt;
          }
        }
      }${hasJoints && !axisOnly ? ` else if (p_kind == 1u) {
        // Hold bilateral joint anchors & axes tight during coupled contact post-stabilization!
        let is_b = ((item >> 29u) & 1u) != 0u;
        let j_idx = item & 0x1fffffffu;
        let jb = JOINT_OFF_V4 + j_idx * 10u;
        let j_hdr = bitcast<vec4<i32>>(scene_tables[jb + 0u]);
        let j_type = u32(j_hdr.z);
        let j_flags = u32(j_hdr.w);
        let in_tree_p = (j_flags & 8u) != 0u;
        let world_pinned_p = ((st.info.w >> 17u) & 1u) != 0u;
        if (in_tree_p${axisTrees ? '' : ' && !world_pinned_p'}) {
          // Non-pinned tree bodies (06 car, 07 stretched_toy, 10 chain) are projected exactly by solve_articulated_trees!
          continue;
        }
        let pa_loc = scene_tables[jb + 1u].xyz;
        let L_rest = scene_tables[jb + 1u].w;
        let pb_loc = scene_tables[jb + 2u].xyz;

        var qa = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        var xa = pa_loc;
        if (j_hdr.x >= 0) {
          let ai = u32(j_hdr.x);
          let pa_p = poses_curr[ai];
          qa = pa_p.quat;
          xa = body_world_pos(pa_p) + q_rot(qa, map_phi(body_props(ai).info.y & 0xffu, pa_loc, pa_p.s));
        }
        var qb = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        var xb = pb_loc;
        if (j_hdr.y >= 0) {
          let b_id = u32(j_hdr.y);
          let pb_p = poses_curr[b_id];
          qb = pb_p.quat;
          xb = body_world_pos(pb_p) + q_rot(qb, map_phi(body_props(b_id).info.y & 0xffu, pb_loc, pb_p.s));
        }
        let delta = xb - xa;
        let sgn = select(-1.0, 1.0, is_b);
        let kp_j = 800.0 * m_inv_h2;
        let ka_j = 800.0 * I_iso_p;
        let r_j = select(xa - x_com_gs, xb - x_com_gs, is_b);

        if (j_type == 0u || j_type == 1u || j_type == 2u) {
          if (length(delta) > 5e-6) { has_overlap = true; }
          let axes_p = array<vec3<f32>, 3>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
          let d_arr = array<f32, 3>(delta.x, delta.y, delta.z);
          for (var d = 0u; d < 3u; d = d + 1u) {
            let jx = sgn * axes_p[d];
            let jt = cross(r_j, jx);
            g_x_p = g_x_p + (kp_j * d_arr[d]) * jx;
            g_t_p = g_t_p + (kp_j * d_arr[d]) * jt;
            H_xx_p = H_xx_p + kp_j * outer3(jx, jx);
            H_xt_p = H_xt_p + kp_j * outer3(jx, jt);
            H_tt_p = H_tt_p + kp_j * outer3(jt, jt);
          }
          if (j_type == 2u) {
            let p1 = q_rot(qa, scene_tables[jb + 5u].xyz);
            let p2 = q_rot(qa, scene_tables[jb + 6u].xyz);
            let ub = q_rot(qb, scene_tables[jb + 4u].xyz);
            let jt1 = sgn * cross(ub, p1);
            let jt2 = sgn * cross(ub, p2);
            g_t_p = g_t_p + (ka_j * dot(p1, ub)) * jt1 + (ka_j * dot(p2, ub)) * jt2;
            H_tt_p = H_tt_p + ka_j * (outer3(jt1, jt1) + outer3(jt2, jt2));
          }
        } else if (j_type == 3u) {
          let p1 = q_rot(qa, scene_tables[jb + 5u].xyz);
          let p2 = q_rot(qa, scene_tables[jb + 6u].xyz);
          let c1_s = dot(p1, delta);
          let c2_s = dot(p2, delta);
          if (abs(c1_s) + abs(c2_s) > 1e-6) { has_overlap = true; }
          let jx1 = sgn * p1; let jt1 = cross(r_j, jx1);
          let jx2 = sgn * p2; let jt2 = cross(r_j, jx2);
          g_x_p = g_x_p + (kp_j * c1_s) * jx1 + (kp_j * c2_s) * jx2;
          g_t_p = g_t_p + (kp_j * c1_s) * jt1 + (kp_j * c2_s) * jt2;
          H_xx_p = H_xx_p + kp_j * (outer3(jx1, jx1) + outer3(jx2, jx2));
          H_xt_p = H_xt_p + kp_j * (outer3(jx1, jt1) + outer3(jx2, jt2));
          H_tt_p = H_tt_p + kp_j * (outer3(jt1, jt1) + outer3(jt2, jt2));
        } else if (j_type == 4u && (j_flags & 2u) == 0u) {
          let d_len = length(delta);
          let err = d_len - L_rest;
          if (abs(err) > 1e-6 && d_len > 1e-8) {
            has_overlap = true;
            let dir = delta / d_len;
            let jx = sgn * dir;
            let jt = cross(r_j, jx);
            g_x_p = g_x_p + (kp_j * err) * jx;
            g_t_p = g_t_p + (kp_j * err) * jt;
            H_xx_p = H_xx_p + kp_j * outer3(jx, jx);
            H_xt_p = H_xt_p + kp_j * outer3(jx, jt);
            H_tt_p = H_tt_p + kp_j * outer3(jt, jt);
          }
        }
      }` : ''}
    }

    if (rl > 1u) {
${laneSumsWgsl(maxLanes, 'rl', { mats: ['H_xx_p', 'H_xt_p', 'H_tt_p'], vecs: ['g_x_p', 'g_t_p'], anys: ['has_overlap'] }, '      ')}
    }
${axisTrees ? `    if (((st.info.w >> 27u) & 3u) != 0u) {
      // A connected body with no local overlap still contributes
      // inertia to the post correction of its neighbours.
      if (lane == 0u) { axis_store(bi, AxisBlock(H_xx_p,H_xt_p,H_tt_p,0.85*g_x_p,0.85*g_t_p)); }
      return;
    }` : ''}
    ${skipPost('has_overlap', 'hi != 0xffffffffu')}

    // Resolve post-stabilization contact/joint overlap purely in 6-DOF rigid frame (dx_p, dth_p),
    // holding internal elastic strain p_gs.s fixed at its dynamic KKT equilibrium so zero artificial
    // Neo-Hookean potential energy is ever injected after velocity recovery!
    let f6_p = chol6_body(H_xx_p, H_xt_p, H_tt_p, m_inv_h2, min_I_h2);
    let sol_p = chol6_solve(f6_p, -g_x_p, -g_t_p);
    var dx_p = sol_p[0] * 0.85;
    var dth_p = sol_p[1] * 0.85;

    let max_dx_p = max(0.35 * st.bbox_h_feat.w, 1e-4);
    if (length(dx_p) > max_dx_p) { dx_p = dx_p * (max_dx_p / length(dx_p)); }
    if (length(dth_p) > 0.12) { dth_p = dth_p * (0.12 / length(dth_p)); }

${cfg.layerProjection ? `    let scale = layer_scale(poses_prev[bi], poses_pred[bi], dx_p, dth_p, st.bbox_c_r.w);
    dx_p *= scale;
    dth_p *= scale;
` : ''}    let q_post = q_norm(q_mul(q_from_rotvec(dth_p), p_gs.quat));
    let s_post = p_gs.s;
    let y_com_post = y_com_p;
    let c_del_p = ${smallRigid || diagonalContacts ? '(p_gs.delta.xyz + dx_p) + (q_rot(p_gs.quat, y_com_p) - q_rot(q_post, y_com_post))' :
      '((x_com_gs + dx_p) - q_rot(q_post, y_com_post)) - p_gs.home.xyz'};
    ${smallRigid ? 'project_rigid(bi, p_gs, c_del_p, q_post, hi != 0xffffffffu);' :
      'poses_curr[bi] = BodyPose(p_gs.home, vec4<f32>(c_del_p, p_gs.delta.w), q_post, s_post);'}
    return;
  }

  // -------------------------------------------------------------------------
  // Dynamic Coupled (6 + m) x (6 + m) Primal AVBD Pass
  // -------------------------------------------------------------------------
  let pred = poses_pred[bi];
  let prev = poses_prev[bi];

  var H_xx = mat3x3<f32>(
    vec3<f32>(m_inv_h2, 0.0, 0.0),
    vec3<f32>(0.0, m_inv_h2, 0.0),
    vec3<f32>(0.0, 0.0, m_inv_h2)
  );
  var H_xt = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var H_tt: mat3x3<f32>;

  var g_x = vec3<f32>(0.0);
  var g_t = vec3<f32>(0.0);
${hasDeform ? `  var g_s = vec4<f32>(0.0);

  var E_x = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var E_t = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var H_ss = mat4x4<f32>(
    vec4<f32>(1.0, 0.0, 0.0, 0.0),
    vec4<f32>(0.0, 1.0, 0.0, 0.0),
    vec4<f32>(0.0, 0.0, 1.0, 0.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0)
  );
  var Ps_cols = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));` : ''}

  var y_com_cur = st.com_mass.xyz;
  var x_com_cur = vec3<f32>(0.0);
  var x_com_ref = vec3<f32>(0.0);
  let fast_spin = m_modes == 0u && abs(dot(pred.quat, prev.quat)) < 0.99875; // 0.1 rad

  if (m_modes == 0u) {
    let rc_cur = q_rot(pose.quat, y_com_cur);
    let rc_pred = q_rot(pred.quat, y_com_cur);
    x_com_cur = body_world_pos(pose) + rc_cur;
    x_com_ref = ${localStep ? 'pred.delta.xyz' : 'body_world_pos(pred)'} + rc_pred;
    let dx_inert = (pose.delta.xyz - pred.delta.xyz) + (rc_cur - rc_pred);
    let dth_inert = q_diff_world(pose.quat, pred.quat);

    let q_wp = q_mul(select(pose.quat, pred.quat, fast_spin), st.q_principal);
    let R_wp = q_to_mat(q_wp);
    let Ip_h2 = st.eig_mu.xyz * inv_dt2;
    H_tt = Ip_h2.x * outer3(R_wp[0], R_wp[0]) + Ip_h2.y * outer3(R_wp[1], R_wp[1]) + Ip_h2.z * outer3(R_wp[2], R_wp[2]);

    // On a support tree the known normal reactions already balance
    // this part of the inertial residual. Cancel it analytically.
    g_x = m_inv_h2 * ${support ? '(dx_inert + balance_step[bi])' : 'dx_inert'};
    g_t = H_tt * dth_inert;
  }${hasDeform ? ` else {
    // Use the same time weights as the predictor and rate recovery.
    // Backward Euler for damped modes also damps unresolved stiff
    // oscillations. Coupled undamped modes retain their Newmark weights.
    let arch_id = st.info.z - 1u;
    let dk_f = eval_deform_sweep_fused(arch_id, mode_group, m_modes, mass, pose.s, prev.s);
    let y_com_pred = eval_deform_y_com(arch_id, mode_group, m_modes, pred.s);
    y_com_cur = dk_f.y_com;
    Ps_cols[0] = dk_f.Ps0; Ps_cols[1] = dk_f.Ps1; Ps_cols[2] = dk_f.Ps2; Ps_cols[3] = dk_f.Ps3;

    let rc_cur = q_rot(pose.quat, dk_f.y_com);
    let rc_pred = q_rot(pred.quat, y_com_pred);
    x_com_cur = body_world_pos(pose) + rc_cur;
    x_com_ref = ${localStep ? 'pred.delta.xyz' : 'body_world_pos(pred)'} + rc_pred;
    let dx_inert = (pose.delta.xyz - pred.delta.xyz) + (rc_cur - rc_pred);
    let dth_inert = q_diff_world(pose.quat, pred.quat);
    let ds_inert = pose.s - pred.s;

    let R = q_to_mat(pose.quat);
    let RI = R * dk_f.I_com;
    let RT = transpose(R);
    H_tt = inv_dt2 * (RI * RT);

    let has_modal_damp = ${singleDampedMap ? 'true' : 'dot(st.sp_d, vec4<f32>(1.0)) > 0.0'};
    let nm_beta = select(0.262, 1.0, has_modal_damp);
    let nm_gamma = select(0.512, 1.0, has_modal_damp);
    let nm_gb = nm_gamma / nm_beta;
    H_ss = (nm_gb * inv_dt2) * dk_f.Mss_mid;

    let Hs_raw = array<vec3<f32>, 4>(dk_f.Hs0, dk_f.Hs1, dk_f.Hs2, dk_f.Hs3);
    for (var k = 0u; k < ${modeCount}; k = k + 1u) {
      let hc_w = R * (Hs_raw[k] - cross(dk_f.y_com, Ps_cols[k]));
      E_t[k] = inv_dt2 * hc_w;
    }

    g_x = m_inv_h2 * dx_inert;
    let ds_arr = array<f32, 4>(ds_inert.x, ds_inert.y, ds_inert.z, ds_inert.w);
    g_t = H_tt * dth_inert;
    var gs_arr = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let Hss_ds = H_ss * ds_inert;
    gs_arr[0] = Hss_ds.x; gs_arr[1] = Hss_ds.y; gs_arr[2] = Hss_ds.z; gs_arr[3] = Hss_ds.w;
    for (var k = 0u; k < ${modeCount}; k = k + 1u) {
      g_t = g_t + E_t[k] * ds_arr[k];
      gs_arr[k] = gs_arr[k] + dot(E_t[k], dth_inert);
    }

${cfg.freeStretch ? `    if (free_stretch(st)) {
      // Discrete gradient plus inertia, with the metric held fixed
      // in the SPD tangent. Retain the off-axis inertia terms above.
      let g = map_mode_info(mode_group, 0u).xyz;
      let w = stretch_weights(st, g);
      let initial = stretch_start(st, g, w, prev.s.x);
      let sm0 = initial.x;
      let sm1 = stretch_mass(w, g, pose.s.x);
      let d = 0.5*(sm0+sm1);
      let r = initial.y;
      let ds = pose.s.x-prev.s.x;
      let fk = stretch_gradient(st, g, stretch_strain(2.0*g*prev.s.x), prev.s.x, ds, r);
      let j = d*inv_dt2/(0.5+0.5*r);
      g_s.x = j*(d*ds-sm0*pred.home.w) + fk.x + dot(E_t[0], dth_inert);
      H_ss[0][0] = j*d + fk.y;
    } else {` : ''}
${cfg.deformMaxB === 3 && cfg.deformMaxM === 1 ?
  '    let nh = eval_neohookean(arch_id, mode_group, m_modes, st.lame_vol.x, st.lame_vol.y, pose.s, 0u, 1u);' :
  `    var nh = eval_neohookean(arch_id, mode_group, m_modes, st.lame_vol.x, st.lame_vol.y, pose.s, lane, lanes);
    if (lanes > 1u) { nh = NeoHookeanEval(lane_sum4(nh.f_el, lanes), lane_sum4(nh.K_diag, lanes)); }`}
    let s_arr = array<f32, 4>(pose.s.x, pose.s.y, pose.s.z, pose.s.w);
    let s0_arr = array<f32, 4>(prev.s.x, prev.s.y, prev.s.z, prev.s.w);
    let smin_arr = array<f32, 4>(st.s_min.x, st.s_min.y, st.s_min.z, st.s_min.w);
    let smax_arr = array<f32, 4>(st.s_max.x, st.s_max.y, st.s_max.z, st.s_max.w);
    let spk_arr = array<f32, 4>(st.sp_k.x, st.sp_k.y, st.sp_k.z, st.sp_k.w);
    let spd_arr = array<f32, 4>(st.sp_d.x, st.sp_d.y, st.sp_d.z, st.sp_d.w);
    let spr_arr = array<f32, 4>(st.sp_rest.x, st.sp_rest.y, st.sp_rest.z, st.sp_rest.w);
    let fel_arr = array<f32, 4>(nh.f_el.x, nh.f_el.y, nh.f_el.z, nh.f_el.w);
    let knh_arr = array<f32, 4>(nh.K_diag.x, nh.K_diag.y, nh.K_diag.z, nh.K_diag.w);
    let mss_cur_d = array<f32, 4>(dk_f.Mss_cur_diag.x, dk_f.Mss_cur_diag.y, dk_f.Mss_cur_diag.z, dk_f.Mss_cur_diag.w);
    let mss_prev_d = array<f32, 4>(dk_f.Mss_prev_diag.x, dk_f.Mss_prev_diag.y, dk_f.Mss_prev_diag.z, dk_f.Mss_prev_diag.w);
    var hss_diag_add = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

    for (var k = 0u; k < ${modeCount}; k = k + 1u) {
      if ((driven_mask & (1u << k)) == 0u) {
        let m_kk = max(mss_cur_d[k], 1e-12);
        let dsk_step = s_arr[k] - s0_arr[k];
        // Discrete-gradient Christoffel force cancelling 1/2 dM/ds * sdot^2 identically!
        let f_christ = -0.5 * (mss_cur_d[k] - mss_prev_d[k]) * dsk_step * inv_dt2;
        let f_cons = fel_arr[k] - spk_arr[k] * (s_arr[k] - spr_arr[k]) + f_christ;
        let f_damp = -spd_arr[k] * dsk_step * inv_dt;

        // An algebraic shape offset has no inertial predictor. Keep its
        // Newmark spring weight even when the material uses backward Euler.
        let spring_weight = ${hasFreeParam
          ? 'select(nm_gamma, 0.52, has_modal_damp && ((st.info.w >> (23u + k)) & 1u) != 0u)'
          : 'nm_gamma'};
        gs_arr[k] = gs_arr[k] - spring_weight * f_cons - f_damp;
        hss_diag_add[k] = hss_diag_add[k] + spring_weight * (knh_arr[k] + spk_arr[k]) + spd_arr[k] * inv_dt;

        let k_stop = 80.0 * ${hasFreeParam ? 'select(m_kk, mass * st.bbox_h_feat.w * st.bbox_h_feat.w, (((st.info.w >> 23u) & 0xfu) & (1u << k)) != 0u)' : 'm_kk'} * inv_dt2;
        if (s_arr[k] < smin_arr[k]) {
          gs_arr[k] = gs_arr[k] + k_stop * (s_arr[k] - smin_arr[k]);
          hss_diag_add[k] = hss_diag_add[k] + k_stop;
        }
        if (s_arr[k] > smax_arr[k]) {
          gs_arr[k] = gs_arr[k] + k_stop * (s_arr[k] - smax_arr[k]);
          hss_diag_add[k] = hss_diag_add[k] + k_stop;
        }
      }
    }
    g_s = vec4<f32>(gs_arr[0], gs_arr[1], gs_arr[2], gs_arr[3]);
    H_ss[0][0] = H_ss[0][0] + hss_diag_add[0];
    H_ss[1][1] = H_ss[1][1] + hss_diag_add[1];
    H_ss[2][2] = H_ss[2][2] + hss_diag_add[2];
    H_ss[3][3] = H_ss[3][3] + hss_diag_add[3];
${cfg.freeStretch ? '    }' : ''}
  }` : ''}

  let inv_mass = pose.delta.w;
  let R_body = q_to_mat(pose.quat);
  let I_iso_h2 = (H_tt[0][0] + H_tt[1][1] + H_tt[2][2]) * 0.3333333;

  // -------------------------------------------------------------------------
  // Loop over all incident CSR constraints (Contacts, Spatial Joints, Couplings)
  // -------------------------------------------------------------------------
  let start = sm_off(bi);
  let deg = sm_deg(bi);
  let end = min(start + deg, MAX_ADJ_ITEMS);
  let rl = row_lanes(end - start, lanes);
  var has_swept_contact = false;
  if (lane != 0u) {
    H_xx = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    H_xt = H_xx;
    H_tt = H_xx;
    g_x = vec3<f32>(0.0);
    g_t = vec3<f32>(0.0);${hasDeform ? `
    g_s = vec4<f32>(0.0);
    H_ss = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var k = 0u; k < 4u; k = k + 1u) {
      E_x[k] = vec3<f32>(0.0);
      E_t[k] = vec3<f32>(0.0);
    }` : ''}
  }${hasFreeParam ? `
  // Unilateral couplings found idle in this sweep: own-body weights and (g, lambda, k). See the bound-aware solve below.
  var uni_n = 0u;
  var uni_w = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  var uni_glk = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));` : ''}

  for (var idx_csr = start + lane; idx_csr < end; idx_csr = idx_csr + rl) {
    let item = solver_ws[CSR_BASE_U32 + idx_csr];
    let kind = item >> 30u;

    if (kind == 0u) {
      // ==================== CONTACT ROW ====================
      let is_b = ((item >> 29u) & 1u) != 0u;
      let ci = item & 0x1fffffffu;
      let hb = ci * 5u;
      let cb = ci * 4u;

      let m_u = bitcast<vec4<u32>>(contacts_hot[hb + 0u]);
      let a = m_u.x;
      let b = m_u.y;
      // Adjacent lanes may own opposite sides of their rows. Load
      // just the fields used from each endpoint without branching
      // and merging two complete BodyStatic records.
      let pose_a = poses_curr[a];
      let pose_b = poses_curr[b];
      let st_a = body_props(a);
      let st_b = body_props(b);
      let mg_a = st_a.info.y & 0xffu;
      let mg_b = st_b.info.y & 0xffu;

      let h1 = contacts_hot[hb + 1u];
      let h2 = contacts_hot[hb + 2u];
      let h3 = contacts_hot[hb + 3u];
      let h4 = contacts_hot[hb + 4u];

      let c0 = contacts_cold[cb + 0u];
      let c1 = contacts_cold[cb + 1u];
      let c2 = contacts_cold[cb + 2u];
      let c3 = contacts_cold[cb + 3u];

      let n_ba = h2.xyz;
      let mu = h2.w;
      let t1 = h3.xyz;
      let t2 = cross(n_ba, t1);
      void_c3(h1.x);

      let balanced = ${support ? '(m_u.w & SUPPORT_ROW) != 0u' : 'false'};
      let base_n = select(0.0, h1.w, balanced);
      let lam_n = h4.x + base_n;
      let lam_t = vec2<f32>(h4.y, h4.z);
      let pen_k = h4.w;
      let pen_kt = c3.w;
      let g_ref = c1.w;

      let is_swept_c = (m_u.w & 1u) != 0u;
      let is_spin_lock_c = (m_u.w & 8u) != 0u;
      if (is_swept_c) { has_swept_contact = true; }
      let prev_a = poses_prev[a];
      let prev_b = poses_prev[b];
      let qa_c = select(pose_a.quat, prev_a.quat, is_spin_lock_c);
      let qb_c = select(pose_b.quat, prev_b.quat, is_spin_lock_c);
      let rel_origin_ab = body_rel_pos(pose_a, pose_b);
      let ya_w = q_rot(qa_c, map_phi(mg_a, c0.xyz, pose_a.s));
      let yb_w = q_rot(qb_c, map_phi(mg_b, c1.xyz, pose_b.s));
      let delta_x_ab = rel_origin_ab + ya_w - yb_w;

      let is_avbd_post = (pass_x & 2048u) != 0u;
      let s_pair_c = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
${
        hasFreeParam
          ? `      var fp_shift = 0.0;
      var fp_dk = vec4<f32>(0.0);
      if ((((st_a.info.w | st_b.info.w) >> 19u) & 0xfu) != 0u) {
        let t_fp = params.time + params.dt;
        let fp_a = free_param_row(st_a, pose_a.s, free_param_s_ref(st_a, poses_pred[a].s, prev_a.s), c0.xyz, t_fp, !is_b);
        let fp_b = free_param_row(st_b, pose_b.s, free_param_s_ref(st_b, poses_pred[b].s, prev_b.s), c1.xyz, t_fp, is_b);
        fp_shift = fp_a.shift + fp_b.shift;
        fp_dk = select(fp_a.dk, fp_b.dk, is_b);
      }
`
          : ''
      }      var gap_raw = dot(n_ba, delta_x_ab)${hasFreeParam ? ' + fp_shift' : ''};
      if ((m_u.w & TURNING_PLANE) != 0u) {
        gap_raw = h3.w + dot(n_ba, turning_displacement(pose_a, pose_b, poses_pred[a], poses_pred[b],
            st_a.com_mass.xyz, st_b.com_mass.xyz, h1.xyz));
      }
      var Cn = gap_raw + select(abs(g_ref), max(g_ref, 0.0), is_avbd_post);
${support ? `      var motion = vec3f(0);
      if (balanced) {
        motion = witness_step(pose_a, pose_b, prev_a, prev_b, c0.xyz, c1.xyz);
        Cn = dot(n_ba, motion - (support_motion[a] - support_motion[b]));
      }` : ''}

      // Frozen shared world witness p_star (RESEARCH_NOTES §7.1: zero non-conservative Jacobian curl!)
      let sign_body = select(1.0, -1.0, is_b);
${localStep ? `      let com_delta = select(x_com_ref, pose.delta.xyz + q_rot(pose.quat, y_com_cur), (m_u.w & 16u) != 0u);
      let r_arm = select(home_difference(pose_a.home.xyz, pose.home.xyz) + (h1.xyz - com_delta), vec3f(0.0), is_spin_lock_c);`
    : `      let p_star_frozen = pose_a.home.xyz + h1.xyz;
      let x_com_arm = select(x_com_ref, x_com_cur, (m_u.w & 16u) != 0u);
      let r_arm = select(p_star_frozen - x_com_arm, vec3<f32>(0.0), is_spin_lock_c);`}
      let X_my = select(c0.xyz, c1.xyz, is_b);
      void_c3(I_iso_h2);

      let m_eff_row = 1.0 / max(c0.w, 1e-9);
      let fn_change = min(-base_n, h4.x + pen_k * Cn);
      let fn_tot = base_n + fn_change;
      let has_motor_row = ((st_a.info.w | st_b.info.w) & 0x40000u) != 0u;
      let is_spawn_ov_row = (params.counts1.y == 0u || length(params.gravity.xyz) < 1e-4 || params.counts0.y > 50u) && !has_motor_row && (g_ref < -0.10 * s_pair_c) && (lam_n == 0.0);
      let kn_eff = select(
        select(pen_k, min(pen_k, 0.5 * m_eff_row * inv_dt2), fn_tot == 0.0 && Cn >= ${rigidContacts ? 0.002 : 0.015} * s_pair_c),
        0.0,
        fn_tot == 0.0 && is_spawn_ov_row
      );

      if (fn_tot < 0.0 || kn_eff > 0.0) {
        let jx = sign_body * n_ba;
        let jt = cross(r_arm, jx);
        g_x = g_x + fn_change * jx;
        g_t = g_t + fn_change * jt;
        H_xx = H_xx + kn_eff * outer3(jx, jx);
        H_xt = H_xt + kn_eff * outer3(jx, jt);
        H_tt = H_tt + kn_eff * outer3(jt, jt);
${hasDeform ? `
        if (m_modes > 0u) {
          var gs_add = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
          var j_s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
          for (var k = 0u; k < ${modeCount}; k = k + 1u) {
            if ((driven_mask & (1u << k)) == 0u) {
              let uk_rel = R_body * (map_U_col(mode_group, k, X_my, pose.s) - inv_mass * Ps_cols[k]);
              let jsk = dot(jx, uk_rel)${hasFreeParam ? ' + fp_dk[k]' : ''};
              j_s[k] = jsk;
              gs_add[k] = fn_tot * jsk;
              if (fn_tot < 0.0) {
                E_x[k] = E_x[k] + (kn_eff * jsk) * jx;
                E_t[k] = E_t[k] + (kn_eff * jsk) * jt;
              }
            }
          }
          g_s = g_s + vec4<f32>(gs_add[0], gs_add[1], gs_add[2], gs_add[3]);
          let jsv = vec4<f32>(j_s[0], j_s[1], j_s[2], j_s[3]);
          H_ss = H_ss + kn_eff * mat4x4<f32>(jsv * jsv.x, jsv * jsv.y, jsv * jsv.z, jsv * jsv.w);
        }` : ''}
      }

      // Isotropic 2D Coulomb Friction on rest-space stick anchor (XA_stick = c2.xyz, XB_stick = c3.xyz)
      let on_prog = (((st_a.info.w | st_b.info.w) & 0x1ffffu) != 0u) || ((((st_a.info.y | st_b.info.y) >> 24u) & 0xffu) != 0u);
      let has_motor_c = ((st_a.info.w | st_b.info.w) & 0x40000u) != 0u;
      let free_wheel_c = ((st_a.info.w & 0x60000u) == 0x40000u) || ((st_b.info.w & 0x60000u) == 0x40000u);
${dampedElastic ? '      let damped_patch = any(st_a.sp_d + st_b.sp_d > vec4f(0));' : ''}
${rigidContacts ? `      // A new contact has no pressure history. Estimate the load by
      // solving its scalar normal spring against the effective inverse
      // mass, including the lever arms. This supplies a friction disk
      // on the first sweep without applying the full penalty force,
      // including when a moving boundary brings a fresh patch into play.
      let load = max(0., -pen_k * Cn / (1. + pen_k * c0.w * params.dt * params.dt));
      let f_max = mu * select(abs(lam_n), load, lam_n == 0.);` :
      `      let f_max = mu * select(abs(lam_n), abs(fn_tot), (on_prog || ${dampedElastic ? 'damped_patch || ' : ''}(has_motor_c && !free_wheel_c)) && lam_n == 0.0);`}
      if (!is_avbd_post && f_max > 1e-12) {
        let ya_st = q_rot(qa_c, map_phi(mg_a, c2.xyz, pose_a.s));
        let yb_st = q_rot(qb_c, map_phi(mg_b, c3.xyz, pose_b.s));
        let d_stick_ab = ${diagonalContacts ? 'stick_residual(rel_origin_ab + ya_st - yb_st, prev_a, prev_b, mg_a, mg_b, c2.xyz, c3.xyz)' :
          support ? 'select(rel_origin_ab + ya_st - yb_st, motion, balanced)' : 'rel_origin_ab + ya_st - yb_st'};
        let Ct = vec2<f32>(dot(t1, d_stick_ab), dot(t2, d_stick_ab));
        let kt_cap = pen_kt;

        let ft_raw = lam_t + kt_cap * Ct;
        let ft_len = length(ft_raw);
        var ratio = 1.0;
        if (ft_len > f_max) {
          ratio = select(0.0, f_max / ft_len, ft_len > 1e-20);
        }
        let ft_proj = ft_raw * ratio;
        // Outside the disk the projection has eigenvalues 0 (radial)
        // and ratio (transverse). Blend their mean back to the sticking
        // stiffness near the rim. The projected force is unchanged.
        let kt_eff = ${smallRigid ? 'kt_cap * ratio * mix(0.5, 1., smoothstep(0., 1., ratio))' :
          drivenBoundary ? 'kt_cap * ratio' : dampedElastic ? 'kt_cap * max(0.10, ratio)' :
          'select(kt_cap, kt_cap * ratio, has_motor_c || (on_prog && ((m_u.w & 4u) != 0u || abs(lam_n) > 0.0 || abs(fn_tot) > 0.0)))'};

        let jx1 = sign_body * t1;
        let jt1 = cross(r_arm, jx1);
        let jx2 = sign_body * t2;
        let jt2 = cross(r_arm, jx2);

        g_x = g_x + ft_proj.x * jx1 + ft_proj.y * jx2;
        g_t = g_t + ft_proj.x * jt1 + ft_proj.y * jt2;
        H_xx = H_xx + kt_eff * (outer3(jx1, jx1) + outer3(jx2, jx2));
        H_xt = H_xt + kt_eff * (outer3(jx1, jt1) + outer3(jx2, jt2));
        H_tt = H_tt + kt_eff * (outer3(jt1, jt1) + outer3(jt2, jt2));
${hasDeform ? `
        if (m_modes > 0u) {
          let X_st_my = select(c2.xyz, c3.xyz, is_b);
          var gs_f = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
          var js1 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
          var js2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
          for (var k = 0u; k < ${modeCount}; k = k + 1u) {
            if ((driven_mask & (1u << k)) == 0u) {
              let uk_st = R_body * (map_U_col(mode_group, k, X_st_my, pose.s) - inv_mass * Ps_cols[k]);
              let k1 = dot(jx1, uk_st);
              let k2 = dot(jx2, uk_st);
              js1[k] = k1;
              js2[k] = k2;
              gs_f[k] = ft_proj.x * k1 + ft_proj.y * k2;
              if (f_max > 1e-12) {
                E_x[k] = E_x[k] + kt_eff * (k1 * jx1 + k2 * jx2);
                E_t[k] = E_t[k] + kt_eff * (k1 * jt1 + k2 * jt2);
              }
            }
          }
          g_s = g_s + vec4<f32>(gs_f[0], gs_f[1], gs_f[2], gs_f[3]);
          let v1 = vec4<f32>(js1[0], js1[1], js1[2], js1[3]);
          let v2 = vec4<f32>(js2[0], js2[1], js2[2], js2[3]);
          H_ss = H_ss + kt_eff * (mat4x4<f32>(v1 * v1.x, v1 * v1.y, v1 * v1.z, v1 * v1.w) + mat4x4<f32>(v2 * v2.x, v2 * v2.y, v2 * v2.z, v2 * v2.w));
        }` : ''}

        // Undamped elastic rebounds use point friction alone.
        let any_modes_c = (((st_a.info.y | st_b.info.y) >> 8u) & 0xffu) != 0u;
        let world_pin_rot = (((st_a.info.w | st_b.info.w) >> 17u) & 1u) != 0u;
        if (!is_spin_lock_c && !world_pin_rot && (!has_motor_c || free_wheel_c) &&
            ${drivenBoundary ? '(!any_modes_c || on_prog)' : dampedElastic ? '!on_prog && (!any_modes_c || damped_patch)' : '!on_prog && !any_modes_c'}) {
          let s_pair_r = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
          let ra_dyn = select(1e10, st_a.bbox_c_r.w, pose_a.delta.w > 0.0);
          let rb_dyn = select(1e10, st_b.bbox_c_r.w, pose_b.delta.w > 0.0);
          let r_roll = min(min(ra_dyn, rb_dyn), select(4.0, 2.0, free_wheel_c) * s_pair_r);
${rigidContacts ? `          // Keep the rolling moment bounded as a support starts to
          // slide or its normal changes at an advancing edge.
          var r_patch = 0.09 * r_roll${drivenBoundary ? ' * mix(1.0, ratio, 0.5)' : ''};
          var kr_cap = 12.0 * min(kt_cap, 8.0 * m_eff_row * inv_dt2) * (r_patch * r_patch);` :
  `          var r_patch = select(0.06, 0.02, free_wheel_c) * r_roll;
          var kr_cap = select(12.0, 8.0, free_wheel_c) * kt_cap * (r_patch * r_patch);`}
          var tau_start = vec3f(0.0);
${dampedElastic ? `          if (damped_patch && any_modes_c) {
            let response = patch_response(st_a, st_b, pose_a.delta.w, pose_b.delta.w, lam_n, m_eff_row * inv_dt2);
            r_patch = response.x;
            kr_cap = response.y;
            tau_start = unpack_moment(m_u.w) * (f_max * r_patch);
          }` : ''}
          let tau_max = f_max * r_patch${smallRigid ? ' * (1.0 - 0.5 * (1.0 - ratio))' : ''};
          let dth_ab = q_diff_world(qa_c, prev_a.quat) - q_diff_world(qb_c, prev_b.quat);
          let tau_raw = tau_start + kr_cap * dth_ab;
          let tau_len = length(tau_raw);
          var tau_proj = tau_raw;
          var kr_eff = kr_cap;
          if (tau_len > tau_max && tau_len > 1e-24) {
            tau_proj = tau_raw * (tau_max / tau_len);
            if (${smallRigid ? 'true' : drivenBoundary ? 'free_wheel_c || on_prog' : dampedElastic ? 'free_wheel_c || damped_patch' : 'free_wheel_c'}) {
              kr_eff = kr_cap * (tau_max / tau_len);
            }
          }
          g_t = g_t + sign_body * tau_proj;
          H_tt[0][0] = H_tt[0][0] + kr_eff;
          H_tt[1][1] = H_tt[1][1] + kr_eff;
          H_tt[2][2] = H_tt[2][2] + kr_eff;
        }
      }
    }${hasJoints ? ` else if (kind == 1u) {
      // ==================== SPATIAL JOINT ====================
      let is_b = ((item >> 29u) & 1u) != 0u;
      let j_idx = item & 0x1fffffffu;
      let jb = JOINT_OFF_V4 + j_idx * 10u;
      let j_hdr = bitcast<vec4<i32>>(scene_tables[jb + 0u]);
      let j_type = u32(j_hdr.z);
      let j_flags = u32(j_hdr.w);
      let in_tree = (j_flags & 8u) != 0u;
${axisTrees ? `      // The reduced solve accounts for every hard reaction once.
      // Keep soft forces, motors and unilateral limits in the primal.
      if (in_tree && (j_flags & 7u) == 0u) { continue; }` : ''}

      let pa_loc = scene_tables[jb + 1u].xyz;
      let L_rest = scene_tables[jb + 1u].w;
      let pb_loc = scene_tables[jb + 2u].xyz;
      let lim_lo = scene_tables[jb + 2u].w;
      let axis_a_loc = scene_tables[jb + 3u].xyz;
      let lim_hi = scene_tables[jb + 3u].w;
      let axis_b_loc = scene_tables[jb + 4u].xyz;
      let sp_stiff = scene_tables[jb + 4u].w;
      let perp_a1_loc = scene_tables[jb + 5u].xyz;
      let sp_damp = scene_tables[jb + 5u].w;
      let perp_a2_loc = scene_tables[jb + 6u].xyz;
      let sp_rest = scene_tables[jb + 6u].w;
      let q_rel0 = scene_tables[jb + 7u];
      let ref_a_loc = scene_tables[jb + 8u].xyz;
      let mot_rate = scene_tables[jb + 8u].w;
      let ref_b_loc = scene_tables[jb + 9u].xyz;
      let mot_max = scene_tables[jb + 9u].w;

      var qa = vec4<f32>(1.0, 0.0, 0.0, 0.0);
      var xa = pa_loc;
      if (j_hdr.x >= 0) {
        let ai = u32(j_hdr.x);
        var pa_pose = pose;
        if (is_b) { pa_pose = poses_curr[ai]; }
        let mg_a = body_props(ai).info.y & 0xffu;
        qa = pa_pose.quat;
        xa = body_world_pos(pa_pose) + q_rot(qa, map_phi(mg_a, pa_loc, pa_pose.s));
      }
      var qb = vec4<f32>(1.0, 0.0, 0.0, 0.0);
      var xb = pb_loc;
      if (j_hdr.y >= 0) {
        let b_id = u32(j_hdr.y);
        var pb_pose = pose;
        if (!is_b) { pb_pose = poses_curr[b_id]; }
        let mg_b = body_props(b_id).info.y & 0xffu;
        qb = pb_pose.quat;
        xb = body_world_pos(pb_pose) + q_rot(qb, map_phi(mg_b, pb_loc, pb_pose.s));
      }

      let delta = xb - xa;
      let sgn = select(-1.0, 1.0, is_b);
      let r_my = select(xa - x_com_cur, xb - x_com_cur, is_b);

      let jdb = j_idx * 16u;
      // For in_tree joints, k_pos = 0 and k_ang = 0 so primal_body_sweep + solve_articulated_trees
      // forms the 100% exact coupled Newton-KKT step with zero phantom Gauss-Seidel force!
      let k_pos = select(jd_read(jdb + 8u), 0.0, in_tree);
      let k_ang = select(jd_read(jdb + 9u), 0.0, in_tree);
      let k_aux = jd_read(jdb + 10u);
      let k_mot = jd_read(jdb + 12u);

${axisOnly ? '' : `      // 1. Positional bilateral rows for ball (0), weld (1), hinge (2)
      if (j_type == 0u || j_type == 1u || j_type == 2u) {
        let lam_p = vec3<f32>(jd_read(jdb + 0u), jd_read(jdb + 1u), jd_read(jdb + 2u));
        let fp = lam_p + k_pos * delta;
        // SPD geometric tension stiffness on lever arm r_my
        let kg_tens = max(0.0, -dot(r_my, sgn * fp));
        if (kg_tens > 0.0) {
          H_tt = H_tt + mat3x3<f32>(vec3<f32>(kg_tens, 0.0, 0.0), vec3<f32>(0.0, kg_tens, 0.0), vec3<f32>(0.0, 0.0, kg_tens));
        }
        let axes = array<vec3<f32>, 3>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
        let fp_arr = array<f32, 3>(fp.x, fp.y, fp.z);
        for (var d = 0u; d < 3u; d = d + 1u) {
          let jx = sgn * axes[d];
          let jt = cross(r_my, jx);
          g_x = g_x + fp_arr[d] * jx;
          g_t = g_t + fp_arr[d] * jt;
          if (k_pos > 0.0) {
            H_xx = H_xx + k_pos * outer3(jx, jx);
            H_xt = H_xt + k_pos * outer3(jx, jt);
            H_tt = H_tt + k_pos * outer3(jt, jt);
          }${hasDeform ? `
          if (m_modes > 0u) {
            let X_anch = select(pa_loc, pb_loc, is_b);
            var gs_add = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            var j_s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            for (var k = 0u; k < ${modeCount}; k = k + 1u) {
              if ((driven_mask & (1u << k)) == 0u) {
                let uk_rel = R_body * (map_U_col(mode_group, k, X_anch, pose.s) - inv_mass * Ps_cols[k]);
                let jsk = dot(jx, uk_rel);
                j_s[k] = jsk;
                gs_add[k] = fp_arr[d] * jsk;
                if (k_pos > 0.0) {
                  E_x[k] = E_x[k] + (k_pos * jsk) * jx;
                  E_t[k] = E_t[k] + (k_pos * jsk) * jt;
                }
              }
            }
            g_s = g_s + vec4<f32>(gs_add[0], gs_add[1], gs_add[2], gs_add[3]);
            if (k_pos > 0.0) {
              let jsv = vec4<f32>(j_s[0], j_s[1], j_s[2], j_s[3]);
              H_ss = H_ss + k_pos * mat4x4<f32>(jsv * jsv.x, jsv * jsv.y, jsv * jsv.z, jsv * jsv.w);
            }
          }` : ''}
        }
      }

      // 2. Full 3-DOF relative orientation lock for weld (1) and slider (3)
      if (j_type == 1u || j_type == 3u) {
        let q_target_b = q_mul(qa, q_rel0);
        let c_rot = q_diff_world(qb, q_target_b);
        let lam_r = vec3<f32>(jd_read(jdb + 3u), jd_read(jdb + 4u), jd_read(jdb + 5u));
        let fr = lam_r + k_ang * c_rot;
        g_t = g_t + sgn * fr;
        if (k_ang > 0.0) {
          H_tt = H_tt + mat3x3<f32>(vec3<f32>(k_ang, 0.0, 0.0), vec3<f32>(0.0, k_ang, 0.0), vec3<f32>(0.0, 0.0, k_ang));
        }
      }

`}      // 3. Hinge (2): 2 tilt rows + 1D spring / limits / motor
      if (j_type == 2u) {
${axisOnly ? '' : `        let p1 = q_rot(qa, perp_a1_loc);
        let p2 = q_rot(qa, perp_a2_loc);
        let ub = q_rot(qb, axis_b_loc);
        let ct1 = dot(p1, ub);
        let ct2 = dot(p2, ub);
        let lam_t1 = jd_read(jdb + 3u);
        let lam_t2 = jd_read(jdb + 4u);
        let ft1 = lam_t1 + k_ang * ct1;
        let ft2 = lam_t2 + k_ang * ct2;
        let jt1 = sgn * cross(ub, p1);
        let jt2 = sgn * cross(ub, p2);
        g_t = g_t + ft1 * jt1 + ft2 * jt2;
        if (k_ang > 0.0) {
          H_tt = H_tt + k_ang * (outer3(jt1, jt1) + outer3(jt2, jt2));
        }

`}        if ((j_flags & 7u) != 0u) {
          let ha = compute_hinge_angle(qa, qb, axis_a_loc, ref_a_loc, ref_b_loc);
          let ang = ha.x;
          let ua = ha.yzw;
          let ang0 = jd_read(jdb + 11u);
          let dang = wrap_pi(ang - ang0);
          let jt_ax = sgn * ua;

          if ((j_flags & 2u) != 0u) {
            let err_cur = wrap_pi(ang - sp_rest);
            let err_0 = wrap_pi(ang0 - sp_rest);
            let err_eff = select(0.5 * (err_0 + err_cur), err_cur, sp_damp > 0.0);
            let tau_sp = sp_stiff * err_eff + sp_damp * (dang * inv_dt);
            let k_sp = select(0.5, 1.0, sp_damp > 0.0) * sp_stiff + sp_damp * inv_dt;
            g_t = g_t + tau_sp * jt_ax;
            H_tt = H_tt + k_sp * outer3(jt_ax, jt_ax);
          }

          if ((j_flags & 1u) != 0u) {
            let lam_lim = jd_read(jdb + 6u);
            if (ang < lim_lo) {
              let fl = min(0.0, lam_lim + k_aux * (ang - lim_lo));
              g_t = g_t + fl * jt_ax;
              H_tt = H_tt + k_aux * outer3(jt_ax, jt_ax);
            } else if (ang > lim_hi) {
              let fl = max(0.0, lam_lim + k_aux * (ang - lim_hi));
              g_t = g_t + fl * jt_ax;
              H_tt = H_tt + k_aux * outer3(jt_ax, jt_ax);
            }
          }

          if ((j_flags & 4u) != 0u) {
            let c_mot = dang - params.dt * mot_rate;
            let lam_m = jd_read(jdb + 7u);
            let fm_raw = lam_m + k_mot * c_mot;
            let fm = clamp(fm_raw, -mot_max, mot_max);
            let km_eff = select(k_mot * (mot_max / max(abs(fm_raw), 1e-12)), k_mot, abs(fm_raw) <= mot_max);
            g_t = g_t + fm * jt_ax;
            H_tt = H_tt + km_eff * outer3(jt_ax, jt_ax);
          }
        }
      }

      // 4. Slider (3): 2 transverse positional rows + axial spring / limits / motor
      if (j_type == 3u) {
        let ua = q_rot(qa, axis_a_loc);
        let p1 = q_rot(qa, perp_a1_loc);
        let p2 = q_rot(qa, perp_a2_loc);
        let r_slider = xb - x_com_cur;

${axisOnly ? '' : `        let cp1 = dot(p1, delta);
        let cp2 = dot(p2, delta);
        let lam_p1 = jd_read(jdb + 0u);
        let lam_p2 = jd_read(jdb + 1u);
        let fp1 = lam_p1 + k_pos * cp1;
        let fp2 = lam_p2 + k_pos * cp2;

        let jx1 = sgn * p1; let jt1 = cross(r_slider, jx1);
        let jx2 = sgn * p2; let jt2 = cross(r_slider, jx2);
        g_x = g_x + fp1 * jx1 + fp2 * jx2;
        g_t = g_t + fp1 * jt1 + fp2 * jt2;
        if (k_pos > 0.0) {
          H_xx = H_xx + k_pos * (outer3(jx1, jx1) + outer3(jx2, jx2));
          H_xt = H_xt + k_pos * (outer3(jx1, jt1) + outer3(jx2, jt2));
          H_tt = H_tt + k_pos * (outer3(jt1, jt1) + outer3(jt2, jt2));
        }

`}        let u_val = dot(ua, delta);
        let jx_u = sgn * ua;
        let jt_u = cross(r_slider, jx_u);

        if ((j_flags & 2u) != 0u) {
          let u0 = jd_read(jdb + 11u);
          let f_sp = sp_stiff * (u_val - sp_rest) + sp_damp * ((u_val - u0) * inv_dt);
          let k_sp = sp_stiff + sp_damp * inv_dt;
          g_x = g_x + f_sp * jx_u;
          g_t = g_t + f_sp * jt_u;
          H_xx = H_xx + k_sp * outer3(jx_u, jx_u);
          H_xt = H_xt + k_sp * outer3(jx_u, jt_u);
          H_tt = H_tt + k_sp * outer3(jt_u, jt_u);
        }

        if ((j_flags & 1u) != 0u) {
          let lam_lim = jd_read(jdb + 6u);
          if (u_val < lim_lo) {
            let fl = min(0.0, lam_lim + k_aux * (u_val - lim_lo));
            g_x = g_x + fl * jx_u;
            g_t = g_t + fl * jt_u;
            H_xx = H_xx + k_aux * outer3(jx_u, jx_u);
            H_xt = H_xt + k_aux * outer3(jx_u, jt_u);
            H_tt = H_tt + k_aux * outer3(jt_u, jt_u);
          } else if (u_val > lim_hi) {
            let fl = max(0.0, lam_lim + k_aux * (u_val - lim_hi));
            g_x = g_x + fl * jx_u;
            g_t = g_t + fl * jt_u;
            H_xx = H_xx + k_aux * outer3(jx_u, jx_u);
            H_xt = H_xt + k_aux * outer3(jx_u, jt_u);
            H_tt = H_tt + k_aux * outer3(jt_u, jt_u);
          }
        }
        if ((j_flags & 4u) != 0u) {
          let slip = u_val - jd_read(jdb + 11u) - params.dt * mot_rate;
          let trial = jd_read(jdb + 7u) + k_mot * slip;
          let fm = clamp(trial, -mot_max, mot_max);
          let km = k_mot * min(1.0, mot_max / max(abs(trial), 1e-20));
          g_x += fm * jx_u;
          g_t += fm * jt_u;
          H_xx += km * outer3(jx_u, jx_u);
          H_xt += km * outer3(jx_u, jt_u);
          H_tt += km * outer3(jt_u, jt_u);
        }
      }

${axisOnly ? '' : `      // 5. Distance (4) & Cable (5)
      if (j_type == 4u || j_type == 5u) {
        let dist = length(delta);
        let dir = select(vec3<f32>(0.0, 0.0, 1.0), delta / dist, dist > 1e-8);
        let jx = sgn * dir;
        let jt = cross(r_my, jx);
        if (j_type == 4u) {
          if ((j_flags & 2u) != 0u) {
            let d0 = jd_read(jdb + 11u);
            let f_sp = sp_stiff * (dist - L_rest) + sp_damp * ((dist - d0) * inv_dt);
            let k_sp = sp_stiff + sp_damp * inv_dt;
            g_x = g_x + f_sp * jx; g_t = g_t + f_sp * jt;
            H_xx = H_xx + k_sp * outer3(jx, jx); H_xt = H_xt + k_sp * outer3(jx, jt); H_tt = H_tt + k_sp * outer3(jt, jt);
          } else {
            let lam_d = jd_read(jdb + 0u);
            let fd = lam_d + k_pos * (dist - L_rest);
            g_x = g_x + fd * jx; g_t = g_t + fd * jt;
            if (k_pos > 0.0) {
              H_xx = H_xx + k_pos * outer3(jx, jx); H_xt = H_xt + k_pos * outer3(jx, jt); H_tt = H_tt + k_pos * outer3(jt, jt);
            }
          }
        } else {
          let c_cab = dist - L_rest;
          let lam_c = jd_read(jdb + 0u);
          let fc = max(0.0, lam_c + k_pos * c_cab);
          if (fc > 0.0) {
            g_x = g_x + fc * jx; g_t = g_t + fc * jt;
            H_xx = H_xx + k_pos * outer3(jx, jx); H_xt = H_xt + k_pos * outer3(jx, jt); H_tt = H_tt + k_pos * outer3(jt, jt);
          }
        }
      }
`}    }${hasDeform ? ` else if (kind == 2u && m_modes > 0u) {
      // ==================== COORD COUPLING ====================
      let cc_idx = item & 0x3fffffffu;
      let cb = COUPLING_OFF_V4 + cc_idx * 4u;
      let hdr = bitcast<vec4<u32>>(scene_tables[cb + 0u]);
      let n_terms = hdr.x;
      let is_uni = hdr.y != 0u;
      let bias = bitcast<f32>(hdr.z);
      let bu = bitcast<vec4<u32>>(scene_tables[cb + 1u]);
      let cu = bitcast<vec4<u32>>(scene_tables[cb + 2u]);
      let wv = scene_tables[cb + 3u];

      let b_arr = array<u32, 4>(bu.x, bu.y, bu.z, bu.w);
      let c_arr = array<u32, 4>(cu.x, cu.y, cu.z, cu.w);
      let w_arr = array<f32, 4>(wv.x, wv.y, wv.z, wv.w);

      var g_val = bias;
      var my_w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
      for (var t = 0u; t < n_terms; t = t + 1u) {
        let b_t = b_arr[t];
        let k_t = c_arr[t];
        let s_vec = select(poses_curr[b_t].s, pose.s, b_t == bi);
        let sk = select(select(select(s_vec.x, s_vec.y, k_t == 1u), s_vec.z, k_t == 2u), s_vec.w, k_t == 3u);
        g_val = g_val + w_arr[t] * sk;
        if (b_t == bi) {
          my_w[k_t] = my_w[k_t] + w_arr[t];
        }
      }

      let lam_cc = cd_read(cc_idx * 2u + 0u);
      let k_cc = cd_read(cc_idx * 2u + 1u);
      let f_trial = lam_cc + k_cc * g_val;
      let f_cc = select(f_trial, min(0.0, f_trial), is_uni);

      if (!is_uni || f_trial < 0.0) {
        let jw = vec4<f32>(my_w[0], my_w[1], my_w[2], my_w[3]);
        g_s = g_s + f_cc * jw;
        H_ss = H_ss + k_cc * mat4x4<f32>(jw * jw.x, jw * jw.y, jw * jw.z, jw * jw.w);
      }${hasFreeParam ? ` else if (uni_n < 4u) {
        uni_w[uni_n] = vec4<f32>(my_w[0], my_w[1], my_w[2], my_w[3]);
        uni_glk[uni_n] = vec3<f32>(g_val, lam_cc, k_cc);
        uni_n = uni_n + 1u;
      }` : ''}
    }` : ''}` : ''}
  }

  if (rl > 1u) {
${laneSumsWgsl(maxLanes, 'rl', { mats: ['H_xx', 'H_xt', 'H_tt'], vecs: gradientTerms, anys: ['has_swept_contact'] }, '    ')}${hasDeform && !scalarMode && !twoModes ? `
    if (m_modes > 0u) {
      g_s = lane_sum4(g_s, rl);
      H_ss = mat4x4<f32>(lane_sum4(H_ss[0], rl), lane_sum4(H_ss[1], rl), lane_sum4(H_ss[2], rl),
        lane_sum4(H_ss[3], rl));
      for (var k = 0u; k < m_modes; k = k + 1u) {
        E_x[k] = lane_sum3(E_x[k], rl);
        E_t[k] = lane_sum3(E_t[k], rl);
      }
    }` : ''}
  }

  // -------------------------------------------------------------------------
  // Solve (6 + m) x (6 + m) Block-Cholesky System in Registers
  // -------------------------------------------------------------------------
${localStep ? '  if (lane != 0u) { return; }' : ''}
${axisTrees ? `  if (((st.info.w >> 27u) & 3u) != 0u) {
    if (lane == 0u) { axis_store(bi, AxisBlock(H_xx,H_xt,H_tt,g_x,g_t)); }
    return;
  }` : ''}
  let f6 = chol6_body(H_xx, H_xt, H_tt, m_inv_h2, min_I_h2);
  var dx_com = vec3<f32>(0.0);
  var dtheta = vec3<f32>(0.0);
  var ds_step = vec4<f32>(0.0);

  if (m_modes == 0u) {
    let sol = chol6_solve(f6, -g_x, -g_t);
    dx_com = sol[0];
    dtheta = sol[1];
  }${scalarMode ? ` else {
    // Eliminate the six rigid variables, project the one free mode
    // onto its stops, then back-substitute the actual bounded step.
    let u = chol6_solve(f6, -g_x, -g_t);
    dx_com = u[0];
    dtheta = u[1];
    if ((driven_mask & 1u) == 0u) {
      let v = chol6_solve(f6, E_x[0], E_t[0]);
      let pivot = H_ss[0][0] - (dot(E_x[0], v[0]) + dot(E_t[0], v[1]));
      let rhs = -g_s.x - (dot(E_x[0], dx_com) + dot(E_t[0], dtheta));
      // The subtraction can lose the last few bits under heavy load.
      let ds = rhs / max(pivot, max(1e-23, 1e-6 * H_ss[0][0]));
      ds_step.x = clamp(ds, st.s_min.x - pose.s.x, st.s_max.x - pose.s.x);
      dx_com -= v[0] * ds_step.x;
      dtheta -= v[1] * ds_step.x;
    }
  }` : twoModes ? ` else {
    let u = chol6_solve(f6, -g_x, -g_t);
    let vx = chol6_solve(f6, E_x[0], E_t[0]);
    let vy = chol6_solve(f6, E_x[1], E_t[1]);
    let a = H_ss[0][0] - (dot(E_x[0], vx[0]) + dot(E_t[0], vx[1]));
    let b = H_ss[1][0] - (dot(E_x[0], vy[0]) + dot(E_t[0], vy[1]));
    let c = H_ss[1][1] - (dot(E_x[1], vy[0]) + dot(E_t[1], vy[1]));
    let diag = max(vec2f(a, c), max(vec2f(1e-23), 1e-6 * vec2f(H_ss[0][0], H_ss[1][1])));
    let rhs = -g_s.xy - vec2f(dot(E_x[0], u[0]) + dot(E_t[0], u[1]),
                              dot(E_x[1], u[0]) + dot(E_t[1], u[1]));
    let locked = vec2<bool>((driven_mask & 1u) != 0u, (driven_mask & 2u) != 0u || m_modes < 2u);
    let lo = select(st.s_min.xy - pose.s.xy, vec2f(0), locked);
    let hi = select(st.s_max.xy - pose.s.xy, vec2f(0), locked);
    ${cfg.localLinks ? `let link = scene_tables[COUPLING_OFF_V4 + bi];
    let gap = link.z + dot(link.xy, pose.s.xy);
    let ds = solve_link2(vec3f(diag.x, b, diag.y), rhs, lo, hi, vec4f(link.xy, gap, link.w));` :
    'let ds = solve_box2(vec3f(diag.x, b, diag.y), rhs, lo, hi);'}
    ds_step = vec4f(ds, 0, 0);
    dx_com = u[0] - ds.x * vx[0] - ds.y * vy[0];
    dtheta = u[1] - ds.x * vx[1] - ds.y * vy[1];
  }` : hasDeform ? ` else {
    let u0 = chol6_solve(f6, -g_x, -g_t);
    var v_x = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var v_t = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    for (var k = 0u; k < m_modes; k = k + 1u) {
      if ((driven_mask & (1u << k)) == 0u) {
        let vk = chol6_solve(f6, E_x[k], E_t[k]);
        v_x[k] = vk[0];
        v_t[k] = vk[1];
      }
    }
    var S_arr = array<f32, 16>(
      H_ss[0][0], H_ss[1][0], H_ss[2][0], H_ss[3][0],
      H_ss[0][1], H_ss[1][1], H_ss[2][1], H_ss[3][1],
      H_ss[0][2], H_ss[1][2], H_ss[2][2], H_ss[3][2],
      H_ss[0][3], H_ss[1][3], H_ss[2][3], H_ss[3][3]
    );
    var rhs_s = array<f32, 4>(-g_s.x, -g_s.y, -g_s.z, -g_s.w);
    for (var j = 0u; j < m_modes; j = j + 1u) {
      rhs_s[j] = rhs_s[j] - (dot(E_x[j], u0[0]) + dot(E_t[j], u0[1]));
      for (var k = 0u; k < m_modes; k = k + 1u) {
        S_arr[j * 4u + k] = S_arr[j * 4u + k] - (dot(E_x[j], v_x[k]) + dot(E_t[j], v_t[k]));
      }
    }
    let S_mat = mat4x4<f32>(
      vec4<f32>(S_arr[0], S_arr[4], S_arr[8], S_arr[12]),
      vec4<f32>(S_arr[1], S_arr[5], S_arr[9], S_arr[13]),
      vec4<f32>(S_arr[2], S_arr[6], S_arr[10], S_arr[14]),
      vec4<f32>(S_arr[3], S_arr[7], S_arr[11], S_arr[15])
    );
    ds_step = solve_spd_4x4(S_mat, vec4<f32>(rhs_s[0], rhs_s[1], rhs_s[2], rhs_s[3]), m_modes, driven_mask);
    {
      // Active-set pass. The rigid update below is the Schur back-substitution of the coordinate step, so it must use the
      // coordinate step the body actually takes. Clamping a coordinate at its stop only after the coupled solve moves the
      // rigid DOFs as if the coordinate had gone through the stop: every sweep then pushes the contacts the wrong way and
      // the iteration diverges (linked_rings step 41: elastic ring on its stop, brass 1.2 / 2.7 / 6.1 / 26 m/s after
      // 7 / 12 / 16 / 24 dual iterations). So
      // (1) [free shape coordinates] a unilateral coupling that was idle but that this step would violate is put back in, and
      // (2) a coordinate the step would carry past a stop is pinned at the stop,
      // and the remaining coordinates are solved again.
      var S_w = S_arr;
      var rhs_w = array<f32, 4>(rhs_s[0], rhs_s[1], rhs_s[2], rhs_s[3]);
      var resolve = false;${hasFreeParam ? `
      for (var r = 0u; r < uni_n; r = r + 1u) {
        let w4 = uni_w[r];
        let glk = uni_glk[r];
        let f_after = glk.y + glk.z * (glk.x + dot(w4, ds_step));
        if (f_after < 0.0) {
          let wa = array<f32, 4>(w4.x, w4.y, w4.z, w4.w);
          let f_now = glk.y + glk.z * glk.x;
          for (var j = 0u; j < m_modes; j = j + 1u) {
            rhs_w[j] = rhs_w[j] - f_now * wa[j];
            for (var k = 0u; k < m_modes; k = k + 1u) {
              S_w[j * 4u + k] = S_w[j * 4u + k] + glk.z * wa[j] * wa[k];
            }
          }
          resolve = true;
        }
      }` : ''}
      var S_wm = S_mat;
      if (resolve) {
        S_wm = mat4x4<f32>(
          vec4<f32>(S_w[0], S_w[4], S_w[8], S_w[12]),
          vec4<f32>(S_w[1], S_w[5], S_w[9], S_w[13]),
          vec4<f32>(S_w[2], S_w[6], S_w[10], S_w[14]),
          vec4<f32>(S_w[3], S_w[7], S_w[11], S_w[15])
        );
        ds_step = solve_spd_4x4(S_wm, vec4<f32>(rhs_w[0], rhs_w[1], rhs_w[2], rhs_w[3]), m_modes, driven_mask);
      }
      let s_cur4 = array<f32, 4>(pose.s.x, pose.s.y, pose.s.z, pose.s.w);
      let lo4 = array<f32, 4>(st.s_min.x, st.s_min.y, st.s_min.z, st.s_min.w);
      let hi4 = array<f32, 4>(st.s_max.x, st.s_max.y, st.s_max.z, st.s_max.w);
      let ds0 = array<f32, 4>(ds_step.x, ds_step.y, ds_step.z, ds_step.w);
      var pin_mask = 0u;
      var pin_ds = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
      for (var k = 0u; k < m_modes; k = k + 1u) {
        if ((driven_mask & (1u << k)) != 0u) { continue; }
        let sn = s_cur4[k] + ds0[k];
        if (sn > hi4[k]) { pin_mask = pin_mask | (1u << k); pin_ds[k] = hi4[k] - s_cur4[k]; }
        else if (sn < lo4[k]) { pin_mask = pin_mask | (1u << k); pin_ds[k] = lo4[k] - s_cur4[k]; }
      }
      if (pin_mask != 0u) {
        var rhs2 = rhs_w;
        for (var j = 0u; j < m_modes; j = j + 1u) {
          for (var k = 0u; k < m_modes; k = k + 1u) {
            if ((pin_mask & (1u << k)) != 0u) { rhs2[j] = rhs2[j] - S_w[j * 4u + k] * pin_ds[k]; }
          }
        }
        let ds2 = solve_spd_4x4(S_wm, vec4<f32>(rhs2[0], rhs2[1], rhs2[2], rhs2[3]), m_modes, driven_mask | pin_mask);
        var ds2a = array<f32, 4>(ds2.x, ds2.y, ds2.z, ds2.w);
        for (var k = 0u; k < m_modes; k = k + 1u) {
          if ((pin_mask & (1u << k)) != 0u) { ds2a[k] = pin_ds[k]; }
        }
        ds_step = vec4<f32>(ds2a[0], ds2a[1], ds2a[2], ds2a[3]);
      }
    }
    let ds_a = array<f32, 4>(ds_step.x, ds_step.y, ds_step.z, ds_step.w);
    dx_com = u0[0];
    dtheta = u0[1];
    for (var k = 0u; k < m_modes; k = k + 1u) {
      dx_com = dx_com - v_x[k] * ds_a[k];
      dtheta = dtheta - v_t[k] * ds_a[k];
    }
  }` : ''}

  let step_travel = length(pred.delta.xyz - prev.delta.xyz);
  let max_dx = max(max(st.bbox_c_r.w, 0.01), select(1.5, 2.5, has_swept_contact) * step_travel);
  let dx_len = length(dx_com);
  if (dx_len > max_dx) { dx_com = dx_com * (max_dx / dx_len); }

${cfg.layerProjection ? `  if (!has_swept_contact) {
    let scale = layer_scale(prev, pred, dx_com, dtheta, st.bbox_c_r.w);
    dx_com *= scale;
    dtheta *= scale;
  }
` : ''}  let dt_len = length(dtheta);
  if (dt_len > 0.35) {
    dtheta = dtheta * (0.35 / dt_len);
    if (m_modes == 0u) {
      let L1_c = mat3x3<f32>(f6.l1_c0, f6.l1_c1, f6.l1_c2);
      dx_com = chol3_backward(L1_c, chol3_forward(L1_c, -g_x - H_xt * dtheta));
    }
  }

  let ds_len = length(ds_step)${cfg.freeStretch ? ' / select(1.0, stretch_scale(map_mode_info(mode_group, 0u).xyz), free_stretch(st))' : ''};
  if (ds_len > 0.25) { ds_step = ds_step * (0.25 / ds_len); }

  var q_new = q_norm(q_mul(q_from_rotvec(dtheta), pose.quat));
  if (has_swept_contact && fast_spin) {
    let turn = dtheta + q_diff_world(pose.quat, pred.quat);
    q_new = q_norm(q_mul(q_from_rotvec(turn), pred.quat));
  }
  // Prevent cumulative multi-sweep rotational impulse from crossing the quaternion pi branch cut in a single step!
  let tot_dth = q_diff_world(q_new, pred.quat);
  let tot_dth_len = length(tot_dth);
  if (tot_dth_len > 1.2) {
    q_new = q_norm(q_mul(q_from_rotvec(tot_dth * (1.2 / tot_dth_len)), pred.quat));
  }
  var s_new = pose.s + ds_step;
  if (m_modes > 0u) {
    if ((driven_mask & 1u) == 0u) { s_new.x = clamp(s_new.x, st.s_min.x, st.s_max.x); }
    if ((driven_mask & 2u) == 0u && m_modes >= 2u) { s_new.y = clamp(s_new.y, st.s_min.y, st.s_max.y); }
    if ((driven_mask & 4u) == 0u && m_modes >= 3u) { s_new.z = clamp(s_new.z, st.s_min.z, st.s_max.z); }
    if ((driven_mask & 8u) == 0u && m_modes >= 4u) { s_new.w = clamp(s_new.w, st.s_min.w, st.s_max.w); }
  }

  var y_com_new = st.com_mass.xyz;
${hasDeform ? `  if (m_modes > 0u) {
    y_com_new = eval_deform_y_com(st.info.z - 1u, mode_group, m_modes, s_new);
  }` : ''}
${localStep ? `  let c_new_delta = (pose.delta.xyz + dx_com) + (q_rot(pose.quat, y_com_cur) - q_rot(q_new, y_com_new));`
    : `  let x_com_new = x_com_cur + dx_com;
  let c_new_delta = (x_com_new - q_rot(q_new, y_com_new)) - pose.home.xyz;
  if (lane != 0u) { return; }`}
${checkCorrection && checkStretch ? `  // Relative to the material origin, F is a diagonal scaling.
  // R times the largest scale bounds the old radius. The largest
  // scale change times R bounds the additional material displacement.
  let scale = map_exp_diag(mode_group, pose.s);
  let change = abs(map_exp_diag(mode_group, s_new) - scale);
  let turn = length(dtheta) * max(scale.x, max(scale.y, scale.z));
  let stretch = max(change.x, max(change.y, change.z));
  let travel = length(c_new_delta - pose.delta.xyz) + st.bbox_c_r.w * (turn + stretch);
  if (has_swept_contact || travel > 0.003 * st.bbox_h_feat.w) {
    atomicStore(&repeat_sweep, 1u);
  }` : checkCorrection ? `  // Bound the correction anywhere on the body. Retain every
  // sweep during a crossing, even for the heavier endpoint.
  if (has_swept_contact || length(dx_com) + st.bbox_c_r.w * length(dtheta) > 0.002 * st.bbox_h_feat.w) {
    atomicStore(&repeat_sweep, 1u);
  }` : ''}
  poses_curr[bi] = BodyPose(
    pose.home,
    vec4<f32>(c_new_delta, pose.delta.w),
    q_new,
    s_new
  );
}`}`}

fn void_c3(_x: f32) {}

// ===========================================================================
// PARALLEL DUAL MULTIPLIER UPDATE + CURVED SDF CONTACT REFRESH
// pass_params.x bit 9 (512u) = refresh_curved_sdf
// ===========================================================================

@compute @workgroup_size(64)
fn dual_update_contacts(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  dual_contacts_fn(flat_id(wg, lid), pass_params.x);
}

fn dual_contacts_fn(ci: u32, pass_x: u32) {
${cfg.mixedHinges && !fuse ? '  if ((pass_x & 4096u) != 0u && solver_ws[3u] == 0u) { return; }\n' : ''}  let nc = solver_ws[0u];
  if (ci >= nc) { return; }

  let hb = ci * ${multiLaneRigid ? RIGID_STRIDE : 5}u;
  let m_u = ${multiLaneRigid ? 'contacts_hot[hb + 0u]' : 'bitcast<vec4<u32>>(contacts_hot[hb + 0u])'};
  if (m_u.x == 0u && m_u.y == 0u) {
    void_c3(f32(pass_x) + body_props(0).com_mass.w + ${multiLaneRigid || cfg.fixedMotion ? 'vels_pred[0].v.x' : 'scene_tables[0].x'} + poses_curr[0].home.x + poses_pred[0].home.x + poses_prev[0].home.x);
    return;
  }

${multiLaneRigid && !enableCurvedRefresh ? `  _ = update_rigid_dual(hb, m_u, true);
  return;` : `  let cb = ci * 4u;
  let a = m_u.x;
  let b = m_u.y;
${elasticSupport ? '  if (eliminated[a] || eliminated[b]) { return; }' : ''}
  let flags = m_u.w;
${rigidSupport || pointSupport ? '  if ((flags & CLOSED_SUPPORT) != 0u) { return; }' : ''}
${pairPosesWgsl(cfg)}
  let st_a = body_props(a);
  let st_b = body_props(b);
  let mg_a = st_a.info.y & 0xffu;
  let m_a = (st_a.info.y >> 8u) & 0xffu;
  let mg_b = st_b.info.y & 0xffu;
  let m_b = (st_b.info.y >> 8u) & 0xffu;

  var h1 = contacts_hot[hb + 1u];
  var h2 = contacts_hot[hb + 2u];
  var h3 = contacts_hot[hb + 3u];
  let h4 = contacts_hot[hb + 4u];

  var c0 = contacts_cold[cb + 0u];
  var c1 = contacts_cold[cb + 1u];
  let c2 = contacts_cold[cb + 2u];
  let c3 = contacts_cold[cb + 3u];

  var XA = c0.xyz;
  var XB = c1.xyz;
  var n_ba = h2.xyz;
  let mu = h2.w;
  var flags_cur = flags;
  let balanced = ${support ? '(flags & SUPPORT_ROW) != 0u' : 'false'};
  var lam_t = vec2<f32>(h4.y, h4.z);

${enableCurvedRefresh ? `  let ha_rf = st_a.bbox_h_feat.xyz;
  let hb_rf = st_b.bbox_h_feat.xyz;
  let min_arf = min(ha_rf.x, min(ha_rf.y, ha_rf.z));
  let mid_arf = (ha_rf.x + ha_rf.y + ha_rf.z) - min_arf - max(ha_rf.x, max(ha_rf.y, ha_rf.z));
  let min_brf = min(hb_rf.x, min(hb_rf.y, hb_rf.z));
  let mid_brf = (hb_rf.x + hb_rf.y + hb_rf.z) - min_brf - max(hb_rf.x, max(hb_rf.y, hb_rf.z));
  let thin_plate_rf = (min_arf < 0.12 * mid_arf) || (min_brf < 0.12 * mid_brf);
  let do_refresh = !balanced && (pass_x & 512u) != 0u && (flags & 1u) == 0u && (m_a + m_b) == 0u && !thin_plate_rf;
  if (do_refresh) {
    let t1 = params.time + params.dt;
    let s_pair_rf = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
    let eps_r = clamp(0.008 * s_pair_rf, 1e-6, 0.15 * s_pair_rf);
    let xa_w = body_world_pos(pose_a) + q_rot(pose_a.quat, map_phi(mg_a, XA, pose_a.s));
    let xb_w = body_world_pos(pose_b) + q_rot(pose_b.quat, map_phi(mg_b, XB, pose_b.s));
    let d_ab_old = xa_w - xb_w;
    let g_lin_old = dot(n_ba, d_ab_old);
    let slip_old = length(d_ab_old - g_lin_old * n_ba);
    let p_mid = 0.5 * (xa_w + xb_w);

    let Ya = q_rot_inv(pose_a.quat, p_mid - body_world_pos(pose_a));
    let X_qa = select(map_inverse(mg_a, Ya, pose_a.s), Ya, m_a == 0u);
    let vga = eval_shape_grad(st_a.info.x, X_qa, pose_a.s, t1);
    var Finv_a = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var gba = vga.yzw;
    if (m_a > 0u) {
      Finv_a = sdp_inv3(map_F(mg_a, X_qa, pose_a.s));
      gba = vec3<f32>(dot(Finv_a[0], gba), dot(Finv_a[1], gba), dot(Finv_a[2], gba));
    }
    let gwa = q_rot(pose_a.quat, gba);
    let la = length(gwa);
    let ign_a = 1.0 / max(la, 0.25);
    let da = vga.x * ign_a;
    let na_out = select(-n_ba, gwa / la, la > 1e-8);

    let Yb = q_rot_inv(pose_b.quat, p_mid - body_world_pos(pose_b));
    let X_qb = select(map_inverse(mg_b, Yb, pose_b.s), Yb, m_b == 0u);
    let vgb = eval_shape_grad(st_b.info.x, X_qb, pose_b.s, t1);
    var Finv_b = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var gbb = vgb.yzw;
    if (m_b > 0u) {
      Finv_b = sdp_inv3(map_F(mg_b, X_qb, pose_b.s));
      gbb = vec3<f32>(dot(Finv_b[0], gbb), dot(Finv_b[1], gbb), dot(Finv_b[2], gbb));
    }
    let gwb = q_rot(pose_b.quat, gbb);
    let lb = length(gwb);
    let ign_b = 1.0 / max(lb, 0.25);
    let db = vgb.x * ign_b;
    let nb_out = select(n_ba, gwb / lb, lb > 1e-8);

    // Check 4-point tetrahedral smoothness on BOTH bodies so C0 boolean creases NEVER snap to 1-sided raw AD normals!
    let tv0 = vec3<f32>( 0.57735026919,  0.57735026919,  0.57735026919) * eps_r;
    let tv1 = vec3<f32>( 0.57735026919, -0.57735026919, -0.57735026919) * eps_r;
    let tv2 = vec3<f32>(-0.57735026919,  0.57735026919, -0.57735026919) * eps_r;
    let tv3 = vec3<f32>(-0.57735026919, -0.57735026919,  0.57735026919) * eps_r;

    let da0 = eval_shape(st_a.info.x, X_qa + Finv_a * q_rot_inv(pose_a.quat, tv0), pose_a.s, t1) * ign_a;
    let da1 = eval_shape(st_a.info.x, X_qa + Finv_a * q_rot_inv(pose_a.quat, tv1), pose_a.s, t1) * ign_a;
    let da2 = eval_shape(st_a.info.x, X_qa + Finv_a * q_rot_inv(pose_a.quat, tv2), pose_a.s, t1) * ign_a;
    let da3 = eval_shape(st_a.info.x, X_qa + Finv_a * q_rot_inv(pose_a.quat, tv3), pose_a.s, t1) * ign_a;
    let ga_tet = (0.75 / max(eps_r, 1e-8)) * (da0 * (tv0 / eps_r) + da1 * (tv1 / eps_r) + da2 * (tv2 / eps_r) + da3 * (tv3 / eps_r));
    let smooth_a = (abs(1.0 - dot(ga_tet, ga_tet)) < 0.035) && abs(0.25 * (da0 + da1 + da2 + da3) - da) < 0.12 * eps_r;

    let db0 = eval_shape(st_b.info.x, X_qb + Finv_b * q_rot_inv(pose_b.quat, tv0), pose_b.s, t1) * ign_b;
    let db1 = eval_shape(st_b.info.x, X_qb + Finv_b * q_rot_inv(pose_b.quat, tv1), pose_b.s, t1) * ign_b;
    let db2 = eval_shape(st_b.info.x, X_qb + Finv_b * q_rot_inv(pose_b.quat, tv2), pose_b.s, t1) * ign_b;
    let db3 = eval_shape(st_b.info.x, X_qb + Finv_b * q_rot_inv(pose_b.quat, tv3), pose_b.s, t1) * ign_b;
    let gb_tet = (0.75 / max(eps_r, 1e-8)) * (db0 * (tv0 / eps_r) + db1 * (tv1 / eps_r) + db2 * (tv2 / eps_r) + db3 * (tv3 / eps_r));
    let smooth_b = (abs(1.0 - dot(gb_tet, gb_tet)) < 0.035) && abs(0.25 * (db0 + db1 + db2 + db3) - db) < 0.12 * eps_r;

    let n_cand = nb_out - na_out;
    let nc_len = length(n_cand);
    if (smooth_a && smooth_b && nc_len > 1.94 && dot(n_cand / nc_len, n_ba) > 0.92) {
      let n_old = n_ba;
      let t1_old = h3.xyz;
      let t2_old = cross(n_old, t1_old);
      let ft_w_old = lam_t.x * t1_old + lam_t.y * t2_old;

      n_ba = n_cand / nc_len;
${cfg.freeSliding ? `      if (mu == 0.0 && pose_a.delta.w == 0.0) { n_ba = -na_out; }
      if (mu == 0.0 && pose_b.delta.w == 0.0) { n_ba = nb_out; }
` : ''}      let s_pair = s_pair_rf;
      // Universal separation guard (§5): min(gap_SDF, g_lin) when tangential slip < 0.25 * s_pair
      let gap_refreshed = select(da + db, min(da + db, g_lin_old), slip_old < 0.25 * s_pair);
      var p_on_a = p_mid - clamp(da, -0.4 * s_pair, 0.4 * s_pair) * na_out;
      var p_on_b = p_mid - clamp(db, -0.4 * s_pair, 0.4 * s_pair) * nb_out;
      let proj_ab = dot(n_ba, p_on_a - p_on_b);
      let corr = 0.5 * (gap_refreshed - proj_ab) * n_ba;
      p_on_a = p_on_a + corr;
      p_on_b = p_on_b - corr;

      let Y_sa = q_rot_inv(pose_a.quat, p_on_a - body_world_pos(pose_a));
      let Y_sb = q_rot_inv(pose_b.quat, p_on_b - body_world_pos(pose_b));
      XA = select(map_inverse(mg_a, Y_sa, pose_a.s), Y_sa, m_a == 0u);
      XB = select(map_inverse(mg_b, Y_sb, pose_b.s), Y_sb, m_b == 0u);
      let p_new = 0.5 * (p_on_a + p_on_b);
      h1 = vec4<f32>(p_new - pose_a.home.xyz, h1.w);
      h2 = vec4<f32>(n_ba, mu);
      var t1_new = t1_old - dot(t1_old, n_ba) * n_ba;
      if (length(t1_new) < 1e-5) {
        let rv = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n_ba.x) > 0.85);
        t1_new = cross(n_ba, rv);
      }
      let t1_u = normalize(t1_new);
      let t2_u = cross(n_ba, t1_u);
      lam_t = vec2<f32>(dot(t1_u, ft_w_old), dot(t2_u, ft_w_old));
      h3 = vec4<f32>(t1_u, gap_refreshed);

      let pa_prev_w = body_world_pos(prev_a) + q_rot(prev_a.quat, map_phi(mg_a, XA, prev_a.s));
      let pb_prev_w = body_world_pos(prev_b) + q_rot(prev_b.quat, map_phi(mg_b, XB, prev_b.s));
      let param_rf = (((st_a.info.w >> 16u) & 1u) != 0u) || (((st_b.info.w >> 16u) & 1u) != 0u);
      let g_ref_new = select(min(dot(n_ba, pa_prev_w - pb_prev_w), 0.0), c1.w, param_rf);

      c0 = vec4<f32>(XA, c0.w);
      c1 = vec4<f32>(XB, g_ref_new);
      contacts_cold[cb + 0u] = c0;
      contacts_cold[cb + 1u] = c1;
      if ((flags & 4u) == 0u) {
        let drv_a_rf = (((st_a.info.y >> 24u) & 0xffu) != 0u) || ((st_a.info.w & 0xffffu) != 0u);
        let drv_b_rf = (((st_b.info.y >> 24u) & 0xffu) != 0u) || ((st_b.info.w & 0xffffu) != 0u);
        let d0_ab_rf = pa_prev_w - pb_prev_w;
        let d0_t_rf = d0_ab_rf - dot(d0_ab_rf, n_ba) * n_ba;
        let pa_st_rf = select(select(pa_prev_w - 0.5 * d0_t_rf, pa_prev_w, drv_a_rf), pb_prev_w, drv_b_rf && !drv_a_rf);
        let pb_st_rf = select(select(pb_prev_w + 0.5 * d0_t_rf, pa_prev_w, drv_a_rf), pb_prev_w, drv_b_rf && !drv_a_rf);
        let Ya_prev_r = q_rot_inv(prev_a.quat, pa_st_rf - body_world_pos(prev_a));
        let Yb_prev_r = q_rot_inv(prev_b.quat, pb_st_rf - body_world_pos(prev_b));
        let XA_st_new = select(select(map_inverse(mg_a, Ya_prev_r, prev_a.s), Ya_prev_r, m_a == 0u), XA, drv_a_rf);
        let XB_st_new = select(select(map_inverse(mg_b, Yb_prev_r, prev_b.s), Yb_prev_r, m_b == 0u), XB, drv_b_rf && !drv_a_rf);
        contacts_cold[cb + 2u] = vec4<f32>(XA_st_new, c2.w);
        contacts_cold[cb + 3u] = vec4<f32>(XB_st_new, c3.w);
      }
    }
  }` : `  void_c3(f32(pass_x) + c2.x + c3.x + scene_tables[0].x);`}

  let c2_cur = contacts_cold[cb + 2u];
  let c3_cur = contacts_cold[cb + 3u];
  let is_spin_lock_d = (flags_cur & 8u) != 0u;
  let qa_d = select(pose_a.quat, poses_prev[a].quat, is_spin_lock_d);
  let qb_d = select(pose_b.quat, poses_prev[b].quat, is_spin_lock_d);
  let rel_origin_ab = body_rel_pos(pose_a, pose_b);
  let ya_w = q_rot(qa_d, map_phi(mg_a, XA, pose_a.s));
  let yb_w = q_rot(qb_d, map_phi(mg_b, XB, pose_b.s));
  let delta_x_ab = rel_origin_ab + ya_w - yb_w;
${
    hasFreeParam
      ? `  var fp_shift_d = 0.0;
  if ((((st_a.info.w | st_b.info.w) >> 19u) & 0xfu) != 0u) {
    let t_fp = params.time + params.dt;
    fp_shift_d = free_param_row(st_a, pose_a.s, free_param_s_ref(st_a, poses_pred[a].s, poses_prev[a].s), XA, t_fp, false).shift
               + free_param_row(st_b, pose_b.s, free_param_s_ref(st_b, poses_pred[b].s, poses_prev[b].s), XB, t_fp, false).shift;
  }
`
      : ''
  }  var gap_raw = dot(n_ba, delta_x_ab)${hasFreeParam ? ' + fp_shift_d' : ''};
  let turning = (flags_cur & TURNING_PLANE) != 0u;
  if (turning) {
    gap_raw = h3.w + dot(n_ba, turning_displacement(pose_a, pose_b, poses_pred[a], poses_pred[b],
        st_a.com_mass.xyz, st_b.com_mass.xyz, h1.xyz));
  }
  let g_ref = c1.w;
  var Cn = gap_raw + abs(g_ref);
${support ? `  var motion = vec3f(0);
  if (balanced) {
    motion = witness_step(pose_a, pose_b, poses_prev[a], poses_prev[b], c0.xyz, c1.xyz);
    Cn = dot(n_ba, motion - (support_motion[a] - support_motion[b]));
  }` : ''}
  let base_n = select(0.0, h1.w, balanced);
  let lam_n = h4.x + base_n;
  var pen_k = h4.w;
  let k_max = c2_cur.w;

  let omega_d = 1.0;
  let residual_n = min(-base_n, h4.x + omega_d * pen_k * Cn);
  let lam_n_new = base_n + residual_n;

  let s_pair = min(st_a.bbox_h_feat.w, st_b.bbox_h_feat.w);
  let f_max = mu * abs(lam_n_new);
  var slip_in = false;
  var Ct = vec2<f32>(0.0);
  if (f_max > 1e-12) {
    let t1 = h3.xyz;
    let t2 = cross(n_ba, t1);
    let ya_st_d = q_rot(qa_d, map_phi(mg_a, c2_cur.xyz, pose_a.s));
    let yb_st_d = q_rot(qb_d, map_phi(mg_b, c3_cur.xyz, pose_b.s));
    let d_stick = ${diagonalContacts ? 'stick_residual(rel_origin_ab + ya_st_d - yb_st_d, poses_prev[a], poses_prev[b], mg_a, mg_b, c2_cur.xyz, c3_cur.xyz)' :
      support ? 'select(rel_origin_ab + ya_st_d - yb_st_d, motion, balanced)' : 'rel_origin_ab + ya_st_d - yb_st_d'};
    Ct = vec2<f32>(dot(t1, d_stick), dot(t2, d_stick));
    let ft_try = lam_t + omega_d * c3_cur.w * Ct;
    let ft_len = length(ft_try);
    slip_in = ft_len <= f_max;
    lam_t = select(ft_try, ft_try * (f_max / ft_len), !slip_in && ft_len > 1e-20);
  } else {
    lam_t = vec2<f32>(0.0);
  }
${checkCorrection && smallRigid ? `  // A sliding row can change direction or lose pressure even
  // when the body correction is small. A large *relative* change at a
  // lightly loaded contact need not trigger a full sweep. Estimate its
  // displacement using the row's effective inverse mass.
  let friction_change = length(lam_t - h4.yz);
  if (!slip_in && f_max > 1e-12 && friction_change > 0.1 * f_max &&
      friction_change * c0.w * params.dt * params.dt > 0.00005 * s_pair) {
    atomicStore(&repeat_sweep, 1u);
  }` : ''}
  let m_eff_c = 1.0 / max(c0.w, 1e-9);
${dampedElastic ? `  if (m_a + m_b > 0u && (flags_cur & 9u) == 0u && any(st_a.sp_d + st_b.sp_d > vec4f(0))) {
    let mt = m_eff_c * params.inv_dt2;
    let old = patch_response(st_a, st_b, pose_a.delta.w, pose_b.delta.w, lam_n, mt);
    let cur = patch_response(st_a, st_b, pose_a.delta.w, pose_b.delta.w, lam_n_new, mt);
    let turn = q_diff_world(pose_a.quat, poses_prev[a].quat) - q_diff_world(pose_b.quat, poses_prev[b].quat);
    let limit = f_max * cur.x;
    let trial = unpack_moment(flags_cur) * (mu * abs(lam_n) * old.x${diagonalContacts ? '' : ' * 0.995'}) + 0.5 * cur.y * turn;
    flags_cur &= 255u;
    if (limit > 1e-14) {
      flags_cur |= pack_moment(trial / max(limit, length(trial)));
    }
  }` : ''}
  let g_mag_d = max(length(params.gravity.xyz), 1.0);
  let m_load_c = max(m_eff_c, abs(lam_n_new) / g_mag_d);
  let beta_ramp = 128.0;
  let k_grow_cap = 2.5;
  if (lam_n_new < 0.0 && Cn < -1e-7 * s_pair) {
    let dk_add = beta_ramp * (abs(Cn) / max(s_pair, 1e-6)) * m_load_c * params.inv_dt2;
    pen_k = min(min(pen_k + dk_add, k_grow_cap * pen_k), k_max);
  }
  if (slip_in && length(Ct) > 1e-7 * s_pair) {
    let dkt_add = 0.5 * beta_ramp * (length(Ct) / max(s_pair, 1e-6)) * m_load_c * params.inv_dt2;
    let kt_new = min(min(c3_cur.w + dkt_add, k_grow_cap * c3_cur.w), 0.5 * k_max);
    contacts_cold[cb + 3u] = vec4<f32>(c3_cur.xyz, kt_new);
  }

  // Keep h1.xyz frozen at p_star (only updated inside do_refresh!) per RESEARCH_NOTES §7.1!
  contacts_hot[hb + 0u] = bitcast<vec4<f32>>(vec4<u32>(a, b, m_u.z, flags_cur));
  contacts_hot[hb + 1u] = h1;
  contacts_hot[hb + 2u] = h2;
  contacts_hot[hb + 3u] = vec4<f32>(h3.xyz, select(gap_raw, h3.w, turning));
  if (residual_n != h4.x || lam_t.x != h4.y || lam_t.y != h4.z || pen_k != h4.w) {
    contacts_hot[hb + 4u] = vec4<f32>(residual_n, lam_t.x, lam_t.y, pen_k);
  }
`}
}

// ===========================================================================
// JOINT & COUPLING WARM-START INIT & DUAL UPDATE
// pass_params.x bit 10 (1024u) = is_init
// ===========================================================================

${hasJoints ? `@compute @workgroup_size(64)
fn init_or_update_joints_dual(@builtin(global_invocation_id) gid: vec3<u32>) {
  joints_dual_fn(gid.x, pass_params.x);
}

fn joints_dual_fn(idx: u32, pass_x: u32) {
  let nj = params.counts0.w;
  let ncc = params.counts1.x;
  let is_init = (pass_x & 1024u) != 0u;
  let alpha = params.broadphase0.z;
  let gamma = params.broadphase0.w;

  if (idx < nj) {
    let jb = JOINT_OFF_V4 + idx * 10u;
    let j_hdr = bitcast<vec4<i32>>(scene_tables[jb + 0u]);
    let j_type = u32(j_hdr.z);
    let j_flags = u32(j_hdr.w);
    let in_tree = (j_flags & 8u) != 0u;

    let pa_loc = scene_tables[jb + 1u].xyz;
    let L_rest = scene_tables[jb + 1u].w;
    let pb_loc = scene_tables[jb + 2u].xyz;
    let lim_lo = scene_tables[jb + 2u].w;
    let axis_a_loc = scene_tables[jb + 3u].xyz;
    let lim_hi = scene_tables[jb + 3u].w;
    let axis_b_loc = scene_tables[jb + 4u].xyz;
    let perp_a1_loc = scene_tables[jb + 5u].xyz;
    let perp_a2_loc = scene_tables[jb + 6u].xyz;
    let q_rel0 = scene_tables[jb + 7u];
    let ref_a_loc = scene_tables[jb + 8u].xyz;
    let mot_rate = scene_tables[jb + 8u].w;
    let ref_b_loc = scene_tables[jb + 9u].xyz;
    let mot_max = scene_tables[jb + 9u].w;

    var qa = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    var xa = pa_loc;
    var ma = 0.0;
    var Ia = 0.0;
    if (j_hdr.x >= 0) {
      let ai = u32(j_hdr.x);
      var pa_p = poses_curr[ai];
      if (is_init) { pa_p = poses_prev[ai]; }
      let st_a = body_props(ai);
      qa = pa_p.quat;
      xa = body_world_pos(pa_p) + q_rot(qa, map_phi(st_a.info.y & 0xffu, pa_loc, pa_p.s));
      ma = st_a.com_mass.w;
      Ia = (st_a.eig_mu.x + st_a.eig_mu.y + st_a.eig_mu.z) * 0.3333333;
    }
    var qb = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    var xb = pb_loc;
    var mb = 0.0;
    var Ib = 0.0;
    if (j_hdr.y >= 0) {
      let bi = u32(j_hdr.y);
      var pb_p = poses_curr[bi];
      if (is_init) { pb_p = poses_prev[bi]; }
      let st_b = body_props(bi);
      qb = pb_p.quat;
      xb = body_world_pos(pb_p) + q_rot(qb, map_phi(st_b.info.y & 0xffu, pb_loc, pb_p.s));
      mb = st_b.com_mass.w;
      Ib = (st_b.eig_mu.x + st_b.eig_mu.y + st_b.eig_mu.z) * 0.3333333;
    }

    let m_ref = max(max(ma, mb), 1e-4);
    let I_ref = max(max(Ia, Ib), 1e-6);
    let m_red = select(max(ma, mb), (ma * mb) / max(ma + mb, 1e-6), ma > 0.0 && mb > 0.0);
    let I_red = select(max(Ia, Ib), (Ia * Ib) / max(Ia + Ib, 1e-8), Ia > 0.0 && Ib > 0.0);
    let kp_min = 600.0 * m_ref * params.inv_dt2;
    let kp_max = 4000.0 * m_ref * params.inv_dt2;
    let ka_min = 600.0 * I_ref * params.inv_dt2;
    let ka_max = 4000.0 * I_ref * params.inv_dt2;
    let k_mot_val = select(32.0 * max(m_ref, 1e-4), 32.0 * max(I_ref, 1e-6), j_type == 2u) * params.inv_dt2;

    let jdb = idx * 16u;
    if (is_init) {
      for (var r = 0u; r < 8u; r = r + 1u) {
        jd_write(jdb + r, jd_read(jdb + r) * alpha * gamma);
      }
      jd_write(jdb + 8u, clamp(max(kp_min, jd_read(jdb + 8u) * gamma), kp_min, kp_max));
      jd_write(jdb + 9u, clamp(max(ka_min, jd_read(jdb + 9u) * gamma), ka_min, ka_max));
      let k_aux_min = select(kp_min, ka_min, j_type == 2u) * 0.25;
      jd_write(jdb + 10u, max(k_aux_min, jd_read(jdb + 10u) * gamma));
      jd_write(jdb + 12u, k_mot_val);

      let delta0 = xb - xa;
      if (j_type == 2u) {
        let ha0 = compute_hinge_angle(qa, qb, axis_a_loc, ref_a_loc, ref_b_loc);
        jd_write(jdb + 11u, ha0.x);
      } else if (j_type == 3u) {
        jd_write(jdb + 11u, dot(q_rot(qa, axis_a_loc), delta0));
      } else {
        jd_write(jdb + 11u, length(delta0));
      }
    } else {
      let delta = xb - xa;
      var kp = jd_read(jdb + 8u);
      var ka = jd_read(jdb + 9u);
      var k_aux = jd_read(jdb + 10u);
      let wd = 0.8;

      if (!in_tree) {
        if (j_type == 0u || j_type == 1u || j_type == 2u) {
          jd_write(jdb + 0u, jd_read(jdb + 0u) + wd * kp * delta.x);
          jd_write(jdb + 1u, jd_read(jdb + 1u) + wd * kp * delta.y);
          jd_write(jdb + 2u, jd_read(jdb + 2u) + wd * kp * delta.z);
          if (length(delta) > 1e-5) { kp = min(1.8 * kp, kp_max); }
        }
        if (j_type == 1u || j_type == 3u) {
          let cr = q_diff_world(qb, q_mul(qa, q_rel0));
          jd_write(jdb + 3u, jd_read(jdb + 3u) + wd * ka * cr.x);
          jd_write(jdb + 4u, jd_read(jdb + 4u) + wd * ka * cr.y);
          jd_write(jdb + 5u, jd_read(jdb + 5u) + wd * ka * cr.z);
          if (length(cr) > 1e-4) { ka = min(1.8 * ka, ka_max); }
        }
        if (j_type == 2u) {
          let p1 = q_rot(qa, perp_a1_loc);
          let p2 = q_rot(qa, perp_a2_loc);
          let ub = q_rot(qb, axis_b_loc);
          let ct1 = dot(p1, ub);
          let ct2 = dot(p2, ub);
          jd_write(jdb + 3u, jd_read(jdb + 3u) + wd * ka * ct1);
          jd_write(jdb + 4u, jd_read(jdb + 4u) + wd * ka * ct2);
          if (abs(ct1) + abs(ct2) > 1e-4) { ka = min(1.8 * ka, ka_max); }
        }
        if (j_type == 3u) {
          let p1 = q_rot(qa, perp_a1_loc);
          let p2 = q_rot(qa, perp_a2_loc);
          let cp1 = dot(p1, delta);
          let cp2 = dot(p2, delta);
          jd_write(jdb + 0u, jd_read(jdb + 0u) + wd * kp * cp1);
          jd_write(jdb + 1u, jd_read(jdb + 1u) + wd * kp * cp2);
          if (abs(cp1) + abs(cp2) > 1e-5) { kp = min(1.8 * kp, kp_max); }
        }
        if (j_type == 4u && (j_flags & 2u) == 0u) {
          let err = length(delta) - L_rest;
          jd_write(jdb + 0u, jd_read(jdb + 0u) + wd * kp * err);
          if (abs(err) > 1e-5) { kp = min(1.8 * kp, kp_max); }
        }
      }

      // 1D axial limits, motors, and cables always update their scalar duals regardless of tree membership
      if (j_type == 2u && (j_flags & 5u) != 0u) {
        let ha = compute_hinge_angle(qa, qb, axis_a_loc, ref_a_loc, ref_b_loc);
        let ang = ha.x;
        let ang0 = jd_read(jdb + 11u);
        if ((j_flags & 1u) != 0u) {
          var ll = jd_read(jdb + 6u);
          if (ang < lim_lo) { ll = min(0.0, ll + wd * k_aux * (ang - lim_lo)); k_aux = min(1.6 * k_aux, ka_max); }
          else if (ang > lim_hi) { ll = max(0.0, ll + wd * k_aux * (ang - lim_hi)); k_aux = min(1.6 * k_aux, ka_max); }
          else { ll = 0.0; }
          jd_write(jdb + 6u, ll);
        }
        if ((j_flags & 4u) != 0u) {
          let k_mot = jd_read(jdb + 12u);
          let cm = wrap_pi(ang - ang0) - params.dt * mot_rate;
          let lm = clamp(jd_read(jdb + 7u) + wd * k_mot * cm, -mot_max, mot_max);
          jd_write(jdb + 7u, lm);
        }
      }
      if (j_type == 3u && (j_flags & 1u) != 0u) {
        let ua = q_rot(qa, axis_a_loc);
        let u_val = dot(ua, delta);
        var ll = jd_read(jdb + 6u);
        if (u_val < lim_lo) { ll = min(0.0, ll + wd * k_aux * (u_val - lim_lo)); k_aux = min(1.6 * k_aux, kp_max); }
        else if (u_val > lim_hi) { ll = max(0.0, ll + wd * k_aux * (u_val - lim_hi)); k_aux = min(1.6 * k_aux, kp_max); }
        else { ll = 0.0; }
        jd_write(jdb + 6u, ll);
      }
      if (j_type == 3u && (j_flags & 4u) != 0u) {
        let travel = dot(q_rot(qa, axis_a_loc), delta) - jd_read(jdb + 11u);
        let trial = jd_read(jdb + 7u) + wd * jd_read(jdb + 12u) * (travel - params.dt * mot_rate);
        jd_write(jdb + 7u, clamp(trial, -mot_max, mot_max));
      }
      if (j_type == 5u) {
        let err = length(delta) - L_rest;
        jd_write(jdb + 0u, max(0.0, jd_read(jdb + 0u) + wd * kp * err));
        if (err > 1e-5) { kp = min(1.8 * kp, kp_max); }
      }

      jd_write(jdb + 8u, kp);
      jd_write(jdb + 9u, ka);
      jd_write(jdb + 10u, k_aux);
    }
  }

  if (idx < ncc) {
    let cb = COUPLING_OFF_V4 + idx * 4u;
    let hdr = bitcast<vec4<u32>>(scene_tables[cb + 0u]);
    let n_terms = hdr.x;
    let is_uni = hdr.y != 0u;
    let bias = bitcast<f32>(hdr.z);
    let bu = bitcast<vec4<u32>>(scene_tables[cb + 1u]);
    let cu = bitcast<vec4<u32>>(scene_tables[cb + 2u]);
    let wv = scene_tables[cb + 3u];
    let b_arr = array<u32, 4>(bu.x, bu.y, bu.z, bu.w);
    let c_arr = array<u32, 4>(cu.x, cu.y, cu.z, cu.w);
    let w_arr = array<f32, 4>(wv.x, wv.y, wv.z, wv.w);

    let k_min = 50.0;
    let k_max = 1e6;
    if (is_init) {
      cd_write(idx * 2u + 0u, cd_read(idx * 2u + 0u) * alpha * gamma);
      cd_write(idx * 2u + 1u, clamp(max(k_min, cd_read(idx * 2u + 1u) * gamma), k_min, k_max));
    } else {
      var g_val = bias;
      for (var t = 0u; t < n_terms; t = t + 1u) {
        let sv = poses_curr[b_arr[t]].s;
        let kt = c_arr[t];
        let sk = select(select(select(sv.x, sv.y, kt == 1u), sv.z, kt == 2u), sv.w, kt == 3u);
        g_val = g_val + w_arr[t] * sk;
      }
      var lam = cd_read(idx * 2u + 0u);
      var k_c = cd_read(idx * 2u + 1u);
      let trial = lam + 0.8 * k_c * g_val;
      lam = select(trial, min(0.0, trial), is_uni);
      if ((!is_uni && abs(g_val) > 1e-5) || (is_uni && g_val < -1e-5)) {
        k_c = min(1.8 * k_c, k_max);
      }
      cd_write(idx * 2u + 0u, lam);
      cd_write(idx * 2u + 1u, k_c);
    }
  }
}
` : ''}
${fuse ? `
// ---------------------------------------------------------------------------------------------------------------------
// Single-workgroup solve for scenes whose bodies fit one workgroup's loop: the same primal / dual / joint functions the
// per-colour dispatches run, in the same order, with a storage barrier wherever the host loop has a dispatch boundary.
// Bodies of one colour and rows of one dual pass are independent, so the result is the same as the dispatched loop.
// ---------------------------------------------------------------------------------------------------------------------
const SWEEP_WIDTH: u32 = ${fuse.width ?? 64}u;
var<workgroup> wg_top_colour: u32;
${fuse.contactsOnly || (directChains && !independentChains) ? `
${cfg.supportFlags ? WGSL_SUPPORT_FLAGS : ''}
var<workgroup> wg_contact_info: u32;
fn no_contact_rows(lid: u32) -> bool {
  if (lid == 0u) { wg_contact_info = solver_ws[0u]; }
  return workgroupUniformLoad(&wg_contact_info) == 0u;
}
` : ''}

// colours past the highest occupied one hold no bodies; their phases would only add barriers
fn fused_top_colour(lid: u32, colours: u32) -> u32 {
${gatherTree || single != null ? '  return 1u;' : `  if (lid == 0u) {
    var top = 0u;
    for (var c = 0u; c < colours; c = c + 1u) { if (sm_col_cnt(c) > 0u) { top = c + 1u; } }
    ${serialTail ? `// Only the regular buckets are independent sets. Give each
    // remaining body its own pass, in the order of the scatter list.
    if (top > MAX_COL_IDX) { top = MAX_COL_IDX + sm_col_cnt(MAX_COL_IDX); }` : ''}
    wg_top_colour = top;
  }
  return workgroupUniformLoad(&wg_top_colour);`}
}

fn fused_colour_sweep(lid: u32, colours: u32, flag_or: u32) {
  for (var index = 0u; index < colours; index++) {
    let c = ${serialTail ? 'min(index, MAX_COL_IDX)' : 'index'};
    let n = ${single != null ? '1u' : gatherTree ? 'params.counts0.y' : serialTail ? 'select(sm_col_cnt(c), 1u, c == MAX_COL_IDX)' : 'sm_col_cnt(c)'};
    var lanes = ${maxLanes}u;
    while (lanes > 1u && n * lanes > SWEEP_WIDTH) { lanes = lanes >> 1u; }
    for (var i = lid / lanes; i < n; i += SWEEP_WIDTH / lanes) {
      primal_body_fn(${serialTail ? 'i + (index - c)' : 'i'}, flag_or | c, lid & (lanes - 1u), lanes);
    }
    storageBarrier();
  }
}
${fuse.cycleStop ? `
// Exact early stop of repeated sweeps. With the multipliers fixed, a sweep (or a post iteration: copy, then sweep) maps
// the poses to new poses and reads nothing else that changes, so once the poses after a sweep equal, bit for bit, the
// poses q sweeps earlier, every later sweep only repeats that cycle of q states, and the loop can go straight to its
// last sweep: the state that sweep has to start from is already in the history. The result is the one the full count
// gives. wg_cyc_prev holds every body's pose (delta, quat, s; home does not change) after each of the last
// ${fuse.cycK} sweeps; the state after sweep j (j = -1: before the first) is in slot (j + 1) % ${fuse.cycK}.
//
// Comparing costs time on scenes whose sweeps never repeat, so it runs for ${fuse.cycHold} steps after a step that
// stopped early and otherwise on one step in ${fuse.cycProbe}: solver_ws[CYC_STATE_U32 + k] counts the steps since loop k
// (0 polish, 1 post) last stopped early. Which steps compare changes only the time taken, never the result. The sweep
// itself is left as it is (the comparison is a separate pass), so steps that do not compare run the same code as before.
const CYC_STATE_U32: u32 = ${fuse.cycStateU32}u;
const CYC_K: u32 = ${fuse.cycK}u;
var<workgroup> wg_cyc_prev: array<vec4<f32>, ${3 * fuse.cycK * fuse.nb}>;
var<workgroup> wg_cyc_diff: atomic<u32>; // bit q - 1: a pose differs from the one q sweeps ago
var<workgroup> wg_cyc_state: u32;

fn cycle_age(lid: u32, k: u32) -> u32 {
  if (lid == 0u) { wg_cyc_state = solver_ws[CYC_STATE_U32 + k]; }
  return workgroupUniformLoad(&wg_cyc_state);
}

fn cycle_record(lid: u32) {
  for (var bi = lid; bi < params.counts0.x; bi += SWEEP_WIDTH) {
    let p = poses_curr[bi];
    let o = 3u * CYC_K * bi;
    wg_cyc_prev[o] = p.delta;
    wg_cyc_prev[o + 1u] = p.quat;
    wg_cyc_prev[o + 2u] = p.s;
  }
}

// After sweep p of n (0-based): the index one past the last sweep that still has to run (n = run them all). When the
// poses repeat with period q and r sweeps are left, the last one has to start from the state (r - 1) % q sweeps on:
// that is the current state, or one in the history, which is then written back.
fn cycle_stop_limit(lid: u32, p: u32, n: u32) -> u32 {
  for (var bi = lid; bi < params.counts0.x; bi += SWEEP_WIDTH) {
    let now = poses_curr[bi];
    let d = bitcast<vec4<u32>>(now.delta);
    let q = bitcast<vec4<u32>>(now.quat);
    let sc = bitcast<vec4<u32>>(now.s);
    let o = 3u * CYC_K * bi;
    var diff = 0u;
    for (var k = 1u; k <= CYC_K; k = k + 1u) {
      let so = o + 3u * ((p + 1u + CYC_K - k) % CYC_K);
      let same = all(d == bitcast<vec4<u32>>(wg_cyc_prev[so])) && all(q == bitcast<vec4<u32>>(wg_cyc_prev[so + 1u])) && all(sc == bitcast<vec4<u32>>(wg_cyc_prev[so + 2u]));
      diff = diff | select(1u << (k - 1u), 0u, same);
    }
    if (diff != 0u) { atomicOr(&wg_cyc_diff, diff); }
    let sn = o + 3u * ((p + 1u) % CYC_K);
    wg_cyc_prev[sn] = now.delta;
    wg_cyc_prev[sn + 1u] = now.quat;
    wg_cyc_prev[sn + 2u] = now.s;
  }
  let diff = workgroupUniformLoad(&wg_cyc_diff);
  if (lid == 0u) { atomicStore(&wg_cyc_diff, 0u); }
  workgroupBarrier();
  let periods = ~diff & ((1u << min(CYC_K, p + 1u)) - 1u); // only as far back as there is history
  if (periods == 0u) { return n; }
  let period = countTrailingZeros(periods) + 1u;
  let ahead = (n - 1u - p) % period; // the full count ends on the state this many sweeps on
  if (ahead == 0u) { return p + 1u; }
  if (ahead >= 2u) {
    let slot = (p + 1u + CYC_K - (period - ahead + 1u)) % CYC_K; // the state ahead - 1 sweeps on = period - ahead + 1 back
    for (var bi = lid; bi < params.counts0.x; bi += SWEEP_WIDTH) {
      let so = 3u * CYC_K * bi + 3u * slot;
      var pc = poses_curr[bi];
      pc.delta = wg_cyc_prev[so];
      pc.quat = wg_cyc_prev[so + 1u];
      pc.s = wg_cyc_prev[so + 2u];
      poses_curr[bi] = pc;
    }
    storageBarrier();
  }
  return p + 2u;
}
` : ''}
${cfg.ballChains ? `
// A ball path's finite-rotation prefix closes all its anchors in one
// projection. Only rows outside the path can disturb them afterwards.
// Check live adjacency every step, including for fully stationary chains.
// Paths sharing a bit conservatively repeat their projections together.
var<workgroup> coupled_chains: atomic<u32>;
fn coupled_tree_mask(lid: u32) -> u32 {
  for (var tr = 0u; tr < ${fuse.trees}u; tr++) {
    let hdr = bitcast<vec4u>(scene_tables[CHAIN_HEADERS + tr]);
    if (lid < hdr.y) {
      let bi = bitcast<u32>(scene_tables[CHAIN_NODES + hdr.x + lid].x);
      if (sm_deg(bi) != ((body_props(bi).info.w >> 27u) & 3u)) {
        atomicOr(&coupled_chains, 1u << (tr & 31u));
      }
    }
  }
  return workgroupUniformLoad(&coupled_chains);
}
` : ''}
${independentChains ? `// After pressure elimination and direct path projection, isolated
// bodies touching only fixed supports have no neighboring unknowns.
// Recheck every step. Contact anywhere on a path restores all passes.
// 0 = all rows balanced, 1 = open rows on fixed supports only,
// 2 = at least one open row between two dynamic bodies.
var<workgroup> open_contacts: atomic<u32>;
fn contact_class(lid: u32) -> u32 {
  for (var ci = lid; ci < solver_ws[0u]; ci += SWEEP_WIDTH) {
    let flags = bitcast<vec4u>(contacts_hot[ci * 5u]).w;
    if ((flags & CLOSED_SUPPORT) == 0u) {
      atomicMax(&open_contacts, select(1u, 2u, (flags & 192u) == 192u));
    }
  }
  return workgroupUniformLoad(&open_contacts);
}
` : ''}
${fuse.trees ? `fn fused_trees(lid: u32, is_post: bool, mask: u32) {
  for (var tr = 0u; tr < ${fuse.trees}u; tr++) {
    if ((mask & (1u << (tr & 31u))) != 0u) { tree_solve(tr, lid, is_post); }
  }
  storageBarrier();
}

` : ''}// The pass flags come from the uniform slot (x = 0, y = refresh 512, z = post 256), as the dispatched sweeps read
// theirs, so the compiler builds the same code for the shared functions as in the per-pass kernels.
@compute @workgroup_size(SWEEP_WIDTH)
fn solve_small_iterations(@builtin(local_invocation_id) lid: vec3<u32>) {
${hasJoints ? `  for (var j = lid.x; j < ${fuse.jointThreads}u; j += SWEEP_WIDTH) {
    ${directChains ? `// A path of hard ball joints uses only the three force multipliers.
    // The tree solves the anchors directly, with no penalty or motor rows.
    for (var r = 0u; r < 3u; r++) {
      let i = 16u * j + r;
      jd_write(i, jd_read(i) * params.broadphase0.z * params.broadphase0.w);
    }` : 'joints_dual_fn(j, 1024u);'}
  }
  storageBarrier();
` : ''}${fuse.contactsOnly ? `${cfg.supportFlags ? `  if (lid.x == 0u) { wg_contact_info = solver_ws[3u]; }
  let row_flags = workgroupUniformLoad(&wg_contact_info);
  if ((row_flags & ROWS_PRESENT) == 0u) {` : '  if (no_contact_rows(lid.x)) {'}
${fuse.cycleStop ? `    // Both loops stop before their first sweep. Probe again when a
    // new contact forms, independent of the old graph's cycle history.
    if (lid.x == 0u) {
      solver_ws[CYC_STATE_U32] = 0u;
      solver_ws[CYC_STATE_U32 + 1u] = 0u;
    }
` : ''}    // Undo the gravity warm start even on the first unsupported step.
    for (var bi = lid.x; bi < params.counts0.x; bi += SWEEP_WIDTH) { poses_curr[bi] = poses_pred[bi]; }
    return;
  }
` : ''}${rigidSupport || elasticSupport ? `  ${guardSupport('GRAVITY_NORMAL', rigidSupport ? 'warm_support' : 'elastic_support')}
` : ''}${pointSupport ? `  for (var i = lid.x; i < params.counts0.x; i += SWEEP_WIDTH) { ${staticPoint ? 'balance_static_point' : 'balance_stretch'}(i); }
  storageBarrier();
` : ''}${cfg.planarSupport ? `  ${guardSupport('FIXED_FACE', 'balance_plane')}
` : ''}${rocking ? `  ${guardSupport('(LEVEL_BASE | LEVEL_PAIR)', 'rock_support')}
` : ''}${rigidSupport && cfg.frictionless ? `  ${guardSupport('FREE_PAIR', 'warm_free_impact', false)}
` : ''}${support && single != null ? `  // All rows on the only dynamic block are closed. Skip the sweeps
  // together, retaining the ordinary contact cache writeback below.
  if (!workgroupUniformLoad(&closed_support[${single}u])) {
` : ''}  let base = pass_params.x;
  let repeat_trees = ${cfg.ballChains ? 'coupled_tree_mask(lid.x)' : '0xffffffffu'};
${independentChains ? '  let contact_type = contact_class(lid.x);\n' : ''}${directChains ? `  // With all rows balanced and no internal solves outstanding, the
  // predictors, support pressures and path projection are complete.
  if (repeat_trees == 0u && ${independentChains ? 'contact_type == 0u' : directTest}) {
    for (var bi = lid.x; bi < params.counts0.x; bi += SWEEP_WIDTH) {
      if (sm_deg(bi) == 0u) { poses_curr[bi] = poses_pred[bi]; }
    }
    storageBarrier();
    fused_trees(lid.x, false, 0xffffffffu);
    return;
  }
` : ''}${independentChains ? `  let independent = contact_type < 2u && repeat_trees == 0u;
  let n_dual = select(4u, 2u, independent);
  let refresh_at = select(1u, 0u, independent);` : cfg.mixedHinges ? `  // A contact joining the two types of block needs another
  // round to equilibrate. Disjoint free bodies leave the solve alone.
  if (lid.x == 0u) { wg_top_colour = solver_ws[3u]; }
  let coupled = workgroupUniformLoad(&wg_top_colour) != 0u;
  let n_dual = select(${fuse.numDual}u, ${2 * fuse.numDual}u, coupled);
  let refresh_at = ${fuse.refreshAt}u;` : `  let n_dual = ${fuse.numDual}u;
  let refresh_at = ${fuse.refreshAt}u;`}
  let top_solve = fused_top_colour(lid.x, ${fuse.solveColors}u);
${serialTail ? `  if (top_solve > MAX_COL_IDX + 1u) {
    order_serial_bucket(lid.x, top_solve - MAX_COL_IDX);
  }
` : ''}  for (var it = 0u; it < n_dual; it = it + 1u) {
    fused_colour_sweep(lid.x, top_solve, base);${fuse.trees ? `
    fused_trees(lid.x, false, select(repeat_trees, 0xffffffffu, it == 0u));` : ''}
    let refresh = (it & 1u) == refresh_at && it + 1u < n_dual;
    let nc = solver_ws[0u];
    let dual_flags = select(base, pass_params.y, refresh);
    for (var ci = lid.x; ci < nc; ci += SWEEP_WIDTH) { dual_contacts_fn(ci, dual_flags); }
    storageBarrier();${fuse.jointDual ? `
    for (var j = lid.x; j < ${fuse.jointThreads}u; j += SWEEP_WIDTH) { joints_dual_fn(j, base); }
    storageBarrier();` : ''}
${checkCorrection ? `    // Decide after updating all multipliers. This is a per-sweep
    // test. Every step starts with a full solve for all bodies.
    if (it + 1u < n_dual) {
      if (workgroupUniformLoad(&repeat_sweep) == 0u) { break; }
      if (lid.x == 0u) { atomicStore(&repeat_sweep, 0u); }
      workgroupBarrier();
    }` : ''}
  }
  ${fuse.cycleStop && fuse.numPolish >= 3 ? `let cyc_age = cycle_age(lid.x, 0u);
  let detect = cyc_age < ${fuse.cycHold}u || (cyc_age & ${fuse.cycProbe - 1}u) == 0u;
  var n_polish = ${fuse.numPolish}u;
  if (detect) { cycle_record(lid.x); workgroupBarrier(); }
  for (var p = 0u; p < ${fuse.numPolish}u; p = p + 1u) {
    if (p >= n_polish) { break; }
    fused_colour_sweep(lid.x, top_solve, base);
    if (detect && n_polish == ${fuse.numPolish}u) { n_polish = cycle_stop_limit(lid.x, p, ${fuse.numPolish}u); }
  }
  if (lid.x == 0u) { solver_ws[CYC_STATE_U32] = select(min(cyc_age + 1u, 0x7fffffffu), 0u, n_polish < ${fuse.numPolish}u); }
  storageBarrier();` : `for (var p = 0u; p < ${fuse.numPolish}u; p = p + 1u) {
    fused_colour_sweep(lid.x, top_solve, base);
  }`}${fuse.trees && fuse.numPolish > 0 ? `
  fused_trees(lid.x, false, repeat_trees);` : ''}
${smallRigid ? `  // Post corrections depend on relative positions. A common
  // translation of a free island commutes with this sweep. Keep both
  // poses so the momentum pass can translate them together.
  fused_colour_sweep(lid.x, top_solve, pass_params.z);
${cfg.layerProjection ? `  if ((row_flags & LOADED_PAIR) != 0u) {
    workgroupBarrier();
    project_layers(lid.x);
    storageBarrier();
  }` : ''}${support && single != null ? '\n  }' : ''}` : `
}

@compute @workgroup_size(SWEEP_WIDTH)
fn solve_small_post(@builtin(local_invocation_id) lid: vec3<u32>) {
${fuse.contactsOnly ? '  if (no_contact_rows(lid.x)) { return; }\n' : ''}  let nb = params.counts0.x;
  let post = pass_params.z;
  let repeat_trees = ${cfg.ballChains ? 'coupled_tree_mask(lid.x)' : '0xffffffffu'};
  let top_solve = fused_top_colour(lid.x, ${fuse.solveColors}u);
  ${fuse.cycleStop && !fuse.trees && fuse.numPost >= 3 ? `let cyc_age = cycle_age(lid.x, 1u);
  let detect = cyc_age < ${fuse.cycHold}u || (cyc_age & ${fuse.cycProbe - 1}u) == 0u;
  var n_post = ${fuse.numPost}u;
  if (detect) { cycle_record(lid.x); workgroupBarrier(); }
  for (var p = 0u; p < ${fuse.numPost}u; p = p + 1u) {
    if (p >= n_post) { break; }
    for (var bi = lid.x; bi < nb; bi += SWEEP_WIDTH) { poses_pred[bi] = poses_curr[bi]; }
    storageBarrier();
    fused_colour_sweep(lid.x, top_solve, post);
    if (detect && n_post == ${fuse.numPost}u) { n_post = cycle_stop_limit(lid.x, p, ${fuse.numPost}u); }
  }
  if (lid.x == 0u) { solver_ws[CYC_STATE_U32 + 1u] = select(min(cyc_age + 1u, 0x7fffffffu), 0u, n_post < ${fuse.numPost}u); }
  storageBarrier();` : `${directChains ? `let projected = repeat_trees == 0u && ${directTest};
  let n_post = select(${fuse.numPost}u, 0u, projected);` : `let n_post = ${fuse.numPost}u;`}
  for (var p = 0u; p < n_post; p = p + 1u) {
    for (var bi = lid.x; bi < nb; bi += SWEEP_WIDTH) { poses_pred[bi] = poses_curr[bi]; }
    storageBarrier();
    fused_colour_sweep(lid.x, top_solve, post);${fuse.trees ? `
    fused_trees(lid.x, true, repeat_trees); // post: keeps the duals` : ''}
  }`}`}${cfg.fusedWriteback ? `
  let rows = solver_ws[0u];
  for (var ci = lid.x; ci < rows; ci += SWEEP_WIDTH) { store_warm_contact(ci); }` : ''}
}
` : ''}
`;
}

export function buildWritebackCacheWgsl(mapWgsl, cfg) {
  const { multiLaneRigid = false, finalDual = false } = cfg;
  return /* wgsl */ `
${WGSL_COMMON}
${WGSL_IDS}
${mapWgsl}

${wgslBindings(`U params, r ${finalDual ? 'body_step' : 'poses_curr'}, r body_static, ${finalDual ? 's' : 'r'} contacts_hot: array<${multiLaneRigid ? 'vec4<u32>' : 'vec4<f32>'}>, r contacts_cold,
  s pair_cache, r solver_ws_ro`, cfg.bodyLayout)}

${finalDual ? rigidDualWgsl(cfg) : ''}
${contactWritebackWgsl(cfg)}

@compute @workgroup_size(64)
fn writeback_pair_cache(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let ci = flat_id(wg, lid);
  if (ci < solver_ws_ro[0u]) { store_warm_contact(ci); }
}
`;
}

// Both paths store precisely the same Coulomb basis and material anchors.
function contactWritebackWgsl(cfg) {
  const { kMax, cacheStrideVec4, multiLaneRigid = false, finalDual = false } = cfg;
  return /* wgsl */ `
const EMPTY_U32: u32 = 0xffffffffu;
const K_MAX: u32 = ${kMax}u;
const CACHE_STRIDE: u32 = ${cacheStrideVec4}u;

fn store_warm_contact(ci: u32) {
  let hb = ci * ${multiLaneRigid ? RIGID_STRIDE : 5}u;
  let m_u = ${multiLaneRigid ? 'contacts_hot[hb]' : 'bitcast<vec4<u32>>(contacts_hot[hb])'};
  if (m_u.x == 0u && m_u.y == 0u) { return; }
${multiLaneRigid ? `  let cached = ci < ${cfg.cacheRows}u;
  let h3 = ${finalDual ? 'update_rigid_dual(hb, m_u, !cached)' : 'contacts_hot[hb + 2u]'};
  if (!cached) { return; }

  // Geometry is already in the new bank. Carry both Coulomb components
  // in their original basis, encoding the reference axis and stick state
  // in the two redundant sign bits. This avoids a second geometry copy.
  let use_z = (m_u.y & 0x00800000u) != 0u;
  let lam = bitcast<f32>(h3.x);
  let penalty = bitcast<f32>(h3.w);
  let f_max = unpack2x16float(m_u.w).x * abs(lam);
  let tangent = unpack2x16snorm(h3.y);
  let near = (m_u.x & 0x20000000u) != 0u;
  let stick = near && f_max > 1e-12 && length(tangent) < 0.99;
  let wb = (params.caps0.w + 1u) * CACHE_STRIDE + ${cfg.cacheRows * 8}u + ci;
  pair_cache[wb] = vec4f(select(lam, -lam, use_z), select(penalty, -penalty, stick), tangent * f_max);` : `
  let cb = ci * 4u;
  let cw_idx = m_u.z;
  if (cw_idx == EMPTY_U32) { return; }
  let c0 = contacts_cold[cb + 0u];
  let c1 = contacts_cold[cb + 1u];
  let c2 = contacts_cold[cb + 2u];
  let c3 = contacts_cold[cb + 3u];
  let is_packed = (m_u.x & 0x00800000u) != 0u;
  let h2 = contacts_hot[hb + 2u];
  let h3 = contacts_hot[hb + 3u];
  let h4 = contacts_hot[hb + 4u];
  let n_ba = h2.xyz;
  let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n_ba.x) > 0.85);
  let mu = h2.w;
  let t1 = select(h3.xyz, normalize(cross(n_ba, ref_v)), is_packed);
  let t2 = cross(n_ba, t1);
  var s_pair_wb = contacts_hot[hb + 1u].w;
  if (s_pair_wb <= 0.0) {
    s_pair_wb = min(body_props(m_u.x).bbox_h_feat.w, body_props(m_u.y).bbox_h_feat.w);
  }
  // The pressure estimate belongs to the current support tree. Only
  // the compressive part of the incremental dual can be carried over.
  let lam_n_wb = min(h4.x, 0.0);
  let pen_k_wb = h4.w;
  let f_max = mu * abs(lam_n_wb);
  let lt_wb = vec2<f32>(h4.y, h4.z);

  let d_st_a = c2.xyz - c0.xyz;
  let d_st_b = c3.xyz - c1.xyz;
  let wb_rad = 0.25 * s_pair_wb;
  let near_touch_wb = max(dot(d_st_a, d_st_a), dot(d_st_b, d_st_b)) <= wb_rad * wb_rad;
  let ft_len = length(lt_wb);
  let is_sticking = select(0.0, 1.0, near_touch_wb && f_max > 1e-12 && ft_len < 0.99 * f_max);
  let ft_world = lt_wb.x * t1 + lt_wb.y * t2;
  let cache_slot = cw_idx / K_MAX;
  let w_slot = cw_idx % K_MAX;
  let wb = cache_slot * CACHE_STRIDE + 4u + w_slot * 5u;
  pair_cache[wb + 0u] = vec4<f32>(c0.xyz, lam_n_wb);
  pair_cache[wb + 1u] = vec4<f32>(c1.xyz, pen_k_wb);
  pair_cache[wb + 2u] = vec4<f32>(ft_world, is_sticking);
  pair_cache[wb + 3u] = vec4<f32>(c2.xyz, ${cfg.dampedElastic ? 'f32(m_u.w >> 8u)' : 'c1.w'});
  pair_cache[wb + 4u] = vec4<f32>(c3.xyz, oct_pack_f32(n_ba));`}
}
`;
}
