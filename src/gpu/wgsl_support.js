import { RIGID_STRIDE } from './rigid_row.js';

// Nonnegative force distribution shared by rigid and elastic supports.
export function pressureWgsl(packed = false) {
  return /* wgsl */ `
fn support_row(start: u32, mask: u32) -> u32 {
  return solver_ws[CSR_BASE_U32 + start + countTrailingZeros(mask)] & 0x1fffffffu;
}

// Match the moment arm used by the primal row, relative to the body's
// local origin. Coordinates are normalized so rank tests are scale free.
fn support_point(ci: u32, home: vec3f, com: vec3f, basis: mat3x2f) -> vec2f {
${packed ? `  let h = ${RIGID_STRIDE}u * ci;
  let a = contacts_hot[h].x & 0x007fffffu;
  let point = rigid_point(contacts_hot[h].y, contacts_hot[h + 1u].x, contacts_hot[h + 2u].z);` :
  `  let h = 5u * ci;
  let a = bitcast<u32>(contacts_hot[h].x);
  let point = contacts_hot[h + 1u].xyz;`}
  return basis * ((poses_prev[a].home.xyz - home) + (point - com));
}

struct Pressure {
  mask: u32,
  slope: vec2f,
  intercept: f32,
}

fn pressure_weight(v: Pressure, bits: u32, r: vec2f) -> f32 {
  return select(0.0, v.intercept + dot(v.slope, r), (v.mask & (1u << countTrailingZeros(bits))) != 0u);
}

fn support_pressure(start: u32, mask: u32, home: vec3f, com: vec3f, basis: mat3x2f, center: vec2f) -> Pressure {
  var active_mask = mask;
  var slope = vec2f(0);
  var intercept = 0.0;
  // Minimum-norm pressure fractions with sum(w) = 1 and sum(w*r)
  // equal to the projected center of pressure. Remove tensile rows and
  // solve again. Return an empty mask if no such pressure exists.
  loop {
    if (countOneBits(active_mask) < 3u) { return Pressure(0u, vec2f(0), 0.0); }
    var sum = vec2f(0);
    var cov = vec3f(0);
    for (var bits = active_mask; bits != 0u; bits &= bits - 1u) {
      let r = support_point(support_row(start, bits), home, com, basis);
      sum += r;
      cov += vec3f(r.x * r, r.y * r.y);
    }
    let inv = 1.0 / f32(countOneBits(active_mask));
    let mean = sum * inv;
    cov -= vec3f(mean.x * sum, mean.y * sum.y);
    let det = cov.x * cov.z - cov.y * cov.y;
    if (det < 1e-7) { return Pressure(0u, vec2f(0), 0.0); }
    let rhs = center - mean;
    slope = (cov.zx * rhs - cov.y * rhs.yx) / det;
    intercept = inv - dot(slope, mean);
    var worst = 0.0;
    var remove_bit = 0u;
    for (var bits = active_mask; bits != 0u; bits &= bits - 1u) {
      let r = support_point(support_row(start, bits), home, com, basis);
      let w = intercept + dot(slope, r);
      if (w < worst) { worst = w; remove_bit = 1u << countTrailingZeros(bits); }
    }
    if (remove_bit == 0u) { break; }
    active_mask &= ~remove_bit;
  }
  return Pressure(active_mask, slope, intercept);
}
`;
}

export const WGSL_PRESSURE = pressureWgsl();

export const WGSL_STATIC_POINT = /* wgsl */ `
// A fixed patch can coexist with other, prescribed boundaries. For a
// single row, a force through the centre of mass balances gravity
// without a torque. Verify the point, gap and free motion every step.
fn balance_static_point(i: u32) {
  let count = sm_deg(i);
  if (count != 1u) { return; }
  let first = sm_off(i);
  if (first >= MAX_ADJ_ITEMS) { return; }
  let st = body_props(i);
  if ((st.info.y >> 8u) != 0u || (st.info.w & 0x1ffffu) != 0u) { return; }
  let item = solver_ws[CSR_BASE_U32 + first];
  if ((item >> 30u) != 0u) { return; }
  let ci = item & 0x1fffffffu;
  let h = 5u * ci;
  let row = bitcast<vec4u>(contacts_hot[h]);
  if ((row.w & 9u) != 0u) { return; }
  let side = row.y == i;
  let j = select(row.y, row.x, side);
  let fixed = body_props(j);
  if ((fixed.info.y >> 8u) != (2u << 8u) || (fixed.info.w & 0x1ffffu) != 0u) { return; }
  let g = params.gravity.xyz;
  let p = poses_prev[i];
  let pred = poses_pred[i];
  let dist = pred.delta.xyz - p.delta.xyz;
  let fall = g * params.dt * params.dt;
  let radius = st.bbox_c_r.w;
  let tol = 2e-6 * radius;
  if (length(fall) == 0. || length(dist - fall) > min(tol, 1e-4 * length(fall)) || any(p.quat != pred.quat)) { return; }
  let n = contacts_hot[h + 2u].xyz;
  let axis = select(n, -n, side);
  if (length(axis + normalize(g)) > 2e-5) { return; }
  let arm = q_rot(p.quat, contacts_cold[4u * ci + u32(side)].xyz - st.com_mass.xyz);
  if (dot(axis, arm) >= 0. || length(cross(arm, axis)) > tol) { return; }
  let w = poses_prev[j];
  let b = contacts_cold[4u * ci + u32(!side)].xyz;
  let gap = dot(axis, body_rel_pos(p, w) + q_rot(p.quat, st.com_mass.xyz) + arm - q_rot(w.quat, b));
  if (abs(gap) > tol) { return; }
  poses_curr[i] = p;
  contacts_hot[h] = bitcast<vec4f>(vec4u(row.xyz, row.w | CLOSED_SUPPORT));
  contacts_hot[h + 3u].w = gap;
  contacts_hot[h + 4u] = vec4f(-length(g) * st.com_mass.w, 0, 0, contacts_hot[h + 4u].w);
}
`;

// Solver workspace word 3 records necessary conditions for support.
export const WGSL_SUPPORT_FLAGS = /* wgsl */ `
const ROWS_PRESENT = 1u;
const FIXED_FACE = 2u;
const GRAVITY_NORMAL = 4u;
const LEVEL_BASE = 8u;
const LEVEL_PAIR = 16u;
const FREE_PAIR = 32u;
const LOADED_PAIR = 64u;
`;

// Normal load estimate for the fused contact solver. Each lane owns
// one body. For nearly parallel contacts in a tree rooted on a fixed
// body, eliminate the common normal translation before iterating.
// A complete, closed set of rows can solve all six DOFs by pressure
// balance. Otherwise the colored sweeps handle the remaining motion.
export const WGSL_SUPPORT = /* wgsl */ `
const FREE_END = 64u;
const FIXED_END = 65u;
const SUPPORT_ROW = 256u;
var<workgroup> below: array<u32, 64>;
var<workgroup> ancestors: array<vec2u, 64>;
var<workgroup> grounded_members: array<atomic<u32>, 2>;
var<workgroup> infeasible: array<atomic<u32>, 64>;
var<workgroup> support_count: array<u32, 64>;
var<workgroup> closed_support: array<bool, 64>;
var<workgroup> clearance: array<f32, 64>;
var<workgroup> normal_force: array<f32, 64>;
var<workgroup> support_motion: array<vec3f, 64>;
var<workgroup> balance_step: array<vec3f, 64>;

// Increment since the start of the step at the same material points.
// Subtract the large lever arms before combining with the small motion.
fn witness_step(pa: BodyPose, pb: BodyPose, a0: BodyPose, b0: BodyPose, xa: vec3f, xb: vec3f) -> vec3f {
  let da = q_rot(pa.quat, xa) - q_rot(a0.quat, xa);
  let db = q_rot(pb.quat, xb) - q_rot(b0.quat, xb);
  return ((pa.delta.xyz - a0.delta.xyz) - (pb.delta.xyz - b0.delta.xyz)) + da - db;
}

fn support_gap(ci: u32, row: vec4u, normal: vec3f) -> f32 {
  let a = poses_prev[row.x];
  let b = poses_prev[row.y];
  return dot(normal, body_rel_pos(a, b) + q_rot(a.quat, contacts_cold[4u * ci].xyz)
                                        - q_rot(b.quat, contacts_cold[4u * ci + 1u].xyz));
}

fn warm_support(i: u32) {
  let n = params.counts0.x;
  let g = params.gravity.xyz;
  let up = -normalize(g);
  let u = normalize(cross(up, select(vec3f(1,0,0), vec3f(0,0,1), abs(up.x) > 0.85)));
  let bi = min(i, n - 1u);
  let st = body_props(bi);
  let p = poses_prev[bi];
  let d = poses_pred[bi];
  let radius = st.bbox_c_r.w;
  let basis = transpose(mat2x3f(u, cross(up, u))) * (1.0 / max(radius, 1e-12));
  let com = p.delta.xyz + q_rot(p.quat, st.com_mass.xyz);
  let shift = (d.delta.xyz - p.delta.xyz) + (q_rot(d.quat, st.com_mass.xyz) - q_rot(p.quat, st.com_mass.xyz));
  let advance = -dot(shift, up);
  let tol = 0.1 * length(g) * params.dt * params.dt + 1e-7 * radius;
  var min_gap = 1e30;
  var max_gap = -1e30;
  let start = sm_off(bi);
  let end = min(start + sm_deg(bi), MAX_ADJ_ITEMS);
  var parent = FREE_END;
  var mask = 0u;
  var multiple = false;
  if (i >= n || p.delta.w == 0.0) {
    parent = FIXED_END;
  } else if ((st.info.y & 0xff00u) == 0u && end - start <= 32u &&
             advance > 0.0 && length(shift + up * advance) < max(tol, 0.001 * radius) &&
             radius * length(q_diff_world(d.quat, p.quat)) < tol) {
    for (var j = start; j < end; j++) {
      let item = solver_ws[CSR_BASE_U32 + j];
      if ((item >> 30u) != 0u) { mask = 0u; break; }
      let ci = item & 0x1fffffffu;
      let row = bitcast<vec4u>(contacts_hot[5u * ci]);
      let normal = contacts_hot[5u * ci + 2u].xyz;
      let is_b = (item & 0x20000000u) != 0u;
      if ((row.w & (8u | TURNING_PLANE)) != 0u || length(select(normal, -normal, is_b) - up) > 1e-4) { continue; }
      let gap = support_gap(ci, row, normal);
      if (gap > max(1e-6 * radius, advance) || gap < -1e-4 * radius) { continue; }
      // A falling body may sweep across several layers during one
      // step. Eliminate just the first hit. Leave all other unilateral
      // constraints active, including those farther along the sweep.
      if (gap < min_gap - 1e-4 * radius) {
        mask = 0u;
        multiple = false;
        max_gap = gap;
      }
      if (gap > min_gap + 1e-4 * radius) { continue; }
      min_gap = min(min_gap, gap);
      max_gap = max(max_gap, gap);
      let other = select(row.y, row.x, is_b);
      if (mask != 0u && parent != other) { multiple = true; }
      parent = other;
      mask |= 1u << (j - start);
    }
    if (multiple || countOneBits(mask) < 3u || max_gap - min_gap > 1e-4 * radius) {
      parent = FREE_END;
    } else if (min_gap > 1e-6 * radius) {
      clearance[i] = min_gap;
    }
  }
  below[i] = parent;
  support_count[i] = select(0u, countOneBits(mask), parent < n);
  workgroupBarrier();
  var path = vec2u(0);
  var root = bi;
  var next = parent;
  var drop = clearance[i];
  for (var k = 0u; k < n && next < n; k++) {
    let support = next;
    next = below[support];
    if (next == FIXED_END) { break; }
    root = support;
    drop += clearance[root];
    if (next < n) { path[root >> 5u] |= 1u << (root & 31u); }
  }
  // A speculative witness can close its local gap before the whole
  // column below it has landed. Transfer only the compressive part of
  // the step to the foundation, leaving airborne levels in free fall.
  let grounded = parent < n && next == FIXED_END && advance > drop;
  ancestors[i] = select(vec2u(0), path, grounded);
  if (grounded) {
    atomicOr(&grounded_members[i >> 5u], 1u << (i & 31u));
    // Only arrest the part of the inertial step which closes the gap.
    // This includes incoming momentum on a landing. No tensile forces.
    normal_force[i] = st.com_mass.w * (advance - drop) * params.inv_dt2;
    support_motion[i] = -up * drop;
  }
  workgroupBarrier();

  var load = normal_force[i];
  var pressure: Pressure;
  if (grounded) {
    // Each selected row belongs to its upper endpoint. Count both the
    // supporting face and every load applied by a direct child. Equality
    // with the CSR degree at *every* node proves no other row is missing.
    var covered = support_count[i];
    var moment = vec2f(0);
    var members = vec2u(atomicLoad(&grounded_members[0]), atomicLoad(&grounded_members[1]));
    // A faster descendant cannot send pressure through an airborne
    // ancestor. Let the coupled solve resolve that collision instead.
    if (any((path & members) != path)) { atomicOr(&infeasible[root], 1u); }
    while (any(members != vec2u(0))) {
      let word = select(0u, 1u, members.x == 0u);
      let j = 32u * word + countTrailingZeros(members[word]);
      members[word] &= members[word] - 1u;
      if (below[j] == i) { covered += support_count[j]; }
      if ((ancestors[j][i >> 5u] & (1u << (i & 31u))) == 0u) { continue; }
      let child = poses_prev[j];
      let cm = body_props(j).com_mass;
      let offset = body_rel_pos(child, p) + (q_rot(child.quat, cm.xyz) - q_rot(p.quat, st.com_mass.xyz));
      load += normal_force[j];
      moment += (basis * offset) * normal_force[j];
    }
    pressure = support_pressure(start, mask, p.home.xyz, com, basis, moment / max(load, 1e-20));
    if (pressure.mask == 0u) { atomicOr(&infeasible[root], 1u); }
    // If the pressure balances all six inertial residuals, q_prev is
    // already the primal solution. Require zero angular and tangential
    // drive and closed gaps to roundoff. A single disturbed member
    // returns the entire load path to the incremental solver.
    if (covered != sm_deg(bi) || drop > 0.0 || max(abs(min_gap), abs(max_gap)) > 1e-6 * radius ||
        length(shift + up * advance) > 1e-6 * advance || any(d.quat != p.quat)) {
      atomicOr(&infeasible[root], 2u);
    }
  }
  workgroupBarrier();
  storageBarrier();
  if (!grounded) { return; }
  let invalid = atomicLoad(&infeasible[root]);
  if ((invalid & 1u) != 0u || (invalid != 0u && !INCREMENTAL_SUPPORT)) { return; }
  let closed = invalid == 0u;
  closed_support[bi] = closed;
  for (var bits = mask; bits != 0u; bits &= bits - 1u) {
    let ci = support_row(start, bits);
    let r = support_point(ci, p.home.xyz, com, basis);
    let w = pressure_weight(pressure, bits, r);
    // Store the equilibrium pressure in place of the redundant pair
    // scale. Keep the incremental dual and geometric gap independent.
    let h = 5u * ci;
    let key = bitcast<vec4u>(contacts_hot[h]);
    contacts_hot[h] = bitcast<vec4f>(vec4u(key.xyz, key.w | SUPPORT_ROW | select(0u, CLOSED_SUPPORT, closed)));
    contacts_hot[h + 1u].w = -load * w;
    if (closed) { contacts_hot[h + 3u].w = support_gap(ci, key, contacts_hot[h + 2u].xyz); }
    contacts_hot[h + 4u] = vec4f(0, 0, 0, contacts_hot[h + 4u].w);
  }
  if (closed) {
    poses_curr[bi] = p;
    return;
  }
  balance_step[bi] = -up * (advance - drop);
  // The spare word is consumed and cleared by recover_velocities.
  poses_curr[bi].home.w = drop;
  poses_curr[bi].delta = vec4f(d.delta.xyz - balance_step[bi], d.delta.w);
}
`;

// An ordered sweep against a stiff, newly closing manifold can arrest
// most of the motion of whichever endpoint it visits first. Initialize
// both ends of a frictionless impact at once. Taking a row only when
// it has the largest closing error at both ends gives disjoint pairs.
// Clip to the approaching speed and weight by inverse mass. This
// projection conserves momentum and cannot increase translation energy.
// The full primal solve still includes every row and its angular terms.
export const WGSL_FREE_IMPACT = /* wgsl */ `
var<workgroup> impact_row: array<u32, 64>;

fn warm_free_impact(i: u32) {
  let n = params.counts0.x;
  var peer = FREE_END;
  var jump = vec3f(0);
  var best = 0xffffffffu;
  var peak = 0.0;
  if (i < n && !closed_support[i] &&
      (body_props(i).info.y & 0xff00u) == 0u && poses_prev[i].delta.w > 0.0) {
    let travel = poses_pred[i].delta.xyz - poses_prev[i].delta.xyz;
    let start = sm_off(i);
    let end = min(start + sm_deg(i), MAX_ADJ_ITEMS);
    for (var j = start; j < end; j++) {
      let item = solver_ws[CSR_BASE_U32 + j];
      if ((item >> 30u) != 0u) { best = 0xffffffffu; break; }
      let ci = item & 0x1fffffffu;
      let h = 5u * ci;
      let row = bitcast<vec4u>(contacts_hot[h]);
      if ((row.w & (64u | 128u)) != (64u | 128u) ||
          (row.w & (SUPPORT_ROW | 8u | TURNING_PLANE)) != 0u || contacts_hot[h + 2u].w > 0.0) { continue; }
      let is_b = (item & 0x20000000u) != 0u;
      let other = select(row.y, row.x, is_b);
      let normal = select(1.0, -1.0, is_b) * contacts_hot[h + 2u].xyz;
      let rel = travel - (poses_pred[other].delta.xyz - poses_prev[other].delta.xyz);
      let gap = contacts_hot[h + 3u].w + abs(contacts_cold[4u * ci + 1u].w);
      let closing = min(-gap, -dot(normal, rel));
      if (closing > peak || (closing == peak && closing > 0.0 && ci < best)) {
        peer = other;
        peak = closing;
        best = ci;
        jump = closing * normal;
      }
    }
  }
  impact_row[i] = best;
  workgroupBarrier();
  if (best != 0xffffffffu && impact_row[peer] == best) {
    let a = poses_prev[i].delta.w;
    let b = poses_prev[peer].delta.w;
    poses_curr[i].delta += vec4f((a / (a + b)) * jump, 0);
  }
}
`;
