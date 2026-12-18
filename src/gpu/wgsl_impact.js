import { RIGID_STRIDE, WGSL_RIGID_CURSOR, WGSL_SUPPORT_AXIS } from './rigid_row.js';
import { pressureWgsl } from './wgsl_support.js';
import { WGSL_PIVOT } from './wgsl_pivot.js';

// An initial primal iterate for fast columns of rigid bodies and a
// direct pressure solve for disjoint vertical paths and sliding supports.
export const WGSL_IMPACT = /* wgsl */ `
// A smooth, thick solid can move a large fraction of its radius before
// traversing a single feature. Bound the impact scale in both units.
fn impact_size(bi: u32) -> f32 {
  let st = body_props(bi);
  return min(st.bbox_h_feat.w, 0.32 * st.bbox_c_r.w);
}

fn free_travel(bi: u32) -> vec3f {
  return poses_pred[bi].delta.xyz - poses_prev[bi].delta.xyz;
}

// A rotation can transfer support to a feature outside the old contact
// patch. Search the corrected pose, in the moving body's local frame.
// Use the wall normal halfway towards the centre to seed the search,
// then follow the local normal on a curved support. The box supplies
// starting points only. Both fields must confirm the penetration.
fn check_turned_support(bi: u32, wall: u32, rel: vec3f, q: vec4f,
                        old_point: vec3f, row_n: vec3f, size: f32, adjust: vec3f) -> vec3f {
  let w = poses_pred[wall];
  let st = body_props(bi);
  let ts = params.time + params.dt;
  let field = body_props(wall).info.x;
  let center = st.bbox_c_r.xyz;
  let half_box = st.bbox_h_feat.xyz;
  let offset = rel + q_rot(q, center);
  let mid = q_rot_inv(w.quat, mix(old_point, offset, 0.5));
  let g = eval_shape_grad(field, mid, vec4f(0), ts).yzw;
  if (dot(g, g) < 1e-10) { return adjust; }
  let dir = q_rot_inv(q, -q_rot(w.quat, normalize(g)));
  let tip = center + sign(dir) * half_box;
  let radial = center + dir * half_box / max(abs(dir.x), max(abs(dir.y), abs(dir.z)));
  let anchor = center + clamp(q_rot_inv(q, old_point - rel) - center, -half_box, half_box);
  var best = vec3f(0);
  var deepest = 0.;
  for (var j = 0u; j < 3u; j++) {
    var rate = select(0.35, 0.85, j > 0u) * size;
    var x = select(select(tip, radial, j > 0u), anchor, j == 2u) + rate * dir;
    for (var k = 0u; k < 5u; k++) {
      let f = eval_shape_grad(st.info.x, x, vec4f(0), ts);
      let den = dot(f.yzw, f.yzw);
      if (den < 1e-8) { break; }
      x -= f.yzw * clamp(f.x / den, -size, size);
      if (k < 4u) {
        let p = q_rot_inv(w.quat, rel + q_rot(q, x));
        let grad = eval_shape_grad(field, p, vec4f(0), ts).yzw;
        x -= rate * q_rot_inv(q, q_rot(w.quat, grad / max(1e-8, length(grad))));
        rate *= 0.65;
      }
    }
    let err = eval_shape(st.info.x, x, vec4f(0), ts);
    if (err > 0.002 * size) { continue; }
    let hit = eval_shape_grad(field, q_rot_inv(w.quat, rel + q_rot(q, x)), vec4f(0), ts);
    let len = length(hit.yzw);
    if (len < 1e-6 || dot(g, hit.yzw) <= 0.35 * length(g) * len) { continue; }
    let n = q_rot(w.quat, hit.yzw / len);
    let depth = -hit.x / len - max(err, 0.);
    // Stay on the entry side, even for a support thinner than the step.
    if (depth <= 0.005 * size || (dot(n, row_n) <= 0. && dot(n, offset - old_point) <= 0.1 * size)) { continue; }
    if (depth > deepest) {
      best = n;
      deepest = depth;
    }
  }
  let reach = max(0.35 * size, body_step[4u * bi + 1u].w);
  return adjust + best * max(0., min(deepest, reach) - dot(best, adjust));
}

// A coupled position projection distributes a secondary impact among
// all incident rows. A fixed endpoint cannot take its share of any
// remaining overlap. Recheck those half-spaces with the actual rotation
// and close the deepest one, before enforcing the overall travel bound.
fn project_fixed_impact(bi: u32, home: vec3f, com: vec3f, dx: vec3f, theta: vec3f,
                        feature: f32, project: bool, check_turn: bool) -> vec3f {
  let start = sm_off(bi);
  let end = min(MAX_ADJ_ITEMS, start + sm_deg(bi));
  let turn = q_from_rotvec(theta);
  var wall = 0xffffffffu;
  var anchor = vec3f(0);
  var face = vec3f(0);
  var nearest = 1e30;
  var release = 0.;
  let fall = length(params.gravity.xyz) * params.dt * params.dt;
  let up = -params.gravity.xyz / max(length(params.gravity.xyz), 1e-9);
  var deepest = -0.015 * feature;
  var adjust = vec3f(0);
  for (var i = start; i < end; i++) {
    let item = solver_ws[CSR_BASE_U32 + i];
    let h = (item & 0x1fffffffu) * ${RIGID_STRIDE}u;
    let row = contacts_hot[h];
    let side = (item & 0x20000000u) != 0u;
    let other = select(row.y, row.x, side) & 0x007fffffu;
    if (other < params.counts0.y) { continue; }
    let flags = row.x >> 24u;
    let geom = contacts_hot[h + 1u];
    let predicted = bitcast<f32>(geom.y);
    let reference = bitcast<f32>(geom.w);
    let normal = rigid_normal(geom.z) * select(1., -1., side);
    let point = rigid_point(row.y, geom.x, contacts_hot[h + 2u].z);
    let arm = select(vec3f(0), body_step[4u*other].xyz - home, side) + point - com;
    let displacement = dx + select(q_rot(turn, arm) - arm, vec3f(0), (flags & 8u) != 0u);
    let size = min(feature, body_step[4u*other + 2u].w);
    // Unpack the physical gap. Swept rows already refer to the entry plane.
    let margin = rigid_margin(reference, predicted, size, params, true);
    let gap = predicted + max(0., reference) + dot(normal, displacement) + select(margin, 0., (flags & 1u) != 0u);
    // Recover only compression present before the step. Positive
    // references are speculative and swept rows use an entry plane.
    if (params.counts1.w > 1u && (flags & 1u) == 0u && reference < -0.04 * size) {
      let compression = -reference - 0.04 * size;
      let lift = 0.25 * compression;
      release = max(release, lift * max(0., dot(up, normal)));
      // A slow impact can leave the same overlap on successive steps.
      // Correct the deepest loaded row by at most one free-fall step.
      if (!project && gap < min(-0.04 * size, deepest)) {
        deepest = gap;
        adjust = normal * min(-gap - 0.04 * size, min(lift, fall));
      }
    }
    if (gap < nearest) {
      nearest = gap;
      wall = other;
      anchor = arm + com;
      face = normal;
    }
    if (project && gap < deepest) {
      deepest = gap;
      adjust = normal * min(-gap, 0.35 * size);
    }
  }
  if (check_turn && wall != 0xffffffffu) {
    let fixed = poses_pred[wall];
    let q = q_norm(q_mul(turn, poses_pred[bi].quat));
    let offset = (home - fixed.home.xyz) - fixed.delta.xyz;
    let rel = offset + com + dx - q_rot(q, body_props(bi).com_mass.xyz);
    adjust = check_turned_support(bi, wall, rel, q, offset + anchor, face, feature, adjust);
  }
  // The support tag has served its purpose on the last post sweep.
  // Reserve its negative range for the positional correction only.
  if (release > 0.) {
    poses_pred[bi].s.w = -min(release, fall);
  }
  return dx + adjust;
}

// The CSR cursor and next-colour array are free between colour scatter
// and the first sweep. That sweep reuses both for refinement compaction.
fn path_index(bi: u32) -> u32 { return 128u + 2u * BODY_STRIDE + bi; }
fn path_offset(bi: u32) -> u32 { return 128u + 4u * BODY_STRIDE + bi; }
const PATH_START = 0x80000000u;
const PATH_NONE = 0x7fffffffu;
const PATH_STOP = 0x7ffffffeu;
const PATH_SLOW = 0x7ffffffdu;
const PATH_SUPPORT = 0x40000000u;

${pressureWgsl(true)}
${WGSL_SUPPORT_AXIS}
${WGSL_PIVOT}

// Transport the packed witnesses to the proposed level pose.
// A low point away from the pressure patch must not pass through
// the plane. balance_pivot already checked the common fixed wall.
fn clear_landing(c: PlaneContact, face: vec3f, depth: f32) -> bool {
  let bb = 4u * c.id;
  let pred = poses_pred[c.id];
  let start = sm_off(c.id);
  let size = min(body_step[bb + 2u].w, body_step[4u * c.wall + 2u].w);
  let old = poses_prev[c.id];
  let travel = body_step[bb + 1u].xyz - old.delta.xyz - q_rot(old.quat, body_props(c.id).com_mass.xyz);
  for (var k = start; k < start + sm_deg(c.id); k++) {
    let h = ${RIGID_STRIDE}u * support_row(k, 1u);
    let row = contacts_hot[h];
    let geom = contacts_hot[h + 1u];
    let n = rigid_normal(geom.z);
    if (dot(n, c.up) < 0.98) { return false; }
    let arm = rigid_point(row.y, geom.x, contacts_hot[h + 2u].z) - body_step[bb + 1u].xyz;
    let g = bitcast<f32>(geom.y);
    let reference = bitcast<f32>(geom.w);
    let gap = g + rigid_margin(reference, g, size, params, true) + max(0., reference);
    let lever = dot(face, q_rot_inv(pred.quat, arm));
    // Compare the witness height at prediction with its level
    // height. Allow for the packed lever and curved witness error.
    let height = c.height + dot(c.up, travel + arm);
    if (gap + (depth - lever - height) < -0.002 * size) { return false; }
  }
  return true;
}
${WGSL_RIGID_CURSOR}

// Identify a path with one support and at most one load at each
// body. Recheck every row on every step, including newly added pairs.
fn link_support(i: u32) {
  let g = params.gravity.xyz;
  let v = vels_pred[i];
  if (dot(g, g) < 1e-12 || any(v.w.xyz != vec3f(0))) { return; }
  let n = params.counts0.y;
  let start = sm_off(i);
  let end = start + sm_deg(i);
  if (end > MAX_ADJ_ITEMS) { return; }
  let floor_id = contacts_hot[${RIGID_STRIDE}u * support_row(start, 1u)].y & 0x007fffffu;
  var up = -normalize(g);
  if (floor_id >= n) { up = support_axis(poses_prev[floor_id].quat, up); }
  let approach = -dot(up, v.v.xyz);
  if (approach <= 0.) { return; }
  let sliding = length(cross(up, v.v.xyz)) > 1e-7 * approach;
  // A straight descent keeps the contact arms in the same tangent
  // plane even for long steps. Only sliding needs the short bound.
  if (sliding && body_step[i * 4u + 1u].w > 0.5 * impact_size(i) &&
      approach * params.dt > 0.2 * impact_size(i)) { return; }
  var below = PATH_NONE;
  var above = n;
  var mask = 0u;
  var clearance = 1e30;
  for (var j = start; j < end; j++) {
    let tag = solver_ws[CSR_BASE_U32 + j];
    let h = (tag & 0x1fffffffu) * ${RIGID_STRIDE}u;
    let m = contacts_hot[h];
    let geom = contacts_hot[h + 1u];
    let g_ref = bitcast<f32>(geom.w);
    if (((m.x >> 24u) & 9u) != 0u) { return; }
    let a = m.x & 0x007fffffu;
    let b = m.y & 0x007fffffu;
    let axis = rigid_normal(geom.z);
    let size = min(body_step[4u*a + 2u].w, body_step[4u*b + 2u].w);
    if (g_ref > 0.0005 * size) { return; }
    let gp = bitcast<f32>(geom.y);
    let gap = gp + rigid_margin(g_ref, gp, size, params, true) - dot(axis, free_travel(a) - free_travel(b));
    // Leave any overlap requiring a position correction to the sweeps.
    // Speculative points on the rim may be clear of the support plane.
    if (gap < -0.001 * size) { return; }
    // An extra speculative row against a fixed body can reach through
    // a whole layer. For straight translation, clearance at both ends
    // proves clearance throughout the (possibly arrested) free step.
    if (!sliding && b >= n && min(gp, gap) > 0.1 * size) { continue; }
    let w = dot(up, axis);
    if (abs(w) < 0.5) { return; }
    let side = (tag & 0x20000000u) != 0u;
    let other = select(b, a, side);
    if (sliding) {
      let slip = (v.v.xyz - up * dot(v.v.xyz, up)) * params.dt;
      if (other < n || gap + dot(axis, slip) < -0.001 * size) { return; }
    }
    if (select(w, -w, side) > 0.) {
      if (below != PATH_NONE && below != other) { return; }
      below = other;
      // Allow for stencil and packed-normal rounding. A resolved tilt
      // needs friction in reserve to balance a vertical load. Sliding
      // already uses the disk and requires a common plane.
      let limit = select(clamp(abs(w) * unpack2x16float(m.w).x, 0.0005, 0.01), 0.0005, sliding);
      let tol = select(1e-5, 0.00025, sliding) * size;
      let height = select(gap / abs(w), 0., gap <= tol);
      if (height < clearance - tol) { mask = 0u; }
      clearance = min(clearance, height);
      if (gap >= -tol && height <= clearance + tol && length(cross(axis, up)) <= limit) {
        mask |= 1u << (j - start);
      }
    } else {
      if (other >= n || (above != n && above != other)) { return; }
      above = other;
    }
  }
  // A speculative pair may have only one witness. It can stay in
  // flight. The pressure solve still requires three independent rows
  // before any vertical momentum is transferred.
  if (below != PATH_NONE && (!sliding || clearance == 0.)) {
    poses_curr[i].s = vec4f(f32(mask), max(0., clearance), 0, 0);
    solver_ws[path_index(i)] = PATH_SUPPORT | above;
    solver_ws[path_offset(i)] = below;
  }
}

// After a long slide recheck the rim, including rows carrying no load.
fn pressure_key(i: u32, slide: vec3f) -> f32 {
  return select(BALANCED_KEY, SLIDING_KEY, length(slide) * params.dt > 0.1 * impact_size(i));
}

// An old rim normal can tilt into a purely tangential slide. Bound
// the apparent penetration by the actual overlap along the support
// axis. Both SDFs are contained in their rotated local bounds.
fn slide_gap_bound(i: u32, wall: u32, normal: vec3f) -> f32 {
  let a = poses_curr[i];
  let b = poses_prev[wall];
  let sa = body_props(i);
  let sb = body_props(wall);
  let axis = nearest_axis(q_rot_inv(b.quat, normal));
  let up = q_rot(b.quat, axis);
  let d = body_rel_pos(a, b) + q_rot(a.quat, sa.bbox_c_r.xyz);
  return dot(d, up) - dot(axis, sb.bbox_c_r.xyz) - dot(abs(axis), sb.bbox_h_feat.xyz)
       - dot(abs(q_rot_inv(a.quat, up)), sa.bbox_h_feat.xyz);
}

// Only the top invocation may visit a reciprocal chain. At each
// contact plane balance the total incoming momentum and its moment.
// Stage pressures in unused rigid mode slots. No row or primal iterate
// changes unless the entire chain is feasible.
fn balance_column(top: u32) {
  let n = params.counts0.y;
  var up = -normalize(params.gravity.xyz);
  let base = solver_ws[path_offset(top)];
  if (base >= n) { up = support_axis(poses_prev[base].quat, up); }
  var reaction = up;
  var slide = vec3f(0);
  if (base >= n) {
    // For one body on a fixed support, all witnesses share a tangent
    // velocity. Clamp the impulse cancelling that velocity to the disk.
    let v = vels_pred[top].v.xyz;
    let incoming = -dot(v, up);
    let vt = v + incoming * up;
    if (length(vt) > 1e-7 * incoming) {
      let ci = support_row(sm_off(top), 1u);
      let mu = unpack2x16float(contacts_hot[ci * ${RIGID_STRIDE}u].w).x;
      let drag = vt * min(1., mu * incoming / length(vt));
      slide = vt - drag;
      reaction -= drag / incoming;
    }
  }
  // Project along the resultant. The weighted centroid in this basis
  // must be zero for the reaction to exert no moment about the COM.
  let u = normalize(cross(up, select(vec3f(1,0,0), vec3f(0,0,1), abs(up.x) > 0.85)));
  let v_axis = cross(up, u);
  let axes = transpose(mat2x3f(u - up * dot(u, reaction), v_axis - up * dot(v_axis, reaction)));
  var child = n;
  var i = top;
  for (var k = 0u; i < n; k++) {
    if (k >= 64u || solver_ws[path_index(i)] != (PATH_SUPPORT | child)) { return; }
    child = i;
    i = solver_ws[path_offset(i)];
  }

  // Follow straight free paths from the fixed support up. A body can
  // land inelastically once its parent has come to rest. Leave impacts
  // between two moving bodies to the coupled sweeps.
  var drop = 0.;
  var arrival = 0.;
  var grounded = true;
  for (i = child; i < n; i = solver_ws[path_index(i)] & ~PATH_SUPPORT) {
    let free = -dot(free_travel(i), up);
    let stop = drop + poses_curr[i].s.y;
    let tol = 1e-5 * impact_size(i);
    if (free * arrival > stop + tol) { return; }
    grounded = grounded && free + tol >= stop;
    drop = select(free, stop, grounded);
    arrival = select(1., stop / max(1e-20, free), grounded);
    poses_curr[i].home.w = select(-1., drop, grounded);
  }

  var load = 0.;
  var moment = vec2f(0);
  var last_home = vec3f(0);
  var last_com = vec3f(0);
  for (i = top; i < n; i = solver_ws[path_offset(i)]) {
    if (poses_curr[i].home.w < 0.) {
      poses_curr[i].s = vec4f(0);
      continue;
    }
    let st = body_props(i);
    let p = poses_prev[i];
    // The row stores the midpoint of the two predicted material
    // points. Translate the moment origin by the same half-step.
    let com = p.delta.xyz + 0.5 * free_travel(i) + q_rot(p.quat, st.com_mass.xyz);
    moment += load * (axes * ((last_home - p.home.xyz) + (last_com - com)));
    load -= st.com_mass.w * dot(vels_pred[i].v.xyz, up) * params.inv_dt;
    last_home = p.home.xyz;
    last_com = com;
    let start = sm_off(i);
    let mask = u32(poses_curr[i].s.x);
    let scale = 1. / st.bbox_c_r.w;
    let pressure = support_pressure(start, mask, p.home.xyz, com, axes * scale, moment * (scale / load));
    if (pressure.mask == 0u) {
      // A refresh can leave the sampled points on one side of the
      // COM. For a single fixed patch check the material itself
      // before treating the missing pressure as a tipping moment.
      if (base >= n && poses_pred[i].s.w == 1.) {
        _ = balance_pivot(i, sm_deg(i), min(st.bbox_c_r.w, st.bbox_h_feat.w), false);
      }
      return;
    }
    poses_curr[i].s = vec4f(f32(pressure.mask), pressure.slope * scale * load, pressure.intercept * load);
  }

  for (i = top; i < n; i = solver_ws[path_offset(i)]) {
    let p = poses_prev[i];
    let com = p.delta.xyz + 0.5 * free_travel(i) + q_rot(p.quat, body_props(i).com_mass.xyz);
    let pressure = poses_curr[i].s;
    let start = sm_off(i);
    let parent = solver_ws[path_offset(i)];
    for (var j = 0u; j < sm_deg(i); j++) {
      let tag = solver_ws[CSR_BASE_U32 + start + j];
      let ci = tag & 0x1fffffffu;
      let h = ci * ${RIGID_STRIDE}u;
      let m = contacts_hot[h];
      let side = (tag & 0x20000000u) != 0u;
      if ((select(m.y, m.x, side) & 0x007fffffu) != parent) { continue; }
      let r = support_point(ci, p.home.xyz, com, axes);
      let weight = max(0., pressure.w + dot(pressure.yz, r));
      let force = select(0., weight, (u32(pressure.x) & (1u << j)) != 0u);
      let axis = rigid_normal(contacts_hot[h + 1u].z);
      let t = rigid_tangent(axis, m.y);
      let cosine = abs(dot(axis, reaction));
      let disk = cosine * unpack2x16float(m.w).x;
      let ft = vec2f(dot(reaction, t), dot(reaction, cross(axis, t))) * select(-1., 1., side);
      let tangent = ft / max(1e-20, max(length(ft), disk));
      contacts_hot[h + 2u] = vec4u(bitcast<u32>(-force * cosine), pack2x16snorm(tangent), contacts_hot[h + 2u].zw);
    }
    let height = poses_curr[i].home.w;
    if (height >= 0.) {
      let travel = slide * params.dt - height * up;
      poses_curr[i] = p;
      poses_curr[i].delta = vec4f(p.delta.xyz + travel, p.delta.w);
      poses_pred[i].home.w = -1.;
      poses_pred[i].s = vec4f(slide, 0);
      body_step[4u*i + 2u] = vec4f(travel - free_travel(i), body_step[4u*i + 2u].w);
    } else {
      poses_curr[i] = poses_pred[i];
      poses_curr[i].s = vec4f(0);
    }
    body_step[4u*i + 3u] = vec4f(0, 0, 0, pressure_key(i, slide));
  }
}

fn balance_pivot(i: u32, count: u32, size: f32, try_column: bool) -> bool {
  let start = sm_off(i);
  if (start + count > MAX_ADJ_ITEMS) { return false; }
  let h = ${RIGID_STRIDE}u * support_row(start, 1u);
  let row = contacts_hot[h];
  let wall = row.y & 0x007fffffu;
  if (wall < params.counts0.y) { return false; }
  let w = poses_prev[wall];
  let local = nearest_axis(q_rot_inv(w.quat, rigid_normal(contacts_hot[h + 1u].z)));
  let up = normalize(q_rot(w.quat, local));
  if (dot(up, params.gravity.xyz) >= 0.) { return false; }
  let v = vels_pred[i];
  let old = poses_prev[i];
  // Leave a straight, level landing to the column solve. It can
  // assign the steady pressure to the existing material sites.
  let down = q_rot_inv(old.quat, -up);
  if (try_column && all(v.w.xyz == vec3f(0)) && length(cross(up, v.v.xyz)) < 1e-7 * length(v.v.xyz) &&
      length(cross(down, nearest_axis(down))) < 1e-6) {
    link_support(i);
    if (solver_ws[path_index(i)] != PATH_SLOW) { return true; }
  }
  for (var j = 0u; j < count; j++) {
    let k = ${RIGID_STRIDE}u * support_row(start + j, 1u);
    let m = contacts_hot[k];
    if ((m.y & 0x007fffffu) != wall || (m.x & 0x01000000u) != 0u) { return false; }
  }
  let st = body_props(i);
  let pred = poses_pred[i];
  let solved = plane_response(i, wall, local, up, unpack2x16float(row.w).x, size);
  if (!solved.valid) { return false; }

  let cm = st.com_mass.xyz;
  let arm = q_rot(old.quat, cm);
  let next = q_rot(solved.q, cm);
  let dx = solved.shift + (arm - next);
  let bias = solved.shift + (old.delta.xyz + arm - body_step[4u*i + 1u].xyz);
  poses_curr[i] = BodyPose(old.home, vec4f(old.delta.xyz + dx, old.delta.w), solved.q, vec4f(solved.w, 0));
  poses_pred[i].home.w = -2.;
  poses_pred[i].s = vec4f(solved.v - cross(solved.w, next), 0);
  body_step[4u*i + 2u] = vec4f(bias, st.bbox_h_feat.w);
  // Only pure translation needs the extra slide check. A pivot
  // already verified the rotated material points at both ends.
  let slide = select(vec3f(0), solved.v, all(solved.w == vec3f(0)));
  body_step[4u*i + 3u] = vec4f(q_diff_world(solved.q, pred.quat), pressure_key(i, slide));
  // Keep the material witnesses but discard duals attached to the
  // old patch. The new reaction generally acts at different sites.
  for (var j = 0u; j < count; j++) {
    let k = ${RIGID_STRIDE}u * support_row(start + j, 1u) + 2u;
    contacts_hot[k] = vec4u(0u, 0u, contacts_hot[k].zw);
  }
  return true;
}

// A reaction through the COM can carry a rolling body without exerting
// torque. Friction can still transfer momentum into spin. Verify both
// fields along the resulting path before accepting the impulse.
fn balance_point(bi: u32, count: u32, size: f32) -> bool {
  let g = params.gravity.xyz * params.dt;
  let fall = length(g);
  if (fall < 1e-8) { return false; }
  let old = poses_prev[bi];
  let pred = poses_pred[bi];
  let st = body_props(bi);
  let v = vels_pred[bi];
  let up = -g / fall;
  let c0 = q_rot(old.quat, st.com_mass.xyz);
  let c1 = q_rot(pred.quat, st.com_mass.xyz);
  let vel = v.v.xyz + cross(v.w.xyz, c1);
  let incoming = -dot(vel, up);
  if (abs(incoming - fall) > 1e-4 * fall) { return false; }
  let tangent = vel + incoming * up;
  let travel = params.dt * tangent;
  let start = sm_off(bi);
  if (start + count > MAX_ADJ_ITEMS) { return false; }
  let h = ${RIGID_STRIDE}u * support_row(start, 1u);
  let row = contacts_hot[h];
  let wall = row.y & 0x007fffffu;
  let p = poses_prev[wall];
  let fixed = body_props(wall);
  let pair_size = min(st.bbox_h_feat.w, fixed.bbox_h_feat.w);
  // Project the existing contact onto the load axis, then take one
  // Newton step along that axis against the fixed field.
  let com = body_rel_pos(old, p) + c0;
  let point = rigid_point(row.y, contacts_hot[h + 1u].x, contacts_hot[h + 2u].z);
  let offset = dot(up, old.delta.xyz + c0 - point);
  let depth = point_depth(wall, com, up, offset);
  let tol = 2e-5 * size;
  let arm = -depth * up;
  let mu = unpack2x16float(row.w).x;
  let midpoint = old.delta.xyz + c0 + arm + 0.5 * travel;
  // Require one nearby supporting row. Test every physical gap with
  // the proposed normal correction, removing impact padding first.
  var closest = 1e30;
  var anchor = h;
  for (var j = 0u; j < count; j++) {
    let k = ${RIGID_STRIDE}u * support_row(start + j, 1u);
    let head = contacts_hot[k];
    if ((head.y & 0x007fffffu) != wall || (head.x & 0x01000000u) != 0u) { return false; }
    let geom = contacts_hot[k + 1u];
    let n = rigid_normal(geom.z);
    let a = dot(n, up);
    let gp = bitcast<f32>(geom.y);
    let reference = bitcast<f32>(geom.w);
    let margin = rigid_margin(reference, gp, pair_size, params, true);
    let gap = gp + margin + a * incoming * params.dt;
    if (a < 0.5 || gap < -tol) { return false; }
    let pt = rigid_point(head.y, geom.x, contacts_hot[k + 2u].z);
    let r = length(pt - midpoint);
    if (a >= 0.999 && r < closest) {
      closest = r;
      anchor = k;
    }
  }
  if (closest > 0.05 * size + 0.6 * length(travel)) { return false; }
  let solved = point_motion(bi, wall, up, com, depth, tangent, incoming, tol, mu);
  if (!solved.valid) { return false; }

  let next = q_rot(solved.q, st.com_mass.xyz);
  let delta = old.delta.xyz + (c0 - next) + solved.shift;
  poses_curr[bi] = BodyPose(old.home, vec4f(delta, pred.delta.w), solved.q, vec4f(solved.w, 0));
  poses_pred[bi].home.w = -2.;
  poses_pred[bi].s = vec4f(solved.v - cross(solved.w, next), 0.);
  let shift = solved.shift + (old.delta.xyz + c0 - body_step[4u*bi + 1u].xyz);
  body_step[4u*bi + 2u] = vec4f(shift, st.bbox_h_feat.w);
  body_step[4u*bi + 3u] = vec4f(q_diff_world(solved.q, pred.quat), BALANCED_KEY);
  let load = -st.com_mass.w * incoming * params.inv_dt;
  let n = rigid_normal(contacts_hot[anchor + 1u].z);
  let t1 = rigid_tangent(n, contacts_hot[anchor].y);
  let t2 = cross(n, t1);
  let drag = (tangent - solved.v) / max(mu * incoming, 1e-20);
  let ft = pack2x16snorm(vec2f(dot(drag, t1), dot(drag, t2)));
  for (var j = 0u; j < count; j++) {
    let k = ${RIGID_STRIDE}u * support_row(start + j, 1u);
    let dual = select(vec2u(0), vec2u(bitcast<u32>(load), ft), k == anchor);
    contacts_hot[k + 2u] = vec4u(dual, contacts_hot[k + 2u].zw);
  }
  return true;
}

// A swept row locked against rotation has a single translational
// impulse. Resolve it at entry and integrate the remaining fraction
// with the outgoing velocity. Differencing the whole displacement
// here would carry the pre-impact velocity into the next step.
fn arrest_crossing(bi: u32) -> bool {
  let start = sm_off(bi);
  if (start >= MAX_ADJ_ITEMS) { return false; }
  let h = ${RIGID_STRIDE}u * support_row(start, 1u);
  let row = contacts_hot[h];
  if (((row.x >> 24u) & 9u) != 9u || (row.y & 0x007fffffu) < params.counts0.y) { return false; }
  let geom = contacts_hot[h + 1u];
  let n = rigid_normal(geom.z);
  let d = free_travel(bi);
  let approach = -dot(n, d);
  let gap = bitcast<f32>(geom.y);
  if (gap > 0. || gap < -approach || approach < 1e-8) { return false; }
  let tangent = d + approach * n;
  let disk = unpack2x16float(row.w).x * approach;
  let impulse = -tangent * min(1., disk / max(1e-20, length(tangent)));
  let slide = tangent + impulse;
  let travel = mix(d, slide, -gap / approach);
  let p = poses_prev[bi];
  poses_curr[bi] = p;
  poses_curr[bi].delta = vec4f(p.delta.xyz + travel, p.delta.w);
  poses_pred[bi].home.w = -1.;
  poses_pred[bi].s = vec4f(slide * params.inv_dt, 0.);
  body_step[4u*bi + 2u] = vec4f(travel - d, body_step[4u*bi + 2u].w);
  body_step[4u*bi + 3u] = vec4f(0, 0, 0, BALANCED_KEY);
  let load = -body_props(bi).com_mass.w * approach * params.inv_dt2;
  let t = rigid_tangent(n, row.y);
  let ft = -vec2f(dot(impulse, t), dot(impulse, cross(n, t))) / max(1e-20, disk);
  contacts_hot[h + 2u] = vec4u(bitcast<u32>(load), pack2x16snorm(ft), contacts_hot[h + 2u].zw);
  return true;
}

@compute @workgroup_size(64)
fn init_avbd_link(wg: Wg, @builtin(local_invocation_id) lid: vec3u) {
  let bi = flat_id(wg, lid);
  let n = params.counts0.y;
  if (bi >= n) { return; }
  let bb = bi * 4u;
  let size = impact_size(bi);
  let travel = body_step[bb + 1u].w;
  // A slow body can be the end of a path. A fast body with no contact
  // ahead is in free flight and cannot arrest a column.
  let counts = solver_ws[path_index(bi)] >> CURSOR_BITS;
  let fixed_rows = counts & 31u;
  let pairs = counts >> 5u;
  solver_ws[path_index(bi)] = PATH_SLOW;
  let st = body_props(bi);
  // An incoming neighbour can reload a floor contact within the same
  // sweep. Only relax unused rows when every other endpoint is fixed.
  // Scatter counted fixed rows in the high bits of the cursor. Use the
  // last unused mode slot until velocity recovery.
  let count = sm_deg(bi);
  if (count > 0u && count <= 16u && fixed_rows == count && travel < 0.35 * st.bbox_h_feat.w) {
    poses_pred[bi].s.w = 1.;
  } else if (fixed_rows != 0u || count >= 32u) {
    // A mixed or fast patch still needs a fixed-plane check. Include
    // long lists when the packed count could have wrapped to zero.
    poses_pred[bi].s.w = 2.;
  }
  let patch_size = min(st.bbox_c_r.w, st.bbox_h_feat.w);
  let turn = body_step[bb].w;
  if (turn < 1e-6 && count == 1u && fixed_rows == 1u && arrest_crossing(bi)) { return; }
  if (count > 0u && count <= 16u && fixed_rows == count && near_plane(travel, turn, patch_size, st.bbox_c_r.w) &&
      balance_pivot(bi, count, patch_size, true)) { return; }
  // Test a sliding point before linking columns. A body with
  // zero initial spin may develop a moment from friction alone.
  if (turn <= 1. && travel <= 0.8 * patch_size && count > 0u && count <= 8u && count == fixed_rows &&
      (turn >= 1e-6 || length(cross(vels_pred[bi].v.xyz, params.gravity.xyz)) >
        1e-5 * params.dt * dot(params.gravity.xyz, params.gravity.xyz)) &&
      balance_point(bi, count, patch_size)) { return; }
  // Each link admits one load and one support. Allow extra fixed
  // manifolds for the clearance test. The temporary f32 row mask is
  // exact through 24 bits. Swept and turning rows stay in the solver.
  if ((pairs <= 2u || fixed_rows > 0u) && (travel <= 1.25 * patch_size || fixed_rows == count) &&
      turn < 1e-6 && count > 0u && count <= 24u) {
    link_support(bi);
    if (solver_ws[path_index(bi)] != PATH_SLOW) { return; }
  }
  if (travel <= 0.4 * size) { return; }
  if (sm_deg(bi) == 0u) { return; }
  if (travel < 1.5 * body_step[bb].w * body_props(bi).bbox_c_r.w) { return; }
  let d = free_travel(bi);
  let dist = length(d);
  if (dist <= 0.4 * size) { return; }
  let axis = d / dist;
  let inv_mass = poses_prev[bi].delta.w;

  // Consider corrections -x_i axis. For an approaching row from i to j
  // with direction cosine w, the linear constraint is
  //     gap + w (x_i - x_j) >= 0.
  // Choose the largest possible stop, bounding x_j by free travel.
  // Neighbour data is common to every row in a contact manifold.
  let start = sm_off(bi);
  let end = min(start + sm_deg(bi), MAX_ADJ_ITEMS);
  var together = false;
  var last = n;
  var advance = 0.;
  var eligible = false;
  var best = 0.;
  var increment = 0.;
  var next = PATH_NONE;
  for (var j = start; j < end; j++) {
    let item = solver_ws[CSR_BASE_U32 + j];
    let hb = (item & 0x1fffffffu) * ${RIGID_STRIDE}u;
    let side = (item & 0x20000000u) != 0u;
    let geom = contacts_hot[hb + 1u];
    let w = select(-1., 1., side) * dot(axis, rigid_normal(geom.z));
    if (w < 0.5 && w > -0.45) { continue; }
    let row = contacts_hot[hb];
    let other = select(row.y, row.x, side) & 0x007fffffu;
    if (other < n && other != last) {
      last = other;
      let v = free_travel(other);
      together = together || length(d - v) < 0.4 * dist;
      advance = max(0., dot(axis, v));
      let pose = poses_prev[other];
      eligible = pose.delta.w <= 4. * inv_mass && dot(axis, body_rel_pos(pose, poses_prev[bi])) > 0.;
    }
    if (w < 0.5 || (other < n && !eligible)) { continue; }
    let step = -(bitcast<f32>(geom.y) + abs(bitcast<f32>(geom.w))) / w;
    let bound = step + select(0., advance, other < n);
    if (bound > best || (bound == best && step > increment)) {
      next = select(PATH_STOP, other, other < n);
      best = bound;
      increment = step;
    }
  }
  solver_ws[path_index(bi)] = next | select(0u, PATH_START, together && best > 0.);
  solver_ws[path_offset(bi)] = bitcast<u32>(increment);
}

@compute @workgroup_size(64)
fn init_avbd_impact(wg: Wg, @builtin(local_invocation_id) lid: vec3u) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.y) { return; }
  let link = solver_ws[path_index(bi)];
  if (link == (PATH_SUPPORT | params.counts0.y)) { balance_column(bi); }
  if (link < PATH_START) { return; }
  let d = free_travel(bi);
  let dist = length(d);
  let axis = d / dist;
  var cur = bi;
  var offset = 0.;
  // Reject cycles and paths that cannot close their intervening gaps.
  // If the path is too long, keep the ordinary predictor warm start.
  for (var k = 0u; k < 24u; k++) {
    let raw = solver_ws[path_index(cur)] & ~PATH_START;
    let next = select(raw, PATH_SLOW, raw >= PATH_SUPPORT && raw < PATH_SLOW);
    if (next == PATH_NONE) { return; }
    if (next != PATH_SLOW) { offset += bitcast<f32>(solver_ws[path_offset(cur)]); }
    if (next == PATH_STOP || next == PATH_SLOW) {
      // A slow neighbour can bear a falling column. Do not assume
      // that it can also oppose a lateral impact. Without gravity
      // only a path reaching a static contact can arrest the motion.
      let g = params.gravity.xyz;
      if (next == PATH_SLOW && dot(g, axis) <= 0.8 * length(g)) { return; }
      if (offset > 0.) {
        // Drop the support guess on a closing path. Start from free
        // motion at moderate speed, then blend in the predicted stop.
        let size = impact_size(bi);
        let brake = min(dist, offset) * smoothstep(0.9 * size, 1.2 * size, dist);
        body_step[bi * 4u + 2u] = vec4f(-brake * axis, body_step[bi * 4u + 2u].w);
      }
      return;
    }
    if (dot(axis, body_rel_pos(poses_prev[next], poses_prev[cur])) <= 0.) { return; }
    if (offset + max(0., dot(axis, free_travel(next))) <= 0.) { return; }
    cur = next;
  }
}
`;
