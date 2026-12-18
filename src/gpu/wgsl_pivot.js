import { WGSL_ROLLING } from './wgsl_rolling.js';

// A contact with a fixed plane can lose one rotational degree of
// freedom at a time. Solve for a pressure patch or two loaded points
// on a pivot line. The bounds supply trial points only. Both fields
// have to support the motion and all impulses must be compressive and
// in the friction disk. Failure leaves the coupled AVBD problem intact.
export const WGSL_PIVOT = /* wgsl */ `
const PLANE_TURN_LIMIT = 0.32;

fn on_surface(field: u32, q: vec4f, x: vec3f, n: vec3f, tol: f32) -> bool {
  let f = eval_shape_grad(field, q_rot_inv(q, x), vec4f(0), params.time);
  let slope = length(f.yzw);
  return slope > 1e-6 && abs(f.x) <= tol * slope && length(f.yzw - slope * q_rot_inv(q, n)) <= 0.00025 * slope;
}

// Move the approximate contact along the load axis to the actual
// surface. A warm witness can be off the surface by more than tol.
fn point_depth(wall: u32, com: vec3f, up: vec3f, offset: f32) -> f32 {
  let q = poses_prev[wall].quat;
  let field = body_props(wall).info.x;
  let f = eval_shape_grad(field, q_rot_inv(q, com - up * offset), vec4f(0), params.time);
  let slope = dot(f.yzw, q_rot_inv(q, up));
  if (slope < 1e-6) { return -1.; }
  return offset + f.x / slope;
}

// A single pressure centre under the COM has no normal moment. For
// slip on a principal tangent, a unit change in linear speed changes
// the contact speed by 1 + m r²/I. Integrate only until rolling starts.
// Twist or rotation of the slip direction needs the coupled solve.
fn point_motion(i: u32, wall: u32, up: vec3f, com: vec3f, depth: f32,
                tangent: vec3f, fall: f32, tol: f32, mu: f32) -> PlaneMotion {
  let st = body_props(i);
  if (depth <= tol || depth > 2. * st.bbox_c_r.w) { return PlaneMotion(); }
  let arm = -depth * up;
  let w = vels_pred[i].w.xyz;
  let free = poses_pred[i].quat;
  let dt = params.dt;
  let slip = tangent + cross(w, arm);
  let speed = length(slip);
  let epsilon = 0.0002 * max(fall, length(tangent));
  if (mu > 0. && abs(dot(w, up)) * depth > epsilon) { return PlaneMotion(); }
  var motion = PlaneMotion(true, dt * tangent, free, tangent, w);
  if (mu > 0. && speed > epsilon) {
    let direction = slip / speed;
    let axis = cross(up, direction);
    if (length(cross(axis, w)) * depth > epsilon) { return PlaneMotion(); }
    // Over a very short step a flat face can pass the endpoint
    // tolerances. A point response also requires the same centre of
    // curvature on either side of the loaded normal.
    let old = poses_prev[i].quat;
    let center = q_rot(old, st.com_mass.xyz);
    for (var j = 0u; j < 2u; j++) {
      let ray = normalize(up + select(-0.02, 0.02, j == 1u) * direction);
      if (!on_surface(st.info.x, old, center - depth * ray, -ray, tol)) { return PlaneMotion(); }
    }
    let basis = q_mul(free, st.q_principal);
    let local = q_rot_inv(basis, axis);
    let moment = local * st.eig_mu.xyz;
    let inertia = dot(moment, local);
    if (inertia <= 0. || length(cross(moment, local)) > 1e-4 * inertia) { return PlaneMotion(); }
    let response = st.com_mass.w * depth / inertia;
    let drag = min(mu * fall, speed / (1. + depth * response));
    let dv = -drag * direction;
    let dw = response * drag * axis;
    // Drag acts at the Coulomb limit for the sliding part of
    // the step. Carry the final speed over the rest of it.
    let time = dt * (1. - 0.5 * drag / max(mu * fall, 1e-20));
    let q = q_norm(q_mul(q_from_rotvec(time * dw), free));
    motion = PlaneMotion(true, dt * tangent + time * dv, q, tangent + dv, w + dw);
  }
  // Check both fields along the loaded path. An edge, change of
  // curvature or different material feature can invalidate the step.
  let field = body_props(wall).info.x;
  let p = poses_prev[wall];
  for (var j = 0u; j < 3u; j++) {
    let t = 0.5 * f32(j);
    let q = q_norm(mix(poses_prev[i].quat, motion.q, t));
    if (!on_surface(st.info.x, q, q_rot(q, st.com_mass.xyz) + arm, -up, tol) ||
        !on_surface(field, p.quat, com + arm + t * motion.shift, up, tol)) { return PlaneMotion(); }
  }
  return motion;
}

struct PlaneContact {
  id: u32,
  wall: u32,
  up: vec3f,
  com: vec3f, // relative to the fixed body
  height: f32,
  v: vec3f, // incoming COM velocity
  momentum: vec3f, // angular momentum about the COM
  mu: f32,
  size: f32,
}
struct PlaneMotion {
  valid: bool,
  shift: vec3f, // displacement of the COM
  q: vec4f,
  v: vec3f, // outgoing COM velocity
  w: vec3f,
}

fn wall_point(c: PlaneContact, x: vec3f) -> bool {
  return on_surface(body_props(c.wall).info.x, poses_prev[c.wall].quat, x, c.up, 2e-5 * c.size);
}

struct Landing {
  valid: bool,
  q: vec4f,
  face: vec3f,
  drop: f32,
  approach: f32,
  spin: f32,
  sine: f32,
  spread: vec3f,
}

// Bound the time to reach the next level orientation. Both the drop
// and the rotation must be reachable before testing a new contact.
fn plane_landing(c: PlaneContact) -> Landing {
  let up = c.up;
  let approach = -dot(c.v, up);
  if (approach <= 0.) { return Landing(); }
  let st = body_props(c.id);
  let old = poses_prev[c.id].quat;
  let down = nearest_axis(q_rot_inv(old, -up));
  let direction = q_rot(old, down);
  let axis = cross(direction, -up);
  let sine = length(axis);
  let cosine = dot(direction, -up);
  let height = dot(down, st.bbox_c_r.xyz - st.com_mass.xyz) + dot(abs(down), st.bbox_h_feat.xyz);
  var drop = c.height - height;
  let tol = 2e-5 * c.size;
  let spin = dot(vels_pred[c.id].w.xyz, axis) / max(sine, 1e-7);
  let reach = params.dt * (approach + st.bbox_c_r.w * max(0., spin));
  if (cosine < cos(PLANE_TURN_LIMIT) || sine * st.bbox_c_r.w > reach + tol ||
      drop > params.dt * approach + tol) { return Landing(); }
  var spread = vec3f(0);
  if (drop < -tol) {
    // A conservative bound can extend beyond a face. Test the axis
    // through the COM, then a broader stencil for a recessed centre.
    // A root is a proposal only. Every row must clear the level plane.
    let trial = st.com_mass.xyz + c.height * down;
    for (var probe = 0u; ; probe++) {
      let d = eval_shape_grad(st.info.x, trial + spread, vec4f(0), params.time);
      let slope = dot(d.yzw, down);
      if (slope > max(1e-6, 0.98 * length(d.yzw))) {
        drop = d.x / slope;
        if (drop <= params.dt * approach + tol && drop >= -0.001 * c.size &&
            clear_landing(c, down, c.height - drop)) { break; }
      }
      if (probe != 0u) { return Landing(); }
      spread = 0.5 * (vec3f(1) - abs(down)) * st.bbox_h_feat.xyz;
    }
  }
  let q = select(q_norm(q_mul(q_norm(vec4f(1. + cosine, axis)), old)), old, sine < 1e-7);
  return Landing(true, q, down, drop, approach, spin, sine, spread);
}

// Balance both the incoming momentum and the braking moment at a
// landing. Four equal reactions around the centre of pressure can
// supply a pure couple with their unused tangential capacity.
fn land_on_patch(c: PlaneContact, hit: Landing) -> PlaneMotion {
  let up = c.up;
  let st = body_props(c.id);
  let approach = hit.approach;
  let drop = hit.drop;
  let height = c.height - drop;
  let tol = 2e-5 * c.size;
  let tangent = c.v + up * approach;
  let drag = tangent * min(1., c.mu * approach / max(1e-20, length(tangent)));
  let reaction = up - drag / approach;
  let couple = -c.momentum / (st.com_mass.w * approach);
  let arm = cross(up, couple) - height * reaction;
  let twist = dot(up, couple - cross(arm, reaction));
  let reserve = max(0., c.mu - length(drag) / approach);
  // Near a rim the centre of pressure can still lie on the support
  // while a fixed-radius stencil would extend beyond it. Only shrink
  // the probe if the remaining friction can still supply the twist.
  let extent = st.bbox_h_feat.xyz - abs(q_rot_inv(hit.q, arm) + st.com_mass.xyz - st.bbox_c_r.xyz);
  let room = select(extent, vec3f(st.bbox_c_r.w), abs(hit.face) > vec3f(0.5));
  let width = clamp(0.5 * min(room.x, min(room.y, room.z)), 5. * tol, 0.08 * c.size);
  let radius = max(width, max(0., abs(twist) - 1e-6 * c.size) / max(reserve, 1e-7));
  if (radius > st.bbox_c_r.w) { return PlaneMotion(); }

  let q = hit.q;
  let slide = tangent - drag;
  let shift = params.dt * slide + drag * (max(0., drop) / approach) - up * drop;
  var u = radius * normalize(cross(up, select(vec3f(1,0,0), vec3f(0,1,0), abs(up.x) > 0.75)));
  var v = cross(up, u);
  if (any(hit.spread != vec3f(0))) {
    // Opposite equal loads cancel in pairs. The two diagonals have
    // equal length, so the same friction budget supplies the twist.
    if (length(hit.spread) < radius) { return PlaneMotion(); }
    u = q_rot(q, hit.spread);
    let side = nearest_axis(hit.spread);
    v = q_rot(q, hit.spread - 2. * side * dot(hit.spread, side));
  }
  for (var j = 0u; j < 4u; j++) {
    let r = arm + select(-1., 1., (j & 1u) == 0u) * select(u, v, j >= 2u);
    if (!on_surface(st.info.x, q, r + q_rot(q, st.com_mass.xyz), -up, tol) ||
        !wall_point(c, c.com + shift + r)) { return PlaneMotion(); }
  }
  return PlaneMotion(true, shift, q, slide, vec3f(0));
}

// Intersect the normals at two SDF samples to estimate the local
// centre of curvature. This also works on expression fields. A sharp
// crease has zero radius. Verify the estimate again after rolling.
fn pivot_site(field: u32, size: f32, corner: vec3f, dir: vec3f) -> vec4f {
  let f = eval_shape_grad(field, corner, vec4f(0), params.time);
  if (abs(f.x) <= 2e-5 * size) { return vec4f(corner, 0); }
  let slope = length(f.yzw);
  let miss = vec4f(0, 0, 0, -1);
  if (slope < 1e-6 || f.x <= 0. || f.x > 0.025 * size * slope) { return miss; }
  let n = f.yzw / slope;
  let d = f.x / slope;
  let a = nearest_axis(n);
  let t = a - dot(n, a) * n;
  if (length(t) < 0.1) { return miss; }
  let step = 0.5 * d * normalize(t);
  let h = eval_shape_grad(field, corner + step, vec4f(0), params.time);
  let det = dot(h.yzw, step);
  if (det <= 0.) { return miss; }
  let distance = dot(step, step) * dot(h.yzw, n) / det;
  let radius = distance - d;
  if (radius <= 0. || radius > 0.1 * size) { return miss; }
  return vec4f(corner - distance * n + radius * dir, radius);
}

fn pivot_witnesses(c: PlaneContact, q: vec4f, x: vec3f, center: vec3f, span: vec3f, curved: bool) -> bool {
  let st = body_props(c.id);
  let tol = 2e-5 * c.size;
  for (var j = -1; j <= 1; j++) {
    let p = x + f32(j) * span;
    if (curved) {
      if (!on_surface(st.info.x, q, q_rot(q, p), -c.up, tol)) { return false; }
    } else if (abs(eval_shape(st.info.x, p, vec4f(0), params.time)) > tol) { return false; }
    if (!wall_point(c, center + q_rot(q, p - st.com_mass.xyz))) { return false; }
  }
  return true;
}

fn roll_on_line(c: PlaneContact, hit: Landing, switch_pivot: bool) -> PlaneMotion {
  let up = c.up;
  let st = body_props(c.id);
  let mass = st.com_mass.w;
  var old = poses_prev[c.id].quat;
  var dir = q_rot_inv(old, -up);
  var signs = select(sign(dir), vec3f(0), abs(dir) < vec3f(1e-6));
  var landing = vec3f(0);
  var dt = params.dt;
  if (switch_pivot) {
    // Too much angular momentum for a pressure patch to stop. At
    // touchdown try the opposite edge and integrate the rest of the
    // step around it. Verify its material sites at both ends below.
    if (!hit.valid || hit.spin <= 0. || dot(signs, signs) != 2.) { return PlaneMotion(); }
    let time = min(dt, max(hit.drop / hit.approach, hit.sine / hit.spin));
    dt -= time;
    landing = time * (c.v + up * hit.approach) - up * hit.drop;
    old = hit.q;
    dir = hit.face;
    signs = 2. * dir - signs;
  }
  // At lift-off the trailing side unloads first. Try the leading
  // extremum and reject it if the computed rotation loads another.
  if (dot(signs, signs) < 1.5) {
    let v = q_rot_inv(old, c.v);
    // At a pivot change pick the edge moving into the wall. At zero
    // angular speed use the side loaded by the braking torque.
    let closing = cross(dir, q_rot_inv(old, vels_pred[c.id].w.xyz));
    let leading = select(v - dir * dot(dir, v), closing, length(closing) > 1e-7);
    if (length(leading) < 1e-7) { return PlaneMotion(); }
    signs += nearest_axis(leading);
  }
  if (dot(signs, signs) != 2.) { return PlaneMotion(); }
  let corner = select(st.com_mass.xyz, st.bbox_c_r.xyz + signs * st.bbox_h_feat.xyz, signs != vec3f(0));
  let site = pivot_site(st.info.x, c.size, corner, dir);
  if (site.w < 0.) { return PlaneMotion(); }
  let arm = q_rot(old, site.xyz - st.com_mass.xyz);
  let gap = c.height + dot(landing + arm, up);
  let line = vec3f(1) - abs(signs);
  let axis = normalize(q_rot(old, line));
  let lever = 0.14 * c.size;
  if (abs(gap) > 2e-5 * c.size ||
      !pivot_witnesses(c, old, site.xyz, c.com + landing, lever * line, site.w > 0.)) { return PlaneMotion(); }

  // Conserve angular momentum along the pivot. J is the moment
  // about that line including the parallel-axis term.
  let qp = q_mul(old, st.q_principal);
  let ia = q_rot(qp, st.eig_mu.xyz * q_rot_inv(qp, axis));
  let inertia = dot(axis, ia);
  let tangent = cross(axis, arm);
  let j = inertia + mass * dot(tangent, tangent);
  var speed = dot(axis, c.momentum - cross(arm, mass * c.v)) / j;
  var slip = vec3f(0);
  var impulse = -mass * (speed * tangent + c.v);
  let normal = dot(impulse, up);
  if (length(cross(impulse, up)) > c.mu * normal) {
    // The rolling constraint needs too much static friction. Solve
    // the normal speed with the tangential impulse on the disk rim.
    let side = cross(axis, up);
    let direction = sign(dot(impulse, side)) * side;
    let reaction = up + c.mu * direction;
    let torque = dot(tangent, reaction);
    let free = dot(axis, c.momentum) / inertia;
    let coeff = dot(up, tangent);
    let slope = 1. / mass + coeff * torque / inertia;
    if (slope <= 0.) { return PlaneMotion(); }
    let load = -(dot(up, c.v) + coeff * free) / slope;
    if (load <= 0.) { return PlaneMotion(); }
    speed = free + load * torque / inertia;
    impulse = reaction * load;
    slip = c.v + impulse / mass + speed * tangent;
    if (dot(direction, slip) > 1e-6 || abs(dot(axis, slip)) > 1e-5 * length(c.v)) { return PlaneMotion(); }
    slip -= up * dot(up, slip);
  }

  // Two reactions at +/- lever must provide the residual couple.
  let couple = speed * ia - c.momentum - cross(arm, impulse);
  let difference = cross(couple, axis) / lever;
  for (var k = 0u; k < 2u; k++) {
    let force = impulse + select(-difference, difference, k == 0u);
    let weight = dot(force, up);
    if (weight <= 0. || length(cross(force, up)) > (c.mu + 2e-5) * weight) { return PlaneMotion(); }
  }

  let omega = speed * axis;
  let inc = q_from_rotvec(dt * omega);
  let q = q_norm(q_mul(inc, old));
  let down = q_rot_inv(q, -up);
  let x = site.xyz + site.w * (down - dir);
  let excess = dot(down, st.bbox_c_r.xyz - x) + dot(abs(down), st.bbox_h_feat.xyz);
  if (any(signs * down < vec3f(-1e-6)) || excess > select(2e-5, 0.025, site.w > 0.) * c.size) {
    return PlaneMotion();
  }
  let next = q_rot(inc, arm + site.w * up) - site.w * up;
  let shift = landing + (arm - next) - gap * up + dt * (slip + site.w * cross(omega, up));
  if (!pivot_witnesses(c, q, x, c.com + shift, lever * line, site.w > 0.)) { return PlaneMotion(); }
  return PlaneMotion(true, shift, q, slip - cross(omega, next), omega);
}

// A body turning about the contact line can travel R times its
// angular step even when its smallest feature is thin. Retain the
// translation guard on approach to a wall without any spin.
fn near_plane(travel: f32, turn: f32, size: f32, radius: f32) -> bool {
  return turn < PLANE_TURN_LIMIT && travel < 0.35 * size + turn * radius;
}

fn plane_response(i: u32, wall: u32, local: vec3f, up: vec3f, mu: f32, size: f32) -> PlaneMotion {
  let w = poses_prev[wall];
  let field = body_props(wall);
  let st = body_props(i);
  let old = poses_prev[i];
  let pred = poses_pred[i];
  let v = vels_pred[i];
  let qp = q_mul(pred.quat, st.q_principal);
  let momentum = q_rot(qp, st.eig_mu.xyz * q_rot_inv(qp, v.w.xyz));
  let cm = st.com_mass.xyz;
  let arm = q_rot(old.quat, cm);
  let velocity = v.v.xyz + cross(v.w.xyz, q_rot(pred.quat, cm));
  let com = body_rel_pos(old, w) + arm;
  let plane = field.bbox_c_r.xyz + field.bbox_h_feat.xyz * local;
  let height = dot(q_rot_inv(w.quat, com) - plane, local);
  let contact = PlaneContact(i, wall, up, com, height, velocity, momentum, mu, size);
  let hit = plane_landing(contact);
  var solved: PlaneMotion;
  if (hit.valid) { solved = land_on_patch(contact, hit); }
  for (var side = 0u; side < 2u && !solved.valid; side++) {
    solved = roll_on_line(contact, hit, side != 0u);
  }
  return solved;
}
`;

export const WGSL_FIXED_CONTACTS = /* wgsl */ `
fn roll_on_point(i: u32, wall: u32, start: u32, count: u32, size: f32, mu: f32) -> PlaneMotion {
  let pred = poses_pred[i];
  let v = vels_pred[i];
  let g = params.gravity.xyz * params.dt;
  let fall = length(g);
  if (fall < 1e-8 || v.w.w != 0.) { return PlaneMotion(); }
  let up = -g / fall;
  let old = poses_prev[i];
  let cm = body_props(i).com_mass.xyz;
  let velocity = v.v.xyz + cross(v.w.xyz, q_rot(pred.quat, cm));
  let incoming = -dot(velocity, up);
  if (abs(incoming - fall) > 1e-4 * fall) { return PlaneMotion(); }
  let tangent = velocity + incoming * up;
  if (length(v.w.xyz) * params.dt < 1e-6 && length(tangent) < 1e-5 * fall) { return PlaneMotion(); }
  let w = poses_prev[wall];
  let com = body_rel_pos(old, w) + q_rot(old.quat, cm);
  let tol = 2e-5 * size;
  // No other constraints may close after the vertical correction.
  // Project the most aligned witness onto the gravity axis.
  var depth = 0.;
  var best = 0.999;
  for (var j = 0u; j < count; j++) {
    let ci = support_row(start + j, 1u);
    let h = 5u * ci;
    let other = bitcast<u32>(contacts_hot[h].y) == wall;
    let n = contacts_hot[h + 2u].xyz;
    let a = dot(select(-n, n, other), up);
    if (a < 0.5 || contacts_hot[h + 3u].w + a * incoming * params.dt < -tol) { return PlaneMotion(); }
    if (a > best) {
      best = a;
      let x = contacts_cold[4u * ci + u32(other)].xyz;
      depth = dot(com - q_rot(w.quat, x), up);
    }
  }
  if (depth <= tol) { return PlaneMotion(); }
  depth = point_depth(wall, com, up, depth);
  return point_motion(i, wall, up, com, depth, tangent, incoming, tol, mu);
}

${WGSL_ROLLING}
// A protrusion outside the pressure stencil can reach the plane
// first. Check every material witness against the proposed depth.
fn clear_landing(c: PlaneContact, face: vec3f, depth: f32) -> bool {
  let cm = body_props(c.id).com_mass.xyz;
  let start = sm_off(c.id);
  for (var k = start; k < start + sm_deg(c.id); k++) {
    let ci = support_row(k, 1u);
    let row = bitcast<vec4u>(contacts_hot[5u * ci]);
    let x = contacts_cold[4u * ci + u32(c.id == row.y)].xyz;
    if (dot(face, x - cm) > depth + 0.002 * c.size) { return false; }
  }
  return true;
}
`;

// In a small graph each dynamic body has one invocation during
// pressure initialization. Only an isolated, fixed support qualifies.
// A single additional contact returns the whole patch to AVBD.
export const WGSL_FIXED_PLANE = /* wgsl */ `
fn balance_plane(i: u32) {
  if (i >= params.counts0.x || closed_support[i] || poses_prev[i].delta.w == 0.) { return; }
  let count = sm_deg(i);
  let start = sm_off(i);
  if (count == 0u || count > 16u || start + count > MAX_ADJ_ITEMS) { return; }
  let h = 5u * support_row(start, 1u);
  let row = bitcast<vec4u>(contacts_hot[h]);
  let wall = select(row.y, row.x, i == row.y);
  if (poses_prev[wall].delta.w != 0.) { return; }
  let st = body_props(i);
  let size = min(st.bbox_h_feat.w, st.bbox_c_r.w);
  let v = vels_pred[i];
  if (!near_plane(length(v.v.xyz) * params.dt, length(v.w.xyz) * params.dt, size, st.bbox_c_r.w)) { return; }
  if (!single_support(i, wall, start, count)) { return; }
  var solved = follow_surface(i, wall, start, count);
  if (!solved.valid) {
    let w = poses_prev[wall].quat;
    let normal = contacts_hot[h + 2u];
    let local = nearest_axis(q_rot_inv(w, select(normal.xyz, -normal.xyz, i == row.y)));
    let up = normalize(q_rot(w, local));
    if (dot(up, params.gravity.xyz) >= 0.) { return; }
    solved = roll_on_point(i, wall, start, count, size, normal.w);
    if (!solved.valid) { solved = roll_on_sites(i, wall, start, count, size, normal.w, up, local); }
    if (!solved.valid) { solved = plane_response(i, wall, local, up, normal.w, size); }
  }
  // A recessed seat can lie inside a larger guide. Its support
  // patches need not share a single global plane. At rest test the
  // actual material sites now, before the coupled iterations. Leave
  // impacts, applied loads and appreciable corrections to AVBD.
  if (!solved.valid && count >= 3u && v.w.w == 0.) {
    let old = poses_prev[i];
    let free = v.v.xyz - params.dt * params.gravity.xyz;
    let tol = 1e-5 * size;
    if ((length(free) + st.bbox_c_r.w * length(v.w.xyz)) * params.dt <= tol) {
      let rest = patch_motion(i, wall, start, count, old.delta.xyz, old.quat);
      if (rest.valid && length(rest.shift) + st.bbox_c_r.w * length(q_diff_world(rest.q, old.quat)) <= tol) {
        solved = rest;
      }
    }
  }
  if (!solved.valid) { return; }
  closed_support[i] = true;
  commit_motion(i, solved);
  for (var j = 0u; j < count; j++) {
    let k = 5u * support_row(start + j, 1u);
    let m = bitcast<vec4u>(contacts_hot[k]);
    contacts_hot[k] = bitcast<vec4f>(vec4u(m.xyz, (m.w & ~SUPPORT_ROW) | CLOSED_SUPPORT));
    contacts_hot[k + 1u].w = min(st.bbox_h_feat.w, body_props(wall).bbox_h_feat.w);
    contacts_hot[k + 4u] = vec4f(0, 0, 0, contacts_hot[k + 4u].w);
  }
}
`;

export function planeGuardWgsl(walls, exclusions) {
  const mask = [0, 0];
  for (const i of walls) mask[i >> 5] |= 1 << (i & 31);
  const ignored = new Map();
  for (const pair of exclusions) {
    const [a, b] = pair.split(':').map(Number);
    const wall = walls.includes(a) ? a : b;
    if (!walls.includes(wall)) continue;
    const body = wall === a ? b : a;
    if (!ignored.has(body)) ignored.set(body, mask.slice());
    ignored.get(body)[wall >> 5] &= ~(1 << (wall & 31));
  }
  const bits = m => `vec2u(${m[0] >>> 0}u, ${m[1] >>> 0}u)`;
  return /* wgsl */ `
// An impact can put a new feature through a static wall. It can even
// reverse a neighbour which had no row with the wall during prediction.
// Probe the corrected pose against the fixed bodies of the workgroup.
// The bounds only propose a face and a trial point. Require the moving
// surface, supporting tangent and solid side to agree with both SDFs.
fn guard_fixed_plane(bi: u32, p: BodyPose, d: vec3f, q: vec4f, free: bool) -> vec3f {
  let st = body_props(bi);
  let size = min(st.bbox_h_feat.w, st.bbox_c_r.w);
  let tol = 2e-5 * size;
  let old = poses_prev[bi];
  var result = d;
  var walls = ${bits(mask)};
${[...ignored].map(([i, m]) => `  if (bi == ${i}u) { walls = ${bits(m)}; }`).join('\n')}
  while (any(walls != vec2u(0))) {
    let word = u32(walls.x == 0u);
    let wall = 32u * word + countTrailingZeros(walls[word]);
    walls[word] &= walls[word] - 1u;
    let w = poses_prev[wall];
    let sw = body_props(wall);
    let home = p.home.xyz - w.home.xyz;
    let before = home + (old.delta.xyz - w.delta.xyz) + q_rot(old.quat, st.bbox_c_r.xyz);
    let offset = q_rot_inv(w.quat, before) - sw.bbox_c_r.xyz;
    let gaps = abs(offset) - sw.bbox_h_feat.xyz;
    let axis = select(select(2u, 1u, gaps.y > gaps.z), 0u, gaps.x > max(gaps.y, gaps.z));
    if (gaps[axis] < -tol) { continue; }
    var local = vec3f(0);
    local[axis] = sign(offset[axis]);
    let dir = normalize(q_rot(w.quat, local));
    let level = dot(local, sw.bbox_c_r.xyz) + sw.bbox_h_feat[axis];
    let rel = home + (result - w.delta.xyz);
    let down = q_rot_inv(q, -dir);
    let corner = st.bbox_c_r.xyz + sign(down) * st.bbox_h_feat.xyz;
    let height = dot(dir, rel) - level;
    if (dot(down, corner) - height <= 3e-5 * size) { continue; }
    let tip = pivot_site(st.info.x, size, corner, down);
    let depth = dot(down, tip.xyz) - height;
    if (tip.w < 0. || depth <= 3e-5 * size) { continue; }
    let arm = q_rot(q, tip.xyz);
    if (tip.w > 0. && !on_surface(st.info.x, q, arm, -dir, tol)) { continue; }
    let x = rel + arm + depth * dir;
    if (!on_surface(sw.info.x, w.quat, x, dir, tol)) { continue; }
    let inside = q_rot_inv(w.quat, x - min(depth * 0.5, 0.001 * size) * dir);
    if (eval_shape(sw.info.x, inside, vec4f(0), params.time) >= 0.) { continue; }

    let travel = length((result - old.delta.xyz) + (arm - q_rot(old.quat, tip.xyz)));
    result += min(depth, max(0.35 * size, travel)) * dir;
    // A new contact with a fixed wall takes away free translation.
    // Flag this impact for the following island reduction.
    if (free) { poses_pred[bi].home.w = 1.; }
  }
  return result;
}
`;
}
