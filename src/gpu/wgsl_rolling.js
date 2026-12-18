export const WGSL_ROLLING = /* wgsl */ `
// Smooth contacts separated along an axis can support a rolling
// pivot without any pressure between them. Fit the local curvature
// of each material site from two field gradients. Verify the result
// against the actual surface before using it to advance the pivot.
fn rolling_site(field: u32, x: vec3f, dir: vec3f, span: f32) -> vec4f {
  let f = eval_shape_grad(field, x, vec4f(0), params.time);
  let slope = length(f.yzw);
  let miss = vec4f(0, 0, 0, -1);
  if (slope < 1e-6 || abs(f.x) > 0.02 * span * slope) { return miss; }
  let n = f.yzw / slope;
  let d = f.x / slope;
  let step = 0.004 * span * (dir - dot(n, dir) * n);
  let g = eval_shape_grad(field, x + step, vec4f(0), params.time).yzw;
  let det = dot(g, step);
  if (det <= 0.) { return miss; }
  let distance = dot(step, step) * dot(g, n) / det;
  let radius = distance - d;
  if (radius <= 0. || radius > 2. * span) { return miss; }
  return vec4f(x - distance * n, radius);
}

// A contact is described in the plane normal to the rolling axis by
// its forward lever, support height and local curvature radius.
fn roll_at(site: vec3f, angle: f32) -> vec3f {
  let v = site.y - site.z;
  return vec3f(site.x * cos(angle) - v * sin(angle),
               site.x * sin(angle) + v * cos(angle) + site.z, site.z);
}
fn roll_inertia(k: f32, p: vec3f) -> f32 {
  return k + dot(p.xy, p.xy);
}

fn roll_on_sites(i: u32, wall: u32, start: u32, count: u32, size: f32, mu: f32,
                 up: vec3f, face: vec3f) -> PlaneMotion {
  let miss = PlaneMotion();
  let v = vels_pred[i];
  let spin = length(v.w.xyz);
  let dt = params.dt;
  let g = length(params.gravity.xyz);
  if (count < 2u || v.w.w != 0. || spin * dt < 1e-5 || spin * dt > 0.10 ||
      length(params.gravity.xyz + up * g) > 1e-5 * g || mu <= 0.) { return miss; }
  let axis = v.w.xyz / spin;
  if (abs(dot(axis, up)) > 1e-5) { return miss; }
  let data = body_props(i);
  let e = cross(axis, up);
  let old = poses_prev[i];
  let q = old.quat;
  let cm = data.com_mass.xyz;
  let v0 = v.v.xyz + cross(v.w.xyz, q_rot(poses_pred[i].quat, cm)) + g * dt * up;
  let qp = q_mul(q, data.q_principal);
  let ia = q_rot(qp, data.eig_mu.xyz * q_rot_inv(qp, axis));
  let k = dot(ia, axis) / data.com_mass.w;
  if (length(cross(axis, ia)) > 1e-5 * length(ia) || abs(dot(v0, axis)) > 1e-5 * length(v0)) { return miss; }
  let fixed = body_props(wall);
  let p = poses_prev[wall];
  let com = body_rel_pos(old, p) + q_rot(q, cm);
  let plane = fixed.bbox_c_r.xyz + fixed.bbox_h_feat.xyz * face;
  let height = dot(q_rot_inv(p.quat, com) - plane, face);
  let tol = 2e-5 * size;
  let step = dt * spin;
  let dir = q_rot_inv(q, e);
  let down = q_rot_inv(q, -up);
  var first = vec3f(0);
  var last = vec3f(0);
  var bounds = vec2f(-1e20);
  var reach = vec2f(-1e20);
  for (var j = 0u; j < count; j++) {
    let ci = support_row(start + j, 1u);
    let side = u32(bitcast<u32>(contacts_hot[5u * ci].y) == i);
    let x = contacts_cold[4u * ci + side].xyz;
    let site = rolling_site(data.info.x, x, dir, size);
    if (site.w < 0.) { return miss; }
    let arm = q_rot(q, site.xyz - cm);
    let a = vec3f(dot(arm, e), site.w - dot(arm, up), site.w);
    let b = roll_at(a, step);
    if (max(a.y, b.y) < height - 0.1 * size) { continue; }
    let y = dot(arm, axis);
    let extent = vec2f(y, -y);
    if (a.y > first.y + tol) { first = a; bounds = extent; }
    if (b.y > last.y + tol) { last = b; reach = extent; }
    if (abs(first.y - a.y) <= tol && abs(first.x - a.x) <= 16. * tol) { bounds = max(bounds, extent); }
    if (abs(last.y - b.y) <= tol && abs(last.x - b.x) <= 16. * tol) { reach = max(reach, extent); }
    let tip = site.xyz + site.w * down;
    let tip1 = site.xyz + site.w * (down * cos(step) + dir * sin(step));
    if (!on_surface(data.info.x, q, q_rot(q, tip), -up, tol) ||
        !on_surface(data.info.x, q, q_rot(q, tip1), -up * cos(step) + e * sin(step), tol)) { return miss; }
    let touch = com + a.x * e + y * axis - height * up;
    if (!on_surface(fixed.info.x, p.quat, touch, up, tol) ||
        !on_surface(fixed.info.x, p.quat, touch + step * a.z * e, up, tol)) { return miss; }
  }
  // Require support on both sides of the COM at both ends.
  if (any(min(bounds, reach) <= vec2f(tol))) { return miss; }
  let gap = height - first.y;
  let closing = first.x * spin - dot(v0, up);
  if (gap < -0.002 * size || gap > dt * (closing + g * dt) + tol) { return miss; }
  // Time to the first support, including its centripetal acceleration.
  let accel = g - spin * spin * (first.y - first.z);
  let hit = sqrt(max(0., closing * closing + 2. * accel * max(gap, 0.)));
  let t = min(dt, 2. * max(gap, 0.) / max(closing + hit, 1e-9));
  let a = roll_at(first, spin * t);
  let at = v0 - g * t * up;
  let lever = a.y * e + a.x * up;
  let u = (k * spin + dot(at, lever)) / roll_inertia(k, a);
  if (u <= 0.) { return miss; }
  // Twice the kinetic energy per unit mass. Transport it along the
  // rolling constraint, accounting for the work of gravity.
  let available = k * spin * spin + dot(v0, v0) + 2. * g * (height - a.y);
  let energy = min(roll_inertia(k, a) * u * u, available);
  let finish = roll_at(last, -step);
  var turn = spin * t + u * (dt - t);
  var speed = u;
  var b = a;
  for (var iter = 0u; iter < 3u; iter++) {
    let past = roll_at(first, turn);
    let next = roll_at(finish, turn);
    b = past;
    var loss = 0.;
    if (next.y > past.y + tol) {
      // At a change of pivot project the incoming angular momentum
      // about the new support. The energy lost is that of the
      // component orthogonal to the new constraint in the mass metric.
      let tau = clamp((first.y - finish.y) / max(1e-9, first.y - finish.y + next.y - past.y), 0., 1.);
      let outgoing = roll_at(first, tau * turn);
      let incoming = roll_at(finish, tau * turn);
      let mix_k = k + dot(outgoing.xy, incoming.xy);
      let kept = mix_k * mix_k / (roll_inertia(k, outgoing) * roll_inertia(k, incoming));
      loss = max(0., 1. - kept) * max(0., energy + 2. * g * (a.y - outgoing.y));
      b = next;
    }
    let out2 = energy - loss + 2. * g * (a.y - b.y);
    if (out2 <= 0.) { return miss; }
    speed = sqrt(out2 / roll_inertia(k, b));
    if (iter < 2u) { turn = spin * t + 0.5 * (u + speed) * (dt - t); }
  }
  let v1 = speed * (b.y * e + b.x * up);
  let reaction = v1 - v0 + g * dt * up;
  let load = dot(reaction, up);
  if (length(cross(reaction, up)) > mu * load || turn > 0.1) { return miss; }
  let travel = t * dot(v0, e) + 0.5 * (a.y + b.y) * (turn - spin * t);
  let shift = travel * e + (b.y - height) * up;
  let rot = q_norm(q_mul(q_from_rotvec(axis * turn), q));
  return PlaneMotion(true, shift, rot, v1, speed * axis);
}
`;
