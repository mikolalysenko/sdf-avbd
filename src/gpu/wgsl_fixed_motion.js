import { RIGID_STRIDE } from './rigid_row.js';

// The direct solver has two material witnesses. The batch solver has
// their midpoint in A's moving frame. Recover each witness separately
// on the predicted surfaces, including at a nonzero gap.
const packedRows = /* wgsl */ `
fn fixed_row(ci: u32) -> vec4u {
  let h = contacts_hot[${RIGID_STRIDE}u * ci];
  return vec4u(h.x & 0x007fffffu, h.y & 0x007fffffu, 0u, (h.x >> 24u) & 0xdfu);
}

fn fixed_face(ci: u32) -> vec4f {
  let h = ${RIGID_STRIDE}u * ci;
  return vec4f(rigid_normal(contacts_hot[h + 1u].z), unpack2x16float(contacts_hot[h].w).x);
}

fn fixed_pressure(ci: u32) -> f32 {
  return -bitcast<f32>(contacts_hot[${RIGID_STRIDE}u * ci + 2u].x);
}

fn fixed_local(ci: u32, side: u32) -> vec3f {
  let h = ${RIGID_STRIDE}u * ci;
  let row = fixed_row(ci);
  let a = poses_pred[row.x];
  let id = row[side];
  let p = poses_pred[id];
  let mid = rigid_point(contacts_hot[h].y, contacts_hot[h + 1u].x, contacts_hot[h + 2u].z);
  let pt = home_difference(a.home.xyz, p.home.xyz) + (mid - p.delta.xyz);
  let x = q_rot_inv(p.quat, pt);
  let f = eval_shape_grad(body_props(id).info.x, x, vec4f(0), params.time);
  return x - f.x * f.yzw / max(dot(f.yzw, f.yzw), 1e-10);
}
`;

const materialRows = /* wgsl */ `
fn fixed_row(ci: u32) -> vec4u { return bitcast<vec4u>(contacts_hot[5u * ci]); }
fn fixed_face(ci: u32) -> vec4f { return contacts_hot[5u * ci + 2u]; }
fn fixed_pressure(ci: u32) -> f32 { return -contacts_hot[5u * ci + 4u].x; }
fn fixed_local(ci: u32, side: u32) -> vec3f { return contacts_cold[4u * ci + side].xyz; }
`;

// Quantized contacts on a single ridge can have very similar moment
// arms. Sample the gradient in a small neighbourhood before testing
// rank. Discard samples across a crease. The finite-motion check below
// still has to pass at every original contact.
const samplePatch = /* wgsl */ `
    for (var h = 0u; h < 3u; h++) {
      var x = b;
      x[h] += 0.035 * size;
      let df = eval_shape_grad(field, x, vec4f(0), params.time);
      if (length(df.yzw) < 1e-7) { continue; }
      let nh = normalize(df.yzw);
      if (dot(nh, n) < 0.99) { continue; }
      let th = cross((x - center) / radius, nh);
      A += outer3(nh, nh);
      B += outer3(nh, th);
      C += outer3(th, th);
    }
`;

// Reduction of a rigid contact with a single stationary field. Work
// from the incoming pose on a loaded tangent, or after AVBD.
// A reduction must account for *every* row of the body. No bilateral,
// driven, swept or dynamic neighbours can participate.
export function fixedMotionWgsl(packed) {
  return /* wgsl */ `
${packed ? packedRows : materialRows}
// Both paths pass the new velocity to island energy recovery in
// otherwise unused pose slots. Recovery consumes and clears them.
fn commit_motion(i: u32, solved: PlaneMotion) {
  let old = poses_prev[i];
  let cm = body_props(i).com_mass.xyz;
  let next = q_rot(solved.q, cm);
  let dx = solved.shift + (q_rot(old.quat, cm) - next);
  poses_curr[i] = BodyPose(old.home, vec4f(old.delta.xyz + dx, old.delta.w), solved.q, vec4f(solved.w, 0));
  poses_pred[i].home.w = -2.;
  poses_pred[i].s = vec4f(solved.v - cross(solved.w, next), 0);
}

fn twist_shift(v: vec3f, axis: vec3f, angle: f32, dq: vec4f) -> vec3f {
  // Integral of the rotated velocity. 1 - cos(angle) loses the
  // transverse component for small increments in single precision.
  let along = axis * dot(axis, v);
  return angle * along + sin(angle) * (v - along) + 2. * dot(dq.yzw, dq.yzw) * cross(axis, v);
}

// A regular one-dimensional contact manifold has a rank-five normal
// Jacobian. Eliminate the three translations, then take the longest
// cofactor of the remaining 3x3 block. All the moments are about the
// current COM, in the wall frame and scaled by the mobile radius.
fn slide_tangent(i: u32, j: u32, start: u32, count: u32, d: vec3f, q: vec4f, follow: bool) -> PlaneMotion {
  if (length(params.gravity.xyz) < 1e-8) { return PlaneMotion(); }
  let old = poses_prev[i];
  let pred = poses_pred[i];
  let w = poses_prev[j];
  let st = body_props(i);
  let field = body_props(j).info.x;
  let size = st.bbox_h_feat.w;
  let radius = st.bbox_c_r.w;
  let cm = q_rot(q, st.com_mass.xyz);
  let center = q_rot_inv(w.quat, home_difference(old.home.xyz, w.home.xyz) + (d - w.delta.xyz) + cm);
  var A = mat3x3f();
  var B = mat3x3f();
  var C = mat3x3f();
  var valid = 0u;
  for (var k = start; k < start + count; k++) {
    let ci = support_row(k, 1u);
    let a = fixed_row(ci).x == i;
    let b = fixed_local(ci, u32(a));
    let f = eval_shape_grad(field, b, vec4f(0), params.time);
    if (length(f.yzw) < 1e-6) { continue; }
    let n = normalize(f.yzw);
    let hint = select(-1., 1., a) * fixed_face(ci).xyz;
    if (dot(hint, q_rot(w.quat, n)) < 0.98) { continue; }
    let t = cross((b - center) / radius, n);
    A += outer3(n, n);
    B += outer3(n, t);
    C += outer3(t, t);
${packed ? samplePatch : ''}
    valid++;
  }
  if (valid < 5u || determinant(A) < 0.1) { return PlaneMotion(); }
  let K = sdp_inv3(A) * B;
  let S = C - transpose(B) * K;
  let u0 = cross(S[1], S[2]);
  let u1 = cross(S[2], S[0]);
  let u2 = cross(S[0], S[1]);
  var u = select(u0, u1, dot(u0, u0) < dot(u1, u1));
  u = select(u, u2, dot(u, u) < dot(u2, u2));
  if (dot(u, u) < 1e-8) { return PlaneMotion(); }
  let e = normalize(u);
  if (length(S * e) > 1e-4) { return PlaneMotion(); }
  let axis = q_rot(w.quat, e);
  let tangent = -radius * (K * e);
  let v = q_rot(w.quat, tangent);
  let turn = q_diff_world(q, old.quat);
  let down = normalize(params.gravity.xyz);
  let drive = dot(v, down);
  if (abs(drive) < 1e-3 * radius || length(turn) > 0.18) { return PlaneMotion(); }

  // Five arbitrary points can also leave exactly one instantaneous
  // motion. Require a finite one. Transport all material points and
  // check their actual field values, including those at creases.
  // When starting at the old pose the trial rotation is zero. Probe
  // twice the incoming turn to cover the split position correction,
  // then reject an actual step that would exceed this probe.
  let reach = select(length(turn), 2. * params.dt * length(vels_pred[i].w.xyz), follow);
  let test = sign(drive) * clamp(reach, 0.04, 0.18);
  let probe = q_from_rotvec(test * e);
  let dx = twist_shift(tangent, e, test, probe);
  let g = length(params.gravity.xyz);
  var friction = 0.;
  var pressure = 0.;
  for (var k = start; k < start + count; k++) {
    let ci = support_row(k, 1u);
    let a = fixed_row(ci).x == i;
    let b = fixed_local(ci, u32(a));
    let moved = center + dx + q_rot(probe, b - center);
    let err = eval_shape(field, moved, vec4f(0), params.time) - eval_shape(field, b, vec4f(0), params.time);
    if (abs(err) > 2e-5 * size) { return PlaneMotion(); }

    // Integrate Coulomb work per radian. Regularize the distribution
    // with equal shares of the load when new rows have no warm force.
    let face = fixed_face(ci);
    let weight = max(st.com_mass.w * g / f32(count), fixed_pressure(ci));
    let n = select(-1., 1., a) * face.xyz;
    let slip = v + cross(axis, q_rot(w.quat, b - center));
    friction += face.w * weight * length(slip - dot(n, slip) * n);
    pressure -= weight * dot(n, down);
  }
  if (pressure <= 0. || friction >= abs(drive) * pressure) { return PlaneMotion(); }

  // Project the incoming momentum onto (v, axis) in the kinetic
  // metric. The predictor already applied gravity. Undo that kick
  // before charging the net work over the accepted displacement.
  let work = g * (abs(drive) - friction / pressure);
  let omega = vels_pred[i].w.xyz;
  let arm = q_rot(pred.quat, st.com_mass.xyz);
  let linear = vels_pred[i].v.xyz + cross(omega, arm) - params.dt * params.gravity.xyz;
  let basis = q_mul(pred.quat, st.q_principal);
  let a = q_rot_inv(basis, axis);
  let inertia = dot(a * a, st.eig_mu.xyz) * old.delta.w + dot(v, v);
  let momentum = dot(linear, v) + dot(st.eig_mu.xyz * a, q_rot_inv(basis, omega)) * old.delta.w;
  let rate = sign(drive) * momentum / inertia;
  let advance = (rate + params.dt * work / inertia) * params.dt;
  if (advance <= 0.) { return PlaneMotion(); }

  // Split the position residual from velocity. Preserve the downhill
  // displacement lost resolving existing overlap. Relax the remaining
  // free-prediction error along the admissible tangent, scaled by the
  // available speed fraction after friction. This O(h^2) correction
  // can be significant at finite h on high mechanical advantage
  // contacts. Limit it to one increment and a feature's fall speed.
  let trial = sign(drive) * dot(axis, turn);
  let travel = (d - old.delta.xyz) + (cm - q_rot(old.quat, st.com_mass.xyz));
  let repair = clamp(trial - dot(travel, down) / abs(drive), 0., 0.1);
  // From the incoming pose, momentum already accounts for travel.
  // Only the predictor's gravity kick contributes to the residual.
  let residual = select(max(0., dot((pred.delta.xyz - d) + (arm - cm), down)), params.dt * params.dt * g, follow);
  let fraction = sqrt(work / (g * abs(drive)));
  let limit = min(params.dt * sqrt(2. * g * size) / radius, advance);
  let angle = advance + min(fraction * residual / abs(drive), limit);
  if (follow && angle > abs(test)) { return PlaneMotion(); }
  let phi = sign(drive) * (angle - trial + repair);
  let dq = q_from_rotvec(phi * axis);
  let shift = twist_shift(v, axis, phi, dq);

  // The overlap repair earns no kinetic energy. The velocity comes
  // from work, never the finite difference of the split projection.
  let speed = sign(drive) * sqrt(rate * rate + 2. * work * angle / inertia);
  return PlaneMotion(true, travel + shift, q_norm(q_mul(dq, q)),
                     speed * (v + cross(axis, shift)), speed * axis);
}

// A finite supporting face can coexist with other, curved portions
// of the same field. Test a pressure patch about the COM projection.
// Neither a single aligned normal nor the bounding box certifies it.
struct FlatPatch {
  up: vec3f,
  depth: f32,
  axis: vec3f,
  radius: f32,
  mu: f32,
}

fn patch_face(i: u32, j: u32, k: u32, d: vec3f, q: vec4f, probe: u32) -> FlatPatch {
  let ci = support_row(k, 1u);
  let side = u32(i == fixed_row(ci).y);
  let st = body_props(i);
  let sw = body_props(j);
  let old = poses_prev[i];
  let w = poses_prev[j];
  let rel = home_difference(old.home.xyz, w.home.xyz) + (d - w.delta.xyz);
  var a = fixed_local(ci, side);
  var b = fixed_local(ci, 1u - side);
  if (probe > 0u) {
    // The deeper contacts can take all the witness slots. Propose
    // additional sites on a load-facing side of the moving bounds.
    let down = q_rot_inv(q, normalize(params.gravity.xyz));
    let axis = nearest_axis(down);
    if (dot(axis, down) < 0.998) { return FlatPatch(); }
    let tangent = abs(axis.zxy);
    let width = dot(st.bbox_h_feat.xyz, tangent + abs(axis.yzx)) * 0.5;
    let u = (1. - 0.2 * f32(probe - 1u)) * width * tangent;
    a = st.bbox_c_r.xyz + axis * st.bbox_h_feat.xyz + u;
    let f = eval_shape_grad(st.info.x, a, vec4f(0), params.time);
    if (abs(f.x) > 0.2 * st.bbox_h_feat.w || dot(f.yzw, axis) < 0.9 * length(f.yzw)) {
      return FlatPatch();
    }
    a -= f.x / max(1e-6, dot(f.yzw, axis)) * axis;
    b = q_rot_inv(w.quat, rel + q_rot(q, a));
  }
  let sa = eval_shape_grad(st.info.x, a, vec4f(0), params.time);
  let sb = eval_shape_grad(sw.info.x, b, vec4f(0), params.time);
  if (length(sa.yzw) < 1e-6 || length(sb.yzw) < 1e-6) { return FlatPatch(); }
  let n = normalize(q_rot(w.quat, sb.yzw));
  let face = -normalize(sa.yzw);
  let out = q_rot(q, face);
  let size = min(st.bbox_h_feat.w, sw.bbox_h_feat.w);
  if (dot(out, n) < 0.9998 || dot(-normalize(params.gravity.xyz), n) < 0.5) { return FlatPatch(); }
  let base = q_rot(w.quat, b) - n * sb.x / length(sb.yzw);
  let local = a + face * (sa.x / length(sa.yzw));
  let height = dot(st.com_mass.xyz - local, face);
  let d0 = dot(rel + q_rot(q, st.com_mass.xyz) - base, n) - height;
  if (d0 > 0.01 * size || d0 < -0.1 * size) { return FlatPatch(); }
  let shift = q_norm(q_mul(q_norm(vec4f(1. + dot(out, n), cross(out, n))), q));
  let x0 = q_rot(shift, st.com_mass.xyz) - height * n;
  let x1 = rel + q_rot(q, st.com_mass.xyz) - (height + d0) * n;
  let offset = q_rot(shift, local) - x0;
  let radius = length(offset);
  if (radius < 0.1 * size) { return FlatPatch(); }
  let tol = 2e-5 * size;
  for (var trial = 0u; trial < 3u; trial++) {
    let scale = 1. + 0.1 * f32(trial);
    var valid = true;
    for (var r = 0u; r < 4u; r++) {
      let arm = scale * select(-1., 1., (r & 1u) == 0u) * select(offset, cross(n, offset), r > 1u);
      if (!on_surface(st.info.x, shift, x0 + arm, -n, tol) ||
          !on_surface(sw.info.x, w.quat, x1 + arm, n, tol)) {
        valid = false;
        break;
      }
    }
    if (valid) { return FlatPatch(n, d0, face, radius * scale, fixed_face(ci).w); }
  }
  return FlatPatch();
}

// Given unit normals and signed gaps find the closest allowed
// displacement in (x,y,r*angle). When a plane excludes the old
// optimum, restrict all previous planes to that plane. Repeat in
// two dimensions with a clipped line.
struct PlaneRows {
  rows: array<vec4f, 16>,
  lift: array<f32, 16>,
  count: u32,
}

fn plane_step(rows: ptr<function,PlaneRows>, goal: vec3f, tol: f32, load: f32) -> vec4f {
  // Carry the normal impulse of the other contacts as a fourth
  // component through the same elimination. A negative remaining
  // pressure means this body can lift away from the patch.
  var x = vec4f(goal, 0.);
  for (var i = 0u; i < (*rows).count; i++) {
    let p = (*rows).rows[i];
    if (dot(p.xyz, x.xyz) + p.w >= -tol) { continue; }
    let n = vec4f(p.xyz, (*rows).lift[i]);
    let y = vec4f(goal, 0.) - n * (dot(goal, p.xyz) + p.w);
    x = y;
    for (var j = 0u; j < i; j++) {
      let q = (*rows).rows[j];
      if (dot(q.xyz, x.xyz) + q.w >= -tol) { continue; }
      let line = cross(p.xyz, q.xyz);
      let scale = dot(line, line);
      if (scale < 1e-10) { return vec4f(0); }
      let t = vec4f(cross(line, p.xyz), (*rows).lift[j] - n.w * dot(p.xyz, q.xyz));
      let z = y - t * ((dot(q.xyz, y.xyz) + q.w) / scale);
      let dir = line * inverseSqrt(scale);
      var interval = vec2f(-1e6, 1e6);
      var vertical = vec2f(0);
      for (var k = 0u; k < j; k++) {
        let r = (*rows).rows[k];
        let a = dot(r.xyz, dir);
        let g = dot(r.xyz, z.xyz) + r.w;
        if (abs(a) <= 1e-5) {
          if (g < -tol) { return vec4f(0); }
          continue;
        }
        let side = u32(a < 0.);
        if (a * interval[side] + g < 0.) {
          interval[side] = -g / a;
          vertical[side] = ((*rows).lift[k] - n.w * dot(n.xyz, r.xyz) -
                            t.w * dot(t.xyz, r.xyz) / scale) / a;
        }
      }
      if (interval.x > interval.y + tol) { return vec4f(0); }
      let s = min(interval.y, max(0., interval.x));
      x = z + s * vec4f(dir, vertical[u32(s < 0.)]);
    }
  }
  return vec4f(x.xyz, f32(x.w <= load + tol));
}

fn patch_motion(i: u32, j: u32, start: u32, count: u32, d: vec3f, q: vec4f) -> PlaneMotion {
  let old = poses_prev[i];
  let pred = poses_pred[i];
  let st = body_props(i);
  let incoming = vels_pred[i];
  let size = st.bbox_h_feat.w;
  var face: FlatPatch;
  for (var k = start; k < start + count; k++) {
    let ci = support_row(k, 1u);
    let a = fixed_row(ci).x == i;
    let n = select(-1., 1., a) * fixed_face(ci).xyz;
    if (dot(n, -normalize(params.gravity.xyz)) < 0.9) { continue; }
    face = patch_face(i, j, k, d, q, 0u);
    if (face.radius > 0.) { break; }
  }
  var seed_d = d;
  var seed_q = q;
  if (face.radius == 0.) {
    seed_d = pred.delta.xyz;
    seed_q = pred.quat;
    for (var trial = 1u; trial <= 4u; trial++) {
      face = patch_face(i, j, start, seed_d, seed_q, trial);
      if (face.radius > 0.) { break; }
    }
  }
  if (face.radius == 0.) { return PlaneMotion(); }

  // Only accept a compressive landing. A nonnegative pressure on
  // the four sites can absorb the required tipping impulse if its
  // moment arm lies in their inscribed disk.
  let up = face.up;
  let cm = st.com_mass.xyz;
  let v0 = incoming.v.xyz + cross(incoming.w.xyz, q_rot(pred.quat, cm));
  let approach = -dot(v0, up);
  let omega = dot(up, incoming.w.xyz);
  let principal = q_mul(pred.quat, st.q_principal);
  let inertia_axis = q_rot(principal, st.eig_mu.xyz * q_rot_inv(principal, up));
  let L = q_rot(principal, st.eig_mu.xyz * q_rot_inv(principal, incoming.w.xyz));
  let axial = dot(L, up) / dot(inertia_axis, up);
  let reject = length(L - axial * inertia_axis) * old.delta.w;
  if (approach <= 0. || abs(omega) * params.dt > 0.18 || reject > approach * face.radius * 0.70710678) {
    return PlaneMotion();
  }
  let prev = q_rot(old.quat, face.axis);
  let base_q = q_norm(q_mul(q_norm(vec4f(1. + dot(prev, up), cross(prev, up))), old.quat));
  let arm = q_rot(old.quat, cm);
  let gap = face.depth - dot(up, (seed_d - old.delta.xyz) + (q_rot(seed_q, cm) - arm));
  if (gap > params.dt * approach + 1e-4 * size) { return PlaneMotion(); }

  // Distribute a single friction budget between translation and
  // spin. Use the radius of gyration as the angular unit in the QP.
  let planar = v0 + approach * up;
  let a = q_rot_inv(q_mul(base_q, st.q_principal), up);
  let r2 = dot(a * a, st.eig_mu.xyz) * old.delta.w;
  let rg = sqrt(r2);
  let drag = face.mu * approach / max(1e-8, length(vec2f(length(planar), face.radius * omega)));
  let spin = axial * max(0., 1. - drag * face.radius * face.radius / r2);
  let slide = max(0., 1. - drag) * planar;
  let u = normalize(cross(up, select(vec3f(1,0,0), vec3f(0,1,0), abs(up.x) > 0.7)));
  let basis = mat2x3f(u, cross(up, u));
  let yaw = spin * params.dt;
  let want = transpose(basis) * (params.dt * slide);

  // Constrain the three remaining degrees of freedom with the
  // other witnesses. On a newly loaded opposing patch one point
  // may only see one side of the contact. Continue the surface
  // around the COM using its local derivative and a Newton step.
  // Both implicit surfaces must agree before adding a plane.
  let w = poses_prev[j];
  let wall = body_props(j);
  let center = arm - gap * up - body_rel_pos(w, old);
  var rows: PlaneRows;
  var spread = false;
  for (var k = start; k < start + count; k++) {
    let ci = support_row(k, 1u);
    let first = fixed_row(ci).x == i;
    let nb = select(-1., 1., first) * fixed_face(ci).xyz;
    if (dot(up, nb) > 0.99) { continue; }
    let b = fixed_local(ci, u32(first));
    let f = eval_shape_grad(wall.info.x, b, vec4f(0), params.time);
    let site = b - f.x * f.yzw / max(1e-10, dot(f.yzw, f.yzw));
    let offset = q_rot(w.quat, site);
    let lever = offset - center;
    let samples = select(1u, 8u, !spread && dot(nb, up) < -0.1);
    let n0 = rows.count;
    let grad = q_rot(w.quat, f.yzw);
    let vertical = dot(up, grad);
    let slope = dot(cross(lever, grad), up);
    for (var l = 0u; l < samples; l++) {
      var hit = offset;
      var nw = nb;
      if (l > 0u) {
        if (abs(vertical) < 1e-5) { continue; }
        let angle = 0.785398163 * select(f32(l), f32(l) - 8., l > 4u);
        hit = center + q_rot(q_from_rotvec(angle * up), lever) - (angle * slope / vertical) * up;
        let guess = eval_shape_grad(wall.info.x, q_rot_inv(w.quat, hit), vec4f(0), params.time);
        let dz = dot(up, q_rot(w.quat, guess.yzw));
        if (abs(dz) < 0.1 || abs(guess.x) > 0.1 * size * abs(dz)) { continue; }
        hit -= (guess.x / dz) * up;
        let surface = eval_shape_grad(wall.info.x, q_rot_inv(w.quat, hit), vec4f(0), params.time);
        if (abs(surface.x) > 0.2 * size || length(surface.yzw) < 1e-6) { continue; }
        nw = q_rot(w.quat, normalize(surface.yzw));
        hit -= nw * surface.x / length(surface.yzw);
      }
      let r = hit - center;
      let surface = eval_shape_grad(st.info.x, q_rot_inv(base_q, r) + cm, vec4f(0), params.time);
      let n = -q_rot(base_q, surface.yzw);
      let tang = transpose(basis) * n;
      let len = length(tang);
      if (len < 1e-4 || dot(n, nw) < 0.95 * length(n)) { continue; }
      let moment = dot(cross(r, n), up);
      let g = surface.x / len;
      if (g > 0.03 * size + length(want) + abs(yaw * moment / len) || g < -0.05 * size) { continue; }
      if (rows.count < 16u) {
        let h = vec3f(tang, moment / rg);
        rows.rows[rows.count] = vec4f(h, surface.x) / length(h);
        rows.lift[rows.count] = dot(n, up) / length(h);
        rows.count++;
      }
    }
    spread = spread || rows.count - n0 >= 5u;
  }

  let tol = 1e-5 * size;
  let goal = vec3f(want, rg * yaw);
  let step = plane_step(&rows, goal, tol, params.dt * approach);
  if (step.w < 0.5 || length(step.xyz) > length(goal) + 0.3 * size) { return PlaneMotion(); }
  let shift = basis * step.xy - gap * up;
  let rot = q_norm(q_mul(q_from_rotvec((step.z / rg) * up), base_q));

  // Project velocity separately onto the final tangent cone. The
  // motion through open clearance is not a rebound velocity.
  var touching = 0u;
  for (var k = 0u; k < rows.count; k++) {
    let h = rows.rows[k];
    if (dot(step.xyz, h.xyz) + h.w < 2. * tol) {
      rows.rows[touching] = vec4f(h.xyz, 0.);
      rows.lift[touching] = rows.lift[k];
      touching++;
    }
  }
  rows.count = touching;
  let cone = plane_step(&rows, goal, tol, params.dt * approach);
  if (cone.w == 0.) { return PlaneMotion(); }
  let tangent = cone.xyz * params.inv_dt;
  return PlaneMotion(true, shift, rot, basis * tangent.xy, (tangent.z / rg) * up);
}

fn single_support(i: u32, wall: u32, start: u32, count: u32) -> bool {
  for (var k = start; k < start + count; k++) {
    let row = fixed_row(support_row(k, 1u));
    if (select(row.y, row.x, i == row.y) != wall || (row.w & (TURNING_PLANE | 8u | 1u)) != 0u) {
      return false;
    }
  }
  return true;
}

// Once a passive body is moving along a loaded one-dimensional
// manifold, work directly from the incoming pose. Re-projecting a
// gravity step onto a different subset of rows every frame introduces
// transverse drift. Leave approach, impact and release to AVBD.
fn follow_surface(i: u32, wall: u32, start: u32, count: u32) -> PlaneMotion {
  let vel = vels_pred[i];
  let spin = vel.w.xyz;
  let turn = length(spin) * params.dt;
  if (count < 5u || vel.w.w != 0. || turn < 1e-4 || turn > 0.18) { return PlaneMotion(); }
  let st = body_props(i);
  let old = poses_prev[i];
  let pred = poses_pred[i];
  let free = vel.v.xyz - params.dt * params.gravity.xyz;
  let speed = length(free) + length(spin) * st.bbox_c_r.w;
  let tol = 0.001 * st.bbox_h_feat.w;
  var loaded = false;
  for (var k = start; k < start + count; k++) {
    let ci = support_row(k, 1u);
    let row = fixed_row(ci);
    let arm = q_rot(pred.quat, fixed_local(ci, u32(i == row.y)));
    let n = fixed_face(ci).xyz;
    if (abs(dot(n, free + cross(spin, arm))) > 0.02 * speed) { return PlaneMotion(); }
    // The warm gap clamps separation to zero. Measure the material
    // points at the incoming pose to distinguish approach from load.
    let pa = poses_prev[row.x];
    let pb = poses_prev[row.y];
    let a = q_rot(pa.quat, fixed_local(ci, 0u));
    let b = q_rot(pb.quat, fixed_local(ci, 1u));
    let gap = dot(n, body_rel_pos(pa, pb) + a - b);
    if (gap < -4. * tol) { return PlaneMotion(); }
    loaded = loaded || gap <= tol;
  }
  if (!loaded) { return PlaneMotion(); }
  let solved = slide_tangent(i, wall, start, count, old.delta.xyz, old.quat, true);
  if (dot(solved.w, spin) <= 0.) { return PlaneMotion(); }
  return solved;
}

fn fixed_motion(i: u32, d: vec3f, q: vec4f) -> bool {
  let start = sm_off(i);
  let count = sm_deg(i);
  if (count == 0u || count > 16u || start + count > MAX_ADJ_ITEMS || poses_pred[i].home.w < 0.) {
    return false;
  }
  let first = fixed_row(support_row(start, 1u));
  let wall = select(first.y, first.x, i == first.y);
  if (poses_prev[wall].delta.w != 0.) { return false; }
  if (!single_support(i, wall, start, count)) { return false; }
  var solved = patch_motion(i, wall, start, count, d, q);
  // Only use the gravity work reduction on a passive body. An
  // applied force or grab stays in the coupled AVBD solve.
  if (!solved.valid && count >= 5u && vels_pred[i].w.w == 0.) {
    solved = slide_tangent(i, wall, start, count, d, q, false);
  }
  if (!solved.valid) { return false; }
  commit_motion(i, solved);
  return true;
}
`;
}
