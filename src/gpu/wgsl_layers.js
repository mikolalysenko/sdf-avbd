// Close the residual normal gaps of a rigid support path in one workgroup.
// A light intermediate layer can otherwise absorb almost the entire primal
// correction. Each body selects its deepest supporting row. Follow at
// most N edges and project only paths ending at fixed supports, reusing
// workgroup arrays from the pressure solve after the last dual update.
export const WGSL_LAYER_PROJECTION = /* wgsl */ `
// A rotation during a sweep can change the loaded end of a patch.
// Try the new extremum, the face centre, the transported witness and
// intermediate material points. Both SDFs must confirm the intrusion.
fn layer_depth(i: u32, j: u32, q: vec4f, other: vec4f, rel: vec3f,
               up: vec3f, normal: vec3f, witness: vec3f) -> f32 {
  let st = body_props(i);
  let field = body_props(j).info.x;
  let size = min(st.bbox_h_feat.w, st.bbox_c_r.w);
  let t = params.time + params.dt;
  let n = support_axis(other, normal);
  if (dot(n, up) < 0.65 || dot(n, normal) < 0.9) { return -1e20; }
  let down = q_rot_inv(q, -n);
  let corner = st.bbox_c_r.xyz + sign(down) * st.bbox_h_feat.xyz;
  let dir = normalize(q_rot_inv(other, up));
  let tip = pivot_site(st.info.x, size, corner, down);
  let cap = st.bbox_c_r.xyz + st.bbox_h_feat.xyz * nearest_axis(down);
  var depth = -1e20;
  for (var k = 0u; k < 7u; k++) {
    if (tip.w < 0. && k != 1u && k != 2u) { continue; }
    var x = tip.xyz;
    if (k == 1u) { x = cap; }
    if (k == 2u) { x = witness; }
    if (k == 3u) { x = mix(tip.xyz, cap, 0.15); }
    if (k > 3u) { x[k - 4u] = cap[k - 4u]; }
    let err = eval_shape(st.info.x, x, vec4f(0), t);
    if (err > 2e-5 * size) { continue; }
    let hit = eval_shape_grad(field, q_rot_inv(other, rel + q_rot(q, x)), vec4f(0), t);
    let slope = dot(hit.yzw, dir);
    if (slope <= max(1e-6, 0.45 * length(hit.yzw))) { continue; }
    let lift = -hit.x / slope;
    if (lift >= -0.02 * size) { depth = max(depth, lift - max(err, 0.)); }
  }
  return depth;
}

struct EdgeResponse {
  angle: vec4f,
  reduction: f32,
  start: vec3f,
  turn: vec4f,
  falling: bool,
}

// If the COM has gone beyond the entire supporting solid, a pure
// translation could hold the load up indefinitely. Resolve the normal
// correction into lift and rotation using the moment arm to the nearest
// loaded point. Use this only at the end of a path with one support.
fn free_edge(i: u32, j: u32, p: BodyPose, up: vec3f, h: f32, start: u32, end: u32) -> EdgeResponse {
  let old = poses_prev[i];
  var out = EdgeResponse(vec4f(1,0,0,0), 0., old.delta.xyz, old.quat, false);
  if (j >= params.counts0.x || h <= 0.) { return out; }
  let st = body_props(i);
  let b = poses_curr[j];
  let sb = body_props(j);
  let cm = st.com_mass.xyz;
  let offset = body_rel_pos(p, b) + q_rot(p.quat, cm) - q_rot(b.quat, sb.bbox_c_r.xyz);
  let tangent = dot(offset, up) * up - offset;
  let dir = tangent / max(1e-10, length(tangent));
  let span = dot(abs(q_rot_inv(b.quat, -dir)), sb.bbox_h_feat.xyz);
  if (dot(tangent, dir) <= span) { return out; }
  for (var k = 0u; k < params.counts0.x; k++) {
    if (below[k] == i) { return out; }
  }
  var lever = 1e20;
  for (var k = start; k < end; k++) {
    let item = solver_ws[CSR_BASE_U32 + k];
    let ci = item & 0x1fffffffu;
    let side = (item >> 29u) & 1u;
    let row = bitcast<vec4u>(contacts_hot[5u * ci]);
    let n = select(1., -1., side != 0u) * contacts_hot[5u * ci + 2u].xyz;
    if (dot(n, up) < 0.3) { continue; }
    if (select(row.y, row.x, side != 0u) != j) { return out; }
    let arm = q_rot(p.quat, contacts_cold[ci * 4u + side].xyz - cm);
    lever = min(lever, dot(dir, arm));
  }
  let radius = st.bbox_c_r.w;
  if (lever <= 0.001 * radius || lever >= 1e20) { return out; }
  let axis = cross(dir, up);
  let a = q_rot_inv(q_mul(p.quat, st.q_principal), axis);
  let inertia = dot(st.eig_mu.xyz, a * a) * p.delta.w;
  let response = lever / (inertia + lever * lever);
  let angle = min(0.15, response * min(h, 0.5 * radius));
  out.angle = q_from_rotvec(angle * axis);
  out.reduction = lever * angle;

  // When limiting the motion by work, retain the downhill direction
  // available from rest. Project the incoming velocity onto the same
  // pivot constraint in the mass metric.
  let pred = poses_pred[i];
  let travel = pred.delta.xyz - old.delta.xyz;
  let drop = -dot(up, travel + (q_rot(pred.quat, cm) - q_rot(old.quat, cm)));
  let spin = dot(axis, q_diff_world(pred.quat, old.quat));
  let change = (drop - lever * spin) * response;
  let roll = min(0.15, spin + change);
  if (roll > 0. && drop > 0. && change > 0. && length(travel) < 0.05 * radius) {
    out.turn = q_norm(q_mul(q_from_rotvec(roll * axis), old.quat));
    out.start = old.delta.xyz - lever * roll * up + (q_rot(old.quat, cm) - q_rot(out.turn, cm));
    out.falling = true;
  }
  return out;
}

// If the whole load line has passed the base, even a stack with no
// individually overhanging leaf must tip. Project its incoming angular
// momentum on the horizontal pivot through the last loaded base point.
// The rigid transform preserves all relative gaps. Check the impulse
// against the friction disk and the new root against its actual walls.
var<workgroup> layer_rotation: array<vec4f, 64>;
fn tip_layers(root: u32, n: u32, up: vec3f) {
  let p = poses_prev[root];
  let st = body_props(root);
  let center = st.bbox_c_r.xyz;
  let origin = q_rot(p.quat, center);
  var mass = 0.;
  var moment = vec3f(0);
  var count = 0u;
  for (var j = 0u; j < n; j++) {
    if (ancestors[j].x != root) { continue; }
    if (support_motion[j].z != 0.) { return; }
    let old = poses_prev[j];
    let cm = body_props(j).com_mass;
    let dx = body_rel_pos(old, p) + (q_rot(old.quat, cm.xyz) - origin);
    // Do not constrain a load which is free to fall over its own
    // edge, even if its normal correction happened to be zero.
    let k = below[j];
    if (k < n) {
      let lower = poses_prev[k];
      let bounds = body_props(k);
      let rel = body_rel_pos(old, lower) + (q_rot(old.quat, cm.xyz) - q_rot(lower.quat, bounds.bbox_c_r.xyz));
      let side = rel - dot(up, rel) * up;
      let local = q_rot_inv(lower.quat, side);
      if (dot(side, side) > dot(abs(local), bounds.bbox_h_feat.xyz)) { return; }
    }
    moment += cm.w * dx;
    mass += cm.w;
    count++;
  }
  if (count < 2u || mass <= 0.) { return; }
  let offset = moment / mass;
  let arm = offset - dot(offset, up) * up;
  let distance = length(arm);
  if (distance <= 0.001 * st.bbox_c_r.w) { return; }
  let dir = arm / distance;
  let span = dot(abs(q_rot_inv(p.quat, dir)), st.bbox_h_feat.xyz);
  if (distance <= span) { return; }
  let start = sm_off(root);
  let end = min(start + sm_deg(root), MAX_ADJ_ITEMS);
  var radius = -1e20;
  var depth = 0.;
  var mu = 1e20;
  for (var k = start; k < end; k++) {
    let item = solver_ws[CSR_BASE_U32 + k];
    let ci = item & 0x1fffffffu;
    let row = bitcast<vec4u>(contacts_hot[5u * ci]);
    let side = (item >> 29u) & 1u;
    let other = select(row.y, row.x, side != 0u);
    if (poses_prev[other].delta.w > 0.) { continue; }
    let face = contacts_hot[5u * ci + 2u];
    if (face.w <= 0. || select(1., -1., side != 0u) * dot(face.xyz, up) < 0.98) { return; }
    let x = q_rot(p.quat, contacts_cold[ci * 4u + side].xyz - center);
    radius = max(radius, dot(dir, x));
    depth = max(depth, -dot(up, x));
    mu = min(mu, face.w);
  }
  if (depth <= 0. || distance < radius + 0.001 * st.bbox_c_r.w) { return; }

  let axis = cross(up, dir);
  let pivot = origin + radius * dir - depth * up;
  var inertia = 0.;
  var drive = 0.;
  var momentum = vec3f(0);
  for (var j = 0u; j < n; j++) {
    if (ancestors[j].x != root) { continue; }
    let old = poses_prev[j];
    let b = body_props(j);
    let v = vels_pred[j];
    let cm = q_rot(old.quat, b.com_mass.xyz);
    let speed = cross(axis, body_rel_pos(old, p) + (cm - pivot));
    let q = q_mul(old.quat, b.q_principal);
    let a = q_rot_inv(q, axis);
    let omega = q_rot_inv(q, v.w.xyz);
    let m = b.com_mass.w;
    let lin = v.v.xyz + cross(v.w.xyz, cm);
    inertia += m * dot(speed, speed) + dot(b.eig_mu.xyz * a, a);
    drive += m * dot(lin, speed) + dot(b.eig_mu.xyz * omega, a);
    momentum += m * lin;
  }
  if (drive <= 0. || inertia <= 0. || params.dt * drive > 0.05 * inertia) { return; }
  let angle = min(0.03, params.dt * drive / inertia);
  let impulse = mass * (angle * params.inv_dt) * cross(axis, offset + (origin - pivot)) - momentum;
  let load = dot(impulse, up);
  if (length(impulse - load * up) > mu * load) { return; }
  let rot = q_from_rotvec(angle * axis);
  let shift = cross(2. * rot.yzw, cross(rot.yzw, -pivot) - rot.x * pivot);
  let d = p.delta.xyz + shift;
  let fixed = guard_fixed_plane(root, p, d, q_norm(q_mul(rot, p.quat)), false);
  let extra = fixed - d;
  if (dot(extra, up) > angle * (distance - radius) + 1e-7 * st.bbox_c_r.w) { return; }
  layer_rotation[root] = rot;
  balance_step[root] = shift + extra;
}

// Clamp a slow, non-swept correction in the same material metric
// for translation and rotation. A very light intermediate body can
// otherwise move across its support during a single Newton update.
fn layer_scale(prev: BodyPose, pred: BodyPose, dx: vec3f, dw: vec3f, radius: f32) -> f32 {
  if ((wg_contact_info & (LOADED_PAIR | FIXED_FACE)) != (LOADED_PAIR | FIXED_FACE)) { return 1.; }
  let travel = length(pred.delta.xyz - prev.delta.xyz) + radius * length(q_diff_world(pred.quat, prev.quat));
  let step = length(dx) + radius * length(dw);
  let limit = max(travel, 0.01 * radius);
  return limit / max(step, limit);
}

fn project_layers(i: u32) {
  let n = params.counts0.x;
  let bi = min(i, n - 1u);
  let up = -normalize(params.gravity.xyz);
  var p = poses_curr[bi];
  let old = poses_prev[bi];
  let pred = poses_pred[bi];
  let st = body_props(bi);
  let radius = st.bbox_c_r.w;
  let start = sm_off(bi);
  let end = min(start + sm_deg(bi), MAX_ADJ_ITEMS);
  var height = -0.2 * radius;
  var parent = FREE_END;
  var grounded = pred.home.w > 0.;
  let moving = i < n && p.delta.w > 0. && !closed_support[bi] && end > start && pred.home.w >= 0.;
  if (moving) {
    var seen = vec2u(0);
    for (var j = start; j < end; j++) {
      let item = solver_ws[CSR_BASE_U32 + j];
      let ci = item & 0x1fffffffu;
      let row = bitcast<vec4u>(contacts_hot[5u * ci]);
      let side = (item >> 29u) & 1u;
      let other = select(row.y, row.x, side != 0u);
      let dir = select(1., -1., side != 0u) * contacts_hot[5u * ci + 2u].xyz;
      let cosine = dot(up, dir);
      if (cosine < 0.4) { continue; }
      let t = poses_curr[other];
      let xa = contacts_cold[ci * 4u + side].xyz;
      let xb = contacts_cold[ci * 4u + 1u - side].xyz;
      let rel = body_rel_pos(p, t);
      let gap = dot(dir, rel + q_rot(p.quat, xa) - q_rot(t.quat, xb)) + max(0., contacts_cold[ci * 4u + 1u].w);
      if (t.delta.w == 0.) {
        if (cosine > 0.45 && gap < 0.2 * radius) { grounded = true; }
        continue;
      }
      let lower = poses_prev[other];
      let centers = body_rel_pos(old, lower) + (q_rot(old.quat, st.com_mass.xyz)
                                           - q_rot(lower.quat, body_props(other).com_mass.xyz));
      // A ledge in a recess can support a body whose centre is
      // below the other centre. Allow the witness to order close
      // layers inside the supported body's RMS material radius
      // (trace(I) = 2 m <r²>). The bounded walk below rejects
      // cycles, since they never reach a fixed support.
      let mean_r2 = 0.5 * p.delta.w * dot(st.eig_mu.xyz, vec3f(1));
      if ((row.w & 8u) != 0u ||
          (dot(up, centers) < 1e-4 * radius && dot(centers, centers) > mean_r2)) { continue; }
      var depth = -gap / cosine;
      let word = other >> 5u;
      let bit = 1u << (other & 31u);
      if ((seen[word] & bit) == 0u) {
        seen[word] |= bit;
        depth = max(depth, layer_depth(bi, other, p.quat, t.quat, rel, up, dir, xa));
        depth = max(depth, layer_depth(other, bi, t.quat, p.quat, -rel, -up, -dir, xb));
      }
      if (depth > height) { height = depth; parent = other; }
    }
  }
  below[i] = select(parent, FIXED_END, grounded);
  clearance[i] = select(height, 0., grounded);
  workgroupBarrier();

  // Solve d[i] = max(0, clearance[i] + d[parent]) by taking the
  // largest prefix sum. A gap absorbs only motion coming from below.
  var root = bi;
  var next = below[i];
  var path = clearance[i];
  var lift = path;
  for (var j = 0u; j < n && next < n; j++) {
    root = next;
    path += clearance[root];
    lift = max(lift, path);
    next = below[root];
  }
  let supported = moving && next == FIXED_END;
  var edge = EdgeResponse(vec4f(1,0,0,0), 0., old.delta.xyz, old.quat, false);
  let cm = st.com_mass.xyz;
  var energy = vec2f(0);
  if (supported) {
    edge = free_edge(bi, below[i], p, up, lift, start, end);
    if (edge.reduction > 0.) {
      let turn = q_norm(q_mul(edge.angle, p.quat));
      p.delta = vec4f(p.delta.xyz + (q_rot(p.quat, cm) - q_rot(turn, cm)), p.delta.w);
      p.quat = turn;
    }
    lift = clamp(lift - edge.reduction, 0., 0.5 * radius);
    let v = vels_pred[bi];
    let vc = v.v.xyz + cross(v.w.xyz, q_rot(pred.quat, cm)) - params.dt * params.gravity.xyz;
    let w = q_rot_inv(q_mul(pred.quat, st.q_principal), v.w.xyz);
    let ke = 0.5 * (dot(vc, vc) + dot(w * st.eig_mu.xyz, w) * p.delta.w);
    let rise = dot(up, (p.delta.xyz - old.delta.xyz) + (q_rot(p.quat, cm) - q_rot(old.quat, cm)));
    energy = st.com_mass.w * vec2f(ke / length(params.gravity.xyz), rise + lift);
  }
  ancestors[i].x = select(FREE_END, root, supported);
  support_motion[i] = vec3f(energy, select(0., 1., edge.reduction > 0. || st.eig_mu.w == 0.));
  workgroupBarrier();
  if (supported && root == i) { tip_layers(i, n, up); }
  workgroupBarrier();
  storageBarrier();
  if (!supported) { return; }

  let rot = layer_rotation[root];
  if (rot.x != 0.) {
    let x = body_rel_pos(old, poses_prev[root]);
    let step = balance_step[root] + cross(2. * rot.yzw, cross(rot.yzw, x) + rot.x * x);
    let q = q_norm(q_mul(rot, old.quat));
    let d = vec4f(old.delta.xyz + step, p.delta.w);
    poses_pred[bi].s = d;
    poses_curr[bi] = BodyPose(vec4f(old.home.xyz, 0), d, q, q);
    return;
  }

  // The velocity cap alone cannot undo excess potential energy.
  // Backtrack the whole path from its previous feasible state when
  // the work against gravity exceeds the incoming kinetic energy.
  var work = vec2f(0);
  for (var j = 0u; j < n; j++) {
    if (ancestors[j].x == root) { work += support_motion[j].xy; }
  }
  // A crease can move the tangent plane farther than the residual
  // overlap of the solids. Leave sub-tolerance contacts to the usual
  // post pass. The island cap already checks work without a layer lift.
  if (lift <= 5e-4 * radius && edge.reduction == 0.) { return; }
  let solved = solved_rigid(bi);
  let descent = -dot(up, solved.delta.xyz - old.delta.xyz);
  let stop = min(lift, max(0., descent));
  var dynamic_q = solved.quat;
  if (edge.reduction > 0.) { dynamic_q = q_norm(q_mul(edge.angle, solved.quat)); }
  let delta = solved.delta.xyz + stop * up + (q_rot(solved.quat, cm) - q_rot(dynamic_q, cm));
  poses_pred[bi].s = vec4f(delta, p.delta.w);
  p.s = dynamic_q;
  var d = p.delta.xyz + lift * up;
  if (work.y > work.x) {
    let f = work.x / work.y;
    let q = q_norm(mix(edge.turn, select(-p.quat, p.quat, dot(edge.turn, p.quat) >= 0.), f));
    let step = (d - edge.start) + (q_rot(p.quat, cm) - q_rot(edge.turn, cm));
    d = edge.start + f * step + (q_rot(edge.turn, cm) - q_rot(q, cm));
    p.quat = q;
    if (edge.falling) {
      p.s = q;
      poses_pred[bi].s = vec4f(d, p.delta.w);
    }
  }
  p.delta = vec4f(d, p.delta.w);
  poses_curr[bi] = p;
}
`;
