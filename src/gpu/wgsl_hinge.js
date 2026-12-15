// Null-space form of the rigid AVBD block for independent world hinges.
// At the COM the admissible twist is Z = [axis x (COM - pivot), axis].
// Contracting each term as Z^T H Z and Z^T g eliminates all five hard
// constraints before the solve, even for an off-axis COM or a tilted pin.
export const WGSL_HINGE_PRIMAL = /* wgsl */ `
fn align_axis(q: vec4<f32>, local_axis: vec3<f32>, axis: vec3<f32>) -> vec4<f32> {
  let v = q_rot(q, local_axis);
  var rot = vec4<f32>(1.0 + dot(v, axis), cross(v, axis));
  if (rot.x < 1e-6) {
    // At the antipode take a half turn about a perpendicular, then
    // correct any small residual. The shortest arc alone is singular.
    let reference_axis = select(vec3<f32>(1, 0, 0), vec3<f32>(0, 1, 0), abs(v.x) > 0.8);
    let flip = vec4<f32>(0.0, normalize(cross(v, reference_axis)));
    rot = q_mul(vec4<f32>(1.0 - dot(v, axis), cross(-v, axis)), flip);
  }
  return q_norm(q_mul(q_norm(rot), q));
}

fn primal_body_fn(local_idx: u32, pass_x: u32, lane: u32, lanes: u32) {
  let col = pass_x & 255u;
  let post = (pass_x & 256u) != 0u;
  if (local_idx >= sm_col_cnt(col)) { return; }
  let bi = solver_ws[COLOR_LIST_U32 + sm_col_off(col) + local_idx];
  let st = body_props(bi);
  var pose = poses_curr[bi];
  if (pose.delta.w == 0.0) { return; }
  let start = sm_off(bi);
  let end = min(start + sm_deg(bi), MAX_ADJ_ITEMS);
  // Each rotor has exactly one joint. Joint scatter follows contact
  // scatter and its tag sorts after every contact in a sorted row too.
  if (start >= end) { return; }
  let joint = solver_ws[CSR_BASE_U32 + end - 1u];
  if ((joint >> 30u) != 1u) { return; }
  let j = joint & 0x1fffffffu;
  let jb = JOINT_OFF_V4 + 10u * j;
  let jh = bitcast<vec4<i32>>(scene_tables[jb]);
  let is_b = jh.x < 0;
  let ws = select(2u, 1u, is_b);
  let bs = 3u - ws;
  let pivot = scene_tables[jb + ws].xyz;
  let pin = scene_tables[jb + bs].xyz;
  let axis = normalize(scene_tables[jb + 2u + ws].xyz);
  let local_axis = normalize(scene_tables[jb + 2u + bs].xyz);
  let q = align_axis(pose.quat, local_axis, axis);
  let ip = q_rot_inv(st.q_principal, local_axis);
  let arm = q_rot(q, st.com_mass.xyz - pin);
  let dc = cross(axis, arm);
  let m = st.com_mass.w;
  var h = params.inv_dt2 * (dot(st.eig_mu.xyz * ip, ip) + m * dot(dc, dc));
  var g = 0.0;
  if (!post) {
    let pred = poses_pred[bi];
    let xerr = (pivot - pred.home.xyz) - pred.delta.xyz + (arm - q_rot(pred.quat, st.com_mass.xyz));
    let ia = q_rot(q_mul(q, st.q_principal), st.eig_mu.xyz * ip);
    g = params.inv_dt2 * (m * dot(xerr, dc) + dot(ia, q_diff_world(q, pred.quat)));
    if ((jh.w & 2) != 0) {
      let world = vec4<f32>(1, 0, 0, 0);
      let angle = compute_hinge_angle(select(q, world, is_b), select(world, q, is_b),
        scene_tables[jb + 3u].xyz, scene_tables[jb + 8u].xyz, scene_tables[jb + 9u].xyz).x;
      let prev = jd_read(j * 16u + 11u);
      let k = scene_tables[jb + 4u].w;
      let d = scene_tables[jb + 5u].w * params.inv_dt;
      let rest = scene_tables[jb + 6u].w;
      let midpoint = select(0.5, 0.0, d > 0.0);
      let err = mix(wrap_pi(angle - rest), wrap_pi(prev - rest), midpoint);
      g += select(-1.0, 1.0, is_b) * (k * err + d * wrap_pi(angle - prev));
      h += k * (1.0 - midpoint) + d;
    }
  }
  pose.quat = q;
  pose.delta = vec4<f32>((pivot - pose.home.xyz) - q_rot(q, pin), pose.delta.w);

  // The body and spring contribute once across the entire group.
  if (lane != 0u) { g = 0.0; h = 0.0; }
  // Project the same shared-witness contact Jacobian used in the full
  // block. Material point positions give C, the shared point gives J.
  for (var i = start + lane; i < end - 1u; i += lanes) {
    let item = solver_ws[CSR_BASE_U32 + i];
    let other_b = (item & 0x20000000u) == 0u;
    let ci = item & 0x1fffffffu;
    let hb = ci * 5u;
    let cb = ci * 4u;
    let ids = bitcast<vec4<u32>>(contacts_hot[hb]);
    let c0 = contacts_cold[cb];
    let c1 = contacts_cold[cb + 1u];
    let nt = contacts_hot[hb + 2u];
    let lk = contacts_hot[hb + 4u];
    var a = pose;
    var b = pose;
    if (other_b) { b = poses_curr[ids.y]; } else { a = poses_curr[ids.x]; }
    let sep = body_rel_pos(a, b);
    let gap = dot(nt.xyz, sep + q_rot(a.quat, c0.xyz) - q_rot(b.quat, c1.xyz));
    let r = (a.home.xyz - pivot) + contacts_hot[hb + 1u].xyz;
    let du = select(-1.0, 1.0, other_b) * cross(axis, r);
    let J = dot(du, nt.xyz);
    let feature = min(st.bbox_h_feat.w, body_props(select(ids.x, ids.y, other_b)).bbox_h_feat.w);
    let C = gap + select(abs(c1.w), max(0.0, c1.w), post);
    if (post) {
      if (C < -1e-5 * feature) {
        let kp = 96.0 * params.inv_dt2 / max(c0.w, 1e-12);
        g += kp * J * max(C, -0.2 * feature);
        h += kp * J * J;
      }
      continue;
    }
    let fnorm = min(0.0, lk.x + lk.w * C);
    let kn = select(0.05 * lk.w, lk.w, fnorm < 0.0 || C < 0.002 * feature);
    g += fnorm * J;
    h += kn * J * J;
    let cone = nt.w * abs(lk.x);
    if (cone > 1e-12) {
      let t1 = contacts_hot[hb + 3u].xyz;
      let t2 = cross(nt.xyz, t1);
      let c2 = contacts_cold[cb + 2u];
      let c3 = contacts_cold[cb + 3u];
      let stick = sep + q_rot(a.quat, c2.xyz) - q_rot(b.quat, c3.xyz);
      let Jt = vec2<f32>(dot(du, t1), dot(du, t2));
      let ft = lk.yz + c3.w * vec2<f32>(dot(t1, stick), dot(t2, stick));
      let ratio = min(1.0, cone / max(length(ft), 1e-14));
      g += dot(Jt, ratio * ft);
      h += ratio * c3.w * dot(Jt, Jt);
    }
  }
  let system = lane_sum2(vec2<f32>(g, h), lanes);
  if (lane != 0u) { return; }
  let dtheta = clamp(-system.x / max(system.y, 1e-20), -0.16, 0.16);
  if (dtheta != 0.0) {
    pose.quat = q_norm(q_mul(q_from_rotvec(axis * dtheta), q));
    pose.delta = vec4<f32>((pivot - pose.home.xyz) - q_rot(pose.quat, pin), pose.delta.w);
  }
  poses_curr[bi] = pose;
}
`;
