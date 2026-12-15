// Eliminate one centered contact from the undamped stretch block.
// The fixed surface and the deforming body must both reach a supporting
// plane at the center of pressure. The two SDF queries below check this
// independently of the quality of the seed. AABB overlap alone can't
// activate this solve.
export const WGSL_STRETCH_CONTACT = /* wgsl */ `
struct AxialStep {
  s: f32,
  dz: f32,
  load: f32, // normal force times h^2
  gap: f32,
  valid: bool,
}

// With b < 0 the initial height of the contact relative to the COM,
// its change over the step is d = b * (exp(alpha * ds) - 1). Eliminate
// the translation by projecting the free step z onto gap + z + d >= 0.
// Use the secant d / ds for contact work and its derivative
// in Newton's method. The axial and modal work then sum to the normal
// force times the actual change of gap, which is nonpositive under load.
fn loaded_stretch(st: BodyStatic, g: vec3f, s0: f32, pred: BodyPose,
                  z: f32, gap: f32, b: f32, alpha: f32) -> AxialStep {
  let mass = st.com_mass.w;
  let w = stretch_weights(st, g);
  let start = stretch_start(st, g, w, s0);
  let strain = stretch_strain(2.0 * g * s0);
  let theta = 0.5 + 0.5 * start.y;
  let u0 = start.x * pred.home.w;
  let h2 = params.dt * params.dt;
  let scale = stretch_scale(g);
  let a = st.s_min.x - s0;
  let c = st.s_max.x - s0;
  var lo = a;
  var hi = c;
  var ds = pred.s.x - s0;
  for (var k = 0u; k < 20u; k++) {
    let x = alpha * ds;
    let y = exp(x);
    let small = abs(x) < 0.01;
    let den = select(x, 1.0, small);
    let series = 1.0 + x * (0.5 + x * (1./6. + x/24.));
    let delta = b * select(y - 1.0, x * series, small);
    let rel = select((y - 1.0) / den, series, small);
    let jac = b * alpha * rel;
    let free_gap = gap + z + delta;
    if (free_gap >= 0.0 && k == 0u) {
      return AxialStep(pred.s.x, z, 0, free_gap, true);
    }
    let load = mass * max(-free_gap, 0.0);
    let ms = w * exp(2.0 * g * (s0 + ds));
    let m1 = sqrt(max(dot(ms, vec3f(1)), 1e-24));
    let m = 0.5 * (start.x + m1);
    let fk = stretch_gradient(st, g, strain, s0, ds, start.y);
    let f = m * (m * ds - u0) / theta + h2 * fk.x - jac * load;
    let base = m*m / theta + h2 * fk.y + select(0.0, mass * jac*jac, load > 0.0);
    // Forces can almost cancel even with a tiny correction. Include
    // their rounding error, independently of the units of the mode.
    let mag = 0.25 * abs(jac) * mass * (abs(z) + abs(gap) + abs(delta))
            + abs(jac * load) + h2 * abs(fk.x) + m * abs(u0) / theta;
    let tol = 1e-6 * mag + base * max(1e-9 * scale, 1e-6 * abs(ds));
    if (hi - lo < 2e-7 * scale || abs(f) <= tol || (ds <= a && f >= 0.0) || (ds >= c && f <= 0.0)) {
      let s = clamp(s0 + ds, st.s_min.x, st.s_max.x);
      return AxialStep(s, max(z, -gap - delta), load, max(0.0, free_gap), true);
    }
    if (f < 0.0) { lo = ds; } else { hi = ds; }
    let dm = 0.5 * dot(ms, g) / m1;
    let dj = b * alpha*alpha * select((y - rel) / den, 0.5 + x * (1./3. + x/8.), small);
    let df = (m*m + dm * (2.0 * m * ds - u0)) / theta + h2 * fk.y
           - dj * load + select(0.0, mass * jac * b * alpha * y, load > 0.0);
    var next = ds - clamp(f / max(df, 0.2 * base), -scale, scale);
    if (next < lo) { next = select(0.5 * (lo + ds), lo, lo == a); }
    if (next > hi) { next = select(0.5 * (hi + ds), hi, hi == c); }
    ds = next;
  }
  return AxialStep();
}

fn balance_stretch(i: u32) {
  let st = body_props(i);
  if (!free_stretch(st) || (st.info.w & 0x1ffffu) != 0u || sm_deg(i) == 0u) { return; }
  let first = sm_off(i);
  let end = first + sm_deg(i);
  if (end > MAX_ADJ_ITEMS || (solver_ws[CSR_BASE_U32 + first] >> 30u) != 0u) { return; }
  let head = bitcast<vec4u>(contacts_hot[5u * (solver_ws[CSR_BASE_U32 + first] & 0x1fffffffu)]);
  let j = select(head.x, head.y, head.x == i);
  let sj = body_props(j);
  // No prescribed motion, material map or time-dependent field.
  if ((sj.info.y >> 8u) != (2u << 8u) || (sj.info.w & 0x1ffffu) != 0u) { return; }
  let p = poses_prev[i];
  let pj = poses_prev[j];
  let pred = poses_pred[i];
  let mode = st.info.y & 255u;
  let com = st.com_mass.xyz;
  let rc = q_rot(p.quat, map_phi(mode, com, p.s));
  let offset = body_rel_pos(p, pj) + rc;
  let center = q_rot_inv(pj.quat, offset) - sj.bbox_c_r.xyz;
  let dist = abs(center) - sj.bbox_h_feat.xyz;
  let face = select(select(vec3f(0,0,1), vec3f(0,1,0), dist.y > dist.z),
                    vec3f(1,0,0), dist.x > max(dist.y, dist.z));
  let up = q_rot(pj.quat, face * sign(center));
  let axis = q_rot_inv(p.quat, up);
  let r = st.bbox_c_r.w;
  let shift = pred.delta.xyz - p.delta.xyz + (q_rot(pred.quat, map_phi(mode, com, pred.s)) - rc);
  let g = map_mode_info(mode, 0u).xyz;
  let alpha = dot(axis, g * axis);
  // The contact must not induce a turn, slide, or material spin.
  if (length(axis * (g - alpha)) * stretch_scale(g) > 1e-5 ||
      length(cross(up, shift)) > 1e-6 * r || length(q_diff_world(p.quat, pred.quat)) > 1e-6) { return; }
  let dk = eval_deform_sweep_fused(st.info.z - 1u, mode, 1u, st.com_mass.w, p.s, p.s);
  if (length(dk.Hs0 - cross(dk.y_com, dk.Ps0)) * stretch_scale(g) > 1e-6 * st.com_mass.w * r*r) { return; }

  let scale = map_exp_diag(mode, p.s);
  let ext = axis * scale;
  let b = dot(ext, st.bbox_c_r.xyz - com) - dot(abs(ext), st.bbox_h_feat.xyz);
  let gap = dot(face, dist) + b;
  if (b >= 0.0 || gap < -1e-5 * r) { return; }
  let xi = com + (axis * b) / scale;
  let xj = q_rot_inv(pj.quat, offset + up * (b - gap));
  if (abs(eval_shape(st.info.x, xi, p.s, params.time)) > 1e-5 * r ||
      abs(eval_shape(sj.info.x, xj, pj.s, params.time)) > 1e-5 * r) { return; }
  var best = 1e30;
  var selected = 0xffffffffu;
  for (var k = first; k < end; k++) {
    let item = solver_ws[CSR_BASE_U32 + k];
    if ((item >> 30u) != 0u) { return; }
    let ci = item & 0x1fffffffu;
    let row = bitcast<vec4u>(contacts_hot[5u * ci]);
    if (select(row.x, row.y, row.x == i) != j) { return; }
    let local = contacts_cold[4u * ci + select(0u, 1u, row.y == i)].xyz;
    let other = contacts_cold[4u * ci + select(1u, 0u, row.y == i)].xyz;
    let error = length(local - xi);
    // A second load-bearing point can transmit tangential strain.
    if (error > 0.01 * r && abs(dot(ext, local - xi)) < 1e-5 * r &&
        abs(dot(face, other - xj)) < 1e-5 * r) { return; }
    if (error < best) { best = error; selected = ci; }
  }
  let sol = loaded_stretch(st, g, p.s.x, pred, dot(shift, up), max(0.0, gap), b, alpha);
  if (!sol.valid || selected == 0xffffffffu) { return; }
  let s = vec4f(sol.s, 0, 0, 0);
  // The resultant exerts no torque. Preserve the predicted rotation
  // exactly so recovery sees no spurious angular correction at small h.
  let disp = p.delta.xyz + sol.dz * up + (rc - q_rot(pred.quat, map_phi(mode, com, s)));
  poses_curr[i] = BodyPose(p.home, vec4f(disp, p.delta.w), pred.quat, s);

  // The loaded pair has one resultant. Store the two material points
  // and the dual for the next polish, and release all speculative rows.
  for (var k = first; k < end; k++) {
    let ci = solver_ws[CSR_BASE_U32 + k] & 0x1fffffffu;
    let h = 5u * ci;
    let row = bitcast<vec4u>(contacts_hot[h]);
    contacts_hot[h] = bitcast<vec4f>(vec4u(row.xyz, (row.w & 251u) | CLOSED_SUPPORT));
    let load = select(0.0, -sol.load * params.inv_dt2, ci == selected);
    contacts_hot[h + 4u] = vec4f(load, 0, 0, contacts_hot[h + 4u].w);
    if (ci != selected) { continue; }
    let col = 4u * ci;
    let xa = select(xj, xi, row.x == i);
    let xb = select(xi, xj, row.x == i);
    let n = select(-up, up, row.x == i);
    let t = normalize(cross(n, select(vec3f(1,0,0), vec3f(0,1,0), abs(n.x) > 0.7)));
    let point = (pj.home.xyz - poses_prev[row.x].home.xyz) + pj.delta.xyz + q_rot(pj.quat, xj);
    contacts_hot[h + 1u] = vec4f(point, contacts_hot[h + 1u].w);
    contacts_hot[h + 2u] = vec4f(n, contacts_hot[h + 2u].w);
    contacts_hot[h + 3u] = vec4f(t, sol.gap);
    contacts_cold[col] = vec4f(xa, contacts_cold[col].w);
    contacts_cold[col + 1u] = vec4f(xb, gap);
    contacts_cold[col + 2u] = vec4f(xa, contacts_cold[col + 2u].w);
    contacts_cold[col + 3u] = vec4f(xb, contacts_cold[col + 3u].w);
  }
}
`;
