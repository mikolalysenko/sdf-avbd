// Eliminate a connected set of parallel support constraints in the
// primal block solve. When gravity is a principal stretch direction,
// translation along gravity and stretch preserve horizontal faces and
// the normal contact Jacobian leaves just one free coordinate per body.
// Every step rechecks the rows and trial motion and computes new internal
// forces, contact pressures and velocities, including at static equilibrium.
export function elasticSupportWgsl(n) {
  return /* wgsl */ `
const NO_FACE = 0xffffffffu;
const FIXED_FACE = 0xfffffffeu;
var<workgroup> adjacent: array<vec2u, ${n}>;     // below, above
var<workgroup> faces: array<vec4f, ${n}>;        // bottom, top, axial rate and transverse bound
var<workgroup> axial: array<vec2f, ${n}>;        // free COM step, clearance
var<workgroup> shear: array<vec4f, ${n}>;        // second moment, mu/r, dual, stiffness
var<workgroup> solution: array<vec4f, ${n}>;     // ds, N*h^2, dz, shear*h^2
var<workgroup> response: array<vec4f, ${n}>;     // ds as a function of parent, axial pivot
var<workgroup> constraint: array<vec4f, ${n}>;   // normal Jacobian, offset and RHS
// Transverse stretch eigenvalues and fractions of the patch's radial
// moment on the first transverse axis, for this body and the one below.
var<workgroup> radial: array<vec4f, ${n}>;
var<workgroup> eliminated: array<bool, ${n}>;

// Use exp(x)-1 from a local expansion when exp(x) would round to 1.
// The incremental constraint must also resolve the last microns of
// settling and tiny differences between neighboring stretches.
fn stretch_delta(x: f32) -> f32 {
  return select(exp(x) - 1.0, x * (1.0 + x * (0.5 + x / 6.0)), abs(x) < 0.01);
}

// A transverse principal direction. Gravity must be an eigenvector
// (checked in axial_trial). In a repeated eigenspace any transverse
// direction is equivalent.
fn transverse_axis(q: vec4f, up: vec3f) -> vec3f {
  let a = abs(q_rot_inv(q, up));
  return select(select(vec3f(0,0,1), vec3f(0,1,0), a.y < a.z), vec3f(1,0,0), a.x < min(a.y, a.z));
}

// Project the two transverse stretches and their derivatives on the
// radial traction basis. The derivative enters both sides of the Schur
// complement, so work on the patch and work on its modes agree.
fn radial_change(g: vec2f, w: f32, x: f32) -> vec2f {
  let d = stretch_delta(g.x * x);
  let v = vec2f(d, g.x * (1.0 + d));
  if (g.x == g.y) { return v; }
  let e = stretch_delta(g.y * x);
  return mix(vec2f(e, g.y * (1.0 + e)), v, w);
}

fn solve_column(top: u32, n: u32) {
  if (top >= n || adjacent[top].y != NO_FACE || adjacent[top].x >= n) { return; }
  // The reciprocal links rule out forks, cycles and a partial solve
  // of a stack with a free, sliding or tipping neighbor. No scratch
  // is shared between top lanes, including on rejection.
  var base = top;
  for (var k = 0u; k < n; k++) {
    let p = adjacent[base].x;
    if (p >= n) { return; }
    if (adjacent[p].x == FIXED_FACE) { break; }
    if (adjacent[p].y != base) { return; }
    base = p;
  }
  if (adjacent[adjacent[base].x].x != FIXED_FACE) { return; }

  let h = params.dt;
  let h2 = h * h;
  for (var it = 0u; it < 8u; it++) {
    var i = top;
    var H = vec3f(0);  // symmetric (zz,zs,ss) Schur complement from child
    var g = vec2f(0);
    for (var k = 0u; k < n; k++) {
      let p = adjacent[i].x;
      let st = body_props(i);
      let mode = st.info.y & 255u;
      let arch = st.info.z - 1u;
      let mass = st.com_mass.w;
      let prev = poses_prev[i].s;
      let x = solution[i].x;
      let xp = solution[p].x;
      let s = vec4f(prev.x + x, 0, 0, 0);
      let dk = eval_deform_sweep_fused(arch, mode, 1u, mass, s, prev);
      let nh = eval_neohookean(arch, mode, 1u, st.lame_vol.x, st.lame_vol.y, s, 0u, 1u);
      // Same backward Euler primal, including the discrete inertia
      // derivative, as in the full 7x7 solve. Scale by h^2 throughout.
      let m = dk.Mss_mid[0].x;
      let ks = m + h * (st.sp_d.x + h * (nh.K_diag.x + st.sp_k.x));
      let gs = m * (s.x - poses_pred[i].s.x) + h * st.sp_d.x * x
        + h2 * (st.sp_k.x * (s.x - st.sp_rest.x) - nh.f_el.x)
        + 0.5 * (dk.Mss_cur_diag.x - dk.Mss_prev_diag.x) * x;
      H += vec3f(mass, 0, ks);
      g += vec2f(-mass * axial[i].x, gs - ks * x);

      // A tensile multiplier opens this link. Eliminate both free
      // coordinates at the root of the detached segment, then test
      // the actual gap during back substitution.
      if (solution[i].y == 0.0) {
        let b = H.y / H.x;
        let pivot = H.z - b * H.y;
        if (!(pivot > 0.0)) { return; }
        response[i] = vec4f(0, 0, (b * g.x - g.y) / pivot, 0);
        constraint[i] = vec4f(b, -g.x / H.x, 0, 0);
        if (i == base) { break; }
        H = vec3f(0);
        g = vec2f(0);
        i = p;
        continue;
      }

      // Linearized contact: z_i + b ds_i = v.y_parent + c.
      let fi = faces[i];
      let fp = faces[p];
      let di = stretch_delta(fi.z * x);
      let dp = stretch_delta(fp.z * xp);
      let b = fi.x * fi.z * (1.0 + di);
      let a = fp.y * fp.z * (1.0 + dp);
      let v = vec2f(1, a);
      let c = (fp.y * dp - a * xp) - (fi.x * di - b * x) - axial[i].y;

      // A pressure-weighted shear distribution has zero resultant and
      // torque. Project its scalar dual onto the most restrictive disk
      // and include its secant stiffness in the condensation.
      let fr = shear[i];
      let plane = radial[i];
      let ri = radial_change(plane.xy, plane.z, x);
      let rp = radial_change(radial[p].xy, plane.w, xp);
      let ti = ri.y;
      let tp = rp.y;
      let trial = fr.z + fr.w * (ri.x - rp.x);
      let limit = fr.y * solution[i].y;
      let kt = fr.x * fr.w * min(1.0, limit / max(abs(trial), 1e-30));
      let gt = fr.x * clamp(trial, -limit, limit) - kt * (ti * x - tp * xp);

      // Substitute y_i = (v.y_parent + c, 0) + (-b, 1) ds_i,
      // factor the scalar pivot, then pass a 2x2 block to the parent.
      let pivot = H.z + b * (b * H.x - 2.0 * H.y) + kt * ti * ti;
      if (!(pivot > 0.0)) { return; }
      let t = H.y - b * H.x;
      let off = v * t - vec2f(0, kt * ti * tp);
      let rhs = g.y - b * g.x + c * t + gt * ti;
      response[i] = vec4f(-off / pivot, -rhs / pivot, H.x);
      constraint[i] = vec4f(b, c, H.y, g.x);
      if (i == base) { break; }
      g = (g.x + H.x * c) * v - vec2f(0, gt * tp) - off * (rhs / pivot);
      H = H.x * vec3f(1, a, a * a) + vec3f(0, 0, kt * tp * tp)
          - vec3f(off.x * off, off.y * off.y) / pivot;
      i = p;
    }

    var parent_step = vec2f(0);
    var parent_x = 0.0;
    var error = 0.0;
    for (var k = 0u; k < n; k++) {
      let p = adjacent[i].x;
      let st = body_props(i);
      let u = response[i];
      let f = constraint[i];
      let fi = faces[i];
      let fp = faces[p];
      let xp = parent_step.y;
      let x = u.z + dot(u.xy, parent_step);
      let open = u.w == 0.0;
      let follow = parent_step.x + fp.y * fp.z * exp(fp.z * parent_x) * xp;
      let z = select(follow, 0.0, open) + f.y - f.x * x;
      var load = u.w * z + f.z * x + f.w;
      let s = poses_prev[i].s.x + x;
      if (!(abs(fi.z * x) <= 0.1 && abs(fi.w * x) <= 0.1 && s >= st.s_min.x && s <= st.s_max.x)) { return; }
      if (open) {
        let gap = (z - parent_step.x) + axial[i].y + fi.x * stretch_delta(fi.z * x) - fp.y * stretch_delta(fp.z * xp);
        if (gap < -1e-6 * st.bbox_c_r.w) {
          load = st.com_mass.w * length(params.gravity.xyz) * h2;
          error = 1.0;
        }
      } else if (load <= 0.0) {
        load = 0.0;
        error = 1.0;
      }

      let fr = shear[i];
      let plane = radial[i];
      let ri = radial_change(plane.xy, plane.z, x);
      let rp = radial_change(radial[p].xy, plane.w, xp);
      let trial = fr.z + fr.w * (ri.x - rp.x);
      let limit = fr.y * load;
      let tau = clamp(trial, -limit, limit);
      let old = solution[i];
      error = max(error, abs(x - old.x) * max(abs(fi.z), abs(fi.w)));
      if (load > 0.0) { error = max(error, abs(tau - old.w) * st.bbox_c_r.w / load * 0.001); }
      parent_step = vec2f(z, x);
      parent_x = old.x;
      solution[i] = vec4f(x, load, z, tau);
      if (i == top) { break; }
      i = adjacent[i].y;
    }
    if (error < 1e-6) {
      for (var k = 0u; k < n; k++) {
        eliminated[i] = true;
        if (i == base) { break; }
        i = adjacent[i].x;
      }
      return;
    }
  }
}

// Test the symmetry conditions of the trial step. The full AVBD block
// handles all other motion, any transverse load, or a general mode.
fn axial_trial(st: BodyStatic, p: BodyPose, d: BodyPose, up: vec3f, shift: vec3f, alpha: f32) -> bool {
  let mode = st.info.y & 255u;
  let r = st.bbox_c_r.w;
  let axis = q_rot_inv(p.quat, up);
  let g = map_mode_info(mode, 0u).xyz;
  // A diagonal map preserves the horizontal plane exactly when
  // diag(g) a = alpha a. Test this independently of mode units.
  let scale = max(abs(g.x), max(abs(g.y), abs(g.z)));
  if (length(axis * (g - alpha)) > 1e-5 * scale ||
      length(cross(shift, up)) > 1e-6 * r || length(q_diff_world(p.quat, d.quat)) > 1e-6) { return false; }
  let mass = st.com_mass.w;
  let dk = eval_deform_sweep_fused(st.info.z - 1u, mode, 1u, mass, p.s, p.s);
  return length(dk.Hs0 - cross(dk.y_com, dk.Ps0)) < 1e-6 * mass * r * r;
}

// Aggregate tangent stiffness and the old shear in the radial basis.
// The per-row force is w_j * tau * r_j. Sum(w_j r_j) = 0, and the
// bound |tau| <= mu*N/max|r_j| satisfies every Coulomb cone.
fn radial_shear(i: u32, below: u32, up: vec3f, rates: vec2f, start: u32, mask: u32,
                pressure: Pressure, cm: vec3f, basis: mat3x2f, radius: f32) -> vec4f {
  var moment = 0.0;
  // On either endpoint the fraction along u is
  // sum(w_j (u.r_j)^2) / sum(w_j |r_j|^2). Compute each fraction
  // in its own material frame from this same contact patch.
  var components = vec2f(0);
  let qa = poses_prev[i].quat;
  let qb = poses_prev[below].quat;
  let ua = radius * (basis * q_rot(qa, transverse_axis(qa, up)));
  let ub = radius * (basis * q_rot(qb, transverse_axis(qb, up)));
  var max_r2 = 0.0;
  var tau = 0.0;
  var stiffness = 0.0;
  var mu = 1e30;
  let p = poses_prev[i];
  for (var bits = mask; bits != 0u; bits &= bits - 1u) {
    let ci = support_row(start, bits);
    let h = 5u * ci;
    let u = support_point(ci, p.home.xyz, cm, basis);
    let w = pressure_weight(pressure, bits, u);
    if (w <= 0.0) { continue; }
    let r = radius * u;
    let n = contacts_hot[h + 2u];
    let t = contacts_hot[h + 3u].xyz;
    let f = contacts_hot[h + 4u].yz;
    let sign = select(-1.0, 1.0, bitcast<u32>(contacts_hot[h].x) == i);
    let rr = dot(r, r);
    moment += w * rr;
    let projected = vec2f(dot(r, ua), dot(r, ub));
    components += w * projected * projected;
    max_r2 = max(max_r2, rr);
    tau += sign * dot(r, radius * (basis * (t * f.x + cross(n.xyz, t) * f.y)));
    stiffness += contacts_cold[ci * 4u + 3u].w * rr;
    mu = min(mu, n.w);
  }
  radial[i] = vec4f(rates, clamp(components / max(moment, 1e-30), vec2f(0), vec2f(1)));
  let scale = params.dt * params.dt / max(moment, 1e-30);
  return vec4f(moment, mu * inverseSqrt(max(max_r2, 1e-30)), tau * scale, stiffness * scale);
}

fn elastic_support(lid: u32) {
  let n = params.counts0.x;
  let i = min(lid, n - 1u);
  let up = -normalize(params.gravity.xyz);
  let u = normalize(cross(up, select(vec3f(1,0,0), vec3f(0,0,1), abs(up.x) > 0.85)));
  let st = body_props(i);
  let mode = st.info.y & 255u;
  let radius = st.bbox_c_r.w;
  let basis = transpose(mat2x3f(u, cross(up, u))) * (1.0 / max(radius, 1e-12));
  let p = poses_prev[i];
  let d = poses_pred[i];
  let rc = q_rot(p.quat, map_phi(mode, st.com_mass.xyz, p.s));
  let com = p.delta.xyz + rc;
  let start = sm_off(i);
  let end = min(start + sm_deg(i), MAX_ADJ_ITEMS);
  var mask = 0u;
  var lower_rows = 0u;
  var pressure: Pressure;
  if (lid < n) {
    adjacent[i] = vec2u(NO_FACE);
    if (p.delta.w == 0.0) {
      adjacent[i].x = FIXED_FACE;
    } else if (end > start && end - start <= 32u) {
      let shift = (d.delta.xyz - p.delta.xyz) + (q_rot(d.quat, map_phi(mode, st.com_mass.xyz, d.s)) - rc);
      let g = map_mode_info(mode, 0u).xyz;
      let axis = q_rot_inv(p.quat, up);
      let alpha = dot(axis, g * axis);
      var ok = axial_trial(st, p, d, up, shift, alpha);
      var links = vec2u(NO_FACE);
      var gap = 0.0;
      var height = vec2f(0);
      // A column may include speculative witnesses on a rounded rim.
      // Certify the load using only polished contacts on the two outer
      // planes. Since the stretch preserves those planes, closing their
      // gap keeps every other point of the pair separated as well.
      let extent = axis * map_exp_diag(mode, p.s);
      let center = dot(extent, st.bbox_c_r.xyz - st.com_mass.xyz);
      let bound = dot(abs(extent), st.bbox_h_feat.xyz);
      let tol = 0.00025 * radius;
      for (var j = start; ok && j < end; j++) {
        let item = solver_ws[CSR_BASE_U32 + j];
        let ci = item & 0x1fffffffu;
        let second = (item & 0x20000000u) != 0u;
        let row = bitcast<vec4u>(contacts_hot[5u * ci]);
        let normal = contacts_hot[5u * ci + 2u].xyz;
        let other = select(row.y, row.x, second);
        let cosine = dot(select(normal, -normal, second), up);
        if ((row.w & (9u | TURNING_PLANE)) != 0u || abs(cosine) < 0.9) { ok = false; break; }
        let bottom = cosine > 0.0;
        let side = select(1u, 0u, bottom);
        if (links[side] != NO_FACE && links[side] != other) { ok = false; break; }
        links[side] = other;
        height[side] = center + select(bound, -bound, bottom);
        if (bottom) {
          lower_rows |= 1u << (j - start);
          let pj = poses_prev[other];
          let sj = body_props(other);
          let extj = q_rot_inv(pj.quat, up) * map_exp_diag(sj.info.y & 255u, pj.s);
          let top_j = dot(extj, sj.bbox_c_r.xyz) + dot(abs(extj), sj.bbox_h_feat.xyz);
          let base_i = dot(extent, st.bbox_c_r.xyz) - bound;
          let clearance = dot(body_rel_pos(p, pj), up) + base_i - top_j;
          if (clearance < -tol || clearance > 0.35 * radius) { ok = false; break; }
          let xi = contacts_cold[4u * ci + select(0u, 1u, second)].xyz;
          let xj = contacts_cold[4u * ci + select(1u, 0u, second)].xyz;
          if (length(cross(normal, up)) > 0.002 ||
              abs(dot(extent, xi) - base_i) > tol || abs(dot(extj, xj) - top_j) > tol) { continue; }
          if (mask == 0u && pj.delta.w > 0.0) {
            let rcj = q_rot(pj.quat, map_phi(sj.info.y & 255u, sj.com_mass.xyz, pj.s));
            let offset = body_rel_pos(p, pj) + (rc - rcj);
            if (length(basis * offset) > 1e-5) { ok = false; break; }
          }
          mask |= 1u << (j - start);
          gap = max(0., clearance);
        }
      }
      if (ok && countOneBits(mask) >= 3u && height.x < 0.0 && height.y >= 0.0) {
        pressure = support_pressure(start, mask, p.home.xyz, com, basis, vec2f(0));
        if (pressure.mask != 0u) {
          adjacent[i] = links;
          let beta = dot(g, transverse_axis(p.quat, up));
          let transverse = vec2f(beta, g.x + g.y + g.z - alpha - beta);
          faces[i] = vec4f(height, alpha, max(abs(transverse.x), abs(transverse.y)));
          axial[i] = vec2f(dot(shift, up), gap);
          shear[i] = radial_shear(i, links.x, up, transverse, start, mask, pressure, com, basis, radius);
          solution[i].y = st.com_mass.w * length(params.gravity.xyz) * params.dt * params.dt;
        }
      }
    }
  }
  workgroupBarrier();
  solve_column(lid, n);
  workgroupBarrier();
  storageBarrier();
  if (lid >= n || !eliminated[i]) { return; }
  let sol = solution[i];
  let parent = adjacent[i].x;
  let lower = solution[parent];
  let gap = axial[i].y + sol.z - lower.z + faces[i].x * stretch_delta(faces[i].z * sol.x)
            - faces[parent].y * stretch_delta(faces[parent].z * lower.x);
  let s = vec4f(p.s.x + sol.x, 0, 0, 0);
  let delta = p.delta.xyz + sol.z * up + (rc - q_rot(p.quat, map_phi(mode, st.com_mass.xyz, s)));
  poses_curr[i] = BodyPose(p.home, vec4f(delta, p.delta.w), p.quat, s);
  // The loaded rows below get new forces. Clear any old moment,
  // sticking state and pressure on the remaining open rows.
  for (var bits = lower_rows & ~mask; bits != 0u; bits &= bits - 1u) {
    let h = 5u * support_row(start, bits);
    let row = bitcast<vec4u>(contacts_hot[h]);
    contacts_hot[h] = bitcast<vec4f>(vec4u(row.xyz, row.w & 251u));
    contacts_hot[h + 4u] = vec4f(0, 0, 0, contacts_hot[h + 4u].w);
  }
  for (var bits = mask; bits != 0u; bits &= bits - 1u) {
    let ci = support_row(start, bits);
    let h = 5u * ci;
    let point = support_point(ci, p.home.xyz, com, basis);
    let w = max(0.0, pressure_weight(pressure, bits, point));
    let r = transpose(basis) * (point * radius * radius);
    let n_ba = contacts_hot[h + 2u].xyz;
    let t = contacts_hot[h + 3u].xyz;
    let row = bitcast<vec4u>(contacts_hot[h]);
    let sign = select(-1.0, 1.0, row.x == i);
    let tangent = vec2f(dot(r, t), dot(r, cross(n_ba, t))) * (sign * sol.w);
    let force = (w * params.inv_dt2) * vec3f(-sol.y, tangent);
    contacts_hot[h] = bitcast<vec4f>(vec4u(row.xyz, row.w & 255u));
    contacts_hot[h + 3u].w = gap;
    contacts_hot[h + 4u] = vec4f(force, contacts_hot[h + 4u].w);
  }
}
`;
}
