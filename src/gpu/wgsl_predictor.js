import { commonWgsl } from './wgsl_common.js';
import { deformHelpersWgsl } from './wgsl_deform.js';
import { WGSL_HINGE_GRAVITY } from './wgsl_hinge.js';
import { WGSL_STRETCH_PREDICT } from './wgsl_stretch.js';
import { WGSL_IDS, wgslBindings } from './wgsl_bindings.js';

// GPU Inertial Predictor, Prescribed Program Evaluator, Swept AABB Builder,
// and Post-AVBD Momentum-Consistent Velocity Recovery Kernels.

export const WGSL_PREDICTOR_HELPERS = /* wgsl */ `
struct PrescribedEval {
  c: vec3<f32>,
  q: vec4<f32>,
  v: vec3<f32>,
  w: vec3<f32>,
  s: vec4<f32>,
  sdot: vec4<f32>,
};

fn eval_coord_prog_1d(base: f32, v: f32, amp: f32, om: f32, ph: f32, t: f32) -> vec2<f32> {
  let val = base + v * t + amp * (sin(om * t + ph) - sin(ph));
  let rate = v + amp * om * cos(om * t + ph);
  return vec2<f32>(val, rate);
}

fn eval_body_program(prog: BodyProgram, base_s: vec4<f32>, driven_mask: u32, t: f32) -> PrescribedEval {
  let kind = u32(prog.pos0.w);
  var c = prog.pos0.xyz;
  var q = prog.quat0;
  var v = vec3<f32>(0.0);
  var w = vec3<f32>(0.0);

  if (kind == 1u) {
    // body.program: base + v*t + amp*(sin(om*t + ph) - sin(ph)), spin_axis * spin_rate
    let om = prog.lin_v.w;
    let ph = prog.lin_amp.w;
    let sdiff = sin(om * t + ph) - sin(ph);
    let cos_rate = om * cos(om * t + ph);
    c = c + prog.lin_v.xyz * t + prog.lin_amp.xyz * sdiff;
    v = prog.lin_v.xyz + prog.lin_amp.xyz * cos_rate;
    let rate = prog.ang_axis.w;
    if (abs(rate) > 0.0) {
      let ax = prog.ang_axis.xyz;
      q = q_norm(q_mul(q_from_rotvec(ax * (rate * t)), prog.quat0));
      w = ax * rate;
    }
  } else if (kind == 2u) {
    // body.kinematic: pos0 + kv*t + osc_axis*amp*(sin(om*t+ph)-sin(ph)), expmap(kw*t)*quat0
    let om = prog.lin_v.w;
    let ph = prog.lin_amp.w;
    let sdiff = sin(om * t + ph) - sin(ph);
    let cos_rate = om * cos(om * t + ph);
    c = c + prog.lin_v.xyz * t + prog.lin_amp.xyz * sdiff;
    v = prog.lin_v.xyz + prog.lin_amp.xyz * cos_rate;
    let wn = prog.ang_axis.w;
    if (wn > 0.0) {
      let kw = prog.ang_axis.xyz;
      q = q_norm(q_mul(q_from_rotvec(kw * t), prog.quat0));
      w = kw;
    }
  }

  var s_out = base_s;
  var sd_out = vec4<f32>(0.0);
  if ((driven_mask & 1u) != 0u) {
    let r = eval_coord_prog_1d(prog.s_base.x, prog.s_v.x, prog.s_amp.x, prog.s_omega.x, prog.s_phase.x, t);
    s_out.x = r.x; sd_out.x = r.y;
  }
  if ((driven_mask & 2u) != 0u) {
    let r = eval_coord_prog_1d(prog.s_base.y, prog.s_v.y, prog.s_amp.y, prog.s_omega.y, prog.s_phase.y, t);
    s_out.y = r.x; sd_out.y = r.y;
  }
  if ((driven_mask & 4u) != 0u) {
    let r = eval_coord_prog_1d(prog.s_base.z, prog.s_v.z, prog.s_amp.z, prog.s_omega.z, prog.s_phase.z, t);
    s_out.z = r.x; sd_out.z = r.y;
  }
  if ((driven_mask & 8u) != 0u) {
    let r = eval_coord_prog_1d(prog.s_base.w, prog.s_v.w, prog.s_amp.w, prog.s_omega.w, prog.s_phase.w, t);
    s_out.w = r.x; sd_out.w = r.y;
  }
  return PrescribedEval(c, q, v, w, s_out, sd_out);
}

// Vilmart principal-axis splitting for the rigid Euler top. For the
// middle moment B, split the kinetic energy into |L|^2/(2 B) and two
// axis energies (1/I_i - 1/B) P_i^2/2. The spatial L rotation commutes
// with the body rotations, so apply it just once for the whole step.
struct TopDrift {
  q: vec4f,
  dw: vec3f,
};

// A body turn transports principal momentum by its inverse. Work with
// increments of angular velocity: recovering it from a rotated world L
// would magnify roundoff by I_max/I_min on every turn of a slender body.
fn top_turn(state: TopDrift, start: vec3f, ratio: vec3f, axis: vec3f, dt_scaled: f32) -> TopDrift {
  let w = start + state.dw;
  let x = 0.5 * dt_scaled * dot(axis, w);
  let dq = vec4f(cos(x), sin(x) * axis);
  let t = 2.0 * cross(dq.yzw, ratio * w);
  let dw = (cross(dq.yzw, t) - dq.x * t) / ratio;
  return TopDrift(q_mul(state.q, dq), state.dw + dw);
}

fn integrate_rigid_free_top(
  q0: vec4<f32>,
  w0: vec3<f32>,
  q_p: vec4<f32>,
  I_p: vec3<f32>,
  tau_ext: vec3<f32>,
  h: f32
) -> mat2x4<f32> {
  let impulse = (0.5 * h) * tau_ext;
  let free = all(tau_ext == vec3f(0));
  if (free && all(w0 == vec3f(0))) { return mat2x4f(q0, vec4f(0)); }

  let moment = max(I_p, vec3f(1e-30));
  let low = min(moment.x, min(moment.y, moment.z));
  let high = max(moment.x, max(moment.y, moment.z));
  if (low == high) {
    let kick = impulse / low;
    let q = q_norm(q_mul(q_from_rotvec(h * (w0 + kick)), q0));
    return mat2x4f(q, vec4f(w0 + 2.0 * kick, 0));
  }
  let mid = max(min(moment.x, moment.y), min(max(moment.x, moment.y), moment.z));
  let ratio = moment / mid;
  let scale = (mid - moment) / mid;
  let a = select(select(vec3f(0,0,1), vec3f(0,1,0), moment.y == low), vec3f(1,0,0), moment.x == low);
  let c = select(select(vec3f(1,0,0), vec3f(0,1,0), moment.y == high), vec3f(0,0,1), moment.z == high);

  // Half-kick at either end of the free motion.
  let q_start = q_norm(q_mul(q0, q_p));
  let w = q_rot_inv(q_start, w0);
  let kick0 = q_rot_inv(q_start, impulse) / moment;
  let start = w + kick0;
  var state = TopDrift(vec4f(1,0,0,0), vec3f(0));
  // A symmetric top has just one nonzero residual axis. Its flow
  // leaves that component of omega unchanged, so the later product
  // scale * state.dw vanishes and no substeps are needed.
  let symmetric = mid == low || mid == high;
  if (symmetric) {
    state.q = q_from_rotvec(h * scale * start);
  }
  let turn = h * length(start);
  // Keep each split near a small rotation. Bound GPU work for very
  // large turns. Each constituent flow still uses a finite rotation.
  let count = u32(clamp(ceil(turn / 0.13), 1.0, 96.0));
  let step = h / f32(count);
  let da = step * dot(scale, a);
  let dc = step * dot(scale, c);
  for (var k = 0u; !symmetric && k < count; k++) {
    // Fourth-order symmetric composition, with adjacent a turns fused.
    const f = 1.3512071919596578;  // 1 / (2 - cbrt(2))
    state = top_turn(state, start, ratio, a, (0.5 * f) * da);
    state = top_turn(state, start, ratio, c, f * dc);
    state = top_turn(state, start, ratio, a, (0.5 * (1.0 - f)) * da);
    state = top_turn(state, start, ratio, c, (1.0 - 2.0 * f) * dc);
    state = top_turn(state, start, ratio, a, (0.5 * (1.0 - f)) * da);
    state = top_turn(state, start, ratio, c, f * dc);
    state = top_turn(state, start, ratio, a, (0.5 * f) * da);
    state.q = q_norm(state.q);
  }

  // Compose in the initial principal frame. Rotate only the increment
  // back into body axes so a tiny turn survives the basis change.
  let dq = q_norm(q_mul(q_from_rotvec(h * ratio * start), state.q));
  let inc = vec4f(dq.x, q_rot(q_p, dq.yzw));
  let q_pred = q_norm(q_mul(q0, inc));
  let q_end = q_norm(q_mul(q_pred, q_p));
  let kick1 = q_rot_inv(q_end, impulse) / moment;
  let end = (start + state.dw) + kick1;

  // In world coordinates omega = L/B + R (scale * omega_body).
  // Difference the small second term and apply the exact change in L/B.
  let t = 2.0 * cross(dq.yzw, scale * end);
  let dw = scale * (kick0 + state.dw + kick1) + dq.x * t + cross(dq.yzw, t);
  var w_pred = w0 + q_rot(q_start, dw) + h * (tau_ext / mid);

  // Correct free energy drift in the stored frame. Rationalize
  // sqrt(k0/k1) - 1 so a sub-ulp correction survives the division.
  // A torque does work, so only correct an unforced step.
  if (free) {
    let u = q_rot_inv(q_end, w_pred);
    let k0 = dot(w, ratio * w);
    let k1 = dot(u, ratio * u);
    if (k1 > 1e-20) {
      w_pred += ((k0 - k1) / k1 / (1.0 + sqrt(k0 / k1))) * w_pred;
    }
  }
  return mat2x4f(q_pred, vec4f(w_pred, 0));
}
`;

// Shared by the general recover_velocities pass and the rigid
// island reduction. The latter already has both poses and velocities
// in registers when it evaluates kinetic energy.
export const WGSL_RIGID_RECOVERY = /* wgsl */ `    // Exact world angular momentum update with safeguard against extreme needle-axis inversion
    let q_wp_p = q_mul(pose_p.quat, st.q_principal);
    let q_wp_n = q_mul(pose_n.quat, st.q_principal);
    let Ip = st.eig_mu.xyz;
    let inv_Ip = 1.0 / max(Ip, vec3<f32>(1e-30));
    let Lw_p = q_rot(q_wp_p, Ip * q_rot_inv(q_wp_p, vel_p.w.xyz));
    let dLw_con = q_rot(q_wp_n, Ip * q_rot_inv(q_wp_n, dtheta * inv_dt));
    let wn_L = q_rot(q_wp_n, q_rot_inv(q_wp_n, Lw_p + dLw_con) * inv_Ip);
    let max_I = max(Ip.x, max(Ip.y, Ip.z));
    let min_I = max(min(Ip.x, min(Ip.y, Ip.z)), 1e-30);
    if (max_I <= 10.0 * min_I) {
      wn = wn_L;
    }

    let pose0_r = poses_prev[bi];
    let rc_0 = q_rot(pose0_r.quat, st.com_mass.xyz);
    let rc_p = q_rot(pose_p.quat, st.com_mass.xyz);
    let rc_n = q_rot(pose_n.quat, st.com_mass.xyz);
    let v_com_0 = vel_0.v.xyz + cross(vel_0.w.xyz, rc_0);
    let v_com_p = vel_p.v.xyz + cross(vel_p.w.xyz, rc_p);
    let dx_com = dc + (rc_n - rc_p);
    let v_com_n = v_com_p + dx_com * inv_dt;
    if (g_len2 > 1e-12) {
      w_grav_next = clamp(dot((v_com_n - v_com_0) * inv_dt, g_vec) / g_len2, 0.0, 1.0);
    }
    vn = v_com_n - cross(wn, rc_n);`;

// The predictor module: inertial prediction, swept AABBs, velocity recovery and the pose snapshot/clamp kernels.
export function buildPredictorWgsl(c) {
  return /* wgsl */ `
${commonWgsl(c.smallRigid || c.diagonalContacts, c.splitOrigins)}
${WGSL_IDS}
${c.shapeWgsl}
${c.mapWgsl}

${wgslBindings(
  'U params, s poses_curr, s poses_prev, s poses_pred, s vels_curr, s vels_pred, r body_static,' +
  ' r scene_tables, s world_aabbs' + (c.multiLaneRigid ? ', s body_step' : ''),
  c.bodyLayout
)}

const FORCE_OFFSET_VEC4: u32 = ${c.forceOffsetVec4}u;

fn load_program(idx: u32) -> BodyProgram {
  let b = idx * 10u;
  return BodyProgram(
    scene_tables[b + 0u], scene_tables[b + 1u], scene_tables[b + 2u], scene_tables[b + 3u], scene_tables[b + 4u],
    scene_tables[b + 5u], scene_tables[b + 6u], scene_tables[b + 7u], scene_tables[b + 8u], scene_tables[b + 9u]
  );
}

fn load_force(idx: u32) -> ExternalForce {
  let b = FORCE_OFFSET_VEC4 + idx * 4u;
  let m = bitcast<vec4<u32>>(scene_tables[b + 0u]);
  return ExternalForce(m, scene_tables[b + 1u], scene_tables[b + 2u], scene_tables[b + 3u]);
}
${c.forceIndexVec4 != null ? `
fn force_offset(bi: u32) -> u32 {
  return bitcast<vec4<u32>>(scene_tables[${c.forceIndexVec4}u + bi / 4u])[bi % 4u];
}` : ''}

${deformHelpersWgsl(c.deformMaxB, c.deformMaxM, c.linearMode, false, c.freeStretch).replaceAll('deform_data[', `scene_tables[${c.deformOffsetVec4}u + `)}
${c.freeStretch ? WGSL_STRETCH_PREDICT : ''}
${WGSL_PREDICTOR_HELPERS}

// The two poses in a sweep share one home, including on rebase steps.
fn sweep_center(p: BodyPose) -> vec3f {
  return ${c.splitOrigins ? 'p.delta.xyz' : 'body_world_pos(p)'};
}

fn store_sweep(bi: u32, home: vec3f, lo: vec4f, hi: vec4f) {
${c.splitOrigins ? `  // Keep the tight endpoints for pair tests. The expanded world
  // box covers rounding in the spatial hash and in the renderer.
  let base = 2u * params.counts0.x + 3u * bi;
  world_aabbs[base] = vec4f(home, 0);
  world_aabbs[base + 1u] = lo;
  world_aabbs[base + 2u] = hi;
  let pad = abs(home) * 2.384185791e-7;
  world_aabbs[2u * bi] = vec4f((home + lo.xyz) - pad, 0);
  world_aabbs[2u * bi + 1u] = vec4f((home + hi.xyz) + pad, 0);` :
`  world_aabbs[2u * bi] = lo;
  world_aabbs[2u * bi + 1u] = hi;`}
}

fn compute_deformed_world_aabb(
  c: vec3<f32>,
  q: vec4<f32>,
  s: vec4<f32>,
  mode_group: u32,
  m_modes: u32,
  bbox_c: vec3<f32>,
  bbox_h: vec3<f32>,
  margin: f32
) -> mat2x4<f32> {
  let R = q_to_mat(q);
  let pad = vec3f(margin);
  if (m_modes == 0u) {
    let wc = c + R * bbox_c;
    let ar0 = abs(R[0]); let ar1 = abs(R[1]); let ar2 = abs(R[2]);
    let wh = ar0 * bbox_h.x + ar1 * bbox_h.y + ar2 * bbox_h.z + pad;
    return mat2x4<f32>(vec4<f32>(wc - wh, 0.0), vec4<f32>(wc + wh, 0.0));
  }
  let lo0 = bbox_c - bbox_h;
  let hi0 = bbox_c + bbox_h;
  var wlo = vec3<f32>(1e30);
  var whi = vec3<f32>(-1e30);
  for (var cx = 0u; cx < 2u; cx = cx + 1u) {
    let x = select(lo0.x, hi0.x, cx == 1u);
    for (var cy = 0u; cy < 2u; cy = cy + 1u) {
      let y = select(lo0.y, hi0.y, cy == 1u);
      for (var cz = 0u; cz < 2u; cz = cz + 1u) {
        let z = select(lo0.z, hi0.z, cz == 1u);
        let wp = c + R * map_phi(mode_group, vec3<f32>(x, y, z), s);
        wlo = min(wlo, wp);
        whi = max(whi, wp);
      }
    }
  }
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    for (var side = 0u; side < 2u; side = side + 1u) {
      var fc = bbox_c;
      let val = select(-1.0, 1.0, side == 1u);
      if (axis == 0u) { fc.x = fc.x + val * bbox_h.x; }
      else if (axis == 1u) { fc.y = fc.y + val * bbox_h.y; }
      else { fc.z = fc.z + val * bbox_h.z; }
      let wp = c + R * map_phi(mode_group, fc, s);
      wlo = min(wlo, wp);
      whi = max(whi, wp);
    }
  }
  var extra = pad;
  for (var k = 0u; k < m_modes; k = k + 1u) {
    let info = map_mode_info(mode_group, k);
    if (info.w >= 0.0) {
      let sk = select(select(select(s.x, s.y, k == 1u), s.z, k == 2u), s.w, k == 3u);
      extra = extra + vec3f(1.25 * abs(sk));
    }
  }
  return mat2x4<f32>(vec4<f32>(wlo - vec3<f32>(extra), 0.0), vec4<f32>(whi + vec3<f32>(extra), 0.0));
}

@compute @workgroup_size(64)
fn predict_step(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x) { return; }

  let st = body_props(bi);
  let meta_y = st.info.y;
  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;
  let motion_code = (meta_y >> 16u) & 0xffu;
  let driven_mask = (meta_y >> 24u) & 0xffu;
  let deform_arch_p1 = st.info.z;
  let prog_idx_p1 = st.info.w & 0xffffu;

  var pose0 = poses_curr[bi];
  let vel0 = vels_curr[bi];
  let h = params.dt;
  let t0 = params.time;
  let t1 = t0 + h;

  let rebase_lim = max(st.bbox_h_feat.xyz * 2.0, vec3<f32>(0.05));
${c.splitOrigins ? `  // Shift the dynamic home without losing the residual of the sum.
  // Prescribed displacements are measured from a fixed initial home.
  if (motion_code == 0u && any(abs(pose0.delta.xyz) > rebase_lim)) {
    let next = rounded_origin(pose0.home.xyz + pose0.delta.xyz);
    let offset = home_difference(next, pose0.home.xyz);
    pose0.home = vec4f(next, 0.);
    pose0.delta = vec4f(pose0.delta.xyz - offset, pose0.delta.w);
  }` : `  if (any(abs(pose0.delta.xyz) > rebase_lim)) {
    pose0.home = vec4<f32>(pose0.home.xyz + pose0.delta.xyz, 0.0);
    pose0.delta = vec4<f32>(0.0, 0.0, 0.0, pose0.delta.w);
  }`}
  poses_prev[bi] = pose0;

  if (motion_code != 0u) {
    var pose1 = pose0;
    var vel1 = BodyVel(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if (prog_idx_p1 > 0u) {
      let pe = eval_body_program(load_program(prog_idx_p1 - 1u), pose0.s, driven_mask, t1);
      pose1.delta = vec4<f32>(${c.splitOrigins ? 'pe.c' : 'pe.c - pose1.home.xyz'}, 0.0);
      pose1.quat = pe.q;
      pose1.s = pe.s;
      vel1.v = vec4<f32>(pe.v, 0.0);
      vel1.w = vec4<f32>(pe.w, 0.0);
      vel1.sdot = pe.sdot;
    }
    poses_pred[bi] = pose1;
    poses_curr[bi] = pose1;${c.multiLaneRigid ? `
    let bb = bi * 4u;
    body_step[bb] = pose1.home;
    body_step[bb + 1u] = vec4f(pose1.delta.xyz + q_rot(pose1.quat, st.com_mass.xyz), 0);
    body_step[bb + 2u] = vec4f(0, 0, 0, st.bbox_h_feat.w);
    body_step[bb + 3u] = vec4f(0);` : ''}
    vels_pred[bi] = vel1;
    vels_curr[bi] = vel1;

    let c0 = sweep_center(pose0);
    let c1 = sweep_center(pose1);
${c.multiLaneRigid ? `    // Keep the support in the hash across a rebound gap. Another
    // impact can reverse the motion before the end of the step.
    let extra = min(0.20 * st.bbox_h_feat.w, 0.075 * st.bbox_c_r.w);
    let margin = max(0.01 * st.bbox_h_feat.w, extra) + length(c1 - c0);` :
    '    let margin = 0.01 * st.bbox_h_feat.w + length(c1 - c0);'}
    let ab0 = compute_deformed_world_aabb(c0, pose0.quat, pose0.s, mode_group, m_modes, st.bbox_c_r.xyz, st.bbox_h_feat.xyz, margin);
    let ab1 = compute_deformed_world_aabb(c1, pose1.quat, pose1.s, mode_group, m_modes, st.bbox_c_r.xyz, st.bbox_h_feat.xyz, margin);
    store_sweep(bi, pose0.home.xyz, min(ab0[0], ab1[0]), max(ab0[1], ab1[1]));
    return;
  }

  var f_ext = vec3<f32>(0.0);
  var tau_ext_origin = vec3<f32>(0.0);
  let t_mid = t0 + 0.5 * h;
  let force_end = ${c.forceIndexVec4 != null ? 'force_offset(bi + 1u)' : 'params.counts0.z'};
  for (var fi = ${c.forceIndexVec4 != null ? 'force_offset(bi)' : '0u'}; fi < force_end; fi++) {
    let ef = load_force(fi);
    if (${c.forceIndexVec4 != null ? '' : 'ef.info.x == bi && '}t_mid >= ef.point_t0.w - 1e-7 && t_mid <= ef.force_t1.w + 1e-7) {
      let fv = ef.force_t1.xyz;
      f_ext = f_ext + fv;
      tau_ext_origin = tau_ext_origin + ef.torque.xyz;
      if (ef.info.y != 0u) {
        let r_arm = q_rot(pose0.quat, map_phi(mode_group, ef.point_t0.xyz, pose0.s));
        tau_ext_origin = tau_ext_origin + cross(r_arm, fv);
      }
    }
  }${c.enableGrab ? `
  {
    // Interactive grab handle: critically damped spring from a body-local anchor to a world target, carrying the body's weight.
    // Stiffness and damping scale with the body's mass, the force is capped at mass * a_max, and a mass-scaled angular
    // damper calms the spin. The spring is written as a velocity servo whose target speed is capped at a fraction of the
    // body's thinnest feature per step: a handle that yanks a body through a wall faster than contact can follow is not a
    // force any scene applies (a 6 m/s flick moved gyroid pieces 26 mm per step past 16 mm struts and tore pairs apart).
    let g0 = scene_tables[${c.grabOffsetVec4}u];
    let g1 = scene_tables[${c.grabOffsetVec4 + 1}u];
    let g2 = scene_tables[${c.grabOffsetVec4 + 2}u];
    if (g2.w > 0.0 && bitcast<u32>(g0.w) == bi) {
      let m_g = st.com_mass.w;
      let r_g = q_rot(pose0.quat, g0.xyz);
${c.splitOrigins ? `      // Subtract the two high parts before adding the local offsets.
      // Forming either world position first would round off the drag.
      let low = scene_tables[${c.grabOffsetVec4 + 3}u].xyz;
      let error = home_difference(g1.xyz, pose0.home.xyz) + (low - pose0.delta.xyz) - r_g;` :
      '      let error = g1.xyz - (body_world_pos(pose0) + r_g);'}
      let v_g = vel0.v.xyz + cross(vel0.w.xyz, r_g);
      var v_t = (g1.w / (2.0 * g2.x)) * error;
      let v_cap = g2.w * max(st.bbox_h_feat.w, 1e-4) * params.inv_dt;
      let v_t_len = length(v_t);
      if (v_t_len > v_cap) { v_t = v_t * (v_cap / v_t_len); }
      // The servo is an explicit damper on the anchor's velocity, so it has to be sized by the mass the anchor feels,
      // not by the body's. A push f at an anchor r from the centre of mass also turns the body: the anchor accelerates
      // by W f with W = 1 / m + [r]x^T I^-1 [r]x. With f = m k (v_t - v_g) the anchor's velocity error is multiplied by
      // 1 - h k m W every step, and once m r^2 / I passes about 6 (a foot, a tail, the tip of a leg) it alternates in
      // sign and grows to the force cap: a body held there buzzed at +-50 rad/s. f = W^-1 k (v_t - v_g) closes the error
      // at the rate k in every direction, and is the old force when the anchor is the centre of mass.
      let q_wp_g = q_norm(q_mul(pose0.quat, st.q_principal));
      let r_cp = q_rot_inv(q_wp_g, r_g - q_rot(pose0.quat, st.com_mass.xyz));
      let inv_I_g = 1.0 / max(st.eig_mu.xyz, vec3<f32>(1e-30));
      let inv_m_g = 1.0 / max(m_g, 1e-30);
      let W0 = vec3<f32>(inv_m_g, 0.0, 0.0) + cross(inv_I_g * cross(r_cp, vec3<f32>(1.0, 0.0, 0.0)), r_cp);
      let W1 = vec3<f32>(0.0, inv_m_g, 0.0) + cross(inv_I_g * cross(r_cp, vec3<f32>(0.0, 1.0, 0.0)), r_cp);
      let W2 = vec3<f32>(0.0, 0.0, inv_m_g) + cross(inv_I_g * cross(r_cp, vec3<f32>(0.0, 0.0, 1.0)), r_cp);
      // W is symmetric positive definite (eigenvalues >= 1 / m): solve W x = dv by cofactors
      let dv_p = q_rot_inv(q_wp_g, v_t - v_g);
      let c0 = cross(W1, W2);
      let c1 = cross(W2, W0);
      let c2 = cross(W0, W1);
      let x_p = (c0 * dv_p.x + c1 * dv_p.y + c2 * dv_p.z) / dot(W0, c0);
      var f_g = (2.0 * g2.x * g1.w) * q_rot(q_wp_g, x_p) - m_g * params.gravity.xyz;
      let f_cap = m_g * g2.y;
      let f_len = length(f_g);
      if (f_len > f_cap) { f_g = f_g * (f_cap / f_len); }
      f_ext = f_ext + f_g;
      // The angular damper is explicit, so about each principal axis its rate c / I_k has to stay below 1 / h. With the
      // mass-scaled coefficient c = c_ang m R^2 that fails for slender bodies (m R^2 / I is about 700 about the long axis
      // of a body thirty times longer than thick): the damper then reverses that spin and multiplies it every step.
      // Such an axis gets I_k / (2 h) instead, which halves its spin per step.
      let c_iso = g2.z * m_g * st.bbox_c_r.w * st.bbox_c_r.w;
      let c_cap = (0.5 * params.inv_dt) * st.eig_mu.xyz;
      var tau_damp = c_iso * vel0.w.xyz;
      if (any(c_cap < vec3<f32>(c_iso))) {
        tau_damp = q_rot(q_wp_g, min(vec3<f32>(c_iso), c_cap) * q_rot_inv(q_wp_g, vel0.w.xyz));
      }
      tau_ext_origin = tau_ext_origin + cross(r_g, f_g) - tau_damp;
    }
  }` : ''}

  let inv_m = pose0.delta.w;
  let mass = st.com_mass.w;
  let w_grav = clamp(vel0.v.w, 0.0, 1.0);
  var pose_p = pose0;
  var vel_p = vel0;

  if (m_modes == 0u) {
    let rc0 = q_rot(pose0.quat, st.com_mass.xyz);
    let v_com0 = vel0.v.xyz + cross(vel0.w.xyz, rc0);
    let tau_com = tau_ext_origin - cross(rc0, f_ext);

    let rot_res = integrate_rigid_free_top(
      pose0.quat,
      vel0.w.xyz,
      st.q_principal,
      st.eig_mu.xyz,
      tau_com,
      h
    );
    let q_pred = rot_res[0];
    let w_pred = rot_res[1].xyz;

    let v_com1 = v_com0 + h * (params.gravity.xyz + f_ext * inv_m);
    let dx_com = h * v_com1;
    let rc1 = q_rot(q_pred, st.com_mass.xyz);
    let d_origin = dx_com + rc0 - rc1;

    pose_p.delta = vec4<f32>(pose0.delta.xyz + d_origin, inv_m);
    pose_p.quat = q_pred;
    vel_p.v = vec4<f32>(v_com1 - cross(w_pred, rc1), w_grav);
    vel_p.w = vec4<f32>(w_pred, 0.0);${c.smallRigid || c.worldHinges ? `
    // Passive contact and hinge reductions need to know if external
    // work was applied to this body on this step, including a grab.
    vel_p.w.w = select(0., 1., any(f_ext != vec3f(0)) || any(tau_ext_origin != vec3f(0)));` : ''}
  } else {
    // At fixed density inertia scales as length^5 and its determinant
    // as length^15. A 10 mm sphere can fall below the map inverse's
    // determinant floor. Use one binary scale for all RK stages when
    // outside the safe range, undoing it after the inverse. At 1e-4
    // there are six orders of determinant headroom above 1e-18.
    let peak_I = max(st.eig_mu.x, max(st.eig_mu.y, st.eig_mu.z));
    let scale_I = select(1.0, ldexp(1.0, clamp(-frexp(peak_I).exp, -126, 126)),
                         peak_I < 1e-4 || peak_I > 1e6);
    let arch_id = deform_arch_p1 - 1u;
    let dk0 = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, pose0.s, vel0.sdot);
    let rc0 = q_rot(pose0.quat, dk0.y_com);
    let ydot_w0 = q_rot(pose0.quat, dk0.ydot_com);
    let v_com0 = vel0.v.xyz + cross(vel0.w.xyz, rc0) + ydot_w0;
${c.freeStretch ? `    let R0 = q_to_mat(pose0.quat);
    let wb0 = transpose(R0)*vel0.w.xyz;
    let L_com0 = R0*(dk0.I_com*wb0 + dk0.h_com);` : `    let wb0 = q_rot_inv(pose0.quat, vel0.w.xyz);
    let L_com0 = q_rot(pose0.quat, dk0.I_com * wb0 + dk0.h_com);`}
    let tau_com = tau_ext_origin - cross(rc0, f_ext);

    var s1 = pose0.s;
    var sd1 = vel0.sdot;
    var prog_cached: BodyProgram;
    if (prog_idx_p1 > 0u) {
      prog_cached = load_program(prog_idx_p1 - 1u);
      if (driven_mask != 0u) {
        let pe1 = eval_body_program(prog_cached, pose0.s, driven_mask, t1);
        s1 = pe1.s;
        sd1 = pe1.sdot;
      }
    }

    var sd_base = sd1;
    var q_cur = pose0.quat;
${c.freeStretch ? `    if (free_stretch(st)) {
      let g = map_mode_info(mode_group, 0u).xyz;
      let l0 = dk0.I_com*wb0 + dk0.h_com + (0.5*h)*(transpose(R0)*tau_com);
      let sv = predict_stretch(st, g, pose0.s.x, vel0.sdot.x, dk0, l0, scale_I);
      q_cur = q_norm(q_mul(pose0.quat, sv.turn));
      s1.x = sv.s;
      sd1.x = sv.v;
      sd_base.x = sv.v;
      // Only the predicted pose carries the inertial displacement
      // into AVBD, which has no binding for the old velocity buffer.
      pose_p.home.w = sv.inertial;
    } else {` : ''}
    let nh0 = eval_neohookean(arch_id, mode_group, m_modes, st.lame_vol.x, st.lame_vol.y, pose0.s, 0u, 1u);
    let mss_eul_vec = eval_deform_mss_diag(arch_id, mode_group, m_modes, mass, pose0.s + h * vel0.sdot);
    let s0_arr = array<f32, 4>(pose0.s.x, pose0.s.y, pose0.s.z, pose0.s.w);
    let sd0_arr = array<f32, 4>(vel0.sdot.x, vel0.sdot.y, vel0.sdot.z, vel0.sdot.w);
    var s1_arr = array<f32, 4>(s1.x, s1.y, s1.z, s1.w);
    var sd_base_arr = array<f32, 4>(sd1.x, sd1.y, sd1.z, sd1.w);
    var sd_eul_arr = array<f32, 4>(sd1.x, sd1.y, sd1.z, sd1.w);
    let fel_arr = array<f32, 4>(nh0.f_el.x, nh0.f_el.y, nh0.f_el.z, nh0.f_el.w);
    let spk_arr = array<f32, 4>(st.sp_k.x, st.sp_k.y, st.sp_k.z, st.sp_k.w);
    let spr_arr = array<f32, 4>(st.sp_rest.x, st.sp_rest.y, st.sp_rest.z, st.sp_rest.w);
    let smin_arr = array<f32, 4>(st.s_min.x, st.s_min.y, st.s_min.z, st.s_min.w);
    let smax_arr = array<f32, 4>(st.s_max.x, st.s_max.y, st.s_max.z, st.s_max.w);
    let mss_diag = array<f32, 4>(dk0.Mss[0][0], dk0.Mss[1][1], dk0.Mss[2][2], dk0.Mss[3][3]);
    let mss_eul_d = array<f32, 4>(mss_eul_vec.x, mss_eul_vec.y, mss_eul_vec.z, mss_eul_vec.w);

    let has_modal_damp = dot(st.sp_d, vec4<f32>(1.0)) > 0.0;
    // With material damping, put the full spring and dashpot impulse
    // in the implicit solve. Predict s+h*sdot and keep the old rate as
    // the base for recovery. Undamped modes use Newmark for rebound.
    let position_weight = select(0.5 - 0.262, 0.0, has_modal_damp);
    let velocity_weight = select(1.0 - 0.512, 0.0, has_modal_damp);
    for (var k = 0u; k < m_modes; k = k + 1u) {
      if ((driven_mask & (1u << k)) == 0u) {
        let m_kk = max(mss_diag[k], 1e-12);
        let f_christ0 = -0.5 * (mss_eul_d[k] - mss_diag[k]) * sd0_arr[k] * params.inv_dt;
        let f_cons0 = fel_arr[k] - spk_arr[k] * (s0_arr[k] - spr_arr[k]) + f_christ0;
        let a0_k = f_cons0 / m_kk;
        s1_arr[k] = clamp(s0_arr[k] + h * sd0_arr[k] + position_weight * h * h * a0_k, smin_arr[k], smax_arr[k]);
        sd_base_arr[k] = sd0_arr[k] + velocity_weight * h * a0_k;
        sd_eul_arr[k] = sd0_arr[k] + h * a0_k;
        // Project the incoming rate as well as the inertial position.
        // A restoring force can move the converged point just inside
        // the stop, where recovery alone would miss the impact and
        // carry the outgoing body's old approach speed for many steps.
        if (s1_arr[k] >= smax_arr[k]) {
          sd_base_arr[k] = min(sd_base_arr[k], 0.0);
          sd_eul_arr[k] = min(sd_eul_arr[k], 0.0);
        }
        if (s1_arr[k] <= smin_arr[k]) {
          sd_base_arr[k] = max(sd_base_arr[k], 0.0);
          sd_eul_arr[k] = max(sd_eul_arr[k], 0.0);
        }${
  c.hasFreeParam
    ? `
        if ((((st.info.w >> 23u) & 0xfu) & (1u << k)) != 0u) {
          // Zero modal mass: there is no inertial prediction. Hold the start-of-step value so the
          // narrowphase builds its rows at s0; springs, couplings and contacts move it in the solve.
          s1_arr[k] = clamp(s0_arr[k], smin_arr[k], smax_arr[k]);
          sd_base_arr[k] = 0.0;
          sd_eul_arr[k] = sd0_arr[k];
        }`
    : ''
}
      }
    }
    s1 = vec4<f32>(s1_arr[0], s1_arr[1], s1_arr[2], s1_arr[3]);
    sd_base = vec4<f32>(sd_base_arr[0], sd_base_arr[1], sd_base_arr[2], sd_base_arr[3]);
    sd1 = vec4<f32>(sd_eul_arr[0], sd_eul_arr[1], sd_eul_arr[2], sd_eul_arr[3]);
${c.freeStretch ? '    }' : ''}

    let dt_sub = 0.25 * h;
    // Test the components before squaring. Even a nonzero angular
    // momentum can square to zero on small bodies.
    let need_rot_rk4 = any(vel0.w.xyz != vec3<f32>(0.0)) || any(tau_com != vec3<f32>(0.0)) ||
      any((abs(dk0.Hs0) + abs(dk0.Hs1) + abs(dk0.Hs2) + abs(dk0.Hs3)) > vec3<f32>(0.0));
    if (need_rot_rk4${c.freeStretch ? ' && !free_stretch(st)' : ''}) {
      var dka = dk0;
      var Ia_inv = sdp_inv3(dka.I_com * scale_I);
      for (var sub = 0u; sub < 4u; sub = sub + 1u) {
        let tau_a = t0 + f32(sub) * dt_sub;
        let tau_m = tau_a + 0.5 * dt_sub;
        let tau_b = tau_a + dt_sub;
        let frac_a = f32(sub) * 0.25;
        let frac_m = frac_a + 0.125;
        let frac_b = frac_a + 0.25;

        var sm = mix(pose0.s, s1, frac_m); var sdm = mix(vel0.sdot, sd1, frac_m);
        var sb = mix(pose0.s, s1, frac_b); var sdb = mix(vel0.sdot, sd1, frac_b);
        if (prog_idx_p1 > 0u && driven_mask != 0u) {
          if (sub == 0u) {
            var sa0 = pose0.s;
            let pa = eval_body_program(prog_cached, sa0, driven_mask, tau_a);
            dka = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, pa.s, pa.sdot);
            Ia_inv = sdp_inv3(dka.I_com * scale_I);
          }
          let pm = eval_body_program(prog_cached, sm, driven_mask, tau_m); sm = pm.s; sdm = pm.sdot;
          let pb = eval_body_program(prog_cached, sb, driven_mask, tau_b); sb = pb.s; sdb = pb.sdot;
        }

        let dkm = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, sm, sdm);
        let dkb = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, sb, sdb);
        let Im_inv = sdp_inv3(dkm.I_com * scale_I);
        let Ib_inv = sdp_inv3(dkb.I_com * scale_I);

        let La = L_com0 + (frac_a * h) * tau_com;
        let Lm = L_com0 + (frac_m * h) * tau_com;
        let Lb = L_com0 + (frac_b * h) * tau_com;

        let w1 = (Ia_inv * scale_I) * (q_rot_inv(q_cur, La) - dka.h_com);
        let k1 = 0.5 * q_mul(q_cur, vec4<f32>(0.0, w1));

        let q2 = q_norm(q_cur + (0.5 * dt_sub) * k1);
        let w2 = (Im_inv * scale_I) * (q_rot_inv(q2, Lm) - dkm.h_com);
        let k2 = 0.5 * q_mul(q2, vec4<f32>(0.0, w2));

        let q3 = q_norm(q_cur + (0.5 * dt_sub) * k2);
        let w3 = (Im_inv * scale_I) * (q_rot_inv(q3, Lm) - dkm.h_com);
        let k3 = 0.5 * q_mul(q3, vec4<f32>(0.0, w3));

        let q4 = q_norm(q_cur + dt_sub * k3);
        let w4 = (Ib_inv * scale_I) * (q_rot_inv(q4, Lb) - dkb.h_com);
        let k4 = 0.5 * q_mul(q4, vec4<f32>(0.0, w4));

        q_cur = q_norm(q_cur + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4));
        dka = dkb;
        Ia_inv = Ib_inv;
      }
    }

    let dk1 = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, s1, sd1);
    let L_com1 = L_com0 + h * tau_com;
    let inv_I1 = sdp_inv3(dk1.I_com * scale_I) * scale_I;
${c.freeStretch ? `    let R1 = q_to_mat(q_cur);
    var w_pred = R1 * (inv_I1 * (transpose(R1)*L_com1 - dk1.h_com));
    if (free_stretch(st)) {
      // One step of iterative refinement limits drift under repeated
      // body/world transforms, especially for thin rotating bodies.
      let estimate = R1 * (dk1.I_com*(transpose(R1)*w_pred) + dk1.h_com);
      w_pred += R1 * (inv_I1 * (transpose(R1)*(L_com1-estimate)));
    }` : `    let wb1 = inv_I1 * (q_rot_inv(q_cur, L_com1) - dk1.h_com);
    let w_pred = q_rot(q_cur, wb1);`}

    let v_com1 = v_com0 + h * (params.gravity.xyz + f_ext * inv_m);
    let dx_com = h * v_com1;
    let rc1 = q_rot(q_cur, dk1.y_com);
    let ydot_w1 = q_rot(q_cur, dk1.ydot_com);
    let d_origin = dx_com + rc0 - rc1;

    pose_p.delta = vec4<f32>(pose0.delta.xyz + d_origin, inv_m);
    pose_p.quat = q_cur;
    pose_p.s = s1;
    vel_p.v = vec4<f32>(v_com1 - cross(w_pred, rc1) - ydot_w1, w_grav);
    vel_p.w = vec4<f32>(w_pred, 0.0);
    vel_p.sdot = sd_base;
  }

${c.multiLaneRigid ? `  // A recently struck body can be pushed back into a pair whose
  // inertial trajectories are separating. Carry a bounded fraction of
  // the previous correction through the spatial culls for one step.
  // This affects only the search, never the free trajectory.
  let feature = st.bbox_h_feat.w;
  let push = min(1.2 * feature, 0.5 * max(0.0, vel0.w.w - 0.25 * feature));
  pose_p.home.w = push;
  pose_p.s = vec4f(0);` : ''}
  poses_pred[bi] = pose_p;
${c.multiLaneRigid ? `  // The rigid solver works in the predicted tangent frame. Set it
  // up while the start and end poses are in registers. Narrowphase
  // consumes poses_pred and the first sweep writes every dynamic pose.
  let g_step = h * h * params.gravity.xyz;
  let d = pose_p.delta.xyz - pose0.delta.xyz;
  let r = q_diff_world(pose_p.quat, pose0.quat);
  let radius = st.bbox_c_r.w;
  let travel = length(d - g_step) + radius * length(r);
  let fall = length(g_step);
  var scale = max(min(fall, 0.02 * radius), 1e-10);
  // On a fine surface the load can shift between ridges at each
  // refresh. Once free fall is below the refinement threshold, a
  // cutoff proportional to h² drops the support guess at ever smaller
  // speeds. Use a velocity scale proportional to sqrt(g R) there.
  // Only the initial iterate changes. The inertial target stays free.
  let half_box = st.bbox_h_feat.xyz;
  if (feature < min(half_box.x, min(half_box.y, half_box.z))) {
    let slow = max(scale, sqrt(0.08 * radius * fall));
    scale = mix(slow, scale, smoothstep(0.012 * feature, 0.024 * feature, fall));
  }
  let supported = w_grav < 0.99 && fall > 1e-10;
  // A resting pressure guess should not cancel an incoming roll.
  // On gravity substeps the previous reaction is already current to
  // a small fraction of a feature. Only cancel nearly static drift.
  let resolved = params.counts1.w > 1u;
  let weight = select(0., 1. - smoothstep(select(1.5, 0.015625, resolved) * scale,
                                          select(3., 0.125, resolved) * scale, travel), supported);
  let dx0 = mix(-(1.0 - w_grav) * g_step, -d, weight);
  let bb = bi * 4u;
  body_step[bb] = vec4f(pose_p.home.xyz, length(r));
  body_step[bb + 1u] = vec4f(pose_p.delta.xyz + q_rot(pose_p.quat, st.com_mass.xyz), length(d));
  // Each endpoint supplies its feature size to all incident rows.
  body_step[bb + 2u] = vec4f(dx0, st.bbox_h_feat.w);
  body_step[bb + 3u] = vec4f(-weight * r, 0);` : `  // Narrowphase reads poses_pred. Write the gravity warm start
  // directly to the separate solver pose while the body is resident.
  // Tree members start at the unconstrained prediction.
  var initial = pose_p;
  if (((st.info.w >> 27u) & 3u) == 0u) {
    let shift = ((1.0 - w_grav)*h*h)*params.gravity.xyz;
    initial.delta = vec4f(pose_p.delta.xyz - shift, pose_p.delta.w);
  }
${c.diagonalContacts && !c.coarseStretch ? `  // With a previous support reaction, seed slow motion near the
  // stationary solution. Fade out by half a free-fall displacement.
  // The inertial target and the entire swept search still use pose_p.
  if (m_modes > 0u && w_grav < 0.999) {
    let r = st.bbox_c_r.w;
    let dx = pose_p.delta.xyz - pose0.delta.xyz - (h*h) * params.gravity.xyz;
    let g = abs(map_mode_info(mode_group, 0u).xyz);
    let strain = max(g.x, max(g.y, g.z)) * abs(pose_p.s.x - pose0.s.x);
    let travel = length(dx) + r * (length(q_diff_world(pose_p.quat, pose0.quat)) + strain);
    let fall = max(1e-20, min(h*h * length(params.gravity.xyz), 0.02 * r));
    let w = 1.0 - smoothstep(0.25 * fall, 0.5 * fall, travel);
    if (w > 0.0) {
      initial.delta = mix(initial.delta, pose0.delta, w);
      let q0 = select(-pose0.quat, pose0.quat, dot(initial.quat, pose0.quat) >= 0.0);
      initial.quat = q_norm(mix(initial.quat, q0, w));
      initial.s = mix(initial.s, pose0.s, w);
    }
  }
` : ''}  poses_curr[bi] = initial;`}
  vels_pred[bi] = vel_p;

  let c0 = sweep_center(pose0);
  let c1 = sweep_center(pose_p);
  let rot_sweep = ${c.multiLaneRigid ? 'rotation_chord_pad(pose0.quat, pose_p.quat, st.bbox_c_r)' : 'length(vel_p.w.xyz) * st.bbox_c_r.w * h'};
  let reach_margin = max(0.02 * st.bbox_h_feat.w, 0.001 * st.bbox_c_r.w) + rot_sweep${c.multiLaneRigid ? ' + push' : ''};
  let ab0 = compute_deformed_world_aabb(c0, pose0.quat, pose0.s, mode_group, m_modes, st.bbox_c_r.xyz, st.bbox_h_feat.xyz, reach_margin);
  let ab1 = compute_deformed_world_aabb(c1, pose_p.quat, pose_p.s, mode_group, m_modes, st.bbox_c_r.xyz, st.bbox_h_feat.xyz, reach_margin);
  store_sweep(bi, pose0.home.xyz, min(ab0[0], ab1[0]), max(ab0[1], ab1[1]));
}

${c.worldHinges ? WGSL_HINGE_GRAVITY : ''}
@compute @workgroup_size(64)
fn recover_velocities(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x) { return; }

  let st = body_props(bi);
  let meta_y = st.info.y;
  let motion_code = (meta_y >> 16u) & 0xffu;
  if (motion_code != 0u) { return; }

  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;
  let driven_mask = (meta_y >> 24u) & 0xffu;
  let mass = st.com_mass.w;

  ${c.worldHinges ? 'var' : 'let'} pose_n = poses_curr[bi];
  let pose_p = poses_pred[bi];
  let vel_0 = vels_curr[bi];
  let vel_p = vels_pred[bi];
  let inv_dt = params.inv_dt;

${c.worldHinges ? `  if (pose_n.s.w > 0.) {
    let j = u32(pose_n.s.w) - 1u;
    pose_n.s = vec4f(0);
    poses_curr[bi].s = vec4f(0);
    if (vel_p.w.w == 0. && gravity_swing(bi, ${c.jointOffsetVec4}u + 10u * j, st, vel_0)) { return; }
  }` : ''}
  let dc = pose_n.delta.xyz - pose_p.delta.xyz;
  // Identical poses require no impulse. An FMA in q * conj(q) can
  // otherwise introduce a spurious spin even in free flight.
  let dtheta = select(q_diff_world(pose_n.quat, pose_p.quat), vec3f(0), all(pose_n.quat == pose_p.quat));
  let ds = pose_n.s - pose_p.s;
  let all_modes_driven = m_modes == 0u || (driven_mask & ((1u << m_modes) - 1u)) == ((1u << m_modes) - 1u);

${c.freeStretch ? '  poses_curr[bi].home.w = 0.0;' : ''}
  if ((all_modes_driven${c.freeStretch ? ' || free_stretch(st)' : ''}) && dot(dc, dc) < 1e-26 && dot(dtheta, dtheta) < 1e-26 && dot(ds, ds) < 1e-26) {
    vels_curr[bi] = vel_p;
    return;
  }

  var wn = vel_p.w.xyz + dtheta * inv_dt;
  let has_modal_damp_r = dot(st.sp_d, vec4<f32>(1.0)) > 0.0;
  let nm_gb = select(0.512 / 0.262, 1.0, has_modal_damp_r);
  var sdn = vel_p.sdot + (nm_gb * inv_dt) * ds;${
  c.hasFreeParam
    ? `
  {
    // Zero-mass coordinates were predicted at their start-of-step value: rate = backward difference
    let ml_r = (st.info.w >> 23u) & 0xfu;
    if ((ml_r & 1u) != 0u) { sdn.x = ds.x * inv_dt; }
    if ((ml_r & 2u) != 0u) { sdn.y = ds.y * inv_dt; }
    if ((ml_r & 4u) != 0u) { sdn.z = ds.z * inv_dt; }
    if ((ml_r & 8u) != 0u) { sdn.w = ds.w * inv_dt; }
  }`
    : ''
}${
  c.hasDeform
    ? `
  if (m_modes > 0u) {
    // A coordinate the solve left on a stop (the solve pins it there; see the active-set pass in wgsl_avbd.js) keeps no
    // rate into the stop: the stop is inelastic. Only the backward-difference rate away from it survives. A rate into
    // the stop carried over to the next step would be pinned again, and through the coordinate's inertial coupling it
    // would push the rigid DOFs every step (07: toy_2 spun off the stack with its eye coordinate held at 0 at -0.8/s).
    let sd_back = (pose_n.s - poses_prev[bi].s) * inv_dt;
    let tol_stop = 1e-3 * clamp(st.s_max - st.s_min, vec4<f32>(1e-3), vec4<f32>(1.0));
    sdn = select(sdn, min(sd_back, vec4<f32>(0.0)), pose_n.s >= st.s_max - tol_stop);
    sdn = select(sdn, max(sd_back, vec4<f32>(0.0)), pose_n.s <= st.s_min + tol_stop);
  }`
    : ''
}

  if ((driven_mask & 1u) != 0u) { sdn.x = vel_p.sdot.x; }
  if ((driven_mask & 2u) != 0u) { sdn.y = vel_p.sdot.y; }
  if ((driven_mask & 4u) != 0u) { sdn.z = vel_p.sdot.z; }
  if ((driven_mask & 8u) != 0u) { sdn.w = vel_p.sdot.w; }

  var vn = vec3<f32>(0.0);
  var w_grav_next = 1.0;
  let g_vec = params.gravity.xyz;
  let g_len2 = dot(g_vec, g_vec);
  if (m_modes == 0u) {
${WGSL_RIGID_RECOVERY}
  } else {
    let arch_id = st.info.z - 1u;
    let pose0 = poses_prev[bi];
    let dk_0 = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, pose0.s, vel_0.sdot);
${c.freeStretch ? `    if (free_stretch(st)) {
      sdn.x = vel_p.sdot.x;
      if (pose_n.s.x != pose_p.s.x) {
        let g = map_mode_info(mode_group, 0u).xyz;
        let w = stretch_weights(st, g);
        let start = stretch_start(st, g, w, pose0.s.x);
        let sm0 = start.x;
        let smp = stretch_mass(w, g, pose_p.s.x);
        let sm1 = stretch_mass(w, g, pose_n.s.x);
        let theta = 0.5 + 0.5*start.y;
        let dp = (sm0+smp)*(pose_p.s.x-pose0.s.x);
        let dn = (sm0+sm1)*(pose_n.s.x-pose0.s.x);
        sdn.x = (smp*vel_p.sdot.x + 0.5*(dn-dp)*inv_dt/theta) / sm1;
        if ((pose_n.s.x >= st.s_max.x && sdn.x > 0.) || (pose_n.s.x <= st.s_min.x && sdn.x < 0.)) {
          sdn.x = 0.0;
        }
      }
    }` : ''}
    let y_com_p = eval_deform_y_com(arch_id, mode_group, m_modes, pose_p.s);
    let dk_n = eval_deform_kinematics(arch_id, mode_group, m_modes, mass, pose_n.s, sdn);
    let rc_prev = q_rot(pose0.quat, dk_0.y_com);
    let rc_p = q_rot(pose_p.quat, y_com_p);
    let rc_n = q_rot(pose_n.quat, dk_n.y_com);
    let ydot_0 = q_rot(pose0.quat, dk_0.ydot_com);
    let ydot_n = q_rot(pose_n.quat, dk_n.ydot_com);
    let v_com_0 = vel_0.v.xyz + cross(vel_0.w.xyz, rc_prev) + ydot_0;
    let v_com_p = ((pose_p.delta.xyz - pose0.delta.xyz) + (rc_p - rc_prev)) * inv_dt;
    let dx_com = dc + (rc_n - rc_p);
    let v_com_n = v_com_p + dx_com * inv_dt;
    if (g_len2 > 1e-12) {
      w_grav_next = clamp(dot((v_com_n - v_com_0) * inv_dt, g_vec) / g_len2, 0.0, 1.0);
    }
    vn = v_com_n - cross(wn, rc_n) - ydot_n;
  }

  vels_curr[bi] = BodyVel(vec4<f32>(vn, w_grav_next), vec4<f32>(wn, 0.0), sdn);
}

@compute @workgroup_size(64)
fn snapshot_poses(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x) { return; }
  poses_pred[bi] = poses_curr[bi];
}

@compute @workgroup_size(64)
fn clamp_post_velocities(wg: Wg, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bi = flat_id(wg, lid);
  if (bi >= params.counts0.x) { return; }

  let st = body_props(bi);
  let meta_y = st.info.y;
  let motion_code = (meta_y >> 16u) & 0xffu;
  if (motion_code != 0u) { return; }

  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;

  let p_before = poses_pred[bi];
  let p_after = poses_curr[bi];
  let dc = p_after.delta.xyz - p_before.delta.xyz;
  let dth = q_diff_world(p_after.quat, p_before.quat);
  if (dot(dc, dc) < 1e-24 && dot(dth, dth) < 1e-24) { return; }

  let vel = vels_curr[bi];
  var y_com = st.com_mass.xyz;
  var ydot_b = vec3<f32>(0.0);
  var ydot_a = vec3<f32>(0.0);
  if (m_modes > 0u) {
    let dk = eval_deform_kinematics(st.info.z - 1u, mode_group, m_modes, st.com_mass.w, p_after.s, vel.sdot);
    y_com = dk.y_com;
    ydot_b = q_rot(p_before.quat, dk.ydot_com);
    ydot_a = q_rot(p_after.quat, dk.ydot_com);
  }
  let rc_b = q_rot(p_before.quat, y_com);
  let rc_a = q_rot(p_after.quat, y_com);
  let dx_com = dc + (rc_a - rc_b);

  var v_com = vel.v.xyz + cross(vel.w.xyz, rc_b) + ydot_b;
  var w_cur = vel.w.xyz;

  let dx_len = length(dx_com);
  if (dx_len > 1e-12) {
    let n_p = dx_com / dx_len;
    let vn = dot(v_com, n_p);
    if (vn < 0.0) {
      v_com = v_com + min(-vn, dx_len * params.inv_dt) * n_p;
    }
  }
  let dth_len = length(dth);
  if (dth_len > 1e-12) {
    let u_p = dth / dth_len;
    let wn = dot(w_cur, u_p);
    if (wn < 0.0) {
      w_cur = w_cur + min(-wn, dth_len * params.inv_dt) * u_p;
    }
  }
  vels_curr[bi] = BodyVel(
    vec4<f32>(v_com - cross(w_cur, rc_a) - ydot_a, 0.0),
    vec4<f32>(w_cur, 0.0),
    vel.sdot
  );
}
`;
}
