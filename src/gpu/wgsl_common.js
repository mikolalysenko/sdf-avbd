// Shared WGSL struct definitions, scalar-first quaternion [w, x, y, z] operations,
// 2D dispatch indexing, deformable basis-moment assembly, and world/pullback SDF evaluation.

// The incremental support solve also needs small rotation differences
// in the primal, dual and velocity recovery kernels. Other uses (e.g.
// bounding motion in the broadphase) can take the shorter path.
export function commonWgsl(accurateIncrement = false, splitOrigins = false) {
  return /* wgsl */ `
// ---------------------------------------------------------------------------
// Quaternion [w, x, y, z] (stored in vec4<f32> as x=w, y=qx, z=qy, w=qz)
// ---------------------------------------------------------------------------

fn q_norm(q: vec4<f32>) -> vec4<f32> {
  let n = length(q);
  if (n < 1e-15) { return vec4<f32>(1.0, 0.0, 0.0, 0.0); }
  return q / n;
}

fn q_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(q.x, -q.y, -q.z, -q.w);
}

fn q_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
    a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
    a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
    a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
  );
}

fn q_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let u = q.yzw;
  let t = 2.0 * cross(u, v);
  return v + q.x * t + cross(u, t);
}

fn q_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let u = -q.yzw;
  let t = 2.0 * cross(u, v);
  return v + q.x * t + cross(u, t);
}

// Column-major 3x3 rotation matrix R(q) such that R * v == q_rot(q, v)
fn q_to_mat(q_in: vec4<f32>) -> mat3x3<f32> {
  let q = q_norm(q_in);
  let w = q.x; let x = q.y; let y = q.z; let z = q.w;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z;
  let wx = w * x; let wy = w * y; let wz = w * z;
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
    vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
  );
}

fn q_from_rotvec(rv: vec3<f32>) -> vec4<f32> {
  let ang = length(rv);
  if (ang < 1e-8) {
    return q_norm(vec4<f32>(1.0, 0.5 * rv));
  }
  let ha = 0.5 * ang;
  return vec4<f32>(cos(ha), rv * (sin(ha) / ang));
}

// Small-angle rotation difference vector delta_theta in world frame such that q_b ~ exp([delta_theta/2]_x) * q_a
fn q_diff_world(q_b: vec4<f32>, q_a: vec4<f32>) -> vec3<f32> {
  var dq = q_mul(q_b, q_conj(q_a));
  if (dq.x < 0.0) { dq = -dq; }
  let s = length(dq.yzw);
${accurateIncrement ? `  if (s < 1e-5) {
    // The vector part of a * conj(a) is zero. For nearly equal
    // rotations subtract a before the products to avoid cancellation
    // and spurious angular rates from fused multiply-add rounding.
    let b = select(q_b, -q_b, dot(q_b, q_a) < 0.0);
    return 2.0 * q_mul(b - q_a, q_conj(q_a)).yzw;
  }` : '  if (s < 1e-7) { return 2.0 * dq.yzw; }'}
  let ang = 2.0 * atan2(s, dq.x);
  return dq.yzw * (ang / s);
}

// ---------------------------------------------------------------------------
// Core GPU Data Structures
// ---------------------------------------------------------------------------

struct SimParams {
  dt: f32,
  inv_dt: f32,
  inv_dt2: f32,
  time: f32,
  gravity: vec4<f32>,      // xyz = gravity, w = step_index as f32
  counts0: vec4<u32>,      // x = num_bodies, y = num_dynamic, z = num_forces, w = num_joints
  counts1: vec4<u32>,      // x = num_couplings, y = step_index, z = max B&B seeds, w = gravity ticks (0 below clearance)
  broadphase0: vec4<f32>,  // x = fine_cell_size, y = inv_fine_cell, z = warm_alpha, w = warm_gamma
  caps0: vec4<u32>,        // x = hash_mask, y = max_pairs, z = max_contacts, w = pair_cache_mask
};

// 64 bytes per body
struct BodyPose {
  home: vec4<f32>,   // xyz = moving local origin, w = landing travel or rigid predictor search pad
  delta: vec4<f32>,  // xyz = c - home, w = inv_mass
  quat: vec4<f32>,   // [qw, qx, qy, qz]
  s: vec4<f32>,      // generalized coords s0..s3
};

// 48 bytes per body
struct BodyVel {
  v: vec4<f32>,      // xyz = world linear velocity
  w: vec4<f32>,      // xyz = world angular velocity, w = last batched rigid correction length
  sdot: vec4<f32>,   // generalized rates sdot0..sdot3
};

// 192 bytes (12 vec4) per body
struct BodyStatic {
  info: vec4<u32>,        // x = shape_id, y = mode_group | (m<<8) | (motion<<16) | (driven<<24), z = deform_arch+1, w = prog_idx+1 | (flags<<16)
  com_mass: vec4<f32>,    // xyz = com_ref, w = mass
  eig_mu: vec4<f32>,      // xyz = eig_inertia (I1, I2, I3), w = mu
  q_principal: vec4<f32>, // [qw, qx, qy, qz] principal inertia frame in body coords
  bbox_c_r: vec4<f32>,    // xyz = bbox_center, w = bounding_radius
  bbox_h_feat: vec4<f32>, // xyz = bbox_half, w = min_feature_thickness
  lame_vol: vec4<f32>,    // x = lame_G, y = lame_lam, z = vol, w = lipschitz
  s_min: vec4<f32>,
  s_max: vec4<f32>,
  sp_k: vec4<f32>,
  sp_d: vec4<f32>,
  sp_rest: vec4<f32>,
};

// Prescribed trajectory program for kinematic bodies & driven coordinates (192 bytes per program entry)
struct BodyProgram {
  pos0: vec4<f32>,        // xyz = initial pos, w = kind (0=none, 1=program, 2=kinematic)
  quat0: vec4<f32>,       // initial quat
  lin_v: vec4<f32>,       // xyz = v / kv, w = omega (for body.program) or osc_omega
  lin_amp: vec4<f32>,     // xyz = amp or osc_axis * osc_amp, w = phase
  ang_axis: vec4<f32>,    // xyz = spin_axis (unit) or kw, w = spin_rate (for program) or |kw| (for kinematic)
  s_base: vec4<f32>,      // base s0..s3
  s_v: vec4<f32>,         // v for s0..s3
  s_amp: vec4<f32>,       // amp for s0..s3
  s_omega: vec4<f32>,     // omega for s0..s3
  s_phase: vec4<f32>,     // phase for s0..s3
};

// External force / torque record (64 bytes)
struct ExternalForce {
  info: vec4<u32>,        // x = body_gpu_idx, y = has_point (0/1), z,w = pad
  point_t0: vec4<f32>,    // xyz = body-local rest point, w = t0
  force_t1: vec4<f32>,    // xyz = world force, w = t1
  torque: vec4<f32>,      // xyz = world torque, w = pad
};

fn body_world_pos(p: BodyPose) -> vec3<f32> {
  return p.home.xyz + p.delta.xyz;
}

${splitOrigins ? `// Keep the rounded high part separate from the residual. Metal fast
// math can otherwise reassociate (a - b) + d into (a + d) - b. A
// clamp to the finite f32 range preserves every finite position.
fn rounded_origin(v: vec3f) -> vec3f {
  const largest = 3.402823466e38f;
  return clamp(v, vec3f(-largest), vec3f(largest));
}

fn pose_in_frame(body: BodyPose, origin: vec3f) -> BodyPose {
  let home = rounded_origin(body.home.xyz - origin);
  return BodyPose(vec4f(home, body.home.w), body.delta, body.quat, body.s);
}
` : ''}
fn home_difference(a: vec3f, b: vec3f) -> vec3f {
  return ${splitOrigins ? 'rounded_origin(a - b)' : 'a - b'};
}

fn body_rel_pos(pa: BodyPose, pb: BodyPose) -> vec3<f32> {
  return home_difference(pa.home.xyz, pb.home.xyz) + (pa.delta.xyz - pb.delta.xyz);
}

// interp_pose uses the normalized chord between same-hemisphere quaternions.
// For any material point |p| <= r, the deviation from the chord between its
// two world endpoints is at most 2 t(1-t) |q1-q0|^2 r. This follows by
// expanding q p conj(q) on the chord and accounting for its normalization.
// Include the distance from the origin to the local bounding-box center.
fn rotation_chord_pad(q0: vec4f, q1: vec4f, bounds: vec4f) -> f32 {
  return max(0.0, 1.0 - abs(dot(q0, q1))) * (bounds.w + length(bounds.xyz));
}

// Contact bit 5 marks a rapidly turning entry plane. The packed rigid
// path consumes it at emission, before repurposing the bit for caching.
const TURNING_PLANE: u32 = 32u;

fn oct_pack_f32(n: vec3<f32>) -> f32 {
  let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-12);
  var p = n.xy * inv_l1;
  if (n.z < 0.0) {
    p = (1.0 - abs(p.yx)) * vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
  }
  let u = clamp(round((p * 0.5 + 0.5) * 1022.0), vec2<f32>(0.0), vec2<f32>(1022.0));
  return 1.0 + u.y * 1024.0 + u.x;
}

fn oct_unpack_f32(code_f: f32) -> vec3<f32> {
  let c = max(round(code_f) - 1.0, 0.0);
  let uy = floor(c / 1024.0);
  let ux = c - uy * 1024.0;
  let p = (vec2<f32>(ux, uy) / 1022.0 - 0.5) * 2.0;
  var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
  if (n.z < 0.0) {
    let ox = (1.0 - abs(n.y)) * select(-1.0, 1.0, n.x >= 0.0);
    let oy = (1.0 - abs(n.x)) * select(-1.0, 1.0, n.y >= 0.0);
    n.x = ox;
    n.y = oy;
  }
  return normalize(n);
}
`;
}

export const WGSL_COMMON = commonWgsl();
export const WGSL_SPLIT_ORIGINS = commonWgsl(false, true);

// Read the unpadded sweep in a common frame. Subtract the two high
// parts before adding the local endpoint, as in pose_in_frame.
export function sweepEndpointWgsl(splitOrigins, bodyCount = 'params.counts0.x') {
  return /* wgsl */ `
fn sweep_endpoint(bi: u32, side: u32, origin: vec3f) -> vec3f {
${splitOrigins ? `  let base = 2u * ${bodyCount} + 3u * bi;
  let d = home_difference(world_aabbs[base].xyz, origin);
  return d + world_aabbs[base + 1u + side].xyz;` :
'  return world_aabbs[2u * bi + side].xyz - origin;'}
}
`;
}

// Every pass evaluating a pair, including the dual contact refresh,
// uses the same translation for both times. Material anchors and the
// lever stored relative to A's home need no conversion between passes.
export function pairPosesWgsl(cfg, numbered = false) {
  const names = numbered ? ['pose_a1', 'pose_b1', 'pose_a0', 'pose_b0'] : ['pose_a', 'pose_b', 'prev_a', 'prev_b'];
  const origin = cfg.splitOrigins ? 'poses_prev[a].home.xyz' : 'vec3f(0)';
  const load = (p) => cfg.splitOrigins ? `pose_in_frame(${p}, pair_origin)` : p;
  return `  let pair_origin = ${origin};
  let ${names[0]} = ${load('poses_curr[a]')};
  let ${names[1]} = ${load('poses_curr[b]')};
  let ${names[2]} = ${load('poses_prev[a]')};
  let ${names[3]} = ${load('poses_prev[b]')};`;
}

// Free shape-parameter row helpers: shared by the constraint solve (rows) and the narrowphase polish (the row's
// start-of-step value that seeds the accepted overlap). Needs the shape and material-map WGSL in the same module.
export const WGSL_FREE_PARAM_HELPERS = /* wgsl */ `

// ---------------------------------------------------------------------------------------------
// Free shape-parameter coordinates (spec 2.2: "-(df0/ds_k)/|grad f_world| enters column 6+k").
// A coordinate the rest-space field f0(X, s, t) depends on moves the surface THROUGH the material,
// so the material anchors of a contact row do not follow it. Rows are built at s_ref (the
// start-of-step value for zero-mass coordinates, which the predictor holds; the predicted value
// otherwise). free_param_row returns the slope-normalised field change at the row's rest witness
// since then (shift, added to the gap) and its derivative for each free parameter (dk, the row's
// Jacobian column), so contact both sees a moving feature and pushes its coordinate back.
// ---------------------------------------------------------------------------------------------
struct FreeParamRow {
  shift: f32,
  dk: vec4<f32>,
};

fn free_param_s_ref(st: BodyStatic, s_pred: vec4<f32>, s_prev: vec4<f32>) -> vec4<f32> {
  let ml = (st.info.w >> 23u) & 0xfu;
  return vec4<f32>(
    select(s_pred.x, s_prev.x, (ml & 1u) != 0u),
    select(s_pred.y, s_prev.y, (ml & 2u) != 0u),
    select(s_pred.z, s_prev.z, (ml & 4u) != 0u),
    select(s_pred.w, s_prev.w, (ml & 8u) != 0u)
  );
}

fn free_param_row(st: BodyStatic, s_now: vec4<f32>, s_ref: vec4<f32>, X: vec3<f32>, t: f32, want_dk: bool) -> FreeParamRow {
  var out = FreeParamRow(0.0, vec4<f32>(0.0));
  let fm = (st.info.w >> 19u) & 0xfu;
  if (fm == 0u) { return out; }
  let vg = eval_shape_grad(st.info.x, X, s_ref, t);
  var g = vg.yzw;
  if (((st.info.y >> 8u) & 0xffu) > 0u) {
    let Finv = sdp_inv3(map_F(st.info.y & 0xffu, X, s_ref));
    g = vec3<f32>(dot(Finv[0], g), dot(Finv[1], g), dot(Finv[2], g));
  }
  let inv_gn = 1.0 / max(length(g), 0.25);
  let f_now = eval_shape(st.info.x, X, s_now, t);
  out.shift = (f_now - vg.x) * inv_gn;
  if (want_dk) {
    let lo = array<f32, 4>(st.s_min.x, st.s_min.y, st.s_min.z, st.s_min.w);
    let hi = array<f32, 4>(st.s_max.x, st.s_max.y, st.s_max.z, st.s_max.w);
    var sp = array<f32, 4>(s_now.x, s_now.y, s_now.z, s_now.w);
    var dk = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
      if ((fm & (1u << k)) != 0u) {
        let range = hi[k] - lo[k];
        let e = 2e-3 * select(1.0, range, range > 0.0 && range < 1e20);
        let keep = sp[k];
        sp[k] = keep + e;
        dk[k] = (eval_shape(st.info.x, X, vec4<f32>(sp[0], sp[1], sp[2], sp[3]), t) - f_now) * inv_gn / e;
        sp[k] = keep;
      }
    }
    out.dk = vec4<f32>(dk[0], dk[1], dk[2], dk[3]);
  }
  return out;
}
`;

// The island and elastic graphs both finish all their unions before
// looking up representatives. Parents only decrease, so the minimum
// body ID is the root regardless of invocation order or path length.
export function unionFindWgsl(parent) {
  return /* wgsl */ `fn find(x0: u32) -> u32 {
  var x = x0;
  while (x > 0u) {
    let p = atomicLoad(&${parent('x')});
    if (p == x || p == 0u) { return p; }
    let gp = atomicLoad(&${parent('p')});
    if (gp == p) { return p; }
    atomicMin(&${parent('x')}, gp);
    x = gp;
  }
  return x;
}

fn unite(a: u32, b: u32) {
  var x = a;
  var y = b;
  loop {
    let px = atomicLoad(&${parent('x')});
    let py = atomicLoad(&${parent('y')});
    if (px == py) { return; }
    // Splice the side with the higher parent into the other path.
    // Follow the actual displaced link, including a concurrent hook.
    // Both remaining endpoints are strictly below max(x,y).
    let hi = select(y, x, px > py);
    let lo = min(px, py);
    let old = atomicMin(&${parent('hi')}, lo);
    if (old == hi || old == lo) { return; }
    x = old;
    y = lo;
  }
}`;
}
