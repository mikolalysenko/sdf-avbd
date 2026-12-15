// A stack can transmit the impulse of a heavy, moving load all the way
// to the floor in one step. Try sticking at the internal patches and
// let the whole component rock about the loaded vertices of its base.
// The proposal is private to the workgroup until every layer has
// checked the necessary reaction. Rejection leaves all AVBD rows live.
export const WGSL_ROCKING = /* wgsl */ `
var<workgroup> base_motion: array<vec4f, 64>;
var<workgroup> reaction: array<vec3f, 64>;
var<workgroup> couple: array<vec3f, 64>;
var<workgroup> multilayer: atomic<u32>;
var<workgroup> interior_layer: atomic<u32>;

fn rock_inertia(i: u32) -> mat3x3f {
  let st = body_props(i);
  let rot = q_to_mat(q_mul(poses_prev[i].quat, st.q_principal));
  return mat3x3f(st.eig_mu.x * rot[0], st.eig_mu.y * rot[1], st.eig_mu.z * rot[2]) * transpose(rot);
}

fn rock_offset(i: u32, base: u32) -> vec3f {
  let p = poses_prev[i];
  let b = poses_prev[base];
  return body_rel_pos(p, b) + (q_rot(p.quat, body_props(i).com_mass.xyz) - q_rot(b.quat, body_props(base).com_mass.xyz));
}

fn rock_drive(i: u32) -> vec3f {
  let p = poses_prev[i];
  let d = poses_pred[i];
  let cm = body_props(i).com_mass.xyz;
  return (d.delta.xyz - p.delta.xyz) + (q_rot(d.quat, cm) - q_rot(p.quat, cm));
}

fn rock_arm(i: u32, ci: u32) -> vec3f {
  let key = bitcast<vec4u>(contacts_hot[5u * ci]);
  let x = contacts_cold[4u * ci + u32(key.y == i)].xyz;
  return q_rot(poses_prev[i].quat, x - body_props(i).com_mass.xyz);
}

fn rock_basis(n: vec3f) -> mat3x2f {
  let x = normalize(cross(n, select(vec3f(1,0,0), vec3f(0,0,1), abs(n.x) > 0.85)));
  return transpose(mat2x3f(x, cross(n, x)));
}

fn supported_by(j: u32, i: u32) -> bool {
  return (ancestors[j][i >> 5u] & (1u << (i & 31u))) != 0u;
}

fn det2(a: vec2f, b: vec2f) -> f32 {
  return a.x * b.y - a.y * b.x;
}

// q = (two slopes, vertical travel at the origin). The origin is the
// projection of the base COM on the support plane. No tangential slip
// there. Each root witness imposes q.z - dot(q.xy, arm) + gap >= 0.
// Accumulate the full mass metric, including every body's spin inertia.
fn base_projection(i: u32, n: u32, mask: u32, basis: mat3x2f, up: vec3f, radius: f32) -> vec4f {
  let start = sm_off(i);
  var points: array<vec3f, 8>;
  var count = 0u;
  var closest = 1e30;
  var depth = 0.0;
  let tol = 2e-7 * radius;
  for (var bits = mask; bits != 0u; bits &= bits - 1u) {
    let ci = support_row(start, bits);
    let h = 5u * ci;
    let arm = rock_arm(i, ci);
    let gap = support_gap(ci, bitcast<vec4u>(contacts_hot[h]), contacts_hot[h + 2u].xyz);
    if (gap < closest) { depth = -dot(arm, up); closest = gap; }
    points[count] = vec3f(basis * arm, select(gap, 0.0, abs(gap) < tol));
    count++;
  }

  let axis = transpose(basis);
  let B = mat3x3f(axis[1], -axis[0], vec3f(0));
  let gravity = params.gravity.xyz * (params.dt * params.dt);
  var energy = 0.0;
  var height = 0.0;
  var H = mat3x3f();
  var P = vec3f(0);
  for (var j = 0u; j < n; j++) {
    if (j != i && !supported_by(j, i)) { continue; }
    let offset = rock_offset(j, i) + depth * up;
    let xy = basis * offset;
    let z = dot(up, offset);
    let G = mat3x3f(z * axis[0] - xy.x * up, z * axis[1] - xy.y * up, up);
    let m = body_props(j).com_mass.w;
    let I = rock_inertia(j);
    let drive = rock_drive(j);
    let spin = q_diff_world(poses_pred[j].quat, poses_prev[j].quat);
    let shift = drive - gravity;
    energy += m * dot(shift, shift) + dot(spin, I * spin);
    height += z * m;
    H += m * transpose(G) * G + transpose(B) * I * B;
    P += m * transpose(G) * drive + transpose(B) * I * spin;
  }

  // In three dimensions at most three independent active rows are
  // necessary. Eliminate the first contact, then constrain the two
  // slopes to an edge or to a face if the point solution is infeasible.
  let eps = H[2].z * tol * 0.01;
  for (var j = 0u; j < count; j++) {
    let a = points[j].xy;
    let g = max(points[j].z, 0.0);
    let W = mat2x3f(vec3f(1,0,a.x), vec3f(0,1,a.y));
    let K = transpose(W) * H * W;
    let rhs = transpose(W) * (P + g * H[2]);
    let det = det2(K[0], K[1]);
    if (det <= 0.0) { continue; }
    let free = vec2f(det2(rhs, K[1]), det2(K[0], rhs)) / det;
    for (var k = j; k < count; k++) {
      let b = points[k].xy - a;
      let sb = max(points[k].z, 0.0) - g;
      var slope = free;
      if (k > j) {
        if (dot(b, b) < 1e-12 * radius * radius) { continue; }
        let v = vec2f(-b.y, b.x);
        let x = b * sb / dot(b, b);
        slope = x + v * (dot(v, rhs - K * x) / dot(v, K * v));
      }
      let end = select(k + 1u, count, k > j);
      for (var l = k; l < end; l++) {
        let c = points[l].xy - a;
        let area = det2(b, c);
        if (l > k) {
          if (abs(area) < 1e-7 * radius * radius) { continue; }
          let sc = max(points[l].z, 0.0) - g;
          slope = vec2f(c.y * sb - b.y * sc, b.x * sc - c.x * sb) / area;
        }
        let q = vec3f(slope, dot(a, slope) - g);
        let residual = H * q - P;
        if (residual.z < eps) { continue; }
        let moment = -residual.xy - residual.z * a;
        var fb = 0.0;
        var fc = 0.0;
        if (l > k) {
          fb = det2(moment, c) / area;
          fc = det2(b, moment) / area;
        } else if (k > j) {
          fb = dot(moment, b) / dot(b, b);
        }
        if (min(fb, fc) < -eps || fb + fc > residual.z + eps) { continue; }
        var feasible = true;
        var push = 0.0;
        for (var w = 0u; w < count; w++) {
          let approach = dot(slope, points[w].xy) - q.z;
          if (approach > max(0.0, points[w].z) + tol * 0.1) { feasible = false; break; }
          push = max(push, approach - points[w].z);
        }
        if (!feasible) { continue; }

        // A refreshed rim can be deeper than the old contact. Correct
        // existing overlap without adding a launch velocity. Limit its
        // rise in potential energy to the loss in the inelastic step.
        // All energies are in units of twice energy times dt squared.
        let lift = 2.0 * length(gravity) * (dot(H[2], q) - 0.5 * height * dot(slope, slope));
        let available = max(0.0, energy - dot(q, H * q) - lift);
        let cost = 2.0 * length(gravity) * H[2].z;
        clearance[i] = min(push, available / max(cost, 1e-30));
        return vec4f(q, depth);
      }
    }
  }
  return vec4f(0,0,0,-1e30);
}

fn rock_support(i: u32) {
  let n = params.counts0.x;
  // At least one dynamic body must have both a ground contact and
  // three or more contacts supporting another body.
  if (i < n && !closed_support[i] && poses_prev[i].delta.w > 0.0 && sm_deg(i) >= 4u) {
    atomicStore(&multilayer, 1u);
  }
  if (workgroupUniformLoad(&multilayer) == 0u) { return; }

  // Reuse the normal solver's path scratch. Require each internal
  // interface to be in contact across a patch. The fixed base alone
  // can lift on one side. Gaps refer to the start of the step.
  let up = -normalize(params.gravity.xyz);
  let basis = rock_basis(up);
  let bi = min(i, n - 1u);
  let p = poses_prev[bi];
  let st = body_props(bi);
  let radius = st.bbox_c_r.w;
  let start = sm_off(bi);
  let degree = sm_deg(bi);
  var mask = 0u;
  var parent = FREE_END;
  var normal = vec3f(0);
  var lo = 1e30;
  var hi = -1e30;
  if (i >= n || p.delta.w == 0.0) {
    parent = FIXED_END;
  } else if (!closed_support[bi] && degree <= 32u && degree > 0u &&
             start + degree <= MAX_ADJ_ITEMS && length(rock_drive(bi)) < 0.025 * radius) {
    for (var j = 0u; j < degree; j++) {
      let item = solver_ws[CSR_BASE_U32 + start + j];
      let ci = item & 0x1fffffffu;
      let key = bitcast<vec4u>(contacts_hot[5u * ci]);
      let is_b = key.y == bi;
      let other = select(key.y, key.x, is_b);
      let raw = contacts_hot[5u * ci + 2u].xyz;
      let dir = select(raw, -raw, is_b);
      if (dot(dir, up) < 0.0) { continue; }
      if ((key.w & (1u | 8u | TURNING_PLANE)) != 0u || dot(dir, up) < 0.99 ||
          (parent != FREE_END && other != parent)) {
        mask = 0u;
        break;
      }
      let gap = support_gap(ci, key, raw);
      lo = min(lo, gap);
      hi = max(hi, gap);
      parent = other;
      mask |= 1u << j;
      normal += dir;
    }
    let tol = 5e-4 * radius;
    // The base can close a gap in its constrained step. An interior
    // face has no relative motion in this projection, so it must
    // already be in contact. Yield landings to the normal solve.
    if (mask == 0u || countOneBits(mask) > 8u || abs(lo) > tol ||
        (poses_prev[parent].delta.w != 0.0 && (lo > 3e-6 * radius || hi > tol || countOneBits(mask) < 3u))) {
      parent = FREE_END;
    }
  }
  below[i] = parent;
  support_count[i] = select(0u, countOneBits(mask), parent < n);
  atomicStore(&infeasible[i], 0u);
  workgroupBarrier();

  var path = vec2u(0);
  var root = bi;
  var next = parent;
  for (var k = 0u; k < n && next < n; k++) {
    let other = next;
    next = below[other];
    if (next == FIXED_END) { break; }
    root = other;
    path[root >> 5u] |= 1u << (root & 31u);
  }
  let grounded = parent < n && next == FIXED_END;
  ancestors[i] = select(vec2u(0), path, grounded);
  // A high degree can also come from several rows on one flat face.
  // Only solve for rocking if some grounded path has a moving parent.
  if (grounded && root != i) { atomicStore(&interior_layer, 1u); }
  if (workgroupUniformLoad(&interior_layer) == 0u) { return; }
  if (grounded) {
    var covered = support_count[i];
    for (var j = 0u; j < n; j++) {
      if (below[j] == i) { covered += support_count[j]; }
    }
    if (covered != degree || (root == i && covered == support_count[i])) {
      atomicOr(&infeasible[root], 1u);
    } else if (root == i) {
      let q = base_projection(i, n, mask, basis, up, radius);
      if (q.w < -1e25 || length(q.xy) > 0.01 || abs(q.z) > 0.005 * radius) {
        atomicOr(&infeasible[root], 1u);
      } else {
        base_motion[i] = q;
      }
    }
  }
  workgroupBarrier();
  let q = base_motion[root];
  let axis = transpose(basis);
  let spin = q.x * axis[1] - q.y * axis[0];
  let offset = rock_offset(bi, root) + q.w * up;
  if (grounded) {
    let step = up * q.z + cross(spin, offset);
    reaction[i] = st.com_mass.w * (step - rock_drive(i));
    couple[i] = rock_inertia(i) * (spin - q_diff_world(poses_pred[i].quat, p.quat));
  }
  workgroupBarrier();

  // Sum the required forces and torques of each subtree about this
  // center of mass. The normal must be compressive, the shear must fit
  // the friction disk, and the center of pressure must be supported.
  if (grounded) {
    var F = reaction[i];
    var T = couple[i];
    for (var j = 0u; j < n; j++) {
      if (!supported_by(j, i)) { continue; }
      F += reaction[j];
      T += couple[j] + cross(rock_offset(j, i), reaction[j]);
    }
    let dir = select(normalize(normal), up, i == root);
    let load = dot(dir, F);
    let ci = support_row(start, mask);
    let mu = contacts_hot[5u * ci + 2u].w;
    let z = select(dot(rock_arm(i, ci), dir), -q.w, i == root);
    let center = (cross(dir, T) + z * F) / max(load, 1e-30);
    let twist = dot(dir, T - cross(center, F));
    if (load <= 0.0 || length(F - load * dir) > mu * load * (1.0 + 1e-5) ||
        abs(twist) > 0.01 * radius * load * mu) {
      atomicOr(&infeasible[root], 1u);
    } else if (i != root) {
      let plane = rock_basis(dir) * (1.0 / radius);
      let com = p.delta.xyz + q_rot(p.quat, st.com_mass.xyz);
      let pressure = support_pressure(start, mask, p.home.xyz, com, plane, plane * center);
      if (pressure.mask == 0u) { atomicOr(&infeasible[root], 1u); }
    }
  }
  workgroupBarrier();
  storageBarrier();
  if (!grounded || atomicLoad(&infeasible[root]) != 0u) { return; }

  // Apply the same rigid transform to the whole tree. Evaluate R*x-x
  // directly to keep small increments on long moment arms. The extra
  // lift is excluded from velocity recovery, as on a vertical landing.
  closed_support[i] = true;
  let rot = q_from_rotvec(spin);
  let lever = offset - q_rot(p.quat, st.com_mass.xyz);
  let turn = cross(2.0 * rot.yzw, cross(rot.yzw, lever) + rot.x * lever);
  poses_curr[i] = p;
  poses_curr[i].home.w = -clearance[root];
  poses_curr[i].delta = vec4f(p.delta.xyz + up * (q.z + clearance[root]) + turn, p.delta.w);
  poses_curr[i].quat = q_norm(q_mul(rot, p.quat));
  for (var bits = mask; bits != 0u; bits &= bits - 1u) {
    let h = 5u * support_row(start, bits);
    let key = bitcast<vec4u>(contacts_hot[h]);
    contacts_hot[h] = bitcast<vec4f>(vec4u(key.xyz, key.w | CLOSED_SUPPORT));
    contacts_hot[h + 4u] = vec4f(0, 0, 0, contacts_hot[h + 4u].w);
  }
}
`;
