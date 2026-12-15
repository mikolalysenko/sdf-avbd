// The Schur complement of a path of ball joints has a block tridiagonal
// form. Eliminate every other row in parallel, then back-substitute in
// reverse order. The number of active rows halves at each level, so the
// work is linear and only the number of barriers grows with log(length).
export function buildBallChainWgsl({ treeHeaderOffsetVec4, treeNodeOffsetVec4, jointDualAbsU32, maxTreeNodes, lanes = 1 }) {
  return /* wgsl */ `
const TL: u32 = 64u;
const CHAIN_HEADERS: u32 = ${treeHeaderOffsetVec4}u;
const CHAIN_NODES: u32 = ${treeNodeOffsetVec4}u;
const CHAIN_DUAL: u32 = ${jointDualAbsU32}u;
const I3_CHAIN = mat3x3<f32>(vec3<f32>(1, 0, 0), vec3<f32>(0, 1, 0), vec3<f32>(0, 0, 1));

struct ChainLink {
  diag: mat3x3<f32>,
  lower: mat3x3<f32>,
  upper: mat3x3<f32>,
  rhs: vec3<f32>,
  inv_I: mat3x3<f32>,
  arm_inv_m: vec4<f32>,
}
var<workgroup> links: array<ChainLink, ${maxTreeNodes}>;

fn chain_cross(r: vec3<f32>) -> mat3x3<f32> {
  return mat3x3<f32>(vec3<f32>(0, r.z, -r.y), vec3<f32>(-r.z, 0, r.x), vec3<f32>(r.y, -r.x, 0));
}

fn chain_lambda(j: u32, sign_c: f32) -> vec3<f32> {
  let b = CHAIN_DUAL + 16u * j;
  return sign_c * bitcast<vec3<f32>>(vec3<u32>(solver_ws[b], solver_ws[b + 1u], solver_ws[b + 2u]));
}

fn chain_solve(L: mat3x3<f32>, x: vec3<f32>) -> vec3<f32> {
  return chol3_backward(L, chol3_forward(L, x));
}

fn chain_solve3(L: mat3x3<f32>, M: mat3x3<f32>) -> mat3x3<f32> {
  return mat3x3<f32>(chain_solve(L, M[0]), chain_solve(L, M[1]), chain_solve(L, M[2]));
}

fn tree_solve(tree_id: u32, k: u32, is_post: bool) {
  let hdr = bitcast<vec4<u32>>(scene_tables[CHAIN_HEADERS + tree_id]);
  let start = CHAIN_NODES + hdr.x;
  let n = hdr.y;
  let node = bitcast<vec4<u32>>(scene_tables[start + min(k, n - 1u)]);
  let bi = node.x;
  let j = node.z;
  let sign_c = select(-1.0, 1.0, node.w != 0u);
  let active_row = k < n && j != 0xffffffffu;
  let dt2 = params.dt * params.dt;
  var rc = vec3<f32>(0.0);
  var rp = vec3<f32>(0.0);
  var tip = vec3<f32>(0.0);
  var lambda = vec3<f32>(0.0);
  var gap = vec3<f32>(0.0);
  if (k < n) {
    let st = body_props(bi);
    let p = poses_curr[bi];
    var tension = 0.0;
    if (active_row) {
      let base = JOINT_OFF_V4 + j * 10u;
      let ends = bitcast<vec4<i32>>(scene_tables[base]);
      let child = select(1u, 2u, node.w != 0u);
      let xc = scene_tables[base + child].xyz;
      let xp = scene_tables[base + 3u - child].xyz;
      let parent = select(ends.y, ends.x, node.w != 0u);
      rc = q_rot(p.quat, xc - st.com_mass.xyz);
      if (parent >= 0) {
        let pp = poses_curr[u32(parent)];
        rp = q_rot(pp.quat, xp - body_props(u32(parent)).com_mass.xyz);
        gap = body_rel_pos(p, pp) + (q_rot(p.quat, xc) - q_rot(pp.quat, xp));
      } else {
        gap = (p.home.xyz - xp) + (p.delta.xyz + q_rot(p.quat, xc));
      }
      lambda = chain_lambda(j, sign_c);
      tension = max(0.0, -dot(rc, lambda));
    }
    if (k + 1u < n) {
      let next = bitcast<vec4<u32>>(scene_tables[start + k + 1u]);
      let parent = select(2u, 1u, next.w != 0u);
      let anchor = scene_tables[JOINT_OFF_V4 + 10u * next.z + parent].xyz;
      tip = q_rot(p.quat, anchor - st.com_mass.xyz);
      tension += max(0.0, dot(tip, chain_lambda(next.z, select(-1.0, 1.0, next.w != 0u))));
    }
    let R = q_to_mat(q_mul(p.quat, st.q_principal));
    let inv_I = 1.0 / max(st.eig_mu.xyz + dt2 * tension, vec3<f32>(1e-30));
    links[k].inv_I = mat3x3<f32>(R[0] * inv_I.x, R[1] * inv_I.y, R[2] * inv_I.z) * transpose(R);
    links[k].arm_inv_m = vec4<f32>(rc, p.delta.w);
    links[k].rhs = gap;
  }
  storageBarrier();
  workgroupBarrier();

  // J = [I, -[r]x] at the child, with opposite sign at the parent.
  // Solve (J M^-1 J^T) y = C in displacement units, avoiding h^-2
  // in the factorization. A free root contributes mass but has no row.
  if (k < n) {
    var diag = I3_CHAIN;
    var lower = mat3x3<f32>();
    if (active_row) {
      let im = links[k].arm_inv_m.w;
      let arm = chain_cross(rc);
      diag = im * I3_CHAIN + arm * links[k].inv_I * transpose(arm);
      if (k > 0u) {
        let prev = links[k - 1u].arm_inv_m;
        let parent = chain_cross(rp);
        let coupling = parent * links[k - 1u].inv_I;
        diag += prev.w * I3_CHAIN + coupling * transpose(parent);
        if (k > 1u || bitcast<u32>(scene_tables[start].z) != 0xffffffffu) {
          lower = -1.0 * (prev.w * I3_CHAIN + coupling * transpose(chain_cross(prev.xyz)));
        }
      }
    }
    // A very heavy terminal mass can contribute less than one ulp
    // of its neighbour's response. Include both endpoints in the
    // pivot scale or elimination can round a positive mode to zero.
    let scale = max(diag[0][0], max(diag[1][1], diag[2][2]));
    links[k].diag = diag + (5e-7 * scale) * I3_CHAIN;
    links[k].lower = lower;
  }
  workgroupBarrier();
  if (k < n) {
    var upper = mat3x3<f32>();
    if (k + 1u < n) { upper = transpose(links[k + 1u].lower); }
    links[k].upper = upper;
  }
  workgroupBarrier();

  var stride = 1u;
  while (stride < n) {
    let mask = 2u * stride - 1u;
    if (k < n && (k & mask) == stride) {
      let L = chol3_factor(links[k].diag);
      links[k].lower = chain_solve3(L, links[k].lower);
      links[k].upper = chain_solve3(L, links[k].upper);
      links[k].rhs = chain_solve(L, links[k].rhs);
    }
    workgroupBarrier();
    if (k < n && (k & mask) == 0u) {
      var d = links[k].diag;
      var b = links[k].rhs;
      if (k >= stride) {
        let l = links[k].lower;
        d -= l * links[k - stride].upper;
        b -= l * links[k - stride].rhs;
        links[k].lower = -1.0 * l * links[k - stride].lower;
      }
      if (k + stride < n) {
        let u = links[k].upper;
        d -= u * links[k + stride].lower;
        b -= u * links[k + stride].rhs;
        links[k].upper = -1.0 * u * links[k + stride].upper;
      }
      links[k].diag = d;
      links[k].rhs = b;
    }
    workgroupBarrier();
    stride *= 2u;
  }
  if (k == 0u) { links[0].rhs = chain_solve(chol3_factor(links[0].diag), links[0].rhs); }
  workgroupBarrier();
  while (stride > 1u) {
    stride >>= 1u;
    if (k < n && (k & (2u * stride - 1u)) == stride) {
      var b = links[k].rhs - links[k].lower * links[k - stride].rhs;
      if (k + stride < n) { b -= links[k].upper * links[k + stride].rhs; }
      links[k].rhs = b;
    }
    workgroupBarrier();
  }

  if (k < n) {
    let yc = links[k].rhs;
    var yt = vec3<f32>(0.0);
    if (k + 1u < n) { yt = links[k + 1u].rhs; }
    if (active_row && !is_post) {
      let force = sign_c * (lambda + params.inv_dt2 * yc);
      let base = CHAIN_DUAL + j * 16u;
      solver_ws[base] = bitcast<u32>(force.x);
      solver_ws[base + 1u] = bitcast<u32>(force.y);
      solver_ws[base + 2u] = bitcast<u32>(force.z);
    }
    var dx = links[k].arm_inv_m.w * (yt - yc);
    let limit = 0.5 * body_props(bi).bbox_c_r.w;
    if (length(dx) > limit) { dx *= limit / length(dx); }
    var dtheta = links[k].inv_I * (cross(tip, yt) - cross(rc, yc));
    let angle = length(dtheta);
    if (angle > 0.45) { dtheta *= 0.45 / angle; }
    var p = poses_curr[bi];
    let com = body_props(bi).com_mass.xyz;
    let dq = q_from_rotvec(dtheta);
    let q = q_norm(q_mul(dq, p.quat));
    let delta = (p.delta.xyz + dx) + (q_rot(p.quat, com) - q_rot(q, com));
    p.delta = vec4<f32>(delta, p.delta.w);
    p.quat = q;
    poses_curr[bi] = p;
    // Residual of the actual finite rotation, using the space of the
    // spent lower block. Keep parent and child increments local.
    let base_step = dx + (q_rot(dq, rc) - rc);
    let tip_step = dx + (q_rot(dq, tip) - tip);
    links[k].lower[0] = select(vec3<f32>(0.0), gap + base_step, active_row);
    links[k].lower[1] = tip_step;
  }
  workgroupBarrier();
  // Propagate the remaining mismatch to the whole distal subchain.
  // Do this before velocity recovery too, or a heavy tip can continue
  // to accelerate through a constraint corrected only in the post pass.
  // Remove the mean correction of a free path to preserve the COM.
${lanes > 1 && maxTreeNodes <= 2 * lanes ? `  // Each lane handles two adjacent links so the scan, including its
  // last partial pair, always fits in a single ordered subgroup.
  let i = 2u * k;
  if (i < n) {
    var a = -links[i].lower[0];
    if (i > 0u) { a += links[i - 1u].lower[1]; }
    var b = vec3f(0);
    if (i + 1u < n) { b = links[i].lower[1] - links[i + 1u].lower[0]; }
    let s = subgroupExclusiveAdd(a + b) + a;
    links[i].rhs = s;
    if (i + 1u < n) { links[i + 1u].rhs = s + b; }
    if (bitcast<u32>(scene_tables[start].z) == 0xffffffffu) {
      var m = vec4f(s, 1) / links[i].arm_inv_m.w;
      if (i + 1u < n) { m += vec4f(s + b, 1) / links[i + 1u].arm_inv_m.w; }
      let total = subgroupAdd(m);
      if (i == 0u) { links[0].lower[2] = total.xyz / total.w; }
    } else if (i == 0u) { links[0].lower[2] = vec3f(0); }
  }` : `  if (k == 0u) {
    var sum = vec3<f32>(0.0);
    var total = vec4<f32>(0.0);
    var parent_step = vec3<f32>(0.0);
    for (var i = 0u; i < n; i++) {
      sum += parent_step - links[i].lower[0];
      links[i].rhs = sum;
      total += vec4<f32>(sum, 1.0) / links[i].arm_inv_m.w;
      parent_step = links[i].lower[1];
    }
    links[0].lower[2] = select(total.xyz / total.w, vec3<f32>(0.0), active_row);
  }`}
  workgroupBarrier();
  if (k < n) {
    let d = poses_curr[bi].delta;
    poses_curr[bi].delta = vec4<f32>(d.xyz + (links[k].rhs - links[0].lower[2]), d.w);
  }
  workgroupBarrier();
}
`;
}
