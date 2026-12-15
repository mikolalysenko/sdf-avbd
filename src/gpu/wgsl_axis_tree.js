// Rigid trees of welds, hinges and sliders. Each edge has at most one
// free coordinate. Minimize the AVBD quadratic in those coordinates,
// folding siblings in parallel, with one barrier per level each way.
export const AXIS_WORDS = 33;
const block = /* wgsl */ `
struct AxisBlock {
  A: mat3x3f,
  B: mat3x3f,
  D: mat3x3f,
  x: vec3f,
  t: vec3f,
}
`;

// The primal sweep and tree solve share the *whole* Newton block, so
// tire contact stiffness, for instance, is felt at the suspension. Both
// the single-workgroup and separate dispatches use the same layout.
export function axisBlocksWgsl({ treeScratchAbsU32 }) {
  const fields = ['A[0]', 'A[1]', 'A[2]', 'B[0]', 'B[1]', 'B[2]', 'D[0]', 'D[1]', 'D[2]', 'x', 't'];
  const base = `${treeScratchAbsU32}u + ${AXIS_WORDS}u * bi`;
  const slot = i => `solver_ws[o + ${i}u]`;
  return /* wgsl */ `${block}
fn axis_store(bi: u32, h: AxisBlock) {
  let o = ${base};
  ${fields.flatMap((field,i) => [0,1,2].map(k =>
    `${slot(3*i+k)} = bitcast<u32>(h.${field}[${k}]);`)).join('\n  ')}
}

fn axis_load(bi: u32) -> AxisBlock {
  let o = ${base};
  var h: AxisBlock;
  ${fields.map((field,i) =>
    `h.${field} = bitcast<vec3f>(vec3u(${[0,1,2].map(k => slot(3*i+k)).join(', ')}));`).join('\n  ')}
  return h;
}
`;
}

export function buildAxisTreeWgsl(cfg) {
  const { treeHeaderOffsetVec4, treeNodeOffsetVec4, maxTreeNodes, maxDepth, tl } = cfg;
  return /* wgsl */ `
const TL = ${Math.max(tl, maxTreeNodes)}u;
const AXIS_HEADERS = ${treeHeaderOffsetVec4}u;
const AXIS_NODES = ${treeNodeOffsetVec4}u;
const AXIS_LEVELS = ${1 + maxDepth}u;
const AXIS_I = mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1));

${axisBlocksWgsl(cfg)}
var<workgroup> axis_fold: array<AxisBlock, ${maxTreeNodes}>;

struct AxisFrame {
  quat: vec4f,
  home: vec3f,
  offset: vec3f,
  arm: vec3f,
}
fn axis_frame(i: i32, p: vec3f) -> AxisFrame {
  if (i < 0) { return AxisFrame(vec4f(1,0,0,0), vec3f(0), p, vec3f(0)); }
  let pose = poses_curr[u32(i)];
  let st = body_props(u32(i));
  let y = map_phi(st.info.y & 0xffu, p, pose.s);
  return AxisFrame(pose.quat, pose.home.xyz, pose.delta.xyz + q_rot(pose.quat, y),
                   q_rot(pose.quat, y - st.com_mass.xyz));
}

fn tree_solve(tree_id: u32, t: u32, is_post: bool) {
  let hdr = bitcast<vec4u>(scene_tables[AXIS_HEADERS + tree_id]);
  let node = bitcast<vec4u>(scene_tables[AXIS_NODES + hdr.x + min(t, hdr.y - 1u)]);
  let depth = (node.w >> 8u) & 255u;
  let first = (node.w >> 16u) & 255u;
  let end = node.w >> 24u;
  let child_b = (node.w & 1u) != 0u;
  let sign_c = select(-1.0, 1.0, child_b);
  let free = node.z == 0xffffffffu;
  let pose = poses_curr[node.x];
  var H = axis_load(node.x);

  // Admissible motion z_c = T z_p + b + u a. T maps the parent's
  // twist to the child COM, b closes the defect and u spans the null
  // space of the joint. The rotation increment is in world space.
  var bx = vec3f(0);
  var bt = vec3f(0);
  var ux = vec3f(0);
  var ut = vec3f(0);
  var arm = vec3f(0);
  var offset = vec3f(0);
  var err = vec3f(0);
  var align = vec4f(1,0,0,0);
  var kind = 0;
  if (t < hdr.y && !free) {
    let j = JOINT_OFF_V4 + 10u * node.z;
    let info = bitcast<vec4i>(scene_tables[j]);
    kind = info.z;
    let a = axis_frame(info.x, scene_tables[j+1u].xyz);
    let b = axis_frame(info.y, scene_tables[j+2u].xyz);
    let delta = (b.home - a.home) + (b.offset - a.offset);
    let ua = q_rot(a.quat, scene_tables[j+3u].xyz);
    var slide = vec3f(0);
    var gap = delta;
    if (kind == 3) {
      // The orientation lock makes the guide rigid in the *parent*
      // frame even if A is the child. Using A's predicted orientation
      // then leaks a transverse impulse into the free coordinate.
      let qa = select(q_mul(b.quat, q_conj(scene_tables[j+7u])), a.quat, child_b);
      ux = q_rot(qa, scene_tables[j+3u].xyz);
      slide = ux * dot(ux, delta);
      gap -= slide;
    }
    arm = select(a.arm, b.arm, child_b);
    offset = select(b.arm, a.arm, child_b) + sign_c * slide - arm;
    if (kind == 2) {
      let ub = q_rot(b.quat, scene_tables[j+4u].xyz);
      let dir = select(-1.0, 1.0, dot(ua,ub) >= 0.0);
      let rot = -sign_c * cross(dir * ua, ub);
      let c = abs(dot(ua,ub));
      align = q_norm(vec4f(1.0+c, rot));
      bt = rot / max(c, 0.5);
      ut = select(ua, ub, child_b);
      ux = cross(arm, ut);
    } else {
      let tgt = q_mul(a.quat, scene_tables[j+7u]);
      bt = -sign_c * q_diff_world(b.quat, tgt);
      align = q_mul(tgt, q_conj(b.quat));
      if (!child_b) { align = q_conj(align); }
      if (align.x < 0.0) { align = -align; }
    }
    err = -sign_c * gap;
    bx = err + cross(arm, bt);
  }

  var vx = vec3f(0);
  var vt = vec3f(0);
  var alpha = 0.0;
  for (var level = AXIS_LEVELS; level > 0u; level--) {
    if (t < hdr.y && level == depth + 1u) {
      for (var i = first; i < end; i++) {
        let child = axis_fold[i];
        H.A += child.A;
        H.B += child.B;
        H.D += child.D;
        H.x += child.x;
        H.t += child.t;
      }
      // Positive geometric stiffness of a joint in tension. The
      // parent's contribution is included in the folded D below.
      H.D += AXIS_I * max(0.0, dot(arm, H.x));
      // Regularize at the scale of the *subtree*, including the parallel
      // axis term. Otherwise a light link's inertia can round to zero
      // when a heavy descendant's free direction is eliminated.
      let mt = max(H.A[0].x, max(H.A[1].y, H.A[2].z));
      let rt = max(H.D[0].x, max(H.D[1].y, H.D[2].z)) + dot(arm,arm)*mt;
      H.A += AXIS_I * (1e-6 * mt);
      H.D += AXIS_I * (1e-6 * rt);
      if (free) {
        let root = chol6_solve(chol6_factor(H.A,H.B,H.D), -H.x, -H.t);
        bx = root[0];
        bt = root[1];
      } else {
        // v = H u / (u' H u). This is zero for a weld.
        let hx = H.A * ux + H.B * ut;
        let ht = transpose(H.B) * ux + H.D * ut;
        let inv = 1.0 / (1.000001 * max(dot(ux,hx) + dot(ut,ht), 1e-23));
        vx = hx * inv;
        vt = ht * inv;
        let force = H.x + H.A * bx + H.B * bt;
        let torque = H.t + transpose(H.B) * bx + H.D * bt;
        alpha = -(dot(ux,force) + dot(ut,torque)) * inv;
        bx += alpha * ux;
        bt += alpha * ut;
        // Fold T' (H - H u v') T and the corresponding residual.
        // S maps angular motion to omega x offset.
        let r = offset;
        let S = mat3x3f(vec3f(0,-r.z,r.y),vec3f(r.z,0,-r.x),vec3f(-r.y,r.x,0));
        let A = H.A - outer3(hx,vx);
        let B = H.B - outer3(hx,vt);
        let D = H.D - outer3(ht,vt);
        let Q = A * S + B;
        let fx = force + hx * alpha;
        let kg = max(0.0, -dot(arm + offset, fx));
        axis_fold[t] = AxisBlock(A, Q, D + transpose(B) * S + transpose(S) * Q + AXIS_I * kg,
                                 fx, torque + ht * alpha + cross(r,fx));
      }
    }
    workgroupBarrier();
  }

  // Back-substitute the linear system. Propagate the exact finite
  // rotation alongside it, so closing an anchor never stretches its
  // descendants. Reuse A's three columns for the finite transform.
  for (var level = 0u; level < AXIS_LEVELS; level++) {
    if (t < hdr.y && level == depth) {
      var pd = vec3f(0);
      var pr = vec4f(1,0,0,0);
      if (level != 0u) {
        let parent = axis_fold[node.y];
        let pt = parent.t;
        let px = parent.x + cross(pt,offset);
        let da = -(dot(vx,px) + dot(vt,pt));
        bx += px + da * ux;
        bt += pt + da * ut;
        alpha += da;
        pd = parent.A[0];
        pr = vec4f(parent.A[2].x, parent.A[1]);
      }
      var dr = q_from_rotvec(bt * (0.45 / max(0.45, length(bt))));
      var dx = bx;
      if (!free) {
        dr = q_mul(pr, align);
        if (kind == 2) {
          dr = q_mul(dr, q_from_rotvec(clamp(alpha, -0.45, 0.45) * ut));
        }
        dr = q_norm(dr);
        let rp = offset + arm;
        dx = pd + err + (q_rot(pr,rp) - rp) - (q_rot(dr,arm) - arm);
        if (kind == 3) { dx += alpha * q_rot(pr,ux); }
      }
      axis_fold[t].x = bx;
      axis_fold[t].t = bt;
      axis_fold[t].A = mat3x3f(dx, dr.yzw, vec3f(dr.x));
    }
    workgroupBarrier();
  }
  storageBarrier();
  if (t < hdr.y) {
    let result = axis_fold[t].A;
    let q = q_norm(q_mul(vec4f(result[2].x,result[1]), pose.quat));
    let com = body_props(node.x).com_mass.xyz;
    let dc = result[0] + (q_rot(pose.quat, com) - q_rot(q, com));
    poses_curr[node.x] = BodyPose(pose.home, vec4f(pose.delta.xyz + dc, pose.delta.w), q, pose.s);
  }
}
`;
}
