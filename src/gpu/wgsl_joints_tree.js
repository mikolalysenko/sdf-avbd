// 100% GPU Featherstone-Style Saddle-Point KKT Articulated Tree Bilateral Solver.
// Eliminates arbitrary branching trees and high-mass-ratio chains (e.g. 32-link 1000:1 chain,
// 9-body 4-wheel sprung vehicle) in exact O(N_tree) time per tree workgroup with zero penalty ill-conditioning.

import { WGSL_COMMON } from './wgsl_common.js';
import { WGSL_CHOL6_HELPERS } from './wgsl_avbd.js';
import { wgslBindings } from './wgsl_bindings.js';
import { buildBallChainWgsl } from './wgsl_ball_chain.js';
import { buildAxisTreeWgsl } from './wgsl_axis_tree.js';

export const JTYPE_MAP = { ball: 0, weld: 1, hinge: 2, slider: 3, distance: 4, cable: 5 };

/**
 * Partition hard bilateral joints on rigid dynamic bodies into topological spanning trees.
 * Marks tree-included joints with `j.inTree = true` (joint flag bit 3 = 8u).
 * Any cycle-closing or deformable-body joints remain `j.inTree = false` and are solved by colored AVBD.
 */
export function buildArticulatedTrees(scenario) {
  const { bodies, joints } = scenario;
  for (const j of joints) j.inTree = false;
  const dynBody = (gi) => gi >= 0 && bodies[gi].motion === 'dynamic';

  // Candidates: hard bilateral joints (no cables or sprung distance joints) whose dynamic ends have m == 0
  const isCandidate = (j) => {
    if (!['ball', 'weld', 'hinge', 'slider', 'distance'].includes(j.type)) return false;
    if (j.type === 'distance' && j.hasSpring) return false;
    const dynA = dynBody(j.aGpuIdx);
    const dynB = dynBody(j.bGpuIdx);
    return (dynA || dynB) && !(dynA && bodies[j.aGpuIdx].m > 0) && !(dynB && bodies[j.bGpuIdx].m > 0);
  };

  const adj = new Map(); // bodyGpuIdx -> Array<{ jointIdx, otherBody, childIsBIfOther }>
  const anchoredStarts = []; // Array<{ jointIdx, dynBody, childIsB }>
  joints.forEach((j, ji) => {
    if (!isCandidate(j)) return;
    const dynA = dynBody(j.aGpuIdx);
    const dynB = dynBody(j.bGpuIdx);
    if (dynA && dynB) {
      if (!adj.has(j.aGpuIdx)) adj.set(j.aGpuIdx, []);
      if (!adj.has(j.bGpuIdx)) adj.set(j.bGpuIdx, []);
      adj.get(j.aGpuIdx).push({ jointIdx: ji, otherBody: j.bGpuIdx, childIsBIfOther: 1 });
      adj.get(j.bGpuIdx).push({ jointIdx: ji, otherBody: j.aGpuIdx, childIsBIfOther: 0 });
    } else {
      anchoredStarts.push({ jointIdx: ji, dynBody: dynB ? j.bGpuIdx : j.aGpuIdx, childIsB: dynB ? 1 : 0 });
    }
  });

  const visitedBody = new Uint8Array(bodies.length);
  const usedJoint = new Uint8Array(joints.length);
  const trees = [];
  const useJoint = (ji, used) => {
    usedJoint[ji] = used ? 1 : 0;
    joints[ji].inTree = used;
  };
  const growBfs = (nodes) => {
    for (let head = 0; head < nodes.length; head++) {
      for (const e of adj.get(nodes[head].bodyGpuIdx) ?? []) {
        if (usedJoint[e.jointIdx] || visitedBody[e.otherBody]) continue;
        useJoint(e.jointIdx, true);
        visitedBody[e.otherBody] = 1;
        nodes.push({ bodyGpuIdx: e.otherBody, parentNodeIdx: head, jointIdx: e.jointIdx, childIsB: e.childIsBIfOther });
      }
    }
    return nodes;
  };

  // 1. Multi-body trees rooted at static / kinematic / world anchors
  // (Single-body world-anchored hinges/balls stay in colored AVBD so they solve 100% coupled with contacts!)
  for (const st of anchoredStarts) {
    if (visitedBody[st.dynBody] || usedJoint[st.jointIdx] || !adj.has(st.dynBody)) continue;
    useJoint(st.jointIdx, true);
    visitedBody[st.dynBody] = 1;
    const root = { bodyGpuIdx: st.dynBody, parentNodeIdx: -1, jointIdx: st.jointIdx, childIsB: st.childIsB };
    const nodes = growBfs([root]);
    if (nodes.length >= 2) {
      trees.push(nodes);
    } else {
      useJoint(st.jointIdx, false);
      visitedBody[st.dynBody] = 0;
    }
  }

  // 2. Free-floating articulated trees (e.g. 06_all_terrain_car chassis -> knuckles -> wheels)
  for (const [rootBody, edges] of adj.entries()) {
    if (visitedBody[rootBody] || !edges.some((e) => !usedJoint[e.jointIdx])) continue;
    visitedBody[rootBody] = 1;
    const nodes = growBfs([{ bodyGpuIdx: rootBody, parentNodeIdx: -1, jointIdx: -1, childIsB: 0 }]);
    if (nodes.length > 1) trees.push(nodes);
  }

  // Flatten into compact u32/i32 tables:
  //   treeHeaders: [startNode, nodeCount, 0, 0] per tree (4 u32 per tree)
  //   treeNodes:   [bodyGpuIdx, bitcast_u32(parentNodeIdx), bitcast_u32(jointIdx), childIsB | topology]
  const totalNodes = trees.reduce((n, t) => n + t.length, 0);
  const maxTreeNodes = trees.reduce((n, t) => Math.max(n, t.length), 0);
  const axisTrees = trees.length > 0 && maxTreeNodes <= 64 && trees.every(nodes =>
    nodes.every(node => node.jointIdx < 0 || ['weld', 'hinge', 'slider'].includes(joints[node.jointIdx].type)));
  let maxDepth = 0;
  const headerU32 = new Uint32Array(Math.max(1, trees.length) * 4);
  const nodeI32 = new Int32Array(Math.max(1, totalNodes) * 4);
  let cursor = 0;
  trees.forEach((t, ti) => {
    headerU32.set([cursor, t.length], ti * 4);
    t.forEach((nd, k) => nodeI32.set([nd.bodyGpuIdx, nd.parentNodeIdx, nd.jointIdx, nd.childIsB], (cursor + k) * 4));
    // Breadth-first order makes each node's immediate children a
    // contiguous range. Pack depth, begin and end into the upper bytes.
    if (axisTrees) {
      for (let k = 1; k < t.length; ++k) {
        const p = 4 * (cursor + t[k].parentNodeIdx) + 3;
        const depth = 1 + ((nodeI32[p] >>> 8) & 255);
        nodeI32[4 * (cursor + k) + 3] |= depth << 8;
        if (!(nodeI32[p] >>> 24)) nodeI32[p] |= k << 16;
        nodeI32[p] = (nodeI32[p] & 0xffffff) | ((k + 1) << 24);
        maxDepth = Math.max(depth, maxDepth);
      }
    }
    cursor += t.length;
  });
  const ballChains = trees.length > 0 && trees.every(nodes => nodes.every((node, i) =>
    node.parentNodeIdx === i - 1 && (node.jointIdx < 0 || joints[node.jointIdx].type === 'ball')));
  return { numTrees: trees.length, totalTreeNodes: totalNodes, maxTreeNodes, ballChains, axisTrees, maxDepth,
    headerU32, nodeU32: new Uint32Array(nodeI32.buffer) };
}

// Per-node f32 scratch layout inside solver_ws (at TREE_SCRATCH_U32 + globalNodeIdx * TREE_NODE_SCRATCH_U32):
//   [0  .. 26] : H_hat (A: 9, B: 9, D: 9)
//   [27 .. 32] : g_hat (gx: 3, gt: 3)
//   [33 .. 59] : f_H   (9 vec3 = 27)
//   [60 .. 95] : Jc    (6 rows x 6 cols: row r has jx(3), jt(3) -> 36)
//   [96 .. 101]: alpha (hi: 3, lo: 3)
//   [102.. 137]: K_e   (6 cols x 6 rows: col c has hi(3), lo(3) -> 36)
//   [138.. 143]: dz    (dx: 3, dt: 3)
//   [144.. 179]: J_p   (6 rows x 6 cols, as Jc)
//   [180.. 185]: C_e, then dlam in pass 3
//   [186.. 191]: eps_diag
//   [192]      : active-row mask (f32)
export const TREE_NODE_SCRATCH_U32 = 196;

// Keep the projection and the primal update in agreement on which
// formulation is active. Reserve space for the fused workgroup scalars.
export function treeStorage(tree, wgStorageBytes) {
  const axisBytes = tree.maxTreeNodes * 176;
  if (tree.axisTrees && axisBytes + 1024 <= wgStorageBytes) {
    return { axisTrees: true, ballChains: false, bytes: axisBytes };
  }
  const chainBytes = tree.maxTreeNodes * 224;
  if (tree.ballChains && tree.maxTreeNodes <= 64 && chainBytes + 1024 <= wgStorageBytes) {
    return { ballChains: true, bytes: chainBytes };
  }
  const fullBytes = tree.maxTreeNodes * TREE_NODE_SCRATCH_U32 * 4;
  return { ballChains: false, bytes: fullBytes + 1024 <= wgStorageBytes ? fullBytes : 0 };
}

export function buildJointsTreeWgsl(mapWgsl, cfg) {
  return /* wgsl */ `
${WGSL_COMMON}
${mapWgsl}
${WGSL_CHOL6_HELPERS}

${wgslBindings('U params, s poses_curr, r body_static, r scene_tables, s solver_ws, r poses_prev', cfg.bodyLayout)}

@group(1) @binding(0) var<uniform> pass_params: vec4<u32>;

const JOINT_OFF_V4: u32 = ${cfg.jointOffsetVec4}u;
${buildTreeSolveWgsl({ ...cfg, tl: 32 })}
@compute @workgroup_size(TL)
fn solve_articulated_trees(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  tree_solve(wid.x, t, (pass_params.x & 256u) != 0u);
}
`;
}

// tree_solve(tree, invocation, is_post) for workgroups of tl invocations (all of them must call it): the solver module
// includes it in its single-workgroup solve. The module provides WGSL_COMMON, WGSL_CHOL6_HELPERS, JOINT_OFF_V4 and the
// bindings params, poses_curr, poses_prev, body_static, scene_tables and solver_ws.
export function buildTreeSolveWgsl(cfg) {
  if (cfg.axisTrees) return buildAxisTreeWgsl(cfg);
  if (cfg.ballChains) {
    return buildBallChainWgsl(cfg);
  }
  const {
    treeHeaderOffsetVec4,
    treeNodeOffsetVec4,
    jointDualAbsU32,
    treeScratchAbsU32,
    maxTreeNodes = Infinity,
    wgStorageBytes = 16384,
    tl = 32,
  } = cfg;
  // A tree's scratch is written before it is read in every call, so it need not outlive the dispatch: trees that fit
  // keep it in workgroup memory (784 B per node, 1 KB left for the other workgroup arrays), larger ones in solver_ws.
  const local = maxTreeNodes * TREE_NODE_SCRATCH_U32 * 4 <= wgStorageBytes - 1024;

  return /* wgsl */ `
const TREE_HDR_V4: u32 = ${treeHeaderOffsetVec4}u;
const TREE_NODE_V4: u32 = ${treeNodeOffsetVec4}u;
const JOINT_DUAL_ABS_U32: u32 = ${jointDualAbsU32}u;
const TREE_SCRATCH_ABS_U32: u32 = ${treeScratchAbsU32}u;
const NODE_STRIDE: u32 = ${TREE_NODE_SCRATCH_U32}u;

${local ? `var<workgroup> wg_ts: array<f32, ${maxTreeNodes * TREE_NODE_SCRATCH_U32}>;
var<private> ts_base: u32;
fn ts_r(idx: u32) -> f32 { return wg_ts[idx - ts_base]; }
fn ts_w(idx: u32, v: f32) { wg_ts[idx - ts_base] = v; }` : `fn ts_r(idx: u32) -> f32 { return bitcast<f32>(solver_ws[TREE_SCRATCH_ABS_U32 + idx]); }
fn ts_w(idx: u32, v: f32) { solver_ws[TREE_SCRATCH_ABS_U32 + idx] = bitcast<u32>(v); }`}

fn ts_r3(base: u32) -> vec3<f32> {
  return vec3<f32>(ts_r(base + 0u), ts_r(base + 1u), ts_r(base + 2u));
}
fn ts_w3(base: u32, v: vec3<f32>) {
  ts_w(base + 0u, v.x);
  ts_w(base + 1u, v.y);
  ts_w(base + 2u, v.z);
}
fn ts_rm3(base: u32) -> mat3x3<f32> {
  return mat3x3<f32>(ts_r3(base + 0u), ts_r3(base + 3u), ts_r3(base + 6u));
}
fn ts_wm3(base: u32, M: mat3x3<f32>) {
  ts_w3(base + 0u, M[0]);
  ts_w3(base + 3u, M[1]);
  ts_w3(base + 6u, M[2]);
}

// One workgroup of TL invocations per tree. The tree recursions stay sequential over nodes, but the work inside a node
// is spread over the invocations: the six W_c and K_e column solves, the 36 entries of S_e and of the parent's H_hat.
// Every value is computed with the same operations in the same order as one invocation would.
const TL: u32 = ${tl}u;
var<workgroup> tw_w: array<vec3<f32>, 14>; // W_c columns (x part 0..5, theta part 6..11), u_k (12, 13)
var<workgroup> tw_s: array<f32, 36>;       // S_e, column-major
var<workgroup> tw_k: array<vec3<f32>, 12>; // K_e columns (hi 0..5, lo 6..11)
var<workgroup> tw_r: array<f32, 6>;        // r_e
fn tree_sync() {${local ? '' : ' storageBarrier();'} workgroupBarrier(); }

fn jd_r(idx: u32) -> f32 { return bitcast<f32>(solver_ws[JOINT_DUAL_ABS_U32 + idx]); }
fn jd_w(idx: u32, v: f32) { solver_ws[JOINT_DUAL_ABS_U32 + idx] = bitcast<u32>(v); }

// Rows of the joint from node gn to its parent, from the current poses: J_c and J_p (row-major 6x6: [r * 6 + c], c < 3
// the translation, c >= 3 the rotation columns), C_e, eps and the active-row mask (as an f32). Nothing for a free root.
fn tree_joint_rows(gn: u32, sb: u32, dt2: f32) {
  let nd_u = bitcast<vec4<u32>>(scene_tables[TREE_NODE_V4 + gn]);
  let nd_i = bitcast<vec4<i32>>(scene_tables[TREE_NODE_V4 + gn]);
  let bi_c = nd_u.x;
  let j_idx_i = nd_i.z;
  let child_is_b = (nd_u.w & 1u) != 0u;
  if (j_idx_i < 0) { return; }

  let j_idx = u32(j_idx_i);
  let jb = JOINT_OFF_V4 + j_idx * 10u;
  let j_hdr = bitcast<vec4<i32>>(scene_tables[jb + 0u]);
  let j_type = u32(j_hdr.z);

  let pa_loc = scene_tables[jb + 1u].xyz;
  let L_rest = scene_tables[jb + 1u].w;
  let pb_loc = scene_tables[jb + 2u].xyz;
  let axis_a_loc = scene_tables[jb + 3u].xyz;
  let axis_b_loc = scene_tables[jb + 4u].xyz;
  let perp_a1_loc = scene_tables[jb + 5u].xyz;
  let perp_a2_loc = scene_tables[jb + 6u].xyz;
  let q_rel0 = scene_tables[jb + 7u];

  var qa = vec4<f32>(1.0, 0.0, 0.0, 0.0);
  var xa = pa_loc;
  var x_com_a = vec3<f32>(0.0);
  var r_arm_a = vec3<f32>(0.0);
  if (j_hdr.x >= 0) {
    let ai = u32(j_hdr.x);
    let pa_p = poses_curr[ai];
    let pa_0 = poses_prev[ai];
    let st_a = body_props(ai);
    qa = pa_p.quat;
    let wa_pos = body_world_pos(pa_p);
    xa = wa_pos + q_rot(qa, pa_loc);
    x_com_a = wa_pos + q_rot(qa, st_a.com_mass.xyz);
    let r_cur_a = q_rot(qa, pa_loc - st_a.com_mass.xyz);
    let r_prv_a = q_rot(pa_0.quat, pa_loc - st_a.com_mass.xyz);
    r_arm_a = r_cur_a + 0.0 * r_prv_a;
  }

  var qb = vec4<f32>(1.0, 0.0, 0.0, 0.0);
  var xb = pb_loc;
  var x_com_b = vec3<f32>(0.0);
  var r_arm_b = vec3<f32>(0.0);
  if (j_hdr.y >= 0) {
    let b_id = u32(j_hdr.y);
    let pb_p = poses_curr[b_id];
    let pb_0 = poses_prev[b_id];
    let st_b = body_props(b_id);
    qb = pb_p.quat;
    let wb_pos = body_world_pos(pb_p);
    xb = wb_pos + q_rot(qb, pb_loc);
    x_com_b = wb_pos + q_rot(qb, st_b.com_mass.xyz);
    let r_cur_b = q_rot(qb, pb_loc - st_b.com_mass.xyz);
    let r_prv_b = q_rot(pb_0.quat, pb_loc - st_b.com_mass.xyz);
    r_arm_b = r_cur_b + 0.0 * r_prv_b;
  }

  let delta = xb - xa;
  let sgn_c = select(-1.0, 1.0, child_is_b);
  let sgn_p = -sgn_c;
  let r_arm_c = select(r_arm_a, r_arm_b, child_is_b);
  let r_arm_p = select(r_arm_b, r_arm_a, child_is_b);
  let x_com_c = select(x_com_a, x_com_b, child_is_b);
  let x_com_p = select(x_com_b, x_com_a, child_is_b);

  let st_c = body_props(bi_c);
  let eps_pos = max(1e-7 * (poses_curr[bi_c].delta.w * dt2), 1e-13);
  let min_I_c = max(min(st_c.eig_mu.x, min(st_c.eig_mu.y, st_c.eig_mu.z)), 1e-12);
  let eps_rot = max(1e-7 * (dt2 / min_I_c), 1e-12);

  var C_vec = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var eps_diag = array<f32, 6>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
  var Jc_x = array<vec3<f32>, 6>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var Jc_t = array<vec3<f32>, 6>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var Jp_x = array<vec3<f32>, 6>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var Jp_t = array<vec3<f32>, 6>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var row_active = array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);

  let ex = vec3<f32>(1.0, 0.0, 0.0);
  let ey = vec3<f32>(0.0, 1.0, 0.0);
  let ez = vec3<f32>(0.0, 0.0, 1.0);
  let e_axes = array<vec3<f32>, 3>(ex, ey, ez);

  if (j_type == 0u || j_type == 1u || j_type == 2u) {
    let d_arr = array<f32, 3>(delta.x, delta.y, delta.z);
    for (var d = 0u; d < 3u; d = d + 1u) {
      C_vec[d] = d_arr[d];
      eps_diag[d] = eps_pos;
      row_active[d] = 1u;
      let jxc = sgn_c * e_axes[d];
      Jc_x[d] = jxc;
      Jc_t[d] = cross(r_arm_c, jxc);
      let jxp = sgn_p * e_axes[d];
      Jp_x[d] = jxp;
      Jp_t[d] = cross(r_arm_p, jxp);
    }
  }

  if (j_type == 1u || j_type == 3u) {
    let cr = q_diff_world(qb, q_mul(qa, q_rel0));
    let cr_arr = array<f32, 3>(cr.x, cr.y, cr.z);
    for (var d = 0u; d < 3u; d = d + 1u) {
      C_vec[3u + d] = cr_arr[d];
      eps_diag[3u + d] = eps_rot;
      row_active[3u + d] = 1u;
      Jc_t[3u + d] = sgn_c * e_axes[d];
      Jp_t[3u + d] = sgn_p * e_axes[d];
    }
  }

  if (j_type == 2u) {
    let p1 = q_rot(qa, perp_a1_loc);
    let p2 = q_rot(qa, perp_a2_loc);
    let ub = q_rot(qb, axis_b_loc);
    C_vec[3u] = dot(p1, ub);
    C_vec[4u] = dot(p2, ub);
    eps_diag[3u] = eps_rot;
    eps_diag[4u] = eps_rot;
    row_active[3u] = 1u;
    row_active[4u] = 1u;
    let t_dir1 = cross(ub, p1);
    let t_dir2 = cross(ub, p2);
    Jc_t[3u] = sgn_c * t_dir1;
    Jc_t[4u] = sgn_c * t_dir2;
    Jp_t[3u] = sgn_p * t_dir1;
    Jp_t[4u] = sgn_p * t_dir2;
  }

  if (j_type == 3u) {
    let p1 = q_rot(qa, perp_a1_loc);
    let p2 = q_rot(qa, perp_a2_loc);
    C_vec[0u] = dot(p1, delta);
    C_vec[1u] = dot(p2, delta);
    eps_diag[0u] = eps_pos;
    eps_diag[1u] = eps_pos;
    row_active[0u] = 1u;
    row_active[1u] = 1u;
    let r_sl_c = xb - x_com_c;
    let r_sl_p = xb - x_com_p;
    let jxc0 = sgn_c * p1; let jxc1 = sgn_c * p2;
    Jc_x[0u] = jxc0; Jc_t[0u] = cross(r_sl_c, jxc0);
    Jc_x[1u] = jxc1; Jc_t[1u] = cross(r_sl_c, jxc1);
    let jxp0 = sgn_p * p1; let jxp1 = sgn_p * p2;
    Jp_x[0u] = jxp0; Jp_t[0u] = cross(r_sl_p, jxp0);
    Jp_x[1u] = jxp1; Jp_t[1u] = cross(r_sl_p, jxp1);
  }

  if (j_type == 4u) {
    let dist = length(delta);
    let dir = select(ez, delta / dist, dist > 1e-8);
    C_vec[0u] = dist - L_rest;
    eps_diag[0u] = eps_pos;
    row_active[0u] = 1u;
    let jxc = sgn_c * dir;
    Jc_x[0u] = jxc; Jc_t[0u] = cross(r_arm_c, jxc);
    let jxp = sgn_p * dir;
    Jp_x[0u] = jxp; Jp_t[0u] = cross(r_arm_p, jxp);
  }

  var act = 0u;
  for (var r = 0u; r < 6u; r = r + 1u) {
    ts_w3(sb + 60u + r * 6u, Jc_x[r]);
    ts_w3(sb + 63u + r * 6u, Jc_t[r]);
    ts_w3(sb + 144u + r * 6u, Jp_x[r]);
    ts_w3(sb + 147u + r * 6u, Jp_t[r]);
    ts_w(sb + 180u + r, C_vec[r]);
    ts_w(sb + 186u + r, eps_diag[r]);
    act = act | (row_active[r] << r);
  }
  ts_w(sb + 192u, f32(act));
}

// Columns of J_p: translation rows (hi) and rotation rows (lo)
fn jp_col_hi(sb: u32, c: u32) -> vec3<f32> { return vec3<f32>(ts_r(sb + 144u + c), ts_r(sb + 150u + c), ts_r(sb + 156u + c)); }
fn jp_col_lo(sb: u32, c: u32) -> vec3<f32> { return vec3<f32>(ts_r(sb + 162u + c), ts_r(sb + 168u + c), ts_r(sb + 174u + c)); }

fn tree_solve(tree_id: u32, t: u32, is_post: bool) {
  let hdr = bitcast<vec4<u32>>(scene_tables[TREE_HDR_V4 + tree_id]);
  let node_start = hdr.x;
  let node_cnt = hdr.y;
  if (node_cnt == 0u) { return; }${local ? `
  ts_base = node_start * NODE_STRIDE;` : ''}

  let inv_dt2 = params.inv_dt2;
  let dt2 = params.dt * params.dt;

  // -------------------------------------------------------------------------
  // 1. Initialize per-node articulated inertia H_hat = M_i / h^2, g_hat = 0
  // -------------------------------------------------------------------------
  for (var k = t; k < node_cnt; k = k + TL) {
    let gn = node_start + k;
    let nd = bitcast<vec4<u32>>(scene_tables[TREE_NODE_V4 + gn]);
    let bi = nd.x;
    let st = body_props(bi);
    let pose = poses_curr[bi];

    let m_h2 = st.com_mass.w * inv_dt2;
    let A0 = mat3x3<f32>(
      vec3<f32>(m_h2, 0.0, 0.0),
      vec3<f32>(0.0, m_h2, 0.0),
      vec3<f32>(0.0, 0.0, m_h2)
    );
    let B0 = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let q_wp = q_mul(pose.quat, st.q_principal);
    let R_wp = q_to_mat(q_wp);
    let Ip_h2 = st.eig_mu.xyz * inv_dt2;
    let D0 = Ip_h2.x * outer3(R_wp[0], R_wp[0]) + Ip_h2.y * outer3(R_wp[1], R_wp[1]) + Ip_h2.z * outer3(R_wp[2], R_wp[2]);

    let sb = gn * NODE_STRIDE;
    ts_wm3(sb + 0u, A0);
    ts_wm3(sb + 9u, B0);
    ts_wm3(sb + 18u, D0);
    ts_w3(sb + 27u, vec3<f32>(0.0));
    ts_w3(sb + 30u, vec3<f32>(0.0));
    tree_joint_rows(gn, sb, dt2);
  }
  tree_sync();

  // Add SPD geometric tension stiffness from current Lagrange multipliers to rotational blocks D0: each node adds its
  // own term and parks its parent's in its dz slot (free until pass 3); one invocation then adds those in node order.
  for (var k = t; k < node_cnt; k = k + TL) {
    let gn = node_start + k;
    ts_w(gn * NODE_STRIDE + 138u, 0.0);
    let nd_u = bitcast<vec4<u32>>(scene_tables[TREE_NODE_V4 + gn]);
    let nd_i = bitcast<vec4<i32>>(scene_tables[TREE_NODE_V4 + gn]);
    let j_idx_i = nd_i.z;
    if (j_idx_i < 0) { continue; }

    let j_idx = u32(j_idx_i);
    let jb = JOINT_OFF_V4 + j_idx * 10u;
    let j_hdr = bitcast<vec4<i32>>(scene_tables[jb + 0u]);
    let j_type = u32(j_hdr.z);
    if (j_type != 0u && j_type != 1u && j_type != 2u) { continue; }

    let jdb = j_idx * 16u;
    let lam_p = vec3<f32>(jd_r(jdb + 0u), jd_r(jdb + 1u), jd_r(jdb + 2u));
    let child_is_b = (nd_u.w & 1u) != 0u;
    let sgn_c = select(-1.0, 1.0, child_is_b);
    let pa_loc = scene_tables[jb + 1u].xyz;
    let pb_loc = scene_tables[jb + 2u].xyz;

    let bi_c = nd_u.x;
    let pose_c = poses_curr[bi_c];
    let st_c = body_props(bi_c);
    let r_arm_c = q_rot(pose_c.quat, select(pa_loc, pb_loc, child_is_b) - st_c.com_mass.xyz);
    let kg_c = max(0.0, -dot(r_arm_c, sgn_c * lam_p));
    if (kg_c > 0.0) {
      let sb_c = gn * NODE_STRIDE;
      ts_wm3(sb_c + 18u, ts_rm3(sb_c + 18u) + mat3x3<f32>(vec3<f32>(kg_c, 0.0, 0.0), vec3<f32>(0.0, kg_c, 0.0), vec3<f32>(0.0, 0.0, kg_c)));
    }

    let p_local = nd_i.y;
    if (p_local >= 0) {
      let gp = node_start + u32(p_local);
      let bi_p = bitcast<vec4<u32>>(scene_tables[TREE_NODE_V4 + gp]).x;
      let pose_p = poses_curr[bi_p];
      let st_p = body_props(bi_p);
      let r_arm_p = q_rot(pose_p.quat, select(pb_loc, pa_loc, child_is_b) - st_p.com_mass.xyz);
      ts_w(gn * NODE_STRIDE + 138u, max(0.0, -dot(r_arm_p, -sgn_c * lam_p)));
    }
  }
  tree_sync();
  if (t == 0u) {
    for (var k = 0u; k < node_cnt; k = k + 1u) {
      let gn = node_start + k;
      let kg_p = ts_r(gn * NODE_STRIDE + 138u);
      if (kg_p > 0.0) {
        let sb_p = (node_start + u32(bitcast<vec4<i32>>(scene_tables[TREE_NODE_V4 + gn]).y)) * NODE_STRIDE;
        ts_wm3(sb_p + 18u, ts_rm3(sb_p + 18u) + mat3x3<f32>(vec3<f32>(kg_p, 0.0, 0.0), vec3<f32>(0.0, kg_p, 0.0), vec3<f32>(0.0, 0.0, kg_p)));
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. Post-Order Leaves-to-Root Saddle-Point Elimination
  // -------------------------------------------------------------------------
  for (var kk = 0u; kk < node_cnt; kk = kk + 1u) {
    tree_sync(); // the previous node folded into its parent's H_hat, g_hat
    let k = node_cnt - 1u - kk;
    let gn = node_start + k;
    let sb = gn * NODE_STRIDE;
    let nd_i = bitcast<vec4<i32>>(scene_tables[TREE_NODE_V4 + gn]);
    let p_local = nd_i.y;

    let f_H = chol6_factor(ts_rm3(sb + 0u), ts_rm3(sb + 9u), ts_rm3(sb + 18u));
    if (t == 0u) {
      ts_w3(sb + 33u, f_H.l1_c0); ts_w3(sb + 36u, f_H.l1_c1); ts_w3(sb + 39u, f_H.l1_c2);
      ts_w3(sb + 42u, f_H.c0);    ts_w3(sb + 45u, f_H.c1);    ts_w3(sb + 48u, f_H.c2);
      ts_w3(sb + 51u, f_H.l2_c0); ts_w3(sb + 54u, f_H.l2_c1); ts_w3(sb + 57u, f_H.l2_c2);
    }
    if (nd_i.z < 0) {
      continue; // Free root node: solved in Pass 3
    }
    let act = u32(ts_r(sb + 192u));
    let act_hi = (vec3<u32>(act) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u);
    let act_lo = (vec3<u32>(act) & vec3<u32>(8u, 16u, 32u)) != vec3<u32>(0u);

    // W_c[:, r] = H_hat_k^{-1} J_c[r]^T and u_k = H_hat_k^{-1} g_hat_k
    if (t < 6u) {
      var wr = mat2x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0));
      if ((act & (1u << t)) != 0u) { wr = chol6_solve(f_H, ts_r3(sb + 60u + t * 6u), ts_r3(sb + 63u + t * 6u)); }
      tw_w[t] = wr[0];
      tw_w[6u + t] = wr[1];
    } else if (t == 6u) {
      let u = chol6_solve(f_H, ts_r3(sb + 27u), ts_r3(sb + 30u));
      tw_w[12] = u[0];
      tw_w[13] = u[1];
    }
    workgroupBarrier();

    // SPD Delassus block S_e = J_c W_c + diag(eps_diag) (items 0..35) and r_e = C_e - J_c u_k (items 36..41)
    for (var e = t; e < 42u; e = e + TL) {
      if (e < 36u) {
        let r = e % 6u;
        let c = e / 6u;
        var val = dot(ts_r3(sb + 60u + r * 6u), tw_w[c]) + dot(ts_r3(sb + 63u + r * 6u), tw_w[6u + c]);
        if (r == c) { val = val + ts_r(sb + 186u + r); }
        tw_s[e] = val;
      } else {
        let r = e - 36u;
        var re = 0.0;
        if ((act & (1u << r)) != 0u) {
          re = ts_r(sb + 180u + r) - (dot(ts_r3(sb + 60u + r * 6u), tw_w[12]) + dot(ts_r3(sb + 63u + r * 6u), tw_w[13]));
        }
        tw_r[r] = re;
      }
    }
    workgroupBarrier();

    // alpha_e = S_e^{-1} r_e
    let f_S = chol6_factor(
      mat3x3<f32>(vec3<f32>(tw_s[0], tw_s[1], tw_s[2]), vec3<f32>(tw_s[6], tw_s[7], tw_s[8]), vec3<f32>(tw_s[12], tw_s[13], tw_s[14])),
      mat3x3<f32>(vec3<f32>(tw_s[18], tw_s[19], tw_s[20]), vec3<f32>(tw_s[24], tw_s[25], tw_s[26]), vec3<f32>(tw_s[30], tw_s[31], tw_s[32])),
      mat3x3<f32>(vec3<f32>(tw_s[21], tw_s[22], tw_s[23]), vec3<f32>(tw_s[27], tw_s[28], tw_s[29]), vec3<f32>(tw_s[33], tw_s[34], tw_s[35]))
    );
    let alpha_sol = chol6_solve(f_S, vec3<f32>(tw_r[0], tw_r[1], tw_r[2]), vec3<f32>(tw_r[3], tw_r[4], tw_r[5]));
    let alpha_hi = select(vec3<f32>(0.0), alpha_sol[0], act_hi);
    let alpha_lo = select(vec3<f32>(0.0), alpha_sol[1], act_lo);
    if (t == 0u) {
      ts_w3(sb + 96u, alpha_hi);
      ts_w3(sb + 99u, alpha_lo);
    }

    // Fold reaction into parent node p_local if dynamic parent in tree
    if (p_local >= 0) {
      let sp = (node_start + u32(p_local)) * NODE_STRIDE;
      if (t < 6u) {
        // K_e[:, c] = S_e^{-1} J_p[:, c]
        let kc = chol6_solve(f_S, jp_col_hi(sb, t), jp_col_lo(sb, t));
        let khi = select(vec3<f32>(0.0), kc[0], act_hi);
        let klo = select(vec3<f32>(0.0), kc[1], act_lo);
        tw_k[t] = khi;
        tw_k[6u + t] = klo;
        ts_w3(sb + 102u + t * 6u, khi);
        ts_w3(sb + 105u + t * 6u, klo);
      } else if (t >= 8u && t < 14u) {
        // g_hat_p += J_p^T alpha_e
        let r = t - 8u;
        ts_w(sp + 27u + r, ts_r(sp + 27u + r) + (dot(jp_col_hi(sb, r), alpha_hi) + dot(jp_col_lo(sb, r), alpha_lo)));
      }
      workgroupBarrier();

      // H_hat_p += J_p^T K_e (A_p, B_p, D_p); entry (r, c) with c < 3 <= r is B_p transposed, not stored
      for (var e = t; e < 36u; e = e + TL) {
        let c = e / 6u;
        let r = e % 6u;
        if (c >= 3u || r < 3u) {
          var off = c * 3u + r;
          if (c >= 3u) { off = select(18u + (c - 3u) * 3u + (r - 3u), 9u + (c - 3u) * 3u + r, r < 3u); }
          ts_w(sp + off, ts_r(sp + off) + (dot(jp_col_hi(sb, r), tw_k[c]) + dot(jp_col_lo(sb, r), tw_k[6u + c])));
        }
      }
    }
  }
  tree_sync();

  // -------------------------------------------------------------------------
  // 3. Pre-Order Root-to-Leaves Back-Substitution & Dual/Pose Update
  //    The recursion dz_k = H_k^{-1} (-(g_k + J_c^T dlam_k)), dlam_k = alpha_k + K_k dz_parent runs node after node on
  //    one invocation, in the original arithmetic (one solve on the assembled right-hand side); the dual and pose
  //    updates then run for all nodes in parallel.
  // -------------------------------------------------------------------------
  if (t == 0u) {
    for (var k = 0u; k < node_cnt; k = k + 1u) {
      let gn = node_start + k;
      let sb = gn * NODE_STRIDE;
      let nd_i = bitcast<vec4<i32>>(scene_tables[TREE_NODE_V4 + gn]);
      let p_local = nd_i.y;
      let f_H = Chol6Factors(
        ts_r3(sb + 33u), ts_r3(sb + 36u), ts_r3(sb + 39u),
        ts_r3(sb + 42u), ts_r3(sb + 45u), ts_r3(sb + 48u),
        ts_r3(sb + 51u), ts_r3(sb + 54u), ts_r3(sb + 57u)
      );
      let g_hx = ts_r3(sb + 27u);
      let g_ht = ts_r3(sb + 30u);
      var dz_x = vec3<f32>(0.0);
      var dz_t = vec3<f32>(0.0);
      if (nd_i.z < 0) {
        let sol0 = chol6_solve(f_H, -g_hx, -g_ht);
        dz_x = sol0[0];
        dz_t = sol0[1];
      } else {
        var dlam_hi = ts_r3(sb + 96u);
        var dlam_lo = ts_r3(sb + 99u);
        if (p_local >= 0) {
          let sp = (node_start + u32(p_local)) * NODE_STRIDE;
          let dzp_x = ts_r3(sp + 138u);
          let dzp_t = ts_r3(sp + 141u);
          let dzp = array<f32, 6>(dzp_x.x, dzp_x.y, dzp_x.z, dzp_t.x, dzp_t.y, dzp_t.z);
          for (var c = 0u; c < 6u; c = c + 1u) {
            dlam_hi = dlam_hi + ts_r3(sb + 102u + c * 6u) * dzp[c];
            dlam_lo = dlam_lo + ts_r3(sb + 105u + c * 6u) * dzp[c];
          }
        }
        ts_w3(sb + 180u, dlam_hi); // over C_e, spent
        ts_w3(sb + 183u, dlam_lo);
        let dlam_arr = array<f32, 6>(dlam_hi.x, dlam_hi.y, dlam_hi.z, dlam_lo.x, dlam_lo.y, dlam_lo.z);
        var jtdl_x = vec3<f32>(0.0);
        var jtdl_t = vec3<f32>(0.0);
        for (var r = 0u; r < 6u; r = r + 1u) {
          jtdl_x = jtdl_x + ts_r3(sb + 60u + r * 6u) * dlam_arr[r];
          jtdl_t = jtdl_t + ts_r3(sb + 63u + r * 6u) * dlam_arr[r];
        }
        let sol_c = chol6_solve(f_H, -(g_hx + jtdl_x), -(g_ht + jtdl_t));
        dz_x = sol_c[0];
        dz_t = sol_c[1];
      }
      ts_w3(sb + 138u, dz_x);
      ts_w3(sb + 141u, dz_t);
    }
  }
  tree_sync();

  for (var k = t; k < node_cnt; k = k + TL) {
    let gn = node_start + k;
    let sb = gn * NODE_STRIDE;
    let nd_u = bitcast<vec4<u32>>(scene_tables[TREE_NODE_V4 + gn]);
    let bi_c = nd_u.x;
    let j_idx_i = bitcast<vec4<i32>>(scene_tables[TREE_NODE_V4 + gn]).z;

    // Accumulate exact Lagrange multiplier increment into joint_duals (except during velocity-free post-stab!)
    if (j_idx_i >= 0 && !is_post) {
      let dlam_hi = ts_r3(sb + 180u);
      let dlam_lo = ts_r3(sb + 183u);
      let jdb = u32(j_idx_i) * 16u;
      jd_w(jdb + 0u, jd_r(jdb + 0u) + dlam_hi.x);
      jd_w(jdb + 1u, jd_r(jdb + 1u) + dlam_hi.y);
      jd_w(jdb + 2u, jd_r(jdb + 2u) + dlam_hi.z);
      jd_w(jdb + 3u, jd_r(jdb + 3u) + dlam_lo.x);
      jd_w(jdb + 4u, jd_r(jdb + 4u) + dlam_lo.y);
      jd_w(jdb + 5u, jd_r(jdb + 5u) + dlam_lo.z);
    }
    let dz_x = ts_r3(sb + 138u);
    let dz_t = ts_r3(sb + 141u);
    // Update body pose around COM
    let dt_len = length(dz_t);
    var dth_safe = dz_t;
    if (dt_len > 0.45) { dth_safe = dz_t * (0.45 / dt_len); }

    let pose = poses_curr[bi_c];
    let st = body_props(bi_c);
    let x_com_old = body_world_pos(pose) + q_rot(pose.quat, st.com_mass.xyz);
    let q_new = q_norm(q_mul(q_from_rotvec(dth_safe), pose.quat));
    let x_com_new = x_com_old + dz_x;
    let c_new_delta = (x_com_new - q_rot(q_new, st.com_mass.xyz)) - pose.home.xyz;

    poses_curr[bi_c] = BodyPose(
      pose.home,
      vec4<f32>(c_new_delta, pose.delta.w),
      q_new,
      pose.s
    );
  }
}
`;
}
