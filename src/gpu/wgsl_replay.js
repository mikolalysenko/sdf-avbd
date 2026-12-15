// Preserve only persistent solver state, and only on a queue overflow.
// The predictor has already saved the start pose in poses_prev. Dynamic
// velocities are unchanged until recovery, prescribed ones are regenerated
// from the time program when replayed.
import { WGSL_COMMON } from './wgsl_common.js';
import { wgslBindings } from './wgsl_bindings.js';
import { FAULT_STEP } from './wgsl_broadphase.js';

export function buildReplayWgsl({ bodyStride, csrBaseU32, jointDualOffsetU32, treeScratchOffsetU32 }) {
  return /* wgsl */ `
${WGSL_COMMON}
${wgslBindings(`U params, r pair_ws_ro, r poses_prev, s poses_curr, s vels_curr,
  s solver_ws, s saved_vels: array<BodyVel>, s saved_ws: array<u32>`)}

const COLOR = ${128 + 3 * bodyStride}u;
const DUAL = ${csrBaseU32 + jointDualOffsetU32}u;
const DUAL_SIZE = ${treeScratchOffsetU32 - jointDualOffsetU32}u;

// One workgroup per entry point. On a successful step their only work is
// checking the sticky error flag. Keep all later steps at the same state
// until the next compact counter poll grows the overflowing queues.
@compute @workgroup_size(64)
fn save_failed_step(@builtin(local_invocation_index) lane: u32) {
  if (pair_ws_ro[${FAULT_STEP}u] != params.counts1.y + 1u) { return; }
  let n = params.counts0.x;
  for (var i = lane; i < n; i += 64u) {
    saved_vels[i] = vels_curr[i];
    saved_ws[i] = solver_ws[COLOR + i];
  }
  for (var i = lane; i < DUAL_SIZE; i += 64u) {
    saved_ws[n + i] = solver_ws[DUAL + i];
  }
}

@compute @workgroup_size(64)
fn restore_failed_step(@builtin(local_invocation_index) lane: u32) {
  if (pair_ws_ro[${FAULT_STEP}u] == 0u) { return; }
  let n = params.counts0.x;
  for (var i = lane; i < n; i += 64u) {
    poses_curr[i] = poses_prev[i];
    vels_curr[i] = saved_vels[i];
    solver_ws[COLOR + i] = saved_ws[i];
  }
  for (var i = lane; i < DUAL_SIZE; i += 64u) {
    solver_ws[DUAL + i] = saved_ws[n + i];
  }
}
`;
}
