// Use the last predictor midpoint, as in wgsl_predictor.js. Two pulses
// which meet on a frame boundary never both act in the same step.
export function appliedTorqueZ(pulses, time, h) {
  const t = Math.max(0, time - 0.5 * h);
  let z = 0;
  for (const pulse of pulses) {
    if (t >= pulse.t0 - 1e-7 && t <= pulse.t1 + 1e-7) z += pulse.torque[2];
  }
  return z;
}

export function torqueLabel(z) {
  return (z < 0 ? '↻ −' : z > 0 ? '↺ +' : '') + Math.abs(z).toFixed(2) + ' N·m';
}
