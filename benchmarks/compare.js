// The browser and the measurement scripts apply the same limits.
export function assemblyPass(run, mode) {
  return run.stop_error_mm <= 0.15 && run.stop_spin_rad_s <= 0.05 &&
    (mode === 'gravity' ? Math.abs(run.turns - 7.7) < 0.01 : run.peak_mm >= 118);
}

export function loadedThreadPass(run, limit) {
  return run.error_mm <= 0.15 && run.peak_mm >= 118 &&
    Math.max(run.first_rad_s, run.second_rad_s, run.unloaded_rad_s) <= limit;
}

// Read the numeric result and limit together. The earlier part of a check
// can contain other numbers, such as a body count or a threshold in mm.
export function exampleReading(checks, metric) {
  const speed = metric === 'rms';
  if (!speed && metric !== 'overlap') return null;
  const pattern = speed
    ? /^all lattices at rest after the impact: ([\d.e+-]+) <= ([\d.e+-]+)$/i
    : /^(?:overlap <= [\d.]+ mm|no body sinks [^:]+): ([\d.e+-]+) m <= ([\d.e+-]+) m(?: \(.*\))?$/i;
  const rows = checks.map(([, text]) => text.match(pattern)).filter(Boolean);
  if (rows.length !== 1) return null;
  const [, value, limit] = rows[0];
  const mm = Number(value) * 1000, max = Number(limit) * 1000;
  if (!Number.isFinite(mm) || !Number.isFinite(max) || mm < 0 || max <= 0) return null;
  const label = speed ? 'Final RMS speed' : 'Peak sampled overlap';
  const unit = speed ? 'mm/s' : 'mm';
  return label + ' was ' + mm.toFixed(3) + ' ' + unit + ' against a ' +
    Number(max.toPrecision(6)) + ' ' + unit + ' limit.';
}

// Allow 0.05 mm of height variation and require two samples at the end.
// A nut that touches the seat and lifts off again is still in motion.
function seatedFrame(samples, seatMm) {
  const frame = samples.findLastIndex(([z]) => Math.abs(z - seatMm) > 0.05) + 1;
  return frame < samples.length - 1 ? frame : null;
}

export function nutDescent(samples, hz, seatMm) {
  const turns = samples.at(-1)[1];
  const frame = seatedFrame(samples, seatMm);
  const direction = turns > 0 ? ' clockwise' : turns < 0 ? ' counterclockwise' : '';
  const seat = frame == null ? '' : ' and seated at ' + (frame / hz).toFixed(2) + ' s';
  return 'turned ' + Math.abs(turns).toFixed(2) + ' times' + direction + seat;
}

// Distinguish the first sustained seat height from the end of rotation.
// A zero stored rate alone can miss motion from a position correction.
// Require at least two samples in the final state, at the recorded precision.
export function threadLanding({ samples, speed }, seatMm) {
  const seated = seatedFrame(samples, seatMm);
  if (seated == null) return { seated: null, stopped: null };
  const turns = samples.at(-1)[1];
  const lastMotion = samples.findLastIndex(([, angle], i) => angle !== turns || speed[i][1] !== 0);
  const stopped = Math.max(seated, lastMotion + 1);
  return { seated, stopped: stopped < samples.length - 1 ? stopped : null };
}

// Full-step timings are collected by the CLI. The solver profile uses
// different runs and extra pass boundaries, so it stays out of this table.
export function stepComparison(fixed, release, metric) {
  if (!['p50_ms', 'p95_ms'].includes(metric) || fixed.gpu !== release.gpu ||
      fixed.sleeping !== false || release.sleeping !== false) return null;
  const baseline = new Map(release.scenes.map(row => [row.id, row]));
  if (baseline.size !== fixed.scenes.length || baseline.size !== release.scenes.length) return null;
  const rows = [];
  let extent = 0;
  for (const scene of fixed.scenes) {
    const prior = baseline.get(scene.id);
    if (!prior || prior.steps !== scene.steps || prior.dynamic !== scene.dynamic) return null;
    baseline.delete(scene.id);
    const before = prior[metric], after = scene[metric];
    if (![before, after].every(t => Number.isFinite(t) && t > 0)) return null;
    const change = 100 * (after - before) / before;
    extent = Math.max(extent, Math.abs(change));
    rows.push({ before, after, change });
  }
  return { rows, extent };
}

// The settling reports sample a uniform output grid. Match its extent
// and size, the tracked population and the definition of slow motion.
export function previousSettling(report, current, prior) {
  if (!prior || prior.revision === report.revision || prior.gpu !== report.gpu ||
      prior.sleeping !== false || report.sleeping !== false) return null;
  const old = prior.records?.find(r => r.scene === current.scene);
  const fields = ['start_s', 'end_s', 'frames', 'skip_prefix', 'rigid', 'speed_limit_m_s'];
  if (!old || fields.some(key => current[key] !== old[key]) ||
      !Number.isInteger(old.quiet) || old.quiet < 0 || old.quiet > current.rigid) return null;
  const { p50, p99, max } = old.travel_bound_mm ?? {};
  if (old.quiet === 0) return [p50, p99, max].every(x => x === null) ? old : null;
  return [p50, p99, max].every(Number.isFinite) && 0 <= p50 && p50 <= p99 && p99 <= max ? old : null;
}

// Compare the same population at the same instants. In particular,
// the launcher scenes count the targets separately from the shots.
export function previousPeaks(report, scene, prior) {
  if (!prior || prior.revision === report.revision || report.gpu !== prior.gpu ||
      prior.sleeping !== false || report.sleeping !== false) return null;
  const old = prior.scenes?.find(s => s.name === scene.name);
  const { rigid, linear_speed: speed } = scene.settling;
  if (!old || old.rigid !== rigid || old.limit_m_s !== speed.limit_m_s ||
      old.peaks?.length !== speed.peaks.length) return null;
  for (const [i, peak] of old.peaks.entries()) {
    if (peak.time_s !== speed.peaks[i].time_s || !Number.isFinite(peak.max_m_s) ||
        peak.max_m_s < 0 || !Number.isInteger(peak.above) || peak.above < 0 || peak.above > rigid) return null;
  }
  return old.peaks;
}
