#!/usr/bin/env node
// Resolve vertical motion and unwrapped turns about the world Z axis
// directly from the single- and multiple-nut output frames.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { openTrajectory } from './settling_report.mjs';
import { jsonReport, reportChecks } from './report_checks.mjs';

export function threadTraces({ raw, bodies, times, framesFrom }) {
  const hz = raw.output_hz;
  assert.ok(hz > 0 && times.length >= 2 && bodies.length > 0);
  assert.equal(times.length, Math.round(raw.duration * hz) + 1);
  const rows = bodies.map(({ name, m }) => {
    assert.equal(m, 0, 'Expected rigid nuts');
    return { name, previous: 0, turns: 0, angles: [], rates: [], samples: [] };
  });
  let i = 0;
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, 13 * bodies.length);
    assert.ok(Math.abs(i / hz - times[i]) < 1e-8, 'Unexpected output time');
    rows.forEach((row, b) => {
      const k = 13 * b;
      const height = frame[k + 2], w = frame[k + 3], z = frame[k + 6];
      assert.ok(Number.isFinite(height) && Math.hypot(w, z) > 1e-8, 'Invalid thread pose');
      const angle = 2 * Math.atan2(z, w);
      // The shortest signed arc also handles quaternion sign changes.
      // Measure displacement from the first pose, whatever its phase.
      const delta = i ? angle - row.previous : 0;
      row.turns -= Math.atan2(Math.sin(delta), Math.cos(delta)) / (2 * Math.PI);
      row.previous = angle;
      row.angles.push(row.turns);
      row.rates.push(-frame[k + 12] / (2 * Math.PI));
      row.samples.push([Math.round(height * 1e6) / 1e3, Math.round(row.turns * 1e4) / 1e4]);
    });
    i++;
  }
  assert.equal(i, times.length);
  return rows.map(({ name, angles, rates, samples }) => {
    // Differentiate the unwrapped, unrounded angle at the frame time.
    // Only the endpoints use one-sided differences.
    const speed = rates.map((stored, i) => {
      const lo = Math.max(0, i - 1), hi = Math.min(i + 1, rates.length - 1);
      const visible = (angles[hi] - angles[lo]) / (times[hi] - times[lo]);
      assert.ok(Number.isFinite(visible) && Number.isFinite(stored));
      return [visible, stored].map(x => Math.round(x * 1e5) / 1e5);
    });
    return { name, samples, speed };
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , revision, file, stem] = process.argv;
  assert.ok(stem && /^[a-f0-9]{7,40}$/.test(revision), 'Expected REVISION SCENE.json OUTPUT_STEM');
  const trajectory = await openTrajectory(file, stem);
  const { stats } = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
  const { raw } = trajectory;
  assert.equal(stats.sleeping_enabled, false);
  assert.equal(stats.total_steps, Math.round(raw.duration / raw.dt));
  const checks = reportChecks(stem + '.verify.txt', raw);
  assert.ok(checks.every(([passed]) => passed), 'Check the trajectory before publishing');
  const bodies = threadTraces(trajectory).map(({ name, samples }) => ({ name, samples }));
  console.log(jsonReport({ revision, gpu: stats.gpu_device, sleeping: false, id: raw.id,
    hz: raw.output_hz, columns: ['height_mm', 'clockwise_turns'], bodies }));
}
