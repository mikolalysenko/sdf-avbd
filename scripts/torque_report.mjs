#!/usr/bin/env node
// Extract output samples and the programmed load for a metered rigid body.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { openTrajectory } from './settling_report.mjs';
import { jsonReport, reportChecks } from './report_checks.mjs';

export function torqueReport({ raw, bodies, times, framesFrom }, stats) {
  const body = raw.demo?.z_torque_meter;
  const index = bodies.findIndex(b => b.name === body);
  assert.ok(body && index >= 0 && !bodies[index].m, 'Expected a rigid body with a torque meter');
  const offset = bodies.slice(0, index).reduce((count, b) => count + 13 + 2 * b.m, 0);
  const pulses = raw.forces.filter(f => f.body === body && f.torque?.[2])
    .map(({ t0 = 0, t1 = raw.duration, torque }) => ({ t0, t1, torque }));
  assert.ok(pulses.length && pulses.every(p => Number.isFinite(p.torque[2]) && p.t0 < p.t1));
  const hz = raw.output_hz;
  assert.equal(times.length, Math.round(raw.duration * hz) + 1);
  assert.equal(stats.sleeping_enabled, false);
  assert.equal(stats.total_steps, Math.round(raw.duration / raw.dt));
  assert.ok(Number.isInteger(stats.substeps_per_step) && stats.substeps_per_step >= 1);
  const samples = [];
  for (const frame of framesFrom(0)) {
    assert.ok(Math.abs(samples.length / hz - times[samples.length]) < 1e-8, 'Unexpected frame time');
    const z = frame[offset + 2], rate = frame[offset + 12] / (2 * Math.PI);
    assert.ok(Number.isFinite(z) && Number.isFinite(rate), 'Invalid height or spin');
    samples.push([Math.round(z * 1e6) / 1e3, Math.round(rate * 1e5) / 1e5]);
  }
  assert.equal(samples.length, times.length);
  return { id: raw.id, body, hz, substep_s: raw.dt / stats.substeps_per_step, pulses,
    columns: ['height_mm', 'counterclockwise_turns_per_second'], samples };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , revision, file, stem] = process.argv;
  assert.ok(stem && /^[a-f0-9]{7,40}$/.test(revision), 'Expected REVISION SCENE.json OUTPUT_STEM');
  const trajectory = await openTrajectory(file, stem);
  const { stats } = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
  const checks = reportChecks(stem + '.verify.txt', trajectory.raw);
  assert.ok(checks.every(([passed]) => passed), 'Check the trajectory before publishing');
  console.log(jsonReport({ revision, gpu: stats.gpu_device, ...torqueReport(trajectory, stats) }));
}
