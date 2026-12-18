#!/usr/bin/env node
// Compare the same free descent at different world heights. Keep all
// generated inputs, trajectories and independent checks under scratch.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { cleanRevision } from '../src/revision.js';
import { shiftHeight } from '../src/core/translate.js';
import { openTrajectory } from './settling_report.mjs';
import { reportChecks } from './report_checks.mjs';

const [base, scratch] = process.argv.slice(2);
assert.ok(scratch, 'Usage: node scripts/thread_offsets.mjs BASE_CHECKOUT SCRATCH');
const report = {
  baseline: cleanRevision(base), candidate: cleanRevision(),
  date: new Date().toISOString().slice(0, 10), sleeping: false, runs: [],
};
const dir = fs.mkdtempSync(path.join(path.resolve(scratch), 'thread-offsets-'));
console.error(dir);
const fixture = 'scenarios/04_vthread_nut_and_bolt.json';
const input = JSON.parse(fs.readFileSync(fixture));
for (const offset of [0, 123, -4444, 4444, 100000]) {
  const scene = structuredClone(input);
  const file = offset ? path.join(dir, 'offset-' + offset + '.json') : fixture;
  if (offset) {
    // Translate only the assembly and the absolute height references.
    // The pitch, clearances, tolerances, durations and loads stay fixed.
    scene.id = 'thread_offset_' + offset;
    shiftHeight(scene, offset);
    const lead = scene.checks.find(c => c.type === 'screw_lead');
    lead.z_enter += offset;
    lead.z_exit += offset;
    scene.checks.find(c => c.observable === 'pos.z').target += offset;
    fs.writeFileSync(file, JSON.stringify(scene));
  }
  const row = { offset_m: offset };
  for (const [name, root] of [['baseline', base], ['candidate', '.']]) {
    const stem = path.join(dir, name + '-' + offset);
    execFileSync(path.resolve(root, 'sdf-sim'), [file, stem], { stdio: ['ignore', 2, 2] });
    const { stats, dtype } = JSON.parse(fs.readFileSync(stem + '.json'));
    assert.equal(stats.total_steps, Math.round(scene.duration / scene.dt));
    assert.equal(stats.sleeping_enabled, false);
    report.gpu ??= stats.gpu_device;
    assert.equal(stats.gpu_device, report.gpu);
    const checked = spawnSync('uv', ['run', '--no-project', '--with', 'numpy', 'python', 'verify.py', 'check', file, stem],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
    if (checked.error) throw checked.error;
    fs.writeFileSync(stem + '.txt', checked.stdout);
    const results = reportChecks(stem + '.txt', scene);
    const pass = results.every(([ok]) => ok);
    assert.equal(checked.status, pass ? 0 : 1);
    if (!pass && name === 'candidate') process.exitCode = 1;
    const { bodies, times, framesFrom } = await openTrajectory(file, stem);
    assert.equal(bodies.length, 1);
    assert.equal(times.at(-1), scene.duration);
    // The verifier's absolute-height display rounds away the residual
    // at 100 km. Also report its seating window in local millimetres.
    const seat = scene.checks.find(c => c.observable === 'pos.z');
    const first = times.findIndex(t => t >= seat.window[0] - 1e-9);
    assert.equal(seat.window[1], scene.duration);
    assert.equal(seat.reduce, 'mean');
    const heights = Array.from(framesFrom(first), frame => (frame[2] - offset) * 1000);
    assert.ok(heights.length && heights.every(Number.isFinite));
    const mean = heights.reduce((a, b) => a + b, 0) / heights.length;
    row[name] = {
      height_mm: Number(heights.at(-1).toFixed(3)), seat_mean_mm: Number(mean.toFixed(3)), dtype, pass, results,
    };
  }
  report.runs.push(row);
}
console.log(JSON.stringify(report, null, 2));
