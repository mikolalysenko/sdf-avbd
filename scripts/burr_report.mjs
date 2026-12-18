#!/usr/bin/env node
// Rigid translation and rotation preserve the 15 pair distances inside
// each puzzle. Compare those distances with frame zero at every output.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { openTrajectory } from './settling_report.mjs';
import { reportChecks } from './report_checks.mjs';

export function puzzleMotion({ raw, bodies, times, framesFrom }) {
  const groups = ['untouched', 'struck', 'thrown'];
  const hz = raw.output_hz;
  assert.equal(times.length, Math.round(raw.duration * hz) + 1);
  assert.ok(bodies.every(b => !b.m));
  const pairs = groups.map(name => {
    const ids = Array.from({ length: 6 }, (_, i) => bodies.findIndex(b => b.name === name + '_' + i));
    assert.ok(ids.every(i => i >= 0), 'Missing piece in ' + name);
    return ids.flatMap((b, i) => ids.slice(0, i).map(a => [13 * a, 13 * b]));
  });
  const initial = [], samples = [];
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, bodies.length * 13);
    assert.ok(Math.abs(times[samples.length] - samples.length / hz) < 1e-8);
    const row = pairs.map((group, g) => {
      let peak = 0;
      for (const [i, [a, b]] of group.entries()) {
        const d = Math.hypot(frame[a] - frame[b], frame[a+1] - frame[b+1], frame[a+2] - frame[b+2]);
        assert.ok(Number.isFinite(d));
        const index = group.length * g + i;
        if (!samples.length) initial[index] = d;
        peak = Math.max(peak, Math.abs(d - initial[index]));
      }
      return Math.round(1e6 * peak) / 1000;
    });
    samples.push(row);
  }
  assert.equal(samples.length, times.length);
  return { groups, hz, change_mm: samples };
}

async function readRun(revision, file, stem) {
  assert.match(revision, /^[a-f0-9]{7,40}$/);
  const tr = await openTrajectory(file, stem);
  const { stats } = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
  assert.equal(stats.sleeping_enabled, false);
  assert.equal(stats.total_steps, Math.round(tr.raw.duration / tr.raw.dt));
  const checks = reportChecks(stem + '.verify.txt', tr.raw);
  return { revision, gpu: stats.gpu_device, checks, ...puzzleMotion(tr) };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , scene, base, before, current, after] = process.argv;
  assert.ok(after, 'Expected SCENE.json BASE_REV BASE_STEM REVISION OUTPUT_STEM');
  const prior = await readRun(base, scene, before);
  const latest = await readRun(current, scene, after);
  assert.ok(latest.checks.every(([ok]) => ok));
  assert.equal(prior.hz, latest.hz);
  assert.equal(prior.change_mm.length, latest.change_mm.length);
  console.log(JSON.stringify({ prior, latest }).replaceAll('],[', '],\n['));
}
