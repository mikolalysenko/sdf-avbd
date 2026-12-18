#!/usr/bin/env node
// Condense the four alternating measurements per scene from bench_solver.mjs.
// Mean time per step times the actual step count gives the full trajectory
// time. Take ratios of totals so scenes contribute in proportion to GPU time.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const [baseline, candidate, log] = process.argv.slice(2);
assert.ok(log && [baseline, candidate].every(r => /^[0-9a-f]{7,40}$/.test(r)),
  'Expected BASE_REVISION CANDIDATE_REVISION PROFILE.jsonl');
const rows = fs.readFileSync(log, 'utf8').trim().split('\n').map(JSON.parse);
const files = fs.readdirSync('scenarios').filter(f => /^\d\d_.*\.json$/.test(f)).sort();
assert.equal(rows.length, 4 * files.length);
const { device, lanes } = rows[0];
const order = ['baseline', 'candidate', 'candidate', 'baseline'];
const stages = ['solver', 'graph', 'recovery'];
const scenes = files.map((file, i) => {
  const scene = JSON.parse(fs.readFileSync(path.join('scenarios', file), 'utf8'));
  const runs = rows.slice(i * 4, i * 4 + 4);
  assert.deepEqual(runs.map(r => r.version), order);
  const steps = Math.round(scene.duration / scene.dt);
  for (const r of runs) {
    assert.equal(r.id, scene.id);
    assert.equal(r.device, device);
    assert.equal(r.lanes, lanes);
    assert.equal(r.steps, steps);
    for (const key of stages) assert.ok(Number.isFinite(r.ms[key].mean) && r.ms[key].mean > 0);
    const total = stages.reduce((sum, key) => sum + r.ms[key].mean, 0);
    assert.ok(Math.abs(total - r.ms.withGraphAndRecovery.mean) < 1e-8);
  }
  const ms = {};
  for (const key of stages) {
    const average = (a, b) => (runs[a].ms[key].mean + runs[b].ms[key].mean) * steps / 2;
    ms[key] = [average(0, 3), average(1, 2)].map(x => Number(x.toFixed(6)));
  }
  return { id: scene.id, steps, ms };
});
const date = fs.statSync(log).mtime.toISOString().slice(0, 10);
console.log(JSON.stringify({ baseline, candidate, date, device, lanes, order, scenes }, null, 2)
  .replace(/\[\s+([\d.]+),\s+([\d.]+)\s+\]/g, '[$1, $2]'));
