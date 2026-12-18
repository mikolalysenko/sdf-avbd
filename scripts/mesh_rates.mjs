#!/usr/bin/env node
// Run from the checkout being measured. Keep all trajectories and
// independent checker output under SCRATCH for inspection.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { cleanRevision } from '../src/revision.js';

const [scratch] = process.argv.slice(2);
assert.ok(scratch, 'Usage: node scripts/mesh_rates.mjs SCRATCH');
const report = {
  revision: cleanRevision(),
  date: new Date().toISOString().slice(0, 10),
  sleeping: false,
  rates: [],
};
const dir = fs.mkdtempSync(path.join(path.resolve(scratch), 'mesh-rates-'));
console.error(dir);
fs.symlinkSync(path.resolve('examples/meshes'), path.join(dir, 'meshes'), 'dir');
const input = 'examples/mesh_pile_512.json';
const example = JSON.parse(fs.readFileSync(input));
for (const hz of [30, 60, 120]) {
  const scene = hz === 120 ? example : { ...example, dt: 1 / hz, output_hz: 30 };
  const file = scene === example ? input : path.join(dir, 'input-' + hz + '.json');
  if (scene !== example) fs.writeFileSync(file, JSON.stringify(scene));
  assert.equal(hz * scene.dt, 1);
  const stem = path.join(dir, 'run-' + hz);
  execFileSync('./sdf-sim', [file, stem], { stdio: ['ignore', 2, 2] });
  const { stats, times, scenario_id } = JSON.parse(fs.readFileSync(stem + '.json'));
  assert.equal(scenario_id, scene.id);
  assert.equal(times.at(-1), scene.duration);
  assert.equal(times.length, scene.output_hz * scene.duration + 1);
  assert.equal(stats.total_steps, hz * scene.duration);
  assert.equal(stats.sleeping_enabled, false);
  report.gpu ??= stats.gpu_device;
  assert.equal(stats.gpu_device, report.gpu);
  const checked = spawnSync(process.execPath, ['scripts/mesh_check.mjs', file, stem, '--json'], {
    encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'],
  });
  if (checked.error) throw checked.error;
  fs.writeFileSync(stem + '-check.json', checked.stdout);
  const { pass, results } = JSON.parse(checked.stdout);
  assert.equal(checked.status, pass ? 0 : 1);
  if (!pass) process.exitCode = 1;
  function measure(type, frames) {
    const check = scene.checks.find(c => c.type === type && (c.frames ?? 'final') === frames);
    const value = results.find(r => r.label === check.label)?.value;
    assert.ok(Number.isFinite(value) && value >= 0);
    return value;
  }
  report.rates.push({
    hz, output_hz: scene.output_hz, substeps: stats.substeps_per_step,
    peak_m: measure('penetration', 'all'), final_m: measure('penetration', 'final'),
    speed_m_s: measure('speed', 'final'), pass,
  });
}
console.log(JSON.stringify(report, null, 2));
