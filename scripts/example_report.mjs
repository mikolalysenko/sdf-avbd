#!/usr/bin/env node
// Regenerate the example check tables from a single completed run.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { jsonReport, reportChecks } from './report_checks.mjs';
import { readSettlingReport } from './settling_report.mjs';

const [dir] = process.argv.slice(2);
assert.ok(dir, 'Expected OUT_DIR/run1');
const field = name => fs.readFileSync(path.join(dir, name), 'utf8').trim();
const revision = field('revision');
assert.match(revision, /^[a-f0-9]{7,40}$/);
const date = new Date(field('finished')).toISOString().slice(0, 10);
const report = { revision, date, sleeping: false, groups: { examples: [], meshes: [] } };
for (const file of fs.readdirSync('examples').filter(f => !f.startsWith('.') && f.endsWith('.json')).sort()) {
  const name = path.basename(file, '.json');
  const input = path.join('examples', file);
  const scene = JSON.parse(fs.readFileSync(input));
  const mesh = Object.values(scene.shapes ?? {}).some(s => s.type === 'grid');
  const stem = path.join(dir, name);
  const { scenario_id, times, stats } = JSON.parse(field(file));
  assert.equal(scenario_id, scene.id);
  assert.equal(times.at(-1), scene.duration);
  assert.equal(stats.total_steps, Math.round(scene.duration / scene.dt));
  assert.equal(stats.sleeping_enabled, false);
  report.gpu ??= stats.gpu_device;
  assert.equal(stats.gpu_device, report.gpu);
  const median = stats.step_ms_nosleep_p50;
  assert.ok(Number.isFinite(median) && median > 0);
  const checks = reportChecks(stem + '.verify.txt', scene, mesh);
  const entry = { name, p50_ms: median, checks };
  if (mesh) {
    entry.settling = await readSettlingReport(input, stem);
    report.groups.meshes.push(entry);
  } else {
    const text = field(name + '.oracle.txt');
    assert.ok(text && !/oracle error|Traceback|\/Users\/|\/home\//.test(text), name);
    const measurements = text.split(/\r?\n/).map(line => line.trim())
      .filter(line => line && !line.includes('no extra oracle'));
    if (measurements.length) entry.measurements = measurements;
    report.groups.examples.push(entry);
  }
}
console.log(jsonReport(report));
