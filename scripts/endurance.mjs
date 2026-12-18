#!/usr/bin/env node
// Run the same loading and integration for 15 s. All generated inputs,
// verifier logs and trajectories stay together in a new scratch folder.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { cleanRevision } from '../src/revision.js';
import { pathToFileURL } from 'node:url';
import { jsonReport, reportChecks } from './report_checks.mjs';
import { readSettlingReport } from './settling_report.mjs';

export function extendRun(source, duration = 15) {
  const end = source.duration;
  assert.ok(end < duration && Number.isInteger(duration * source.output_hz));
  const extra = [];
  for (const check of source.checks) {
    // Leave the original checks intact. Repeat any final measurement
    // at the new end, preserving the sample interval and tolerances.
    const label = check.label.replace(end + ' s', duration + ' s') + ' (extended run)';
    if (check.at === end) extra.push({ ...check, label, at: duration });
    if (check.window?.at(-1) === end) {
      extra.push({ ...check, label, window: [duration - (end - check.window[0]), duration] });
    }
  }
  return {
    ...source, id: `endurance_${source.id}_${duration}s`, title: `${duration} s trial — ${source.title}`,
    duration, checks: [...source.checks, ...extra],
  };
}

async function run(scratch) {
  assert.ok(scratch, 'Usage: node scripts/endurance.mjs SCRATCH');
  const report = {
    revision: cleanRevision(), date: new Date().toISOString().slice(0, 10),
    sleeping: false, scenes: [],
  };
  const dir = fs.mkdtempSync(path.join(path.resolve(scratch), 'endurance-'));
  console.error(dir);
  const ids = ['02_bowl_and_jacks', '04_vthread_nut_and_bolt', '13_gyroid_blocks_16k', '14_gyroid_stack_100k'];
  for (const id of ids) {
    const source = JSON.parse(fs.readFileSync('scenarios/' + id + '.json'));
    const scene = extendRun(source);
    const stem = path.join(dir, scene.id);
    const file = stem + '-input.json';
    fs.writeFileSync(file, JSON.stringify(scene));
    execFileSync('./sdf-sim', [file, stem], { stdio: ['ignore', 2, 2] });
    const { stats, times } = JSON.parse(fs.readFileSync(stem + '.json'));
    assert.equal(stats.sleeping_enabled, false);
    assert.equal(stats.total_steps, Math.round(scene.duration / scene.dt));
    assert.equal(times.at(-1), scene.duration);
    assert.equal(times.length, scene.output_hz * scene.duration + 1);
    report.gpu ??= stats.gpu_device;
    assert.equal(stats.gpu_device, report.gpu);
    const check = spawnSync('uv', ['run', '--no-project', '--with', 'numpy', 'python', 'verify.py', 'check', file, stem],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
    if (check.error) throw check.error;
    fs.writeFileSync(stem + '.txt', check.stdout);
    const results = reportChecks(stem + '.txt', scene);
    const passed = results.filter(([ok]) => ok).length;
    assert.equal(check.status, passed === results.length ? 0 : 1);
    if (check.status) process.exitCode = 1;
    const settling = await readSettlingReport(file, stem);
    assert.equal(settling.frames, 0.5 * scene.output_hz + 1);
    report.scenes.push({
      id, original_s: source.duration, output_hz: scene.output_hz, steps: stats.total_steps,
      passed, checks: results.length, results, settling,
    });
  }
  console.log(jsonReport(report));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await run(process.argv[2]);
