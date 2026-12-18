#!/usr/bin/env node
// Measure how a stationary population outside the assembly changes two
// V-thread motions. Both checkouts run the same inputs in the same order.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { withBystanders } from './bystanders.mjs';
import { assemblyPass } from '../web/benchmarks/compare.js';
import fs from 'node:fs';
import path from 'node:path';
import { cleanRevision } from '../src/revision.js';
import { pathToFileURL } from 'node:url';
import { openTrajectory } from './settling_report.mjs';
import { threadTraces } from './thread_report.mjs';

const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const populations = [0, 16, 61, 62, 64, 127, 128, 255, 300, 1100];
const intervals = { gravity: [[3.45, 3.5]], torque: [[1, 1.5], [4.45, 6]] };

export function measureAssembly({ raw, bodies, times, framesFrom }, mode) {
  assert.equal(bodies[0].name, 'nut');
  let spin = 0, error = 0, peak = 0;
  function* nutFrames() {
    let i = 0;
    for (const frame of framesFrom(0)) {
      assert.equal(frame.length, 13 * bodies.length);
      const t = times[i++];
      const z = frame[2] * 1000;
      peak = Math.max(z, peak);
      if (intervals[mode].some(([a, b]) => a <= t && t <= b)) {
        error = Math.max(error, Math.abs(z - 78));
        spin = Math.max(spin, Math.abs(frame[12]));
      }
      yield frame.subarray(0, 13);
    }
  }
  const [{ samples }] = threadTraces({ raw, times, bodies: bodies.slice(0, 1), framesFrom: nutFrames });
  return {
    height_mm: samples.map(([z]) => z), turns: samples.at(-1)[1], peak_mm: peak,
    stop_error_mm: error, stop_spin_rad_s: spin,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [base, candidate, scratch] = process.argv.slice(2);
  assert.ok(scratch, 'Expected BASE_CHECKOUT NEW_CHECKOUT SCRATCH');
  const dir = fs.mkdtempSync(path.join(path.resolve(scratch), 'thread-neighbors-'));
  console.error(dir);
  const engines = { baseline: base, candidate };
  const report = { intervals_s: intervals, runs: [] };
  for (const [key, root] of Object.entries(engines)) {
    report[key] = cleanRevision(root);
  }
  const sources = {
    gravity: read('scenarios/04_vthread_nut_and_bolt.json'),
    torque: read('examples/reversing_thread.json'),
  };
  for (const [mode, source] of Object.entries(sources)) {
    for (const count of populations) {
      const raw = withBystanders(source, count);
      const input = path.join(dir, mode + '-' + count + '.json');
      fs.writeFileSync(input, JSON.stringify(raw));
      const row = { mode, count, hz: raw.output_hz };
      for (const [key, root] of Object.entries(engines)) {
        const stem = path.join(dir, mode + '-' + count + '-' + key);
        execFileSync(path.resolve(root, 'sdf-sim'), [input, stem], { stdio: ['ignore', 2, 2] });
        const { stats } = read(stem + '.json');
        assert.equal(stats.sleeping_enabled, false);
        assert.equal(stats.total_steps, Math.round(raw.duration / raw.dt));
        report.gpu ??= stats.gpu_device;
        assert.equal(stats.gpu_device, report.gpu);
        const trajectory = await openTrajectory(input, stem);
        assert.equal(trajectory.bodies.length, count + 1);
        row[key] = measureAssembly(trajectory, mode);
      }
      if (!assemblyPass(row.candidate, mode)) {
        console.error('Missed stop or travel target', mode, count);
        process.exitCode = 1;
      }
      report.runs.push(row);
    }
  }
  console.log(JSON.stringify(report));
}
