#!/usr/bin/env node
// Repeat the tightening test with opposite threads, orientations and
// release times. Run both engines on exactly the same generated files.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { loadedThreadPass } from '../web/benchmarks/compare.js';
import fs from 'node:fs';
import path from 'node:path';
import { cleanRevision } from '../src/revision.js';
import { pathToFileURL } from 'node:url';
import { openTrajectory } from './settling_report.mjs';

export function threadLoadScene(source, offset) {
  const shapes = structuredClone(source.shapes);
  for (const name of ['bolt', 'nut']) {
    const expr = shapes[name].expr.replace('z / P -', 'z / P +');
    assert.notEqual(expr, shapes[name].expr);
    shapes[name + 'Left'] = { ...shapes[name], expr };
  }
  const bodies = [], forces = [], cases = [];
  for (let i = 0; i < 32; i++) {
    const left = i % 2 === 1;
    const yaw = Math.floor(i / 2) * Math.PI / 8;
    const release = 4.5 + (i % 8) / 8;
    const quat = [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
    for (const b of source.bodies) {
      bodies.push({ ...b, name: b.name + i, shape: b.shape + (left ? 'Left' : ''), quat,
        pos: [offset + (i % 4) / 2, offset + Math.floor(i / 4) / 2, offset + b.pos[2]] });
    }
    for (const f of source.forces) {
      const end = f === source.forces.at(-1) ? release : f.t1;
      forces.push({ ...f, body: f.body + i, t1: end, torque: [0, 0, left ? -f.torque[2] : f.torque[2]] });
    }
    cases.push({ body: 'nut' + i, hand: left ? 'left' : 'right', yaw_deg: Math.floor(i / 2) * 22.5, release_s: release });
  }
  const { format, gravity, dt, duration, output_hz } = source;
  const raw = { format, id: 'thread_loads_' + offset, gravity, dt, duration, output_hz, bodies, shapes, forces, checks: [] };
  return { raw, cases };
}

export function measureThreadLoads({ raw, bodies, times, framesFrom }, cases, offset) {
  assert.deepEqual(bodies.map(b => b.name), cases.map(c => c.body));
  assert.equal(times.length, Math.round(raw.duration * raw.output_hz) + 1);
  const rows = cases.map(() => ({ first_rad_s: 0, second_rad_s: 0, unloaded_rad_s: 0, error_mm: 0, peak_mm: 0 }));
  let index = 0;
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, 13 * bodies.length);
    const t = times[index];
    assert.ok(Math.abs(index++ / raw.output_hz - t) < 1e-8);
    rows.forEach((row, j) => {
      const z = (frame[13 * j + 2] - offset) * 1000;
      const w = Math.abs(frame[13 * j + 12]);
      assert.ok(Number.isFinite(z) && Number.isFinite(w));
      row.peak_mm = Math.max(row.peak_mm, z);
      // The second tightening starts while the nut is still climbing.
      // Measure it only after the nut has had time to come back down.
      const key = t >= cases[j].release_s ? 'unloaded_rad_s' :
        t >= 4.45 ? 'second_rad_s' : t >= 1 && t <= 1.5 ? 'first_rad_s' : null;
      if (!key) return;
      row[key] = Math.max(row[key], w);
      row.error_mm = Math.max(row.error_mm, Math.abs(z - 78));
    });
  }
  assert.equal(index, times.length);
  return rows;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [base, candidate, scratch] = process.argv.slice(2);
  assert.ok(scratch, 'Expected BASE_CHECKOUT NEW_CHECKOUT SCRATCH');
  const dir = fs.mkdtempSync(path.join(path.resolve(scratch), 'thread-loads-'));
  console.error(dir);
  const source = JSON.parse(fs.readFileSync('examples/reversing_thread.json', 'utf8'));
  const engines = { baseline: base, candidate };
  const report = { hz: source.output_hz, limit_rad_s: 0.05, intervals_s: [[1, 1.5], [4.45, source.duration]], runs: [] };
  for (const [key, root] of Object.entries(engines)) {
    report[key] = cleanRevision(root);
  }
  for (const offset of [0, 100000]) {
    const { raw, cases } = threadLoadScene(source, offset);
    const file = path.join(dir, raw.id + '.json');
    fs.writeFileSync(file, JSON.stringify(raw));
    for (const [key, root] of Object.entries(engines)) {
      const stem = path.join(dir, raw.id + '-' + key);
      execFileSync(path.resolve(root, 'sdf-sim'), [file, stem], { stdio: ['ignore', 2, 2] });
      const { stats } = JSON.parse(fs.readFileSync(stem + '.json'));
      assert.equal(stats.sleeping_enabled, false);
      assert.equal(stats.total_steps, Math.round(raw.duration / raw.dt));
      report.gpu ??= stats.gpu_device;
      assert.equal(stats.gpu_device, report.gpu);
      const results = measureThreadLoads(await openTrajectory(file, stem), cases, offset);
      results.forEach((row, i) => {
        cases[i][key] = row;
        if (key === 'candidate' && !loadedThreadPass(row, report.limit_rad_s)) process.exitCode = 1;
      });
    }
    report.runs.push({ offset_m: offset, cases });
  }
  console.log(JSON.stringify(report, null, 2));
}
