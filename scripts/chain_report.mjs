#!/usr/bin/env node
// Capture the link centres for a side view and a separate 3D spacing
// measurement. Linkages are checked by the Gauss linking integral.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { openTrajectory } from './settling_report.mjs';
import { reportChecks } from './report_checks.mjs';

export function chainReport({ raw, bodies, times, framesFrom }, topology) {
  const [anchor, ...links] = raw.bodies;
  assert.equal(anchor.motion, 'static');
  assert.deepEqual(bodies.map(b => b.name), links.map(b => b.name));
  assert.ok(bodies.length > 0 && bodies.every(b => !b.m));
  const tip = links.at(-1).name;
  const check = raw.checks.find(c => c.body === tip && c.observable === 'pos.z' && c.reduce === 'min');
  assert.ok(check && Number.isFinite(check.min));
  assert.ok(topology.startsWith(raw.id + ': ' + raw.bodies.length + ' rings, ' +
    links.length + ' interlocked pairs at t = 0\n'));
  const visits = [...topology.matchAll(/t =\s+([\d.]+) s: (\d+) interlocks, lost 0, reversed 0, new 0/g)];
  assert.equal(visits.length, topology.split('\n').filter(line => line.includes(' interlocks,')).length);
  assert.ok(visits.length && visits.every((m, i) => Number(m[2]) === links.length &&
    Number(m[1]) > (i ? Number(visits[i-1][1]) : 0)));
  assert.equal(Number(visits.at(-1)[1]), raw.duration);
  assert.match(topology, /RESULT: topology preserved\s*$/);

  const hz = raw.output_hz;
  assert.equal(times.length, Math.round(raw.duration * hz) + 1);
  const mm = x => Math.round(1e6 * x) / 1000;
  const samples = [];
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, 13 * bodies.length);
    assert.ok(Math.abs(times[samples.length] - samples.length / hz) < 1e-8);
    const row = anchor.pos.map(mm);
    for (let j = 0; j < frame.length; j += 13) row.push(mm(frame[j]), mm(frame[j+1]), mm(frame[j+2]));
    assert.ok(row.every(Number.isFinite));
    samples.push(row);
  }
  assert.equal(samples.length, times.length);
  return {
    id: raw.id, hz, tip, minimum_mm: 1000 * check.min,
    checked_s: [0, ...visits.map(m => Number(m[1]))],
    columns: raw.bodies.flatMap(b => ['x', 'y', 'z'].map(k => b.name + '_' + k + '_mm')), samples,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , revision, file, stem] = process.argv;
  assert.ok(stem && /^[a-f0-9]{7,40}$/.test(revision), 'Expected REVISION SCENE.json OUTPUT_STEM');
  const tr = await openTrajectory(file, stem);
  const { stats } = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
  assert.equal(stats.sleeping_enabled, false);
  assert.equal(stats.total_steps, Math.round(tr.raw.duration / tr.raw.dt));
  const checks = reportChecks(stem + '.verify.txt', tr.raw);
  assert.ok(checks.every(([ok]) => ok));
  const report = chainReport(tr, fs.readFileSync(stem + '.oracle.txt', 'utf8'));
  const data = { revision, gpu: stats.gpu_device, checks, ...report };
  console.log(JSON.stringify(data).replaceAll('],[', '],\n['));
}
