import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { extendRun } from '../scripts/endurance.mjs';

test('an extended run keeps the original checks, loads, timing and limits', () => {
  const input = new URL('../scenarios/04_vthread_nut_and_bolt.json', import.meta.url);
  const source = JSON.parse(fs.readFileSync(input));
  const run = extendRun(source);
  assert.deepEqual(source, JSON.parse(fs.readFileSync(input)));
  assert.notEqual(run.id, source.id);
  assert.equal(run.duration, 15);
  assert.equal(run.dt, source.dt);
  assert.equal(run.output_hz, source.output_hz);
  assert.deepEqual(run.bodies, source.bodies);
  assert.deepEqual(run.checks.slice(0, source.checks.length), source.checks);
  const more = run.checks.slice(source.checks.length);
  assert.equal(more.length, 4);
  const seat = c => c.observable === 'pos.z';
  const stop = source.checks.find(c => c.type === 'rms_speed');
  assert.deepEqual(more.find(seat), { ...source.checks.find(seat), label: more.find(seat).label, window: [14.7, 15] });
  assert.deepEqual(more.at(-1), { ...stop, label: more.at(-1).label, at: 15 });
  assert.throws(() => extendRun(source, 2));
});
