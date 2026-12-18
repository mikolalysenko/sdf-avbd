import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chainReport } from '../scripts/chain_report.mjs';
import { linkSpacing } from '../web/benchmarks/chain.js';

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));

test('chain replay measures spacing in three dimensions', () => {
  assert.equal(linkSpacing([0, 0, 0, 3, 4, 12, 4, 4, 12]), 13);
});

test('published chain covers the whole swing and includes the fixed anchor', () => {
  const raw = read('../examples/heavy_tip_torus_chain.json');
  const data = read('../web/benchmarks/chain.json');
  assert.equal(data.id, raw.id);
  assert.equal(data.hz, raw.output_hz);
  assert.equal(data.tip, raw.bodies.at(-1).name);
  assert.equal(data.samples.length, 361);
  assert.equal((data.samples.length - 1) / data.hz, raw.duration);
  assert.equal(data.checked_s.length, 6);
  assert.equal(data.checked_s.at(-1), raw.duration);
  assert.ok(data.checks.length >= 4 && data.checks.every(([pass]) => pass));
  const anchor = raw.bodies[0].pos.map(x => 1000 * x);
  for (const row of data.samples) {
    assert.equal(row.length, 3 * raw.bodies.length);
    assert.equal(row.length, data.columns.length);
    assert.ok(row.every(Number.isFinite));
    assert.deepEqual(row.slice(0, 3), anchor);
    assert.ok(row.at(-1) >= data.minimum_mm);
  }
});

test('chain report refuses missing frames, moving anchors and lost links', () => {
  const raw = {
    id: 'swing', duration: 1, output_hz: 1,
    bodies: [{ name: 'a', motion: 'static', pos: [0, 0, 1] }, { name: 'b' }],
    checks: [{ body: 'b', observable: 'pos.z', reduce: 'min', min: 0.1 }],
  };
  const frame = new Float32Array(13);
  frame[2] = 0.75;
  const tr = { raw, bodies: raw.bodies.slice(1), times: [0, 1], framesFrom: () => [frame, frame] };
  const log = [
    'swing: 2 rings, 1 interlocked pairs at t = 0',
    '  t =  0.50 s: 1 interlocks, lost 0, reversed 0, new 0',
    '  t =  1.00 s: 1 interlocks, lost 0, reversed 0, new 0',
    '  RESULT: topology preserved',
  ].join('\n');
  assert.deepEqual(chainReport(tr, log).samples[1], [0, 0, 1000, 0, 0, 750]);
  assert.throws(() => chainReport(tr, log.replace('lost 0', 'lost 1')));
  assert.throws(() => chainReport({ ...tr, framesFrom: () => [frame] }, log));
  raw.bodies[0].motion = 'dynamic';
  assert.throws(() => chainReport(tr, log));
});
