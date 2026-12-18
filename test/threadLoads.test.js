import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadedThreadPass } from '../web/benchmarks/compare.js';
import { measureThreadLoads, threadLoadScene } from '../scripts/thread_loads.mjs';

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));

test('the spin sweep mirrors torque, preserves pitch and tests every yaw twice', () => {
  const source = read('../examples/reversing_thread.json');
  const data = read('../web/benchmarks/thread-loads.json');
  assert.equal(data.baseline, read('../web/benchmarks/release.json').revision);
  assert.equal(data.candidate, read('../web/benchmarks/latest.json').revision);
  assert.deepEqual(data.runs.map(r => r.offset_m), [0, 100000]);
  for (const run of data.runs) {
    const { raw, cases } = threadLoadScene(source, run.offset_m);
    assert.equal(raw.bodies.length, 64);
    assert.equal(raw.shapes.nutLeft.vars.P, source.shapes.nut.vars.P);
    assert.match(raw.shapes.nutLeft.expr, /z \/ P \+/);
    assert.equal(new Set(cases.map(c => c.yaw_deg)).size, 16);
    assert.equal(new Set(cases.map(c => c.release_s)).size, 8);
    assert.equal(run.cases.length, 32);
    for (const [i, entry] of run.cases.entries()) {
      const { candidate, baseline, ...parameters } = entry;
      assert.deepEqual(parameters, cases[i]);
      const pulses = raw.forces.filter(f => f.body === entry.body);
      assert.equal(pulses.at(-1).t1, entry.release_s);
      assert.deepEqual(pulses.map(f => f.torque[2]), source.forces.map(f => f.torque[2] * (i % 2 ? -1 : 1)));
      assert.ok(Object.values(baseline).every(Number.isFinite));
      assert.ok(loadedThreadPass(candidate, data.limit_rad_s));
      assert.ok(candidate.peak_mm >= 118 && candidate.error_mm <= 0.15);
      for (const key of ['first_rad_s', 'second_rad_s', 'unloaded_rad_s']) {
        assert.ok(candidate[key] >= 0 && candidate[key] <= data.limit_rad_s);
      }
    }
  }
});

test('load measurement includes brief spikes and separates unloading from tightening', () => {
  const raw = { duration: 6, output_hz: 20 };
  const cases = [{ body: 'n', release_s: 5 }];
  const times = Array.from({ length: 121 }, (_, i) => i / 20);
  const frames = times.map(t => {
    const f = new Float64Array(13);
    f[2] = 100000 + (t === 3 ? 0.132 : 0.078);
    f[12] = t === 1.05 ? -1 : t === 3 ? 15 : t === 4.45 ? -2 : t === 5 ? 3 : 0;
    return f;
  });
  const input = { raw, bodies: [{ name: 'n' }], times, framesFrom: () => frames };
  const [row] = measureThreadLoads(input, cases, 100000);
  assert.equal(row.first_rad_s, 1);
  assert.equal(row.second_rad_s, 2);
  assert.equal(row.unloaded_rad_s, 3);
  assert.ok(Math.abs(row.peak_mm - 132) < 1e-6 && row.error_mm < 1e-6);
  frames.pop();
  assert.throws(() => measureThreadLoads(input, cases, 100000));
});
