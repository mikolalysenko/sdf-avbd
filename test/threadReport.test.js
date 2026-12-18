import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { threadTraces } from '../scripts/thread_report.mjs';

const read = file => JSON.parse(readFileSync(new URL('../' + file, import.meta.url), 'utf8'));

test('Thread motion starts at zero and follows each nut through phase wraps and sign changes', () => {
  const trajectory = {
    raw: { output_hz: 4, duration: 2 }, times: Array.from({ length: 9 }, (_, i) => i / 4),
    bodies: [{ name: 'cw', m: 0 }, { name: 'ccw', m: 0 }],
    *framesFrom() {
      const frame = new Float64Array(26);
      for (let i = 0; i <= 8; i++) {
        for (const [b, rate] of [1, -0.5].entries()) {
          const k = 13 * b, a = 1.45 - rate * i * Math.PI / 4;
          const sign = (i + b) % 2 ? -1 : 1;
          frame[k + 2] = 0.2 - 0.001 * i * (b + 1);
          frame[k + 3] = sign * Math.cos(a);
          frame[k + 6] = sign * Math.sin(a);
          frame[k + 12] = -rate * Math.PI;
        }
        yield frame;
      }
    },
  };
  const [cw, ccw] = threadTraces(trajectory);
  assert.deepEqual(cw.samples[0], [200, 0]);
  assert.deepEqual(cw.samples.at(-1), [192, 2]);
  assert.deepEqual(ccw.samples.at(-1), [184, -1]);
  assert.deepEqual(cw.speed[4], [1, 0.5]);
  assert.deepEqual(ccw.speed.at(-1), [-0.5, -0.25]);
  trajectory.times[3] += 0.01;
  assert.throws(() => threadTraces(trajectory), /output time/);
});

test('The published three-nut replay keeps the held nut and both signed thread leads', () => {
  const raw = read('examples/opposed_threads.json');
  const data = read('web/benchmarks/opposed.json');
  assert.equal(data.id, raw.id);
  assert.equal(data.sleeping, false);
  assert.equal(data.hz, raw.output_hz);
  assert.deepEqual(data.columns, ['height_mm', 'clockwise_turns']);
  assert.deepEqual(data.bodies.map(b => b.name), raw.bodies.filter(b => b.motion === 'dynamic').map(b => b.name));
  for (const { name, samples } of data.bodies) {
    assert.equal(samples.length, Math.round(raw.duration * raw.output_hz) + 1);
    assert.deepEqual(samples[0], [200, 0]);
    const lead = raw.checks.find(c => c.body === name && c.type === 'screw_lead');
    if (lead) {
      const travel = samples.filter(([z]) => z < lead.z_enter * 1000 && z > lead.z_exit * 1000);
      assert.ok(travel.length > 100);
      const [z0, t0] = travel[0];
      for (const [z, t] of travel) {
        assert.ok(Math.abs((z - z0) / 1000 + lead.pitch * (t - t0)) <= lead.max);
      }
      assert.ok(Math.abs(samples.at(-1)[0] - 78) < 0.05);
    } else {
      assert.equal(name, 'nut_held');
      assert.ok(samples.every(([z, t]) => z > 198 && Math.abs(t) < 0.01));
    }
  }
});
