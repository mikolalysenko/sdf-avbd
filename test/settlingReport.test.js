import assert from 'node:assert/strict';
import test from 'node:test';
import { measureRest } from '../scripts/settling_report.mjs';

const block = { name: 'block', boundingRadius: 0.04, m: 0 };
function frame(x = 0, angle = 0, v = 0, w = 0) {
  return [x, 0, 0, Math.cos(angle / 2), 0, 0, Math.sin(angle / 2), v, 0, 0, 0, 0, w];
}

test('Settling measures a round trip and treats opposite quaternion signs as the same pose', () => {
  const poses = [frame(), frame(0.001, Math.PI / 3), frame(), frame(0, 2 * Math.PI)];
  const { quiet, worst, travel_bound_mm: travel } = measureRest([block], poses);
  assert.equal(quiet, 1);
  assert.equal(worst, 'block');
  // Two 1 mm translations and two 40 mm chords.
  assert.ok(Math.abs(travel.max - 82) < 1e-10);
  assert.equal(travel.p50, travel.max);
  const reversal = frame();
  reversal[3] = -1;
  assert.equal(measureRest([block], [frame(), reversal]).travel_bound_mm.max, 0);
});

test('Settling includes spin and intermediate speeds and reads past modal coordinates', () => {
  const bodies = [{ ...block, m: 2 }, block, { ...block, name: 'moving' },
    { ...block, name: 'spinning' }, { ...block, name: 'parked_0' }];
  const frames = [0, 1, 2].map(i => [
    ...frame(), 1, 2, 3, 4, ...frame(0, i * 1e-6), ...frame(0, 0, i === 1 ? 0.002 : 0),
    ...frame(0, 0, 0, 0.03), ...frame(),
  ]);
  const report = measureRest(bodies, frames, 'parked_');
  assert.equal(report.rigid, 3);
  assert.equal(report.quiet, 1);
  assert.ok(Math.abs(report.travel_bound_mm.max - 0.00008) < 1e-12);
  const moving = measureRest([block], [frame(), frame(0, 0, 1)]);
  assert.equal(moving.quiet, 0);
  assert.equal(moving.travel_bound_mm.max, null);
});

test('Peak speed includes moving bodies, excludes launchers and counts only strict excess', () => {
  const bodies = ['fast', 'slow', 'ammo_1'].map(name => ({ ...block, name }));
  const poses = [
    [...frame(0, 0, -0.2), ...frame(0, 0, 0.1), ...frame(0, 0, 7)],
    [...frame(0, 0, 0, 10), ...frame(0, 0, 0.1), ...frame(0, 0, 2)],
    [...frame(), ...frame(), ...frame()],
  ];
  const result = measureRest(bodies, poses, 'ammo_', 0.1);
  assert.equal(result.quiet, 0);
  assert.deepEqual(result.linear_speed.peaks, [
    { max_m_s: 0.2, fastest: 'fast', above: 1 },
    { max_m_s: 0.1, fastest: 'slow', above: 0 },
    { max_m_s: 0, fastest: null, above: 0 },
  ]);
  assert.ok(!measureRest(bodies, poses).linear_speed);
});

test('Settling rejects missing frames and invalid rigid states', () => {
  assert.throws(() => measureRest([block], [frame()]), /two output frames/);
  assert.throws(() => measureRest([block], [frame(), frame(NaN)]), /Invalid rigid state/);
  assert.throws(() => measureRest([block], [frame(), new Float32Array(13)]), /Invalid rigid state/);
  assert.throws(() => measureRest([block], [frame(), [...frame(), 0]]), /Unexpected frame size/);
});
