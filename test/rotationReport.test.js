import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { measureDrift, rotationSweep } from '../scripts/rotation_report.mjs';
import { projectTop } from '../web/benchmarks/rotation.js';

const data = JSON.parse(fs.readFileSync('web/benchmarks/rotation.json', 'utf8'));

test('Spin drift uses world angular momentum and retains reversals between frames', () => {
  const bodies = [{ name: 'top', m: 0, qPrincipal: [1, 0, 0, 0], eigInertia: [1, 2, 3] }];
  const make = w => new Float64Array([0,0,0, 1,0,0,0, 0,0,0, w,0,0]);
  const trajectory = frames => ({
    raw: { duration: 1, output_hz: 2 }, times: [0, 0.5, 1], bodies, framesFrom: () => frames,
  });
  const [row] = measureDrift(trajectory([make(2), make(-3), make(2)]));
  assert.equal(row.momentum, 2.5);
  assert.equal(row.energy, 1.25);
  assert.equal(row.peak_spin, 3);
  assert.throws(() => measureDrift(trajectory([make(2), make(NaN), make(2)])));
  assert.throws(() => measureDrift(trajectory([make(2), make(2)])));
});

test('Published spin groups match the sweep and bound each body separately', () => {
  const { bodies, duration, dt, output_hz } = rotationSweep();
  assert.equal(data.sleeping, false);
  assert.equal(data.bodies, data.dimensions.length * data.rates.length * data.spins.length);
  assert.deepEqual([data.seconds, data.hz, data.output_hz], [duration, 1 / dt, output_hz]);
  for (const key of ['baseline', 'candidate']) {
    const rows = data.runs[key];
    assert.equal(rows.length, data.bodies);
    assert.deepEqual(rows.map(row => row.name), bodies.map(body => body.name));
    for (const row of rows) {
      assert.ok(row.peak_spin > 0 && Number.isFinite(row.peak_spin));
      assert.ok(row.inertia_ratio >= 1 && row.energy >= 0 && row.momentum >= 0);
      if (key === 'candidate') assert.ok(row.energy < 0.0001 && row.momentum < 0.0001, row.name);
    }
  }
});

test('The replay follows the stored axes through the flip, independent of quaternion sign', () => {
  const { axes, half, frames, hz } = data.replay;
  const scene = JSON.parse(fs.readFileSync('examples/free_tops.json', 'utf8'));
  assert.deepEqual(axes, scene.bodies.map(b => b.name));
  assert.equal(hz, scene.output_hz);
  assert.equal(frames.length, hz * scene.duration + 1);
  let crossings = 0, previous = 0;
  for (const frame of frames) {
    assert.equal(frame.length, 3);
    for (const [i, q] of frame.entries()) {
      const { angle, faces, tip } = projectTop(q, i, half);
      assert.ok(Number.isFinite(angle));
      assert.equal(projectTop(q.map(x => -x), i, half).angle, angle);
      assert.ok([...faces.flatMap(f => f.points.flat()), ...tip].every(x => Math.abs(x) <= 120));
      if (i === 1) {
        if (previous < 90 && angle >= 90) crossings++;
        previous = angle;
      } else assert.ok(angle < 4);
    }
  }
  assert.equal(crossings, 1);
  assert.ok(previous > 179);
});
