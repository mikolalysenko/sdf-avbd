import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { torqueReport } from '../scripts/torque_report.mjs';
import { appliedTorqueZ, torqueLabel } from '../web/demo/torque.js';

const read = name => JSON.parse(readFileSync(new URL('../' + name, import.meta.url), 'utf8'));

test('The last predictor midpoint selects one pulse at a reversal and sums overlapping loads', () => {
  const { pulses, substep_s: h } = read('web/benchmarks/torque.json');
  const torque = time => appliedTorqueZ(pulses, time, h);
  assert.equal(torque(0), 0);
  assert.equal(torque(1.5), -0.2);
  assert.equal(torque(1.5 + h), 0.2);
  assert.equal(torque(2.5), 0.2);
  assert.equal(torque(2.5 + h), -0.2);
  assert.equal(torque(4.75 + h), 0);
  assert.equal(appliedTorqueZ([...pulses, ...pulses], 2, h), 0.4);
  assert.equal(torqueLabel(torque(1.25)), '↻ −0.20 N·m');
  assert.equal(torqueLabel(torque(2)), '↺ +0.20 N·m');
});

test('The torque trace reads the metered body after deformable coordinates and rejects incomplete frames', () => {
  const raw = { id: 'test', output_hz: 2, dt: 0.25, duration: 0.5, demo: { z_torque_meter: 'moving' },
    forces: [{ body: 'moving', torque: [0, 0, 1] }, { body: 'other', torque: [0, 0, -1] }] };
  const stats = { total_steps: 2, substeps_per_step: 2, sleeping_enabled: false };
  const bodies = [{ name: 'other', m: 1 }, { name: 'moving', m: 0 }];
  const frame = new Float32Array(28);
  frame[17] = 0.05;
  frame[27] = -4 * Math.PI;
  const run = { raw, bodies, times: [0, 0.5], framesFrom: () => [frame, frame] };
  const trace = torqueReport(run, stats);
  assert.deepEqual(trace.samples, [[50, -2], [50, -2]]);
  assert.deepEqual(trace.pulses, [{ t0: 0, t1: 0.5, torque: [0, 0, 1] }]);
  assert.equal(trace.substep_s, 0.125);
  assert.throws(() => torqueReport({ ...run, times: [0, 0.25] }, stats));
  assert.throws(() => torqueReport({ ...run, framesFrom: () => [frame] }, stats));
  frame[27] = NaN;
  assert.throws(() => torqueReport(run, stats));
});

test('The reversing nut coasts after the clockwise pulse begins and seats again', () => {
  const { id, pulses, hz, samples } = read('web/benchmarks/torque.json');
  const scene = read('examples/' + id + '.json');
  assert.equal(samples.length, scene.duration * scene.output_hz + 1);
  assert.equal(hz, scene.output_hz);
  assert.deepEqual(pulses, scene.forces.map(({ t0, t1, torque }) => ({ t0, t1, torque })));
  const reverse = Math.round(pulses.at(-1).t0 * hz);
  const peak = Math.max(...samples.map(([height]) => height));
  assert.ok(samples[reverse + 1][1] > 0);
  assert.ok(samples.findIndex(([height]) => height === peak) > reverse + 1);
  assert.ok(peak > samples[reverse][0] + 10);
  assert.deepEqual(samples.at(-1), [78, 0]);
});
