import assert from 'node:assert/strict';
import test from 'node:test';
import { axisAngleQuat, matVec, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

test('Opposite spins stop against twelve simultaneous contacts per bearing', async () => {
  const { device } = await initWebGPU();
  const bodies = [], joints = [];
  const stop = 0.17;
  for (const i of [0, 1]) {
    const name = 'bar' + i, sign = i ? -1 : 1;
    bodies.push({ name, shape: 'bar', mass: 1, pos: [i, 0, 0], omega: [0, 0, sign * 3], mu: 0 });
    joints.push({
      type: 'hinge', a: name, b: null, pa: [0, 0, 0], pb: [i, 0, 0], axis_a: [0, 0, 1], axis_b: [0, 0, 1],
    });
    // All twelve pegs touch the side of the bar at the same angle.
    const c = Math.cos(stop), s = Math.sin(stop);
    for (let k = 0; k < 12; k++) {
      const u = 0.04 + 0.007 * k;
      bodies.push({
        name: name + 'p' + k, motion: 'static', shape: 'peg', mu: 0,
        pos: [i + u * c - 0.012 * s, sign * (u * s + 0.012 * c), 0],
      });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'rotor_stops', duration: 0.25, dt: 1 / 480, output_hz: 60, gravity: [0, 0, 0],
    shapes: { bar: { type: 'box', half: [0.125, 0.009, 0.009] }, peg: { type: 'sphere', r: 0.003 } },
    bodies, joints, checks: [],
  });
  for (const options of [{}, { lanes: 1 }, { fuseMax: 0 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.ok(engine.worldHinges);
      await engine.stepBatch(120);
      const { poses, vels } = await engine.readState();
      for (const i of [0, 1]) {
        const j = scene.byName.get('bar' + i).gpuIndex;
        const angle = 2 * Math.atan2(poses[16 * j + 11], poses[16 * j + 8]);
        assert.ok(Math.abs(angle - (i ? -stop : stop)) < 0.001, `angle = ${angle}`);
        assert.ok(Math.abs(vels[12 * j + 6]) < 0.01);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A tilted off-centre bearing preserves the free spin with either endpoint fixed', async () => {
  const { device } = await initWebGPU();
  const axis = [0, 0.6, 0.8];
  const localAxis = [0, 0, 1];
  const pin = [0.02, 0, 0];
  const pivots = [[-0.75, 0, 0], [0.75, 0, 0]];
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'rotors', dt: 1 / 480, duration: 0.5, output_hz: 60, gravity: [0, 0, 0],
    shapes: { rotor: { type: 'sphere', r: 0.05 } },
    bodies: pivots.map(([x], i) => ({
      name: 'rotor' + i, shape: 'rotor', mass: 0.5, pos: [x - pin[0], 0, 0],
      quat: axisAngleQuat([1, 0, 0], -Math.asin(0.6)), omega: axis.map(v => 2 * v), vel: [0, -0.032, 0.024],
    })),
    joints: [
      { type: 'hinge', a: null, b: 'rotor0', pa: pivots[0], pb: pin, axis_a: axis, axis_b: localAxis },
      { type: 'hinge', a: 'rotor1', b: null, pa: pin, pb: pivots[1], axis_a: localAxis, axis_b: axis },
    ],
    checks: [],
  });
  for (const options of [{}, { fuseMax: 0 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.ok(engine.worldHinges);
      await engine.stepBatch(240);
      const { poses } = await engine.readState();
      for (const [i, pivot] of pivots.entries()) {
        const base = scene.byName.get('rotor' + i).gpuIndex * 16;
        const R = quatToMat(poses.subarray(base + 8, base + 12));
        const arm = matVec(R, pin);
        const err = pivot.map((x, j) => x - poses[base + j] - poses[base + 4 + j] - arm[j]);
        assert.ok(Math.hypot(...err) < 2e-7, 'bearing translated');
        assert.ok(Math.hypot(...matVec(R, localAxis).map((v, j) => v - axis[j])) < 2e-6, 'bearing tilted');
        // Half a second at 2 rad/s. Test the actual rotation too, so
        // freezing the body at its pivot cannot satisfy the test.
        const angle = Math.atan2(arm[1] * axis[2] - arm[2] * axis[1], arm[0]);
        assert.ok(Math.abs(angle - 1) < 0.005, `angle = ${angle}`);
      }
    } finally {
      engine.destroy();
    }
  }
});
