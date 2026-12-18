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

test('A free bead spins a pinned bar in both small and large populations', async () => {
  const { device } = await initWebGPU();
  for (const count of [0, 256]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'bar', duration: 0.2, dt: 1 / 480, output_hz: 60, gravity: [0, 0, 0],
      shapes: { bar: { type: 'box', half: [0.125, 0.01, 0.01] }, bead: { type: 'sphere', r: 0.01 } },
      bodies: [
        { name: 'bar', shape: 'bar', mass: 1, pos: [0, 0, 0], mu: 0 },
        { name: 'bead', shape: 'bead', mass: 1, pos: [0.08, -0.1, 0], vel: [0, 1, 0], mu: 0 },
        ...Array.from({ length: count }, (_, i) => ({
          name: 'free' + i, shape: 'bead', mass: 1, pos: [1, 0.1 * (i % 16), 0.1 * (i >> 4)],
        })),
      ],
      joints: [{ type: 'hinge', a: 'bar', b: null, pa: [0, 0, 0], pb: [0, 0, 0],
        axis_a: [0, 0, 1], axis_b: [0, 0, 1] }],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      assert.ok(engine.worldHinges);
      await engine.stepBatch(96);
      const { poses, vels } = await engine.readState();
      const bar = scene.byName.get('bar').gpuIndex, bead = scene.byName.get('bead').gpuIndex;
      const p = 16 * bar;
      const angle = 2 * Math.atan2(poses[p + 11], poses[p + 8]);
      assert.ok(angle > 0.3 && angle < 1.2, `bar rotation = ${angle}`);
      for (let i = 0; i < 3; i++) assert.ok(Math.abs(poses[p + i] + poses[p + i + 4]) < 1e-7);
      assert.ok(vels[12 * bead + 1] < 0.85, 'the free body reacted to contact');
      assert.ok(vels[12 * bar + 6] > 2, 'the bearing allows rotation about the pin');
      // The pivot can exert a force but no moment about z. Both bodies
      // have unit mass. The square-section bar spins about a transverse
      // principal axis and the bead has isotropic inertia.
      const inertia = Math.max(...scene.bodies[bar].eigInertia);
      const sphereI = scene.bodies[bead].eigInertia[0];
      const omega = vels[12 * bar + 6];
      const [vx, vy, vz, , wx, wy, wz] = vels.subarray(12 * bead);
      const x = poses[16 * bead] + poses[16 * bead + 4];
      const y = poses[16 * bead + 1] + poses[16 * bead + 5];
      const momentum = inertia * omega + x * vy - y * vx + sphereI * wz;
      const twiceEnergy = inertia * omega ** 2 + vx ** 2 + vy ** 2 + vz ** 2 + sphereI * (wx ** 2 + wy ** 2 + wz ** 2);
      assert.ok(Math.abs(momentum - 0.08) < 0.0008, `axial momentum = ${momentum}`);
      assert.ok(twiceEnergy <= 1.0001, `energy ratio = ${twiceEnergy}`);
    } finally {
      engine.destroy();
    }
  }
});

test('Unloaded pendulums exchange gravity and kinetic energy on short and long steps', async () => {
  const { device } = await initWebGPU();
  const axis = [0, 1, 0], pin = [0, 0, 0.1];
  const angle = 0.65, radius = 0.02;
  const quat = axisAngleQuat(axis, angle);
  const origin = matVec(quatToMat(quat), pin);
  const pivots = [[-0.3, 0, 0], [0.3, 0, 0]];
  const initial = -9.81 * origin[2];
  for (const hz of [240, 30, 4]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'swing', dt: 1 / hz, duration: 4, output_hz: 2, gravity: [0, 0, -9.81],
      shapes: { weight: { type: 'sphere', r: radius } },
      bodies: pivots.map((p, i) => ({
        name: 'bob' + i, shape: 'weight', mass: 1, pos: p.map((x, j) => x - origin[j]), quat,
      })),
      joints: [
        { type: 'hinge', a: null, b: 'bob0', pa: pivots[0], pb: pin, axis_a: axis, axis_b: axis },
        { type: 'hinge', b: null, a: 'bob1', pb: pivots[1], pa: pin, axis_a: axis, axis_b: axis },
      ],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene, hz === 30 ? { fuseMax: 0 } : {});
    try {
      let peak = 0;
      for (let j = 0; j < 8; j++) {
        await engine.stepBatch(scene.stepsPerFrame);
        const { poses, vels } = await engine.readState();
        for (const b of scene.dynamicInScenarioOrder) {
          const i = b.gpuIndex;
          const z = poses[16 * i + 2] + poses[16 * i + 6];
          const speed = Math.hypot(...vels.slice(12 * i, 12 * i + 3));
          const spin = vels[12 * i + 5];
          const energy = 9.81 * z + 0.5 * (speed ** 2 + b.eigInertia[1] * spin ** 2);
          assert.ok(Math.abs(energy - initial) < 2e-5, 'energy drift at ' + hz + ' Hz: ' + (energy - initial));
          assert.ok(Math.abs(speed - pin[2] * Math.abs(spin)) < 1e-6);
          peak = Math.max(peak, speed);
        }
      }
      assert.ok(peak > 0.25, 'the pin must allow swinging');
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
