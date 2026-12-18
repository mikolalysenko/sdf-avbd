import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { axisAngleQuat, matTVec, matVec, quatMul, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const example = name => JSON.parse(fs.readFileSync(`examples/${name}.json`, 'utf8'));
const cross = ([x, y, z], [a, b, c]) => [y*c - z*b, z*a - x*c, x*b - y*a];
const add = (a, b) => a.map((x, i) => x + b[i]);
const diff = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

// Evaluate the momentum about a fixed origin near this pair. Summing
// over the scene can conceal equal and opposite errors in two pairs.
function budget(pair, poses, vels) {
  let P = [0, 0, 0], L = [0, 0, 0], K = 0;
  for (const b of pair) {
    const i = 16 * b.gpuIndex, j = 12 * b.gpuIndex;
    const q = poses.subarray(i + 8, i + 12);
    const arm = matVec(quatToMat(q), b.comRef);
    const r = arm.map((x, k) => x + poses[i+k] + poses[i+4+k] - pair[0].pos0[k]);
    const w = vels.subarray(j + 4, j + 7);
    const v = add(cross(w, arm), vels.subarray(j, j + 3));
    const axes = quatToMat(quatMul(q, b.qPrincipal));
    const spin = matVec(axes, matTVec(axes, w).map((x, k) => x * b.eigInertia[k]));
    const p = v.map(x => x * b.mass);
    P = add(P, p);
    L = add(L, add(spin, cross(r, p)));
    K += 0.5 * (dot(p, v) + dot(spin, w));
  }
  return { P, L, K };
}

test('Torque-free tops keep their energy and angular momentum across spin rates and inertias', async () => {
  const { device } = await initWebGPU();
  const shapes = {}, bodies = [];
  // Include a nearly singular inertia, an isotropic inertia and a
  // permutation of the axes. Each top is well clear of its neighbours.
  for (const half of [[0.1, 0.05, 0.02], [0.002, 0.08, 0.01], [0.1, 0.0001, 0.0003], [0.04, 0.04, 0.04]]) {
    const shape = 'bar' + bodies.length;
    shapes[shape] = { type: 'box', half };
    for (const rate of [1, 6, 100, 800]) {
      const quat = axisAngleQuat([0.6, 0, -0.8], 1.1);
      const omega = matVec(quatToMat(quat), [0.25 * rate, rate, 0.65 * rate]);
      bodies.push({ name: shape + '_' + rate, shape, omega, quat, pos: [bodies.length, 0, 0], mass: 1, motion: 'dynamic' });
    }
  }
  // An off-axis torque should give the full angular impulse, including
  // work on the top. Its applied direction is fixed in the world.
  const torque = [0.001, 0.003, -0.002];
  bodies.push({ ...bodies[1], name: 'driven', pos: [bodies.length, 0, 0] });
  for (const hz of [60, 240]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'tops', shapes, bodies, dt: 1 / hz, duration: 2, output_hz: 60,
      gravity: [0, 0, 0], forces: [{ body: 'driven', torque, t0: 0, t1: 1 }], checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
    try {
      const { poses, vels } = await engine.readState();
      const initial = scene.dynamicInScenarioOrder.map(b => budget([b], poses, vels));
      let frame = 1;
      const check = (p, v) => {
        for (const [i, b] of scene.dynamicInScenarioOrder.entries()) {
          const { L, K } = budget([b], p, v);
          const ref = initial[i], tag = b.name + ' at ' + hz + ' Hz, frame ' + frame;
          const driven = b.name === 'driven';
          const target = driven ? add(ref.L, torque.map(x => x * Math.min(1, frame / 60))) : ref.L;
          const error = Math.hypot(...diff(L, target)) / Math.hypot(...target);
          assert.ok(error < 1e-4, tag + ' relative angular momentum error ' + error);
          if (!driven) assert.ok(Math.abs(K / ref.K - 1) < 1e-4, tag + ' energy ratio ' + K / ref.K);
        }
        frame++;
      };
      while (frame < scene.nFrames) {
        const count = Math.min(engine.framesPerRead, scene.nFrames - frame);
        await engine.stepBatch(count * scene.stepsPerFrame, 0);
        await engine.visitOutputFrames(0, count, check);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('Symmetric free tops precess about the conserved momentum while spinning about their axis', async () => {
  const { device } = await initWebGPU();
  const quat = axisAngleQuat([2, -3, 1], 0.73);
  const omega = matVec(quatToMat(quat), [5, -12, 30]);
  const bodies = [0.0125, 0.2].map((h, i) => ({
    name: 'top' + i, mass: 1, shape: { type: 'box', half: [0.05, 0.05, h] },
    quat, omega, pos: [i, 0, 0], motion: 'dynamic',
  }));
  const scene = new ScenarioData({
    id: 'symmetric_tops', format: 'sdp-scenario-2', shapes: {}, bodies,
    duration: 2, dt: 1 / 60, output_hz: 60, gravity: [0, 0, 0], checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    let frame = 0;
    while (frame < scene.totalSteps) {
      const n = Math.min(engine.framesPerRead, scene.totalSteps - frame);
      await engine.stepBatch(n, 0);
      await engine.visitOutputFrames(0, n, (poses, vels) => {
        const t = ++frame / 60;
        for (const [i, b] of bodies.entries()) {
          const h = b.shape.half[2];
          // C/A for a box with two equal sides. In world axes both
          // omega and the symmetry axis turn at L/A. The body itself
          // has another spin about local z at (1 - C/A) omega_z.
          const ratio = 2 * 0.05 ** 2 / (0.05 ** 2 + h ** 2);
          const precession = matVec(quatToMat(quat), [5, -12, 30 * ratio]);
          const turn = axisAngleQuat(precession, t * Math.hypot(...precession));
          const spin = axisAngleQuat([0, 0, 1], t * (1 - ratio) * 30);
          const q = quatMul(turn, quatMul(quat, spin));
          const idx = scene.byName.get(b.name).gpuIndex;
          const got = poses.subarray(idx * 16 + 8, idx * 16 + 12);
          const w = vels.subarray(idx * 12 + 4, idx * 12 + 7);
          const angle = 2 * Math.min(Math.hypot(...diff(q, got)), Math.hypot(...add(q, got)));
          const error = Math.hypot(...diff(matVec(quatToMat(turn), omega), w));
          assert.ok(angle < 5e-4, `top ${i}, frame ${frame}, rotation error ${angle} rad`);
          assert.ok(error < 0.005, `top ${i}, frame ${frame}, spin error ${error} rad/s`);
        }
      });
    }
  } finally {
    engine.destroy();
  }
});

test('Each free pair preserves its momenta through impact and sustained sliding', async () => {
  const { device } = await initWebGPU();
  for (const name of ['ring_raceways', 'lobed_rotors']) {
    const scene = new ScenarioData(example(name));
    const bodies = scene.dynamicInScenarioOrder;
    const pairs = bodies.filter((_, i) => !(i & 1)).map((b, i) => [b, bodies[2*i + 1]]);
    for (const smallBook of [true, false]) {
      const engine = await GpuSdfEngine.create(device, scene, { smallBook, batchOutputFrames: true });
      try {
        const { poses, vels } = await engine.readState();
        const initial = pairs.map(p => budget(p, poses, vels));
        const check = (poses, vels) => {
          for (const [i, pair] of pairs.entries()) {
            const { P, L, K } = budget(pair, poses, vels);
            const ref = initial[i];
            const tag = name + ' pair ' + i;
            const dp = Math.hypot(...diff(P, ref.P));
            const dl = Math.hypot(...diff(L, ref.L));
            assert.ok(dp < 1e-6, tag + ' momentum drift ' + dp);
            assert.ok(dl < 2e-5, tag + ' angular momentum drift ' + dl);
            assert.ok(K <= ref.K + 1e-6, tag + ' gained ' + (K - ref.K) + ' J');
            if (name === 'ring_raceways') assert.ok(K >= 0.98 * ref.K, tag + ' retained ' + K/ref.K);
          }
        };
        for (let first = 1; first < scene.nFrames; ) {
          const count = Math.min(engine.framesPerRead, scene.nFrames - first);
          await engine.stepBatch(count * scene.stepsPerFrame, 0);
          await engine.visitOutputFrames(0, count, check);
          first += count;
        }
      } finally {
        engine.destroy();
      }
    }
  }
});

test('Every instance of a wide frictionless interlock finds the same opposing ridges', async () => {
  const { device } = await initWebGPU();
  const raw = example('gyroid_interlock_array_1296');
  const q = axisAngleQuat([0, 0.6, 0.8], 0.89);
  const rot = quatToMat(q);
  for (const b of raw.bodies) {
    b.spacing = [0.68, 0.68, 1];
    b.origin = [-11.769, -12.009, 1.451];
    b.quat = q;
    b.vel = matVec(rot, b.vel);
  }
  const scene = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(scene.totalSteps);
    const { poses, vels } = await engine.readState();
    let sum = 0;
    for (const b of scene.dynamicInScenarioOrder) {
      const i = 16 * b.gpuIndex, j = 12 * b.gpuIndex;
      const dx = b.pos0.map((x, k) => poses[i+k] + poses[i+4+k] - x);
      // Both members stop together. The heavier one travels
      // 2/3 as far by conservation of the centre of mass.
      const travel = matTVec(rot, dx)[0];
      const expected = 0.00927271 * matTVec(rot, b.vel0)[0] / 0.0121243557;
      assert.ok(Math.abs(travel - expected) <= 0.0003, b.name + ' travelled ' + travel);
      sum += dot(vels.subarray(j, j + 3), vels.subarray(j, j + 3));
    }
    assert.ok(Math.sqrt(sum / scene.numDynamic) < 0.001);
  } finally {
    engine.destroy();
  }
});
