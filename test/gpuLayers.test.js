import { withBystanders } from '../scripts/bystanders.mjs';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { axisAngleQuat, matTVec, matVec, quatMul, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const half = [0.035, 0.039, 0.028], round = 0.001;
const core = half.map(x => x - round);

test('A sheared contact on two creases settles with independent bodies in other workgroups', async () => {
  const raw = withBystanders(JSON.parse(readFileSync('scenarios/01_crossed_lenses.json', 'utf8')), 300);
  const scene = new ScenarioData(raw);
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(scene.totalSteps - scene.stepsPerFrame);
    const previous = await engine.readState();
    await engine.stepBatch(scene.stepsPerFrame);
    const { poses, vels } = await engine.readState();
    let speed2 = 0, change2 = 0;
    for (const [name, min] of [['bridge_lens', 0.12], ['cap_lens', 0.21]]) {
      const b = scene.byName.get(name);
      const i = 16 * b.gpuIndex, j = 12 * b.gpuIndex;
      const arm = p => matVec(quatToMat(p.subarray(i + 8, i + 12)), b.comRef);
      const now = arm(poses), before = arm(previous.poses);
      assert.ok(poses[i + 2] + poses[i + 6] + now[2] >= min, name + ' lost support');
      for (let k = 0; k < 3; k++) {
        const a = (k + 1) % 3, c = (k + 2) % 3;
        speed2 += (vels[j + k] + vels[j + 4 + a] * now[c] - vels[j + 4 + c] * now[a]) ** 2;
        const d = poses[i + k] - previous.poses[i + k] + poses[i + 4 + k] - previous.poses[i + 4 + k];
        change2 += ((d + now[k] - before[k]) * raw.output_hz) ** 2;
      }
    }
    assert.ok(Math.sqrt(Math.max(speed2, change2) / 2) < 0.004, 'motion persisted after shear');
  } finally {
    engine.destroy();
  }
});

test('Interlocking ledges support recessed bars and stay engaged through impact', async () => {
  const raw = JSON.parse(readFileSync('examples/burr_puzzle_three_ways.json', 'utf8'));
  const scene = new ScenarioData(raw);
  const { device } = await initWebGPU();
  const bar = scene.byName.get('untouched_3');
  const support = scene.byName.get('untouched_5');
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    function frame(poses, b) {
      const i = 16 * b.gpuIndex;
      const p = [0, 1, 2].map(k => poses[i + k] + poses[i + k + 4]);
      return { p, R: quatToMat(poses.subarray(i + 8, i + 12)) };
    }
    // Track the ledge while the load settles. Checking only the final
    // frame can miss a change of the supporting edge during the fall.
    const [hx, hy, hz] = bar.bboxHalf;
    const face = [];
    for (let y = -12; y <= 12; y++) {
      for (let z = -37; z <= 37; z++) {
        const local = [-hx, y * hy / 12, z * hz / 37];
        if (Math.abs(bar.shape.sdfPoint(...local)) <= 1e-9) face.push(local);
      }
    }
    const pairs = [];
    const distance = (p, q) => Math.hypot(...p.map((x, i) => x - q[i]));
    for (const group of ['untouched', 'struck', 'thrown']) {
      const pieces = Array.from({ length: 6 }, (_, i) => scene.byName.get(group + '_' + i));
      for (const [i, a] of pieces.entries()) {
        for (const b of pieces.slice(0, i)) pairs.push([a, b, distance(a.pos0, b.pos0)]);
      }
    }
    let recorded = 0;
    while (recorded < scene.nFrames - 1) {
      const count = Math.min(scene.nFrames - 1 - recorded, engine.framesPerRead);
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, poses => {
        // Impacts can spread the pieces and close the gaps again
        // between successive checks of the supporting material face.
        recorded++;
        for (const [a, b, rest] of pairs) {
          const change = distance(frame(poses, a).p, frame(poses, b).p) - rest;
          assert.ok(Math.abs(change) < 0.0061, `${a.name} to ${b.name} moved ${change} m at frame ${recorded}`);
        }
        if (recorded % 30 !== 0) return;
        const a = frame(poses, bar), b = frame(poses, support);
        let deepest = -Infinity;
        for (const local of face) {
          const d = matVec(a.R, local).map((x, i) => x + a.p[i] - b.p[i]);
          deepest = Math.max(deepest, -support.shape.sdfPoint(...matTVec(b.R, d)));
        }
        assert.ok(Math.abs(deepest) < 0.0006, `ledge penetration ${deepest} at frame ${recorded}`);
      });
    }
    assert.equal(recorded, scene.nFrames - 1);
  } finally {
    engine.destroy();
  }
});

test('Loaded columns stop creeping after the initial gaps close', async () => {
  // Take the porous material and staggered layout, without a projectile.
  // Keep the stack twenty layers high so the base carries the full load.
  const raw = JSON.parse(readFileSync('scenarios/14_gyroid_stack_100k.json', 'utf8'));
  const grid = raw.bodies.find(b => b.generator === 'grid_3d');
  const scene = new ScenarioData({
    ...raw, id: 'columns', duration: 0.5, output_hz: 10, checks: [],
    bodies: [raw.bodies[0], { ...grid, count: [36, 48, 20], origin: [2.3, -2.4, grid.origin[2]] }],
  });
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    for (let frame = 1; frame <= 5; frame++) {
      await engine.stepBatch(scene.stepsPerFrame);
      if (frame < 3) continue;
      const { poses, vels } = await engine.readState();
      let total = 0, peak = 0;
      for (const body of scene.dynamicInScenarioOrder) {
        const i = 16 * body.gpuIndex, j = 12 * body.gpuIndex;
        const dz = body.pos0[2] - poses[i + 2] - poses[i + 6];
        assert.ok(dz > -0.001 && dz < 0.02, 'column height at ' + body.name);
        const speed = Math.hypot(vels[j], vels[j + 1], vels[j + 2]) +
          body.boundingRadius * Math.hypot(vels[j + 4], vels[j + 5], vels[j + 6]);
        total += speed;
        peak = Math.max(peak, speed);
      }
      const mean = total / scene.numDynamic;
      assert.ok(mean < 0.0002 && peak < 0.02, `frame ${frame}, mean ${mean}, peak ${peak} m/s`);
    }
  } finally {
    engine.destroy();
  }
});

test('Widely separated landings do not subdivide a quiet column', async () => {
  const { device } = await initWebGPU();
  const bodies = [];
  for (const [i, z] of [0, 50].entries()) {
    const x = i * 40;
    bodies.push({ name: 'base' + i, motion: 'static', shape: 'base', pos: [x, 0, z - 0.1] });
    bodies.push({ name: 'load' + i, mass: 1, shape: 'tile', pos: [x, 0, z + half[2]] });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'separate_levels', dt: 1 / 240, output_hz: 30, duration: 0.1,
    shapes: { tile: { type: 'box', half, round }, base: { type: 'box', half: [1, 1, 0.1] } },
    gravity: [0, 0, -9.81], bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.equal(engine.substeps, 1);
    await engine.stepBatch(scene.totalSteps);
    const { poses } = await engine.readState();
    for (const b of scene.dynamicInScenarioOrder) {
      const i = 16 * b.gpuIndex;
      assert.ok(Math.abs(poses[i + 2] + poses[i + 6] - b.pos0[2]) < 1e-5, b.name);
    }
  } finally {
    engine.destroy();
  }
});

// Check intrusion independently of the solver's contacts. Each point
// in the inset box carries an inscribed ball of the rounding radius.
function overlap(a, b) {
  const d = a.pos.map((x, i) => x - b.pos[i]);
  if (Math.hypot(...d) > 2 * Math.hypot(...half)) return 0;
  let worst = 0;
  for (let i = 0; i < 27; ++i) {
    const v = matVec(a.R, core.map((h, j) => h * (Math.floor(i / (3 ** j)) % 3 - 1)));
    const x = matTVec(b.R, v.map((y, j) => y + d[j]));
    const q = x.map((y, j) => Math.abs(y) - core[j]);
    const gap = Math.hypot(...q.map(y => Math.max(y, 0))) + Math.min(Math.max(...q), 0) - 2 * round;
    worst = Math.max(worst, -gap);
  }
  return worst;
}

async function measureLayers(device, { hz, yaw, mu = 0.5, kick = 0, offset = 0, mass = 1e6, duration = 1.5 }) {
  const bodies = [{ name: 'ground', pos: [0, 0, -0.12], motion: 'static', mu,
    shape: { type: 'box', half: [0.9, 0.7, 0.12] } }];
  for (const [i, angle] of yaw.entries()) {
    const top = i === yaw.length - 1;
    bodies.push({ name: 'block' + i, shape: 'tile', mass: top ? mass : 1, mu,
      quat: axisAngleQuat([0, 0, 1], angle), vel: [top ? kick : 0, 0, 0],
      pos: [top ? offset : 0, 0, half[2] * (2 * i + 1)] });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'eccentric_load', dt: 1 / hz, output_hz: hz, duration,
    shapes: { tile: { type: 'box', half, round } }, gravity: [0, 0, -9.81], bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  const initial = scene.dynamicInScenarioOrder.reduce((e, b) => e + 9.81 * b.mass * b.pos0[2], 0)
    + 0.5 * mass * kick ** 2;
  let step = 0, worst = 0, floor = 0, rise = 0, energy = initial, last;
  try {
    while (step < scene.totalSteps) {
      const n = Math.min(engine.framesPerRead, scene.totalSteps - step);
      await engine.stepBatch(n, 0);
      await engine.visitOutputFrames(0, n, (p, v) => {
        const previous = energy;
        energy = 0;
        const samples = [];
        for (const b of scene.dynamicInScenarioOrder) {
          const i = b.gpuIndex * 16, j = b.gpuIndex * 12;
          const pos = half.map((_, a) => p[i + a] + p[i + a + 4]);
          const q = p.subarray(i + 8, i + 12);
          const R = quatToMat(q);
          const omega = matTVec(quatToMat(quatMul(q, b.qPrincipal)), v.subarray(j + 4, j + 7));
          const speed = Math.hypot(...v.subarray(j, j + 3));
          energy += b.mass * (9.81 * pos[2] + 0.5 * speed ** 2)
            + 0.5 * b.eigInertia.reduce((sum, inertia, a) => sum + inertia * omega[a] ** 2, 0);
          floor = Math.max(floor, round + core.reduce((z, h, a) => z + h * Math.abs(R[6 + a]), 0) - pos[2]);
          const sample = { pos, R };
          for (const other of samples) worst = Math.max(worst, overlap(sample, other), overlap(other, sample));
          samples.push(sample);
          last = pos;
        }
        rise = Math.max(rise, (energy - previous) / initial);
        ++step;
      });
    }
  } finally {
    engine.destroy();
  }
  assert.equal(step, scene.totalSteps);
  return { worst, floor, rise, last };
}

test('A sliding load transmits pressure through rotated layers without crushing them', async () => {
  const { device } = await initWebGPU();
  for (const hz of [30, 120, 240]) {
    const stats = await measureLayers(device, { hz, yaw: [0.74, 1.16, 1.58, 2.21], kick: 0.35 });
    assert.ok(stats.worst < 0.002, `${hz} Hz overlap ${stats.worst} m`);
    assert.ok(stats.floor < 0.0001, `${hz} Hz floor penetration ${stats.floor} m`);
    assert.ok(stats.rise < 2e-6, `${hz} Hz energy increase ${stats.rise}`);
    assert.ok(stats.last[0] > 0.003, `${hz} Hz load did not slide`);
  }
});

test('An overhanging load releases without spending free sliding energy on lift', async () => {
  const { device } = await initWebGPU();
  for (const [mu, count, shift] of [[0, 2, 1.9], [0.5, 4, 1.3]]) {
    const stats = await measureLayers(device, { hz: 120, mu, yaw: Array(count).fill(0), offset: shift * half[0] });
    assert.ok(stats.last[2] < 0.055, `load held at ${stats.last[2]} m`);
    assert.ok(stats.rise < 2e-6, `gained ${stats.rise} of initial energy in one step`);
  }
});
