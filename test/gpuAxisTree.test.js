import assert from 'node:assert/strict';
import test from 'node:test';
import { matVec, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const radius = 0.016;
const axis = [0, 1, 0];
function mechanism(n, mass, type, free = false) {
  const bodies = Array.from({ length: n }, (_, i) => ({
    name: 'b' + i, shape: 'bead', mass: i === n - 1 ? mass : 1, pos: [i * 0.05, 0, 0],
    vel: i === n - 1 ? [0.4, 0, -0.15] : [0, 0, 0],
    omega: i === n - 1 ? [0.01, 1, 0] : [0, 0, 0],
  }));
  const joints = [];
  for (let i = +free; i < n; i++) {
    const a = i ? bodies[i - 1].name : null, b = bodies[i].name;
    const x = type === 'hinge' ? -0.025 : 0;
    const pa = [x + (i ? 0.05 : 0), 0, 0], pb = [x, 0, 0];
    joints.push({ type, axis_a: axis, axis_b: axis, ...(i & 1 ? { a, b, pa, pb } : { a: b, b: a, pa: pb, pb: pa }) });
  }
  return new ScenarioData({
    format: 'sdp-scenario-2', id: 'axis_tree', dt: 1 / 240, duration: 5, output_hz: 15,
    gravity: [0, 0, free ? 0 : -9.81], shapes: { bead: { type: 'sphere', r: radius } }, bodies, joints, checks: [],
  });
}

function checkAnchors(scene, poses) {
  function anchor(i, r) {
    if (i < 0) return r;
    const o = i * 16;
    return matVec(quatToMat(poses.subarray(o + 8, o + 12)), r).map((x, j) => x + poses[o + j] + poses[o + j + 4]);
  }
  for (const j of scene.joints) {
    const a = anchor(j.aGpuIdx, j.pa), b = anchor(j.bGpuIdx, j.pb);
    const gap = Math.hypot(...a.map((x, i) => x - b[i]));
    assert.ok(gap < 2e-6, 'anchor error ' + gap);
  }
}

test('A heavy tip swings on a long alternating hinge path without gaining energy', async () => {
  const { device } = await initWebGPU();
  for (const [n, mass, options] of [[64, 1e6, {}], [32, 1e8, { fuseMax: 0 }]]) {
    const scene = mechanism(n, mass, 'hinge');
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.ok(engine.treeStorage.axisTrees);
      assert.ok(engine.needsIslands);
      assert.equal(!!engine.fuseSmall, !('fuseMax' in options));
      let last = 0.5 * (0.4 ** 2 + 0.15 ** 2) + 0.2 * radius ** 2 * (1 + 0.01 ** 2);
      let low = 0;
      for (let frame = 0; frame < 75; ++frame) {
        await engine.stepBatch(16);
        const { poses, vels } = await engine.readState();
        checkAnchors(scene, poses);
        let energy = 0;
        for (const b of scene.bodies) {
          const i = b.gpuIndex, p = 16 * i, v = 12 * i;
          const z = poses[p + 2] + poses[p + 6];
          const speed = Math.hypot(...vels.subarray(v, v + 3));
          const spin = Math.hypot(...vels.subarray(v + 4, v + 7));
          energy += (b.mass / mass) * (9.81 * z + speed ** 2 / 2 + 0.2 * (spin * radius) ** 2);
          if (b.mass === mass) low = Math.min(low, z);
        }
        assert.ok(energy <= last + 5e-4, 'energy per tip mass rose from ' + last + ' to ' + energy);
        last = energy;
      }
      assert.ok(low < -0.95 * (n - 0.5) * 0.05, 'tip must pass below the pivot');
    } finally {
      engine.destroy();
    }
  }
});

test('A transverse impact on a reversed slider cannot launch its light parent along the rail', async () => {
  const { device } = await initWebGPU();
  const scene = mechanism(7, 1e8, 'slider');
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(240);
    const { poses, vels } = await engine.readState();
    checkAnchors(scene, poses);
    for (const b of scene.bodies) {
      const v = 12 * b.gpuIndex;
      assert.ok(Math.hypot(...vels.subarray(v, v + 3)) < 1e-5);
    }
  } finally {
    engine.destroy();
  }
});

test('A free welded tree conserves the momentum of an off-centre impulse', async () => {
  const { device } = await initWebGPU();
  const scene = mechanism(7, 1000, 'weld', true);
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(240);
    const { poses, vels } = await engine.readState();
    checkAnchors(scene, poses);
    for (const [k, target] of [400, 0, -150].entries()) {
      const p = scene.bodies.reduce((s, b) => s + b.mass * vels[12 * b.gpuIndex + k], 0);
      assert.ok(Math.abs(p - target) < 0.01, 'linear momentum ' + p + ' vs ' + target);
    }
  } finally {
    engine.destroy();
  }
});

test('Slider drives respect the effort bound, target speed and free-pair momentum', async () => {
  const { device } = await initWebGPU();
  for (const anchored of [false, true]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'driven_rail', dt: 1 / 240, duration: 1, output_hz: 30,
      gravity: [0, 0, 0], shapes: { bead: { type: 'sphere', r: radius } },
      bodies: [
        ...(anchored ? [] : [{ name: 'a', shape: 'bead', pos: [0, 0, 0], mass: 1 }]),
        { name: 'b', shape: 'bead', pos: [0, 0.1, 0], mass: 2 },
      ],
      joints: [{
        type: 'slider', a: anchored ? null : 'a', b: 'b', axis_a: axis,
        pa: [0, 0.1, 0], pb: [0, 0, 0], motor: { target_rate: 0.25, max_effort: 1 },
      }], checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      for (let i = 1; i <= 30; i++) {
        await engine.stepBatch(8);
        const { vels } = await engine.readState();
        const va = anchored ? 0 : vels[1];
        const vb = vels[anchored ? 1 : 13];
        if (!anchored) assert.ok(Math.abs(va + 2 * vb) < 1e-5, 'momentum ' + (va + 2 * vb) + ' frame ' + i);
        const expected = Math.min(0.25, (anchored ? 0.5 : 1.5) * i / 30);
        assert.ok(Math.abs((vb - va) - expected) < 0.005, 'rail speed ' + (vb - va) + ' vs ' + expected);
      }
    } finally {
      engine.destroy();
    }
  }
});
