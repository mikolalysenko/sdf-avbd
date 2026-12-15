import assert from 'node:assert/strict';
import test from 'node:test';
import { matVec, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const radius = 0.018;

function chain(n, tipMass, pinned) {
  const bodies = Array.from({ length: n }, (_, i) => ({
    name: 'link' + i, shape: 'bead', mass: i === n - 1 ? tipMass : 1, pos: [i * 0.05, 0.04, 0],
    vel: i < n - 1 ? [0, 0, 0] : pinned ? [0, 0, -0.5] : [0.5, 0, 0],
  }));
  const joints = [];
  for (let i = pinned ? 0 : 1; i < n; i++) {
    const a = i ? bodies[i - 1].name : null, b = bodies[i].name;
    const pa = i ? [0.025, 0, 0] : [-0.025, 0.04, 0], pb = [-0.025, 0, 0];
    // Reverse alternate links, including the world attachment.
    joints.push(i & 1 ? { type: 'ball', a, b, pa, pb } : { type: 'ball', a: b, b: a, pa: pb, pb: pa });
  }
  return new ScenarioData({
    format: 'sdp-scenario-2', id: 'ball_chain', dt: 1 / 240, duration: 2, output_hz: pinned ? 15 : 240,
    gravity: [0, 0, pinned ? -9.81 : 0], shapes: { bead: { type: 'sphere', r: radius } }, bodies, joints, checks: [],
  });
}

function checkAnchors(scene, poses) {
  const anchor = (i, x) => {
    if (i < 0) return x;
    const base = 16 * i;
    const arm = matVec(quatToMat(poses.subarray(base + 8, base + 12)), x);
    return arm.map((v, j) => poses[base + j] + poses[base + 4 + j] + v);
  };
  for (const j of scene.joints) {
    const a = anchor(j.aGpuIdx, j.pa);
    const b = anchor(j.bGpuIdx, j.pb);
    const gap = Math.hypot(...a.map((x, k) => x - b[k]));
    assert.ok(gap < 2e-6, `joint opened by ${gap} m`);
  }
}

test('Parallel ball chain projection stays passive at a 100,000,000 to 1 tip mass ratio', async () => {
  const { device } = await initWebGPU();
  const mass = 1e8;
  const scene = chain(33, mass, true);
  for (const options of [{}, { fuseMax: 0 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.ok(engine.treeStorage.ballChains);
      let minHeight = 0;
      for (let frame = 0; frame < 20; frame++) {
        await engine.stepBatch(scene.stepsPerFrame);
        const { poses, vels } = await engine.readState();
        checkAnchors(scene, poses);
        let energy = 0;
        for (const b of scene.bodies) {
          const p = b.gpuIndex * 16, v = b.gpuIndex * 12;
          const height = poses[p + 2] + poses[p + 6];
          const speed = Math.hypot(...vels.subarray(v, v + 3));
          const spin = Math.hypot(...vels.subarray(v + 4, v + 7));
          energy += b.mass * (9.81 * height + 0.5 * speed ** 2 + 0.2 * (radius * spin) ** 2);
          if (b.mass === mass) minHeight = Math.min(minHeight, height);
        }
        assert.ok(energy <= 0.125 * mass * 1.001, `energy ${energy} J at frame ${frame + 1}`);
      }
      assert.ok(minHeight < -1, 'heavy tip should swing below the pivot');
    } finally {
      engine.destroy();
    }
  }
});

test('An axial impulse on a free chain produces a common velocity and conserves momentum', async () => {
  const { device } = await initWebGPU();
  const mass = 1000;
  // Cross the subgroup boundary with a full and a partial last pair.
  for (const n of [32, 63, 64]) {
    const scene = chain(n, mass, false);
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(1);
      const { poses, vels } = await engine.readState();
      checkAnchors(scene, poses);
      const expected = 0.5 * mass / (mass + n - 1);
      let momentum = 0;
      for (const b of scene.bodies) {
        const v = vels[b.gpuIndex * 12];
        assert.ok(Math.abs(v - expected) < 0.001, `link speed ${v} m/s`);
        momentum += b.mass * v;
      }
      assert.ok(Math.abs(momentum - 0.5 * mass) < 0.005, `momentum ${momentum}`);
    } finally {
      engine.destroy();
    }
  }
});

test('A closed support and a ball path leave a free body in flight until it lands', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'mixed_path', dt: 1 / 240, duration: 0.15, output_hz: 20,
    gravity: [0, 0, -9.81], checks: [], shapes: { bead: { type: 'sphere', r: radius } },
    bodies: [
      { name: 'a', shape: 'bead', mass: 1, pos: [0, 0, 0] },
      { name: 'b', shape: 'bead', mass: 1, pos: [0.05, 0, 0] },
      { name: 'base', motion: 'static', shape: { type: 'box', half: [0.25, 0.1, 0.04] }, pos: [0.5, 0, -0.04] },
      { name: 'load', shape: { type: 'box', half: [0.04, 0.04, 0.04] }, mass: 2, pos: [0.4, 0, 0.04] },
      { name: 'drop', shape: 'bead', mass: 1, pos: [0.6, 0, 0.07] },
    ],
    joints: [
      { type: 'ball', a: null, b: 'a', pa: [-0.025, 0, 0], pb: [-0.025, 0, 0] },
      { type: 'ball', a: 'a', b: 'b', pa: [0.025, 0, 0], pb: [-0.025, 0, 0] },
    ],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.treeStorage.ballChains && engine.mixedSupport);
    const drop = scene.byName.get('drop').gpuIndex;
    for (let frame = 1; frame <= 3; frame++) {
      await engine.stepBatch(scene.stepsPerFrame);
      const { poses, vels } = await engine.readState();
      checkAnchors(scene, poses);
      const z = i => poses[16*i + 2] + poses[16*i + 6];
      assert.ok(Math.abs(z(scene.byName.get('load').gpuIndex) - 0.04) < 1e-6);
      if (frame === 1) assert.ok(Math.abs(vels[12*drop + 2] + 9.81 / 20) < 1e-5);
      if (frame === 3) assert.ok(Math.abs(z(drop) - radius) < 0.001, `landed at ${z(drop)} m`);
    }
  } finally {
    engine.destroy();
  }
});

test('An isolated path resumes coupled sweeps on impact with a shelf', async () => {
  const { device } = await initWebGPU();
  const bodies = Array.from({ length: 8 }, (_, i) => ({
    name: 'link' + i, shape: { type: 'sphere', r: radius }, mass: 1, pos: [0.05 * i, 0, 0.05],
  }));
  const joints = bodies.slice(1).map((b, i) => ({
    type: 'ball', a: bodies[i].name, b: b.name, pa: [0.025, 0, 0], pb: [-0.025, 0, 0],
  }));
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'chain_impact', dt: 1 / 240, duration: 0.15, output_hz: 20, gravity: [0, 0, -9.81],
    shapes: {}, joints, checks: [],
    bodies: [...bodies, {
      name: 'shelf', motion: 'static', shape: { type: 'box', half: [0.08, 0.1, 0.04] }, pos: [0.3, 0, -0.04],
    }],
  });
  for (const options of [{}, { fuseMax: 0 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.ok(engine.treeStorage.ballChains);
      for (let frame = 1; frame <= 3; frame++) {
        await engine.stepBatch(scene.stepsPerFrame);
        const { poses } = await engine.readState();
        checkAnchors(scene, poses);
        const graph = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, 128 * 4));
        const count = graph.slice(16, 16 + engine.activeColors).reduce((a, b) => a + b, 0);
        if (frame === 1) assert.equal(count, 0);
        else assert.ok(count > 0 && count < bodies.length);
        const height = name => {
          const i = scene.byName.get(name).gpuIndex * 16;
          return poses[i + 2] + poses[i + 6];
        };
        if (frame === 3) {
          assert.ok(height('link0') < 0, 'unsupported end must fall');
          assert.ok(height('link7') >= radius - 0.001, 'shelf must catch the far end');
        }
      }
    } finally {
      engine.destroy();
    }
  }
});
