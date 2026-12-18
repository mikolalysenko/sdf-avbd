import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { matTVec, quatMul, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

test('A secondary impact reaches a fixed support only where collisions are enabled', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120;
  const half = [0.035, 0.039, 0.028], round = 0.001;
  const floor = { name: 'floor', motion: 'static', shape: { type: 'box', half: [1, 1, 0.12] }, pos: [0, 0, -0.12] };
  // The lower bodies start 10 mm above the floor and would only move
  // 0.68 mm under gravity. The impact arrives after the swept search.
  for (const high of [false, true]) {
    const bodies = [];
    for (const x of [-0.25, 0.25]) {
      bodies.push({ name: 'base' + x, shape: 'block', pos: [x, 0, 0.038], mass: 1 },
        { name: 'load' + x, shape: 'block', pos: [x, 0, 0.095], mass: 10, vel: [0, 0, -3] });
    }
    if (high) {
      // Exercise exclusions in the second word of the support mask.
      for (let i = 0; i < 30; i++) bodies.push({ ...floor, name: 'other' + i, pos: [10 + 3 * i, 0, 0] });
      bodies.push(floor);
    } else {
      bodies.unshift(floor);
    }
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'secondary', dt, duration: dt, output_hz: 120, gravity: [0, 0, -9.81],
      shapes: { block: { type: 'box', half, round } }, bodies, checks: [], no_collide: [['floor', 'base0.25']],
    });
    const engine = await GpuSdfEngine.create(device, scene, high ? { lanes: 1 } : {});
    try {
      await engine.stepBatch(1);
      const { poses } = await engine.readState();
      const gap = x => {
        const i = 16 * scene.byName.get('base' + x).gpuIndex;
        const R = quatToMat(poses.subarray(i + 8, i + 12));
        const extent = half.reduce((z, h, k) => z + (h - round) * Math.abs(R[6 + k]), round);
        return poses[i + 2] + poses[i + 6] - extent;
      };
      assert.ok(Math.abs(gap(-0.25)) < 2e-5, 'gap at the support ' + gap(-0.25));
      assert.ok(gap(0.25) < -0.005, 'gap at the excluded support ' + gap(0.25));
    } finally {
      engine.destroy();
    }
  }
});

test('A floor impact closes the gap between boxes with equal incoming velocities', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [8, 8, 0.1] }, mu: 0.55 }];
  // The first step is free fall. During the second step the front box
  // stops at the floor. Only the faster trailing boxes should catch up.
  for (let i = 0; i < 576; ++i) {
    const speed = 2.5 * (1 + Math.floor(i / 24) / 23);
    for (let j = 0; j < 2; ++j) {
      bodies.push({ name: 'box' + i + '_' + j, shape: 'block', mass: 0.22, mu: 0.55,
        pos: [(i % 24 - 12) * 0.42, (Math.floor(i / 24) - 12) * 0.42, 0.051 + speed * dt + j * 0.098],
        vel: [0, 0, -speed] });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'catch_up', dt, duration: 2 * dt, output_hz: 60, gravity: [0, 0, -9.81],
    shapes: { block: { type: 'box', half: [0.04, 0.04, 0.04] } }, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(2);
    const { poses, vels } = await engine.readState();
    const z = i => poses[16 * i + 2] + poses[16 * i + 6];
    for (let i = 0; i < 576; ++i) {
      const lo = scene.byName.get('box' + i + '_0').gpuIndex;
      const hi = scene.byName.get('box' + i + '_1').gpuIndex;
      assert.ok(z(lo) >= 0.038 && z(lo) < 0.045, 'missed floor at ' + i);
      assert.ok(z(hi) - z(lo) >= 0.076, 'missed trailing box at ' + i);
      if (i < 24) assert.ok(Math.abs(vels[12 * hi + 2] + 2.5 + 2 * dt * 9.81) < 1e-4);
      if (i >= 552) assert.ok(z(hi) - z(lo) <= 0.084, 'excessive rebound at ' + i);
    }
  } finally {
    engine.destroy();
  }
});

test('An opening free chord still admits contact if the faster leader stops', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [8, 8, 0.1] }, mu: 0.55 }];
  for (let i = 0; i < 576; ++i) {
    const travel = 0.024 + Math.floor(i / 24) * 0.0014;
    const leader = travel * (1.2 + 0.8 * (i % 24) / 23);
    // The leader has only 11 mm of travel to the floor. The follower
    // can catch it even though their unconstrained gap grows throughout.
    for (const j of (i & 1) ? [1, 0] : [0, 1]) {
      bodies.push({ name: 'box' + i + '_' + j, shape: 'block', mass: 0.22, mu: 0.55,
        pos: [(i % 24 - 12) * 0.42, (Math.floor(i / 24) - 12) * 0.42, 0.051 + j * (0.08 + 0.43 * travel)],
        vel: [0, 0, -(j ? travel : leader) / dt] });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'opening_chord', dt, duration: dt, output_hz: 120, gravity: [0, 0, -9.81],
    shapes: { block: { type: 'box', half: [0.04, 0.04, 0.04] } }, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { poses } = await engine.readState();
    const z = i => poses[16 * i + 2] + poses[16 * i + 6];
    for (let i = 0; i < 576; ++i) {
      const lo = scene.byName.get('box' + i + '_0').gpuIndex;
      const hi = scene.byName.get('box' + i + '_1').gpuIndex;
      assert.ok(z(lo) >= 0.037 && z(lo) <= 0.052, 'floor at ' + i + ': ' + z(lo));
      assert.ok(z(hi) - z(lo) >= 0.075, 'catch-up at ' + i + ': ' + (z(hi) - z(lo)));
    }
  } finally {
    engine.destroy();
  }
});

test('A secondary impact can reverse a separating body and reload its entire support patch', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [10, 10, 0.1] }, mu: 0.55 }];
  const shapes = {
    flat: { type: 'box', half: [0.04, 0.04, 0.04] },
    rounded: { type: 'box', half: [0.04, 0.04, 0.04], round: 0.003 },
    ball: { type: 'sphere', r: 0.04 },
    rod: { type: 'capsule', r: 0.025, half_length: 0.015 },
  };
  // Every lower body is moving away from the floor even after gravity.
  // Vary the clearance independently of the incoming body's free travel.
  const names = Object.keys(shapes);
  for (let i = 0; i < 1024; i++) {
    const shape = names[i % 4];
    const x = (i % 32 - 16) * 0.42, y = ((i >> 5) - 16) * 0.42;
    const height = 0.042 + 0.002 * ((i >> 2) % 16);
    const travel = 0.012 + 0.01 * (i >> 6);
    bodies.push({ name: 'lower' + i, pos: [x, y, height], vel: [0, 0, 0.15], shape, mass: 1, mu: 0.55 },
      { name: 'upper' + i, pos: [x, y, 0.172], vel: [0, 0, -travel / dt], shape, mass: 1, mu: 0.55 });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'reload', dt, duration: dt, output_hz: 120, gravity: [0, 0, -9.81],
    shapes, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    const z = i => poses[16 * i + 2] + poses[16 * i + 6];
    for (let i = 0; i < 1024; i++) {
      const lo = scene.byName.get('lower' + i).gpuIndex;
      const hi = scene.byName.get('upper' + i).gpuIndex;
      assert.ok(z(lo) >= 0.038, 'missed floor at ' + i + ' height ' + z(lo));
      assert.ok(z(hi) - z(lo) >= 0.078, 'collapsed pair at ' + i + ' spacing ' + (z(hi) - z(lo)));
      if (i < 64) assert.ok(Math.abs(vels[12 * lo + 2] - (0.15 - dt * 9.81)) < 1e-4);
    }
  } finally {
    engine.destroy();
  }
});

async function checkFallingColumns(device, piece, speed, {
  steps, minHeight, minSpacing, maxSpin, substeps, width = 16, layers = 16, gap = 0.09, angle = 0.03, hz = 120,
}) {
  const dt = 1 / hz;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [8, 8, 0.1] }, mu: 0.55 }];
  for (let i = 0; i < width * width; ++i) {
    const v = speed * (1 + Math.floor(i / width) / (width - 1)) / 2;
    for (let j = 0; j < layers; ++j) {
      const phi = (1.7 * i + 0.15 * j) / 2;
      const tilt = angle * Math.cos(i + 2 * j);
      const c = Math.cos(phi), s = Math.sin(phi);
      bodies.push({ name: 'b' + i + '_' + j, shape: 'piece', mass: 0.22, mu: 0.55,
        pos: [(i % width - width / 2) * 0.42 + 0.007 * Math.cos(i + 4 * j),
          (Math.floor(i / width) - width / 2) * 0.42 + 0.009 * Math.sin(i + 2 * j), 0.051 + gap * j],
        quat: [c * Math.cos(tilt), s * Math.sin(tilt), c * Math.sin(tilt), s * Math.cos(tilt)],
        vel: [0.08 * Math.cos(i + j), 0.15 * Math.sin(i - j), -v],
        omega: [0.2 * Math.sin(i), Math.cos(i - j), 0.55 * Math.sin(j)] });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'columns', dt, duration: steps * dt, output_hz: hz,
    gravity: [0, 0, -9.81], shapes: { piece }, bodies, checks: [],
  });
  const ids = bodies.slice(1).map(b => scene.byName.get(b.name).gpuIndex);
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    assert.equal(engine.substeps, substeps);
    let low = Infinity, spacing = Infinity, spin = 0;
    for (let done = 0; done < steps; done += engine.framesPerRead) {
      const count = Math.min(steps - done, engine.framesPerRead);
      await engine.stepBatch(count, 0);
      await engine.visitOutputFrames(0, count, (p, v) => {
        let px, py, pz;
        for (let k = 0; k < ids.length; ++k) {
          const a = 16 * ids[k], b = 12 * ids[k];
          const x = p[a] + p[a + 4], y = p[a + 1] + p[a + 5], z = p[a + 2] + p[a + 6];
          low = Math.min(low, z);
          if (k % layers) spacing = Math.min(spacing, Math.hypot(x - px, y - py, z - pz));
          spin = Math.max(spin, Math.hypot(v[b + 4], v[b + 5], v[b + 6]));
          px = x; py = y; pz = z;
        }
      });
    }
    assert.ok(low >= minHeight, piece.type + ' below floor, center at ' + low);
    assert.ok(spacing >= minSpacing, piece.type + ' collapsed spacing ' + spacing);
    assert.ok(spin < maxSpin, piece.type + ' runaway spin ' + spin);
  } finally {
    engine.destroy();
  }
}

test('Successive impacts in falling columns preserve the floor and bound tumbling', async () => {
  const { device } = await initWebGPU();
  // Rounded solids can rebound clear of the floor just before being
  // hit from behind. Narrower solids tumble off the column, striking
  // the floor after picking up substantial spin from their neighbours.
  for (const [piece, speed, steps, minHeight, minSpacing, maxSpin = 110, substeps = 1] of [
    // In a slower column a secondary impulse can reverse an opening
    // gap in step five, after the follower's free path was tested.
    [{ type: 'box', half: [0.037, 0.037, 0.037], round: 0.003 }, 7, 16, 0.023, 0.057],
    [{ type: 'box', half: [0.037, 0.037, 0.037], round: 0.003 }, 8, 16, 0.023, 0.057],
    [{ type: 'box', half: [0.037, 0.037, 0.037], round: 0.003 }, 15, 16, 0.023, 0.05],
    [{ type: 'capsule', r: 0.025, half_length: 0.015 }, 12, 24, 0.017, 0.036],
    [{ type: 'capsule', r: 0.025, half_length: 0.015 }, 14, 24, 0.017, 0.036],
    [{ type: 'capsule', r: 0.025, half_length: 0.015 }, 16, 24, 0.017, 0.036],
    // A second impact in the sixth step can drive the slow lower
    // piece through the floor from above the speculative band.
    [{ type: 'capsule', r: 0.025, half_length: 0.015 }, 17, 24, 0.017, 0.036],
    [{ type: 'capsule', r: 0.025, half_length: 0.015 }, 42, 24, 0.020, 0.040, 220, 3],
  ]) {
    await checkFallingColumns(device, piece, speed, { steps, minHeight, minSpacing, maxSpin, substeps });
  }
});

test('Successive impacts keep opposing ribs on their incoming sides', async () => {
  const { device } = await initWebGPU();
  const { shapes } = JSON.parse(readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const options = { width: 12, layers: 18, angle: 0.04, minHeight: 0.03, minSpacing: 0.055, maxSpin: 200 };
  // A late rebound makes a pair close by two features in tick six.
  // Searching only the midpoint can resolve the far side of a rib.
  await checkFallingColumns(device, shapes.fluted_block, 9, {
    ...options, hz: 240, gap: 0.12, steps: 6, substeps: 1,
  });
  // At wider spacings several members can cross in a single step.
  // Resolve the free motion before coupling the impacts.
  await checkFallingColumns(device, shapes.fluted_block, 20, {
    ...options, gap: 0.135, steps: 16, substeps: 4,
  });
});

test('Subdividing a distant impact preserves a settling stack on fine ridges', async () => {
  const { device } = await initWebGPU();
  const raw = JSON.parse(readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const stack = { ...raw.bodies.at(-1), count: [8, 4, 24], origin: [-0.48, -0.24, 0.044] };
  const scene = new ScenarioData({
    ...raw, id: 'separate_impact', checks: [],
    bodies: [raw.bodies[0], stack, {
      name: 'drop', motion: 'dynamic', shape: stack.shape, mass: stack.mass, mu: stack.mu,
      pos: [1, 1, 0.2], vel: [0, 0, -15], omega: [3, 2, 4],
    }],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.substeps > 1);
    await engine.stepBatch(scene.totalSteps);
    const { poses, vels } = await engine.readState();
    let initial = 0, final = 0, settled = 0;
    const blocks = scene.dynamicInScenarioOrder.slice(0, -1);
    for (const b of blocks) {
      const i = b.gpuIndex;
      initial += b.pos0[2];
      final += poses[16 * i + 2] + poses[16 * i + 6];
      const drift = Math.hypot(poses[16 * i] + poses[16 * i + 4] - b.pos0[0],
        poses[16 * i + 1] + poses[16 * i + 5] - b.pos0[1]);
      if (drift < 0.04 && Math.hypot(...vels.subarray(12 * i, 12 * i + 3)) < 0.05) settled++;
    }
    assert.ok(final > 0.83 * initial, 'relative height ' + final / initial);
    assert.ok(settled > 0.9 * blocks.length, 'settled near their columns ' + settled);
  } finally {
    engine.destroy();
  }
});

test('A few fast impacts on detailed surfaces cannot disappear into the batch average', async () => {
  const { device } = await initWebGPU();
  const { shapes } = JSON.parse(readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const dt = 1 / 120;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [8, 8, 0.1] }, mu: 0.55 }];
  for (let i = 0; i < 512; i++) {
    const phi = i * 0.175;
    const fast = i < 12;
    bodies.push({ name: 'b' + i, shape: 'fluted_block', mass: 0.22, mu: 0.55,
      pos: [(i % 32 - 16) * 0.3, (Math.floor(i / 32) - 8) * 0.3, fast ? 0.12 + i * 0.005 : 1],
      quat: [Math.cos(phi), Math.sin(phi), 0, 0],
      vel: [0, 0, fast ? -20 : 0], omega: [0, fast ? 10 : 0, 0] });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'sparse_arrivals', dt, duration: dt, output_hz: 120,
    gravity: [0, 0, -9.81], shapes, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    assert.equal(engine.stepIndex, 1);
    const { poses, vels } = await engine.readState();
    for (let i = 0; i < 512; ++i) {
      const id = scene.byName.get('b' + i).gpuIndex;
      const z = poses[16 * id + 2] + poses[16 * id + 6];
      const vz = vels[12 * id + 2];
      if (i < 12) {
        assert.ok(z > 0.036 && z < 0.08, 'impact at ' + i + ' height ' + z);
        assert.ok(vz > -10 && vz < 5, 'impact at ' + i + ' speed ' + vz);
      } else {
        assert.ok(Math.abs(vz + 9.81 * dt) < 1e-4, 'free fall at ' + i);
      }
    }
  } finally {
    engine.destroy();
  }
});

test('Opposing ribbed bodies share an impact before their surfaces cross', async () => {
  const { device } = await initWebGPU();
  const { shapes } = JSON.parse(readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const dt = 1 / 120;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [8, 8, 0.1] } }];
  // Both pieces travel less than two features individually. Their
  // relative motion crosses almost four, with a rib turning into the gap.
  const piece = { shape: 'fluted_block', mass: 0.22, mu: 0.55 };
  for (let i = 0; i < 64; ++i) {
    const x = (i % 8 - 4) * 0.4, y = (Math.floor(i / 8) - 4) * 0.4;
    const speed = 4.705 + 0.01 * (i % 8 - 4);
    bodies.push({ ...piece, name: 'a' + i, pos: [x, y, 0.641015], vel: [-0.93834, -0.44633, -speed],
      quat: [0.672777, 0.062585, 0.298454, -0.674076], omega: [6.19, 20.546, -3.808] });
    bodies.push({ ...piece, name: 'b' + i, pos: [x - 0.024675, y + 0.025382, 0.5],
      vel: [0, 0, speed], quat: [-0.765053, 0, 0, 0.643967] });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'opposing', dt, duration: dt, output_hz: 120,
    gravity: [0, 0, -9.81], shapes, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    const z = j => poses[16 * j + 2] + poses[16 * j + 6];
    for (let i = 0; i < 64; ++i) {
      const a = scene.byName.get('a' + i).gpuIndex, b = scene.byName.get('b' + i).gpuIndex;
      assert.ok(z(a) - z(b) > 0.078, 'crossing pair ' + i);
      const relative = vels[12 * a + 2] - vels[12 * b + 2];
      assert.ok(Math.abs(relative) < 6, 'closing speed at ' + i + ' is ' + relative);
    }
  } finally {
    engine.destroy();
  }
});

test('A thin landing patch survives complete immersion and a chord through both sides', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120;
  // Each landing is level. The first two free predictions leave the
  // moving body entirely inside the support with no reversal of the
  // field gradient. The longer chords span more than a thickness per
  // probe and the final sheet first enters at the very last sample.
  const cases = [
    [0.0028, 0.0121, 0.0218],
    [0.0028, 0.0459, 0.1027],
    [0.0064, 0.101, 0.8],
    [0.0028, 0.35, 1.677],
    [0.0028, 0.892, 0.9],
  ];
  const bodies = cases.map(([h, gap, travel], i) => {
    const a = 0.15 * i;
    return {
      name: 'sheet' + i, motion: 'dynamic', mass: 1, mu: 0.5,
      shape: { type: 'box', half: [0.035, 0.039, h], round: 0.001 },
      pos: [0.25 * (i - 1.5), 0, gap + h], quat: [Math.cos(a), 0, 0, Math.sin(a)],
      vel: [0, 0, -travel / dt + 9.81 * dt],
    };
  });
  bodies.splice(2, 0, { name: 'support', motion: 'static', pos: [0, 0, -0.12],
    shape: { type: 'box', half: [0.9, 0.7, 0.12] }, mu: 0.5 });
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'level_impact', dt, duration: dt, output_hz: 120,
    gravity: [0, 0, -9.81], shapes: {}, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.equal(engine.substeps, 1);
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    for (const [j, [h]] of cases.entries()) {
      const i = scene.byName.get('sheet' + j).gpuIndex;
      const z = poses[16 * i + 2] + poses[16 * i + 6];
      const speed = Math.hypot(...vels.subarray(12 * i, 12 * i + 3));
      const spin = Math.hypot(...vels.subarray(12 * i + 4, 12 * i + 7));
      assert.ok(Math.abs(z - h) < 1e-6, `sheet ${j} at ${z} m, expected ${h} m`);
      assert.ok(speed < 1e-4 && spin < 1e-3, `sheet ${j} left at ${speed} m/s and ${spin} rad/s`);
    }
  } finally {
    engine.destroy();
  }
});

test('A swept contact survives a gap between the search boxes at its entry pose', async () => {
  const { device } = await initWebGPU();
  const { shapes } = JSON.parse(readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const dt = 1 / 120;
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [8, 8, 0.1], round: 0.01 }, mu: 0.55 }];
  // A rotating corner reaches the floor before the centre does. The
  // swept probe brackets the hit while the two bounds are still clear.
  // Other blocks in the batch are falling slowly above the floor.
  for (let i = 0; i < 128; i++) {
    const x = (i % 16 - 8) * 0.4;
    const y = (Math.floor(i / 16) - 4) * 0.4;
    const block = { name: 'block' + i, shape: 'fluted_block', mass: 0.22, mu: 0.55 };
    if (i >= 16) bodies.push({ ...block, pos: [x, y, 1] });
    else bodies.push({ ...block, pos: [x, y, 0.065],
      quat: [-0.71385, 0.06817, 0.69510, -0.05113],
      vel: [0.83, 0.04, -3.12], omega: [-23.4, 23.7, 9.1] });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'turning_corner', dt, duration: dt, output_hz: 120,
    gravity: [0, 0, -9.81], shapes, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.equal(engine.substeps, 1);
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    const { contacts } = await engine.readActiveContacts();
    const hits = new Set(contacts.flatMap(c => [c.a, c.b]));
    for (let i = 0; i < 128; i++) {
      const id = scene.byName.get('block' + i).gpuIndex;
      assert.equal(hits.has(id), i < 16, 'contact at ' + i);
      if (i >= 16) continue;
      const z = poses[16 * id + 2] + poses[16 * id + 6];
      const q = poses.slice(16 * id + 8, 16 * id + 12);
      const up = matTVec(quatToMat(q), [0, 0, 1]);
      const extent = 0.004 + 0.036 * up.reduce((s, v) => s + Math.abs(v), 0);
      assert.ok(z > extent - 0.004, 'corner at ' + i + ' by ' + (z - extent));
      assert.ok(vels[12 * id + 2] > -3, 'missing floor impulse at ' + i);
    }
  } finally {
    engine.destroy();
  }
});

test('Rotation alone sweeps a bar into a pin between disjoint endpoint poses', async () => {
  const { device } = await initWebGPU();
  const dt = 0.01;
  const pairs = [];
  // Vary the moment arm, step angle, spin direction and endpoint order.
  // The bar starts and would end clear of the pin, with zero COM speed.
  for (const sign of [-1, 1]) {
    for (let i = 0; i < 168; i++) {
      const x = 0.067 + 0.133 * ((i * 13) % 43) / 42;
      const min = Math.asin(0.03 / x) + 0.05;
      const a = sign * (min + (1.475 - min) * ((i * 29) % 57) / 56);
      const z = pairs.length;
      const pin = { name: 'pin' + z, shape: 'pin', motion: 'static', pos: [x, 0, z], mu: 0 };
      const bar = { name: 'bar' + z, shape: 'bar', mass: 1, pos: [0, 0, z], mu: 0,
        omega: [0, 0, 2 * a / dt], quat: [Math.cos(a / 2), 0, 0, -Math.sin(a / 2)] };
      pairs.push({ pin, bar, sign });
    }
  }
  for (const batch of [false, true]) {
    const bodies = pairs.flatMap(({ pin, bar }, i) => i % 2 ? [bar, pin] : [pin, bar]);
    if (batch) bodies.push({ generator: 'grid_3d', name_prefix: 'other', shape: 'pin', mass: 1,
      count: [16, 16, 4], origin: [2, 2, 2], spacing: [0.08, 0.08, 0.08] });
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'rotation', dt, duration: dt, output_hz: 100, gravity: [0, 0, 0],
      shapes: { pin: { type: 'sphere', r: 0.01 }, bar: { type: 'box', half: [0.2, 0.02, 0.02] } },
      bodies, checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      assert.equal(engine.multiLaneRigid, batch);
      await engine.stepBatch(1);
      const { poses, vels } = await engine.readState();
      const { contacts } = await engine.readActiveContacts();
      const hit = new Set(contacts.filter(c => c.sweptLocked).flatMap(c => [c.a, c.b]));
      for (const { bar, pin, sign } of pairs) {
        const b = scene.byName.get(bar.name);
        const i = b.gpuIndex;
        assert.ok(hit.has(i), bar.name + ' missed the pin');
        const q = poses.slice(16 * i + 8, 16 * i + 12);
        const offset = pin.pos.map((p, k) => p - poses[16 * i + k] - poses[16 * i + 4 + k]);
        const [x, y, z] = matTVec(quatToMat(q), offset);
        const clearance = Math.hypot(Math.max(0, Math.abs(x) - 0.2),
          Math.max(0, sign * y - 0.02), Math.max(0, Math.abs(z) - 0.02));
        assert.ok(clearance >= 0.0098, bar.name + ' crossed the pin or penetrated it by more than 0.2 mm');
        const spin = (rotation, omega) => matTVec(quatToMat(quatMul(rotation, b.qPrincipal)), omega)
          .reduce((sum, w, k) => sum + b.eigInertia[k] * w * w, 0);
        const speed = Math.hypot(...vels.slice(12 * i, 12 * i + 3));
        const after = speed ** 2 + spin(q, vels.slice(12 * i + 4, 12 * i + 7));
        assert.ok(after <= spin(bar.quat, bar.omega) * 1.001, bar.name + ' gained energy');
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A spin-locked crossing uses entry time and post-impact velocity on a rough support', async () => {
  const { device } = await initWebGPU();
  const friction = [0.5, 0, 1 / 128];
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'entry', dt: 0.004, duration: 0.004, output_hz: 250, gravity: [0, 0, 0],
    shapes: { ball: { type: 'sphere', r: 0.009 } },
    bodies: [
      { name: 'sheet', shape: { type: 'box', half: [0.2, 0.2, 0.0015] }, pos: [0, 0, 0], mu: 0.5, motion: 'static' },
      ...[0, 1, 2].map(i => ({ name: 'fall' + i, shape: 'ball', mass: 1, mu: friction[i],
        pos: [0, (i - 1) * 0.08, 0.0165 + i * 0.017], vel: [2, 0, -15] })),
      { generator: 'grid_3d', name_prefix: 'other', shape: 'ball', mass: 1, count: [16, 16, 4],
        origin: [2, 2, 2], spacing: [0.08, 0.08, 0.08] },
    ],
    checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.multiLaneRigid);
    assert.equal(engine.substeps, 1);
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    // Three different arrival times, with sticking, free and sliding
    // tangential motion after the impact respectively.
    for (const [i, mu] of friction.entries()) {
      const j = scene.byName.get('fall' + i).gpuIndex;
      const entry = (0.006 + i * 0.017) / 15;
      const vx = Math.max(0, 2 - Math.sqrt(0.5 * mu) * 15);
      const x = poses[16 * j] + poses[16 * j + 4];
      const z = poses[16 * j + 2] + poses[16 * j + 6];
      assert.ok(Math.abs(x - (2 * entry + vx * (scene.dt - entry))) < 1e-6);
      assert.ok(Math.abs(z - 0.0105) < 1e-6);
      assert.ok(Math.abs(vels[12 * j] - vx) < 1e-4);
      assert.ok(Math.abs(vels[12 * j + 2]) < 1e-4);
    }
  } finally {
    engine.destroy();
  }
});

test('Rigid batches catch a thin sheet from either side and retain an oblique entry normal', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'sheet', dt: 0.01, duration: 0.12, output_hz: 100, gravity: [0, 0, 0],
    shapes: { ball: { type: 'sphere', r: 0.01 } },
    bodies: [
      { name: 'sheet', shape: { type: 'box', half: [0.2, 0.2, 0.0005] }, pos: [0, 0, 0], motion: 'static' },
      ...[-1, 1].map(sign => ({
        name: 'fast' + sign, shape: 'ball', mass: 1, mu: 0, pos: [0.1 * sign, 0, 0.04 * sign], vel: [0, 0, -8 * sign],
      })),
      { name: 'moving', shape: 'ball', mass: 1, pos: [-0.02, 0.016, 1], vel: [2, 0, 0], mu: 0 },
      { name: 'fixed', shape: 'ball', motion: 'static', pos: [0, 0, 1], mu: 0 },
      { generator: 'grid_3d', name_prefix: 'other', shape: 'ball', mass: 1, count: [16, 16, 4],
        origin: [2, 2, 2], spacing: [0.08, 0.08, 0.08] },
    ],
    checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.multiLaneRigid);
    for (const steps of [1, 11]) {
      await engine.stepBatch(steps);
      const { poses, vels } = await engine.readState();
      for (const sign of [-1, 1]) {
        const i = scene.byName.get('fast' + sign).gpuIndex;
        const z = poses[16 * i + 2] + poses[16 * i + 6];
        assert.ok(sign * z >= 0.01049, `sheet penetrated from side ${sign} at z = ${z}`);
        const spin = Math.hypot(...vels.slice(12 * i + 4, 12 * i + 7));
        assert.ok(spin < (steps === 1 ? 0.1 : 0.5), `normal impact induced ${spin} rad/s`);
        if (steps > 1) assert.ok(Math.abs(vels[12 * i + 2]) < 0.001, 'failed to settle on the sheet');
      }
      const k = scene.byName.get('moving').gpuIndex;
      assert.ok(vels[12 * k + 1] > 0.4, 'tangent endpoint lost the incoming normal');
      assert.ok(Math.hypot(...vels.slice(12 * k, 12 * k + 3)) <= 2, 'impact created energy');
    }
  } finally {
    engine.destroy();
  }
});

test('A glancing impact retains its incoming normal when the endpoint is tangent', async () => {
  const { device } = await initWebGPU();
  // The unconstrained step ends directly above the obstacle. Its final
  // normal is vertical, perpendicular to the incoming velocity. Reverse
  // the pair order in the second experiment.
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'tangent', dt: 0.01, duration: 0.01, output_hz: 100, gravity: [0, 0, 0],
    shapes: { ball: { type: 'sphere', r: 0.01 } },
    bodies: [0, 1].flatMap((i) => {
      const flying = { name: 'moving' + i, shape: 'ball', mass: 1, pos: [-0.02, 0.016, i], vel: [2, 0, 0], mu: 0 };
      const fixed = { name: 'fixed' + i, shape: 'ball', motion: 'static', pos: [0, 0, i], mu: 0 };
      return i ? [fixed, flying] : [flying, fixed];
    }),
    checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    const { contacts } = await engine.readActiveContacts();
    assert.equal(contacts.filter((c) => c.sweptLocked).length, 2);
    for (const body of scene.bodies.filter((b) => b.motion === 'dynamic')) {
      const i = body.gpuIndex;
      const x = poses[i * 16] + poses[i * 16 + 4];
      const y = poses[i * 16 + 1] + poses[i * 16 + 5];
      assert.ok(Math.hypot(x, y) >= 0.01999);
      assert.ok(vels[i * 12 + 1] > 0.4, 'glancing contact must deflect the velocity');
      assert.ok(Math.hypot(...vels.slice(i * 12, i * 12 + 3)) < 2);
      assert.ok(Math.hypot(...vels.slice(i * 12 + 4, i * 12 + 7)) < 0.1, 'frictionless hit induced spin');
    }
  } finally {
    engine.destroy();
  }
});
