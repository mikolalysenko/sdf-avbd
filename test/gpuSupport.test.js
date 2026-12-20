import { withBystanders } from '../scripts/bystanders.mjs';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

function stack(example = 'heavy_top_box_stack') {
  return JSON.parse(readFileSync(new URL(`../examples/${example}.json`, import.meta.url)));
}

// Measure the whole trajectory. Checking the final pose alone would
// miss alternating velocities and brief collapses at cache refreshes.
async function measure(device, raw, landing = 0) {
  const scn = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scn, { batchOutputFrames: true });
  const cubes = raw.bodies.filter(b => b.motion === 'dynamic').map(b => ({
    i: scn.byName.get(b.name).gpuIndex,
    body: scn.byName.get(b.name),
    start: b.pos,
    top: b.name === 'cube_9',
  }));
  let drift = 0, lift = 0, speed = 0, height = 0, step = 0, peakEnergy = 0;
  try {
    while (step < scn.totalSteps) {
      const n = Math.min(engine.framesPerRead, (scn.totalSteps - step) / scn.stepsPerFrame);
      await engine.stepBatch(n * scn.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, n, (poses, vels) => {
        step += scn.stepsPerFrame;
        speed = 0;
        let energy = 0;
        for (const { i, start, top, body } of cubes) {
          const pos = k => poses[i * 16 + k] + poses[i * 16 + k + 4];
          const dz = pos(2) - start[2];
          const fall = top ? Math.min(landing, 0.5 * 9.81 * step * (step + 1) * raw.dt ** 2) : 0;
          drift = Math.max(drift, Math.hypot(pos(0) - start[0], pos(1) - start[1], dz + fall));
          const v = Math.hypot(...vels.subarray(i * 12, i * 12 + 3));
          const w = Math.hypot(...vels.subarray(i * 12 + 4, i * 12 + 7));
          // The cubes have isotropic inertia. Use the initial height
          // as the potential reference and keep the local delta.
          energy += body.mass * (0.5 * v * v - raw.gravity[2] * dz) + 0.5 * body.eigInertia[0] * w * w;
          speed = Math.max(speed, v);
          if (top) {
            lift = Math.max(lift, dz);
            height = pos(2);
          }
        }
        peakEnergy = Math.max(peakEnergy, energy);
      });
    }
    return { drift, lift, speed, height, peakEnergy, topMass: scn.byName.get('cube_9').mass };
  } finally {
    engine.destroy();
  }
}

test('A fixed support cannot give a rolling body the energy of a free fall', async () => {
  const { device } = await initWebGPU();
  // Exercise a single member, a small graph and the packed rigid path.
  await checkSupportWork(device, 1);
  await checkSupportWork(device, 56);
  await checkSupportWork(device, 64);
});

test('A lone rigid body keeps its free flight and landing with either endpoint order', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240;
  const floor = { name: 'floor', motion: 'static', shape: { type: 'box', half: [1, 1, 0.1] }, pos: [0, 0, -0.1] };
  const block = { name: 'moving', mass: 1, shape: { type: 'box', half: [0.04, 0.04, 0.04] },
    pos: [0, 0, 0.15], vel: [0.2, 0, -0.05] };
  for (const bodies of [[floor, block], [block, floor]]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'landing', dt, duration: 0.25, output_hz: 240, gravity: [0, 0, -9.81],
      shapes: {}, bodies, checks: [],
    });
    const i = scene.byName.get('moving').gpuIndex;
    for (const options of [{}, { lanes: 1 }, { smallBook: false }]) {
      const engine = await GpuSdfEngine.create(device, scene, { ...options, batchOutputFrames: true });
      try {
        assert.equal(engine.singleRigid, options.smallBook === false ? null : i);
        let step = 0;
        while (step < scene.totalSteps) {
          const count = Math.min(scene.totalSteps - step, engine.framesPerRead);
          await engine.stepBatch(count, 0);
          await engine.visitOutputFrames(0, count, (p, v) => {
            step++;
            const z = p[16 * i + 2] + p[16 * i + 6];
            const free = 0.15 - 0.05 * dt * step - 0.5 * 9.81 * dt ** 2 * step * (step + 1);
            assert.ok(Math.abs(z - Math.max(free, 0.04)) < 2e-6, `height ${z} at step ${step}`);
            if (free > 0.04) {
              assert.ok(Math.abs(v[12 * i] - 0.2) < 1e-6);
            } else {
              assert.ok(Math.hypot(...v.subarray(12 * i, 12 * i + 3)) < 1e-5);
            }
          });
        }
      } finally {
        engine.destroy();
      }
    }
  }
});

async function checkSupportWork(device, n) {
  const h = 0.04, dt = 1 / 120;
  const blocks = Array.from({ length: n }, (_, i) => {
    const a = n === 1 ? 0.45 : 0.7 * (i % 8) / 7;
    return {
      name: 'block' + i, shape: 'cube', mass: 1, mu: 0.5,
      pos: [0.4 * (i % 8), 0.4 * (i >> 3), h * (Math.sin(a) + Math.cos(a))],
      quat: [Math.cos(a / 2), Math.sin(a / 2), 0, 0],
      vel: [0, 0.05 * (i >> 3), 0],
    };
  });
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'work', dt, duration: 24 * dt, output_hz: 120,
    gravity: [0, 0, -9.81], checks: [], shapes: { cube: { type: 'box', half: [h, h, h] } },
    bodies: [...blocks, {
      name: 'floor', motion: 'static', shape: { type: 'box', half: [4, 4, 0.1] },
      pos: [0, 0, -0.1], mu: 0.5,
    }],
  });
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    assert.equal(engine.multiLaneRigid, n === 64);
    const prev = blocks.map(b => ({
      body: scene.byName.get(b.name), z: Math.fround(b.pos[2]), kinetic: 0.5 * b.vel[1] ** 2,
    }));
    for (let k = 0; k < scene.totalSteps; k += engine.framesPerRead) {
      const count = Math.min(engine.framesPerRead, scene.totalSteps - k);
      await engine.stepBatch(count, 0);
      await engine.visitOutputFrames(0, count, (p, v) => {
        for (const state of prev) {
          const { gpuIndex: i, eigInertia, name } = state.body;
          const z = p[16*i + 2] + p[16*i + 6];
          const speed = Math.hypot(...v.subarray(12*i, 12*i + 3));
          const spin = Math.hypot(...v.subarray(12*i + 4, 12*i + 7));
          const kinetic = 0.5 * (speed ** 2 + eigInertia[0] * spin ** 2);
          // Projection can spend all the available energy on correcting overlap.
          const budget = Math.max(0, state.kinetic - 9.81 * (z - state.z));
          assert.ok(kinetic <= 1.00002 * budget + 2e-7, `${name} has ${kinetic} J with ${budget} J available`);
          state.z = z;
          state.kinetic = kinetic;
        }
      });
    }
  } finally {
    engine.destroy();
  }
}

test('Planar pressure supports shifted and rotated stacks across scales and mass ratios', async () => {
  const { device } = await initWebGPU();
  const shifted = stack(), reversed = stack(), sideways = stack(), far = stack(), rotated = stack();
  shifted.bodies.at(-1).pos[0] = 0.4;
  // The near shift puts a stencil across a rounded rim. The large
  // shift needs all four corners of every supporting patch.
  const rim = stack(), corner = stack();
  rim.bodies.at(-1).pos = [0.05, -0.05, 10];
  corner.bodies.at(-1).pos = [-0.45, -0.45, 10];
  reversed.bodies.at(-1).density = 1e6;
  reversed.bodies.reverse();
  sideways.gravity = [0, 9.81, 0];
  for (const b of sideways.bodies) {
    b.quat = [Math.SQRT1_2, Math.SQRT1_2, 0, 0];
    b.pos = [0, -b.pos[2], 0];
  }
  for (const b of rotated.bodies) b.quat = [Math.cos(0.225), 0, 0, Math.sin(0.225)];
  for (const b of far.bodies) b.pos = [1024, -1024, b.pos[2] + 1024];
  const small = stack('box_stack_ten_high');
  for (const [label, input] of Object.entries({ small, shifted, rim, corner, reversed, sideways, far, rotated })) {
    const { drift, speed } = await measure(device, input);
    assert.ok(drift < 1e-4, `${label} peak displacement ${drift} m`);
    assert.ok(speed < 5e-4, `${label} residual speed ${speed} m/s`);
  }
});

test('A heavy load waits for each lower level to land before transferring its weight', async () => {
  const { device } = await initWebGPU();
  for (const hz of [30, 60, 120, 240]) {
    // Exercise both pressure solvers. The first column falls together,
    // the second receives a load from above and the third is eccentric.
    for (const columns of [3, 18]) {
      const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -0.12], mu: 0.5,
        shape: { type: 'box', half: [0.9, 0.7, 0.12] } }];
      for (let j = 0; j < columns; ++j) {
        const x = 0.24 * (j % 6 - 2.5), y = 0.24 * (Math.floor(j / 6) - 1);
        for (let level = 0; level < 4; ++level) {
          const top = level === 3;
          const h = j % 3 === 0 ? 0.029 : 0.028;
          bodies.push({
            name: `tile_${j}_${level}`, motion: 'dynamic', shape: 'tile', mass: top ? 10000 : 1, mu: 0.5,
            pos: [x + (top && j % 3 === 2 ? 0.021 : 0), y, h * (2 * level + 1) + (top && j % 3 === 1 ? 0.2 : 0)],
          });
        }
      }
      const scene = new ScenarioData({
        format: 'sdp-scenario-2', id: 'loaded_columns', dt: 1 / hz, duration: 0.4,
        output_hz: hz, gravity: [0, 0, -9.81], checks: [], bodies,
        shapes: { tile: { type: 'box', half: [0.035, 0.039, 0.028], round: 0.001 } },
      });
      const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
      let step = 0;
      try {
        while (step < scene.totalSteps) {
          const n = Math.min(scene.totalSteps - step, engine.framesPerRead);
          await engine.stepBatch(n, 0);
          await engine.visitOutputFrames(0, n, (p, v) => {
            ++step;
            const fall = 0.5 * 9.81 * step * (step + 1) / (hz * hz);
            for (const [k, body] of scene.dynamicInScenarioOrder.entries()) {
              const i = body.gpuIndex;
              const z = 0.028 * (2 * (k % 4) + 1);
              const expected = Math.max(z, body.pos0[2] - fall);
              const vz = expected > z ? -9.81 * step / hz : 0;
              const position = axis => p[16 * i + axis] + p[16 * i + 4 + axis];
              const error = Math.hypot(position(0) - body.pos0[0], position(1) - body.pos0[1], position(2) - expected);
              const speed = Math.hypot(v[12 * i], v[12 * i + 1], v[12 * i + 2] - vz, ...v.subarray(12 * i + 4, 12 * i + 7));
              assert.ok(error < 1e-6 && speed < 1e-5,
                `${body.name} of ${columns} columns, ${hz} Hz step ${step}, position error ${error}, velocity error ${speed}`);
            }
          });
        }
      } finally {
        engine.destroy();
      }
    }
  }
});

test('Sparse support paths carry the load across both words of a 64-body graph', async () => {
  const { device } = await initWebGPU();
  const raw = stack();
  const [ground, ...cubes] = raw.bodies;
  // Put the heaviest body in the high bit, with intermediate layers
  // on opposite sides of the word boundary and gaps in both words.
  raw.bodies = Array.from({ length: 64 }, (_, i) => ({
    name: 'other_' + i, motion: 'static', shape: 'cube', pos: [10 + i, 0, 5],
  }));
  raw.bodies[0] = ground;
  [1, 2, 3, 4, 5, 6, 7, 31, 32, 63].forEach((id, i) => { raw.bodies[id] = cubes[i]; });
  const scene = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(4 * scene.stepsPerFrame);
    const { contacts } = await engine.readActiveContacts();
    const base = contacts.filter(c => c.nameA === ground.name || c.nameB === ground.name);
    const reaction = base.reduce((sum, c) => sum - c.lamN, 0);
    const load = scene.dynamicInScenarioOrder.reduce((sum, b) => sum + b.mass * 9.81, 0);
    assert.ok(Math.abs(reaction - load) < 1e-4 * load, `ground reaction ${reaction} N, expected ${load} N`);
  } finally {
    engine.destroy();
  }
});

test('Lateral impulses rock a loaded support without crushing it or injecting energy', async () => {
  const { device } = await initWebGPU();
  for (const [vx, vy, ratio] of [[0.03, 0, 1000], [0.12, -0.16, 1000], [0.2, 0, 1e6]]) {
    const raw = stack();
    const top = raw.bodies.at(-1);
    top.vel = [vx, vy, 0];
    top.density = ratio * raw.bodies[1].density;
    const { drift, lift, height, speed, peakEnergy, topMass } = await measure(device, raw);
    const initial = 0.5 * topMass * (vx * vx + vy * vy);
    assert.ok(peakEnergy <= 1.01 * initial, `peak energy ${peakEnergy} J, initial ${initial} J`);
    assert.ok(drift > 0.0005 && drift < 0.05, `peak displacement ${drift} m`);
    assert.ok(lift > 0 && height >= 9.999, `lift ${lift} m, final height ${height} m`);
    if (vx === 0.03) assert.ok(speed < 5e-4, `residual speed ${speed} m/s`);
  }
});

test('Support impulses arrest a vertical impact and release on lift or tipping', async () => {
  const { device } = await initWebGPU();
  const drop = stack();
  drop.bodies.at(-1).pos[2] += 0.1;
  const { drift, speed } = await measure(device, drop, 0.1);
  assert.ok(drift < 1e-4 && speed < 5e-4, `landing error ${drift} m, speed ${speed} m/s`);
  const bounce = stack();
  bounce.bodies.at(-1).vel = [0, 0, 1];
  const { lift, height } = await measure(device, bounce);
  assert.ok(Math.abs(lift - 0.05) < 0.001 && Math.abs(height - 10) < 1e-4, `lift ${lift} m, end ${height} m`);
  const tipping = stack();
  tipping.bodies.at(-1).pos[0] = 0.75;
  const overhang = await measure(device, tipping);
  assert.ok(overhang.height < 8, `overhang still at ${overhang.height} m`);
});

for (const links of [1, 2]) test(`A stack next to a ${links}-link mechanism balances its load and releases on impact`, async () => {
  const { device } = await initWebGPU();
  const mass = 4e-6;
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'mixed_support', dt: 1 / 960, output_hz: 120,
    duration: 0.1, gravity: [0, 0, -9.81], checks: [],
    shapes: { tile: { type: 'box', half: [0.001, 0.001, 0.0005], round: 0.00005 } },
    bodies: [
      { name: 'table', motion: 'static', pos: [0, 0, -0.001], mu: 0,
        shape: { type: 'box', half: [0.02, 0.02, 0.001], round: 0.00005 } },
      ...[0, 1, 2].map(i => ({ name: 'tile' + i, shape: 'tile', mass, mu: 0,
        pos: [i * 0.0001, 0, (i + 0.5) * 0.001] })),
      { name: 'slider', shape: 'tile', mass, mu: 0, pos: [-0.006, 0, 0.0005], vel: [0.1, 0, 0] },
      ...Array.from({ length: links }, (_, i) => ({
        name: 'link' + i, shape: 'tile', mass, pos: [0.1, 0, -0.004 * i],
      })),
    ],
    joints: [
      { type: 'ball', a: null, b: 'link0', pa: [0.1, 0, 0], pb: [0, 0, 0] },
      ...(links === 1 ? [] : [{ type: 'ball', a: 'link0', b: 'link1', pa: [0, 0, -0.002], pb: [0, 0, 0.002] }]),
    ],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.equal(engine.treeStorage.ballChains, links === 2);
    await engine.stepBatch(2 * scene.stepsPerFrame);
    const { contacts } = await engine.readActiveContacts();
    for (let i = 0; i < 3; i++) {
      const names = ['tile' + i, i ? 'tile' + (i - 1) : 'table'];
      const rows = contacts.filter(c => names.includes(c.nameA) && names.includes(c.nameB));
      const weight = (3 - i) * mass * 9.81;
      const reaction = rows.reduce((sum, r) => sum - r.lamN, 0);
      assert.ok(Math.abs(reaction - weight) < 1e-4 * weight, `layer ${i} reaction ${reaction} N`);
      assert.ok(rows.every(r => Math.abs(r.gapRaw) < 1e-8));
    }
    await engine.stepBatch(3 * scene.stepsPerFrame);
    const { vels } = await engine.readState();
    for (const name of ['slider', 'tile0']) {
      // A central inelastic impact of equal masses should split the
      // horizontal momentum evenly. The support offers no friction.
      const v = vels[12 * scene.byName.get(name).gpuIndex];
      assert.ok(Math.abs(v - 0.05) < 0.00025, `${name} left impact at ${v} m/s`);
    }
    await engine.stepBatch(scene.totalSteps - 5 * scene.stepsPerFrame);
    const { poses } = await engine.readState();
    const i = scene.byName.get('tile0').gpuIndex;
    assert.ok(poses[16 * i] + poses[16 * i + 4] > 0.001, 'side impulse failed to move the base tile');
  } finally {
    engine.destroy();
  }
});

test('A loose SDF bound lands on the face or its raised rails in either rigid solver', async () => {
  const { device } = await initWebGPU();
  // Both shapes extend 40 mm below the origin. A pressure stencil
  // around the centre alone misses the two rails by 0.45 mm.
  const bounds = [0.046, 0.046, 0.046];
  const shapes = {
    slab: { type: 'expr', bounds, lipschitz: 1,
      expr: 'return max(max(abs(x), abs(y)) - 0.035, abs(z) - 0.04)' },
    rails: { type: 'expr', bounds, lipschitz: 1, expr: [
      'let side = max(abs(x), abs(y)) - 0.035',
      'let rail = max(abs(abs(x) - 0.025) - 0.009, abs(y) - 0.034)',
      'return min(max(side, abs(z) - 0.03955), max(rail, abs(z) - 0.04))',
    ].join('; ') },
  };
  for (const count of [4, 64]) {
    const bodies = [{ name: 'floor', motion: 'static', shape: { type: 'box', half: [1, 1, 0.04] },
      pos: [0, 0, -0.04], mu: 0.5 }];
    for (let i = 0; i < count; i++) {
      bodies.push({ name: 'block_' + i, motion: 'dynamic', shape: i % 2 ? 'rails' : 'slab',
        mass: 0.2, mu: 0.5, pos: [(i % 8 - 3.5) * 0.18, (Math.floor(i / 8) - 3.5) * 0.18, 0.04008],
        quat: [Math.cos(0.0002), Math.sin(0.0002), 0, 0] });
    }
    const scene = new ScenarioData({ format: 'sdp-scenario-2', id: 'recessed_landing',
      dt: 1 / 120, output_hz: 120, duration: 0.15, gravity: [0, 0, -9.81], shapes, bodies, checks: [] });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      assert.equal(engine.multiLaneRigid, count === 64);
      for (const steps of [1, scene.totalSteps - 1]) {
        await engine.stepBatch(steps);
        const { poses, vels } = await engine.readState();
        for (const b of scene.dynamicInScenarioOrder) {
          const p = 16 * b.gpuIndex, v = 12 * b.gpuIndex;
          const height = poses[p + 2] + poses[p + 6];
          const label = `${count} bodies, ${b.name}, height ${height}`;
          assert.ok(Math.abs(height - 0.04) < 1e-6, label);
          assert.ok(Math.hypot(poses[p + 9], poses[p + 10]) < 1e-6, label);
          assert.ok(Math.abs(vels[v + 2]) < 1e-5, label);
        }
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A rolling body keeps traction on a rough support during a second contact', async () => {
  const file = new URL('../scenarios/12_thin_plates_and_cards.json', import.meta.url);
  const source = JSON.parse(readFileSync(file, 'utf8'));
  // An unfiltered RMS check covers all dynamic bodies in the original scene.
  // Keep those 16 bodies as the denominator when adding 300 bystanders.
  const targets = source.bodies.filter(b => b.motion === 'dynamic').map(b => b.name);
  const check = source.checks.find(c => c.type === 'rms_speed' && (c.bodies ?? targets).includes('pellet_0'));
  const raw = withBystanders(source, 300);
  const scene = new ScenarioData(raw);
  const ids = (check.bodies ?? targets).map(name => scene.byName.get(name).gpuIndex);
  assert.equal(ids.length, 16);
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(scene.totalSteps - scene.stepsPerFrame);
    const before = await engine.readState();
    await engine.stepBatch(scene.stepsPerFrame);
    const { poses, vels } = await engine.readState();
    let motion = 0, speed = 0;
    // The pellets and cards both have their COM at the material origin.
    for (const i of ids) {
      for (let k = 0; k < 3; k++) {
        const j = 16 * i + k;
        const dx = poses[j] - before.poses[j] + (poses[j + 4] - before.poses[j + 4]);
        motion += (dx * raw.output_hz) ** 2;
        speed += vels[12 * i + k] ** 2;
      }
    }
    const rms = Math.sqrt(Math.max(motion, speed) / ids.length);
    assert.ok(rms <= check.max, 'last frame RMS speed ' + rms);
  } finally {
    engine.destroy();
  }
});

test('Fast landings transfer load to the nearest layer without crushing a thin stack', async () => {
  const { device } = await initWebGPU();
  const raw = JSON.parse(readFileSync(new URL('../scenarios/12_thin_plates_and_cards.json', import.meta.url)));
  const scene = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  const cards = raw.bodies.filter(b => b.name.startsWith('card_') && b.motion === 'dynamic');
  const thickness = 2 * raw.shapes[cards[0].shape].base.half[2];
  const slot = 0;
  let step = 0;
  try {
    while (step < scene.totalSteps) {
      const n = Math.min(engine.framesPerRead, (scene.totalSteps - step) / scene.stepsPerFrame);
      await engine.stepBatch(n * scene.stepsPerFrame, slot);
      await engine.visitOutputFrames(slot, n, (poses, vels) => {
        step += scene.stepsPerFrame;
        const dz = 0.5 * raw.gravity[2] * raw.dt ** 2 * step * (step + 1);
        for (const [k, b] of cards.entries()) {
          const i = scene.byName.get(b.name).gpuIndex;
          const expected = Math.max(b.pos[2] + dz, (k + 0.5) * thickness);
          const z = poses[i * 16 + 2] + poses[i * 16 + 6];
          assert.ok(Math.abs(z - expected) < 5e-5, `${b.name} step ${step} at ${z} m, expected ${expected} m`);
          if (expected > b.pos[2] + dz) {
            assert.ok(Math.abs(vels[12 * i + 2]) < 1e-3, `${b.name} still moving after impact at step ${step}`);
          }
        }
      });
    }
  } finally {
    engine.destroy();
  }
});

test('A horizontal chain transfers a concentrated load through the swing without opening a link', async () => {
  const { device } = await initWebGPU();
  const raw = stack('heavy_tip_torus_chain');
  const scene = new ScenarioData(raw);
  const links = raw.bodies.map(b => 16 * scene.byName.get(b.name).gpuIndex);
  const reach = 2 * (raw.shapes.link.R - raw.shapes.link.r);
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  let low = Infinity, maxSpacing = 0;
  try {
    for (let first = 1; first < scene.nFrames; ) {
      const count = Math.min(engine.framesPerRead, scene.nFrames - first);
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, poses => {
        let last = null;
        for (const i of links) {
          const x = [0, 1, 2].map(k => poses[i + k] + poses[i + 4 + k]);
          if (last) maxSpacing = Math.max(maxSpacing, Math.hypot(...x.map((v, k) => v - last[k])));
          last = x;
        }
        low = Math.min(low, last[2]);
      });
      first += count;
    }
  } finally {
    engine.destroy();
  }
  assert.ok(low >= 0.1 && low < 0.12, 'lowest tip height ' + low);
  assert.ok(maxSpacing <= reach + 0.0008, 'link spacing ' + maxSpacing);
});
