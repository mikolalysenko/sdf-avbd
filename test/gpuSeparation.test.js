import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { matTVec, matVec, quatMul, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

test('Offset columns carry the load across distinct ridges of a contact patch', async () => {
  const { device } = await initWebGPU();
  const fixture = new URL('../scenarios/13_gyroid_blocks_16k.json', import.meta.url);
  const { shapes, bodies: [floor] } = JSON.parse(readFileSync(fixture, 'utf8'));
  // Leave room for a column to topple in any direction. When several
  // rows land on the same ridge the next course rolls off its support.
  const grid = {
    generator: 'grid_3d', name_prefix: 'block', motion: 'dynamic', shape: 'fluted_block', mass: 0.22, mu: 0.55,
    count: [8, 4, 24], origin: [-0.48, -0.24, 0.046], spacing: [0.118, 0.118, 0.083],
    stagger: [0.015, 0.015], yaw_step_per_z: 0.14,
  };
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'stagger', dt: 1 / 120, duration: 1.6, output_hz: 10,
    gravity: [0, 0, -9.81], shapes, bodies: [floor, grid], checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(scene.totalSteps);
    const { poses, vels } = await engine.readState();
    let settled = 0;
    for (const b of scene.dynamicInScenarioOrder) {
      const p = 16 * b.gpuIndex, v = 12 * b.gpuIndex;
      const x = poses[p] + poses[p + 4] - b.pos0[0];
      const y = poses[p + 1] + poses[p + 5] - b.pos0[1];
      const z = poses[p + 2] + poses[p + 6];
      const speed = Math.hypot(vels[v], vels[v + 1], vels[v + 2]);
      assert.ok(z > 0.03 && Number.isFinite(speed));
      if (Math.hypot(x, y) < 0.04 && z > 0.85 * b.pos0[2] && speed < 0.01) ++settled;
    }
    assert.ok(settled > 0.8 * scene.numDynamic, `only ${settled} blocks settled on their columns`);
  } finally {
    engine.destroy();
  }
});

test('Gravity releases unsupported blocks but keeps nearby staggered pairs on their ledges', async () => {
  const fixture = new URL('../scenarios/13_gyroid_blocks_16k.json', import.meta.url);
  const { format, shapes, gravity, bodies: [floor, ...rest] } = JSON.parse(readFileSync(fixture, 'utf8'));
  const { mass, mu, shape } = rest.find(b => b.generator);
  const bodies = [{ ...floor, shape: { ...floor.shape, half: [10, 15, 0.1] } }];
  const pairs = [];
  // The first four offsets are well inside the contact patch. All the
  // others put the upper COM outside the lower body's entire SDF bound.
  for (let i = 0; i < 32; i++) {
    const a = i * Math.PI / 16;
    const quat = [Math.cos(a / 2), 0, 0, Math.sin(a / 2)];
    // Check both shallow and deep compression around the original
    // just-touching pairs. At zero initial velocity, rejecting all
    // uphill projection used to leave the overhang suspended.
    const overlaps = [0.00045, 0, 0.0015];
    for (let j = 0; j < 16 * overlaps.length; j++) {
      const x = (i - 15.5) * 0.58, y = (j - 23.5) * 0.58;
      const column = j % 16, overlap = overlaps[Math.floor(j / 16)];
      const offset = column < 4 ? 0.005 * column : 0.048 + (column - 4) * 0.00195;
      const base = { shape, mu, mass, quat, motion: 'dynamic' };
      const name = `pair_${i}_${j}`;
      bodies.push({ ...base, name: name + '_base', pos: [x, y, 0.04] },
        { ...base, name, pos: [x + offset * Math.cos(a), y + offset * Math.sin(a), 0.12 - overlap] });
      pairs.push({ name, offset, overlap });
    }
  }
  const scn = new ScenarioData({
    format, shapes, bodies, gravity, id: 'ledges', dt: 1 / 120, output_hz: 10, duration: 1.5, checks: [],
  });
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scn);
  try {
    await engine.stepBatch(scn.totalSteps);
    const { poses } = await engine.readState();
    const height = name => {
      const p = 16 * scn.byName.get(name).gpuIndex;
      return poses[p + 2] + poses[p + 6];
    };
    for (const { name, offset, overlap } of pairs) {
      const z = height(name), base = height(name + '_base');
      assert.ok(base > 0.035 && base < 0.06, `${name} base height ${base}`);
      assert.ok(offset < 0.04 ? z > 0.114 && z < 0.126 : z > 0.035 && z < 0.08,
        `${name}, offset ${offset}, overlap ${overlap}, height ${z}`);
    }
  } finally {
    engine.destroy();
  }
});

test('A slow fixed support releases compression without recurring downward velocity', async () => {
  const src = new URL('../scenarios/14_gyroid_stack_100k.json', import.meta.url);
  const { format, gravity, shapes, bodies: [floor, ball, grid] } = JSON.parse(readFileSync(src, 'utf8'));
  const { device } = await initWebGPU();
  const extent = q => {
    const up = quatToMat(q).slice(6);
    return Math.max(0.34, 0.09 + 0.42 * Math.max(...up.map(Math.abs)));
  };
  // The central sphere and up to three capsule tips trade the load.
  // Leave room to roll on one point without a collision with a neighbour.
  for (const [height, hz, fine] of [[0, 120, true], [100000, 120, true], [0, 60, true], [100000, 180, false]]) {
    const at = (x, y, z) => [height + x, y - height, z + height];
    const bodies = [{ ...floor, shape: { ...floor.shape, half: [25, 25, 0.25] }, pos: at(0, 0, -0.25) }];
    for (let j = 0; j < 64; j++) {
      const col = j % 8, row = Math.floor(j / 8);
      const a = 1 + 0.1 * Math.sin(1.2 * j), b = 1 + 0.1 * Math.cos(2.3 * j), c = 1 + 0.12 * Math.sin(1.8 * j);
      const len = Math.hypot(a, b, c), w = Math.sqrt((1 + c / len) / 2);
      const tilt = [w, b / (2 * len * w), -a / (2 * len * w), 0];
      const yaw = 0.718 * j;
      const quat = quatMul([Math.cos(yaw), 0, 0, Math.sin(yaw)], tilt);
      const gap = [-0.003, -0.001, 0, 0.0001, 0.0005, 0.002, 0.008, 0.015][col];
      bodies.push({
        ...ball, name: 'spoke' + j, pos: at(5 * col - 18, 5 * row - 18, extent(quat) + gap), quat,
        vel: [0, 0, -0.01 * row], omega: [0.07 * Math.sin(j), 0.06 * Math.cos(j), 0],
      });
    }
    // A distant ridged brick changes the integration schedule at lower rates.
    if (fine) bodies.push({ ...grid, count: [1, 1, 1], origin: at(22, 22, 0.0403) });
    const scene = new ScenarioData({
      format, id: 'slow_support', shapes, bodies, dt: 1 / hz, gravity, duration: 4, output_hz: 20, checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses, vels } = await engine.readState();
      for (let j = 0; j < 64; j++) {
        const name = 'spoke' + j;
        const id = scene.byName.get(name).gpuIndex, p = 16 * id;
        const bottom = extent(poses.subarray(p + 8, p + 12));
        const gap = (poses[p + 2] - height) + poses[p + 6] - bottom;
        const vz = vels[12 * id + 2];
        // A single point can still roll horizontally. A persistent
        // downward velocity at constant height is spurious.
        assert.ok(Math.abs(gap) < 0.0005, `${name} at ${height} m and ${hz} Hz has a gap of ${gap} m`);
        assert.ok(Math.abs(vz) < 0.001, `${name} at ${height} m and ${hz} Hz has vertical speed ${vz} m/s`);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('An impact reaches the upper layers of a falling column before they pass through the base', async () => {
  const { device } = await initWebGPU();
  const fixture = new URL('../scenarios/13_gyroid_blocks_16k.json', import.meta.url);
  const { shapes } = JSON.parse(readFileSync(fixture, 'utf8'));
  const bodies = [{ name: 'floor', motion: 'static', shape: { type: 'box', half: [8, 8, 0.1] },
    pos: [0, 0, -0.1], mu: 0.55 }];
  // Each column is initially in near-rigid free fall. No two supports
  // have identical yaw, tilt, or lateral velocity. Some columns travel
  // five interlayer gaps in one step before the base hits the floor.
  const layers = 12;
  for (let i = 0; i < 256; i++) {
    const row = Math.floor(i / 16);
    for (let j = 0; j < layers; j++) {
      const yaw = 0.5 * (1.7 * i + 0.15 * j);
      const tilt = 0.03 * Math.cos(i + 2 * j);
      const c = Math.cos(yaw), s = Math.sin(yaw);
      bodies.push({
        name: 'b' + i + '_' + j, motion: 'dynamic', shape: 'fluted_block', mass: 0.22, mu: 0.55,
        pos: [(i % 16 - 8) * 0.42 + 0.007 * Math.cos(i + 4 * j),
          (row - 8) * 0.42 + 0.009 * Math.sin(i + 2 * j), 0.051 + 0.09 * j],
        quat: [c * Math.cos(tilt), s * Math.sin(tilt), c * Math.sin(tilt), s * Math.cos(tilt)],
        vel: [0.08 * Math.cos(i + j), 0.15 * Math.sin(i - j), -3 * (1 + row / 15)],
        omega: [0.2 * Math.sin(i), Math.cos(i - j), 0.55 * Math.sin(j)],
      });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'impact', dt: 1 / 120, duration: 0.2, output_hz: 30,
    gravity: [0, 0, -9.81], bodies, shapes, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    for (let f = 1; f < scene.nFrames; f++) {
      await engine.stepBatch(scene.stepsPerFrame);
      const { poses, vels } = await engine.readState();
      let speed2 = 0;
      for (let i = 0; i < 256; i++) {
        let prev;
        for (let j = 0; j < layers; j++) {
          const name = 'b' + i + '_' + j;
          const id = scene.byName.get(name).gpuIndex;
          const p = [0, 1, 2].map(k => poses[16 * id + k] + poses[16 * id + 4 + k]);
          assert.ok(p[2] > 0.03, `floor crossing by ${name} at frame ${f}`);
          if (prev) {
            const dist = Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]);
            assert.ok(dist > 0.06, `interlayer distance ${dist} at ${name}, frame ${f}`);
          }
          for (let k = 0; k < 3; k++) speed2 += vels[12 * id + k] ** 2;
          prev = p;
        }
      }
      assert.ok(speed2 < scene.numDynamic * 4.5 ** 2, 'column impact failed to arrest the fall');
    }
  } finally {
    engine.destroy();
  }
});

test('A recessed corner contact survives different search offsets and reversed body order', async () => {
  const { device } = await initWebGPU();
  const fixture = new URL('../scenarios/13_gyroid_blocks_16k.json', import.meta.url);
  const { shapes } = JSON.parse(readFileSync(fixture, 'utf8'));
  // A corner of the second solid penetrates the wall of a recess
  // while an opposing exterior face is still clear. Use the relative
  // pose from the impact, at rest, varying only the search phase.
  const offset = [0.00937311, 0.06374343, -0.07623624];
  const quat = [-0.03305036, -0.15318899, 0.09905992, -0.9826637];
  const bodies = [];
  const count = 1024;
  for (let i = 0; i < count; i++) {
    const p = [(i % 32) * 0.32 - 5, Math.floor(i / 32) * 0.32 - 5, 0];
    for (const first of [i % 2 === 0, i % 2 === 1]) {
      bodies.push({
        name: 'p' + bodies.length, shape: 'fluted_block', mass: 0.22, mu: 0.55,
        pos: first ? p : p.map((x, j) => x + offset[j]), quat: first ? [1, 0, 0, 0] : quat,
      });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'recess', dt: 1 / 120, duration: 1 / 120, output_hz: 120,
    gravity: [0, 0, 0], bodies, shapes, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { contacts, counters } = await engine.readActiveContacts();
    assert.equal(counters.overflow, 0);
    const hit = new Set();
    for (const { nameA, nameB, gapRaw } of contacts) {
      const pair = Number(nameA.slice(1)) >> 1;
      assert.equal(pair, Number(nameB.slice(1)) >> 1);
      if (gapRaw < 0) hit.add(pair);
    }
    assert.equal(hit.size, count);
  } finally {
    engine.destroy();
  }
});

test('A corner embedded beyond the nearest ridge leaves the recess in every orientation', async () => {
  const { device } = await initWebGPU();
  const fixture = new URL('../scenarios/13_gyroid_blocks_16k.json', import.meta.url);
  const { shapes } = JSON.parse(readFileSync(fixture, 'utf8'));
  // The same rounded corner starts 6 mm inside another block. With
  // a normal on the wrong side of the ridge it stays there at rest.
  const offset = [-0.0284847, 0.0081407, 0.0807343];
  const relative = [0.3082564, -0.2443972, 0.8254628, -0.4047952];
  const corner = [0.03749, 0.02553, 0.03968];
  const bodies = [];
  const count = 576;
  for (let i = 0; i < count; i++) {
    const p = [(i % 24 - 12) * 0.32, (Math.floor(i / 24) - 12) * 0.32, 0];
    const yaw = i * 1.618, tilt = 1.23 * Math.sin(3 * yaw);
    const q = quatMul([Math.cos(yaw), 0, 0, Math.sin(yaw)], [Math.cos(tilt), Math.sin(tilt), 0, 0]);
    const r = matVec(quatToMat(q), offset);
    const spec = { shape: 'fluted_block', mass: 0.22, mu: 0.55 };
    bodies.push({ ...spec, name: 'a' + i, pos: p, quat: q },
      { ...spec, name: 'b' + i, pos: p.map((x, j) => x + r[j]), quat: quatMul(q, relative) });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'embedded', dt: 1 / 120, duration: 0.6, output_hz: 15,
    gravity: [0, 0, 0], bodies, shapes, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    const shape = scene.byName.get('a0').shape;
    assert.ok(shape.sdfPoint(...corner) <= 0);
    const initial = matVec(quatToMat(relative), corner).map((x, j) => x + offset[j]);
    assert.ok(shape.sdfPoint(...initial) < -0.006);
    await engine.stepBatch(64);
    const { poses } = await engine.readState();
    const rot = k => quatToMat(poses.subarray(k + 8, k + 12));
    for (let i = 0; i < count; i++) {
      const a = 16 * scene.byName.get('a' + i).gpuIndex;
      const b = 16 * scene.byName.get('b' + i).gpuIndex;
      const r = matVec(rot(b), corner).map((x, j) => x +
        (poses[b + j] - poses[a + j]) + (poses[b + j + 4] - poses[a + j + 4]));
      const gap = shape.sdfPoint(...matTVec(rot(a), r));
      assert.ok(gap > -0.001, `corner still embedded by ${-gap} at pair ${i}`);
    }
  } finally {
    engine.destroy();
  }
});

test('A turning block transfers contact to a new ridge on a curved support', async () => {
  const { device } = await initWebGPU();
  const { shapes } = JSON.parse(readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const count = 512, radius = 0.12, dt = 1 / 120;
  const bodies = [];
  // Free flight would embed this point by about 16 mm on the fast
  // drops. The nearby cut in the block has a nearly horizontal normal.
  const ridge = [0.0312, 0.0381, 0.0393];
  for (let i = 0; i < count; ++i) {
    const x = (i % 32 - 16) * 1.04, y = (Math.floor(i / 32) - 8) * 1.04;
    const z = 0.095288 + 0.004 * Math.sin(0.91 * i);
    const fast = i % 2 === 0;
    const yaw = i * 1.618;
    const q = [Math.cos(yaw), 0, 0, Math.sin(yaw)];
    const R = quatToMat(q);
    bodies.push({ name: 'wall' + i, motion: 'static', pos: [x, y, -radius], shape: 'orb', mu: 0.55 },
      { name: 'block' + i, shape: 'fluted_block', mass: 0.22, mu: 0.55, pos: [x, y, z],
        quat: quatMul(q, [-0.15727, -0.28980, -0.89353, 0.30478]),
        vel: matVec(R, [0.794, 0.135, fast ? -6.527 : -1.327]),
        omega: matVec(R, [3.338, fast ? 36 : 12, -13.354]) });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'ridge', dt, duration: dt, output_hz: 120,
    gravity: [0, 0, -9.81], bodies, shapes: { ...shapes, orb: { type: 'sphere', r: radius } }, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(scene.byName.get('block0').shape.sdfPoint(...ridge) <= 0);
    await engine.stepBatch(1);
    const { poses, vels } = await engine.readState();
    for (let i = 0; i < count; ++i) {
      const id = scene.byName.get('block' + i).gpuIndex;
      const k = 16 * id;
      if (i % 2) assert.ok(Math.abs(vels[12 * id + 2] + 1.327 + 9.81 * dt) < 0.001, 'false contact at ' + i);
      const p = matVec(quatToMat(poses.subarray(k + 8, k + 12)), ridge);
      const center = bodies[2 * i].pos;
      const gap = Math.hypot(...p.map((x, j) => x + (poses[k + j] - center[j]) + poses[k + j + 4])) - radius;
      assert.ok(gap > -0.002, `ridge penetrated by ${-gap} at pair ${i}`);
    }
  } finally {
    engine.destroy();
  }
});

test('An inward contact stops two interlocking hooks under tension', async () => {
  const { device } = await initWebGPU();
  const hook = { type: 'union', children: [
    { shape: { type: 'box', half: [0.094, 0.008, 0.02] }, offset: [0, -0.027, 0] },
    { shape: { type: 'box', half: [0.01, 0.0195, 0.02] }, offset: [0.084, -0.0075, 0] },
  ] };
  const bodies = [], axes = [];
  for (let i = 0; i < 576; i++) {
    // Inner tips touch at a separation of 2 * (0.084 - 0.01).
    const angle = (i % 24) * Math.PI / 24;
    const q = [Math.cos(angle), 0, 0, Math.sin(angle)];
    const axis = matVec(quatToMat(q), [1, 0, 0]);
    axes.push(axis);
    const speed = Math.floor(i / 24) * 0.035;
    const p = [(i % 24 - 12) * 0.66, (Math.floor(i / 24) - 12) * 0.66, 0.4];
    const length = 0.148 + 0.0002 * (i % 12 + 1);
    const spec = { shape: 'hook', mass: 1, mu: 0.2 };
    bodies.push({ ...spec, name: 'a' + i, pos: p, quat: q, vel: axis.map(x => -speed * x) },
      { ...spec, name: 'b' + i, pos: p.map((x, j) => x + length * axis[j]),
        quat: quatMul(q, [0, 0, 0, 1]), vel: axis.map(x => speed * x) });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'hooks', dt: 1 / 240, duration: 8 / 240, output_hz: 30,
    gravity: [0, 0, 0], bodies, shapes: { hook }, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(8);
    const { poses } = await engine.readState();
    for (const [i, axis] of axes.entries()) {
      const a = 16 * scene.byName.get('a' + i).gpuIndex;
      const b = 16 * scene.byName.get('b' + i).gpuIndex;
      const span = axis.reduce((sum, u, j) => sum + u *
        ((poses[b + j] - poses[a + j]) + (poses[b + j + 4] - poses[a + j + 4])), 0);
      assert.ok(span < 0.1485 && span > 0.12, `hook separation ${span} at pair ${i}`);
    }
  } finally {
    engine.destroy();
  }
});

test('An empty manifold cannot hide a landing between staggered searches', async () => {
  const { device } = await initWebGPU();
  // The first search sees two parallel faces in the broadphase band.
  // Its surviving leaves polish to positive gaps. A cached lower bound
  // which omitted them used to suppress contact from steps 69 to 79.
  const cube = { type: 'box', half: [0.5, 0.5, 0.5], round: 0.01 };
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'cached-gap', dt: 1 / 480, duration: 0.2,
    output_hz: 120, gravity: [0, 0, -9.81], checks: [],
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [100, 100, 0.5] }, pos: [0, 0, 0], mu: 0.5 },
      ...[1, 2.1].map((z, i) => ({
        name: 'block' + i, motion: 'dynamic', pos: [0, 0, z], shape: cube, mu: 0.5, density: 1,
      })),
    ],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    const z = (poses, i) => {
      const base = 16 * scene.byName.get('block' + i).gpuIndex;
      return poses[base + 2] + poses[base + 6];
    };
    for (const step of [48, 72, 76, 96]) {
      await engine.stepBatch(step - engine.stepIndex);
      const { poses } = await engine.readState();
      const gap = z(poses, 1) - z(poses, 0) - 1;
      const freeGap = 0.1 - 9.81 * step * (step + 1) / (2 * 480 ** 2);
      if (freeGap > 0) assert.ok(Math.abs(gap - freeGap) < 1e-5, `free fall at step ${step}`);
      else assert.ok(gap > -5e-4 && gap < 0.002, `step ${step}, gap ${gap}`);
    }
  } finally {
    engine.destroy();
  }
});
