// Stage 5: sampled SDFs baked from triangle meshes ("grid" shapes): the baker, the file format, the procedural
// challenge set, and grid shapes in the GPU pipeline next to their analytic twins.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { quatConj, quatMul, quatToMat } from '../src/core/math.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { makeShape } from '../src/core/shapes.js';
import { bakeMeshSdf, bakeFieldSdf, encodeGridFile, decodeGridFile } from '../src/core/mesh_sdf.js';
import { icosphere, boxMesh, challengeMeshes } from '../src/core/mesh_gen.js';

const ENGINE_OPTS = { deviceName: 'test', hasTimestampQuery: false, enableSleeping: false };

async function meshScene(name) {
  const file = new URL(`../examples/${name}.json`, import.meta.url);
  const raw = JSON.parse(await readFile(file, 'utf8'));
  await resolveShapeAssets(raw, rel => readFile(new URL(rel, file)));
  return raw;
}

// On each local z edge the trilinear interpolant is linear. Keep
// crossings in both directions so the mesh can turn upside down.
function surfaceCrossings({ dims: [nx, ny, nz], values, lo, cell }) {
  const face = [];
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    for (let z = 1; z < nz; z++) {
      const i = x + nx * (y + ny * z);
      const a = values[i - nx * ny];
      if ((a > 0) === (values[i] > 0)) continue;
      const h = z - 1 + a / (a - values[i]);
      face.push([lo[0] + x * cell, lo[1] + y * cell, lo[2] + h * cell]);
    }
  }
  assert.ok(face.length > 0);
  return face;
}

function floorGap(poses, body, points) {
  const i = 16 * body.gpuIndex;
  const R = quatToMat(poses.subarray(i + 8, i + 12));
  const z0 = poses[i + 2] + poses[i + 6];
  let gap = Infinity;
  for (const [x, y, z] of points) gap = Math.min(gap, z0 + R[6] * x + R[7] * y + R[8] * z);
  return gap;
}

test('The tilted rim of a baked mesh clears the slab as the face lands', async () => {
  const raw = await meshScene('mesh_drop_pair');
  const face = surfaceCrossings(raw.shapes.gear);
  const scn = new ScenarioData(raw);
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scn, ENGINE_OPTS);
  try {
    const gear = scn.byName.get('gear');
    const stride = Math.round(1 / (raw.output_hz * raw.dt));
    let minGap = Infinity;
    for (let frame = 1; frame <= raw.output_hz * 0.15; frame++) {
      await engine.stepBatch(stride);
      const { poses } = await engine.readState();
      minGap = Math.min(minGap, floorGap(poses, gear, face));
    }
    assert.ok(Math.abs(minGap) <= 0.001, 'minimum rim clearance ' + minGap);
  } finally {
    engine.destroy();
  }
});

test('Fine features in a 512-body pile stay supported through coarse 30 Hz steps', async () => {
  const raw = await meshScene('mesh_pile_512');
  const points = surfaceCrossings(raw.shapes.urchin);
  const scn = new ScenarioData({ ...raw, dt: 1 / 30, output_hz: 30 });
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scn, ENGINE_OPTS);
  try {
    await engine.stepBatch(scn.totalSteps);
    const { poses, vels } = await engine.readState();
    let minGap = Infinity, speed = 0;
    for (const b of scn.dynamicInScenarioOrder) {
      const i = 12 * b.gpuIndex;
      speed = Math.max(speed, Math.hypot(vels[i], vels[i + 1], vels[i + 2]));
      if (b.name.startsWith('urchin_')) minGap = Math.min(minGap, floorGap(poses, b, points));
    }
    assert.ok(Math.abs(minGap) <= 0.003, 'minimum tip clearance ' + minGap);
    assert.ok(speed <= 0.1, 'maximum final speed ' + speed);
  } finally {
    engine.destroy();
  }
});

test('Loaded mesh faces settle without rocking between output frames', async () => {
  const { format, shapes, gravity, bodies: [floor] } = await meshScene('mesh_shoot_16k');
  const bodies = [floor];
  // Four-body columns vary the direction of tilt and the initial
  // clearance. Each bottom gear must flatten against its support.
  const h = Math.SQRT1_2;
  for (let r = 0; r < 16; r++) {
    const a = 2 * Math.PI * r / 16;
    const rotations = [
      [Math.cos(0.008), Math.sin(0.008) * Math.cos(a), Math.sin(0.008) * Math.sin(a), 0],
      [h, 0, h, 0], [Math.cos(0.35), 0, 0, Math.sin(0.35)], [h, 0, h, 0],
    ];
    for (let c = 0; c < 16; c++) {
      const z = 0.0054 + (c - 7.5) * 1e-5;
      for (let i = 0; i < 4; i++) {
        bodies.push({
          motion: 'dynamic', shape: i % 2 ? 'menger_sponge' : 'gear',
          name: `layer${i}_${r}_${c}`, density: 1200, mu: 0.5, quat: rotations[i],
          pos: [(r - 7.5) * 0.1, (c - 7.5) * 0.1, z + 0.0284 * i],
        });
      }
    }
  }
  const scn = new ScenarioData({
    format, id: 'loaded_gears', shapes: { gear: shapes.gear, menger_sponge: shapes.menger_sponge },
    gravity, bodies, dt: 1 / 120, output_hz: 120, duration: 1, checks: [],
  });
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scn, { ...ENGINE_OPTS, batchOutputFrames: true });
  try {
    const bottom = scn.dynamicInScenarioOrder.filter(b => b.name.startsWith('layer0_'));
    const residual = new Float64Array(scn.numDynamic);
    const half = scn.totalSteps / 2;
    let frame = 0;
    const previous = new Float32Array(16 * scn.numBodies);
    while (frame < scn.totalSteps) {
      const count = Math.min(engine.framesPerRead, scn.totalSteps - frame);
      await engine.stepBatch(count, 0);
      await engine.visitOutputFrames(0, count, (poses, vels) => {
        if (++frame < half) return;
        if (frame > half) {
          for (const { gpuIndex: i } of bottom) {
            const q = 16 * i + 8;
            const w = 12 * i + 4;
            const [s, x, y, z] = quatMul(quatConj(previous.subarray(q, q + 4)), poses.subarray(q, q + 4));
            const angle = 2 * Math.atan2(Math.hypot(x, y, z), Math.abs(s));
            const spin = scn.dt * Math.hypot(vels[w], vels[w + 1], vels[w + 2]);
            // Sum excess motion per frame so opposite turns cannot cancel.
            residual[i] += Math.max(0, angle - spin);
          }
        }
        previous.set(poses);
      });
    }
    const worst = Math.max(...residual);
    assert.ok(worst < 0.08, 'cumulative turn beyond recorded spin ' + worst + ' rad');
  } finally {
    engine.destroy();
  }
});

// largest |grid(p) - exact(p)| over points of the sample box within `band` of the surface, and any sign flips beyond it
function compare(grid, exact, band) {
  const shape = makeShape({ type: 'grid', ...grid }, {}, new Map());
  let maxErr = 0, flips = 0;
  const [lo, hi] = [grid.lo, grid.lo.map((v, k) => v + (grid.dims[k] - 1) * grid.cell)];
  let seed = 12345;
  const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
  for (let i = 0; i < 20000; i++) {
    const p = [0, 1, 2].map((k) => lo[k] + rnd() * (hi[k] - lo[k]));
    const e = exact(...p), g = shape.sdfPoint(...p);
    if (Math.abs(e) < band) maxErr = Math.max(maxErr, Math.abs(g - e));
    else if (Math.sign(e) !== Math.sign(g)) flips++;
  }
  return { maxErr, flips };
}

test('Stage 5: baked sphere and box match their exact distances to a fraction of a cell', () => {
  const r = 0.025;
  const sphere = bakeMeshSdf(icosphere(4, r), { res: 40, name: 'sphere' });
  assert.equal(sphere.stats.closed, true);
  assert.equal(sphere.stats.signDisagreements, 0);
  const s = compare(sphere, (x, y, z) => Math.hypot(x, y, z) - r, 3 * sphere.cell);
  // facets of a 4x subdivided icosphere sit up to ~0.03 % of r inside the sphere; trilinear error ~ h^2 / (8 r)
  assert.ok(s.maxErr < 0.35 * sphere.cell, `sphere: max error ${s.maxErr} m near the surface (cell ${sphere.cell} m)`);
  assert.equal(s.flips, 0, 'sphere: no sign flips away from the surface');

  const half = [0.02, 0.012, 0.007];
  const box = bakeMeshSdf(boxMesh(...half), { res: 40, name: 'box' });
  assert.equal(box.stats.closed, true);
  const boxSdf = (x, y, z) => {
    const q = [Math.abs(x) - half[0], Math.abs(y) - half[1], Math.abs(z) - half[2]];
    return Math.hypot(Math.max(q[0], 0), Math.max(q[1], 0), Math.max(q[2], 0)) + Math.min(Math.max(q[0], q[1], q[2]), 0);
  };
  const b = compare(box, boxSdf, 3 * box.cell);
  // trilinear interpolation rounds edges and corners by up to about half a cell
  assert.ok(b.maxErr < 0.6 * box.cell, `box: max error ${b.maxErr} m near the surface (cell ${box.cell} m)`);
  assert.equal(b.flips, 0, 'box: no sign flips away from the surface');
  assert.ok(box.lipschitz_measured >= 1 && box.lipschitz_measured < 1.8, `measured Lipschitz bound ${box.lipschitz_measured}`);
});

test('Stage 5: grid files round-trip within the int16 quantum', () => {
  const g = bakeFieldSdf((x, y, z) => Math.hypot(Math.hypot(x, y) - 0.02, z) - 0.006, [[-0.026, -0.026, -0.006], [0.026, 0.026, 0.006]], { res: 32, name: 'torus' });
  const back = decodeGridFile(encodeGridFile(g));
  assert.deepEqual(back.dims, g.dims);
  assert.deepEqual(back.lo, g.lo);
  assert.equal(back.cell, g.cell);
  let range = 0, err = 0;
  for (let i = 0; i < g.values.length; i++) range = Math.max(range, Math.abs(g.values[i]));
  for (let i = 0; i < g.values.length; i++) err = Math.max(err, Math.abs(back.values[i] - g.values[i]));
  assert.ok(err <= range / 32767 + 1e-9, `quantization error ${err} vs quantum ${range / 32767}`);
});

test('Stage 5: every challenge mesh is closed, consistently oriented and bakes without sign disagreements', () => {
  const meshes = challengeMeshes();
  assert.ok(Object.keys(meshes).length >= 8);
  for (const [name, { mesh }] of Object.entries(meshes)) {
    // at the resolution examples/meshes ships (coarser grids can lose a knot's tight crossings: flood fill and
    // pseudonormal signs then disagree in a cell or two)
    const g = bakeMeshSdf(mesh, { res: 48, name });
    const s = g.stats;
    assert.equal(s.closed, true, `${name} is closed`);
    assert.equal(s.nonManifoldEdges + s.misorientedEdges, 0, `${name} is manifold and consistently oriented`);
    assert.equal(s.signDisagreements, 0, `${name}: flood fill and pseudonormal signs agree`);
    assert.ok(g.values.some((v) => v < 0) && g.values.some((v) => v > 0), `${name} has inside and outside samples`);
  }
});

test('Stage 5: a baked sphere rests on the floor like the analytic sphere it was baked from', async () => {
  const r = 0.03;
  const grid = bakeMeshSdf(icosphere(4, r), { res: 40, name: 'sphere' });
  const scene = {
    format: 'sdp-scenario-2',
    id: 'grid_twin_rest',
    title: 'baked and analytic spheres on a floor',
    dt: 1 / 240,
    duration: 1.0,
    output_hz: 30,
    gravity: [0, 0, -9.81],
    shapes: { baked: { type: 'grid', dims: grid.dims, lo: grid.lo, cell: grid.cell, values: Array.from(grid.values), name: 'sphere' } },
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [0.5, 0.5, 0.05] }, pos: [0, 0, -0.05], mu: 0.6 },
      { name: 'analytic', motion: 'dynamic', shape: { type: 'sphere', r }, pos: [-0.1, 0, r + 0.02], density: 1000, mu: 0.5 },
      { name: 'baked', motion: 'dynamic', shape: 'baked', pos: [0.1, 0, r + 0.02], density: 1000, mu: 0.5 },
    ],
  };
  const gpu = await initWebGPU();
  const scn = new ScenarioData(scene, 'grid_twin_rest');
  const eng = new GpuSdfEngine(gpu.device, scn, ENGINE_OPTS);
  await eng.stepBatch(Math.round(scene.duration / scene.dt));
  const { poses, vels } = await eng.readState();
  const at = (name) => {
    const i = scn.bodies.findIndex((b) => b.name === name);
    return { z: poses[i * 16 + 2] + poses[i * 16 + 6], v: Math.hypot(vels[i * 12], vels[i * 12 + 1], vels[i * 12 + 2]) };
  };
  const a = at('analytic'), b = at('baked');
  assert.ok(Math.abs(a.z - r) < 5e-4, `analytic sphere rests at its radius (z ${a.z})`);
  assert.ok(Math.abs(b.z - a.z) < 0.25 * grid.cell + 5e-4, `baked sphere rests within a quarter cell of the analytic one (z ${b.z} vs ${a.z}, cell ${grid.cell})`);
  assert.ok(a.v < 0.02 && b.v < 0.02, `both at rest (${a.v}, ${b.v} m/s)`);
  eng.destroy?.();
});
