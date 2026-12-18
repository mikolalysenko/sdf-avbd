import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { ScenarioData } from '../src/core/scenario.js';
import { matVec, quatToMat } from '../src/core/math.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { WGSL_COMMON } from '../src/gpu/wgsl_common.js';
import { WGSL_RIGID_MATCH } from '../src/gpu/wgsl_narrowphase.js';

test('A refreshed rigid patch transfers each compatible load at most once', async () => {
  const { device } = await initWebGPU();
  const size = 8 * 4;
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const module = device.createShaderModule({ code: `
      ${WGSL_COMMON}
      const K_MAX = 8u;
      const WITNESS_STRIDE = 4u;
      var<private> pair_cache: array<vec4f, 36>;
      @group(0) @binding(0) var<storage, read_write> out: array<u32, 8>;
      ${WGSL_RIGID_MATCH}
      @compute @workgroup_size(1)
      fn check() {
        let n = vec3f(0, 0, 1);
        let a = vec3f(0.5, 0, 0);
        let b = vec3f(-0.5, 0, 0);
        for (var k = 0u; k < K_MAX; k++) {
          let wb = 4u + WITNESS_STRIDE * k;
          pair_cache[wb] = vec4f(a, 0);
          pair_cache[wb + 1u] = vec4f(b, 0);
          pair_cache[wb + 3u].w = oct_pack_f32(n);
        }
        // Reject a point on a different face and two points that only
        // match on one body. Slot 7 is close but less accurate than 3.
        pair_cache[7].w = oct_pack_f32(normalize(vec3f(1, 0, 1)));
        pair_cache[8].x += 0.2;
        pair_cache[13].x += 0.2;
        pair_cache[32].x += 0.05;
        var mask = 0u;
        for (var k = 0u; k < 6u; k++) {
          out[k] = take_rigid_witness(4u, K_MAX, a, b, n, 0.01, &mask);
        }
        out[6] = mask;
        var next_pair = 0u;
        out[7] = take_rigid_witness(4u, 4u, a, b, n, 0.01, &next_pair);
      }` });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    assert.deepEqual([...new Uint32Array(read.getMappedRange())], [3, 4, 5, 6, 7, 8, 0xf8, 3]);
    read.unmap();
  } finally {
    output.destroy();
    read.destroy();
  }
});

test('Deformable manifolds span subgroups and partial workgroups on both dispatch paths', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'pads', dt: 1 / 240, duration: 0.1, output_hz: 40, gravity: [0, 0, -1],
    shapes: { pad: { type: 'box', half: [0.023, 0.027, 0.02], round: 0.001 } },
    bodies: [
      { name: 'base', motion: 'static', shape: { type: 'box', half: [1, 1, 0.1] }, pos: [0, 0, -0.1] },
      ...Array.from({ length: 117 }, (_, i) => ({
        name: 'pad_' + i, motion: 'dynamic', shape: 'pad', mass: 0.09, mu: 0.5,
        pos: [(i % 13 - 6) / 10, (Math.floor(i / 13) - 4) / 10, 0.02],
        modes: [{ type: 'exp_diag', g: [-0.35, -0.35, 1] }],
        coords: [{ min: -0.2, max: 0.2, spring: { k: 0, d: 0.45, rest: 0 } }],
        material: { E: 30000, nu: 0.3 },
      })),
    ],
    checks: [],
  });
  let separate;
  for (const options of [{ fuseWriteback: false }, { fuseWriteback: true }, { directMaxItems: 0 }, { polishLanes: 1, emitLanes: 1 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      await engine.stepBatch(scene.stepsPerFrame);
      const { counters, contacts } = await engine.readActiveContacts();
      assert.equal(counters.overflow, 0);
      assert.ok(counters.polishPairs > 64);
      assert.ok(counters.bnbPairs > 0);
      const base = scene.byName.get('base').gpuIndex;
      const supported = new Set();
      for (const c of contacts) {
        assert.ok(c.a === base || c.b === base);
        assert.ok(c.penK > 0 && c.lamN <= 0);
        if (c.lamN < 0) supported.add(c.a === base ? c.b : c.a);
      }
      assert.equal(supported.size, scene.numDynamic);
      // Several frames of warm starts exercise every row beyond the
      // first workgroup as well as the partially occupied last group.
      if (options.fuseWriteback !== undefined) {
        assert.equal(engine.fusedWriteback, options.fuseWriteback &&
          device.limits.maxStorageBuffersPerShaderStage >= 9);
        await engine.stepBatch(scene.totalSteps - scene.stepsPerFrame);
        const { poses, vels } = await engine.readState();
        const bits = [poses, vels].map(a => new Uint32Array(a.buffer, a.byteOffset, a.length));
        if (separate) assert.deepEqual(bits, separate, 'cache fusion changed a pad trajectory');
        else separate = bits;
      }
    } finally {
      engine.destroy();
    }
  }
});

test('Paired rigid polishing preserves short and long manifolds across a partial workgroup', async () => {
  const { device } = await initWebGPU();
  const x = i => (i % 33 - 16) * 0.25;
  const y = i => (Math.floor(i / 33) - 16) * 0.25;
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'mixed', dt: 1 / 240, duration: 1 / 30, output_hz: 30, gravity: [0, 0, -9.81],
    shapes: {
      pad: { type: 'box', half: [0.09, 0.09, 0.1] },
      bead: { type: 'sphere', r: 0.04 },
      tile: { type: 'box', half: [0.037, 0.037, 0.037], round: 0.003 },
    },
    bodies: [
      // Offsets give the pads different material coordinates. On a
      // staggered search, accidentally reading the next pair's cached
      // witness can then move a loaded point and change its pressure.
      ...Array.from({ length: 1057 }, (_, i) => ({
        name: 'pad' + i, motion: 'static', shape: 'pad',
        pos: [x(i) + (i % 5 - 2) * 0.017, y(i) + (i % 7 - 3) * 0.014, -0.1],
      })),
      ...Array.from({ length: 1057 }, (_, i) => ({
        name: 'b' + i, motion: 'dynamic', shape: i % 2 ? 'tile' : 'bead', mass: 0.2, mu: 0.5,
        pos: [x(i), y(i), 0.04],
      })),
    ],
    checks: [],
  });
  async function run(options) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.equal(engine.polishWidth, Math.min(engine.lanes, options.polishLanes ?? 2));
      await engine.stepBatch(scene.stepsPerFrame);
      const { counters, contacts } = await engine.readActiveContacts();
      assert.equal(counters.overflow, 0);
      assert.ok(counters.polishPairs > 900);
      assert.ok(counters.bnbPairs > 0);
      const rows = Array.from({ length: scene.numDynamic }, () => []);
      for (const c of contacts) rows[Math.min(c.a, c.b)].push(c.lamN);
      assert.ok(rows.every(r => r.some(f => f < 0)));
      assert.ok(rows.some(r => r.length === 1) && rows.some(r => r.length > 2));
      return { rows: rows.flatMap(r => [r.length, ...r.sort((a, b) => a - b)]), ...await engine.readState() };
    } finally {
      engine.destroy();
    }
  }
  const ref = await run({ polishLanes: 1 });
  const paired = await run({});
  for (const key of ['rows', 'poses', 'vels']) {
    assert.equal(paired[key].length, ref[key].length);
    ref[key].forEach((v, i) => assert.ok(Math.abs(paired[key][i] - v) <= 2e-6 * (1 + Math.abs(v)),
      `${key}[${i}] ${paired[key][i]} vs ${v}`));
  }
});

test('Parallel elastic row insertion preserves both sides and the high-degree fallback', async () => {
  const { device } = await initWebGPU();
  const bodies = [];
  const counts = [8, 65]; // Up to eight rows per neighbour.
  for (const [i, n] of counts.entries()) {
    for (let j = 0; j < n; j++) {
      if (j === 4) bodies.push({
        name: 'pad' + i, motion: 'dynamic', shape: { type: 'box', half: [0.45, 0.45, 0.05] },
        mass: 0.35, pos: [1.5*i, 0, 0.05],
        modes: [{ type: 'exp_diag', g: [-0.5, -0.5, 1] }],
        coords: [{ min: -0.35, max: 0.35, spring: { k: 0, d: 0.8, rest: 0 } }],
        material: { E: 45000, nu: 0.35 },
      });
      bodies.push({
        name: `ball${i}_${j}`, motion: 'static', shape: 'ball',
        pos: [1.5*i + (j%9 - 4)*0.09, (Math.floor(j/9) - 3)*0.09, -0.02],
      });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'many-neighbours', dt: 1/120, duration: 1/30, output_hz: 120,
    shapes: { ball: { type: 'sphere', r: 0.02 } }, gravity: [0, 0, -9.81], bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { counters, contacts } = await engine.readActiveContacts();
    assert.equal(counters.contacts, contacts.length);
    const graph = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, engine.bufSolverWs.size));
    for (const [i, count] of counts.entries()) {
      const b = scene.byName.get('pad' + i).gpuIndex;
      const offset = engine.csrBaseU32 + graph[128 + engine.bodyStride + b];
      const degree = graph[128 + b];
      const items = Array.from(graph.subarray(offset, offset + degree));
      const rows = [];
      for (const [ci, row] of contacts.entries()) {
        if (row.a === b) rows.push([row.b, ci]);
        if (row.b === b) rows.push([row.a, ci | (1 << 29)]);
      }
      assert.equal(new Set(rows.map(([other]) => other)).size, count);
      assert.equal(degree <= 64, i === 0);
      rows.sort(([a, x], [b, y]) => a - b || x - y);
      const expected = rows.map(([, tag]) => tag);
      if (i === 0) assert.deepEqual(items, expected);
      else assert.deepEqual(items.sort(), expected.sort());
    }
  } finally {
    engine.destroy();
  }
});

// Read the finished graph at an output frame. Check both directions
// against the emitted rows, including repeated witnesses of one pair.
async function checkRigidAdjacency(engine, graph, numRows) {
  const hot = new Uint32Array(await engine._readBuffer(engine.bufContactsHot, numRows * 48));
  const expected = Array.from({ length: engine.scenario.numDynamic }, () => []);
  const endpoint = (i, side) => hot[12 * i + side] & 0x7fffff;
  for (let i = 0; i < numRows; i++) {
    if (!hot[12 * i] && !hot[12 * i + 1]) continue;
    for (let side = 0; side < 2; side++) {
      expected[endpoint(i, side)]?.push({ other: endpoint(i, 1 - side), tag: i | (side << 29) });
    }
  }
  for (const [i, rows] of expected.entries()) {
    rows.sort((a, b) => a.other - b.other);
    const start = engine.csrBaseU32 + graph[128 + engine.bodyStride + i];
    assert.equal(graph[128 + i], rows.length);
    assert.deepEqual([...graph.subarray(start, start + rows.length)], rows.map(r => r.tag), 'body ' + i);
  }
}

test('A panel on many supports receives every manifold in neighbour order', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'panel', dt: 1 / 240, duration: 0.125, output_hz: 240, gravity: [0, 0, -9.81],
    shapes: { pad: { type: 'box', half: [0.027, 0.027, 0.025] } },
    bodies: [
      { name: 'panel', motion: 'dynamic', shape: { type: 'box', half: [0.38, 0.34, 0.04] }, pos: [0, 0, 0.04], mass: 1 },
      ...Array.from({ length: 72 }, (_, i) => {
        const k = (i * 37) % 72;
        return { name: 'pad' + i, motion: 'static', shape: 'pad', pos: [
          ((k % 9) - 4) * 0.08, (Math.floor(k / 9) - 3.5) * 0.08, -0.025,
        ] };
      }),
    ],
    checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.multiLaneRigid);
    await engine.stepBatch(1);
    const { counters, contacts } = await engine.readActiveContacts();
    assert.equal(counters.overflow, 0);
    assert.equal(new Set(contacts.map(c => c.b)).size, 72);
    assert.ok(contacts.length > 72);
    const graph = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, engine.bufSolverWs.size));
    await checkRigidAdjacency(engine, graph, counters.contacts);
  } finally {
    engine.destroy();
  }
});

async function checkRigidWitnessCache(engine, numRows, contacts) {
  const { bufPairCache, bufPairWs, numCacheSlots, stampOffsetU32, cacheRows } = engine;
  const pairs = new Uint32Array(await engine._readBuffer(bufPairWs, 4 * (stampOffsetU32 + numCacheSlots)));
  const cache = new Uint32Array(await engine._readBuffer(bufPairCache, bufPairCache.size));
  assert.equal(engine.bufContactsHot.size, engine.maxContacts * 48);
  const hot = new Uint32Array(await engine._readBuffer(engine.bufContactsHot, numRows * 48));
  const graph = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, engine.bufSolverWs.size));
  const active = (i) => i < engine.scenario.numDynamic && graph[128 + 2 * engine.bodyStride + i] !== 0;
  const cf = new Float32Array(cache.buffer);
  const hf = new Float32Array(hot.buffer);
  const bank = 16 * (numCacheSlots + (engine.stepIndex & 1) * cacheRows);
  const dual = 16 * numCacheSlots + 32 * cacheRows;
  assert.equal(bufPairCache.size, 64 * numCacheSlots + 144 * cacheRows);
  assert.equal(engine.bufContactsCold.size, 64);
  const output = new Map();
  let j = 0;
  for (let i = 0; i < numRows; i++) {
    if (hot[12 * i] || hot[12 * i + 1]) output.set(i, contacts[j++]);
  }
  assert.equal(output.size, contacts.length);
  const seen = new Set();
  for (let slot = 0; slot < numCacheSlots; slot++) {
    if (pairs[stampOffsetU32 + slot] !== engine.stepIndex + 1) continue;
    const header = 16 * slot;
    const first = cache[header + 3] & 0x3fffffff;
    const count = cache[header + 2];
    for (let i = first; i < first + count; i++) {
      assert.ok(i < numRows && !seen.has(i));
      seen.add(i);
      const row = 12 * i;
      const witness = bank + 16 * i;
      const d = dual + 4 * i;
      const c = output.get(i);
      assert.equal(hot[row] & 0x7fffff, cache[header]);
      assert.equal(hot[row + 1] & 0x7fffff, cache[header + 1]);
      assert.ok(Math.abs(Math.hypot(...c.normal) - 1) < 1e-6);
      assert.ok(c.pWorld.every(Number.isFinite));
      const center = engine.scenario.bodies[c.a].pos0;
      const up = center[2] > engine.scenario.bodies[c.b].pos0[2];
      assert.ok(c.normal[2] * (up ? 1 : -1) > 0.95);
      assert.ok(Math.abs(c.pWorld[2] - (c.nameB === 'floor' ? 0 : 0.05)) < 0.001);
      const x = center[0] + (c.nameA === 'slider' ? 3 * engine.stepIndex * engine.scenario.dt : 0);
      assert.ok(Math.abs(c.pWorld[0] - x) < 0.05 && Math.abs(c.pWorld[1] - center[1]) < 0.03);
      assert.equal(c.gapRaw, hf[row + 5]);
      if (cf[d] !== 0) assert.equal(cf[d] > 0, !!(hot[row + 1] & 0x800000));
      assert.deepEqual([...cf.subarray(witness, witness + 3)], c.XA);
      assert.deepEqual([...cf.subarray(witness + 4, witness + 7)], c.XB);
      assert.equal(cache[witness + 7], hot[row + 7]); // start gap
      assert.ok(cf[witness + 11] > 0 && cf[witness + 15] > 0);
      assert.equal(Math.abs(cf[d]), Math.abs(c.lamN));
      assert.equal(Math.abs(cf[d + 1]), c.penK);
      assert.ok(c.penK > 0 && c.lamN <= 0);
      assert.ok(Math.hypot(cf[d + 2], cf[d + 3]) <= c.mu * -c.lamN * 1.00003);
      if (!engine.finalDual || active(c.a) || active(c.b)) {
        assert.equal(Math.abs(hf[row + 8]), Math.abs(c.lamN));
        assert.equal(hf[row + 11], c.penK);
      }
    }
  }
  assert.ok(seen.size > engine.scenario.numDynamic);
  return [cache.slice(bank, bank + numRows * 16), cache.slice(dual, dual + numRows * 4)];
}

async function liveRigidPatches(engine) {
  const { numCacheSlots, stampOffsetU32 } = engine;
  const stamps = new Uint32Array(await engine._readBuffer(engine.bufPairWs, 4 * numCacheSlots, 4 * stampOffsetU32));
  const headers = new Uint32Array(await engine._readBuffer(engine.bufPairCache, 64 * numCacheSlots));
  const patches = [];
  for (let i = 0; i < numCacheSlots; i++) {
    if (stamps[i] !== engine.stepIndex * engine.substeps + 1) continue;
    const [a, b, count, flags] = headers.subarray(16 * i, 16 * i + 4);
    if (count) patches.push({ slot: i, a, b, count, first: flags & 0x3fffffff });
  }
  return patches;
}

test('An empty swept search retires its old patch before the geometry banks swap', async () => {
  // A knot brushes the rim of a turning cup. Vary the offset across
  // independent copies so some lose contact during the second sweep.
  // A stale header would read the new occupant of the previous row.
  const bodies = [{ name: 'floor', motion: 'static', pos: [0, 0, -3],
    shape: { type: 'box', half: [0.1, 0.1, 0.02] } }];
  const material = { motion: 'dynamic', density: 1200, mu: 0.5 };
  for (let i = 0; i < 64; i++) {
    const col = i % 8, row = Math.floor(i / 8);
    const x = 0.2 * col, y = 0.2 * row;
    bodies.push({ ...material, name: 'cup' + i, shape: 'cup', pos: [x, y, 0],
      quat: [0.602727, -0.281611, 0.431961, 0.608954],
      vel: [0.255928, -0.423255, -0.338912], omega: [-6.465454, -27.317493, -7.649176] });
    bodies.push({ ...material, name: 'knot' + i, shape: 'knot',
      pos: [x + 0.023724 + 0.014 * (col / 8 - 0.5), y + 0.015636, 0.034811 + 0.012 * (row / 8 - 0.5)],
      quat: [0.497779, -0.651992, 0.026919, 0.571312],
      vel: [0.114472, -0.117432, -1.556340], omega: [-23.925138, -20.316542, -3.548831] });
  }
  const scene = new ScenarioData(await resolveShapeAssets({
    format: 'sdp-scenario-2', id: 'rim', dt: 1 / 600, duration: 1 / 300, output_hz: 300,
    gravity: [0, 0, -9.81], bodies, checks: [],
    shapes: {
      cup: { type: 'grid', file: 'cup.sdfgrid' },
      knot: { type: 'grid', file: 'trefoil_knot.sdfgrid' },
    },
  }, name => readFile(new URL('../examples/meshes/' + name, import.meta.url))));
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.equal(engine.substeps, 1);
    await engine.stepBatch(scene.stepsPerFrame);
    const { counters } = await engine.readActiveContacts();
    assert.ok(counters.swept > 0 && counters.contacts > 0);
    const hot = new Uint32Array(await engine._readBuffer(engine.bufContactsHot, counters.contacts * 48));
    const patches = await liveRigidPatches(engine);
    assert.ok(patches.length > 0);
    for (const { a, b, first, count } of patches) {
      for (let i = first; i < first + count; i++) {
        assert.ok(i < counters.contacts);
        assert.equal(hot[12 * i] & 0x007fffff, a);
        assert.equal(hot[12 * i + 1] & 0x007fffff, b);
      }
    }
  } finally {
    engine.destroy();
  }
});

test('A crowded hash set keeps every supported pair warm across a cache resize', async () => {
  // In a 512-set cache these 13 dynamic / fixed IDs all hash to set 29.
  // Align the remaining supports one to one. Increasing x keeps the
  // dynamic bodies in Morton order and fixed IDs follow them unchanged.
  const crowded = [[1, 69], [9, 80], [11, 107], [22, 83], [27, 64], [31, 120], [33, 113],
    [42, 79], [43, 87], [45, 93], [48, 67], [55, 102], [63, 73]];
  const ids = Array.from({ length: 64 }, (_, i) => i);
  const free = ids.filter(i => !crowded.some(([a]) => a === i));
  const supports = new Map(crowded.map(([a, b]) => [b, a]));
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'cache_collision', dt: 1 / 240, duration: 0.05, output_hz: 60,
    gravity: [0, 0, -9.81],
    shapes: { block: { type: 'box', half: [0.03, 0.03, 0.025], round: 0.001 } },
    bodies: [
      ...ids.map(i => ({ name: 'load' + i, motion: 'dynamic', shape: 'block', mass: 1, pos: [i / 8, 0, 0.025] })),
      ...ids.map(i => ({ name: 'pad' + i, motion: 'static', shape: 'block',
        pos: [(supports.get(64 + i) ?? free.shift()) / 8, 0, -0.025] })),
    ],
    checks: [],
  });
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.multiLaneRigid);
    assert.equal(engine.numCacheSets, 512);
    let previous;
    for (let frame = 0; frame < 3; frame++) {
      if (frame === 1) assert.ok(engine._growTo({ contacts: engine.maxContacts + 1024 }));
      await engine.stepBatch(scene.stepsPerFrame);
      const slots = new Map();
      for (const { slot, a, b } of await liveRigidPatches(engine)) {
        assert.equal(scene.bodies[a].pos0[0], scene.bodies[b].pos0[0]);
        assert.ok(!slots.has(a));
        slots.set(a, slot);
      }
      assert.equal(slots.size, 64);
      if (previous) assert.deepEqual(slots, previous);
      previous = slots;
    }
  } finally {
    engine.destroy();
  }
});

test('Simultaneous impacts against much lighter bodies share the load without a penalty spike', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120, mass = 0.18;
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'tile-wall', dt, duration: 3*dt, output_hz: 40, gravity: [0, 0, -9.81],
    shapes: { tile: { type: 'box', half: [0.038, 0.038, 0.038], round: 0.002 } },
    bodies: [
      { name: 'base', motion: 'static', shape: { type: 'box', half: [6, 4, 0.1] }, pos: [0, 0, -0.1], mu: 0.6 },
      { name: 'striker', motion: 'dynamic', shape: { type: 'sphere', r: 0.3 }, mass: 1000*mass,
        pos: [-0.46, 0, 0.48], vel: [9, 0, 0], mu: 0.5 },
      { generator: 'grid_3d', name_prefix: 'tile_', motion: 'dynamic', shape: 'tile', mass, mu: 0.5,
        count: [8, 12, 12], origin: [0, -0.517, 0.0402], spacing: [0.094, 0.094, 0.0804] },
    ],
    checks: [],
  });
  for (const mlFuseDual of [true, false]) {
    const engine = await GpuSdfEngine.create(device, scene, { mlFuseDual });
    try {
      await engine.stepBatch(scene.totalSteps);
      const { counters, contacts } = await engine.readActiveContacts();
      assert.equal(counters.overflow, 0);
      const id = scene.byName.get('striker').gpuIndex;
      const hits = contacts.filter(c => (c.a === id || c.b === id) && (c.sweptLocked || c.gapDyn < -0.002));
      assert.ok(hits.filter(c => c.lamN < 0).length >= 8);
      // Effective mass is bounded by one tile. Allow for the half
      // precision square root carried by the rigid contact record.
      for (const { penK } of hits) assert.ok(penK > 0 && penK <= 64 * mass / (dt*dt) * 1.002, `k = ${penK}`);
      const { vels } = await engine.readState();
      assert.ok(vels[12*id] > 7 && vels[12*id] < 9);
    } finally {
      engine.destroy();
    }
  }
});

test('Fusing rigid dual updates applies every contact once in colour order', async () => {
  const { device } = await initWebGPU();
  // Disjoint impacts have no reduction-order ambiguity. Include a
  // static endpoint, two dynamic colours, sliding, and moving origins.
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'impacts', dt: 1/240, duration: 1/30, output_hz: 60, gravity: [0, 0, 0],
    shapes: { bead: { type: 'sphere', r: 0.04 } },
    bodies: [
      { name: 'fixed', motion: 'static', shape: 'bead', pos: [-1, 0, 0] },
      { name: 'moving', motion: 'dynamic', shape: 'bead', mass: 0.25, pos: [-1, 0, 0.091], vel: [0.1, 0, -0.8] },
      ...[0, 1].map(i => ({
        generator: 'grid_3d', name_prefix: 'bead_' + i + '_', motion: 'dynamic', shape: 'bead',
        count: [32, 16, 1], spacing: [0.2, 0.2, 0.2], origin: [20, 10, 0.091*i],
        mass: 0.1 + i*0.1, mu: 0.35, vel: [0.2*i, 0, 0.4 - 0.8*i],
      })),
    ],
    checks: [],
  });
  async function impact(batch, mlFuseDual, mlRefine = false, mlSubgroups = true, merged = false) {
    const engine = await GpuSdfEngine.create(device, batch, { mlFuseDual, mlRefine, mlSubgroups });
    try {
      assert.ok(engine.multiLaneRigid);
      // Exercise the sparse-colour loop even on a two-colour graph.
      // Every bucket here is larger than a workgroup.
      if (merged && engine.rigidSubgroups) engine.gridColors = 0;
      await engine.stepBatch(batch.stepsPerFrame);
      const { contacts } = await engine.readActiveContacts();
      const rows = contacts.map(({ a, b, lamN, penK }) => [a, b, lamN, penK]).sort((a, b) => a[0] - b[0]);
      assert.ok(rows.filter(r => r[2] < 0).length >= 513);
      return { rows, ...await engine.readState() };
    } finally {
      engine.destroy();
    }
  }
  function compare(fused, reference, rowTolerance = 2e-6) {
    // The fused entry point can contract an extra multiply-add.
    for (const field of ['rows', 'poses', 'vels']) {
      const tolerance = field === 'rows' ? rowTolerance : 2e-6;
      const a = field === 'rows' ? fused.rows.flat() : fused[field];
      const b = field === 'rows' ? reference.rows.flat() : reference[field];
      assert.equal(a.length, b.length);
      for (let i = 0; i < a.length; i++) {
        assert.ok(Math.abs(a[i] - b[i]) <= tolerance * (1 + Math.abs(b[i])), `${field}[${i}] ${a[i]} vs ${b[i]}`);
      }
    }
  }
  compare(await impact(scene, true), await impact(scene, false));

  // With gravity the shorter batched schedule can mistake the heavier
  // body's smaller first correction for convergence during the impact.
  // Compare both dynamic endpoints and their shared normal multiplier.
  // 3,185 rows per colour cover four 768-body batches and a partial
  // batch. The reference uses the workgroup-memory reduction so it
  // cannot silently skip the same slot as the subgroup kernel.
  const falling = new ScenarioData({
    ...scene.raw, gravity: [0, 0, -9.81],
    bodies: scene.raw.bodies.slice(2).map(b => ({ ...b, count: [65, 49, 1] })),
  });
  // The final dual is computed during cache writeback on the compact path.
  const refined = await impact(falling, true, true);
  compare(refined, await impact(falling, true, false, false), 1e-5);
  compare(refined, await impact(falling, true, true, true, true));
});

test('Single-workgroup rigid graph and islands include contacts after empty manifold slots', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240;
  // The bounds of these parallel rods overlap but the rods do not.
  // Only the pairs of approaching beads touch.
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'rods', dt, duration: dt, output_hz: 240, gravity: [0, 0, -9.81],
    shapes: {
      rod: { type: 'capsule', r: 0.006, half_length: 0.1 },
      bead: { type: 'sphere', r: 0.025 },
    },
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [4, 4, 0.1] }, pos: [0, 0, -0.1] },
      ...Array.from({ length: 80 }, (_, i) => ({
        name: 'rod' + i, motion: 'dynamic', shape: 'rod', mass: 0.1, pos: [0.01 * i, 0.01 * i, 0.2],
      })),
      ...Array.from({ length: 16 }, (_, i) => ({
        name: 'bead' + i, motion: 'dynamic', shape: 'bead', mass: 0.2,
        pos: [0.5 + 0.1 * (i >> 1), 0, 0.2 + 0.051 * (i % 2)], vel: [0, 0, i % 2 ? -0.8 : 0.8],
      })),
    ],
    checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.multiLaneRigid && engine.smallColour && engine.smallIsland);
    await engine.stepBatch(1);
    const { counters, contacts } = await engine.readActiveContacts();
    assert.equal(counters.overflow, 0);
    assert.ok(counters.polishPairs + counters.bnbPairs > contacts.length);
    assert.equal(contacts.length, 8);
    const n = scene.numDynamic;
    const read = async offset => new Uint32Array(await engine._readBuffer(engine.bufSolverWs, 4 * n, offset * 4));
    const degrees = await read(128);
    const colours = await read(128 + 3 * engine.bodyStride);
    const { vels } = await engine.readState();
    for (const { a, b } of contacts) {
      assert.equal(degrees[a], 1);
      assert.equal(degrees[b], 1);
      assert.notEqual(colours[a], colours[b]);
      // Both endpoints must also be in the same free island for the
      // momentum projection to recover their common fall velocity.
      const vz = 0.5 * (vels[12 * a + 2] + vels[12 * b + 2]);
      assert.ok(Math.abs(vz + 9.81 * dt) < 1e-5, 'island velocity ' + vz);
    }
  } finally {
    engine.destroy();
  }
});

test('Rigid post projection preserves each free island’s COM path and velocity through impact', async () => {
  const { device } = await initWebGPU();
  // Exercise both the small graph and packed rigid paths.
  await checkFreeImpact(device, 20);
  await checkFreeImpact(device, 80);
});

async function checkFreeImpact(device, n) {
  const dt = 1 / 120;
  // Impact above a distant floor. The offset makes a rotation of the
  // body frame change both the position and velocity of the origin.
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'fall', dt, duration: 8 * dt, output_hz: 120, gravity: [0, 0, -9.81],
    shapes: {
      block: {
        type: 'transform', offset: [0.016, -0.008, 0.006],
        child: { type: 'box', half: [0.04, 0.035, 0.04], round: 0.002 },
      },
    },
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [5, 5, 0.1] }, pos: [0, 0, -0.1] },
      ...Array.from({ length: n }, (_, i) => {
        const j = i % 4;
        const angle = i * 0.13;
        return {
          name: 'block' + i, motion: 'dynamic', shape: 'block', mass: [0.2, 0.8, 0.05, 0.2][j], mu: 0.55,
          pos: [Math.floor(i / 4) * 0.45 - 4, 0.004 * j, 3 + 0.098 * j],
          quat: [Math.cos(angle), 0, 0, Math.sin(angle)], vel: [0, 0, -3 - j],
        };
      }),
    ],
    checks: [],
  });
  const cases = [{ smallBook: true }, { smallBook: false }];
  if (n === 20) cases.push({ smallBook: true, lanes: 1, fuseWriteback: false }, { smallBook: true, fuseMax: 0 });
  for (const options of cases) {
    const engine = await GpuSdfEngine.create(device, scene, { ...options, batchOutputFrames: true });
    let step = 0, peakSpin = 0, drift = 0, speed = 0;
    try {
      assert.equal(engine.multiLaneRigid, n === 80);
      assert.equal(engine.smallIsland, options.smallBook);
      if (n === 20) {
        assert.equal(!!engine.P.solve_small_iterations, options.fuseMax !== 0);
        assert.equal(engine.P.solve_small_post, undefined);
      }
      while (step < scene.totalSteps) {
        const n = Math.min(engine.framesPerRead, scene.totalSteps - step);
        await engine.stepBatch(n, 0);
        await engine.visitOutputFrames(0, n, (p, v) => {
          const t = ++step * dt;
          for (let i = 0; i < scene.numDynamic; i += 4) {
            let dz = 0, dv = 0, mass = 0;
            for (let j = 0; j < 4; j++) {
              const b = scene.dynamicInScenarioOrder[i + j];
              const a = 16 * b.gpuIndex, k = 12 * b.gpuIndex;
              const r0 = matVec(quatToMat(b.quat0), b.comRef);
              const r = matVec(quatToMat(p.subarray(a + 8, a + 12)), b.comRef);
              const z = p[a + 2] + p[a + 6] + r[2];
              const vz = v[k + 2] + v[k + 4] * r[1] - v[k + 5] * r[0];
              peakSpin = Math.max(peakSpin, Math.hypot(v[k + 4], v[k + 5]));
              dz += b.mass * (z - b.pos0[2] - r0[2] - b.vel0[2] * t);
              dv += b.mass * (vz - b.vel0[2]);
              mass += b.mass;
              assert.ok(p[a + 12] === 0 && p[a + 13] === 0 && p[a + 14] === 0 && p[a + 15] === 0);
            }
            drift = Math.max(drift, Math.abs(dz / mass + 4.905 * t * (t + dt / engine.substeps)));
            speed = Math.max(speed, Math.abs(dv / mass + 9.81 * t));
          }
        });
      }
      assert.ok(peakSpin > 1, 'impact spin ' + peakSpin);
      assert.ok(drift < 1e-5, 'COM position error ' + drift);
      assert.ok(speed < 1e-4, 'COM velocity error ' + speed);
    } finally {
      engine.destroy();
    }
  }
}

test('Initial layer colours keep vertical neighbours apart and repair lateral conflicts', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240;
  const grid = { generator: 'grid_3d', motion: 'dynamic', shape: 'bead', mass: 0.2 };
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'layers', gravity: [-9.81, 0, 0], dt, duration: dt, output_hz: 240,
    shapes: { bead: { type: 'sphere', r: 0.025 } },
    bodies: [
      { ...grid, name_prefix: 'vertical', count: [2, 128, 128],
        origin: [-4, -6, -8], spacing: [0.0499, 0.1, 0.1] },
      { ...grid, name_prefix: 'lateral', count: [1, 2, 64],
        origin: [-4, -7, -8], spacing: [0.1, 0.0499, 0.1] },
    ],
    checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const n = scene.numDynamic, stride = engine.bodyStride;
    const degrees = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, n * 4, 128 * 4));
    const colours = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, n * 4, (128 + 3 * stride) * 4));
    const ordered = scene.dynamicInScenarioOrder;
    // Grid expansion visits the last coordinate first. The two
    // touching sheets are consecutive blocks in each generator.
    let first = 0;
    for (const size of [128 * 128, 64]) {
      for (let i = first; i < first + size; ++i) {
        const a = ordered[i].gpuIndex, b = ordered[i + size].gpuIndex;
        assert.ok(degrees[a] && degrees[b], 'missing contact ' + i);
        assert.notEqual(colours[a], colours[b], 'colour conflict ' + i);
        assert.ok(Math.max(colours[a], colours[b]) < 2, 'isolated pair used a third colour');
      }
      first += 2 * size;
    }
  } finally {
    engine.destroy();
  }
});

test('Rigid manifolds preserve each incident row and separate both dynamic endpoints', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'manifolds', dt: 1 / 240, duration: 0.125, output_hz: 16, gravity: [0, 0, -9.81],
    shapes: { block: { type: 'box', half: [0.032, 0.028, 0.025], round: 0.001 } },
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [4, 4, 0.1] }, pos: [0, 0, -0.1] },
      { name: 'slider', motion: 'dynamic', shape: 'block', pos: [-2, 0, 0.025], vel: [3, 0, 0], mass: 0.2, mu: 0 },
      { generator: 'grid_3d', name_prefix: 'block_', motion: 'dynamic', shape: 'block',
        count: [24, 24, 2], origin: [-1, -1, 0.025], spacing: [0.09, 0.09, 0.05], mass: 0.2, mu: 0.5 },
    ],
    checks: [],
  });
  for (const lanes of new Set([undefined, 1])) {
    const engine = await GpuSdfEngine.create(device, scene, { lanes });
    try {
      assert.ok(engine.multiLaneRigid);
      await engine.stepBatch(scene.stepsPerFrame);
      // At the odd output frame, move both the live geometry and its
      // dual bank. Check the next (even) output after the resize.
      const first = await engine.readActiveContacts();
      const count = first.counters.contacts;
      const [geometry, dual] = await checkRigidWitnessCache(engine, count, first.contacts);
      const before = engine.cacheRows;
      assert.equal(engine._growTo({ contacts: before + 1024 }), true);
      assert.equal(engine.cacheRows, before + 1024);
      const offset = (engine.numCacheSlots + engine.cacheRows) * 64;
      const read = async (n, start) => new Uint32Array(await engine._readBuffer(engine.bufPairCache, n, start));
      assert.deepEqual(await read(count * 64, offset), geometry);
      assert.deepEqual(await read(count * 16, offset + engine.cacheRows * 64), dual);
      await engine.stepBatch(scene.stepsPerFrame);
      const { counters, contacts } = await engine.readActiveContacts();
      assert.equal(counters.overflow, 0);
      assert.ok(counters.polishPairs > 0 && counters.bnbPairs > 0);
      assert.ok(contacts.length > 2 * scene.numDynamic);
      assert.ok(counters.contacts > count / 2);
      await checkRigidWitnessCache(engine, counters.contacts, contacts);
      const graph = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, engine.bufSolverWs.size));
      await checkRigidAdjacency(engine, graph, counters.contacts);
      const degree = new Uint32Array(scene.numBodies);
      const color = (i) => graph[128 + 3 * engine.bodyStride + i];
      // Every flagged body occurs exactly once in the packed suffix of its
      // own colour. The moving slider needs refinement among resting stacks.
      const refined = new Set();
      for (let c = 0; c < engine.activeColors - 1; c++) {
        const start = graph[48 + c];
        const end = start + graph[16 + c];
        const first = graph[80 + c];
        assert.ok(start <= first && first <= end);
        for (let j = first; j < end; j++) {
          const i = graph[128 + 4 * engine.bodyStride + j];
          assert.equal(color(i), c);
          assert.ok(!refined.has(i));
          refined.add(i);
        }
      }
      assert.ok(refined.has(scene.byName.get('slider').gpuIndex));
      assert.ok(refined.size < scene.numDynamic / 2);
      for (const c of contacts) {
        if (c.flags & 64) degree[c.a]++;
        if (c.flags & 128) degree[c.b]++;
        if ((c.flags & 192) === 192) assert.notEqual(color(c.a), color(c.b));
      }
      const { poses, vels } = await engine.readState();
      for (let i = 0; i < scene.numBodies; i++) {
        assert.equal(graph[128 + i], degree[i]);
        if (scene.bodies[i].motion !== 'dynamic') continue;
        assert.ok(degree[i] > 0);
        if (color(i) < engine.activeColors - 1) {
          assert.equal(graph[128 + 2 * engine.bodyStride + i], Number(refined.has(i)));
        }
        const z = poses[16 * i + 2] + poses[16 * i + 6];
        assert.ok(Math.abs(z - scene.bodies[i].pos0[2]) < 0.001, 'stationary stack drifted');
        assert.ok(Math.abs(vels[12 * i + 2]) < 0.01);
      }
    } finally {
      engine.destroy();
    }
  }
});
