import assert from 'node:assert/strict';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU, laneWidth } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { adjacencyBase, buildColoringWgsl } from '../src/gpu/wgsl_coloring.js';
import { COUNTER_CONTACTS } from '../src/gpu/wgsl_broadphase.js';

test('GPU adjacency offsets include every block beyond the first 512 and a partial tail', async () => {
  const { device } = await initWebGPU();
  // Exercise the actual scan kernels without allocating shapes or
  // contact rows for half a million bodies. Vary the degree through
  // zeros and reserve the first CSR word as an overrun sentinel.
  const n = 1024 * 512 + 17;
  const blocks = Math.ceil(n / 512);
  const stride = blocks * 512;
  const base = adjacencyBase(stride);
  const module = device.createShaderModule({ code: buildColoringWgsl({
    jointOffsetVec4: 0, couplingOffsetVec4: 0, bodyStride: stride, csrBaseU32: base,
    maxAdjItems: 1, colorListOffsetU32: 1, multiLaneRigid: true,
  }) });
  const params = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const size = 4 * (base + 1);
  const graph = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const degree = i => (i * 7 + 5) % 19;
    device.queue.writeBuffer(params, 32, new Uint32Array([n, n]));
    device.queue.writeBuffer(graph, 128 * 4, Uint32Array.from({ length: n }, (_, i) => degree(i)));
    device.queue.writeBuffer(graph, 4 * base, new Uint32Array([0xdeadbeef]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const [entryPoint, groups] of [['prefix_scan_blocks', blocks], ['prefix_scan_top', 1], ['prefix_scan_add', blocks]]) {
      const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: params } }, { binding: 5, resource: { buffer: graph } }],
      }));
      pass.dispatchWorkgroups(groups);
    }
    pass.end();
    encoder.copyBufferToBuffer(graph, 0, read, 0, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange());
    let total = 0;
    for (let i = 0; i < n; ++i) {
      assert.equal(words[128 + stride + i], total);
      assert.equal(words[128 + 2 * stride + i], total);
      total += degree(i);
    }
    assert.equal(words[1], total);
    assert.equal(words[base], 0xdeadbeef);
  } finally {
    read.destroy();
    graph.destroy();
    params.destroy();
  }
});

test('Separating pairs release their old colours while remaining neighbours stay ordered', async () => {
  const { device } = await initWebGPU();
  const bodies = [];
  for (let pair = 0; pair < 6; ++pair) {
    for (const side of [-1, 1]) {
      bodies.push({ name: 'b' + bodies.length, shape: 'bead', mass: 1,
        pos: [0.3 * pair, 0.01995 * side, 0], vel: [0, pair < 3 ? side * 0.05 : 0, 0] });
    }
  }
  // The hub of a star should get first choice of colour, so its leaves
  // can share a single subsequent sweep even when their hashes differ.
  const hub = bodies.length, joints = [];
  for (let j = 0; j < 5; ++j) {
    bodies.push({ name: 'b' + (hub + j), shape: 'bead', mass: 1, pos: [2 + 0.1 * j, 0, 0] });
    if (j) joints.push({ type: 'distance', a: 'b' + hub, b: 'b' + (hub + j), spring: { stiffness: 100 } });
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'depart', dt: 1 / 240, duration: 16 / 240, output_hz: 240,
    gravity: [0, 0, -1], shapes: { bead: { type: 'sphere', r: 0.02 } }, bodies, joints, checks: [],
  });
  for (const smallBook of [true, false]) {
    const engine = await GpuSdfEngine.create(device, scene, { smallBook });
    try {
      const colours = async () => new Uint32Array(await engine._readBuffer(engine.bufSolverWs,
        4 * bodies.length, 4 * (128 + 3 * engine.bodyStride)));
      await engine.stepBatch(1);
      const initial = await colours();
      await engine.stepBatch(15);
      const final = await colours();
      assert.deepEqual([...initial.slice(hub)], [0, 1, 1, 1, 1]);
      assert.deepEqual(final.slice(hub), initial.slice(hub));
      for (let i = 0; i < hub; i += 2) {
        assert.notEqual(initial[i], initial[i + 1]);
        if (i < 6) {
          assert.equal(final[i], 0);
          assert.equal(final[i + 1], 0);
        } else {
          assert.equal(final[i], initial[i]);
          assert.equal(final[i + 1], initial[i + 1]);
        }
      }
    } finally {
      engine.destroy();
    }
  }
});

test('Rigid rows keep neighbour order and side bits across the fused and scanned graphs', async () => {
  const { device } = await initWebGPU();
  for (const single of [true, false]) {
    // A bead in a corner with neighbours on both sides of its ID.
    const bodies = [
      { name: 'floor', motion: 'static', shape: 'wall', pos: [0, 0, -0.125] },
      { name: 'middle', shape: 'bead', mass: 1, pos: [0, 0, 0] },
      { name: 'right', motion: single ? 'static' : 'dynamic', shape: 'bead', mass: 1, pos: [0.05, 0, 0] },
      { name: 'left', motion: 'static', shape: 'bead', pos: [-0.05, 0, 0] },
    ];
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'corner', dt: 1 / 240, output_hz: 240, duration: 1 / 60,
      gravity: [0, 0, -9.81], bodies, checks: [],
      shapes: { wall: { type: 'box', half: [0.3, 0.1, 0.1] }, bead: { type: 'sphere', r: 0.025 } },
    });
    for (const smallBook of [true, false]) {
      const engine = await GpuSdfEngine.create(device, scene, { smallBook });
      try {
        await engine.stepBatch(4);
        const { contacts } = await engine.readActiveContacts();
        const expected = contacts.flatMap(({ a, b }, i) => a === 1 ? [[b, i]] : b === 1 ? [[a, i | 0x20000000]] : []);
        expected.sort(([a, i], [b, j]) => a - b || i - j);
        assert.deepEqual([...new Set(expected.map(([a]) => a))], [0, 2, 3]);
        const offset = 4 * (128 + engine.bodyStride + 1);
        const [first] = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, 4, offset));
        const rows = await engine._readBuffer(engine.bufSolverWs, expected.length * 4, (engine.csrBaseU32 + first) * 4);
        assert.deepEqual([...new Uint32Array(rows)], expected.map(([, tag]) => tag));
      } finally {
        engine.destroy();
      }
    }
  }
});

test('Large contact graphs sort by full neighbour ID before the witness index', async () => {
  const { device } = await initWebGPU();
  const n = 2048, bi = 700, base = adjacencyBase(n), side = 0x20000000;
  // Two neighbours share the same low nine bits. One has two contacts.
  const pairs = [[bi, 1600], [3, bi], [bi, 1088], [600, bi], [bi, 1600]];
  const rows = new Uint32Array(pairs.length * 20);
  pairs.forEach(([a, b], i) => rows.set([a, b, 0, a === bi ? 64 : 128], i * 20));
  const bodies = new Uint32Array(n * 48);
  for (let i = 0; i < n; i++) if (i !== bi) bodies[48 * i + 1] = 2 << 16;
  const params = new Uint32Array(24), graph = new Uint32Array(base + pairs.length);
  params.set([n, 1], 8);
  graph[128 + bi] = graph[128 + 2 * n + bi] = pairs.length;
  graph.set([side + 3, 0, 2, 4, side + 1], base);
  const module = device.createShaderModule({ code: buildColoringWgsl({
    jointOffsetVec4: 0, couplingOffsetVec4: 0, bodyStride: n, csrBaseU32: base,
    maxAdjItems: pairs.length, colorListOffsetU32: pairs.length, hasJointRows: false,
  }) });
  const pipeline = device.createComputePipeline({
    layout: 'auto', compute: { module, entryPoint: 'count_color_buckets' },
  });
  const buffers = [];
  function bind(binding, data, usage = GPUBufferUsage.STORAGE) {
    const buffer = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
    buffers.push(buffer);
    device.queue.writeBuffer(buffer, 0, data);
    return { binding, resource: { buffer } };
  }
  const read = device.createBuffer({ size: 4 * pairs.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const output = bind(5, graph, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [bind(0, params, GPUBufferUsage.UNIFORM), bind(1, bodies), bind(2, rows), output],
    }));
    pass.dispatchWorkgroups(n / 64);
    pass.end();
    encoder.copyBufferToBuffer(output.resource.buffer, base * 4, read, 0, read.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    assert.deepEqual([...new Uint32Array(read.getMappedRange())], [side + 1, side + 3, 2, 0, 4]);
  } finally {
    read.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

async function checkSerialOrder(engine) {
  const last = engine.activeColors - 1;
  const graph = engine.bufSolverWs;
  const counts = new Uint32Array(await engine._readBuffer(graph, 80 * 4));
  const start = engine.csrBaseU32 + engine.colorListOffsetU32 + counts[48 + last];
  const count = counts[16 + last];
  assert.ok(count > 1);
  const ids = new Uint32Array(await engine._readBuffer(graph, count * 4, start * 4));
  assert.ok(ids.every((id, i) => id < engine.scenario.numBodies && (!i || id > ids[i - 1])),
    'serial body IDs ' + ids.join(','));
  return count;
}

test('Overlapping clusters keep the serial sweep in GPU body order across workgroups', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240;
  // Each cluster forms a clique of 27 bodies, more than the number
  // of independent colours. Spread the cliques over several workgroups.
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'clusters', dt, duration: dt, output_hz: 240, gravity: [0, 0, -9.81],
    shapes: { bead: { type: 'sphere', r: 0.025 } },
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [4, 4, 0.1] }, pos: [0, 0, -0.1] },
      ...Array.from({ length: 8 }, (_, i) => ({
        generator: 'grid_3d', name_prefix: 'bead_' + i + '_', motion: 'dynamic', shape: 'bead',
        count: [3, 3, 3], origin: [0.25 * i, 0, 0.5], spacing: [0.012, 0.012, 0.012], mass: 1,
      })),
    ],
    checks: [],
  });
  for (const options of [{}, { smallBook: false, mlSubgroups: false }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      assert.ok(engine.multiLaneRigid);
      await engine.stepBatch(1);
      const tail = await checkSerialOrder(engine);
      assert.ok(tail >= scene.numDynamic - 8 * (engine.activeColors - 1));
    } finally {
      engine.destroy();
    }
  }
});

test('The overflow bucket resolves every edge of a complete spring graph', async () => {
  const { device } = await initWebGPU();
  const count = 24, dt = 1 / 128, stiffness = 2000;
  const bodies = [], joints = [];
  for (let j = 0; j < count; ++j) {
    bodies.push({ name: 'b' + j, shape: 'bead', mass: 1, pos: [j / 16, 0, 0], vel: [j % 2 ? 1 : -1, 0, 0] });
    for (let i = 0; i < j; ++i) {
      joints.push({ type: 'distance', a: 'b' + i, b: 'b' + j, spring: { stiffness }, collide: true });
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'complete', dt, duration: dt, output_hz: 128, gravity: [0, 0, -1],
    bodies, joints, shapes: { bead: { type: 'sphere', r: 0.006 } }, checks: [],
  });
  // Each spring starts at rest length. These collinear velocities sum
  // to zero, so the graph Laplacian acts on them as count * identity.
  const attenuation = 1 / (1 + count * stiffness * dt * dt);
  for (const options of [{}, { lanes: 1 }, { fuseMax: 0 }, { fuseMax: 0, lanes: 1 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      await engine.stepBatch(1);
      const { vels } = await engine.readState();
      const last = engine.activeColors - 1;
      const overflow = await checkSerialOrder(engine);
      assert.ok(overflow >= count - last && overflow > 1);
      for (const b of bodies) {
        const i = scene.byName.get(b.name).gpuIndex;
        const error = Math.abs(vels[12 * i] - attenuation * b.vel[0]);
        assert.ok(error < 8e-5, `velocity error ${error} on ${b.name}`);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A subgroup preserves incident rows and colours across mask limits and graph changes', async t => {
  const { device } = await initWebGPU();
  const n = laneWidth(device);
  if (n < 8) return t.skip('needs at least eight ordered subgroup lanes');
  await compareGraphs(device, n, {});
  // A fixed endpoint can contribute to the degree, never to the
  // neighbour mask. Exercise both its row sides and colour retention.
  await compareGraphs(device, n, { fixed: true, smallRigid: true });
  await compareGraphs(device, n, { fixed: true, orderedContacts: true });
});

test('Neighbour masks span multiple subgroups and retain the same colours without subgroups', async () => {
  const { device } = await initWebGPU();
  for (const n of [33, 64, 97, 128]) {
    await compareGraphs(device, n, {});
    await compareGraphs(device, n, { fixed: true, orderedContacts: true });
  }
  await compareGraphs(device, 79, { lanes: 1 });
  await compareGraphs(device, 63, { lanes: 1, fixed: true, smallRigid: true });
});

test('Modal contact lists preserve joint sides and deduplicate repeated coupling terms', async () => {
  const { device } = await initWebGPU();
  for (const n of [17, 128]) {
    await compareGraphs(device, n, { orderedContacts: true });
  }
  await compareGraphs(device, 63, { lanes: 1, orderedContacts: true });
});

async function compareGraphs(device, n, { fixed, smallRigid, orderedContacts, lanes = laneWidth(device) }) {
  const stride = 512, base = adjacencyBase(stride), capacity = 512;
  const buffers = [];
  function allocate(words, usage = GPUBufferUsage.STORAGE) {
    const buffer = device.createBuffer({ size: words * 4, usage: usage | GPUBufferUsage.COPY_DST });
    buffers.push(buffer);
    return buffer;
  }
  // Exercise both sides of a contact and a joint, plus a repeated
  // term in a coupling. Zero body properties encode dynamic motion.
  const params = allocate(24, GPUBufferUsage.UNIFORM), bodies = allocate(n * 48);
  const dynamic = n - Number(!!fixed);
  if (fixed) device.queue.writeBuffer(bodies, 4 * (48 * dynamic + 1), new Uint32Array([2 << 16]));
  const hot = allocate(129 * 20), tables = allocate(33 * 56), counts = allocate(16);
  const rounds = allocate(4, GPUBufferUsage.UNIFORM);
  const words = base + capacity + n;
  const read = allocate(2 * words, GPUBufferUsage.MAP_READ);
  const scene = new Uint32Array(33 * 56);
  for (let j = 0; j < 33; j++) {
    scene.set([j % n, (j + 1) % n], 40 * j);
    scene.set([3, 0, 0, 0, j % n, (j + 2) % n, j % n], 33 * 40 + 16 * j);
  }
  device.queue.writeBuffer(tables, 0, scene);
  const rows = new Uint32Array(129 * 20);
  for (let j = 0; j < 129; j++) {
    const a = j % n, b = (a + 1 + (j % 5)) % n;
    rows.set([a, b, 0, (a < dynamic ? 64 : 0) | (b < dynamic ? 128 : 0)], j * 20);
  }
  device.queue.writeBuffer(hot, 0, rows);
  try {
    const graphs = [false, true].map(masked => {
      const module = device.createShaderModule({ code: buildColoringWgsl({
        jointOffsetVec4: 0, couplingOffsetVec4: 330, bodyStride: stride, csrBaseU32: base,
        maxAdjItems: capacity, colorListOffsetU32: capacity, activeColors: n > 32 ? 18 : 8,
        lanes, smallBook: true, fusedGraph: true, subgroupScan: masked && n <= lanes,
        bodyCount: masked ? n : undefined,
        smallRigid, orderedContacts, hasJointRows: !fixed, hasModes: !!orderedContacts,
      }) });
      const pipeline = device.createComputePipeline({
        layout: 'auto', compute: { module, entryPoint: 'adjacency_and_colour' },
      });
      const graph = allocate(words, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const group = (i, items) => device.createBindGroup({
        layout: pipeline.getBindGroupLayout(i),
        entries: items.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      return { pipeline, graph, data: group(0, [params, bodies, hot, tables, counts, graph]), pass: group(1, [rounds]) };
    });
    const countsByStep = fixed ? [[129, 0], [33, 0], [1, 0], [0, 0], [128, 0]]
      : [[127, 32], [128, 32], [129, 32], [64, 33], [33, 0], [32, 1], [0, 0]];
    for (const [step, [nc, nj]] of countsByStep.entries()) {
      device.queue.writeBuffer(params, 32, new Uint32Array([n, dynamic, 0, nj, nj, step]));
      device.queue.writeBuffer(params, 88, new Uint32Array([129]));
      device.queue.writeBuffer(counts, 4 * COUNTER_CONTACTS, new Uint32Array([nc]));
      device.queue.writeBuffer(rounds, 0, new Uint32Array([step % 2 ? 10 : 17]));
      const encoder = device.createCommandEncoder();
      for (const [i, g] of graphs.entries()) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(g.pipeline);
        pass.setBindGroup(0, g.data);
        pass.setBindGroup(1, g.pass);
        pass.dispatchWorkgroups(1);
        pass.end();
        encoder.copyBufferToBuffer(g.graph, 0, read, i * words * 4, words * 4);
      }
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const a = new Uint32Array(read.getMappedRange());
      let total = 4 * nj;
      for (let j = 0; j < nc; j++) {
        total += Number(rows[20 * j] < dynamic) + Number(rows[20 * j + 1] < dynamic);
      }
      assert.equal(a[1], total);
      if (orderedContacts) {
        // Rebuild the expected tags from the input rows. The upper bits of
        // a temporary contact key may carry body IDs up to 127 beside
        // joints, but must never be decoded as a joint or coupling.
        const items = Array.from({ length: dynamic }, () => []);
        for (let i = 0; i < nc; i++) {
          const u = rows[20 * i], v = rows[20 * i + 1];
          if (u < dynamic) items[u].push([v, i]);
          if (v < dynamic) items[v].push([u, 0x20000000 + i]);
        }
        for (let i = 0; i < nj; i++) {
          items[i % n].push([n, 0x40000000 + i], [n, 0x80000000 + i]);
          items[(i + 1) % n].push([n, 0x60000000 + i]);
          items[(i + 2) % n].push([n, 0x80000000 + i]);
        }
        for (const [body, list] of items.entries()) {
          const first = base + a[128 + stride + body];
          list.sort(([u, a], [v, b]) => u - v || a - b);
          assert.deepEqual([...a.subarray(first, first + list.length)], list.map(x => x[1]),
            `step ${step}, body ${body}`);
        }
      }
      // Compare degrees, offsets, cursors, persistent colours, counts,
      // and the complete lists. Scratch colours can legitimately differ.
      for (const [i, len] of [[0, 112], [128, stride * 3 + n], [base, total]]) {
        assert.deepEqual(a.subarray(i + words, i + words + len), a.subarray(i, i + len), `step ${step}, word ${i}`);
      }
      read.unmap();
    }
  } finally {
    for (const b of buffers) b.destroy();
  }
}
