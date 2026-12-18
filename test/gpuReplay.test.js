import assert from 'node:assert/strict';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { WGSL_SEED_RANGE } from '../src/gpu/wgsl_narrowphase.js';

test('Reset cancels pending batches and keeps the next run at its own time origin', async () => {
  const { device, hasTimestampQuery } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'reset', dt: 1 / 240, duration: 0.25, output_hz: 24, gravity: [0, 0, 0],
    bodies: [{ name: 'bead', shape: { type: 'sphere', r: 0.01 }, mass: 1, pos: [0, 0, 0], vel: [1, 0, 0] }],
    checks: [],
  });
  // Interactive playback uses queue completion times and may split one
  // animation frame across several GPU submissions.
  const engine = await GpuSdfEngine.create(device, scene, { hasTimestampQuery: false });
  try {
    const pending = engine.stepBatch(4 * scene.stepsPerFrame);
    engine.reset();
    await pending;
    assert.equal(engine.simTime, 0);
    assert.equal(engine.stepTimesMs.length, 0);
    await engine.stepBatch(scene.stepsPerFrame);
    assert.equal(engine.stepIndex, scene.stepsPerFrame);
    assert.equal(engine.stepTimesMs.length, scene.stepsPerFrame);
    const { poses } = await engine.readState();
    assert.ok(Math.abs(poses[0] + poses[4] - 1 / 24) < 1e-6);
  } finally {
    engine.destroy();
  }
  if (hasTimestampQuery) {
    const timed = await GpuSdfEngine.create(device, scene, { hasTimestampQuery });
    try {
      await timed.stepBatch(scene.stepsPerFrame);
      const stats = timed.computeStats();
      timed.reset();
      await stats;
      assert.equal(timed.stepTimesMs.length, 0);
      await timed.stepBatch(scene.stepsPerFrame);
      await timed.computeStats();
      assert.equal(timed.stepTimesMs.length, scene.stepsPerFrame);
    } finally {
      timed.destroy();
    }
  }
});

test('GPU search ranges survive growth through the 23- and 24-bit boundaries', async () => {
  const { device } = await initWebGPU();
  const offsets = [0, 1, 2 ** 23 - 1, 2 ** 23, 2 ** 24 - 1, 2 ** 24, 2 ** 24 + 1, 2 ** 25 - 17];
  const n = offsets.length * 16 * 8;
  const size = n * 16;
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const module = device.createShaderModule({ code: `
      ${WGSL_SEED_RANGE}
      @group(0) @binding(0) var<storage, read_write> entries: array<vec4<u32>>;
      @compute @workgroup_size(64)
      fn check(@builtin(global_invocation_id) gid: vec3<u32>) {
        let i = gid.x;
        let offsets = array<u32, ${offsets.length}>(${offsets.map(x => x + 'u').join(', ')});
        let word = seed_range(offsets[i >> 7u], 1u + ((i >> 3u) & 15u), i & 7u);
        entries[i] = vec4<u32>(word, seed_first(word), seed_count(word), seed_flags(word));
      }` });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(n / 64);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(read.getMappedRange());
    for (let i = 0; i < n; i++) {
      assert.notEqual(data[4 * i], 0, 'empty-pair sentinel');
      assert.equal(data[4 * i + 1], offsets[i >> 7]);
      assert.equal(data[4 * i + 2], 1 + ((i >> 3) & 15));
      assert.equal(data[4 * i + 3], i & 7);
    }
    read.unmap();
  } finally {
    output.destroy();
    read.destroy();
  }
});

test('Transient overflow inside a later batch replays only the failed suffix, including staged frames', async () => {
  const gpu = await initWebGPU();
  // Six simultaneous glancing impacts between the polls at 12 and 24.
  // Neither endpoint of the interval requires a single candidate slot.
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'glancing', dt: 0.01, duration: 0.24, output_hz: 100, gravity: [0, 0, 0],
    shapes: { ball: { type: 'sphere', r: 0.01 } },
    bodies: Array.from({ length: 6 }, (_, i) => [
      { name: 'moving' + i, shape: 'ball', mass: 1, pos: [-0.1275, 0.016, i], vel: [0.75, 0, 0], mu: 0 },
      { name: 'fixed' + i, shape: 'ball', motion: 'static', pos: [0, 0, i], mu: 0 },
    ]).flat(),
    checks: [],
  });
  async function run(initialMaxPairs) {
    const engine = await GpuSdfEngine.create(gpu.device, scene, {
      batchOutputFrames: true, hasTimestampQuery: gpu.hasTimestampQuery, initialMaxPairs,
    });
    const history = [];
    try {
      for (let slot = 0; slot < 2; slot++) {
        await engine.stepBatch(12, slot);
        await engine.visitOutputFrames(slot, 12, (p, v) => history.push([...p, ...v]));
        assert.equal((await engine.readActiveContacts()).counters.broadPairs, 0);
        if (!slot) assert.equal(engine.overflowReplays, 0);
      }
      assert.equal((await engine.computeStats()).total_steps, 24);
      assert.equal(engine.stepTimesMs.length, 24);
      assert.equal(engine.overflowReplays, initialMaxPairs < 6 ? 1 : 0);
      const { vels } = await engine.readState();
      for (const body of scene.bodies.filter((b) => b.motion === 'dynamic')) {
        assert.ok(vels[12 * body.gpuIndex + 1] > 0.1, 'impact must deflect every ball');
      }
      engine.reset();
      assert.equal(engine.overflowReplays, 0);
      assert.equal(engine.stepIndex, 0);
    } finally {
      engine.destroy();
    }
    return history;
  }
  const roomy = await run(256);
  const replayed = await run(2);
  assert.equal(roomy.length, 24);
  assert.deepEqual(replayed, roomy);
});

test('Fast batches replay at substep precision and report whole frames and step timings', async () => {
  const gpu = await initWebGPU();
  const input = {
    format: 'sdp-scenario-2', id: 'fast', dt: 0.01, duration: 0.12, output_hz: 100,
    gravity: [0, 0, -1], shapes: { piece: { type: 'sphere', r: 0.01 } },
    bodies: Array.from({ length: 40 }, (_, i) => [
      { name: 'moving' + i, shape: 'piece', mass: 1, pos: [-0.57, 0.008, i], vel: [10, 0, 0] },
      { name: 'fixed' + i, shape: 'piece', motion: 'static', pos: [0, 0, i] },
    ]).flat(),
    checks: [],
  };
  // The narrow queues overflow partway through a nominal step. Replay
  // must neither omit the earlier ticks nor append duplicate output.
  async function run(ticks, initialMaxPairs) {
    const scene = new ScenarioData({ ...input, dt: input.dt / ticks });
    const engine = await GpuSdfEngine.create(gpu.device, scene, {
      batchOutputFrames: true, hasTimestampQuery: gpu.hasTimestampQuery, initialMaxPairs,
    });
    const y = [];
    try {
      assert.equal(engine.substeps * ticks, 3);
      const i = scene.byName.get('moving0').gpuIndex;
      for (let f = 0; f < 12; f += engine.framesPerRead) {
        const n = Math.min(engine.framesPerRead, 12 - f);
        await engine.stepBatch(n * ticks, 0);
        await engine.visitOutputFrames(0, n, (p) => y.push(p[16 * i + 1] + p[16 * i + 5]));
      }
      const report = await engine.computeStats();
      assert.equal(report.total_steps, 12 * ticks);
      assert.equal(engine.stepTimesMs.length, report.total_steps);
      assert.ok(Math.abs(engine.simTime - input.duration) < 1e-8);
      assert.equal(engine.overflowReplays, initialMaxPairs < 40 ? 1 : 0);
      assert.ok(y.at(-1) > 0.05, 'the contact must deflect the moving sphere');
      assert.equal(y.length, 12);
      engine.reset();
      assert.equal(engine.simTime, 0);
      assert.deepEqual(engine.stepTimesMs, []);
      return y;
    } finally {
      engine.destroy();
    }
  }
  const fine = await run(3, 1024);
  const replayed = await run(1, 8);
  for (let f = 0; f < 12; f++) assert.ok(Math.abs(fine[f] - replayed[f]) < 1e-5, 'frame ' + f);
});
