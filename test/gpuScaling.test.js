import assert from 'node:assert/strict';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { WGSL_CHOL6_HELPERS } from '../src/gpu/wgsl_avbd.js';
import { buildIslandEnergyWgsl, RIGID_ISLAND_WORDS_PER_BODY } from '../src/gpu/wgsl_island.js';
import { unionFindWgsl } from '../src/gpu/wgsl_common.js';

test('GPU island roots survive deep paths and concurrent splices between non-roots', async () => {
  const { device } = await initWebGPU();
  const n = 1 << 17;
  const size = n * 4;
  const parents = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const roots = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var<storage, read_write> parents: array<atomic<u32>>;
      @group(0) @binding(1) var<storage, read_write> roots: array<u32>;
      ${unionFindWgsl(i => `parents[${i}]`)}
      @compute @workgroup_size(64)
      fn check(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
        let mask = arrayLength(&parents) - 1u;
        if (grid.x == 1u) {
          // No neighbour may shorten the path before the last node reads it.
          if (id.x == 0u) { roots[0] = find(mask); }
        } else if (grid.x == 2u) {
          for (var i = id.x; i <= mask; i += 128u) { roots[i] = find(i); }
        } else {
          // Eight interleaved paths. Odd multipliers permute every edge.
          let a = (id.x * 40503u) & mask;
          if (id.x <= mask) {
            if (a >= 8u) { unite(a, a - 8u); }
          } else {
            unite(a, (a * 97u + 248u) & mask);
          }
        }
      }` });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
    const bindings = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [parents, roots].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    for (const depth of [n, 1, 59, 1024]) {
      const deep = depth === n;
      device.queue.writeBuffer(parents, 0, Uint32Array.from({ length: n }, (_, i) => {
        if (deep) return Math.max(i - 1, 0);
        return (i >> 3) % depth ? i - 8 : i;
      }));
      const cmd = device.createCommandEncoder();
      const pass = cmd.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      // First require each edge, then add redundant concurrent hooks.
      if (!deep) pass.dispatchWorkgroups((depth === 1024 ? 2 : 1) * n / 64);
      pass.dispatchWorkgroups(deep ? 1 : 2);
      pass.end();
      cmd.copyBufferToBuffer(roots, 0, read, 0, deep ? 4 : size);
      device.queue.submit([cmd.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const output = new Uint32Array(read.getMappedRange());
      for (let i = 0; i < (deep ? 1 : n); i++) assert.equal(output[i], i % 8);
      read.unmap();
    }
  } finally {
    parents.destroy();
    roots.destroy();
    read.destroy();
  }
});

test('Body and reduced-tree Cholesky solves tolerate tiny inertias and nearly dependent rows', async () => {
  const { device } = await initWebGPU();
  const count = 4096;
  const size = count * 32;
  const input = device.createBuffer({ size: count * 11 * 16, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    // G = D (I + beta V^T V) D. Scale coordinates independently, but
    // compare residuals in common units so the big rows can't hide errors.
    const data = new Float32Array(input.getMappedRange());
    let seed = 123;
    const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
    const row = fn => Array.from({ length: 6 }, (_, j) => fn(j));
    const dot = (a, b) => a.reduce((sum, x, k) => sum + x * b[k], 0);
    const cases = [];
    for (let i = 0; i < count; i++) {
      const e = [0, -50, -45, 12, 28, -25, 0, 28][i % 8];
      const beta = 2 ** [0, 10, 22, 30][(i >> 6) % 4];
      const d = row(() => 2 ** (e + Math.floor(20 * random()) - 8));
      const V = Array.from({ length: 1 + (i >> 3) % 5 }, () => row(() => random() * 2 - 1));
      const H = row(a => row(b => Number(a === b) + beta * V.reduce((sum, v) => sum + v[a] * v[b], 0)));
      const y = row(() => random() * 2 - 1);
      const rhs = H.map(r => dot(r, y));
      let p = i * 44;
      for (const [r, c] of [[0, 0], [0, 3], [3, 3]]) {
        for (let j = c; j < c + 3; j++, p += 4) {
          for (let k = r; k < r + 3; k++) data[p + k - r] = d[k] * H[k][j] * d[j];
        }
      }
      for (let j = 0; j < 6; j++) data[p + j + Number(j >= 3)] = d[j] * rhs[j];
      if (i % 2) {
        data[p + 3] = Math.min(...d.slice(0, 3)) ** 2;
        data[p + 7] = Math.min(...d.slice(3)) ** 2;
      }
      cases.push({ H, d, y, rhs, beta });
    }
    input.unmap();
    const module = device.createShaderModule({ code: `
      ${WGSL_CHOL6_HELPERS}
      struct System { A: mat3x3f, B: mat3x3f, D: mat3x3f, r: vec4f, t: vec4f }
      @group(0) @binding(0) var<storage, read> systems: array<System>;
      @group(0) @binding(1) var<storage, read_write> result: array<mat2x3f>;
      @compute @workgroup_size(64)
      fn solve(@builtin(global_invocation_id) gid: vec3u) {
        let s = systems[gid.x];
        let f = chol6_body(s.A, s.B, s.D, s.r.w, s.t.w);
        result[gid.x] = chol6_solve(f, s.r.xyz, s.t.xyz);
      }
    ` });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'solve' } });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [input, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
    pass.dispatchWorkgroups(count / 64);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    for (const [i, { H, d, y, rhs, beta }] of cases.entries()) {
      const x = row(j => d[j] * values[8 * i + j + Number(j >= 3)]);
      const residual = Math.hypot(...H.map((r, j) => dot(r, x) - rhs[j])) / Math.max(1, Math.hypot(...rhs));
      assert.ok(x.every(Number.isFinite) && residual < 0.002, `case ${i} residual ${residual}`);
      if (beta === 1) assert.ok(Math.hypot(...row(j => x[j] - y[j])) < 2e-5, `case ${i}`);
    }
    read.unmap();
  } finally {
    input.destroy();
    output.destroy();
    read.destroy();
  }
});

test('Island reduction scales stay finite over the normal f32 range', async () => {
  const { device } = await initWebGPU();
  const counts = [1, 2, 153, 102401, 2 ** 22];
  const size = 256 * counts.length * 4;
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const module = device.createShaderModule({ code: `
      ${buildIslandEnergyWgsl({ islandStride: 64 })}
      @group(0) @binding(8) var<storage, read_write> scales: array<f32>;
      @compute @workgroup_size(64)
      fn check(@builtin(global_invocation_id) gid: vec3u) {
        let counts = array<u32, ${counts.length}>(${counts.map(n => n + 'u').join(', ')});
        let x = bitcast<f32>(min(gid.x, 254u) << 23u);
        scales[gid.y * 256u + gid.x] = fixed_scale(x, counts[gid.y]);
      }
    ` });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0), entries: [{ binding: 8, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(4, counts.length);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const scales = new Float32Array(read.getMappedRange());
    for (let i = 0; i < scales.length; i++) {
      const x = (i & 255) ? 2 ** (Math.min(i & 255, 254) - 127) : 0;
      const maxSum = Math.max(x, 2 ** -97) * counts[i >> 8];
      assert.equal(scales[i], 2 ** (29 - Math.ceil(Math.log2(maxSum))), `case ${i}`);
    }
    read.unmap();
  } finally {
    output.destroy();
    read.destroy();
  }
});

test('The island energy cap counts slow bodies and sums signed gravitational work before clamping', async () => {
  const { device } = await initWebGPU();
  const counts = [257, 4097, 32769, 65537, 131073, 262145];
  const size = counts.length * 16;
  const scratch = device.createBuffer({ size: counts.length * RIGID_ISLAND_WORDS_PER_BODY * 4, usage: GPUBufferUsage.STORAGE });
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const module = device.createShaderModule({ code: `
      ${buildIslandEnergyWgsl({ islandStride: counts.length, multiLaneRigid: true })}
      @group(0) @binding(8) var<storage, read_write> sums: array<vec4f>;
      @compute @workgroup_size(64)
      fn check(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
        let counts = array<u32, ${counts.length}>(${counts.map(n => n + 'u').join(', ')});
        let r = id.y;
        let n = counts[r];
        let scale = fixed_scale(0.5, n);
        if (grid.x == 1u) {
          if (id.x == 0u) { sums[r] = vec4f(read_energy(r), read_budget(r), 0.) / scale; }
        } else if (id.x < n) {
          let v = select(vec2f(1.0, 0.25) / 512.0, vec2f(1), id.x == 0u);
          add_energy(r, 0.5 * v * v * scale);
          // Small negative terms must borrow from the integer word.
          // Reverse the signs on alternate islands to exhaust the budget.
          let positive = (id.x == 0u) == ((r & 1u) == 0u);
          add_budget(r, select(-0.5, 0.5, positive) * v.y * v.y * scale);
        }
      }
    ` });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [{ binding: 6, resource: { buffer: scratch } }, { binding: 8, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(Math.ceil(Math.max(...counts) / 64), counts.length);
    pass.dispatchWorkgroups(1, counts.length);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const sums = new Float32Array(read.getMappedRange());
    for (const [i, n] of counts.entries()) {
      assert.equal(sums[4*i], 0.5 * (1 + (n - 1) / 512**2));
      assert.equal(sums[4*i + 1], 0.5 * (1 + (n - 1) / 2048**2));
      assert.equal(sums[4*i + 2], i % 2 ? 0 : 0.5 * (1 - (n - 1) / 2048**2));
    }
    read.unmap();
  } finally {
    scratch.destroy();
    output.destroy();
    read.destroy();
  }
});

test('A bounded elastic coordinate agrees with a block solve with an extra prescribed axis', async () => {
  const { device } = await initWebGPU();
  async function run(extra) {
    const modes = [{ type: 'exp_diag', g: [0.5, 0.5, -1] }];
    const coords = [{ s0: 0.05, min: -0.08, max: 0.06, sdot0: 12, spring: { d: 0.02 } }];
    if (extra) {
      modes.push({ type: 'exp_diag', g: [1, -1, 0] });
      coords.push({ role: 'driven', program: { v: 0 } });
    }
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'bounded_mode', dt: 1 / 480, duration: 1 / 24, output_hz: 480,
      gravity: [0, 0, 0], shapes: {}, checks: [],
      bodies: [{
        name: 'ball', shape: { type: 'sphere', r: 0.1 }, pos: [0, 0, 0], density: 1000,
        material: { E: 40000, nu: 0.35 }, modes, coords,
      }],
    });
    const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
    const strain = [];
    try {
      let left = scene.totalSteps;
      while (left) {
        const count = Math.min(left, engine.framesPerRead);
        await engine.stepBatch(count, 0);
        await engine.visitOutputFrames(0, count, poses => strain.push(poses[12]));
        left -= count;
      }
    } finally {
      engine.destroy();
    }
    return strain;
  }
  const scalar = await run(false);
  const block = await run(true);
  assert.equal(scalar.length, 20);
  assert.ok(scalar[0] > 0.055 && scalar[0] <= 0.06);
  assert.ok(scalar[1] < scalar[0], 'recovery must discard the approach rate at an inelastic stop');
  assert.ok(Math.min(...scalar) < 0, 'the elastic force should pull the mode back through equilibrium');
  for (const [i, s] of scalar.entries()) {
    assert.ok(s >= -0.080001 && s <= 0.060001);
    assert.ok(Math.abs(s - block[i]) < 1e-5, `step ${i + 1} gave ${s} vs ${block[i]}`);
  }
});

test('Unrelated contact sweeps leave free rigid and prescribed rotations bitwise unchanged', async () => {
  const { device } = await initWebGPU();
  const run = async gap => {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'free_rotation', dt: 1 / 240, duration: 0.25, output_hz: 60,
      gravity: [0, 0, 0], shapes: { block: { type: 'box', half: [0.05, 0.03, 0.02] } }, checks: [],
      bodies: [
        { name: 'top', shape: 'block', density: 900, pos: [-2, 0, 0], omega: [3, -7, 1] },
        { name: 'rotor', shape: { type: 'sphere', r: 0.08 }, density: 900, pos: [-1, 0, 0],
          omega: [1, 3, 2], modes: [{ type: 'exp_diag', g: [0.5, 0.5, -1] }],
          coords: [{ role: 'driven', program: { v: 0.4 } }] },
        { name: 'left', shape: 'block', density: 900, pos: [0, 0, 0], vel: [0.08, 0, 0] },
        { name: 'right', shape: 'block', density: 900, pos: [0.1 + gap, 0.01, 0], vel: [-0.04, 0.02, 0] },
      ],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      const trace = [];
      for (let frame = 1; frame < scene.nFrames; frame++) {
        await engine.stepBatch(scene.stepsPerFrame);
        const { poses, vels } = await engine.readState();
        if (frame === 1) {
          const { counters } = await engine.readActiveContacts();
          assert.equal(counters.contacts > 0, gap < 0);
        }
        for (const name of ['top', 'rotor']) {
          const i = scene.byName.get(name).gpuIndex;
          trace.push(poses.slice(16 * i, 16 * i + 16), vels.slice(12 * i, 12 * i + 12));
        }
      }
      return trace;
    } finally {
      engine.destroy();
    }
  };
  assert.deepEqual(await run(-0.008), await run(0.2));
});

test('A deforming free rotor keeps its angular momentum from centimetres to micrometres', async () => {
  const { device } = await initWebGPU();
  const duration = 0.5;
  const rate = 0.4;
  const spin = 2;
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'rotor_scale', dt: 1 / 480, duration, output_hz: 60, gravity: [0, 0, 0],
    shapes: {}, checks: [],
    bodies: [0.1, 0.01, 0.001, 0.0002, 0.00002].map((r, i) => ({
      name: 'rotor' + i, shape: { type: 'sphere', r }, density: 900, omega: [0, 0, spin], pos: [i * 0.4, 0, 0],
      modes: [{ type: 'exp_diag', g: [0.5, 0.5, -1] }], coords: [{ role: 'driven', program: { v: rate } }],
    })),
  });
  // Both transverse radii scale by exp(s/2), so Izz(t) = Izz(0) exp(rate*t).
  const factor = Math.exp(-rate * duration);
  const expectedAngle = spin * (1 - factor) / rate;
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(scene.totalSteps);
    const { poses, vels } = await engine.readState();
    for (const body of scene.bodies) {
      const i = body.gpuIndex;
      const angle = 2 * Math.atan2(poses[16 * i + 11], poses[16 * i + 8]);
      const omega = vels[12 * i + 6];
      assert.ok(Math.abs(angle - expectedAngle) < 0.0005, `${body.name} turned ${angle} radians`);
      assert.ok(Math.abs(omega - spin * factor) < 0.001, `${body.name} spun at ${omega} rad/s`);
    }
  } finally {
    engine.destroy();
  }
});

test('Newly split islands and anchored groups ignore stale reduction storage', async () => {
  const { device } = await initWebGPU();
  // Cover slip on a frictionless support, a pair separating from a
  // third body and a free collision. Vary the island size and kernel.
  const module = device.createShaderModule({ code: `
    @group(0) @binding(0) var<storage, read_write> scratch: array<u32>;
    @compute @workgroup_size(64)
    fn fill(@builtin(global_invocation_id) id: vec3u) {
      if (id.x < arrayLength(&scratch)) { scratch[id.x] = 0x55555555u; }
    }` });
  const fill = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'fill' } });
  for (const copies of [1, 16]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'islands', dt: 1 / 240, duration: 0.1, output_hz: 120, gravity: [0, 0, -9.81],
      shapes: { bead: { type: 'sphere', r: 0.04 } },
      bodies: [
        { name: 'base', motion: 'static', shape: { type: 'box', half: [1, 2, 0.1] }, pos: [0, 0, -0.1], mu: 0 },
        ...Array.from({ length: copies * 5 }, (_, i) => {
          const j = i % 5;
          return { name: 'b' + i, shape: 'bead', mass: j + 1, mu: 0,
            pos: [[-0.3, -0.22, -0.14, 0.2, 0.32][j], Math.floor(i / 5) / 8, j < 3 ? 0.04 : 1],
            vel: [[0.2, 0.2, 0.2, 0.8, -0.2][j], 0, j === 2 ? 1 : 0] };
        }),
      ],
      checks: [],
    });
    const run = async dirty => {
      const engine = await GpuSdfEngine.create(device, scene, { smallBook: copies === 1 });
      try {
        const buffer = engine.bufIsland;
        const group = device.createBindGroup({
          layout: fill.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }],
        });
        for (let i = 0; i < 12; ++i) {
          if (dirty) {
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(fill);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(Math.ceil(buffer.size / 256));
            pass.end();
            device.queue.submit([encoder.finish()]);
          }
          await engine.stepBatch(2);
        }
        const { poses, vels } = await engine.readState();
        return [poses, vels];
      } finally {
        engine.destroy();
      }
    };
    assert.deepEqual(await run(true), await run(false));
  }
});
