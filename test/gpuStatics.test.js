import assert from 'node:assert/strict';
import test from 'node:test';
import { packBodyStatics } from '../src/gpu/body_static.js';
import { initWebGPU } from '../src/gpu/device.js';
import { wgslBindings } from '../src/gpu/wgsl_bindings.js';
import { WGSL_COMMON } from '../src/gpu/wgsl_common.js';

test('GPU instance lookup preserves every body property in dense, contiguous and interleaved scenes', async () => {
  const { device } = await initWebGPU();
  const n = 513;
  const size = n * 192;
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    for (const kinds of [i => i, i => +(i === 13), i => i % 3]) {
      const expected = new Uint32Array(size / 4);
      for (let i = 0; i < n; i++) {
        expected[i * 48] = 2; // same shape
        expected[i * 48 + 3] = kinds(i) << 16;
        expected[i * 48 + 47] = 0x3f800000 + kinds(i); // distinguish the low bit of the last float
      }
      const { data, layout } = packBodyStatics(expected.buffer);
      const distinct = new Set(Array.from({ length: n }, (_, i) => kinds(i))).size;
      assert.equal(data.byteLength, distinct * 192 + (distinct === 3 ? 516 * 4 : 0));
      const input = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE });
      try {
        device.queue.writeBuffer(input, 0, data);
        const module = device.createShaderModule({ code: `
          ${WGSL_COMMON}
          ${wgslBindings('r body_static, s result: array<BodyStatic>', layout)}
          @compute @workgroup_size(64)
          fn check(@builtin(global_invocation_id) id: vec3u) {
            if (id.x < ${n}u) { result[id.x] = body_props(id.x); }
          }` });
        const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
        const cmd = device.createCommandEncoder();
        const pass = cmd.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [input, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
        }));
        pass.dispatchWorkgroups(Math.ceil(n / 64));
        pass.end();
        cmd.copyBufferToBuffer(output, 0, read, 0, size);
        device.queue.submit([cmd.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        assert.deepEqual(new Uint32Array(read.getMappedRange()), expected);
        read.unmap();
      } finally {
        input.destroy();
      }
    }
  } finally {
    read.destroy();
    output.destroy();
  }
});
