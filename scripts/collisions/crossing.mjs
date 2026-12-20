// One time-of-entry illustration. Preserve the guard decision in GPU display
// storage before the next dispatch reuses the scratch space. Read this small
// picture just once, after finishing the entire trajectory.
import assert from 'node:assert/strict';
import { ScenarioData } from '../../src/core/scenario.js';
import { GpuSdfEngine } from '../../src/gpu/engine.js';
import { WGSL_COMMON } from '../../src/gpu/wgsl_common.js';
import { COUNTER_SWEPT_PAIRS } from '../../src/gpu/wgsl_broadphase.js';
import { observeSteps } from './passes.mjs';

export async function crossing(device, data, moving, obstacle) {
  const scene = new ScenarioData(data);
  const i = scene.byName.get(moving).gpuIndex, j = scene.byName.get(obstacle).gpuIndex;
  const engine = await GpuSdfEngine.create(device, scene, { enableSleeping: false });
  const size = 48;
  const image = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    assert.ok(!engine.splitOrigins && !engine.canOverflow);
    const module = device.createShaderModule({ code: WGSL_COMMON + /* wgsl */ `
@group(0) @binding(0) var<storage, read> prev: array<BodyPose>;
@group(0) @binding(1) var<storage, read> pred: array<BodyPose>;
@group(0) @binding(2) var<storage, read> queue: array<u32>;
@group(0) @binding(3) var<storage, read> work: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> panel: array<vec4f>;
@compute @workgroup_size(1)
fn plot() {
  if (panel[2].w > 0.0) { return; }
  panel[0].w += 1.0;
  for (var s = 0u; s < queue[${COUNTER_SWEPT_PAIRS}]; s++) {
    let q = queue[${engine.sweptOffsetU32}u + s];
    let k = ${engine.bnbOffsetU32}u + 4u * q;
    if (queue[k] != ${Math.min(i, j)}u || queue[k + 1u] != ${Math.max(i, j)}u ||
        (queue[k + 3u] & 4u) == 0u) { continue; }
    let info = work[2u * q + 1u];
    panel[0] = vec4f(body_world_pos(prev[${i}]), panel[0].w);
    panel[1] = vec4f(body_world_pos(pred[${i}]), info.x);
    panel[2] = vec4f(${i < j ? '' : '-'}oct_unpack_f32(info.z), 1.0);
    return;
  }
}` });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [engine.bufPosesPrev, engine.bufPosesPred, engine.bufPairWs, engine.bufBnbScratch, image]
        .map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const finish = observeSteps(engine, {
      stage(label, tick) {
        return tick <= scene.stepsPerFrame * engine.substeps && label === 'narrow_swept_guard' ? 'guard' : 'other';
      },
      after(encoder, stage) {
        if (stage !== 'guard') return;
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(1);
        pass.end();
      },
    });
    await engine.stepBatch(scene.totalSteps);
    finish();
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(image, 0, read, 0, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const v = Array.from(new Float32Array(read.getMappedRange()), x => Number(x.toPrecision(7)));
    read.unmap();
    assert.equal(v[11], 1, 'No entry flagged before the first output frame');
    return { moving, obstacle, tick: v[3], tickDt: scene.dt / engine.substeps,
      start: v.slice(0, 3), predicted: v.slice(4, 7), fraction: v[7], normal: v.slice(8, 11) };
  } finally {
    image.destroy();
    read.destroy();
    engine.destroy();
  }
}
