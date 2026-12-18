// Stage 1 Unit & GPU Integration Tests:
// 1. Validates SDF -> WGSL compiler (`eval_shape` + forward-AD `eval_shape_grad`) on GPU
//    against CPU reference across every unique shape in all 14 official scenarios (01..14).
// 2. Validates reference quadrature moments & grid_3d expansion.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { shapeReferenceMoments } from '../src/core/quadrature.js';

test('elastic cubature resolves the stiffness of a localized deformation mode', () => {
  const scene = new ScenarioData(JSON.parse(fs.readFileSync('scenarios/07_squishy_toy_stack.json', 'utf8')));
  const body = scene.byName.get('toy_0');
  const points = scene.deformArchetypes[body.deformArchId].cubature;
  const reference = shapeReferenceMoments(body.shape, 28);

  // At rest the Neo-Hookean tangent energy density is 2 G |sym J|² + lambda tr(J)².
  // Choose unit Lamé coefficients and displace only the localized eye mode.
  function stiffness(x, y, z) {
    const { J } = body.map.psiAndDpsiPoint(1, x, y, z);
    let value = (J[0] + J[4] + J[8]) ** 2;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) value += 0.5 * (J[i * 3 + j] + J[j * 3 + i]) ** 2;
    }
    return value;
  }
  let expected = 0;
  for (let i = 0; i < reference.count; i++) {
    expected += reference.W[i] * stiffness(reference.P[3 * i], reference.P[3 * i + 1], reference.P[3 * i + 2]);
  }
  const actual = points.reduce((sum, p) => sum + p.w * stiffness(p.x, p.y, p.z), 0);
  assert.ok(Math.abs(actual - expected) < 0.01 * expected, `cubature ${actual}, dense reference ${expected}`);
});

test('material outside a local deformation contributes no spurious elastic stiffness', () => {
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'local-mode', dt: 1 / 120, duration: 1, output_hz: 60,
    bodies: [{ name: 'body', shape: { type: 'box', half: [1, 1, 1] }, mass: 1,
      modes: [{ type: 'linear', terms: [{ c: [1, 0, 0], bump: [0.15, 0, 0], radius: 0.4 }] }],
      coords: [{ role: 'free', s0: 0 }] }],
  });
  const [body] = scene.bodies;
  const { cubature, vol } = scene.deformArchetypes[body.deformArchId];
  const uniform = cubature.find((point) => point.w > 0.9 * vol);
  assert.ok(uniform);
  const { J } = body.map.psiAndDpsiPoint(0, uniform.x, uniform.y, uniform.z);
  assert.ok(J.every((v) => Math.abs(v) < 1e-14));
  assert.ok(Math.abs(cubature.reduce((sum, p) => sum + p.w, 0) - vol) < 1e-10 * vol);
});

test('inline grid instances share geometry and retain independent body bounds', () => {
  const raw = JSON.parse(fs.readFileSync('scenarios/13_gyroid_blocks_16k.json', 'utf8'));
  const grid = raw.bodies.find((body) => body.generator === 'grid_3d');
  grid.count = [3, 1, 1];
  const named = new ScenarioData(raw);
  grid.shape = raw.shapes[grid.shape];
  const inline = new ScenarioData(raw);
  const [first, second] = inline.dynamicInScenarioOrder;
  assert.equal(first.shape, second.shape);
  assert.notEqual(first.bboxLo, second.bboxLo);
  for (const b of inline.dynamicInScenarioOrder) {
    const reference = named.byName.get(b.name);
    for (const field of ['shapeId', 'vol', 'comRef', 'eigInertia', 'bboxLo', 'bboxHi', 'boundingRadius']) {
      assert.deepEqual(b[field], reference[field]);
    }
  }
});

test('WGSL SDF value and forward-AD gradient match CPU reference across all 14 scenarios', async () => {
  const gpu = await initWebGPU();
  const dev = gpu.device;

  try {
    const scnFiles = fs
      .readdirSync('scenarios')
      .filter((f) => !f.startsWith('._') && f.endsWith('.json'))
      .sort();
    assert.equal(scnFiles.length, 14);

    for (const file of scnFiles) {
      const raw = JSON.parse(fs.readFileSync(path.join('scenarios', file), 'utf8'));
      const scn = new ScenarioData(raw, file);
      const shapes = scn.shapeRegistry.shapes;
      assert.ok(shapes.length >= 1, `${file} has shapes`);

      const shapeWgsl = scn.shapeRegistry.emitWgsl();
      const nSamplesPerShape = 32;
      const totalSamples = shapes.length * nSamplesPerShape;

      // Deterministic pseudo-random test points inside 1.3 * bbox of each shape
      const queryData = new Float32Array(totalSamples * 8); // [x,y,z,shapeIdAsFloat, s0,s1,s2,t]
      let seed = 1337 + shapes.length;
      const nextRand = () => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return seed / 4294967296 - 0.5;
      };

      for (let sid = 0; sid < shapes.length; sid++) {
        const sh = shapes[sid];
        const [lo, hi] = sh.bbox();
        const cx = 0.5 * (lo[0] + hi[0]), cy = 0.5 * (lo[1] + hi[1]), cz = 0.5 * (lo[2] + hi[2]);
        const rx = 1.3 * (hi[0] - lo[0]), ry = 1.3 * (hi[1] - lo[1]), rz = 1.3 * (hi[2] - lo[2]);
        for (let i = 0; i < nSamplesPerShape; i++) {
          const idx = (sid * nSamplesPerShape + i) * 8;
          queryData[idx + 0] = cx + nextRand() * rx;
          queryData[idx + 1] = cy + nextRand() * ry;
          queryData[idx + 2] = cz + nextRand() * rz;
          queryData[idx + 3] = sid;
          queryData[idx + 4] = sh.parametric ? 0.04 * nextRand() : 0.0;
          queryData[idx + 5] = sh.parametric ? 0.04 * nextRand() : 0.0;
          queryData[idx + 6] = 0.0;
          queryData[idx + 7] = 0.25;
        }
      }

      const shaderCode = /* wgsl */ `
${shapeWgsl}

@group(0) @binding(0) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_vals: array<vec4<f32>>; // x = eval_shape, yzw = grad, out[2i+1].x = eval_shape_grad.x

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= ${totalSamples}u) { return; }
  let q0 = queries[i * 2u + 0u];
  let q1 = queries[i * 2u + 1u];
  let X = q0.xyz;
  let sid = u32(q0.w);
  let s = vec4<f32>(q1.x, q1.y, q1.z, 0.0);
  let t = q1.w;
  let v = eval_shape(sid, X, s, t);
  let vg = eval_shape_grad(sid, X, s, t);
  out_vals[i * 2u + 0u] = vec4<f32>(v, vg.yzw);
  out_vals[i * 2u + 1u] = vec4<f32>(vg.x, 0.0, 0.0, 0.0);
}
`;
      const bgl = dev.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const mod = dev.createShaderModule({ code: shaderCode });
      const pipe = dev.createComputePipeline({
        layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: mod, entryPoint: 'main' },
      });

      const bQuery = dev.createBuffer({
        size: queryData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      dev.queue.writeBuffer(bQuery, 0, queryData);

      const outBytes = totalSamples * 2 * 16;
      const bOut = dev.createBuffer({
        size: outBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const bRead = dev.createBuffer({
        size: outBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const bg = dev.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: bQuery } },
          { binding: 1, resource: { buffer: bOut } },
        ],
      });

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(totalSamples / 64));
      pass.end();
      enc.copyBufferToBuffer(bOut, 0, bRead, 0, outBytes);
      dev.queue.submit([enc.finish()]);

      await bRead.mapAsync(GPUMapMode.READ);
      const res = new Float32Array(bRead.getMappedRange().slice(0));
      bRead.unmap();

      for (let sid = 0; sid < shapes.length; sid++) {
        const sh = shapes[sid];
        const scale = Math.max(sh.minExtent(), 1e-3);
        const eps = Math.max(1e-6, 1e-4 * scale);

        for (let i = 0; i < nSamplesPerShape; i++) {
          const k = sid * nSamplesPerShape + i;
          const x = queryData[k * 8 + 0];
          const y = queryData[k * 8 + 1];
          const z = queryData[k * 8 + 2];
          const s = [queryData[k * 8 + 4], queryData[k * 8 + 5], queryData[k * 8 + 6], 0];
          const t = queryData[k * 8 + 7];

          const cpuVal = sh.sdfPoint(x, y, z, s, t);
          const gpuVal = res[k * 8 + 0];
          const gpuValFromGrad = res[k * 8 + 4];
          const tolVal = 2e-5 * Math.max(1.0, Math.abs(cpuVal), sh.lipschitz);

          assert.ok(
            Math.abs(gpuVal - cpuVal) <= tolVal,
            `${file} shape ${sid} val mismatch: gpu=${gpuVal} cpu=${cpuVal}`
          );
          assert.ok(
            Math.abs(gpuValFromGrad - gpuVal) <= tolVal,
            `${file} shape ${sid} Dual3.v mismatch: d3=${gpuValFromGrad} val=${gpuVal}`
          );

          // Check gradient agreement at smooth points (where second difference is small, i.e., not on a C0 crease)
          const gxP = (sh.sdfPoint(x + eps, y, z, s, t) - cpuVal) / eps;
          const gxM = (cpuVal - sh.sdfPoint(x - eps, y, z, s, t)) / eps;
          const gyP = (sh.sdfPoint(x, y + eps, z, s, t) - cpuVal) / eps;
          const gyM = (cpuVal - sh.sdfPoint(x, y - eps, z, s, t)) / eps;
          const gzP = (sh.sdfPoint(x, y, z + eps, s, t) - cpuVal) / eps;
          const gzM = (cpuVal - sh.sdfPoint(x, y, z - eps, s, t)) / eps;

          const jump = Math.max(Math.abs(gxP - gxM), Math.abs(gyP - gyM), Math.abs(gzP - gzM));
          if (jump < 1e-2 * sh.lipschitz) {
            const fdG = [0.5 * (gxP + gxM), 0.5 * (gyP + gyM), 0.5 * (gzP + gzM)];
            const adG = [res[k * 8 + 1], res[k * 8 + 2], res[k * 8 + 3]];
            const gErr = Math.hypot(adG[0] - fdG[0], adG[1] - fdG[1], adG[2] - fdG[2]);
            assert.ok(
              gErr <= 5e-3 * Math.max(1.0, sh.lipschitz),
              `${file} shape ${sid} grad mismatch at (${x.toFixed(3)},${y.toFixed(3)},${z.toFixed(3)}): ad=${adG} fd=${fdG}`
            );
          }
        }
      }

      bQuery.destroy();
      bOut.destroy();
      bRead.destroy();
    }
  } finally {
    await dev.queue.onSubmittedWorkDone();
  }
});
