import assert from 'node:assert/strict';
import test from 'node:test';
import { initWebGPU } from '../src/gpu/device.js';
import { WGSL_BOX2 } from '../src/gpu/wgsl_avbd.js';
import { MaterialMap, MaterialMapRegistry } from '../src/core/material_map.js';
import { deformHelpersWgsl, packDeformArchetypes, singleLinearMode } from '../src/gpu/wgsl_deform.js';

async function evaluateRows(wgsl, input, n) {
  const { device } = await initWebGPU();
  const size = n * 16;
  const source = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    device.queue.writeBuffer(source, 0, input);
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var<storage, read> data: array<vec4f>;
      @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
      ${wgsl}` });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'check' } });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [source, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    return new Float32Array(read.getMappedRange().slice(0));
  } finally {
    source.destroy();
    output.destroy();
    read.destroy();
  }
}

test('Coupled deformation stops satisfy the constrained minimum at any edge or corner', async () => {
  // Include badly scaled coordinates, driven modes, and the case where
  // imposing one stop releases the other. Verify each optimality condition
  // independently of the GPU's elimination order.
  const rows = [];
  for (const d of [1 / 1024, 1, 1024]) {
    for (const corr of [-0.999, -0.75, 0, 0.5, 0.999]) {
      for (const locked of [0, 1, 2, 3]) {
        for (let i = -5; i <= 5; i++) {
          for (let j = -5; j <= 5; j++) {
            rows.push(d * d, corr, 1 / (d * d), 0, d * i / 4, j / (4 * d), 0, 0,
              locked & 1 ? 0 : -1 / d, locked & 2 ? 0 : -d / 2,
              locked & 1 ? 0 : 0.75 / d, locked & 2 ? 0 : d);
          }
        }
      }
    }
  }
  const input = Float32Array.from(rows);
  const out = await evaluateRows(`
    ${WGSL_BOX2}
    @compute @workgroup_size(64)
    fn check(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= arrayLength(&output)) { return; }
      let b = 3u * id.x;
      let s = solve_box2(data[b].xyz, data[b + 1u].xy, data[b + 2u].xy, data[b + 2u].zw);
      output[id.x] = vec4f(s, 0, 0);
    }`, input, rows.length / 12);
  for (let i = 0; i < rows.length / 12; i++) {
    const [a, b, c, , fx, fy, , , lx, ly, hx, hy] = input.subarray(12 * i, 12 * i + 12);
    const [x, y] = out.subarray(4 * i, 4 * i + 2);
    assert.ok(lx <= x && x <= hx && ly <= y && y <= hy, `infeasible step at row ${i}`);
    const gx = (a * x + b * y - fx) / Math.sqrt(a);
    const gy = (b * x + c * y - fy) / Math.sqrt(c);
    assert.ok((x === hx || gx >= -2e-6) && (x === lx || gx <= 2e-6), `x gradient ${gx} at row ${i}`);
    assert.ok((y === hy || gy >= -2e-6) && (y === ly || gy <= 2e-6), `y gradient ${gy} at row ${i}`);
  }
});

test('One-way and bilateral links minimize the modal energy on the clipped box', async () => {
  const rows = [];
  for (const [u, v] of [[-1, 0], [0, 1], [0.055, 1], [-1, -0.75], [2, -0.125], [1, 1]]) {
    for (const unilateral of [0, 1]) {
      for (const prescribed of [0, 1, 2]) {
        const lx = prescribed === 1 ? 0 : -1, hx = prescribed === 1 ? 0 : 0.75;
        const ly = prescribed === 2 ? 0 : -0.5, hy = prescribed === 2 ? 0 : 1;
        for (const s of [0, 0.25, 0.75, 1]) {
          const bias = -u * (lx + s * (hx - lx)) - v * (hy - s * (hy - ly));
          for (const fx of [-8, -0.25, 0.5, 8]) {
            for (const fy of [-8, -0.25, 0.5, 8]) {
              rows.push(2, -0.95, 0.5, 0, fx, fy, lx, ly, hx, hy, 0, 0, u, v, bias, unilateral);
            }
          }
        }
      }
    }
  }
  const input = Float32Array.from(rows);
  const out = await evaluateRows(`
    ${WGSL_BOX2}
    @compute @workgroup_size(64)
    fn check(@builtin(global_invocation_id) id: vec3u) {
      let b = 4u * id.x;
      let d = solve_link2(data[b].xyz, data[b+1u].xy, data[b+1u].zw, data[b+2u].xy, data[b+3u]);
      output[id.x] = vec4f(d, 0, 0);
    }`, input, rows.length / 16);
  // For a convex quadratic the gradient at the minimizer has
  // nonnegative dot product with every feasible direction. Check
  // against all vertices, independently of which bound the GPU chose.
  for (let i = 0; i < rows.length / 16; i++) {
    const [a, b, c, , fx, fy, lx, ly, hx, hy, , , u, v, bias, uni] = input.subarray(16*i, 16*i+16);
    const [x, y] = out.subarray(4*i, 4*i+2);
    const gap = (p, q) => u*p + v*q + bias;
    assert.ok(lx <= x && x <= hx && ly <= y && y <= hy);
    assert.ok(gap(x, y) >= -1e-6 && (uni || gap(x, y) < 1e-6), `gap at ${i}`);
    const gx = a*x + b*y - fx, gy = b*x + c*y - fy;
    const vertex = (p, q) => {
      if (p < lx-1e-7 || p > hx+1e-7 || q < ly-1e-7 || q > hy+1e-7) return;
      if (gap(p, q) < -1e-7 || (!uni && gap(p, q) > 1e-7)) return;
      assert.ok((p-x)*gx + (q-y)*gy >= -5e-6, `gradient at ${i}`);
    };
    for (const p of [lx, hx]) {
      for (const q of [ly, hy]) vertex(p, q);
      if (v) vertex(p, -(bias + u*p) / v);
    }
    if (u) for (const q of [ly, hy]) vertex(-(bias + v*q) / u, q);
  }
});

test('Diagonal stretches match full moment contractions and cubature off the principal axes', async () => {
  const registry = new MaterialMapRegistry();
  const materialMap = new MaterialMap([{ type: 'exp_diag', g: [1.2, -0.4, 0.95] }]);
  const group = registry.register(materialMap);
  const mu = new Float64Array(9);
  const Q = new Float64Array(81);
  const cubature = Array.from({ length: 16 }, (_, i) => {
    const p = [0.35 + Math.sin(i), Math.cos(i + 0.3), Math.sin(i - 0.7)];
    const w = 0.125;
    for (let a = 0; a < 3; a++) {
      mu[4 * a] += p[a] * w;
      for (let b = 0; b < 3; b++) Q[10 * (3 * a + b)] += w * p[a] * p[b];
    }
    return { x: p[0], y: p[1], z: p[2], w };
  });
  const packed = packDeformArchetypes([{ materialMap, vol: 2, B: 3, mu, Q, cubature }]);
  const sample = maxB => evaluateRows(`
    ${registry.emitWgsl()}
    ${deformHelpersWgsl(maxB, 1).replaceAll('deform_data[', 'data[')}
    @compute @workgroup_size(64)
    fn check(@builtin(global_invocation_id) id: vec3u) {
      let s = vec4f((f32(id.x / 8u) - 128.0) / 64.0, 0, 0, 0);
      let mg = ${group}u;
      let k = eval_deform_sweep_fused(0u, mg, 1u, 1.3, s, -0.8*s);
      let v = eval_deform_kinematics(0u, mg, 1u, 1.3, s, 1.5*s);
      let m = eval_deform_mss_diag(0u, mg, 1u, 1.3, s);
      let e = eval_neohookean(0u, mg, 1u, 0.85, 1.1, s, 0u, 1u);
      let values = array<vec4f, 8>(
        vec4f(k.y_com, m.x), vec4f(k.Ps0, k.Mss_cur_diag.x), vec4f(k.Hs0, k.Mss_prev_diag.x),
        vec4f(k.I_com[0], k.Mss_mid[0][0]), vec4f(k.I_com[1], v.Mss[0][0]), vec4f(k.I_com[2], e.f_el.x),
        vec4f(v.h_com, e.K_diag.x), vec4f(v.ydot_com, v.Hs0.x));
      output[id.x] = values[id.x % 8u];
    }`, packed, 2048);
  // A fourth basis slot forces the general shader on the same data.
  const reference = await sample(4);
  const fast = await sample(3);
  for (let i = 0; i < fast.length; i++) {
    assert.ok(Math.abs(fast[i] - reference[i]) < 2e-5 * (1 + Math.abs(reference[i])),
      `word ${i}: ${fast[i]} vs ${reference[i]}`);
  }

  // At light loads exp(g*s) can round to exactly one even when the
  // elastic stress is large enough to support the body.
  const near = await evaluateRows(`
    ${registry.emitWgsl()}
    ${deformHelpersWgsl(3, 1, -1, true).replaceAll('deform_data[', 'data[')}
    @compute @workgroup_size(64)
    fn check(@builtin(global_invocation_id) id: vec3u) {
      let s = vec4f((f32(id.x) - 32.0) * 1e-10, 0, 0, 0);
      let e = eval_neohookean(0u, ${group}u, 1u, 4e7, 8e7, s, 0u, 1u);
      output[id.x] = vec4f(e.f_el.x, e.K_diag.x, 0, 0);
    }`, packed, 64);
  const derivative = -2 * (8e7 * (1.2**2 + 0.4**2 + 0.95**2) + 8e7 * (1.2 - 0.4 + 0.95)**2);
  for (let i = 0; i < 64; i++) {
    assert.ok(Math.abs(near[4*i+1] / derivative + 1) < 2e-6);
    assert.ok(Math.abs(near[4*i] - derivative * (i-32) * 1e-10) < 2e-6);
  }
});

test('Mixed contact lanes preserve rigid endpoints and either ordering of the stretch and field', async () => {
  const stretch = { type: 'exp_diag', g: [-0.25, -0.5, 1] };
  const field = { type: 'linear', terms: [{ c: [0.75, -0.25, 0.5], pow: [1, 0, 2] }] };
  for (const modes of [[stretch], [stretch, field], [field, stretch]]) {
    const registry = new MaterialMapRegistry();
    const material = new MaterialMap(modes);
    registry.register(material);
    const rows = [], expected = [];
    for (let i = 0; i < 128; i++) {
      const X = [0.25, i / 64 - 1, 0.5];
      const s = [((i >> 1) % 5 - 2) / 4, ((i >> 1) % 7 - 3) / 8, 0, 0];
      rows.push(...X, i & 1, ...s);
      expected.push(...(i & 1 ? material.phiPoint(X, s) : X), 0);
    }
    const out = await evaluateRows(`
      ${registry.emitWgsl({ selectPhi: true })}
      @compute @workgroup_size(64)
      fn check(@builtin(global_invocation_id) id: vec3u) {
        let x = data[2u * id.x];
        output[id.x] = vec4f(map_phi(u32(x.w), x.xyz, data[2u * id.x + 1u]), 0);
      }`, Float32Array.from(rows), 128);
    for (let i = 0; i < expected.length; i++) {
      assert.ok(Math.abs(out[i] - expected[i]) <= (i & 4 ? 1e-6 : 0), `entry ${i} got ${out[i]}, expected ${expected[i]}`);
    }
  }
});

test('Mixed stretch and field moments, forces and tangents match the full matrices', async () => {
  const stretch = { type: 'exp_diag', g: [0.35, 0.7, -0.4] };
  // A full-rank displacement gradient exercises all four determinant coefficients.
  const field = { type: 'linear', terms: [
    { c: [0.5, 0.1, 0.3], pow: [1, 0, 0] },
    { c: [0.2, -0.2, 0.4], pow: [0, 1, 0] },
    { c: [0.3, 0.5, -0.6], pow: [0, 0, 1] },
    { c: [0.25, -0.3, -0.4], trig: 'sin', k: [1, -1, 2], bump: [0, 0, 0], radius: 0.48 },
  ] };
  for (const order of [[field, stretch], [stretch, field]]) {
    const registry = new MaterialMapRegistry();
    const materialMap = new MaterialMap(order);
    const group = registry.register(materialMap);
    const arches = [1, 126].map(n => ({
      materialMap, vol: 1, B: 4, mu: new Float64Array(12), Q: new Float64Array(144),
      cubature: Array.from({ length: n }, (_, i) => ({
        x: i / n - 0.5, y: 0.5 * Math.cos(i), z: 0.25 * Math.sin(i), w: 1 / n,
      })),
    }));
    const mode = singleLinearMode(arches);
    assert.equal(mode, order.indexOf(field));
    // Noncentral and off-axis, so a transpose or a sign error in a cross
    // moment is observable. Outside the bump several gradients coincide.
    for (const arch of arches) {
      for (const { x, y, z, w } of arch.cubature) {
        const { psi } = materialMap.psiAndDpsiPoint(mode, x, y, z);
        const basis = [[x, 0, 0], [0, y, 0], [0, 0, z], psi];
        for (let a = 0; a < 4; a++) {
          for (let i = 0; i < 3; i++) {
            arch.mu[a*3+i] += w * basis[a][i];
            for (let b = 0; b < 4; b++) {
              for (let j = 0; j < 3; j++) {
                arch.Q[(a*4+b)*9+i*3+j] += w * basis[a][i] * basis[b][j];
              }
            }
          }
        }
      }
    }
    const evaluate = linear => evaluateRows(`
      ${registry.emitWgsl()}
      ${deformHelpersWgsl(4, 2, linear).replaceAll('deform_data[', 'data[')}
      @compute @workgroup_size(64)
      fn check(@builtin(global_invocation_id) id: vec3u) {
        let sample_id = select((id.x - 1024u) / 16u, id.x, id.x < 1024u);
        let s = vec4f((f32(sample_id & 15u) - 8.0) * 0.09, (f32((sample_id >> 4u) & 15u) - 8.0) * 0.09, 0, 0);
        if (id.x >= 1024u) {
          let k = eval_deform_sweep_fused(1u, ${group}u, 2u, 1.3, s, -0.8*s);
          let v = eval_deform_kinematics(1u, ${group}u, 2u, 1.3, s, vec4f(1.4, -0.8, 0, 0));
          let d = eval_deform_mss_diag(1u, ${group}u, 2u, 1.3, s);
          let y = eval_deform_y_com(1u, ${group}u, 2u, s);
          let rows = array(
            vec4f(k.y_com, 0), vec4f(k.Ps0, 0), vec4f(k.Ps1, 0), vec4f(k.Hs0, 0), vec4f(k.Hs1, 0),
            vec4f(k.I_com[0], 0), vec4f(k.I_com[1], 0), vec4f(k.I_com[2], 0),
            k.Mss_mid[0], k.Mss_mid[1], k.Mss_cur_diag, k.Mss_prev_diag, vec4f(v.h_com, 0),
            vec4f(v.ydot_com, 0), vec4f(v.Mss[1].xy, d.xy), vec4f(y, 0));
          output[id.x] = rows[id.x & 15u];
          return;
        }
        let lanes = select(1u, 8u, id.x >= 512u);
        var result = vec4f(0);
        for (var i = 0u; i < lanes; i++) {
          let r = eval_neohookean((id.x >> 8u) & 1u, ${group}u, 2u, 1.3, 4.2, s, i, lanes);
          result += vec4f(r.f_el.xy, r.K_diag.xy);
        }
        output[id.x] = result;
      }`, packDeformArchetypes(arches, linear), 1024 + 256 * 16);
    const full = await evaluate(-1);
    const fast = await evaluate(mode);
    for (let i = 0; i < fast.length; i++) {
      const tolerance = 2e-5 * (1 + Math.abs(full[i]));
      assert.ok(Math.abs(fast[i] - full[i]) < tolerance, `mode ${mode} word ${i}: ${fast[i]} vs ${full[i]}`);
    }
  }
});
