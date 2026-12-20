// Read-only GPU overlays for the contact guide. Capture output frames after
// the last solve of each interval, then map one display buffer after the run.
// Neither the engine nor the benchmark uses this code.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ScenarioData } from '../../src/core/scenario.js';
import { initWebGPU } from '../../src/gpu/device.js';
import { GpuSdfEngine } from '../../src/gpu/engine.js';
import { WGSL_COMMON } from '../../src/gpu/wgsl_common.js';
import { COUNTER_BNB_SEEDS, COUNTER_CONTACTS, COUNTER_OVERFLOW } from '../../src/gpu/wgsl_broadphase.js';
import { cleanRevision } from '../../src/revision.js';
import { observeSteps } from './passes.mjs';
import { crossing } from './crossing.mjs';

const revision = cleanRevision();
const gpu = await initWebGPU();
const { device } = gpu;
const frameVecs = 4, rowVecs = 6, seedCap = 16;
const read = path => JSON.parse(readFileSync(path));
const rounded = v => {
  assert.ok(Number.isFinite(v));
  return Number(v.toPrecision(7));
};

async function overlay(code, buffers) {
  const module = device.createShaderModule({ code: WGSL_COMMON + code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  return (encoder, count = 1) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(count);
    pass.end();
  };
}

// The normal and tangent loads in the side view are on the selected body.
// Pull the loads back through the engine's own generated material derivatives.
// The x,z projection is for drawing only. Magnitudes and products are 3D.
function glyphShader(engine, body) {
  const bodies = engine.scenario.bodies;
  return engine.mapWgsl + /* wgsl */ `
@group(0) @binding(0) var<storage, read> pose: array<BodyPose>;
@group(0) @binding(1) var<storage, read> vel: array<BodyVel>;
@group(0) @binding(2) var<storage, read> header: array<u32>;
@group(0) @binding(3) var<storage, read> detected: array<vec4f>;
@group(0) @binding(4) var<storage, read> hot: array<vec4f>;
@group(0) @binding(5) var<storage, read> cold: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> plot: array<vec4f>;
const groups = array<u32, ${bodies.length}>(${bodies.map(b => b.modeGroupId + 'u')});
const modes = array<u32, ${bodies.length}>(${bodies.map(b => b.m + 'u')});
fn column(b: u32, k: u32, X: vec3f) -> vec3f {
  return q_rot(pose[b].quat, map_U_col(groups[b], k, X, pose[b].s));
}
fn transport(b: u32, X: vec3f) -> mat3x3f {
  let r = q_rot(pose[b].quat, map_phi(groups[b], X, pose[b].s));
  var v = vec3f(0);
  for (var k = 0u; k < modes[b]; k++) { v += column(b, k, X) * vel[b].sdot[k]; }
  return mat3x3f(vel[b].v.xyz, cross(vel[b].w.xyz, r), v);
}
@compute @workgroup_size(1)
fn glyphs() {
  let b = ${body.gpuIndex}u;
  let center = body_world_pos(pose[b]);
  let axis = q_rot(pose[b].quat, vec3f(0, 0, 1));
  plot[0] = vec4f(center.xz, atan2(axis.x, axis.z), pose[b].s.x);
  plot[1] = vec4f(vel[b].v.xz, vel[b].w.y, vel[b].sdot.x);
  plot[2] = vec4f(center.y, axis.y, vel[b].v.y, f32(header[${COUNTER_OVERFLOW}]));
  var count = 0u;
  for (var i = 0u; i < header[${COUNTER_CONTACTS}]; i++) {
    let h = i * 5u;
    let pair = bitcast<vec4u>(detected[h]).xy;
    if (pair.x != b && pair.y != b) { continue; }
    let side = select(1u, 0u, pair.x == b);
    let sg = select(-1.0, 1.0, side == 0u);
    let point = pose[pair.x].home.xyz + hot[h + 1u].xyz;
    let n = hot[h + 2u].xyz;
    let t = hot[h + 3u].xyz;
    let dual = hot[h + 4u];
    let pressure = -(dual.x + min(hot[h + 1u].w, 0.0));
    let fnormal = sg * pressure * n;
    let ft = -sg * (dual.y * t + dual.z * cross(n, t));
    let torque = cross(point - center, fnormal + ft);
    let Xn = cold[i * 4u + side].xyz;
    let Xt = cold[i * 4u + side + 2u].xyz;
    let other = pair[1u - side];
    let opposite = cold[i * 4u + 1u - side].xyz;
    let parts = transport(b, Xn) - transport(other, opposite);
    let rel = parts[0] + parts[1] + parts[2];
    let tangent = rel - n * dot(rel, n);
    var load = 0.0;
    if (modes[b] > 0u) {
      load = dot(column(b, 0u, Xn), fnormal) + dot(column(b, 0u, Xt), ft);
    }
    let j = ${frameVecs}u + ${rowVecs}u * count;
    plot[j] = vec4f(point, detected[h + 3u].w);
    plot[j + 1u] = vec4f(sg * n, pressure);
    plot[j + 2u] = vec4f(ft, length(ft));
    plot[j + 3u] = vec4f(hot[h + 2u].w, torque.y, load, length(tangent));
    plot[j + 4u] = vec4f(Xn, f32(other));
    // Project each term into the tangent plane and then onto the world x axis.
    plot[j + 5u] = vec4f((vec3f(1, 0, 0) - n.x * n) * parts, tangent.x);
    count++;
  }
  plot[3] = vec4f(f32(count), vec3f(0.0));
}`;
}

function frame(v) {
  const [x, z, angle, s, vx, vz, spin, rate, y, axisY, vy, overflow, count] = v;
  assert.equal(overflow, 0);
  const rows = [];
  for (let i = 0; i < count; ++i) {
    const j = 4 * (frameVecs + rowVecs * i);
    const [px, py, pz, gap, nx, ny, nz, N, tx, ty, tz, T, mu, torque, load, slip, X, Y, Z, other,
      linear, spinPart, shape, slipX] = v.slice(j, j + 24);
    rows.push({ p: [px, py, pz], gap, n: [nx, ny, nz], N, ft: [tx, ty, tz], T, mu, torque, load,
      slip, slipX, partsX: [linear, spinPart, shape], rest: [X, Y, Z], other });
  }
  return { x, y, z, angle, axisY, s, vx, vy, vz, spin, rate, rows };
}

// One extra teaching illustration for the rigid cradle. Plot actual GPU
// seed positions before and after local refinement. The separate square
// grids sample the predicted fields on y=0 to illustrate the Lipschitz
// inequality. These are deliberately independent of the 3D search tree.
const gridSizes = [8, 16, 32], extent = 0.112, zMid = 0.032;
const gridCells = gridSizes.reduce((a, n) => a + n * n, 0);
const insetBytes = 16 * (1 + 2 * seedCap + gridCells);
async function inset(engine, buffer) {
  const [base, top] = engine.scenario.bodies;
  assert.equal(base.m + top.m, 0);
  const [before, after] = await Promise.all([false, true].map(post => overlay(
    engine.shapeWgsl + /* wgsl */ `
@group(0) @binding(0) var<storage, read> pred: array<BodyPose>;
@group(0) @binding(1) var<storage, read> header: array<u32>;
@group(0) @binding(2) var<storage, read> scratch: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> panel: array<vec4f>;
@compute @workgroup_size(64)
fn markers(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let count = header[${COUNTER_BNB_SEEDS}];
  if (i == 0u) { panel[0] = vec4f(body_world_pos(pred[1]), f32(count)); }
  if (i < min(count, ${seedCap}u)) {
    let p = scratch[${engine.bnbSeedOffsetVec4}u + i * 4u];
    panel[${1 + (post ? seedCap : 0)}u + i] = vec4f(p.xyz, ${post ? 'p.w' : '0.0'});
  }
  ${post ? '' : `if (i >= ${gridCells}u) { return; }
  var k = i;
  var n = ${gridSizes[0]}u;
  for (var level = 1u; k >= n * n; level++) { k -= n * n; n *= 2u; }
  let center = (vec2f(f32(k % n), f32(k / n)) + 0.5) / f32(n) - 0.5;
  let p = vec3f(center.x, 0, center.y) * ${extent} + vec3f(0, 0, ${zMid});
  let a = q_rot_inv(pred[0].quat, p - body_world_pos(pred[0]));
  let b = q_rot_inv(pred[1].quat, p - body_world_pos(pred[1]));
  let f = eval_shape(${base.shapeId}u, a, pred[0].s, 0);
  let g = eval_shape(${top.shapeId}u, b, pred[1].s, 0);
  let lower = 2.0 * max(f, g) - sqrt(2.0) * ${extent} / f32(n);
  panel[i + ${1 + 2 * seedCap}u] = vec4f(f, g, lower, 0);`}
}`, [engine.bufPosesPred, engine.bufPairWs, engine.bufBnbScratch, buffer])));
  return { before: enc => before(enc, Math.ceil(gridCells / 64)), after };
}

function panel(v) {
  const count = v[3];
  assert.ok(count > 0 && count <= seedCap);
  const seeds = Array.from({ length: count }, (_, i) => {
    const j = (1 + i) * 4, k = j + seedCap * 4;
    return { start: v.slice(j, j + 3), end: v[k + 3] < 1 ? v.slice(k, k + 4) : null };
  });
  let offset = (1 + 2 * seedCap) * 4;
  const grids = gridSizes.map(n => Array.from({ length: n * n }, () => {
    const cell = v.slice(offset, offset + 3);
    offset += 4;
    return cell;
  }));
  return { predicted: v.slice(0, 3), seeds, extent, zMid, gridSizes, grids };
}

async function record(data, names, withInset = false) {
  const scene = new ScenarioData(data);
  const engine = await GpuSdfEngine.create(device, scene, { enableSleeping: false });
  const temps = [];
  function alloc(size, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC) {
    const buffer = device.createBuffer({ size, usage });
    temps.push(buffer);
    return buffer;
  }
  try {
    assert.ok(!engine.multiLaneRigid && !engine.splitOrigins && !engine.canOverflow, 'Requires a small general-layout scene');
    const bodies = names.map(name => scene.byName.get(name));
    const stride = 16 * (frameVecs + rowVecs * (scene.numBodies - 1) * engine.kMax);
    const total = scene.nFrames * names.length * stride;
    const staging = alloc(total + (withInset ? insetBytes : 0), GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const hotCopy = alloc(engine.bufContactsHot.size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const plot = alloc(stride);
    const draw = await Promise.all(bodies.map(body => overlay(glyphShader(engine, body),
      [engine.bufPosesCurr, engine.bufVelsCurr, engine.bufPairWs, hotCopy, engine.bufContactsHot, engine.bufContactsCold, plot])));
    const panelBuf = withInset && alloc(insetBytes);
    const markers = withInset && await inset(engine, panelBuf);
    const period = scene.stepsPerFrame * engine.substeps;
    let frames = 0, copies = 0;
    function output(enc) {
      for (const display of draw) {
        display(enc);
        enc.copyBufferToBuffer(plot, 0, staging, stride * copies++, stride);
      }
      ++frames;
    }
    const enc = device.createCommandEncoder();
    output(enc);
    device.queue.submit([enc.finish()]);
    const finish = observeSteps(engine, {
      stage(label, tick) {
        if (tick % period) return 'skip';
        if (withInset && tick === period && label === 'narrow_bnb_polish') return 'polish';
        if (label === 'narrow_bnb_emit' || label === 'prepare_contact_indirect') return 'emit';
        if (/^(predict_step|clear_broadphase|insert_spatial_hash|query_spatial_hash|narrow_|prepare_narrow_)/.test(label)) return 'detect';
        return 'solve';
      },
      after(encoder, part, tick) {
        if (withInset && tick === period) {
          if (part === 'detect') markers.before(encoder);
          if (part === 'polish') {
            markers.after(encoder);
            encoder.copyBufferToBuffer(panelBuf, 0, staging, total, insetBytes);
          }
        }
        if (part === 'emit') encoder.copyBufferToBuffer(engine.bufContactsHot, 0, hotCopy, 0, hotCopy.size);
        if (part === 'solve') output(encoder);
      },
    });
    await engine.stepBatch(scene.totalSteps);
    finish();
    assert.equal(frames, scene.nFrames);
    await staging.mapAsync(GPUMapMode.READ);
    const raw = staging.getMappedRange();
    const result = {};
    for (const [index, body] of bodies.entries()) {
      const track = Array.from({ length: frames }, (_, i) => {
        const offset = (i * names.length + index) * stride;
        return frame(Array.from(new Float32Array(raw, offset, stride / 4), rounded));
      });
      result[body.name] = { fps: scene.outputHz, ticksPerStep: engine.substeps, mass: rounded(body.mass),
        radius: data.bodies[body.scenarioIndex].shape.r, frames: track };
      if (withInset) result[body.name].panel = panel(Array.from(new Float32Array(raw, total), rounded));
    }
    staging.unmap();
    return result;
  } finally {
    temps.forEach(b => b.destroy());
    engine.destroy();
  }
}

try {
  const guard = await crossing(device, read('scenarios/12_thin_plates_and_cards.json'), 'pellet_1', 'thin_shield');
  const { top } = await record(read('web/collisions/cradle.json'), ['top'], true);
  const drops = {}, stiff = {};
  for (const [E, set] of [[3000, drops], [6000, stiff]]) {
    for (const mu of [0, 0.1, 0.3, 0.6]) {
      const scene = read('web/collisions/glancing.json');
      scene.bodies.forEach(body => { body.mu = mu; });
      scene.bodies.find(body => body.name === 'drop').material.E = E;
      const { drop } = await record(scene, ['drop']);
      set[mu] = drop;
    }
  }
  const driven = read('scenarios/08_portable_hole_and_wave.json');
  const { surfer_ball, victim_ball } = await record(driven, ['surfer_ball', 'victim_ball']);
  // The cut-out illustrates the motion of a zero set. Only positions
  // and the number of constraints are drawn, including unloaded ones.
  const hole = { fps: victim_ball.fps, radius: victim_ball.radius,
    frames: victim_ball.frames.map(({ x, y, z, rows }) => ({ x, y, z, count: rows.length })) };
  console.log(JSON.stringify({ revision, gpu: gpu.deviceName, date: new Date().toISOString().slice(0, 10),
    cradle: top, drops, stiff, wave: surfer_ball, hole, guard }));
} finally {
  device.destroy();
}
