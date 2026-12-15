#!/usr/bin/env node
// GPU time of one step, split by stage, measured with timestamp queries around the engine's own compute passes.
//
//   node scripts/stage_times.mjs SCENE.json [SCENE.json ...] > web/data/stages.json
//
// The engine and the scene are not changed: only the boundaries of the step's compute pass are, so that each run
// of passes of one stage is timed by itself (the technique of scripts/bench_solver.mjs). Every extra boundary
// costs time, and the numbers are means over the run where ./sdf-sim reports a median, so the total here is above
// the simulator's step time (by a twentieth in a scene the solve dominates, by half in a very small one): read
// these numbers as shares. Run it with nothing else on the GPU.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const files = process.argv.slice(2);
if (!files.length) { console.error('usage: node scripts/stage_times.mjs SCENE.json [SCENE.json ...] > web/data/stages.json'); process.exit(2); }

// stage of a compute pipeline, by its label
const STAGES = [
  ['predict', 'Predict', /^(predict_step|save_failed_step|restore_failed_step)/],
  ['broad', 'Broad phase', /^(clear_broadphase|insert_spatial_hash|query_spatial_hash)/],
  ['narrow', 'Contact search', /^(narrow_|prepare_narrow_|prepare_contact_indirect)/],
  ['graph', 'Colouring', /^(adjacency_|clear_adjacency|count_adjacency|prefix_scan|scatter_adjacency|colou?r_|count_color_|prepare_color_|scatter_color_)/],
  ['solve', 'Solve', /^(init_avbd_|init_or_update_joints_dual|solve_small_|primal_|compact_refinements|solve_articulated_trees|dual_update_contacts|snapshot_poses|writeback_pair_cache)/],
  ['recover', 'Velocities', /^(island_|energy_|recover_velocities|clamp_post_velocities)/],
];

const gpu = await initWebGPU({ dawnFlags: ['disable-dawn-features=timestamp_quantization'] });
if (!gpu.hasTimestampQuery) throw new Error('GPU timestamps are required');
const { device } = gpu;
const capacity = 4096;
const querySet = device.createQuerySet({ type: 'timestamp', count: capacity });
const result = device.createBuffer({ size: capacity * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const read = device.createBuffer({ size: capacity * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const records = [];

function profilePass(encoder, step) {
  let pass, stage;
  const groups = [];
  return {
    setPipeline(pipeline) {
      const name = STAGES.find(([, , re]) => re.test(pipeline.label))?.[0];
      if (!name) throw new Error(`Unclassified GPU pass: ${pipeline.label}`);
      if (stage !== name) {
        pass?.end();
        stage = name;
        const index = records.length * 2;
        if (index >= capacity) throw new Error('Too many passes for the timestamp page');
        records.push({ step, stage });
        pass = encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 } });
        groups.forEach((a) => pass.setBindGroup(...a));
      }
      pass.setPipeline(pipeline);
    },
    setBindGroup(...a) { groups[a[0]] = a; pass.setBindGroup(...a); },
    dispatchWorkgroups(...a) { pass.dispatchWorkgroups(...a); },
    dispatchWorkgroupsIndirect(...a) { pass.dispatchWorkgroupsIndirect(...a); },
    end() { pass.end(); },
  };
}
// resource creation, copies, dispatches and submissions stay on the real device
function intercept(object, key, replacement) {
  return new Proxy(object, {
    get(target, prop) {
      if (prop === key) return replacement;
      const v = target[prop];
      return typeof v === 'function' ? v.bind(target) : v;
    },
  });
}

async function profile(engine, batch) {
  const substeps = engine.substeps ?? 1;
  let tick = 0, step = 0;
  engine.device = intercept(device, 'createCommandEncoder', (options) => {
    const encoder = device.createCommandEncoder(options);
    if (options?.label !== 'step_batch') return encoder;
    return intercept(encoder, 'beginComputePass', () => profilePass(encoder, Math.floor(tick++ / substeps)));
  });
  const n = engine.scenario.totalSteps;
  const samples = Array.from({ length: n }, () => Object.fromEntries(STAGES.map(([k]) => [k, 0])));
  while (step < n) {
    records.length = 0;
    const size = Math.min(batch, n - step);
    await engine.stepBatch(size);
    step = tick / substeps;
    const encoder = device.createCommandEncoder();
    encoder.resolveQuerySet(querySet, 0, records.length * 2, result, 0);
    encoder.copyBufferToBuffer(result, 0, read, 0, records.length * 16);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(read.getMappedRange());
    records.forEach((r, i) => { if (r.step < n) samples[r.step][r.stage] += Number(stamps[2 * i + 1] - stamps[2 * i]); });
    read.unmap();
  }
  const out = {};
  for (const [k] of STAGES) out[k] = Number((samples.reduce((a, s) => a + s[k], 0) / n / 1e6).toFixed(5));
  return out;
}

const scenes = [];
try {
  for (const file of files) {
    const raw = JSON.parse(readFileSync(file, 'utf8'));
    await resolveShapeAssets(raw, (rel) => import('node:fs').then((fs) => fs.promises.readFile(path.resolve(path.dirname(file), rel))));
    const scn = new ScenarioData(raw, file);
    let ms = null;
    // fewer steps per batch if the passes of one batch do not fit the timestamp page
    for (const batch of [32, 8, 2, 1]) {
      const engine = await GpuSdfEngine.create(device, scn, { enableSleeping: false });
      try { ms = await profile(engine, batch); } catch (e) { if (!/Too many passes/.test(e.message)) throw e; } finally { engine.destroy(); }
      if (ms) break;
    }
    if (!ms) throw new Error(`${raw.id}: one step has more passes than the timestamp page holds`);
    const total = Object.values(ms).reduce((a, b) => a + b, 0);
    scenes.push({ id: raw.id, title: raw.title || raw.id, bodies: scn.bodies.length, dynamic: scn.bodies.filter((b) => b.motion === 'dynamic').length, steps: scn.totalSteps, total_ms: Number(total.toFixed(5)), ms });
    console.error(`${raw.id}: ${total.toFixed(3)} ms per step  ${STAGES.map(([k]) => `${k} ${(100 * ms[k] / total).toFixed(0)}%`).join('  ')}`);
  }
} finally {
  read.destroy(); result.destroy(); querySet.destroy();
}
console.log(JSON.stringify({
  what: 'Mean GPU time of one step by stage, in ms; written by scripts/stage_times.mjs.',
  gpu: gpu.deviceName,
  stages: STAGES.map(([key, name]) => ({ key, name })),
  scenes,
}, null, 1));
process.exit(0);
