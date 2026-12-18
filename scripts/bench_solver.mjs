// Run the same GPU benchmark against any checkout with the step_batch
// command encoder. No changes to the measured engine or scene are needed.
// SDF_ROOT=../baseline node scripts/bench_solver.mjs scenarios/*.json
// SDF_BASE=../baseline node scripts/bench_solver.mjs scenarios/*.json
// SDF_BASE runs each file in baseline, candidate, candidate, baseline
// order on the same device. SDF_ROOT selects the candidate checkout.
//
// Each additional compute pass around a stage has overhead. Compare runs
// of this script to one another and use sdf-sim for whole-step timings.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { resolveShapeAssets } from '../src/core/shape_assets.js';

const files = process.argv.slice(2);
if (!files.length) throw new Error('Usage: node scripts/bench_solver.mjs SCENARIO.json ...');
async function checkout(path, name) {
  const root = path ? pathToFileURL(resolve(path) + '/') : new URL('../', import.meta.url);
  const { ScenarioData } = await import(new URL('src/core/scenario.js', root));
  const { GpuSdfEngine } = await import(new URL('src/gpu/engine.js', root));
  return { root, name, ScenarioData, GpuSdfEngine, solverMs: 0, withGraphMs: 0 };
}

const candidate = await checkout(process.env.SDF_ROOT, 'candidate');
const base = process.env.SDF_BASE && await checkout(process.env.SDF_BASE, 'baseline');
const { initWebGPU, laneWidth } = await import(new URL('src/gpu/device.js', candidate.root));
const gpu = await initWebGPU({ dawnFlags: ['disable-dawn-features=timestamp_quantization'] });
if (!gpu.hasTimestampQuery) throw new Error('GPU timestamps are required');
const { device } = gpu;
// Each checkout caches its subgroup probe in its own WeakMap. Pass the
// result from the module which created this device to both engines.
const lanes = laneWidth(device);
const pageSteps = 128;
const capacity = 4096;
const querySet = device.createQuerySet({ type: 'timestamp', count: capacity });
const result = device.createBuffer({ size: capacity * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const read = device.createBuffer({ size: capacity * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const records = [];
const phases = [
  [/^(init_avbd_|init_or_update_joints_dual|solve_small_|primal_|compact_refinements|solve_articulated_trees|dual_update_contacts|snapshot_poses)/, 'sweeps'],
  [/^writeback_pair_cache$/, 'writeback'],
  [/^(island_|energy_|recover_velocities|clamp_post_velocities)/, 'recovery'],
  [/^(adjacency_|clear_adjacency|count_adjacency|prefix_scan|scatter_adjacency|colou?r_|count_color_|prepare_color_|scatter_color_)/, 'graph'],
  [/^(predict_step|clear_broadphase|insert_spatial_hash|query_spatial_hash|narrow_|prepare_narrow_|prepare_contact_indirect|save_failed_step|restore_failed_step)/, 'other'],
];

function profilePass(encoder, step) {
  let pass, phase;
  const groups = [];
  return {
    setPipeline(pipeline) {
      const name = phases.find(([re]) => re.test(pipeline.label))?.[1];
      if (!name) throw new Error(`Unclassified GPU pass: ${pipeline.label}`);
      if (phase !== name) {
        pass?.end();
        phase = name;
        const index = records.length * 2;
        if (index >= capacity) throw new Error('Too many passes for the timestamp page');
        records.push({ step, phase });
        pass = encoder.beginComputePass({
          timestampWrites: { querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 },
        });
        groups.forEach(args => pass.setBindGroup(...args));
      }
      pass.setPipeline(pipeline);
    },
    setBindGroup(...args) { groups[args[0]] = args; pass.setBindGroup(...args); },
    dispatchWorkgroups(...args) { pass.dispatchWorkgroups(...args); },
    dispatchWorkgroupsIndirect(...args) { pass.dispatchWorkgroupsIndirect(...args); },
    end() { pass.end(); },
  };
}

// Leave resource creation, copies, dispatches and submissions on the real
// device. Only the boundaries of the step's compute pass change.
function intercept(object, key, replacement) {
  return new Proxy(object, {
    get(target, prop) {
      if (prop === key) return replacement;
      const v = target[prop];
      return typeof v === 'function' ? v.bind(target) : v;
    },
  });
}

async function profile(engine) {
  const substeps = engine.substeps ?? 1;
  const limit = Math.max(1, Math.floor(pageSteps / substeps));
  let tick = 0;
  let step = 0;
  engine.device = intercept(device, 'createCommandEncoder', options => {
    const encoder = device.createCommandEncoder(options);
    if (options?.label !== 'step_batch') return encoder;
    return intercept(encoder, 'beginComputePass', () => profilePass(encoder, Math.floor(tick++ / substeps)));
  });
  const n = engine.scenario.totalSteps;
  const samples = Array.from({ length: n }, () => ({ sweeps: 0, writeback: 0, recovery: 0, graph: 0, other: 0 }));
  while (step < n) {
    records.length = 0;
    // Distribute the tail across full batches. Only timing data is mapped.
    const size = Math.floor((n - step) / Math.ceil((n - step) / limit));
    const end = step + size;
    await engine.stepBatch(size);
    step = tick / substeps;
    if (step !== end) throw new Error('Unexpected step count or overflow replay during profiling');
    const encoder = device.createCommandEncoder();
    encoder.resolveQuerySet(querySet, 0, records.length * 2, result, 0);
    encoder.copyBufferToBuffer(result, 0, read, 0, records.length * 16);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(read.getMappedRange());
    records.forEach(({ step, phase }, i) => {
      const ns = stamps[2 * i + 1] - stamps[2 * i];
      if (ns < 0n) throw new Error('Non-monotone GPU timestamps');
      samples[step][phase] += Number(ns);
    });
    read.unmap();
  }
  for (const s of samples) {
    if (!s.sweeps || (!s.writeback && !engine.fusedWriteback) || !s.recovery || !s.graph) {
      throw new Error('Missing stage timestamp');
    }
    // Rigid batches may finish the dual during writeback. Small graphs
    // can do the entire cache update inside the timed projection sweep.
    s.solver = s.sweeps + s.writeback;
    s.withGraphAndRecovery = s.graph + s.solver + s.recovery;
  }
  const stats = {};
  for (const key of ['sweeps', 'writeback', 'solver', 'graph', 'recovery', 'withGraphAndRecovery']) {
    const t = samples.map(s => s[key] / 1e6).sort((a, b) => a - b);
    const mean = t.reduce((sum, x) => sum + x, 0) / n;
    stats[key] = { p50: t[Math.floor(n / 2)], p95: t[Math.floor(n * 0.95)], mean };
  }
  return stats;
}

try {
  for (const file of files) {
    const source = readFileSync(file, 'utf8');
    for (const version of base ? [base, candidate, candidate, base] : [candidate]) {
      const raw = JSON.parse(source);
      await resolveShapeAssets(raw, rel => readFileSync(resolve(dirname(file), rel)));
      const scene = new version.ScenarioData(raw, file);
      const engine = await version.GpuSdfEngine.create(device, scene, { enableSleeping: false, lanes });
      try {
        if (engine.lanes !== lanes) throw new Error('Unexpected solver lane width');
        const ms = await profile(engine);
        version.solverMs += ms.solver.mean * scene.totalSteps;
        version.withGraphMs += ms.withGraphAndRecovery.mean * scene.totalSteps;
        console.log(JSON.stringify({
          id: scene.id, device: gpu.deviceName, steps: scene.totalSteps, ms,
          ...(base && { version: version.name, lanes }),
        }));
      } finally {
        engine.destroy();
      }
    }
  }
  if (base) {
    console.error(`Mean total GPU time over ${files.length} scenarios`);
    for (const [key, label] of [['solverMs', 'Solver including writeback'], ['withGraphMs', 'Solver including writeback, graph and recovery']]) {
      console.error(`${label} took ${(base[key] / 2).toFixed(2)} ms at baseline and ${(candidate[key] / 2).toFixed(2)} ms ` +
        `on the candidate, a ${(base[key] / candidate[key]).toFixed(3)}x speedup`);
    }
  }
} finally {
  read.destroy();
  result.destroy();
  querySet.destroy();
}
