// node scripts/collisions/profile.mjs > profile.json
// GPU times for whole nominal steps, summing subticks before percentiles.
// Counter copies follow the timed narrow phase and are mapped once per page.
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { ScenarioData } from '../../src/core/scenario.js';
import { initWebGPU } from '../../src/gpu/device.js';
import { GpuSdfEngine } from '../../src/gpu/engine.js';
import * as counters from '../../src/gpu/wgsl_broadphase.js';
import { cleanRevision } from '../../src/revision.js';
import { observeSteps } from './passes.mjs';

const revision = cleanRevision();
const gpu = await initWebGPU({ dawnFlags: ['disable-dawn-features=timestamp_quantization'] });
assert.ok(gpu.hasTimestampQuery, 'GPU timestamps required');
const { device } = gpu;
const page = 128;
const stamps = device.createQuerySet({ type: 'timestamp', count: 4 * page });
const copy = GPUBufferUsage.COPY_SRC;
const result = device.createBuffer({ size: 32 * page, usage: GPUBufferUsage.QUERY_RESOLVE | copy });
const read = device.createBuffer({ size: 96 * page, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const keys = {
  candidates: counters.COUNTER_BROAD_PAIRS, carried: counters.COUNTER_POLISH_PAIRS,
  search: counters.COUNTER_BNB_PAIRS, swept: counters.COUNTER_SWEPT_PAIRS,
  seeds: counters.COUNTER_BNB_SEEDS, rows: counters.COUNTER_CONTACTS,
};

function distribution(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const pct = p => sorted[Math.floor(values.length * p)] / 1e6;
  return { p50: pct(0.5), p95: pct(0.95) };
}

async function profile(scene) {
  const engine = await GpuSdfEngine.create(device, scene, { enableSleeping: false });
  const steps = scene.totalSteps, ticks = engine.substeps;
  const perPage = Math.floor(page / ticks);
  const sums = Object.fromEntries(Object.keys(keys).map(key => [key, 0]));
  const broad = Array(steps).fill(0), narrow = Array(steps).fill(0);
  let first = 0, measured = 0;
  const finish = observeSteps(engine, {
    stage(label) {
      if (/^(clear_broadphase|insert_spatial_hash|query_spatial_hash)$/.test(label)) return 'broad';
      if (/^(narrow_|prepare_narrow_|prepare_contact_indirect)/.test(label)) return 'narrow';
      return 'other';
    },
    timing(stage, tick) {
      if (stage === 'other') return;
      const index = (tick - 1 - first * ticks) * 4 + (stage === 'broad' ? 0 : 2);
      assert.equal(index, measured);
      measured += 2;
      return { timestampWrites: { querySet: stamps, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 } };
    },
    after(encoder, stage, tick) {
      if (stage !== 'narrow') return;
      const offset = (tick - 1 - first * ticks) * 64;
      encoder.copyBufferToBuffer(engine.bufPairWs, 0, read, offset, 64);
    },
  });
  try {
    assert.ok(perPage >= 1 && !engine.enableSleeping);
    while (first < steps) {
      const count = Math.floor((steps - first) / Math.ceil((steps - first) / perPage));
      measured = 0;
      await engine.stepBatch(count);
      assert.equal(measured, 4 * count * ticks);
      const encoder = device.createCommandEncoder();
      encoder.resolveQuerySet(stamps, 0, measured, result, 0);
      encoder.copyBufferToBuffer(result, 0, read, 64 * page, 8 * measured);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const buffer = read.getMappedRange();
      const times = new BigUint64Array(buffer, 64 * page, measured);
      for (let i = 0; i < count * ticks; ++i) {
        const ctr = new Uint32Array(buffer, 64 * i, 16);
        assert.equal(ctr[counters.COUNTER_OVERFLOW], 0);
        for (const [name, idx] of Object.entries(keys)) sums[name] += ctr[idx];
        const s = first + Math.floor(i / ticks);
        const [a, b, c, d] = times.subarray(i * 4, i * 4 + 4);
        assert.ok(a <= b && b <= c && c <= d);
        broad[s] += Number(b - a);
        narrow[s] += Number(d - c);
      }
      read.unmap();
      first += count;
    }
    finish();
    return { id: scene.id, steps, ticksPerStep: ticks, sums,
      broadMs: distribution(broad), narrowMs: distribution(narrow),
      combinedMs: distribution(broad.map((v, i) => v + narrow[i])) };
  } finally {
    engine.destroy();
  }
}

try {
  const scenes = [];
  for (const file of readdirSync('scenarios').filter(f => /^\d\d_.*\.json$/.test(f)).sort()) {
    const scene = new ScenarioData(JSON.parse(readFileSync('scenarios/' + file)), file);
    const row = await profile(scene);
    console.error(scene.id, row.narrowMs.p50, 'ms narrow phase');
    scenes.push(row);
  }
  assert.equal(scenes.length, 14);
  console.log(JSON.stringify({ revision, date: new Date().toISOString().slice(0, 10), gpu: gpu.deviceName,
    sleeping: false, scenes }, null, 2));
} finally {
  read.destroy();
  result.destroy();
  stamps.destroy();
  device.destroy();
}
