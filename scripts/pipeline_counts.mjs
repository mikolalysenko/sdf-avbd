#!/usr/bin/env node
// How many pairs each stage of the contact pipeline handles, sampled along a run:
//
//   node scripts/pipeline_counts.mjs SCENE.json [SCENE.json ...] [--samples 40] > web/data/pipeline.json
//
// For each sample the engine advances to the step and its pair counters are read once (a diagnostic readback
// between batches; nothing is read back while stepping). Every pair the broad phase proposes ends in exactly one
// of three places in pass 1 of the narrow phase: dropped (oriented-box tests and the two field probes), carried
// (its stored witnesses are polished at the new pose, no search) or searched (queued for the branch-and-bound
// workgroup; `swept` of those also get the swept crossing guard). `contacts` is the number of contact rows that
// reach the solver.

import fs from 'node:fs';
import path from 'node:path';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import {
  COUNTER_BROAD_PAIRS, COUNTER_POLISH_PAIRS, COUNTER_BNB_PAIRS, COUNTER_CONTACTS, COUNTER_SWEPT_PAIRS,
} from '../src/gpu/wgsl_broadphase.js';

const args = process.argv.slice(2);
const at = args.indexOf('--samples');
const samples = at >= 0 ? Number(args[at + 1]) : 40;
const files = args.filter((a, i) => !a.startsWith('--') && (at < 0 || i !== at + 1));
if (files.length === 0) {
  console.error('usage: node scripts/pipeline_counts.mjs SCENE.json [...] [--samples N]');
  process.exit(2);
}

const gpu = await initWebGPU();
const out = [];
for (const file of files) {
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  await resolveShapeAssets(raw, (rel) => fs.promises.readFile(path.resolve(path.dirname(file), rel)));
  const scn = new ScenarioData(raw, file);
  const engine = await GpuSdfEngine.create(gpu.device, scn, { deviceName: gpu.deviceName, hasTimestampQuery: false, enableSleeping: false });
  const total = Math.round(raw.duration / raw.dt);
  const rows = [];
  for (let k = 1; k <= samples; k++) {
    const target = Math.max(1, Math.round((k * total) / samples));
    if (target > engine.stepIndex) await engine.stepBatch(target - engine.stepIndex);
    await gpu.device.queue.onSubmittedWorkDone();
    const c = new Uint32Array(await engine._readBuffer(engine.bufPairWs, 64)); // the counters at the head of the pair workspace
    const broad = c[COUNTER_BROAD_PAIRS], carried = c[COUNTER_POLISH_PAIRS], searched = c[COUNTER_BNB_PAIRS];
    rows.push({
      step: engine.stepIndex, t: Number((engine.stepIndex * raw.dt).toFixed(4)),
      broad, dropped: Math.max(0, broad - carried - searched), carried, searched, swept: c[COUNTER_SWEPT_PAIRS], contacts: c[COUNTER_CONTACTS],
    });
  }
  engine.destroy();
  out.push({ id: raw.id, title: raw.title, bodies: scn.numBodies, dynamic: scn.numDynamic, dt: raw.dt, samples: rows });
  console.error(`${raw.id}: ${rows.length} samples, last ${JSON.stringify(rows[rows.length - 1])}`);
}
process.stdout.write(JSON.stringify({ what: 'Pairs per stage of the contact pipeline; written by scripts/pipeline_counts.mjs.', gpu: gpu.deviceName, scenes: out }) + '\n');
process.exit(0);
