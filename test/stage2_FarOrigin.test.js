// Stage 2: the broadphase hash grid is unbounded. The same scene translated kilometres from the origin (either sign) must
// find exactly the same broadphase pairs, with no overflow, on the small path (scene 02, 13 bodies) and the multi-lane
// path (scene 14, a touching stack of 102,401 bodies). Narrowphase contact counts are logged only: f32 world positions lose about 0.25 mm of
// precision at 3 km, which can move a contact row in or out. A last case puts three copies of scene 02 in one scene,
// about 4.5 km apart, and requires exactly three times the single copy's pairs: no hash collision may add or drop one.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const OFFSETS = [[0, 0, 0], [1000, 0, 0], [-3000, 2000, 0]];

async function firstStepCounters(gpu, file, off) {
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  for (const b of raw.bodies) {
    const key = b.generator ? 'origin' : 'pos'; // generator blocks place their lattice from 'origin'
    b[key] = b[key].map((v, a) => v + off[a]);
  }
  const scn = new ScenarioData(raw, file);
  const eng = new GpuSdfEngine(gpu.device, scn, { deviceName: gpu.deviceName, hasTimestampQuery: false, enableSleeping: false });
  try {
    await eng.stepBatch(1);
    return (await eng.readActiveContacts()).counters;
  } finally {
    eng.destroy();
  }
}

for (const file of ['scenarios/02_bowl_and_jacks.json', 'scenarios/14_gyroid_stack_100k.json']) {
  test(`Stage 2: ${file.split('/')[1]} far from the origin finds the same broadphase pairs`, async () => {
    const gpu = await initWebGPU();
    const runs = [];
    for (const off of OFFSETS) runs.push(await firstStepCounters(gpu, file, off));
    console.log(`  [far origin] ${OFFSETS.map((o, i) => `${o.join(',')}: broad=${runs[i].broadPairs} contacts=${runs[i].contacts}`).join(' | ')}`);
    for (let i = 0; i < runs.length; i++) {
      assert.equal(runs[i].overflow, 0, `overflow at offset ${OFFSETS[i]}`);
      assert.ok(runs[i].broadPairs > 0, `no broadphase pairs at offset ${OFFSETS[i]}`);
      assert.equal(runs[i].broadPairs, runs[0].broadPairs, `broadphase pairs at offset ${OFFSETS[i]} vs the origin`);
    }
  });
}

test("Stage 2: one scene spanning 4.5 km finds every copy's pairs exactly once", async () => {
  const gpu = await initWebGPU();
  const file = 'scenarios/02_bowl_and_jacks.json';
  const one = await firstStepCounters(gpu, file, [0, 0, 0]);
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  const bodies = [];
  OFFSETS.forEach((off, k) => {
    for (const b of raw.bodies) bodies.push({ ...b, name: `c${k}_${b.name}`, pos: b.pos.map((v, a) => v + off[a]) });
  });
  const scn = new ScenarioData({ ...raw, bodies, checks: [] }, file);
  const eng = new GpuSdfEngine(gpu.device, scn, { deviceName: gpu.deviceName, hasTimestampQuery: false, enableSleeping: false });
  try {
    await eng.stepBatch(1);
    const { counters } = await eng.readActiveContacts();
    console.log(`  [far extent] one copy: broad=${one.broadPairs} | ${OFFSETS.length} copies: broad=${counters.broadPairs}`);
    assert.equal(counters.overflow, 0);
    assert.equal(counters.broadPairs, OFFSETS.length * one.broadPairs);
  } finally {
    eng.destroy();
  }
});
