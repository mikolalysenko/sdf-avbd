// Stage 2: the broadphase hash grid is unbounded. The same scene translated kilometres from the origin (either sign) must
// find exactly the same broadphase pairs, with no overflow, on the small path (scene 02, 13 bodies) and the multi-lane
// path (scene 14, a touching stack of 102,401 bodies). The narrowphase may select different redundant witnesses.
// Another case puts three copies of scene 02 in one scene,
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

test('A gap smaller than one world-space float separates neighbours in each hash axis', async () => {
  const { device } = await initWebGPU();
  const bodies = [];
  for (const origin of [-100000, 100000]) {
    for (let axis = 0; axis < 3; axis++) {
      // The first two beads overlap by 0.1 mm. The last has a 1 mm
      // clearance. The spacing of f32 coordinates here is 7.8125 mm.
      for (const x of [0, 0.0039, 0.0089]) {
        const pos = [0, 0, 0];
        pos[axis] = origin + x;
        bodies.push({ name: 'bead_' + bodies.length, motion: 'dynamic', mass: 1, pos, shape: 'bead' });
      }
    }
  }
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'distant_beads', dt: 1 / 240, duration: 1 / 240, output_hz: 240,
    gravity: [0, 0, 0], shapes: { bead: { type: 'sphere', r: 0.002 } }, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    await engine.stepBatch(1);
    const { counters, contacts } = await engine.readActiveContacts();
    assert.equal(counters.overflow, 0);
    assert.equal(counters.broadPairs, 6);
    const pairs = new Set(contacts.map(({ a, b }) => a + '/' + b));
    for (let i = 0; i < bodies.length; i += 3) {
      const a = scene.byName.get(bodies[i].name).gpuIndex;
      const b = scene.byName.get(bodies[i + 1].name).gpuIndex;
      assert.ok(pairs.has(Math.min(a, b) + '/' + Math.max(a, b)), 'missing contact at ' + bodies[i].pos);
    }
  } finally {
    engine.destroy();
  }
});
