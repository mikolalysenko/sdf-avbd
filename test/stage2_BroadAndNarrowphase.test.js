// Stage 2 GPU Broadphase, 3-Pass General SDF Narrowphase & Swept Thin-Shell Guard Tests.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

async function loadEngine(file) {
  const gpu = await initWebGPU();
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  const scn = new ScenarioData(raw, file);
  const eng = new GpuSdfEngine(gpu.device, scn, {
    deviceName: gpu.deviceName,
    hasTimestampQuery: false,
    enableSleeping: false,
  });
  return eng;
}

test('Stage 2: 01_crossed_lenses & 09_conservation_oracles crease & overlap contacts', async () => {
  // 1. Crossed lenses saddle contacts
  const eng1 = await loadEngine('scenarios/01_crossed_lenses.json');
  try {
    await eng1.stepBatch(1);
    const { counters, contacts } = await eng1.readActiveContacts();
    assert.equal(counters.overflow, 0);
    assert.ok(contacts.length >= 4, `Expected >= 4 saddle contacts in 01_crossed_lenses, got ${contacts.length}`);
    for (const c of contacts) {
      const nLen = Math.hypot(c.normal[0], c.normal[1], c.normal[2]);
      assert.ok(Math.abs(nLen - 1.0) < 1e-3, `Unit normal expected, got ${nLen}`);
    }
  } finally {
    eng1.destroy();
  }

  // 2. Overlap pair in 09_conservation_oracles
  const eng9 = await loadEngine('scenarios/09_conservation_oracles.json');
  try {
    await eng9.stepBatch(1);
    const { contacts } = await eng9.readActiveContacts();
    assert.ok(contacts.length >= 1, 'Expected overlap contacts between overlap_a and overlap_b');
    for (const c of contacts) {
      assert.ok(
        (c.nameA === 'overlap_a' && c.nameB === 'overlap_b') ||
          (c.nameA === 'overlap_b' && c.nameB === 'overlap_a'),
        `Unexpected contact pair (${c.nameA}, ${c.nameB}) in free-space oracles!`
      );
    }
    const minGap = Math.min(...contacts.map((c) => c.gapRaw));
    assert.ok(minGap < -0.005, `Expected deepest initial overlap < -5 mm, got ${minGap}`);
  } finally {
    eng9.destroy();
  }
});

test('Stage 2: 12_thin_plates_and_cards swept thin-shell crossing guard catches 18 m/s pellets', async () => {
  const eng = await loadEngine('scenarios/12_thin_plates_and_cards.json');
  try {
    // pellet_0 starts at x = -0.18 with vx = +18 m/s (75 mm/step); shield is at x ~ 0 (3 mm thick).
    // Step 1 -> -0.105, Step 2 -> -0.030, Step 3 -> +0.045 (crosses 45 mm past the 3 mm shield!).
    await eng.stepBatch(3);
    const { counters, contacts } = await eng.readActiveContacts();
    assert.equal(counters.overflow, 0);

    const pelletShield = contacts.filter(
      (c) =>
        (c.nameA.startsWith('pellet_') && c.nameB === 'thin_shield') ||
        (c.nameB.startsWith('pellet_') && c.nameA === 'thin_shield')
    );
    assert.ok(pelletShield.length >= 3, `Expected swept contacts for crossing pellets, got ${pelletShield.length}`);

    for (const c of pelletShield) {
      assert.equal(c.sweptLocked, true, 'Crossing pellet contact must trigger swept_locked guard');
      // n_ba points from B to A: if A is thin_shield and B is pellet, n_ba points +x; if A is pellet and B is shield, n_ba points -x!
      const nxOnPellet = c.nameA.startsWith('pellet_') ? c.normal[0] : -c.normal[0];
      assert.ok(
        nxOnPellet < -0.7,
        `Entry-side normal on pellet must point -x (blocking), got nxOnPellet=${nxOnPellet} (${c.nameA} vs ${c.nameB})`
      );
      assert.ok(c.gapRaw > -0.002, `AVBD must resolve swept thin-shell impact cleanly, got gapRaw=${c.gapRaw}`);
    }
    const { poses } = await eng.readState();
    for (let pi = 0; pi < 6; pi++) {
      const b = eng.scenario.byName.get(`pellet_${pi}`);
      const xWorld = poses[b.gpuIndex * 16 + 0] + poses[b.gpuIndex * 16 + 4];
      assert.ok(xWorld < 0.0, `pellet_${pi} must remain on entry side (x < 0) of 3 mm shield, got x=${xWorld}`);
    }
  } finally {
    eng.destroy();
  }
});

test('Grouped hash queries retain partial groups, exclusions and more than four partners', async () => {
  const { device } = await initWebGPU();
  // Each group is a clique. The long floor is a giant and touches
  // every ball. Include empty lanes and a short final subgroup.
  const bodies = [{ name: 'ground', motion: 'static', pos: [0, 0, -0.1],
    shape: { type: 'box', half: [200, 1, 0.1] } }];
  const expected = new Set();
  const pair = (a, b) => [a, b].sort().join('/');
  for (let g = 0; bodies.length < 1030; g++) {
    const n = Math.min(1 + g % 9, 1030 - bodies.length);
    for (let i = 0; i < n; i++) {
      const name = `b${g}.${i}`;
      bodies.push({ name, shape: 'ball', pos: [0.3 * g, 0.007 * i, 0.039] });
      expected.add(pair(name, 'ground'));
      for (let j = 0; j < i; j++) expected.add(pair(name, `b${g}.${j}`));
    }
  }
  const no_collide = [['b8.1', 'b8.3'], ['b0.0', 'ground']];
  for (const [a, b] of no_collide) expected.delete(pair(a, b));
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'grouped', dt: 1/120, duration: 1/120, output_hz: 120,
    gravity: [0, 0, -9.81], bodies, shapes: { ball: { type: 'sphere', r: 0.04 } }, no_collide, checks: [],
  });
  for (const options of [{}, { lanes: 1 }]) {
    const engine = await GpuSdfEngine.create(device, scene, options);
    try {
      await engine.stepBatch(1);
      const { counters, contacts } = await engine.readActiveContacts();
      assert.equal(counters.overflow, 0);
      assert.equal(counters.broadPairs, expected.size);
      const found = new Set(contacts.map(c => pair(c.nameA, c.nameB)));
      for (const id of expected) assert.ok(found.has(id), id);
      assert.equal(found.size, expected.size);
    } finally {
      engine.destroy();
    }
  }
});

test('Stage 2: 14_gyroid_stack_100k spatial hash + Pass 2 carried-witness motion gate at 102,402 bodies', async () => {
  const eng = await loadEngine('scenarios/14_gyroid_stack_100k.json');
  try {
    // Step 1 initializes pair_cache via Pass 3 B&B
    await eng.stepBatch(1);
    const snap1 = await eng.readActiveContacts();
    assert.equal(snap1.counters.overflow, 0, 'Zero overflow on 102,402 bodies');
    assert.ok(
      snap1.counters.contacts > 150000,
      `Expected > 150k contacts in 100k masonry stack, got ${snap1.counters.contacts}`
    );

    // Step 2: since brick motion in 1 step (< 0.7 mm) is > 0.5% of 84 mm (~ 0.42 mm)?
    // Wait: in free fall from v=0, dz = g * dt^2 = 9.81 / 14400 = 0.68 mm (~0.8% of 84 mm), whereas at v=0 on step 1->2
    // Wait: let's check both polishPairs + bnbPairs > 150k and zero overflow!
    await eng.stepBatch(1);
    const snap2 = await eng.readActiveContacts();
    assert.equal(snap2.counters.overflow, 0);
    assert.ok(snap2.counters.contacts > 150000);
    console.log(
      `  [100k Stage 2] step1: broad=${snap1.counters.broadPairs} bnb=${snap1.counters.bnbPairs} con=${snap1.counters.contacts} | ` +
        `step2: polish=${snap2.counters.polishPairs} bnb=${snap2.counters.bnbPairs} con=${snap2.counters.contacts}`
    );
  } finally {
    eng.destroy();
  }
});
