// Stage 3 Solver, Generality Falsification (Primitive vs Expr, Bystander Invariance) & GPU Buffer Overflow Replay Tests.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { quatToMat, matVec, matTVec } from '../src/core/math.js';

function quatRot(q, v) {
  const [qw, qx, qy, qz] = q;
  const tx = 2.0 * (qy * v[2] - qz * v[1]);
  const ty = 2.0 * (qz * v[0] - qx * v[2]);
  const tz = 2.0 * (qx * v[1] - qy * v[0]);
  return [
    v[0] + qw * tx + (qy * tz - qz * ty),
    v[1] + qw * ty + (qz * tx - qx * tz),
    v[2] + qw * tz + (qx * ty - qy * tx),
  ];
}

function bodyWorldCom(poses, body) {
  const base = body.gpuIndex * 16;
  const ox = poses[base + 0] + poses[base + 4];
  const oy = poses[base + 1] + poses[base + 5];
  const oz = poses[base + 2] + poses[base + 6];
  const q = [poses[base + 8], poses[base + 9], poses[base + 10], poses[base + 11]];
  const rc = quatRot(q, body.comRef);
  return [ox + rc[0], oy + rc[1], oz + rc[2]];
}

// For these planar elliptical centrelines, a link passes through a neighbour's disk once.
// Intersect b(t) = centre + u*cos(t) + v*sin(t) with a's local z=0 plane.
function linkingNumber(a, b) {
  const c = matTVec(a.rotation, b.center.map((x, i) => x - a.center[i]));
  const u = matTVec(a.rotation, b.u), v = matTVec(a.rotation, b.v);
  const amplitude = Math.hypot(u[2], v[2]);
  if (Math.abs(c[2]) >= amplitude) return 0;
  const phase = Math.atan2(v[2], u[2]), offset = Math.acos(-c[2] / amplitude);
  const inDisk = (t) => {
    const x = c[0] + u[0] * Math.cos(t) + v[0] * Math.sin(t);
    const y = c[1] + u[1] * Math.cos(t) + v[1] * Math.sin(t);
    return (x / a.rx) ** 2 + (y / a.ry) ** 2 < 1;
  };
  return Number(inDisk(phase - offset)) - Number(inDisk(phase + offset));
}

async function checkSwingingChain(device, options, kick = 1) {
  const raw = JSON.parse(fs.readFileSync('examples/linked_rings_chain.json', 'utf8'));
  raw.forces[0].force = raw.forces[0].force.map(x => x * kick);
  const scene = new ScenarioData(raw);
  const bodies = raw.bodies.map(({ name }) => scene.byName.get(name));
  const radii = raw.bodies.map(({ shape }) => raw.shapes[shape].R ?? raw.shapes[shape].vars.major);
  const engine = await GpuSdfEngine.create(device, scene, { ...options, batchOutputFrames: true });
  const initial = new Map();
  let frame = 0;
  function check(poses) {
    const rings = bodies.map((body, j) => {
      const i = 16 * body.gpuIndex;
      const center = [0, 1, 2].map((k) => poses[i + k] + poses[i + 4 + k]);
      const rotation = quatToMat(poses.subarray(i + 8, i + 12));
      const scale = body.map.diag(poses.subarray(i + 12, i + 16));
      const radius = radii[j];
      const rx = radius * scale[0], ry = radius * scale[1];
      return { center, rotation, rx, ry, minScale: Math.min(...scale),
        u: matVec(rotation, [rx, 0, 0]), v: matVec(rotation, [0, ry, 0]) };
    });
    // Linked centrelines alone can miss a ring buried in the next one.
    // At each sample of the stretched centreline, its tube contains
    // a ball scaled by the smallest principal stretch. The neighbours
    // have circular cross sections and no shape coordinates.
    const link = rings[2];
    for (const j of [1, 3]) {
      const other = rings[j];
      const d = matTVec(other.rotation, link.center.map((x, k) => x - other.center[k]));
      const u = matTVec(other.rotation, link.u), v = matTVec(other.rotation, link.v);
      let clearance = Infinity;
      for (let a = 0; a < 128; a++) {
        const angle = a * Math.PI / 64;
        const c = Math.cos(angle), s = Math.sin(angle);
        const [x, y, z] = d.map((x, k) => x + c * u[k] + s * v[k]);
        clearance = Math.min(clearance, Math.hypot(Math.hypot(x, y) - other.rx, z) - raw.shapes.ring.r * (1 + link.minScale));
      }
      assert.ok(clearance >= -0.0006, `frame ${frame}, ${bodies[j].name} clearance ${clearance}`);
    }
    for (let i = 0; i < rings.length; ++i) {
      for (let j = i + 1; j < rings.length; ++j) {
        const pair = `${bodies[i].name} and ${bodies[j].name}`;
        const link = linkingNumber(rings[i], rings[j]);
        if (frame === 0) {
          assert.equal(Math.abs(link), Number(j === i + 1), pair);
          initial.set(pair, link);
        } else {
          assert.equal(link, initial.get(pair), `frame ${frame}: ${pair}`);
        }
      }
    }
    ++frame;
  }
  try {
    check((await engine.readState()).poses);
    while (frame < scene.nFrames) {
      const count = Math.min(engine.framesPerRead, scene.nFrames - frame);
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, check);
    }
  } finally {
    engine.destroy();
  }
}

test('swinging chain retains exactly its six interlocks at every output frame', async () => {
  const { device } = await initWebGPU();
  await checkSwingingChain(device, {});
  await checkSwingingChain(device, {}, 0.99);
  await checkSwingingChain(device, { fuseMax: 0, smallBook: false });
});

test('deformable stack supports a centered or slightly off-center load through settling', async () => {
  const { device } = await initWebGPU();
  const raw = JSON.parse(fs.readFileSync('scenarios/07_squishy_toy_stack.json', 'utf8'));
  const load = raw.bodies.find((body) => body.name === 'anvil');
  const x0 = load.pos[0];
  for (const offset of [0, -0.00025, 0.00025, -0.0005, 0.000875]) {
    load.pos[0] = x0 + offset;
    const scene = new ScenarioData(raw);
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses, vels } = await engine.readState();
      const k = scene.byName.get('anvil').gpuIndex * 16;
      const height = poses[k + 2] + poses[k + 6];
      assert.ok(height > 0.25, `load offset ${offset} m, anvil fell to ${height} m`);
      for (const { terms, bias } of scene.coordCouplings) {
        const gap = terms.reduce((v, t) => v + t.weight * poses[16*t.bodyGpuIdx + 12 + t.coord], bias);
        assert.ok(gap >= -1e-6, `load offset ${offset} m, linkage gap ${gap} m`);
      }
      let sum = 0;
      const names = ['toy_0', 'toy_1', 'toy_2', 'anvil'];
      for (const name of names) {
        const i = scene.byName.get(name).gpuIndex * 12;
        sum += vels[i] ** 2 + vels[i + 1] ** 2 + vels[i + 2] ** 2;
      }
      const rms = Math.sqrt(sum / names.length);
      assert.ok(rms < 0.015, `load offset ${offset} m, final RMS speed ${rms} m/s`);
    } finally {
      engine.destroy();
    }
  }
});

test('interleaved forces follow their Morton-sorted bodies and time windows', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 120;
  const a = 'b000016', b = 'b000001';
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'forces', dt, duration: 2 * dt, output_hz: 120, gravity: [0, 0, 0],
    bodies: [{ generator: 'grid_3d', name_prefix: 'b', count: [16, 16, 1], origin: [0, 0, 0],
      spacing: [1, 1, 1], shape: { type: 'box', half: [0.1, 0.1, 0.1] }, mass: 1 }],
    forces: [
      { body: a, force: [1, 0, 0], point: [0, 0.05, 0], t1: dt },
      { body: b, force: [0, -2, 0] },
      { body: a, force: [3, 0, 0], t0: dt },
    ],
  });
  assert.notEqual(scene.byName.get(a).scenarioIndex, scene.byName.get(a).gpuIndex);
  const engine = new GpuSdfEngine(device, scene);
  try {
    for (let step = 1; step <= 2; step++) {
      await engine.stepBatch(1);
      const { vels } = await engine.readState();
      const av = scene.byName.get(a).gpuIndex * 12, bv = scene.byName.get(b).gpuIndex * 12;
      assert.ok(Math.abs(vels[av] - (step === 1 ? dt : 4 * dt)) < 1e-4);
      assert.ok(Math.abs(vels[bv + 1] + 2 * step * dt) < 1e-4);
      assert.ok(vels[av + 6] < 0);
      assert.ok(Math.abs(vels[bv + 6]) < 1e-6);
      assert.deepEqual(Array.from(vels.subarray(0, 3)), [0, 0, 0]);
    }
  } finally {
    engine.destroy();
  }
});

test('batched output captures every frame in order, including after a staging slot is reused', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'frames', dt: 1 / 120, duration: 0.2, output_hz: 60, gravity: [0, 0, 0],
    bodies: [{ name: 'ball', shape: { type: 'sphere', r: 0.1 }, vel: [1, 0, 0] }],
  });
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    const initial = await engine.readState();
    let frame = 0;
    for (const count of [engine.framesPerRead, 2]) {
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, (poses, vels) => {
        frame++;
        assert.ok(Math.abs(poses[0] + poses[4] - frame / scene.outputHz) < 1e-5);
        assert.ok(Math.abs(vels[0] - 1) < 1e-5);
      });
    }
    assert.equal(initial.poses[0] + initial.poses[4], 0);
  } finally {
    engine.destroy();
  }
});

test('Stage 3: Primitive vs analytic expr SDF equivalence falsification', async () => {
  const gpu = await initWebGPU();

  const makeScene = (useExpr) => ({
    format: 'sdp-scenario-2',
    id: useExpr ? 'falsify_expr_shapes' : 'falsify_prim_shapes',
    title: 'Primitive vs Expr SDF Equivalence',
    dt: 1.0 / 240.0,
    duration: 0.5,
    output_hz: 60,
    gravity: [0.0, 0.0, -9.81],
    bodies: [
      {
        name: 'floor',
        motion: 'static',
        shape: useExpr
          ? {
              type: 'expr',
              bounds: [0.42, 0.42, 0.05],
              lipschitz: 1.0,
              expr: 'let qx = abs(x) - 0.396; let qy = abs(y) - 0.396; let qz = abs(z) - 0.026; let ox = max(qx, 0.0); let oy = max(qy, 0.0); let oz = max(qz, 0.0); return hypot(hypot(ox, oy), oz) + min(max(qx, max(qy, qz)), 0.0) - 0.004;',
            }
          : { type: 'box', half: [0.4, 0.4, 0.03], round: 0.004 },
        pos: [0.0, 0.0, -0.03],
        mu: 0.5,
      },
      {
        name: 'ball',
        motion: 'dynamic',
        shape: useExpr
          ? {
              type: 'expr',
              bounds: [0.055, 0.055, 0.055],
              lipschitz: 1.0,
              expr: 'return hypot(hypot(x, y), z) - 0.045;',
            }
          : { type: 'sphere', r: 0.045 },
        pos: [-0.09, 0.0, 0.065],
        density: 1100.0,
        mu: 0.4,
      },
      {
        name: 'block',
        motion: 'dynamic',
        shape: useExpr
          ? {
              type: 'expr',
              bounds: [0.055, 0.055, 0.055],
              lipschitz: 1.0,
              expr: 'let qx = abs(x) - 0.034; let qy = abs(y) - 0.034; let qz = abs(z) - 0.034; let ox = max(qx, 0.0); let oy = max(qy, 0.0); let oz = max(qz, 0.0); return hypot(hypot(ox, oy), oz) + min(max(qx, max(qy, qz)), 0.0) - 0.006;',
            }
          : { type: 'box', half: [0.04, 0.04, 0.04], round: 0.006 },
        pos: [0.09, 0.0, 0.06],
        density: 1100.0,
        mu: 0.5,
      },
      {
        name: 'ring',
        motion: 'dynamic',
        shape: useExpr
          ? {
              type: 'expr',
              bounds: [0.085, 0.085, 0.03],
              lipschitz: 1.0,
              expr: 'return hypot(hypot(x, y) - 0.055, z) - 0.018;',
            }
          : { type: 'torus', R: 0.055, r: 0.018 },
        pos: [0.0, 0.11, 0.038],
        density: 1200.0,
        mu: 0.45,
      },
    ],
  });

  const scnPrim = new ScenarioData(makeScene(false));
  const scnExpr = new ScenarioData(makeScene(true));
  const engPrim = new GpuSdfEngine(gpu.device, scnPrim, { enableSleeping: false });
  const engExpr = new GpuSdfEngine(gpu.device, scnExpr, { enableSleeping: false });

  try {
    await engPrim.stepBatch(120);
    await engExpr.stepBatch(120);
    const stPrim = await engPrim.readState();
    const stExpr = await engExpr.readState();

    for (const name of ['ball', 'block', 'ring']) {
      const cP = bodyWorldCom(stPrim.poses, scnPrim.byName.get(name));
      const cE = bodyWorldCom(stExpr.poses, scnExpr.byName.get(name));
      const diff = Math.hypot(cP[0] - cE[0], cP[1] - cE[1], cP[2] - cE[2]);
      assert.ok(
        diff < 2.0e-3,
        `Primitive vs expr trajectory mismatch on ${name}: diff=${diff.toExponential(3)} m (prim=${cP}, expr=${cE})`
      );
      assert.ok(cE[2] > 0.015, `${name} must remain supported above floor (z=${cE[2]})`);
    }
  } finally {
    engPrim.destroy();
    engExpr.destroy();
  }
});

test('Stage 3: Static bystander invariance on 01_crossed_lenses', async () => {
  const gpu = await initWebGPU();
  const scnBase = new ScenarioData(
    JSON.parse(fs.readFileSync('scenarios/01_crossed_lenses.json', 'utf8')),
    'scenarios/01_crossed_lenses.json'
  );
  const rawBystander = JSON.parse(fs.readFileSync('scenarios/01_crossed_lenses.json', 'utf8'));
  for (let i = 0; i < 60; i++) {
    rawBystander.bodies.push({
      name: `inert_bystander_${i}`,
      motion: 'static',
      shape: { type: 'sphere', r: 0.02 },
      pos: [40.0 + i * 0.25, 40.0, 0.0],
      mu: 0.5,
    });
  }
  const scnBystander = new ScenarioData(rawBystander);

  const engBase = new GpuSdfEngine(gpu.device, scnBase, { enableSleeping: false });
  const engBys = new GpuSdfEngine(gpu.device, scnBystander, { enableSleeping: false });
  try {
    await engBase.stepBatch(60);
    await engBys.stepBatch(60);
    const stBase = await engBase.readState();
    const stBys = await engBys.readState();

    for (const bBase of scnBase.bodies) {
      if (bBase.motion !== 'dynamic') continue;
      const c1 = bodyWorldCom(stBase.poses, bBase);
      const c2 = bodyWorldCom(stBys.poses, scnBystander.byName.get(bBase.name));
      const err = Math.hypot(c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2]);
      assert.ok(err < 1e-4, `Bystander invariance violated on ${bBase.name}: err=${err}`);
    }
  } finally {
    engBase.destroy();
    engBys.destroy();
  }
});

test('Stage 3: V1 GPU pair/contact queue overflow growth and step-0 replay', async () => {
  const gpu = await initWebGPU();
  // pairs overflow on the first step (49 broad pairs in 4 slots): the step is replayed with a bigger pair buffer
  const scn = new ScenarioData(
    JSON.parse(fs.readFileSync('scenarios/02_bowl_and_jacks.json', 'utf8')),
    'scenarios/02_bowl_and_jacks.json'
  );
  const eng = new GpuSdfEngine(gpu.device, scn, {
    enableSleeping: false,
    initialMaxPairs: 4,
    initialMaxContacts: 8,
  });
  try {
    assert.equal(eng.maxPairs, 4);
    assert.equal(eng.maxContacts, 8);
    await eng.stepBatch(12);
    assert.ok(eng.overflowReplays >= 1, `Expected >= 1 overflow replay, got ${eng.overflowReplays}`);
    assert.ok(eng.maxPairs > 4, `Expected maxPairs to grow > 4, got ${eng.maxPairs}`);
    const snap = await eng.readActiveContacts();
    assert.equal(snap.counters.overflow, 0, 'Final replayed step must have 0 overflow');
  } finally {
    eng.destroy();
  }
  // pairs and contacts both overflow on the first step (10: 3 pairs, 24 contacts in 2 and 4 slots): both grow, and the
  // replayed run stays with one that started with room to spare. Not bit-identical: the replay restores poses and
  // velocities only (solver warm-start state is not rewound), ~1e-7 m after one step on this and the earlier engine.
  const path10 = 'scenarios/10_chains_squash_and_scale.json';
  const run = async (opts) => {
    const e = new GpuSdfEngine(gpu.device, new ScenarioData(JSON.parse(fs.readFileSync(path10, 'utf8')), path10), { enableSleeping: false, ...opts });
    try {
      await e.stepBatch(12);
      const { poses } = await e.readState();
      const c = await e.readActiveContacts();
      return { poses: Array.from(poses), maxPairs: e.maxPairs, maxContacts: e.maxContacts, replays: e.overflowReplays, overflow: c.counters.overflow };
    } finally {
      e.destroy();
    }
  };
  const small = await run({ initialMaxPairs: 2, initialMaxContacts: 4 });
  const roomy = await run({});
  assert.ok(small.replays >= 1, `Expected a step-0 replay, got ${small.replays}`);
  assert.ok(small.maxPairs > 2 && small.maxContacts > 4, `both grow (pairs ${small.maxPairs}, contacts ${small.maxContacts})`);
  assert.equal(small.overflow, 0, 'no overflow after growing');
  const dmax = small.poses.reduce((m, v, i) => Math.max(m, Math.abs(v - roomy.poses[i])), 0);
  assert.ok(dmax < 1e-3, `the replayed run stays within 1 mm of the run that never overflowed (${dmax})`);
});

test('Stage 3: Free-space momentum conservation & articulated Featherstone hinge tightness', async () => {
  const gpu = await initWebGPU();

  // 1. Free-space overlap pair momentum conservation (09_conservation_oracles)
  const scn9 = new ScenarioData(
    JSON.parse(fs.readFileSync('scenarios/09_conservation_oracles.json', 'utf8')),
    'scenarios/09_conservation_oracles.json'
  );
  const eng9 = new GpuSdfEngine(gpu.device, scn9, { enableSleeping: false });
  try {
    const bA = scn9.byName.get('overlap_a');
    const bB = scn9.byName.get('overlap_b');
    const p0x = bA.mass * bA.vel0[0] + bB.mass * bB.vel0[0];
    const p0y = bA.mass * bA.vel0[1] + bB.mass * bB.vel0[1];
    const p0z = bA.mass * bA.vel0[2] + bB.mass * bB.vel0[2];
    await eng9.stepBatch(60);
    const { vels } = await eng9.readState();
    const px = bA.mass * vels[bA.gpuIndex * 12 + 0] + bB.mass * vels[bB.gpuIndex * 12 + 0];
    const py = bA.mass * vels[bA.gpuIndex * 12 + 1] + bB.mass * vels[bB.gpuIndex * 12 + 1];
    const pz = bA.mass * vels[bA.gpuIndex * 12 + 2] + bB.mass * vels[bB.gpuIndex * 12 + 2];
    const dpNorm = Math.hypot(px - p0x, py - p0y, pz - p0z);
    assert.ok(dpNorm < 1e-4, `Expected linear momentum conservation on free-space overlap pair, got |dP|=${dpNorm}`);
  } finally {
    eng9.destroy();
  }

  // 2. Articulated hinge anchor tightness on 05_mechanical_clock
  const scn5 = new ScenarioData(
    JSON.parse(fs.readFileSync('scenarios/05_mechanical_clock.json', 'utf8')),
    'scenarios/05_mechanical_clock.json'
  );
  const eng5 = new GpuSdfEngine(gpu.device, scn5, { enableSleeping: false });
  try {
    await eng5.stepBatch(60);
    const { poses } = await eng5.readState();
    for (const j of scn5.joints) {
      if (j.aGpuIdx >= 0) continue; // world-pinned hinges
      const baseB = j.bGpuIdx * 16;
      const ox = poses[baseB + 0] + poses[baseB + 4];
      const oy = poses[baseB + 1] + poses[baseB + 5];
      const oz = poses[baseB + 2] + poses[baseB + 6];
      const qB = [poses[baseB + 8], poses[baseB + 9], poses[baseB + 10], poses[baseB + 11]];
      const rB = quatRot(qB, j.pb);
      const wxB = [ox + rB[0], oy + rB[1], oz + rB[2]];
      const err = Math.hypot(wxB[0] - j.pa[0], wxB[1] - j.pa[1], wxB[2] - j.pa[2]);
      assert.ok(err < 3e-4, `Expected hinge anchor error < 0.3 mm on gpuIdx=${j.bGpuIdx}, got ${err}`);
    }
  } finally {
    eng5.destroy();
  }
});

test('Stage 3: interlocked gyroid pair keeps zero momentum through the impact (free-island projection)', async () => {
  // teal and amber start with equal and opposite momentum and their walls meet at step 187. Without the free-island
  // momentum projection the stiff rows split the correction by colour order and the pair gained 4.5e-5 kg m/s per axis.
  const gpu = await initWebGPU();
  const file = 'examples/gyroid_interlock_pair.json';
  const scn = new ScenarioData(JSON.parse(fs.readFileSync(file, 'utf8')), file);
  const eng = new GpuSdfEngine(gpu.device, scn, { enableSleeping: false });
  try {
    await eng.stepBatch(240);
    const { poses, vels } = await eng.readState();
    const P = [0, 0, 0];
    for (const b of scn.bodies) {
      const o = b.gpuIndex * 12;
      const q = [poses[b.gpuIndex * 16 + 8], poses[b.gpuIndex * 16 + 9], poses[b.gpuIndex * 16 + 10], poses[b.gpuIndex * 16 + 11]];
      const rc = quatRot(q, b.comRef);
      const w = [vels[o + 4], vels[o + 5], vels[o + 6]];
      const vc = [vels[o] + w[1] * rc[2] - w[2] * rc[1], vels[o + 1] + w[2] * rc[0] - w[0] * rc[2], vels[o + 2] + w[0] * rc[1] - w[1] * rc[0]];
      for (let k = 0; k < 3; k++) P[k] += b.mass * vc[k];
    }
    const p = Math.hypot(...P);
    assert.ok(p < 2e-6, `pair momentum after the impact ${p} kg m/s (bodies carry 4.2e-4 each)`);
  } finally {
    eng.destroy();
  }
});

test('Stage 3: stopping repeated solver sweeps early leaves the trajectory bit for bit unchanged', async () => {
  // The fused solver goes straight to the last sweep of its polish / post loop once the poses repeat (cycleStop;
  // period up to 8 sweeps). The gyroid pair's polish sweeps (period 1 and 2), scenario 09's (period 2, 4, 6, 8) and
  // the heavy-tip chain's post sweeps (period 1) repeat on most steps. Comparing on every step (cycHold) and with
  // the default pacing must both give the poses and velocities of the full sweep count.
  const gpu = await initWebGPU();
  const bits = (a) => new Uint32Array(a.buffer, a.byteOffset, a.length);
  for (const [file, steps, loop] of [['examples/gyroid_interlock_pair.json', 240, 0], ['scenarios/09_conservation_oracles.json', 480, 0],
    ['examples/heavy_tip_torus_chain.json', 240, 1]]) {
    const run = async (options) => {
      const scn = new ScenarioData(JSON.parse(fs.readFileSync(file, 'utf8')), file);
      const eng = new GpuSdfEngine(gpu.device, scn, { enableSleeping: false, ...options });
      try {
        await eng.stepBatch(steps);
        const { poses, vels } = await eng.readState();
        // steps since the loop last stopped early (the solver's pacing counter)
        const rb = gpu.device.createBuffer({ size: 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = gpu.device.createCommandEncoder();
        enc.copyBufferToBuffer(eng.bufSolverWs, eng.cycStateU32 * 4, rb, 0, 8);
        gpu.device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const age = new Uint32Array(rb.getMappedRange().slice(0))[loop];
        rb.unmap();
        rb.destroy();
        return { poses: Uint32Array.from(bits(poses)), vels: Uint32Array.from(bits(vels)), age };
      } finally {
        eng.destroy();
      }
    };
    const full = await run({ cycleStop: false });
    const every = await run({ cycHold: 0x7fffffff });
    const paced = await run({});
    assert.deepEqual(every.poses, full.poses, `${file}: poses differ when comparing every step`);
    assert.deepEqual(every.vels, full.vels, `${file}: velocities differ when comparing every step`);
    assert.deepEqual(paced.poses, full.poses, `${file}: poses differ with the default pacing`);
    assert.deepEqual(paced.vels, full.vels, `${file}: velocities differ with the default pacing`);
    assert.ok(every.age < 16, `${file}: loop ${loop} never stopped early in the last 16 steps (age ${every.age}); the test no longer exercises the stop`);
  }
});

test('Stage 3: the single-workgroup bookkeeping kernels of small scenes leave the trajectory bit for bit unchanged', async () => {
  // Scenes of at most 512 bodies run the adjacency counts with the scan, the colour rounds with the bucket counts, the
  // island kernels and the energy cap as up to four single-workgroup kernels (smallBook) in place of 23 to 39
  // dispatches. The poses and velocities must equal those of the separate dispatches: two lenses on creases, a hanging
  // chain (islands, post sweeps), the jointed car (joint rows in the adjacency and the islands), 128 gyroids in zero
  // gravity (free islands: momentum projection and energy cap; the island kernel's body limit), 257 bodies (two
  // bodies per thread; above the island kernel's limit) and 400 cubes on the floor (above the colouring kernel's
  // limit; 400 cubes in two-high stacks do not repeat run to run even with the separate dispatches, so they cannot
  // be compared bit for bit).
  const gpu = await initWebGPU();
  const bits = (a) => new Uint32Array(a.buffer, a.byteOffset, a.length);
  const cubes = {
    format: 'sdp-scenario-2', id: 'cubes_on_floor_400', dt: 1 / 480, duration: 1, output_hz: 60, gravity: [0, 0, -9.81],
    shapes: { cube: { type: 'box', half: [0.025, 0.025, 0.025], round: 0.0005 } },
    bodies: [
      { name: 'ground', motion: 'static', shape: { type: 'box', half: [5, 5, 0.025] }, pos: [0, 0, 0], mu: 0.5 },
      { generator: 'grid_3d', name_prefix: 'cube_', motion: 'dynamic', shape: 'cube', count: [20, 20, 1], origin: [-0.8, -0.8, 0.05],
        spacing: [0.08, 0.08, 0.05], quat: [1, 0, 0, 0], density: 1000, mu: 0.5 },
    ],
    checks: [],
  };
  for (const [scene, steps, expect] of [['scenarios/01_crossed_lenses.json', 240, {}], ['examples/heavy_tip_torus_chain.json', 240, {}],
    ['scenarios/06_all_terrain_car.json', 240, {}], ['examples/gyroid_interlock_array_64.json', 120, {}],
    ['examples/marble_conveyor.json', 120, { island: false }], [cubes, 60, { colour: false, island: false }]]) {
    const file = typeof scene === 'string' ? scene : scene.id;
    const run = async (options) => {
      const scn = new ScenarioData(typeof scene === 'string' ? JSON.parse(fs.readFileSync(scene, 'utf8')) : structuredClone(scene), file);
      const eng = new GpuSdfEngine(gpu.device, scn, { enableSleeping: false, ...options });
      try {
        await eng.stepBatch(steps);
        const { poses, vels } = await eng.readState();
        return { poses: Uint32Array.from(bits(poses)), vels: Uint32Array.from(bits(vels)), small: eng.smallBook, colour: eng.smallColour,
          island: eng.smallIsland };
      } finally {
        eng.destroy();
      }
    };
    const separate = await run({ smallBook: false });
    const fused = await run({});
    assert.ok(fused.small && !separate.small, `${file}: the scene no longer takes the single-workgroup kernels`);
    assert.equal(fused.colour, expect.colour ?? true, `${file}: the colouring kernel's body limit moved; the test no longer covers both sides of it`);
    assert.equal(fused.island, expect.island ?? true, `${file}: the island kernel's body limit moved; the test no longer covers both sides of it`);
    assert.deepEqual(fused.poses, separate.poses, `${file}: poses differ with the single-workgroup bookkeeping kernels`);
    assert.deepEqual(fused.vels, separate.vels, `${file}: velocities differ with the single-workgroup bookkeeping kernels`);
  }
});
