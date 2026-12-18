import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { matVec, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

test('Normal velocity transfers from a moving field, a driven map or a translating support', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240;
  const rate = 0.12;
  const board = { type: 'box', half: [0.14, 0.16, 0.02] };
  const coords = [{ role: 'driven', program: { v: rate } }];
  const supports = {
    transform: {
      shape: { type: 'transform', coord_offset: [[0, 0, 0, 1]], child: board },
      modes: [{ type: 'linear', terms: [] }], coords,
    },
    field: {
      shape: { type: 'expr', bounds: [0.14, 0.16, 0.1], lipschitz: 1,
        expr: 'return max(max(abs(x)-0.14,abs(y)-0.16),abs(z-0.12*t)-0.02)' },
    },
    map: { modes: [{ type: 'linear', terms: [{ c: [0, 0, 1] }] }], coords },
    translation: { motion: 'kinematic', kinematic: { vel: [0, 0, rate] } },
    // The pad advances 0.5 mm in a step, well below one world-space
    // f32 unit at this height. Its travel still reaches the ball.
    remote: { origin: 100000, motion: 'kinematic', kinematic: { vel: [0, 0, rate] } },
  };
  for (const [id, { origin = 0, ...support }] of Object.entries(supports)) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id, dt, duration: 0.2, output_hz: 240, gravity: [0, 0, -9.81],
      bodies: [
        { name: 'pad', motion: 'static', shape: board, pos: [0, 0, origin - 0.02], mu: 0.3, ...support },
        { name: 'ball', motion: 'dynamic', shape: { type: 'sphere', r: 0.02 }, mass: 1, mu: 0.3, pos: [0, 0, origin + 0.02] },
      ],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      const i = scene.byName.get('ball').gpuIndex;
      for (const steps of [1, 48]) {
        await engine.stepBatch(steps - engine.stepIndex);
        const { poses, vels } = await engine.readState();
        const height = poses[16 * i + 2] + poses[16 * i + 6] - origin;
        // A post-projection can follow the pad even if the dynamic
        // solve lost the entire contact impulse. Check both quantities.
        assert.ok(Math.abs(height - 0.02 - steps * dt * rate) < 5e-6, id + ' height');
        assert.ok(Math.abs(vels[12 * i + 2] - rate) < 0.001, id + ' vertical speed');
        assert.ok(Math.hypot(...vels.slice(12 * i + 4, 12 * i + 7)) < 0.03, id + ' spin');
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A stationary point contact balances gravity beside a driven surface', async () => {
  const { device } = await initWebGPU();
  const ball = { motion: 'dynamic', shape: { type: 'sphere', r: 0.05 }, mass: 1, mu: 0.5 };
  const pad = { motion: 'static', shape: { type: 'box', half: [1, 1, 0.05] }, mu: 0.5 };
  // Interleave supports and dynamic bodies. Include a contact at the
  // last GPU index and swap which side owns the first witness.
  for (const reversed of [false, true]) {
    const bodies = [
      { name: 'rider', ...ball, pos: [0, 0, 0.1] },
      { name: 'moving', ...pad, pos: [0, 0, 0], motion: 'kinematic', kinematic: { vel: [0, 0, 0.12] } },
      { name: 'rest', ...ball, pos: [50.25, 50, 50.1] },
      { name: 'floor', ...pad, pos: [50, 50, 50] },
      { name: 'lifting', ...ball, pos: [50, 50, 50.1], vel: [0, 0, 1] },
      { name: 'end', ...ball, pos: [49.75, 50.5, 50.1] },
    ];
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'mixed_supports', dt: 1 / 240, output_hz: 60, duration: 0.2,
      gravity: [0, 0, -9.81], bodies: reversed ? bodies.reverse() : bodies,
    });
    const engine = await GpuSdfEngine.create(device, scene, { enableSleeping: false });
    const id = name => scene.byName.get(name).gpuIndex;
    try {
      for (let t = 1; t < scene.nFrames; t++) {
        await engine.stepBatch(scene.stepsPerFrame);
        const { poses, vels } = await engine.readState();
        for (const name of ['rest', 'end']) {
          const k = 12 * id(name);
          assert.ok(Math.hypot(...vels.subarray(k, k + 3)) < 1e-6, name + ' speed');
          assert.ok(Math.hypot(...vels.subarray(k + 4, k + 7)) < 1e-5, name + ' spin');
        }
        const j = 16 * id('rider');
        assert.ok(Math.abs(poses[j + 2] + poses[j + 6] - (0.1 + 0.12 * t / 60)) < 0.001);
        if (t === 1) assert.ok(vels[12 * id('lifting') + 2] > 0.8);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A sliding first impact on a rising pad stays inside the friction disk', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240, mu = 0.3;
  for (const gap of [0, 0.0005, 0.002]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'glancing', dt, output_hz: 240, duration: dt, gravity: [0, 0, -9.81],
      bodies: [
        { name: 'pad', motion: 'kinematic', kinematic: { vel: [0, 0, 0.1] }, pos: [0, 0, -0.015],
          shape: { type: 'box', half: [0.25, 0.25, 0.015] }, mu },
        { name: 'ball', mass: 1, pos: [0, 0, 0.025 + gap], vel: [2, 0, -1],
          shape: { type: 'sphere', r: 0.025 }, mu },
      ],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(1);
      const { vels } = await engine.readState();
      const [vx, vy, vz] = vels.subarray(12 * scene.byName.get('ball').gpuIndex);
      const normal = vz + 1 + 9.81 * dt;
      assert.ok(normal > 0.5, 'the pad arrests the incoming motion');
      assert.ok(Math.abs(vy) < 0.001, 'no transverse kick');
      assert.ok(vx < 1.9 && Math.hypot(2 - vx, vy) <= 1.01 * mu * normal, 'sliding impulse');
    } finally {
      engine.destroy();
    }
  }
});

test('A moving surface supports closely spaced feet under a wide load', async () => {
  const { device } = await initWebGPU();
  const dt = 1 / 240;
  // Adjacent feet fit inside a single merge radius based on
  // the load's extent. Replacing the feet by one contact induces spin.
  for (const [count, rate] of [[3, -0.05], [4, 0.07]]) {
    const half = count === 3 ? 0.11 : 0.09;
    const feet = Array.from({ length: count }, (_, j) => {
      const angle = j * 2 * Math.PI / count;
      return { shape: { type: 'sphere', r: 0.007 }, offset: [0.005 * Math.cos(angle), 0.005 * Math.sin(angle), 0] };
    });
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'platform', dt, duration: 0.5, output_hz: 60, gravity: [0, 0, -9.81],
      bodies: [
        {
          name: 'pad', motion: 'static', pos: [0, 0, -0.02], mu: 0.55,
          shape: {
            type: 'transform', coord_offset: [[0, 0, 0, 1]],
            child: { type: 'box', half: [0.2, 0.2, 0.02] },
          },
          modes: [{ type: 'linear', terms: [] }], coords: [{ role: 'driven', program: { v: rate } }],
        },
        {
          name: 'load', motion: 'dynamic', mass: 0.2, mu: 0.6, pos: [0, 0, 0.008], vel: [0, 0, rate],
          shape: { type: 'union', children: [
            { shape: { type: 'box', half: [half, half, 0.007] }, offset: [0, 0, 0.014] }, ...feet,
          ] },
        },
      ],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      const i = scene.byName.get('load').gpuIndex;
      for (const step of [48, 72, 96, 120]) {
        await engine.stepBatch(step - engine.stepIndex);
        const { poses, vels } = await engine.readState();
        const height = poses[16 * i + 2] + poses[16 * i + 6];
        assert.ok(Math.abs(height - 0.007 - rate * step * dt) < 5e-6);
        assert.ok(Math.abs(vels[12 * i + 2] - rate) < 0.001);
        assert.ok(Math.hypot(...vels.slice(12 * i + 4, 12 * i + 7)) < 0.001);
      }
      const { contacts } = await engine.readActiveContacts();
      assert.equal(contacts.filter(c => c.lamN < 0).length, count);
    } finally {
      engine.destroy();
    }
  }
});

test('Moving pressure patches follow the bottom of a travelling material wave', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData(JSON.parse(readFileSync('examples/loco_wave_bars.json', 'utf8')));
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  // Probe both edges of the flat part of the underside. Each wave
  // crosses the old support points even if the body itself is at rest.
  const bars = scene.dynamicInScenarioOrder;
  const samples = [];
  for (let x = -114; x <= 114; x += 2) {
    for (const y of [-0.024, 0.024]) samples.push([x / 1000, y, -0.012]);
  }
  for (const b of bars) {
    for (const p of samples) assert.ok(Math.abs(b.shape.sdfPoint(...p)) < 1e-8);
  }
  let frames = 1;
  const travel = new Map();
  function record(poses) {
    for (const b of bars) {
      const i = b.gpuIndex * 16;
      const z = poses[i + 2] + poses[i + 6];
      const rotation = quatToMat(poses.subarray(i + 8, i + 12));
      const s = poses.subarray(i + 12, i + 16);
      let lowest = Infinity;
      for (const p of samples) lowest = Math.min(lowest, z + matVec(rotation, b.map.phiPoint(p, s))[2]);
      assert.ok(lowest >= -0.0002, `${b.name} at frame ${frames} reached ${lowest} m`);
      travel.set(b.name, poses[i] + poses[i + 4] - b.pos0[0]);
    }
    frames++;
  }
  try {
    while (frames < scene.nFrames) {
      const count = Math.min(engine.framesPerRead, scene.nFrames - frames);
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, record);
    }
    assert.ok(travel.get('bar_forward') > 0.28);
    assert.ok(travel.get('bar_backward') < -0.28);
    assert.ok(Math.abs(travel.get('bar_frictionless')) < 0.001);
  } finally {
    engine.destroy();
  }
});

test('Prescribed material motion stays upright through simultaneous wall and floor contact', async () => {
  // Replay the approach to the wall at 9.85 s in the crowd. Each copy
  // starts 10 microns farther along x, enough to change the contact order.
  const raw = JSON.parse(readFileSync('examples/loco_crowd.json', 'utf8'));
  const body = name => raw.bodies.find(b => b.name === name);
  const jumper = {
    ...body('hopper_3'),
    pos: [-0.1329015791, -0.1706112921, 0.0618959740],
    quat: [-0.4385624826, -0.0174224209, -0.0117928861, 0.8984544277],
    vel: [-0.0617284030, -0.0746771693, 0.1568024457],
    omega: [0.6908339262, -0.3532432914, 2.5914747715],
  };
  for (const c of jumper.coords) {
    const p = c.program;
    p.phase = (p.phase + 9.85 * p.omega) % (2 * Math.PI);
    c.s0 = p.amp * Math.sin(p.phase);
    c.sdot0 = p.amp * p.omega * Math.cos(p.phase);
  }
  const bodies = [];
  for (let i = 0; i < 12; i++) {
    const dx = 4 * (i % 4), dy = 4 * Math.floor(i / 4);
    for (const b of [body('ground'), body('corral'), jumper]) {
      const [x, y, z] = b.pos;
      const offset = b === jumper ? (i - 6) * 1e-5 : 0;
      bodies.push({ ...b, name: b.name + '_' + i, pos: [x + dx + offset, y + dy, z] });
    }
  }
  const scene = new ScenarioData({
    ...raw, id: 'wall_impact', shapes: { hopper: raw.shapes.hopper }, bodies, checks: [],
    duration: 0.4, output_hz: 120,
  });
  const { device } = await initWebGPU();
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    let frame = 1, peak = 0;
    while (frame < scene.nFrames) {
      const count = Math.min(engine.framesPerRead, scene.nFrames - frame);
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, poses => {
        for (const b of scene.dynamicInScenarioOrder) {
          const p = 16 * b.gpuIndex;
          const [w, x, y, z] = poses.subarray(p + 8, p + 12);
          const tilt = 2 * Math.atan2(Math.hypot(x, y), Math.hypot(w, z));
          peak = Math.max(peak, tilt);
        }
        frame++;
      });
    }
    assert.equal(frame, scene.nFrames);
    assert.ok(peak < 0.4, `peak tilt ${peak} radians`);
  } finally {
    engine.destroy();
  }
});
