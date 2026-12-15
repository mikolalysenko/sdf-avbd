import assert from 'node:assert/strict';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

function columns(hz, angle, lift = false) {
  const c = Math.cos(angle), s = Math.sin(angle);
  const rotate = (x, y, z) => [x, c*y - s*z, s*y + c*z];
  const quat = [Math.cos(angle/2), Math.sin(angle/2), 0, 0];
  const raw = {
    format: 'sdp-scenario-2', id: 'elastic-columns', dt: 1/hz, duration: 3, output_hz: hz,
    gravity: rotate(0, 0, -9.81),
    shapes: { pad: { type: 'box', half: [0.026, 0.024, 0.02], round: 0.002 } },
    bodies: [
      { name: 'base', motion: 'static', shape: { type: 'box', half: [0.8, 0.8, 0.1] }, pos: rotate(0, 0, -0.1), quat },
      ...Array.from({ length: 32 }, (_, i) => ({
        name: 'pad' + i, motion: 'dynamic', shape: 'pad', mass: 0.085, mu: i % 4 === 0 ? 0 : 0.6,
        pos: rotate((i % 4 - 1.5) * 0.2, 0, 0.02 + Math.floor(i/4)*0.04), quat,
        vel: rotate(0, 0, lift && i === 31 ? 0.45 : 0),
        modes: [{ type: 'exp_diag', g: [-0.5, -0.5, 1] }],
        coords: [{ min: -0.35, max: 0.35, spring: { k: 0, d: i % 4 === 2 ? 0.05 : 0.8, rest: 0 } }],
        material: { E: i % 4 === 1 ? 1e8 : 45000, nu: 0.35 },
      })),
    ],
    checks: [],
  };
  return raw;
}

test('A centered elastic rebound stays centered as the contact patch widens', async () => {
  const { device } = await initWebGPU();
  // No angular or lateral momentum initially. A ring of off-center
  // speculative rows can spin the body even before those rows load.
  for (const hz of [240, 960]) {
    const samples = [3000, 6000, 12000].map((E, i) => ({
      name: 'drop' + i, motion: 'dynamic', density: 1000, mu: 0.3,
      shape: { type: 'sphere', r: 0.03 }, pos: [0.46 * (i - 1), 0.4 - 0.17 * i, 0.132],
      modes: [{ type: 'exp_diag', g: [-0.5, -0.5, 1] }], coords: [{ min: -1, max: 1 }],
      material: { E, nu: 0.3 },
    }));
    const scn = new ScenarioData({
      format: 'sdp-scenario-2', id: 'rebound', dt: 1/hz, duration: 0.5, output_hz: hz, gravity: [0, 0, -9.81],
      bodies: [
        { name: 'base', motion: 'static', shape: { type: 'box', half: [1, 1, 0.02] }, pos: [0, 0, -0.02], mu: 0.3 },
        ...samples,
      ],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scn, { batchOutputFrames: true });
    const idx = samples.map(b => scn.byName.get(b.name).gpuIndex);
    const low = samples.map(() => Infinity), apex = samples.map(() => -Infinity);
    let drift = 0, spin = 0, tick = 0;
    try {
      while (tick < scn.totalSteps) {
        const count = Math.min(scn.totalSteps - tick, engine.framesPerRead);
        await engine.stepBatch(count, 0);
        await engine.visitOutputFrames(0, count, (p, v) => {
          ++tick;
          for (const [i, j] of idx.entries()) {
            const a = 16*j, b = 12*j;
            const [x, y] = samples[i].pos;
            const z = p[a+2] + p[a+6];
            drift = Math.max(drift, Math.hypot(p[a] + p[a+4] - x, p[a+1] + p[a+5] - y));
            spin = Math.max(spin, Math.hypot(v[b+4], v[b+5], v[b+6]));
            low[i] = Math.min(low[i], z);
            if (tick > 0.2*hz) apex[i] = Math.max(apex[i], z);
          }
        });
      }
      assert.ok(drift < 0.0001, `${hz} Hz lateral drift ${drift} m`);
      assert.ok(spin < 0.1, `${hz} Hz spin ${spin} rad/s`);
      assert.ok(low.every(z => z > 0.009 && z < 0.03), `minimum heights ${low}`);
      assert.ok(apex.every(z => z > 0.045 && z < 0.132), `rebound heights ${apex}`);
    } finally {
      engine.destroy();
    }
  }
});

test('Elastic columns carry load, release and recapture a pad under rotated gravity', async () => {
  const { device } = await initWebGPU();
  for (const [hz, angle, lift, unequal, twist] of [
    [30, 0, false], [120, 0.55, false], [120, 0, true], [120, 0.55, false, true],
    [30, 0.6, false, true, 0.78], [120, 0, false, true, 0.78],
  ]) {
    const raw = columns(hz, angle, lift);
    if (unequal) {
      // Alternate the faster transverse direction along the stack.
      // All stretches preserve volume and the loaded face normals.
      for (const [i, pad] of raw.bodies.slice(1).entries()) {
        pad.modes[0].g = i % 8 < 4 ? [-0.6, -0.4, 1] : [-0.25, -0.75, 1];
        if (twist) {
          // A turn about gravity changes the contact polygon, while
          // a balanced column still has no lateral force or torque.
          const [w, x] = pad.quat;
          const c = Math.cos(i * twist / 2), s = Math.sin(i * twist / 2);
          pad.quat = [w*c, x*c, -x*s, w*s];
        }
      }
    }
    const scn = new ScenarioData(raw);
    const engine = await GpuSdfEngine.create(device, scn, { batchOutputFrames: true });
    const c = Math.cos(angle), s = Math.sin(angle);
    const indices = raw.bodies.slice(1).map(b => scn.byName.get(b.name).gpuIndex);
    let drift = 0, peak = 0, maxSpeed = 0, step = 0;
    try {
      // Each pad has its own material modes. The elastic contact
      // graph remains active without a second rigid island pass.
      assert.equal(engine.needsIslands, false);
      // Reuse dirty scratch. The elastic graph needs a zero sentinel
      // even after the degree scan has written the total in word 1.
      device.queue.writeBuffer(engine.bufSolverWs, 4, new Uint32Array([1, 1]));
      while (step < scn.totalSteps) {
        const count = Math.min(scn.totalSteps - step, engine.framesPerRead);
        await engine.stepBatch(count, 0);
        await engine.visitOutputFrames(0, count, (p, v) => {
          step++;
          maxSpeed = 0;
          for (const [i, j] of indices.entries()) {
            const d = k => p[16*j+k] + p[16*j+k+4] - raw.bodies[i+1].pos[k];
            const dz = c*d(2) - s*d(1);
            const x = p[16*j+12];
            drift = Math.max(drift, Math.hypot(d(0), c*d(1) + s*d(2)));
            maxSpeed = Math.max(maxSpeed, Math.hypot(...v.subarray(12*j, 12*j+3)));
            if (i === 31) peak = Math.max(peak, dz);
            if (step !== scn.totalSteps) continue;
            assert.ok(dz > -0.012 && dz < 1e-5, `pad ${i} height error ${dz}`);
            // With no friction the derivative of the isochoric
            // strain energy balances the loads on both faces.
            if (i % 4 === 0) {
              const b = scn.bodies[j];
              const g = raw.bodies[i+1].modes[0].g;
              const slope = g.reduce((sum, rate) => sum + rate * Math.exp(2*rate*x), 0);
              const force = -b.lameG * b.vol * slope / (0.02 * Math.exp(x));
              const expected = (15 - 2 * Math.floor(i/4)) * b.mass * 9.81;
              assert.ok(Math.abs(force / expected - 1) < 0.005, `${i}: ${force} vs ${expected}`);
            }
          }
        });
      }
      assert.ok(drift < 1e-5 && maxSpeed < 0.001, `${hz} Hz drift ${drift}, speed ${maxSpeed}`);
      if (lift) assert.ok(Math.abs(peak - 0.00853125) < 1e-5, `unexpected flight apex ${peak}`);
      const { contacts } = await engine.readActiveContacts();
      const [, entries, root] = new Uint32Array(await engine._readBuffer(engine.bufSolverWs, 12));
      assert.ok(entries > indices.length);
      assert.equal(root, 0);
      const base = scn.byName.get('base').gpuIndex;
      const reaction = contacts.filter(row => row.a === base || row.b === base).reduce((sum, row) => sum - row.lamN, 0);
      assert.ok(Math.abs(reaction / (32 * 0.085 * 9.81) - 1) < 0.02, `base load ${reaction}`);
    } finally {
      engine.destroy();
    }
  }
});

test('A transverse impulse and an unsupported overhang retain all degrees of freedom', async () => {
  const { device } = await initWebGPU();
  const raw = columns(120, 0);
  raw.bodies.at(-1).vel = [0.8, 0, 0];
  raw.bodies.at(-2).pos[0] += 0.036;
  const scn = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scn);
  try {
    await engine.stepBatch(12);
    const { poses: p } = await engine.readState();
    const kicked = scn.byName.get('pad31').gpuIndex;
    const tipping = scn.byName.get('pad30').gpuIndex;
    assert.ok(p[16*kicked] + p[16*kicked+4] > raw.bodies.at(-1).pos[0] + 0.03);
    assert.ok(Math.abs(p[16*tipping+10]) > 0.04);
  } finally {
    engine.destroy();
  }
});

test('Damped elastic contacts hold shallow slopes and roll off steep ones', async () => {
  const { device } = await initWebGPU();
  const bodies = [], samples = [];
  // Scale E and mass together. The loaded patch has the same radius
  // (about 9 mm) at each scale, so the moment limit falls between
  // the torque demands at 15% and 40% grade on a 40 mm ball.
  for (const scale of [0.25, 1, 4]) {
    for (const grade of [0.05, 0.10, 0.15, 0.40]) {
      const angle = Math.atan(grade);
      // Reparameterizing stretch leaves the surface and its damping
      // unchanged. Test the same loads at different world origins.
      for (const [gain, origin] of [[1, 0], [1/8, -1.2], [8, 12]]) {
        const c = Math.cos(angle), s = Math.sin(angle);
        const quat = [Math.cos(angle / 2), 0, Math.sin(angle / 2), 0];
        const y = samples.length * 0.24;
        const name = 'ball_' + samples.length;
        bodies.push({
          name: 'ramp_' + samples.length, motion: 'static', mu: 0.6,
          shape: { type: 'box', half: [2, 0.1, 0.08] }, pos: [origin - 0.08*s, y, -0.08*c], quat,
        }, {
          name, motion: 'dynamic', mu: 0.6, mass: 0.14 * scale,
          shape: { type: 'sphere', r: 0.04 }, pos: [origin + 0.04*s, y, 0.04*c], quat,
          modes: [{ type: 'exp_diag', g: [-0.5*gain, -0.5*gain, gain] }],
          coords: [{ min: -0.35/gain, max: 0.35/gain, spring: { k: 0, d: 0.8 * scale * gain**2, rest: 0 } }],
          material: { E: 45000 * scale, nu: 0.35 },
        });
        samples.push({ name, grade, c, s, origin });
      }
    }
  }
  for (const hz of [30, 60, 120, 240, 480]) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'inclined-support', dt: 1/hz, duration: 1, output_hz: 10,
      gravity: [0, 0, -9.81], bodies, shapes: {}, checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses: p, vels: v } = await engine.readState();
      for (const { name, grade, c, s, origin } of samples) {
        const i = scene.byName.get(name).gpuIndex;
        const x = c * (p[16*i] + p[16*i+4] - origin) - s * (p[16*i+2] + p[16*i+6]);
        const speed = c * v[12*i] - s * v[12*i+2];
        const label = `${name} at ${hz} Hz, grade ${grade}, travel ${x}, speed ${speed}`;
        if (grade < 0.2) assert.ok(Math.abs(x) < 0.004 && Math.abs(speed) < 0.002, label);
        else assert.ok(x > 0.01 && speed > 0.01, label);
      }
    } finally {
      engine.destroy();
    }
  }
});
