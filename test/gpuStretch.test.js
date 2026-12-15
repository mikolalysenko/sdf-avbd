import assert from 'node:assert/strict';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { axisAngleQuat, matTVec, matVec, quatToMat } from '../src/core/math.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

test('Free stretch stays passive from resolved oscillations through very stiff elastic and spring loads', async () => {
  const { device } = await initWebGPU();
  const rho = 1000, radius = 0.03, nu = 0.3, hz = 60;
  const bodies = [];
  // f is h times the approximate small-amplitude angular frequency.
  // Use no stops, so a bad prediction cannot hide behind a clamp.
  for (const f of [0.08, 0.5, 1, 4, 8, 16, 24, 500, 1e7]) {
    for (const gain of [0.125, 1, 8]) {
      for (const [s, rate, spring, axial] of [[0.75, 0], [-0.5, 1], [0.3, -1, true], [-0.5, -1, false, true]]) {
        const i = bodies.length;
        const G = 0.5*(rho*radius**2/5)*(f*hz)**2;
        const k = spring ? 3*G*gain**2*(4*Math.PI/3)*radius**3 : 0;
        bodies.push({
          name: 'mode' + i, shape: 'sample', motion: 'dynamic', density: rho, pos: [2*(i%12), 2*Math.floor(i/12), 0],
          material: { E: spring ? 0 : 2*(1+nu)*G, nu },
          modes: [{ type: 'exp_diag', g: axial ? [0, 0, gain] : [-0.5*gain, -0.5*gain, gain] }],
          coords: [{ s0: s/gain, sdot0: rate*f*hz/gain, spring: { k, d: 0, rest: 0 } }],
        });
      }
    }
  }
  const scn = new ScenarioData({
    format: 'sdp-scenario-2', id: 'free-stretch', dt: 1/hz, duration: 3, output_hz: hz,
    gravity: [0, 0, 0], shapes: { sample: { type: 'sphere', r: radius } }, bodies, checks: [],
  });
  const samples = scn.bodies.map(b => {
    // Contract the exact sampled second moments, including the change
    // in kinetic energy per unit modal rate as the body stretches.
    const { vol, Q } = scn.deformArchetypes[b.deformArchId];
    const g = b.map.modes[0].g, k = b.coordSprings[0].k;
    function energy(s, v) {
      const logJ = (g[0]+g[1]+g[2])*s;
      let twice = k*s*s + vol*b.lameLam*logJ**2;
      for (let j = 0; j < 3; ++j) {
        const x = 2*g[j]*s;
        twice += vol*b.lameG*(Math.expm1(x)-x) + rho*Q[40*j]*Math.exp(x)*(g[j]*v)**2;
      }
      return 0.5*twice;
    }
    return { b, energy, initial: energy(b.s0[0], b.sdot0[0]), crossed: false };
  });
  const engine = await GpuSdfEngine.create(device, scn, { batchOutputFrames: true });
  try {
    let tick = 0;
    while (tick < scn.totalSteps) {
      const count = Math.min(scn.totalSteps-tick, engine.framesPerRead);
      await engine.stepBatch(count, 0);
      await engine.visitOutputFrames(0, count, (poses, vels) => {
        ++tick;
        for (const q of samples) {
          const i = q.b.gpuIndex, s = poses[16*i+12];
          const ratio = q.energy(s, vels[12*i+8])/q.initial;
          assert.ok(ratio <= 1.00002, `${q.b.name} energy ratio ${ratio} at ${tick}`);
          if (i < 12) {
            assert.ok(ratio > 0.99998, `${q.b.name} lost resolved energy at ${tick}`);
            if (s*q.b.s0[0] < 0) q.crossed = true;
          }
        }
      });
    }
    assert.ok(samples.slice(0, 12).every(q => q.crossed), 'resolved modes must oscillate');
  } finally {
    engine.destroy();
  }
});

// Integrate the actual velocity field (omega cross x + D*x) against
// the sampled covariance, independently of the shader mass blocks.
// The map has trace-zero log strain, so the volume term is zero.
function spinObservables(scn, b, s, sd, q, omega) {
  const { Q, vol } = scn.deformArchetypes[b.deformArchId];
  const R = quatToMat(q);
  const [x, y, z] = matTVec(R, omega);
  const g = b.map.modes[0].g;
  const S = [g[0]*sd, -z, y, z, g[1]*sd, -x, -y, x, g[2]*sd];
  const c = b.comRef, a = g.map(t => Math.exp(t*s));
  const C = Array.from({ length: 9 }, (_, k) => {
    const i = Math.floor(k/3), j = k%3;
    return b.mass*a[i]*a[j]*(Q[30*i+10*j]/vol - c[i]*c[j]);
  });
  const P = Array.from({ length: 9 }, (_, k) => {
    const i = k-k%3, j = k%3;
    return S[i]*C[j] + S[i+1]*C[j+3] + S[i+2]*C[j+6];
  });
  const kinetic = P.reduce((sum, p, i) => sum + p*S[i], 0);
  const elastic = vol*b.lameG*g.reduce((sum, t) => sum + Math.expm1(2*t*s), 0);
  const L = matVec(R, [P[7]-P[5], P[2]-P[6], P[3]-P[1]]);
  return { energy: 0.5*(kinetic+elastic), L };
}

test('Stretch and spin exchange energy at fixed spatial angular momentum', async () => {
  const { device } = await initWebGPU();
  const bodies = [], hz = 60;
  for (const f of [0.03, 0.08, 0.5, 2, 5, 12]) {
    for (const spin of [0.25, 1, 3]) {
      for (const s0 of [-0.6, 0, 0.6]) {
        const i = bodies.length;
        bodies.push({
          name: 'rotor' + i, shape: 'rotor', motion: 'dynamic', density: 1000, pos: [2*(i%9), 2*Math.floor(i/9), 0],
          omega: [2, 3, 6].map(x => spin*f*hz*x/7),
          material: { E: 1.3*0.18*(f*hz)**2, nu: 0.3 },
          modes: [{ type: 'exp_diag', g: [-0.5, -0.5, 1] }],
          // Isolate free exchange from dissipation at inelastic stops.
          coords: [f <= 0.08 && spin <= 1 ? { s0 } : { s0, min: -1.5, max: 1.5 }],
        });
      }
    }
  }
  const scn = new ScenarioData({
    format: 'sdp-scenario-2', id: 'spin-stretch', dt: 1/hz, duration: 3, output_hz: hz,
    gravity: [0, 0, 0], bodies, checks: [],
    shapes: { rotor: {
      type: 'transform', offset: [0, 0, 0], quat: axisAngleQuat([2, 3, 6], 0.886),
      child: { type: 'box', half: [0.031, 0.021, 0.043] },
    } },
  });
  const initial = scn.bodies.map(b => spinObservables(scn, b, b.s0[0], b.sdot0[0], b.quat0, b.omega0));
  const engine = await GpuSdfEngine.create(device, scn, { batchOutputFrames: true });
  try {
    let tick = 0, induced = 0;
    while (tick < scn.totalSteps) {
      const count = Math.min(scn.totalSteps-tick, engine.framesPerRead);
      await engine.stepBatch(count, 0);
      await engine.visitOutputFrames(0, count, (p, v) => {
        ++tick;
        for (const b of scn.bodies) {
          const i = b.gpuIndex, start = initial[i], s = p[16*i+12];
          const { L, energy } = spinObservables(scn, b, s, v[12*i+8],
            p.subarray(16*i+8, 16*i+12), v.subarray(12*i+4, 12*i+7));
          const ratio = energy/start.energy;
          const error = Math.hypot(...L.map((val, j) => val-start.L[j]))/Math.hypot(...start.L);
          assert.ok(ratio <= 1.00005, `${b.name} energy ratio ${ratio} at ${tick}`);
          assert.ok(error < 0.0001, `${b.name} momentum drift ${error} at ${tick}`);
          if (b.coords[0].min == null) {
            assert.ok(ratio > 0.99995, `${b.name} lost resolved energy at ${tick}`);
            if (!b.s0[0]) induced = Math.max(induced, Math.abs(s));
          }
        }
      });
    }
    assert.ok(induced > 0.001, 'spin must excite an initially relaxed stretch');
  } finally {
    engine.destroy();
  }
});

// Drop a family of undamped modes onto an inclined surface with gravity
// along its normal. Measure the exact support of the deformed ellipsoid
// in the floor frame, including any rotation from sliding friction.
async function checkDrops(device, hz, slide) {
  const q = axisAngleQuat([1, 0, 0], 0.67), R = quatToMat(q);
  const bodies = [{
    name: 'floor', motion: 'static', shape: { type: 'box', half: [1.25, 0.32, 0.025] },
    pos: matVec(R, [0, 0.43, -0.025]), quat: q, mu: 0.3,
  }];
  const samples = [];
  for (const [row, z, speed] of [[0, 0.03, 0], [1, 0.13, 0], [2, 0.13, 2]]) {
    for (const E of [300, 1200, 3000, 10000, 30000, 1e5, 3e5, 1e6]) {
      const i = samples.length, x = (i%8 - 3.5)*0.29, y = 0.43 + 0.2*(row-1);
      const name = 'sample' + i;
      bodies.push({
        name, motion: 'dynamic', shape: 'sample', density: 1000, mu: 0.3,
        pos: matVec(R, [x, y, z]), quat: q, vel: matVec(R, [slide, 0, -speed]),
        material: { E, nu: 0.3 }, modes: [{ type: 'exp_diag', g: [-0.5, -0.5, 1] }],
        coords: [{ min: -1, max: 1 }],
      });
      samples.push({ name, x, y, z, E, speed, energy: 9.81*z + 0.5*(speed*speed + slide*slide) });
    }
  }
  const scn = new ScenarioData({
    format: 'sdp-scenario-2', id: 'stretch-impact', dt: 1/hz, duration: 1, output_hz: hz,
    gravity: matVec(R, [0, 0, -9.81]), shapes: { sample: { type: 'sphere', r: 0.03 } }, bodies, checks: [],
  });
  const engine = await GpuSdfEngine.create(device, scn, { batchOutputFrames: true });
  try {
    let tick = 0, sMin = 0, apex = 0;
    while (tick < scn.totalSteps) {
      const count = Math.min(scn.totalSteps - tick, engine.framesPerRead);
      await engine.stepBatch(count, 0);
      await engine.visitOutputFrames(0, count, (p, v) => {
        ++tick;
        for (const a of samples) {
          const b = scn.byName.get(a.name), i = b.gpuIndex, h = 16*i, k = 12*i;
          const [x, y, z] = matTVec(R, [p[h]+p[h+4], p[h+1]+p[h+5], p[h+2]+p[h+6]]);
          const rot = p.subarray(h+8, h+12), s = p[h+12];
          const nz = matTVec(R, matVec(quatToMat(rot), [0, 0, 1]))[2];
          const gap = z - 0.03*Math.sqrt(nz*nz*Math.exp(2*s) + (1-nz*nz)*Math.exp(-s));
          const { energy } = spinObservables(scn, b, s, v[k+8], rot, v.subarray(k+4, k+7));
          const total = 9.81*z + 0.5*(v[k]**2 + v[k+1]**2 + v[k+2]**2) + energy/b.mass;
          const at = `${a.name} at tick ${tick}, ${hz} Hz`;
          assert.ok(gap >= (slide ? -0.001 : -2e-6), `${at} gap ${gap}`);
          assert.ok(total <= a.energy*1.0001, `${at} energy ratio ${total/a.energy}`);
          if (!slide) {
            const drift = Math.hypot(x-a.x, y-a.y);
            assert.ok(drift < 5e-6, `${at} lateral drift ${drift}`);
          } else if (tick === 1 && a.z > 0.03) {
            assert.ok(x > a.x + 0.0005, `${at} lost lateral motion before impact`);
          }
          if (a.z > 0.03 && a.speed === 0 && a.E === 3000) {
            sMin = Math.min(sMin, s);
            if (tick/hz > 0.2) apex = Math.max(apex, z);
          }
        }
      });
    }
    if (!slide && hz >= 960) {
      assert.ok(sMin < -0.65, `insufficient compression ${sMin}`);
      assert.ok(apex > 0.08, `low rebound ${apex}`);
    }
  } finally {
    engine.destroy();
  }
}

test('Sliding stretches stay above a tilted floor on coarse impact steps', async () => {
  const { device } = await initWebGPU();
  for (const hz of [24, 30]) await checkDrops(device, hz, 0.05);
});

test('Centered impacts compress and rebound without gaining energy or drifting sideways', async () => {
  const { device } = await initWebGPU();
  for (const hz of [24, 240, 960, 1920]) await checkDrops(device, hz, 0);
});
