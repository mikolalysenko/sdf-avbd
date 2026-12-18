import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

const tile = { type: 'box', half: [0.001, 0.001, 0.0005], round: 0.00005 };
const mass = 4e-6;
const slide = {
  format: 'sdp-scenario-2', id: 'sliding', dt: 1 / 960, output_hz: 120,
  duration: 0.1, gravity: [0, 0, -9.81], checks: [],
};
const table = {
  name: 'table', motion: 'static', pos: [0, 0, -0.001], mu: 0,
  shape: { type: 'box', half: [0.04, 0.04, 0.001], round: 0.00005 },
};

test('A sliding point transfers linear momentum into spin up to the no-slip speed', async () => {
  const { device } = await initWebGPU();
  const r = 0.04;
  const shapes = {
    ball: { type: 'sphere', r },
    field: { type: 'expr', bounds: [r, r, r], lipschitz: 1, expr: 'return hypot(hypot(x, y), z) - 0.04' },
  };
  const floor = { name: 'floor', motion: 'static', shape: { type: 'box', half: [2, 10, 0.1] },
    pos: [0, 0, -0.1], mu: 0.5 };
  for (const n of [8, 80]) {
    const balls = Array.from({ length: n }, (_, i) => ({
      name: 'ball' + i, shape: i % 2 ? 'field' : 'ball', mass: 0.22, mu: 0.5,
      pos: [0, (i - n * 0.5) * 0.2, r], vel: [1, 0, 0],
      omega: [0, [2, 0, -5, 32][Math.floor(i / 2) % 4], 0],
    }));
    for (const hz of [60, 120, 600]) {
      const scene = new ScenarioData({ ...slide, shapes, bodies: [floor, ...balls], dt: 1 / hz,
        duration: 0.2, output_hz: 20 });
      const engine = await GpuSdfEngine.create(device, scene);
      try {
        for (let frame = 1; frame <= 4; frame++) {
          await engine.stepBatch(scene.stepsPerFrame);
          const { poses, vels } = await engine.readState();
          for (const b of balls) {
            const i = scene.byName.get(b.name).gpuIndex;
            const t = frame / 20;
            const w = b.omega[1];
            // I = 2mr²/5. About the contact, mrv + Iw stays
            // constant until slip vanishes at v = rw.
            const stop = (1 - r * w) / 3.5;
            const drag = Math.sign(stop) * Math.min(Math.abs(stop), 0.5 * 9.81 * t);
            const vx = 1 - drag;
            const omega = w + 2.5 * drag / r;
            const x = t - drag * (t - 0.5 * Math.abs(drag) / (0.5 * 9.81));
            const pos = k => poses[16 * i + k] + poses[16 * i + 4 + k];
            const tag = `${n} bodies, ${hz} Hz, ${b.name} t=${t}`;
            assert.ok(Math.abs(pos(0) - x) < 2e-4 && Math.abs(pos(2) - r) < 1e-5,
              `${tag} x=${pos(0)} z=${pos(2)}`);
            assert.ok(Math.abs(vels[12 * i] - vx) < 0.002, `${tag} v=${vels[12 * i]} expected ${vx}`);
            assert.ok(Math.abs(vels[12 * i + 5] - omega) < 0.05, `${tag} spin=${vels[12 * i + 5]} expected ${omega}`);
          }
        }
      } finally {
        engine.destroy();
      }
    }
  }
});

test('Torque-free rolling preserves spin and translation until slip, lift or the end of the support', async () => {
  const { device } = await initWebGPU();
  const r = 0.04;
  const shapes = {
    ball: { type: 'sphere', r },
    field: { type: 'expr', bounds: [r, r, r], lipschitz: 1, expr: 'return hypot(hypot(x, y), z) - 0.04' },
  };
  const balls = Array.from({ length: 80 }, (_, i) => {
    const speed = [0.05, 0.1, 0.18, 0.25, 0.4, 0.65, 1, 2][i % 8];
    const angle = 0.15 * Math.floor(i / 8);
    return {
      name: 'roll' + i, shape: i < 32 ? 'field' : 'ball', mass: 0.22, mu: i % 16 < 8 ? 0 : 0.5,
      pos: [0, (i - 40) * 0.2, r], vel: [speed, 0, 0], omega: [0, speed / r, 0],
      quat: [Math.cos(angle), 0, 0, Math.sin(angle)],
    };
  });
  const bodies = [
    { name: 'floor', motion: 'static', pos: [0, 0, -0.1], mu: 0.5,
      shape: { type: 'box', half: [1.5, 10, 0.1], round: 0.001 } },
    ...balls,
    { ...balls[14], name: 'edge', pos: [1.45, 8, r] },
    { ...balls[14], name: 'lifting', pos: [0, 8.2, r], vel: [1, 0, 1] },
    { ...balls[14], name: 'sliding', pos: [0, 8.4, r], omega: [0, 2, 0] },
    { name: 'twist', shape: { type: 'box', half: [r, r, r] }, mass: 0.22, mu: 0.5,
      pos: [0, 8.6, r], omega: [0, 0, 4] },
  ];
  for (const hz of [60, 120, 600]) {
    const scene = new ScenarioData({ ...slide, shapes, bodies, dt: 1 / hz, duration: 0.5, output_hz: 10 });
    const engine = await GpuSdfEngine.create(device, scene);
    const id = name => scene.byName.get(name).gpuIndex;
    const height = (p, name) => p[16 * id(name) + 2] + p[16 * id(name) + 6];
    try {
      await engine.stepBatch(scene.stepsPerFrame);
      const first = await engine.readState();
      assert.ok(height(first.poses, 'lifting') > r + 0.03);
      assert.ok(first.vels[12 * id('sliding')] < 0.95);
      assert.ok(first.vels[12 * id('sliding') + 5] > 3);
      await engine.stepBatch(4 * scene.stepsPerFrame);
      const { poses, vels } = await engine.readState();
      assert.ok(height(poses, 'edge') < 0);
      assert.ok(Math.abs(vels[12 * id('twist') + 6]) < 1);
      for (const b of balls) {
        const i = id(b.name), tag = b.name + ' at ' + hz + ' Hz';
        const x = poses[16 * i] + poses[16 * i + 4];
        assert.ok(Math.abs(x - 0.5 * b.vel[0]) < 1e-4, tag + ' displacement ' + x);
        assert.ok(Math.abs(height(poses, b.name) - r) < 1e-5, tag + ' height');
        assert.ok(Math.abs(vels[12 * i] - b.vel[0]) < 1e-4, tag + ' speed');
        assert.ok(Math.abs(vels[12 * i + 5] - b.omega[1]) < 0.01, tag + ' spin');
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A point roll keeps its speed across many contact refreshes in a small graph', async () => {
  const { device } = await initWebGPU();
  const radius = 0.05;
  const shapes = {
    round: { type: 'sphere', r: radius },
    field: { type: 'expr', bounds: [radius, radius, radius], lipschitz: 1,
      expr: 'return hypot(x, hypot(y, z)) - 0.05' },
  };
  const floor = { ...table, pos: [0, 0, -0.025], mu: 1,
    shape: { type: 'box', half: [4, 2, 0.025] } };
  const balls = [0, 0.1, 0.5, 1.5].map((mu, i) => {
    const speed = i % 2 ? -0.5 : 1;
    return {
      name: 'rolling' + i, shape: i % 2 ? 'field' : 'round', mass: 1, mu,
      pos: [-speed, 0.3 * i, radius], vel: [speed, 0, 0], omega: [0, speed / radius, 0],
    };
  });
  const scene = new ScenarioData({ ...slide, shapes, bodies: [...balls.slice(0, 2), floor, ...balls.slice(2)],
    dt: 1 / 240, duration: 2, output_hz: 60 });
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    assert.ok(engine.planarSupport);
    for (let t = 1; t <= 2; t++) {
      await engine.stepBatch(240);
      const { poses, vels } = await engine.readState();
      for (const b of balls) {
        const i = scene.byName.get(b.name).gpuIndex;
        const x = poses[16 * i] + poses[16 * i + 4];
        const z = poses[16 * i + 2] + poses[16 * i + 6];
        assert.ok(Math.abs(x - (b.pos[0] + t * b.vel[0])) < 1e-4, b.name + ' at ' + x);
        assert.ok(Math.abs(z - radius) < 1e-5);
        assert.ok(Math.abs(vels[12 * i] - b.vel[0]) < 1e-4);
        assert.ok(Math.abs(vels[12 * i + 5] - b.omega[1]) < 1e-3);
      }
    }
  } finally {
    engine.destroy();
  }
});

test('Separated curved supports transfer load as a body rolls in either direction', async () => {
  const { device } = await initWebGPU();
  const source = readFileSync(new URL('../examples/long_spiked_wheel.json', import.meta.url), 'utf8');
  for (const dir of [-1, 1]) {
    const raw = JSON.parse(source);
    raw.dt = 1 / (dir > 0 ? 240 : 120);
    const wheel = raw.bodies.find(b => b.name === 'wheel');
    wheel.vel[0] *= dir;
    wheel.omega[1] *= dir;
    wheel.pos[0] *= dir;
    const scene = new ScenarioData(raw);
    const body = scene.byName.get(wheel.name);
    const i = body.gpuIndex;
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      let last = Infinity;
      for (let j = 0; j < 4; j++) {
        await engine.stepBatch(30 * scene.stepsPerFrame);
        const { poses, vels } = await engine.readState();
        const x = poses[16 * i] + poses[16 * i + 4];
        const y = poses[16 * i + 1] + poses[16 * i + 5];
        const z = poses[16 * i + 2] + poses[16 * i + 6];
        const speed = Math.hypot(...vels.slice(12 * i, 12 * i + 3));
        const w = vels[12 * i + 5];
        const energy = body.mass * (9.81 * z + 0.5 * speed ** 2) + 0.5 * body.eigInertia[1] * w ** 2;
        assert.ok(energy <= last + 1e-5);
        last = energy;
        assert.ok(Math.abs(y) < 0.001 && z > 0.084 && z < 0.096);
        if (j === 3) assert.ok(x * dir >= 0.25 && x * dir < 0.285, 'travel to rail at ' + x);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A common frictionless plane preserves tangential momentum and COM travel in either impact order', async () => {
  const { device } = await initWebGPU();
  const cases = [0.001, 0.01, 0.1, 1, 10, 100, 1000].flatMap(ratio =>
    [false, true].map(reversed => ({ ratio, reversed })));
  const tiles = cases.flatMap(({ ratio, reversed }, i) => {
    const y = (i - 6.5) * 0.005;
    const pair = [
      { name: 'a' + i, shape: tile, mass: mass * ratio, mu: 0, pos: [-0.006, y, 0.0005], vel: [0.1, 0, 0] },
      { name: 'b' + i, shape: tile, mass, mu: 0, pos: [0, y, 0.0005] },
    ];
    return reversed ? pair.reverse() : pair;
  });
  for (const angle of [0, 0.51, 2.52]) {
    const c = Math.cos(angle), s = Math.sin(angle);
    const rotate = ([x, y, z]) => [c * x + s * z, y, c * z - s * x];
    const scene = new ScenarioData({
      ...slide, gravity: rotate(slide.gravity),
      bodies: [table, ...tiles].map(b => ({
        ...b, pos: rotate(b.pos), vel: b.vel && rotate(b.vel),
        quat: [Math.cos(angle / 2), 0, Math.sin(angle / 2), 0],
      })),
    });
    const engine = await GpuSdfEngine.create(device, scene, { smallBook: angle !== 0.51 });
    try {
      let time = 0;
      for (const frames of [5, 5]) {
        await engine.stepBatch(frames * scene.stepsPerFrame);
        time += frames / slide.output_hz;
        const { poses, vels } = await engine.readState();
        const distance = name => {
          const body = scene.byName.get(name);
          const k = body.gpuIndex * 16;
          return c * (poses[k] + poses[k + 4] - body.pos0[0]) - s * (poses[k + 2] + poses[k + 6] - body.pos0[2]);
        };
        const speed = name => {
          const k = scene.byName.get(name).gpuIndex * 12;
          return c * vels[k] - s * vels[k + 2];
        };
        for (const [i, { ratio }] of cases.entries()) {
          const a = speed('a' + i), b = speed('b' + i);
          const drift = (ratio * (distance('a' + i) - 0.1 * time) + distance('b' + i)) / (1 + ratio);
          assert.ok(Math.abs(drift) < 1e-7, `angle ${angle}, pair ${i}, COM drift ${drift} m`);
          const error = (a + b / ratio) / 0.1 - 1;
          assert.ok(Math.abs(error) < 0.002, `angle ${angle}, pair ${i}, relative momentum error ${error}`);
          assert.ok(Math.abs(b - a) < 0.002, `angle ${angle}, pair ${i}, speeds ${a} and ${b}`);
        }
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A second wall or friction can still arrest a slider', async () => {
  const { device } = await initWebGPU();
  const wall = {
    name: 'wall', motion: 'static', pos: [0.002, 0, 0.002], mu: 0,
    shape: { type: 'box', half: [0.001, 0.02, 0.002], round: 0.00005 },
  };
  for (const friction of [0, 0.6]) {
    const scene = new ScenarioData({ ...slide, bodies: [
      wall, { ...table, mu: friction },
      { name: 'slider', shape: tile, mass, mu: friction, pos: [-0.006, 0, 0.0005], vel: [0.1, 0, 0] },
    ] });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses, vels } = await engine.readState();
      const i = scene.byName.get('slider').gpuIndex;
      const x = poses[16 * i] + poses[16 * i + 4];
      assert.ok(friction ? x < -0.004 : Math.abs(x) < 0.0001, `mu ${friction}, x ${x}`);
      assert.ok(Math.abs(vels[12 * i]) < 0.003, `mu ${friction}, speed ${vels[12 * i]}`);
    } finally {
      engine.destroy();
    }
  }
});

test('Sliding distance follows the discrete Coulomb law across mass and timestep changes', async () => {
  const { device } = await initWebGPU();
  const cases = [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1].flatMap(mu =>
    [0.05, 0.1].flatMap(speed => [1, 1e3, 1e-3].map(ratio => ({ mu, speed, ratio }))));
  const bodies = cases.flatMap(({ mu, speed, ratio }, i) => {
    const y = 0.005 * (i - cases.length / 2);
    return [
      { ...table, name: 'rail' + i, shape: { ...table.shape, half: [0.13, 0.002, 0.001] }, mu, pos: [0, y, -0.001] },
      { name: 'tile' + i, shape: tile, mass: mass * ratio, mu, pos: [0, y, 0.0005], vel: [speed, 0, 0] },
    ];
  });
  for (const hz of [480, 960, 1920]) {
    const dt = 1 / hz;
    const scene = new ScenarioData({ ...slide, dt, bodies });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses, vels } = await engine.readState();
      for (const [i, { mu, speed, ratio }] of cases.entries()) {
        const j = scene.byName.get('tile' + i).gpuIndex;
        const x = poses[16 * j] + poses[16 * j + 4];
        // Sum the positive end-of-step speeds max(v0 - n * mu * g * dt, 0).
        const dv = mu * 9.81 * dt;
        const n = Math.floor(speed / dv);
        const distance = n * dt * (speed - (n + 1) * dv / 2);
        const tag = `${hz} Hz, mu ${mu}, speed ${speed}, mass ratio ${ratio}`;
        assert.ok(Math.abs(x - distance) <= 0.06 * distance, `${tag}, distance ${x} vs ${distance}`);
        assert.ok(Math.abs(vels[12 * j]) < 0.001, `${tag}, still sliding at ${vels[12 * j]}`);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('Inclined supports balance sliding torque, arrest slip and release above the friction limit', async () => {
  const { device } = await initWebGPU();
  const cases = [0, 0.02, 0.2, 0.35, 0.7].flatMap(slope =>
    [0, 0.1, 0.5, 0.65].flatMap(mu => [0, 0.1, 0.8].map(speed => ({ slope, mu, speed }))));
  // On the displaced ramp a probe on the tile's leading rim can have
  // a smaller predicted gap than the actual supporting face.
  for (const [hz, angle, origin = 0] of [[60, 0], [60, -1.0372, 1.8], [120, -1.037], [480, 0.37]]) {
    const dt = 1 / hz;
    const bodies = cases.flatMap(({ slope, mu, speed }, i) => {
      const turn = Math.atan(slope) + angle;
      const c = Math.cos(turn), s = Math.sin(turn);
      const quat = [Math.cos(turn/2), 0, Math.sin(turn/2), 0];
      const y = 0.22 * (i - cases.length/2);
      return [
        { name: 'rail' + i, motion: 'static', shape: { type: 'box', half: [1.2, 0.09, 0.08] },
          pos: [origin - 0.08*s, y, -0.08*c], quat, mu },
        { name: 'tile' + i, shape: 'block', mass: 0.22, pos: [origin + 0.04*s, y, 0.04*c], quat, mu,
          vel: [speed*c, 0, -speed*s] },
      ];
    });
    const scene = new ScenarioData({
      ...slide, dt, duration: 0.25, output_hz: hz, bodies,
      shapes: { block: { type: 'box', half: [0.04, 0.04, 0.04], round: 0.002 } },
      gravity: [-9.81*Math.sin(angle), 0, -9.81*Math.cos(angle)],
    });
    const engine = await GpuSdfEngine.create(device, scene, { lanes: hz === 120 ? 1 : undefined });
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses, vels } = await engine.readState();
      for (const [i, { slope, mu, speed }] of cases.entries()) {
        const j = scene.byName.get('tile' + i).gpuIndex;
        const turn = Math.atan(slope) + angle;
        const c = Math.cos(turn), s = Math.sin(turn);
        let v = speed, x = 0;
        for (let k = 0; k < scene.totalSteps; k++) {
          v = Math.max(0, v + dt * 9.81 * (slope - mu) / Math.hypot(1, slope));
          x += dt * v;
        }
        const p = j * 16, w = j * 12;
        const dx = poses[p] + poses[p+4] - origin - 0.04*s;
        const dz = poses[p+2] + poses[p+6] - 0.04*c;
        const tag = `${hz} Hz, slope ${slope}, mu ${mu}, initial speed ${speed}`;
        assert.ok(Math.hypot(dx - c*x, dz + s*x) < 5e-5, tag);
        assert.ok(Math.hypot(vels[w] - c*v, vels[w+1], vels[w+2] + s*v) < 0.001, tag);
        assert.ok(Math.hypot(...vels.subarray(w+4, w+7)) < 0.001, tag);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A fixed patch releases an overhang and lets friction tip a tall block', async () => {
  const { device } = await initWebGPU();
  // The first COM is 2 cm past the edge. The second crosses it after
  // 1/12 s. The last block needs a braking moment arm larger than its
  // half-width and must rotate, even though it starts fully supported.
  const cases = [
    { x: 0.28, speed: 0, mu: 0.5, half: [0.04, 0.036, 0.04] },
    { x: 0.2, speed: 0.72, mu: 0, half: [0.04, 0.036, 0.04] },
    { x: 0, speed: 0.8, mu: 0.8, half: [0.025, 0.036, 0.12] },
  ];
  const bodies = Array.from({ length: 48 }, (_, i) => {
    const { x, speed, mu, half } = cases[i % 3];
    const y = 0.35 * (Math.floor(i / 3) - 7.5), offset = 1.4 * (i % 3 - 1);
    return [
      { name: 'ledge' + i, motion: 'static', mu, pos: [offset, y, -0.08],
        shape: { type: 'box', half: [0.26, 0.16, 0.08] } },
      { name: 'block' + i, mass: 0.22, mu, pos: [offset + x, y, half[2]], vel: [speed, 0, 0],
        shape: { type: 'box', half, round: 0.002 } },
    ];
  }).flat();
  for (const hz of [120, 480]) {
    const scene = new ScenarioData({ ...slide, bodies, dt: 1/hz, duration: 0.5 });
    const engine = await GpuSdfEngine.create(device, scene, { lanes: hz === 120 ? 1 : undefined });
    try {
      await engine.stepBatch(scene.totalSteps);
      const { poses } = await engine.readState();
      for (let i = 0; i < 48; ++i) {
        const p = 16 * scene.byName.get('block' + i).gpuIndex;
        const z = poses[p + 2] + poses[p + 6];
        const tag = `${hz} Hz, block ${i}, height ${z}`;
        if (i % 3 === 2) assert.ok(z > 0.015 && z < 0.04, tag);
        else assert.ok(z < -0.2 && z > -1.25, tag);
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A braking impulse tips a rounded edge without sideways spin, including an expression field', async () => {
  const { device } = await initWebGPU();
  const half = [0.025, 0.036, 0.12], round = 0.002, mu = 0.8;
  const shapes = {
    solid: { type: 'box', half, round },
    field: { type: 'expr', bounds: half, lipschitz: 1,
      expr: 'let a = abs(x)-0.023; let b = abs(y)-0.034; let c = abs(z)-0.118; ' +
        'return hypot(hypot(max(a,0),max(b,0)),max(c,0)) + min(max(max(a,b),c),0) - 0.002' },
  };
  const sliders = Array.from({ length: 64 }, (_, i) => ({
    name: 'slider' + i, shape: i % 2 ? 'solid' : 'field', mass: (i & 4) ? 22 : 0.22, mu,
    pos: [0, 0.16 * (i - 31.5), half[2]], vel: [(i & 2) ? 0.8 : -0.8, 0, 0],
  }));
  const floor = { name: 'floor', motion: 'static', mu, pos: [0, 0, -0.1],
    shape: { type: 'box', half: [1, 6, 0.1] } };
  for (const [hz, count] of [[120, 8], [480, 8], [120, 64], [480, 64]]) {
    const blocks = sliders.slice(0, count);
    const bodies = hz === 120 ? [floor, ...blocks] : [...blocks, floor];
    const scene = new ScenarioData({ ...slide, shapes, bodies, dt: 1/hz, duration: 0.5, output_hz: hz });
    const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
    try {
      let frame = 0;
      while (frame < scene.totalSteps) {
        const n = Math.min(engine.framesPerRead, scene.totalSteps - frame);
        await engine.stepBatch(n, 0);
        await engine.visitOutputFrames(0, n, (poses, vels) => {
          for (const block of blocks) {
            const b = scene.byName.get(block.name);
            const p = 16 * b.gpuIndex, v = 12 * b.gpuIndex;
            const tag = `${b.name} of ${count} at ${hz} Hz, step ${frame + 1}`;
            if (frame === 0) {
              // At lift-off the lever of the normal is the edge of
              // the flat face. The friction impulse acts at full depth.
              const a = half[0] - round, torque = mu * half[2] - a;
              const inertia = b.eigInertia[1] / b.mass;
              const expected = (9.81 / hz) * torque / (inertia - a * torque);
              const spin = vels[v + 5] * Math.sign(block.vel[0]);
              assert.ok(Math.abs(spin - expected) < 0.002 * expected, `${tag}, spin ${spin} vs ${expected}`);
            }
            assert.ok(Math.hypot(vels[v + 1], vels[v + 4], vels[v + 6]) < 1e-4, tag);
            if (frame + 1 === scene.totalSteps) {
              assert.ok(Math.abs(poses[p + 2] + poses[p + 6] - half[0]) < 1e-5, tag);
              assert.ok(Math.hypot(vels[v], vels[v + 2], vels[v + 5]) < 1e-4, tag);
            }
          }
          frame++;
        });
      }
    } finally {
      engine.destroy();
    }
  }
});

test('A thin block can rock across an edge or tip onto its side without gaining energy', async () => {
  const { device } = await initWebGPU();
  const h = 0.04, w = 0.12 * h, mu = 0.55;
  for (const [count, hz] of [[9, 60], [72, 60], [9, 120], [7, 480], [72, 480]]) {
    // Some tilts leave the COM above the narrow base. Larger angles
    // put it past the edge, making the body land on its broad side.
    const angle = i => (i % 9) * 0.75 / Math.min(count - 1, 8);
    const pieces = Array.from({ length: count }, (_, i) => {
      const a = angle(i);
      return {
        name: 'piece' + i, shape: 'piece', mass: 1, mu,
        pos: [0.2 * (i % 9), 0.4 * Math.floor(i / 9), h * Math.cos(a) + w * Math.sin(a)],
        quat: [Math.cos(a / 2), Math.sin(a / 2), 0, 0],
      };
    });
    const ground = { name: 'ground', motion: 'static', mu, pos: [0, 0, -0.1],
      shape: { type: 'box', half: [4, 4, 0.1] } };
    const scene = new ScenarioData({
      ...slide, bodies: [ground, ...pieces], shapes: { piece: { type: 'box', half: [h, w, h] } },
      dt: 1/hz, output_hz: hz, duration: 2,
    });
    const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
    const energy = pieces.map(b => 9.81 * b.pos[2]);
    const inertia = (w * w + h * h) / 3;
    try {
      let frame = 0;
      while (frame < scene.totalSteps) {
        const n = Math.min(engine.framesPerRead, scene.totalSteps - frame);
        await engine.stepBatch(n, 0);
        await engine.visitOutputFrames(0, n, (poses, vels) => {
          for (let i = 0; i < count; i++) {
            const b = scene.byName.get(pieces[i].name);
            const p = 16 * b.gpuIndex, v = 12 * b.gpuIndex;
            const tag = `${b.name} of ${count} at ${hz} Hz, step ${frame + 1}`;
            const z = poses[p + 2] + poses[p + 6];
            const cosine = 1 - 2 * poses[p + 9] ** 2;
            const sine = 2 * poses[p + 8] * poses[p + 9];
            const gap = z - h * Math.abs(cosine) - w * Math.abs(sine);
            assert.ok(Math.abs(gap) < 5e-6, `${tag}, gap ${gap}`);
            assert.ok(Math.hypot(vels[v], vels[v + 5], vels[v + 6]) < 1e-4, tag);
            const kinetic = 0.5 * (vels[v + 1] ** 2 + vels[v + 2] ** 2 + inertia * vels[v + 4] ** 2);
            const next = 9.81 * z + kinetic;
            assert.ok(next <= energy[i] + 2e-6, `${tag}, energy ${energy[i]} -> ${next}`);
            energy[i] = next;
            if (frame + 1 === scene.totalSteps) {
              assert.ok(Math.abs(z - (Math.tan(angle(i)) * h < w ? h : w)) < 5e-6, tag);
              assert.ok(kinetic < 1e-9, tag);
            }
          }
          frame++;
        });
      }
    } finally {
      engine.destroy();
    }
  }
});
