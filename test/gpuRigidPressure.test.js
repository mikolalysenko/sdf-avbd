import assert from 'node:assert/strict';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

function columns(hz) {
  const bodies = [
    { name: 'base', shape: { type: 'box', half: [3.5, 3.5, 0.1] }, motion: 'static', pos: [0, 0, -0.1], mu: 0.6 },
  ];
  for (let i = 0; i < 352; i++) {
    const x = (i % 22 - 10.5) * 0.25;
    const y = (Math.floor(i / 22) - 7.5) * 0.25;
    for (let j = 0; j < 3; j++) {
      const turn = 0.18 * (i + 7*j);
      const r = j === 2 ? 0.016 : 0;
      const mass = j === 2 ? [1, 128, 4096, 100000][i % 4] : 1;
      bodies.push({
        name: `tile_${i}_${j}`, motion: 'dynamic', shape: 'tile', mass, mu: 0.6,
        pos: [x + r*Math.cos(i), y + r*Math.sin(i), 0.04 + 0.08*j],
        quat: [Math.cos(turn), 0, 0, Math.sin(turn)],
      });
    }
  }
  return {
    format: 'sdp-scenario-2', id: 'columns', dt: 1/hz, duration: 0.5, output_hz: 30,
    shapes: { tile: { type: 'box', half: [0.04, 0.04, 0.04], round: 0.002 } },
    bodies, gravity: [0, 0, -9.81], checks: [],
  };
}

test('Rigid pressure balances the weight and moment of every level through manifold refreshes', async () => {
  const { device } = await initWebGPU();
  for (const hz of [60, 120, 240]) {
    const scene = new ScenarioData(columns(hz));
    // Exercise a rebuilt adjacency buffer and the workgroup-only search
    // separately. Every layer needs several rows from just one or two pairs.
    const engine = await GpuSdfEngine.create(device, scene, {
      batchOutputFrames: true,
      initialMaxContacts: hz === 60 ? 64 : undefined,
      lanes: hz === 120 ? 1 : undefined,
    });
    try {
      let drift = 0, speed = 0;
      for (let t = 0; t < scene.totalSteps;) {
        const n = Math.min(engine.framesPerRead, (scene.totalSteps - t) / scene.stepsPerFrame);
        await engine.stepBatch(n * scene.stepsPerFrame, 0);
        await engine.visitOutputFrames(0, n, (p, v) => {
          for (let i = 0; i < scene.numDynamic; i++) {
            for (let k = 0; k < 3; k++) {
              drift = Math.max(drift, Math.abs(p[16*i+k] + p[16*i+4+k] - scene.bodies[i].pos0[k]));
              speed = Math.max(speed, Math.abs(v[12*i+k]), Math.abs(v[12*i+4+k]));
            }
          }
        });
        t += n * scene.stepsPerFrame;
      }
      assert.ok(drift < 1e-6 && speed < 1e-6, `${hz} Hz drift ${drift}, speed ${speed}`);
      if (hz === 60) assert.ok(engine.overflowReplays > 0 && engine.maxContacts > 64);
      const { counters, contacts } = await engine.readActiveContacts();
      assert.equal(counters.overflow, 0);
      const result = Array.from({ length: scene.numDynamic }, () => [0, 0, 0]);
      for (const { a, b, normal, pWorld, lamN } of contacts) {
        const i = normal[2] > 0 ? a : b;
        // On a slightly tilted witness the tangential multiplier
        // completes the vertical force. lamN is its normal component.
        const force = -lamN / Math.abs(normal[2]);
        assert.ok(force >= 0);
        result[i][0] += force;
        result[i][1] += force * pWorld[0];
        result[i][2] += force * pWorld[1];
      }
      for (let i = 0; i < 352; i++) {
        let force = 0, mx = 0, my = 0;
        for (let j = 2; j >= 0; j--) {
          const tile = scene.byName.get(`tile_${i}_${j}`);
          const weight = 9.81 * tile.mass;
          force += weight;
          mx += weight * tile.pos0[0];
          my += weight * tile.pos0[1];
          const [f, x, y] = result[tile.gpuIndex];
          assert.ok(Math.abs(f/force - 1) < 1e-5, `${tile.name} force ${f}, expected ${force}`);
          assert.ok(Math.hypot(x/f - mx/force, y/f - my/force) < 1e-6, `${tile.name} center of pressure`);
        }
      }
    } finally {
      engine.destroy();
    }
  }
});

test('Successive vertical landings arrest each level only after its own free fall', async () => {
  const { device } = await initWebGPU();
  // Include the first scene that no longer fits in one pressure group.
  // The fixed base is first in the input and must follow the dynamic IDs.
  for (const [hz, count] of [[120, 65], [60], [120], [240]]) {
    const raw = columns(hz);
    if (count) raw.bodies.length = count;
    // Leave 2 mm to the floor and 4 mm between the levels.
    raw.shapes.tile.half = [0.038, 0.038, 0.038];
    raw.output_hz = hz;
    const scene = new ScenarioData(raw);
    assert.equal(scene.byName.get('base').gpuIndex, scene.numDynamic);
    const engine = await GpuSdfEngine.create(device, scene, {
      batchOutputFrames: true, lanes: hz === 60 ? 1 : undefined,
    });
    try {
      let step = 0, drift = 0, speedError = 0;
      while (step < scene.totalSteps) {
        const count = Math.min(engine.framesPerRead, scene.totalSteps - step);
        await engine.stepBatch(count, 0);
        await engine.visitOutputFrames(0, count, (p, v) => {
          step++;
          const free = 9.81 * raw.dt ** 2 * step * (step + 1) / 2;
          for (let i = 0; i < scene.numDynamic; i++) {
            const pos = scene.bodies[i].pos0;
            const level = Math.round((pos[2] - 0.04) / 0.08);
            const gap = 0.002 + 0.004 * level;
            for (let k = 0; k < 3; k++) {
              const expected = pos[k] - (k === 2 ? Math.min(gap, free) : 0);
              const velocity = k === 2 && free < gap ? -9.81 * step * raw.dt : 0;
              drift = Math.max(drift, Math.abs(p[16*i+k] + p[16*i+4+k] - expected));
              speedError = Math.max(speedError, Math.abs(v[12*i+k] - velocity), Math.abs(v[12*i+4+k]));
            }
          }
        });
      }
      assert.ok(drift < 1e-6 && speedError < 1e-6, `${hz} Hz drift ${drift}, velocity error ${speedError}`);
    } finally {
      engine.destroy();
    }
  }
});

test('A gap, opening velocity, overhang or new collision releases a rigid support', async () => {
  const { device } = await initWebGPU();
  const raw = columns(120);
  const tile = (name, x, z, vel = [0, 0, 0]) => ({
    name, motion: 'dynamic', shape: 'tile', mass: 1, mu: 0.6, pos: [x, 2.6, z], vel,
  });
  raw.bodies.push(
    tile('opening', -2, 0.04, [0, 0, 1]),
    tile('clear', -1.5, 0.05),
    tile('ledge', -1, 0.04),
    tile('overhang', -0.94, 0.12),
    tile('lower', 1, 0.04),
    tile('upper', 1, 0.12),
    tile('incoming', 0.65, 0.14, [5, 0, 0]),
  );
  const scene = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scene);
  try {
    const position = (p, name, k = 2) => {
      const i = scene.byName.get(name).gpuIndex * 16 + k;
      return p[i] + p[i+4];
    };
    await engine.stepBatch(scene.stepsPerFrame);
    const first = (await engine.readState()).poses;
    assert.ok(position(first, 'opening') > 0.06);
    const fall = 9.81 * 10 * raw.dt**2;
    assert.ok(Math.abs(position(first, 'clear') - (0.05 - fall)) < 1e-6);
    assert.ok(Math.abs(position(first, 'upper', 0) - 1) < 1e-6);
    await engine.stepBatch(scene.totalSteps - scene.stepsPerFrame);
    const last = (await engine.readState()).poses;
    assert.ok(position(last, 'upper', 0) > 1.04);
    assert.ok(position(last, 'overhang') < 0.08);
  } finally {
    engine.destroy();
  }
});
