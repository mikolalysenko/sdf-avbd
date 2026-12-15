import assert from 'node:assert/strict';
import test from 'node:test';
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
  };
  for (const [id, support] of Object.entries(supports)) {
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id, dt, duration: 0.2, output_hz: 240, gravity: [0, 0, -9.81],
      bodies: [
        { name: 'pad', motion: 'static', shape: board, pos: [0, 0, -0.02], mu: 0.3, ...support },
        { name: 'ball', motion: 'dynamic', shape: { type: 'sphere', r: 0.02 }, mass: 1, mu: 0.3, pos: [0, 0, 0.02] },
      ],
      checks: [],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    try {
      const i = scene.byName.get('ball').gpuIndex;
      for (const steps of [1, 48]) {
        await engine.stepBatch(steps - engine.stepIndex);
        const { poses, vels } = await engine.readState();
        const height = poses[16 * i + 2] + poses[16 * i + 6];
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
