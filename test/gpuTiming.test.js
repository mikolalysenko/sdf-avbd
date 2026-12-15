import test from 'node:test';
import assert from 'node:assert/strict';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

test('GPU step times cover every query page, intermediate report and reset', async (t) => {
  const gpu = await initWebGPU();
  if (!gpu.hasTimestampQuery) return t.skip('No timestamp queries');
  const scenario = new ScenarioData({
    format: 'sdp-scenario-2', id: 'timer', dt: 1 / 240, duration: 10, output_hz: 60,
    bodies: [{ name: 'falling', shape: { type: 'sphere', r: 0.1 } }],
  });
  const engine = await GpuSdfEngine.create(gpu.device, scenario, { hasTimestampQuery: true });
  try {
    await engine.stepBatch(2057);
    assert.equal((await engine.computeStats()).total_steps, 2057);
    assert.equal(engine.stepTimesMs.length, 2057);
    assert.ok(engine.stepTimesMs.every(dt => Number.isFinite(dt) && dt >= 0));
    await engine.stepBatch(12);
    const report = await engine.computeStats();
    assert.deepEqual(await engine.computeStats(), report);
    assert.equal(engine.stepTimesMs.length, 2069);
    engine.reset();
    await engine.stepBatch(10);
    assert.equal((await engine.computeStats()).total_steps, 10);
    assert.equal(engine.stepTimesMs.length, 10);
  } finally {
    engine.destroy();
  }
});
