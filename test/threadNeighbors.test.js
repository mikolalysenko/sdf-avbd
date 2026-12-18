import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { withBystanders } from '../scripts/bystanders.mjs';
import { assemblyPass } from '../web/benchmarks/compare.js';
import { measureAssembly } from '../scripts/thread_neighbors.mjs';

const read = file => JSON.parse(readFileSync(new URL(file, import.meta.url), 'utf8'));

test('the two thread motions have paired full-length runs across dispatch limits', () => {
  const reportData = name => read('../web/benchmarks/' + name + '.json');
  const report = reportData('thread-neighbors');
  assert.equal(report.baseline, reportData('release').revision);
  assert.equal(report.candidate, reportData('latest').revision);
  assert.equal(report.runs.filter(r => assemblyPass(r.baseline, r.mode)).length, 0);
  const counts = [0, 16, 61, 62, 64, 127, 128, 255, 300, 1100];
  for (const mode of ['gravity', 'torque']) {
    const source = read(mode === 'gravity' ? '../scenarios/04_vthread_nut_and_bolt.json' : '../examples/reversing_thread.json');
    const cases = report.runs.filter(r => r.mode === mode);
    assert.deepEqual(cases.map(r => r.count), counts);
    for (const { count, hz, baseline, candidate } of cases) {
      const scene = withBystanders(source, count);
      assert.deepEqual(scene.bodies.slice(0, 2), source.bodies);
      assert.equal(new Set(scene.bodies.map(b => b.name)).size, scene.bodies.length);
      const extra = scene.bodies.slice(2);
      assert.equal(extra.filter(b => b.motion === 'dynamic').length, count);
      assert.ok(extra.every(b => Math.hypot(...b.pos) > 80));
      assert.equal(hz, source.output_hz);
      for (const run of [baseline, candidate]) {
        assert.equal(run.height_mm.length, 1 + hz * source.duration);
        assert.ok(run.height_mm.every(Number.isFinite));
        assert.ok(Math.abs(Math.max(...run.height_mm) - run.peak_mm) < 0.001);
      }
      assert.ok(assemblyPass(candidate, mode));
      assert.ok(Math.abs(candidate.height_mm.at(-1) - 78) < 0.15);
    }
    assert.equal(source.bodies.length, 2);
  }
});

test('a single frame of spin at the stop fails even when the final pose looks seated', () => {
  const bodies = [{ name: 'nut', m: 0 }, { name: 'sphere', m: 0 }];
  const raw = { duration: 6, output_hz: 20 };
  const times = Array.from({ length: 121 }, (_, i) => i / 20);
  const frames = times.map(t => {
    const frame = new Float64Array(26);
    frame[2] = t === 3 ? 0.131 : 0.078;
    frame[3] = 1;
    frame[12] = t === 3 ? 20 : 0;
    frame[25] = 42;
    return frame;
  });
  const readNut = () => measureAssembly({ bodies, raw, times, framesFrom: () => frames }, 'torque');
  assert.ok(assemblyPass(readNut(), 'torque'));
  frames[21][12] = -1;
  assert.equal(readNut().stop_spin_rad_s, 1);
  assert.equal(assemblyPass(readNut(), 'torque'), false);
  frames.pop();
  assert.throws(readNut);
});
