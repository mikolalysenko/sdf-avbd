// Usage: node scripts/bench_scaling.mjs CHECKOUT SCRATCH_DIR
// Run against each checkout on the same GPU. The force benchmark prints a trajectory digest for comparison.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { trajectoryArray } from '../src/core/trajectory.js';

if (process.argv.length !== 4) throw new Error('Expected CHECKOUT and SCRATCH_DIR');
const repo = path.resolve(process.argv[2]);
const { ScenarioData } = await import(pathToFileURL(path.join(repo, 'src/core/scenario.js')));
const raw = JSON.parse(fs.readFileSync(path.join(repo, 'scenarios/13_gyroid_blocks_16k.json')));
const grid = raw.bodies.find((b) => b.generator === 'grid_3d');
grid.count = [512, 1, 1];
grid.shape = raw.shapes[grid.shape];
delete raw.shapes;
const start = performance.now();
new ScenarioData(raw);
console.log(`512 inline Gyroids, scene construction: ${(performance.now() - start).toFixed(1)} ms`);

const dir = fs.mkdtempSync(path.join(path.resolve(process.argv[3]), 'sdf-scaling-'));
try {
  const input = path.join(dir, 'input.json');
  const gridSize = [512, 128, 1];
  const count = gridSize[0] * gridSize[1] * gridSize[2];
  const scene = {
    format: 'sdp-scenario-2', id: 'actuated_grid', dt: 1 / 120, duration: 0.1, output_hz: 30,
    gravity: [0, 0, -1], shapes: { b: { type: 'box', half: [0.03, 0.04, 0.05] } },
    bodies: [{ generator: 'grid_3d', name_prefix: 'b', count: gridSize, shape: 'b',
      spacing: [0.15, 0.15, 0.15], origin: [0, 0, 0], mass: 1 }],
  };
  // Generate the interleaved force records in chunks to bound host memory.
  const fd = fs.openSync(input, 'w');
  try {
    fs.writeFileSync(fd, JSON.stringify(scene).slice(0, -1) + ',"forces":[');
    for (let pass = 0; pass < 12; pass++) {
      for (let base = 0; base < count; base += 1024) {
        const rows = Array.from({ length: 1024 }, (_, k) => {
          const i = base + k;
          return JSON.stringify({ body: 'b' + String(i).padStart(6, '0'),
            force: [0.05, 0.1, (i % 17 + 1) * 0.01], point: [0.01 * (pass % 3 - 1), 0.01 * (pass % 2), 0] });
        });
        fs.writeFileSync(fd, (base || pass ? ',' : '') + rows.join(','));
      }
    }
    fs.writeFileSync(fd, ']}');
  } finally {
    fs.closeSync(fd);
  }
  const stem = path.join(dir, 'output');
  execFileSync(path.join(repo, 'sdf-sim'), [input, stem], { stdio: 'inherit' });
  // Hash the raw output, and check the force application independently
  // of the exact rounding of the orientation integrator. These unit-mass
  // bodies start at rest and stay separated. Each receives twelve forces.
  const { format, dtype, times, stats } = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
  assert.equal(format, 'sdp-trajectory-bin-1');
  assert.equal(stats.sleeping_enabled, false);
  assert.equal(stats.total_steps, Math.round(scene.duration / scene.dt));
  assert.equal(times.length, 1 + scene.duration * scene.output_hz);
  const Frame = trajectoryArray(dtype);
  const frame = new Frame(13 * count);
  const digest = createHash('sha256');
  const binary = fs.openSync(stem + '.bin', 'r');
  let maxError = 0;
  try {
    assert.equal(fs.fstatSync(binary).size, frame.byteLength * times.length);
    for (const [index, t] of times.entries()) {
      assert.equal(t, index / scene.output_hz);
      assert.equal(fs.readSync(binary, frame), frame.byteLength);
      digest.update(frame);
      assert.ok(frame.every(Number.isFinite), 'Non-finite trajectory at frame ' + index);
      for (let i = 0; i < count; ++i) {
        const v = i * 13 + 7;
        maxError = Math.max(maxError, Math.abs(frame[v] - 0.6 * t),
          Math.abs(frame[v + 1] - 1.2 * t),
          Math.abs(frame[v + 2] - (0.12 * (i % 17 + 1) - 1) * t));
      }
    }
  } finally {
    fs.closeSync(binary);
  }
  // Allow one unit of float32 spacing at 1 m/s for each velocity update.
  console.log(`Maximum component error over ${count} bodies: ${maxError.toExponential(3)} m/s`);
  assert.ok(maxError <= stats.total_steps * 2 ** -23, 'Incorrect velocity after applying interleaved forces');
  console.log('Trajectory SHA-256', digest.digest('hex'));
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}
