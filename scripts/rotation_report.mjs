#!/usr/bin/env node
// Compare torque-free drift from two clean builds. Measure the saved
// world velocities directly, even when one frame spans several turns.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { cleanRevision } from '../src/revision.js';
import { pathToFileURL } from 'node:url';
import { axisAngleQuat, matTVec, matVec, quatMul, quatToMat } from '../src/core/math.js';
import { openTrajectory } from './settling_report.mjs';

const dimensions = [
  [0.1, 0.05, 0.02], [0.08, 0.01, 0.002], [0.09, 0.003, 0.001],
  [0.1, 0.0005, 0.001], [0.1, 0.0001, 0.0003], [0.1, 0.1, 0.1],
];
const rates = [1, 6, 25, 100, 300, 800];
const spins = [[0.02 / 6, 1, 0.03 / 6], [0.25, 1, 0.65], [0.95, 0.2, -0.05]];

export function rotationSweep() {
  const shapes = {}, bodies = [];
  for (const [i, half] of dimensions.entries()) {
    const shape = 'box' + i;
    shapes[shape] = { type: 'box', half };
    for (const rate of rates) {
      for (const [k, spin] of spins.entries()) {
        const quat = axisAngleQuat([0.6, 0, -0.8], k * 1.1);
        const omega = matVec(quatToMat(quat), spin.map(x => x * rate));
        const j = bodies.length;
        bodies.push({
          name: [shape, rate, k].join('_'), shape, quat, omega, mass: 1, motion: 'dynamic',
          pos: [j % 12, Math.floor(j / 12), 0],
        });
      }
    }
  }
  return {
    format: 'sdp-scenario-2', id: 'rotation_sweep', title: 'Torque-free rotations',
    gravity: [0, 0, 0], shapes, bodies, duration: 2, dt: 1 / 240, output_hz: 60, checks: [],
  };
}

const norm = v => Math.hypot(...v);

export function measureDrift({ raw, bodies, times, framesFrom }) {
  const out = bodies.map(({ name, m, eigInertia: I }) => {
    assert.equal(m, 0);
    return { name, inertia_ratio: Math.max(...I) / Math.min(...I), energy: 0, momentum: 0, peak_spin: 0 };
  });
  const reference = [];
  let count = 0;
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, 13 * bodies.length);
    for (const [i, b] of bodies.entries()) {
      const j = 13 * i;
      const q = frame.subarray(j + 3, j + 7);
      assert.ok(Math.abs(norm(q) - 1) < 1e-5);
      const w = frame.subarray(j + 10, j + 13);
      const R = quatToMat(quatMul(q, b.qPrincipal));
      const L = matVec(R, matTVec(R, w).map((v, k) => v * b.eigInertia[k]));
      const K = 0.5 * L.reduce((sum, v, k) => sum + v * w[k], 0);
      const ref = reference[i] ??= { L, K };
      const row = out[i];
      row.energy = Math.max(row.energy, Math.abs(K / ref.K - 1));
      row.momentum = Math.max(row.momentum, norm(L.map((x, k) => x - ref.L[k])) / norm(ref.L));
      row.peak_spin = Math.max(row.peak_spin, norm(w));
      assert.ok(Number.isFinite(row.energy + row.momentum + row.peak_spin), b.name);
    }
    count++;
  }
  assert.equal(count, times.length);
  assert.equal(count, Math.round(raw.output_hz * raw.duration) + 1);
  return out;
}

// Keep the measured orientations for the slow three-body replay.
// Read from the output frames so the page also works without WebGPU.
export function topReplay({ raw, bodies, times, framesFrom }) {
  const axes = ['long', 'middle', 'short'];
  assert.deepEqual(bodies.map(b => b.name), axes);
  const frames = [];
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, 13 * axes.length);
    frames.push(axes.map((_, i) => {
      const j = 13 * i + 3;
      const q = frame.subarray(j, j + 4);
      assert.ok(Math.abs(norm(q) - 1) < 1e-5);
      return Array.from(q, x => +x.toFixed(7));
    }));
  }
  assert.equal(frames.length, times.length);
  assert.equal(times.at(-1), raw.duration);
  return { hz: raw.output_hz, half: raw.shapes.bar.half, axes, frames };
}


if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , baseline, candidate, scratch] = process.argv;
  assert.ok(scratch, 'Expected BASE_CHECKOUT NEW_CHECKOUT SCRATCH');
  const scene = rotationSweep();
  const report = {
    baseline: cleanRevision(baseline), candidate: cleanRevision(candidate), date: new Date().toISOString().slice(0, 10),
    sleeping: false, seconds: scene.duration, hz: 1 / scene.dt, output_hz: scene.output_hz,
    dimensions, rates, spins, bodies: scene.bodies.length, runs: {},
  };
  const tmp = fs.mkdtempSync(path.resolve(scratch, 'rotation-'));
  try {
    const input = path.join(tmp, 'sweep.json');
    fs.writeFileSync(input, JSON.stringify(scene));
    for (const [key, root] of Object.entries({ baseline, candidate })) {
      const stem = path.join(tmp, key);
      execFileSync('./sdf-sim', [input, stem], { cwd: root, stdio: ['ignore', 2, 2] });
      const { stats } = JSON.parse(fs.readFileSync(stem + '.json'));
      assert.equal(stats.sleeping_enabled, false);
      assert.equal(stats.total_steps, Math.round(scene.duration / scene.dt));
      report.gpu ??= stats.gpu_device;
      assert.equal(stats.gpu_device, report.gpu);
      report.runs[key] = measureDrift(await openTrajectory(input, stem));
    }
    const file = path.resolve(candidate, 'examples/free_tops.json');
    const demo = path.join(tmp, 'free_tops');
    execFileSync('./sdf-sim', [file, demo], { cwd: candidate, stdio: ['ignore', 2, 2] });
    report.replay = topReplay(await openTrajectory(file, demo));
    console.log(JSON.stringify(report));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}
