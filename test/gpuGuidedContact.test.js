import { withBystanders } from '../scripts/bystanders.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { matTVec, matVec, quatMul, quatToMat } from '../src/core/math.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';

// Always vary a private copy. Keep the original mass quadrature and
// product of inertia, including the small offset of the COM.
const fixture = JSON.parse(fs.readFileSync('scenarios/04_vthread_nut_and_bolt.json', 'utf8'));
const seat = 0.078;
const tau = 2 * Math.PI;

async function run(device, raw, origin = [0, 0, 0]) {
  const scene = new ScenarioData(raw);
  const nut = scene.byName.get('nut');
  const base = nut.gpuIndex * 16;
  const offset = nut.gpuIndex * 12;
  const frames = [];
  let last = 0, turns = 0;
  function record(p, v) {
    // Measure motion and gravitational energy relative to the assembly.
    const xyz = [0, 1, 2].map(k => p[base + k] + p[base + k + 4] - origin[k]);
    const q = p.subarray(base + 8, base + 12);
    const w = v.subarray(offset + 4, offset + 7);
    const arm = matVec(quatToMat(q), nut.comRef);
    const velocity = xyz.map((_, k) => {
      const i = (k + 1) % 3, j = (k + 2) % 3;
      return v[offset + k] + w[i] * arm[j] - w[j] * arm[i];
    });
    const omega = matTVec(quatToMat(quatMul(q, nut.qPrincipal)), w);
    const kinetic = 0.5 * (nut.mass * Math.hypot(...velocity) ** 2 +
      omega.reduce((sum, x, k) => sum + x * x * nut.eigInertia[k], 0));
    const energy = kinetic + 9.81 * nut.mass * (xyz[2] + arm[2]);
    const yaw = 2 * Math.atan2(q[3], q[0]);
    if (frames.length) turns -= Math.atan2(Math.sin(yaw - last), Math.cos(yaw - last)) / tau;
    last = yaw;
    frames.push({
      z: xyz[2], radial: Math.hypot(xyz[0], xyz[1]), tilt: 2 * Math.hypot(q[1], q[2]),
      turns, spin: w[2], kinetic, energy,
    });
  }
  const engine = await GpuSdfEngine.create(device, scene, { batchOutputFrames: true });
  try {
    const { poses, vels } = await engine.readState();
    record(poses, vels);
    while (frames.length < scene.nFrames) {
      const count = Math.min(engine.framesPerRead, scene.nFrames - frames.length);
      await engine.stepBatch(count * scene.stepsPerFrame, 0);
      await engine.visitOutputFrames(0, count, record);
    }
  } finally {
    engine.destroy();
  }
  return frames;
}

function checkDescent(frames, pitch) {
  let sliding = 0;
  for (let i = 1; i < frames.length; i++) {
    const f = frames[i];
    assert.ok(f.energy <= frames[i - 1].energy + 1e-5, 'passive energy rose at frame ' + i);
    assert.ok(f.radial < 0.002 && f.tilt < 0.02, 'lost alignment at frame ' + i);
    assert.ok(f.z >= seat - 0.00025, 'went through the supporting face at frame ' + i);
    if (f.z > seat + 0.003 && f.z < frames[0].z - 0.005) {
      const drop = frames[0].z - f.z;
      assert.ok(Math.abs(drop - pitch * f.turns - 0.0012) < 0.0005, 'lead drift at frame ' + i);
      assert.ok(f.spin * pitch < 0, 'wrong direction at frame ' + i);
      sliding++;
    }
  }
  assert.ok(sliding > 30);
  for (const f of frames.slice(-8)) {
    assert.ok(Math.abs(f.z - seat) < 1e-5, 'did not seat, height ' + f.z);
    assert.ok(f.kinetic < 1e-6, 'still moving after landing');
  }
}

test('A passive nut follows both handednesses and lands without gaining energy', async () => {
  const { device } = await initWebGPU();
  const standard = await run(device, structuredClone(fixture));
  checkDescent(standard, 0.016);
  // The nut first takes up clearance. Between approach and seating
  // the offset should remain constant even as the witnesses change.
  const offsets = standard.filter(f => f.z > 0.095 && f.z < 0.185).map(f => f.z + 0.016 * f.turns);
  assert.ok(offsets.length > 100);
  const drift = Math.max(...offsets) - Math.min(...offsets);
  assert.ok(drift < 2e-5, 'variation in height at equal thread phase ' + drift);
  const mean = standard.slice(-37).reduce((sum, f) => sum + f.z, 0) / 37;
  assert.ok(Math.abs(mean - seat) < 0.002);
  const mirror = structuredClone(fixture);
  mirror.id = 'reverse';
  mirror.bodies.reverse();
  mirror.bodies.push({ name: 'distant', motion: 'static', pos: [5, 5, 0], shape: { type: 'sphere', r: 0.25 } });
  for (const shape of Object.values(mirror.shapes)) {
    shape.expr = shape.expr.replace('z / P -', 'z / P +');
    shape.vars.P = 0.020;
  }
  checkDescent(await run(device, mirror), -0.020);
});

test('A distant thread retains its lead across origin shifts on multiple axes', async () => {
  const { device } = await initWebGPU();
  for (const origin of [[0, 0, 100000], [4444, -4444, 4444], [33333, 33333, 33333]]) {
    const raw = structuredClone(fixture);
    for (const body of raw.bodies) body.pos = body.pos.map((x, k) => x + origin[k]);
    const frames = await run(device, raw, origin);
    assert.ok(Math.abs(frames[0].z - 0.2) < 1e-8);
    checkDescent(frames, 0.016);
    const phase = frames.filter(f => f.z > 0.095 && f.z < 0.185).map(f => f.z + 0.016 * f.turns);
    assert.ok(phase.length > 100);
    assert.ok(Math.max(...phase) - Math.min(...phase) < 0.0002, 'lost thread phase at ' + origin);
    assert.ok(Math.abs(frames.at(-1).turns - 7.7) < 0.01);
  }
});

test('Small lateral and angular offsets settle back onto the thread', async () => {
  const { device } = await initWebGPU();
  for (const [y, tilt] of [[0.001, 0], [0, -0.9], [0.00018, 0.28]]) {
    const raw = structuredClone(fixture);
    const nut = raw.bodies.find(b => b.name === 'nut');
    nut.pos[1] += y;
    const halfAngle = tilt * Math.PI / 360;
    nut.quat = [Math.cos(halfAngle), Math.sin(halfAngle), 0, 0];
    const frames = await run(device, raw);
    checkDescent(frames, 0.016);
    assert.ok(frames.at(-1).radial < 0.0005);
  }
});

test('Static friction resists descent and reversing the applied torque releases a seated body', async () => {
  const { device } = await initWebGPU();
  const held = structuredClone(fixture);
  held.duration = 1;
  for (const b of held.bodies) b.mu = 0.1;
  const blocked = await run(device, held);
  assert.ok(blocked.every(f => f.z > 0.198 && Math.abs(f.turns) < 0.01));

  const loaded = structuredClone(fixture);
  loaded.bodies[1].pos[2] = 0.088;
  loaded.forces = [
    { body: 'nut', torque: [0, 0, -0.2], t0: 1, t1: 1.5 },
    { body: 'nut', torque: [0, 0, 0.2], t0: 1.5, t1: 2.5 },
  ];
  const frames = await run(device, loaded);
  const at = t => frames[Math.round(t * loaded.output_hz)];
  assert.ok(Math.abs(at(1).z - seat) < 1e-5);
  assert.ok(Math.abs(at(1.5).turns - at(1).turns) < 0.01);
  assert.ok(at(2.5).spin > 2 && at(2.5).z > seat + 0.01);
});

function checkReversal(raw, frames) {
  const at = t => frames[Math.round(t * raw.output_hz)];
  const [tighten, reverse, retighten] = raw.forces;
  assert.ok(at(reverse.t1).spin > 5);
  assert.ok(at(reverse.t0).turns - at(reverse.t1).turns > 2);
  assert.ok(Math.max(...frames.map(f => f.z)) > seat + 0.04);
  // Sample both loaded stops and the unloaded tail. Endpoint heights
  // alone miss short angular impulses when the contact list refreshes.
  const seated = retighten.t1 - 0.25;
  for (const [start, end] of [[tighten.t0, tighten.t1], [seated, raw.duration]]) {
    for (let i = Math.round(start * raw.output_hz); i <= Math.round(end * raw.output_hz); i++) {
      const { z, spin, turns } = frames[i];
      assert.ok(Math.abs(z - seat) < 0.00015, 'left the seat at frame ' + i);
      assert.ok(Math.abs(spin) < 0.05, 'spin ' + spin + ' at frame ' + i);
      assert.ok(Math.abs(turns - at(start).turns) * tau < 0.02, 'creep at frame ' + i);
    }
  }
}

// Put the extra bodies on a distant platform.
// Cross both the shared pressure buffer and single-workgroup limits.
test('A passive contact keeps its tangent and stops with distant resting bodies', async () => {
  const { device } = await initWebGPU();
  for (const [count, yaw] of [[64, 0], [300, 1.7]]) {
    const source = structuredClone(fixture);
    for (const body of source.bodies) body.quat = [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
    const frames = await run(device, withBystanders(source, count));
    checkDescent(frames, 0.016);
    assert.ok(Math.abs(frames.at(-1).turns - 7.7) < 0.01);
  }
});

test('A loaded contact resists spin across refreshes and releases in reverse', async () => {
  const { device } = await initWebGPU();
  const example = JSON.parse(fs.readFileSync('examples/reversing_thread.json', 'utf8'));
  for (const count of [0, 64, 300]) {
    const raw = withBystanders(example, count);
    checkReversal(raw, await run(device, raw));
  }
});
