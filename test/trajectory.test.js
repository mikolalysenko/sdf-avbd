import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { openTrajectory } from '../scripts/settling_report.mjs';
import { ScenarioData } from '../src/core/scenario.js';
import { BinaryTrajectoryWriter, trajectoryArray } from '../src/core/trajectory.js';

function output(t, count, nFrames) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-trajectory-'));
  const writer = new BinaryTrajectoryWriter({
    id: 'stream', nFrames, times: Array.from({ length: nFrames }, (_, i) => i / 60),
    dynamicInScenarioOrder: Array.from({ length: count }, (_, i) =>
      ({ name: 'body_' + i, gpuIndex: count - 1 - i, m: i === 0 ? 2 : 0 })),
  }, path.join(dir, 'motion'));
  t.after(() => {
    writer.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return writer;
}

test('Binary frames span aligned disk blocks without losing the last records of a frame', t => {
  const count = 2003, frames = 7;
  const writer = output(t, count, frames);
  const poses = new Float32Array(count * 16);
  const vels = new Float32Array(count * 12);
  const expected = [];
  for (let i = 0; i < frames; i++) {
    for (let j = 0; j < count; j++) {
      const b = count - 1 - j;
      const x = 1 + i * count + j;
      poses.set([x, 2, 3, 0, 0.5, -1, -2, 0, 0, 0, 0, 2, -x, 9], b * 16);
      vels.set([4, 5, 6, 0, 7, 8, x, 0, 10, x], b * 12);
      expected.push(x + 0.5, 1, 1, 0, 0, 0, 1, 4, 5, 6, 7, 8, x);
      if (j === 0) expected.push(-x, 9, 10, x);
    }
    writer.writeFrameFromGpuState(poses, vels);
    assert.equal(fs.fstatSync(writer.fd).size, Math.floor(expected.length / 16384) * 65536);
  }
  writer.finish({});
  const header = JSON.parse(fs.readFileSync(writer.jsonPath));
  assert.equal(header.dtype, 'float32');
  assert.equal(header.times.length, frames);
  const data = fs.readFileSync(writer.binPath);
  assert.ok(data.equals(Buffer.from(Float32Array.from(expected).buffer)));
});

test('Remote coordinates retain sub-ULP motion through block boundaries and report reads', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-remote-'));
  const file = path.join(dir, 'scene.json'), stem = path.join(dir, 'motion');
  const raw = {
    format: 'sdp-scenario-2', id: 'remote', duration: 11, dt: 1 / 60, output_hz: 60,
    bodies: [{ name: 'bead', motion: 'dynamic', shape: { type: 'sphere', r: 0.01 },
      pos: [0, -100000, 0], density: 1000 }],
  };
  fs.writeFileSync(file, JSON.stringify(raw));
  const scene = new ScenarioData(raw);
  const writer = new BinaryTrajectoryWriter(scene, stem);
  t.after(() => {
    writer.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const pose = new Float32Array(16), vel = new Float32Array(12);
  pose[1] = -100000;
  pose[8] = 1;
  for (let i = 0; i < scene.nFrames; i++) {
    pose[5] = i * 2 ** -20;
    writer.writeFrameFromGpuState(pose, vel);
  }
  assert.equal(fs.fstatSync(writer.fd).size, 65536);
  writer.finish({});
  assert.equal(JSON.parse(fs.readFileSync(writer.jsonPath)).dtype, 'float64');
  assert.equal(fs.statSync(writer.binPath).size, scene.nFrames * 13 * 8);
  const { framesFrom } = await openTrajectory(file, stem);
  let index = 628;
  for (const frame of framesFrom(index)) {
    assert.ok(frame instanceof Float64Array);
    assert.equal(frame[1], -100000 + index++ * 2 ** -20);
    assert.equal(frame[3], 1);
  }
  assert.equal(index, scene.nFrames);
  assert.equal(trajectoryArray(), Float32Array);
  assert.throws(() => trajectoryArray('float16'), /Unsupported trajectory dtype/);
});

test('A short write resumes at the correct byte and a stalled write cannot publish a header', t => {
  const poses = new Float32Array(16), vels = new Float32Array(12);
  poses[8] = 1;
  vels[9] = 17;
  const write = fs.writeSync;
  const writer = output(t, 1, 1);
  const stalled = output(t, 1, 1);
  t.mock.method(fs, 'writeSync', (fd, data, offset, size, position) => {
    if (fd === stalled.fd) return 0;
    if (fd === writer.fd) size = Math.min(size, 7);
    return write(fd, data, offset, size, position);
  });
  writer.writeFrameFromGpuState(poses, vels);
  writer.finish({});
  const bytes = fs.readFileSync(writer.binPath);
  assert.equal(bytes.length, 17 * 4);
  assert.equal(bytes.readFloatLE(3 * 4), 1);
  assert.equal(bytes.readFloatLE(16 * 4), 17);
  stalled.writeFrameFromGpuState(poses, vels);
  assert.throws(() => stalled.finish({}), /No progress/);
  assert.equal(stalled.fd, -1);
  assert.ok(!fs.existsSync(stalled.jsonPath));
});

test('A missing rotation is reported at the output frame and body', t => {
  const writer = output(t, 1, 1);
  assert.throws(() => writer.writeFrameFromGpuState(new Float32Array(16), new Float32Array(12)),
    /Invalid quaternion in frame 0 for body_0/);
  assert.throws(() => writer.finish({}), /Expected 1 frames/);
  assert.ok(!fs.existsSync(writer.jsonPath));
});
