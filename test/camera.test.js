import assert from 'node:assert/strict';
import test from 'node:test';
import { computeCameraMatrices, computeScenarioCameras } from '../src/gpu/renderer.js';

const body = (pos0, half, motion = 'static', vel0 = [0, 0, 0]) => ({
  motion, pos0, vel0, mass: 1, drivenMask: 0,
  bboxHalf: half, bboxLo: half.map(v => -v), bboxHi: half, boundingRadius: Math.hypot(...half),
});

test('Camera sees over enclosing walls and faces an incoming body on either axis', () => {
  const pile = Array.from({ length: 64 }, (_, i) => body(
    [i % 4, (i >> 2) % 4, i >> 4], [0.45, 0.45, 0.45], 'dynamic',
  ));
  const walls = [-1, 4].flatMap(p => [
    body([p, 1.5, 1.5], [0.1, 2.5, 3]),
    body([1.5, p, 1.5], [2.5, 0.1, 3]),
  ]);
  const [overview] = computeScenarioCameras({ bodies: [...pile, ...walls] });
  assert.ok(overview.elevation > Math.PI / 3);
  for (const k of [0, 1]) {
    const origin = [1.5, 1.5, 1.5];
    origin[k] = -2;
    const velocity = [0, 0, 0];
    velocity[k] = 5;
    const moving = body(origin, [0.5, 0.5, 0.5], 'dynamic', velocity);
    const [wide, detail] = computeScenarioCameras({ bodies: [...pile, moving] });
    assert.ok(wide.eye[k] < 0 && detail.eye[k] < 0);
    assert.equal(detail.target[k], 0);
    assert.ok(detail.distance < wide.distance);
  }
});

test('A slightly overfilled container still gets a view over the rim', () => {
  const pile = [
    body([-1, -1, 0], [0.2, 0.2, 0.2], 'dynamic'),
    body([1, 1, 3.1], [0.2, 0.2, 0.2], 'dynamic'),
  ];
  const walls = [-2, 2].flatMap(p => [
    body([p, 0, 1], [0.1, 2, 2]), body([0, p, 1], [2, 0.1, 2]),
  ]);
  assert.ok(computeScenarioCameras({ bodies: [...pile, ...walls] })[0].elevation > Math.PI / 3);
});

test('The default chain view contains both ends of the swing and the lowest point', () => {
  const bodies = [body([0, 0, 0], [0.1, 0.1, 0.1])];
  const joints = [];
  for (let i = 1; i <= 32; i++) {
    bodies.push(body([i / 16, 0, 0], [0.02, 0.02, 0.02], 'dynamic'));
    joints.push({ aGpuIdx: i - 1, bGpuIdx: i, type: 'ball' });
  }
  const [cam] = computeScenarioCameras({ bodies, joints, gravity: [0, 0, -9.81] });
  const { viewProj: m } = computeCameraMatrices(cam, 1.6);
  for (const [x, z] of [[-2, 0], [0, -2], [2, 0]]) {
    const clip = k => x * m[k] + z * m[k + 8] + m[k + 12];
    assert.ok(clip(3) > 0);
    assert.ok(Math.max(Math.abs(clip(0)), Math.abs(clip(1))) < 0.95 * clip(3));
  }
});
