import assert from 'node:assert/strict';
import test from 'node:test';
import { shiftHeight } from '../src/core/translate.js';

test('Vertical offset moves world coordinates and leaves material anchors and motion unchanged', () => {
  const scene = {
    bodies: [
      { name: 'fixed', pos: [1, 2, 3] },
      { name: 'arm' },
      { generator: 'grid_3d', origin: [4, 5, 6], spacing: [0, 0, 1] },
    ],
    joints: [
      { type: 'hinge', b: 'arm', pa: [2, 0, 1], pb: [0, 0, -1] },
      { type: 'ball', a: 'arm', pa: [0, 0, 2] },
      { type: 'coord_coupling', terms: [] },
    ],
    demo: { aim_z: 1.25, height_colors: [-3, 2] },
  };
  const original = structuredClone(scene);
  shiftHeight(scene, 0);
  assert.deepEqual(scene, original);
  assert.throws(() => shiftHeight(scene, Infinity), /finite/);
  shiftHeight(scene, -4444);
  assert.deepEqual(scene.bodies[0].pos, [1, 2, -4441]);
  assert.deepEqual(scene.bodies[1].pos, [0, 0, -4444]);
  assert.deepEqual(scene.bodies[2].origin, [4, 5, -4438]);
  assert.deepEqual(scene.bodies[2].spacing, original.bodies[2].spacing);
  assert.deepEqual(scene.joints[0].pa, [2, 0, -4443]);
  assert.deepEqual(scene.joints[0].pb, [0, 0, -1]);
  assert.deepEqual(scene.joints[1].pa, [0, 0, 2]);
  assert.deepEqual(scene.joints[1].pb, [0, 0, -4444]);
  assert.deepEqual(scene.joints[2], original.joints[2]);
  assert.deepEqual(scene.demo, { aim_z: -4442.75, height_colors: [-4447, -4442] });
});
