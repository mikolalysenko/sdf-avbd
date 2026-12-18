import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { ScenarioData } from '../src/core/scenario.js';
import { computeCameraMatrices, computeScenarioCameras, spinMarkerDefault } from '../src/gpu/renderer.js';

const body = (pos0, half, motion = 'static', vel0 = [0, 0, 0]) => ({
  motion, pos0, vel0, mass: 1, drivenMask: 0,
  bboxHalf: half, bboxLo: half.map(v => -v), bboxHi: half, boundingRadius: Math.hypot(...half),
});

test('The measured turn is visible from the gallery, the scene chooser and the recorder', () => {
  const thread = JSON.parse(readFileSync('scenarios/04_vthread_nut_and_bolt.json'));
  assert.equal(spinMarkerDefault(thread), true);
  assert.equal(spinMarkerDefault({ ...thread, demo: { show_spin: false } }), false);
  assert.equal(spinMarkerDefault({ demo: { show_spin: true } }), true);
  assert.equal(spinMarkerDefault({ checks: [{ type: 'speed' }] }), false);
});

test('A named close-up tracks a moving body without changing any of the normal views', () => {
  const raw = JSON.parse(readFileSync('examples/loco_crowd.json'));
  const scn = new ScenarioData(raw);
  const subject = scn.byName.get('hopper_3');
  const normal = computeScenarioCameras(scn);
  const [focus, ...rest] = computeScenarioCameras(scn, subject.name);
  assert.equal(focus.name, 'Follow ' + subject.name);
  assert.deepEqual(focus.target, subject.pos0);
  assert.deepEqual(focus.follow, { index: subject.gpuIndex, origin: subject.pos0 });
  assert.notEqual(focus.follow.origin, subject.pos0);
  assert.ok(focus.distance * Math.sin(focus.fovY / 2) > subject.boundingRadius);
  assert.ok(focus.distance < normal[0].distance);
  assert.deepEqual(rest, normal);
  assert.deepEqual(computeScenarioCameras(scn, 'ground'), normal);
  assert.deepEqual(computeScenarioCameras(scn, 'unknown'), normal);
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

test('A suspension on a long course gets a tracking view and a fixed overview', () => {
  const scene = new ScenarioData(JSON.parse(readFileSync('scenarios/06_all_terrain_car.json', 'utf8')));
  const chassis = scene.byName.get('chassis');
  const [cam, overview] = computeScenarioCameras(scene);
  assert.equal(cam.follow.index, chassis.gpuIndex);
  assert.deepEqual(cam.follow.origin, chassis.pos0);
  assert.ok(cam.distance < 0.25 * overview.distance);
  assert.equal(overview.name, 'Overview');
  assert.equal(overview.follow, undefined);
  // The sliders alone do not establish which part carries the wheels.
  const sliders = scene.joints.filter(j => j.type === 'slider');
  assert.equal(computeScenarioCameras({ ...scene, joints: sliders })[0].follow, undefined);
});

test('Look through the open side of a tall three-sided guide on either axis', () => {
  for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const half = x ? [0.01, 0.11, 0.4] : [0.11, 0.01, 0.4];
    const bodies = [
      body([0, 0, 0.1], [0.08, 0.08, 0.08], 'dynamic'),
      body([-0.12 * x, -0.12 * y, 0.4], half),
      ...[-0.12, 0.12].map(d => body([y * d, x * d, 0.4], [half[1], half[0], 0.4])),
    ];
    const [view, face] = computeScenarioCameras({ bodies });
    assert.ok(x * view.eye[0] + y * view.eye[1] > 0);
    assert.ok(Math.abs(y * face.eye[0] - x * face.eye[1]) < 1e-6);
    assert.equal(face.name, 'Open Face');
  }
});

test('The ledge overview frames both heights and the full landing area', () => {
  const scene = new ScenarioData(JSON.parse(readFileSync('examples/gyroid_ledges.json', 'utf8')));
  const [view] = computeScenarioCameras(scene);
  const [az, el] = scene.raw.demo.overview_degrees;
  assert.ok(Math.abs(view.azimuth - az * Math.PI / 180) < 1e-6);
  assert.ok(Math.abs(view.elevation - el * Math.PI / 180) < 1e-6);
  for (const aspect of [1.6, 0.55]) {
    const fit = Math.max(1, view.fitAspect / aspect);
    const eye = view.target.map((t, k) => t + fit * (view.eye[k] - t));
    const { viewProj: m } = computeCameraMatrices({ ...view, eye }, aspect);
    for (const x of [-0.47, 0.48]) for (const y of [-0.54, 0.54]) for (const z of [0, 0.16]) {
      const clip = k => x * m[k] + y * m[k + 4] + z * m[k + 8] + m[k + 12];
      assert.ok(Math.max(Math.abs(clip(0)), Math.abs(clip(1))) < clip(3), `${aspect} at ${x},${y},${z}`);
    }
  }
});

test('The overview includes the runout on a slab and the close-up follows the leading body', () => {
  for (const id of ['rolling_ball', 'slip_to_roll']) {
    const scene = new ScenarioData(JSON.parse(readFileSync(`examples/${id}.json`, 'utf8')));
    const [view, close] = computeScenarioCameras(scene);
    const first = scene.dynamicInScenarioOrder[0];
    assert.deepEqual(close.follow, { index: first.gpuIndex, origin: first.pos0 });
    for (const aspect of [1.6, 0.55]) {
      const fit = Math.max(1, view.fitAspect / aspect);
      const eye = view.target.map((t, k) => t + fit * (view.eye[k] - t));
      const { viewProj: m } = computeCameraMatrices({ ...view, eye }, aspect);
      for (const b of scene.dynamicInScenarioOrder) {
        const end = scene.raw.checks.find(c => c.body === b.name && c.observable === 'pos.x');
        const last = end?.target ?? b.pos0[0] + scene.duration * b.vel0[0];
        for (const x of [b.pos0[0] - b.boundingRadius, last + b.boundingRadius]) {
          const [, y, z] = b.pos0;
          const clip = k => x * m[k] + y * m[k + 4] + z * m[k + 8] + m[k + 12];
          assert.ok(Math.max(Math.abs(clip(0)), Math.abs(clip(1))) < 0.96 * clip(3), b.name);
        }
      }
    }
  }
});

test('Small moving subjects stay visible when the platform spans hundreds of diameters', () => {
  const file = 'examples/marble_conveyor.json';
  const scn = new ScenarioData(JSON.parse(readFileSync(file)), file);
  const [cam, overview] = computeScenarioCameras(scn);
  assert.equal(cam.name, 'Follow Detail');
  assert.equal(overview.name, 'Overview');
  const subject = scn.bodies[cam.follow.index];
  assert.equal(subject.motion, 'dynamic');
  assert.deepEqual(cam.follow.origin, subject.pos0);
  assert.ok(cam.showSpin && cam.distance <= 12 * subject.boundingRadius);
});

test('Contact-supported chains have room to swing and unanchored arrays fit the near corners', () => {
  function load(name) {
    const file = 'examples/' + name + '.json';
    const scn = new ScenarioData(JSON.parse(readFileSync(file)), file);
    const [cam] = computeScenarioCameras(scn);
    const { viewProj: m } = computeCameraMatrices(cam, 1.5);
    const inside = (p, radius) => {
      for (const k of [0, 1]) {
        const c = i => m[i] * p[0] + m[i+4] * p[1] + m[i+8] * p[2] + m[i+12];
        const side = c(k) >= 0 ? 1 : -1;
        const normal = [0, 4, 8].map(j => m[j+3] - side*m[j+k]);
        assert.ok(c(3) - Math.abs(c(k)) > radius*Math.hypot(...normal), name + ' at ' + p);
      }
    };
    return { scn, inside };
  }
  const { scn, inside } = load('heavy_tip_torus_chain');
  const tip = scn.bodies.at(-1);
  inside(tip.pos0, tip.boundingRadius);
  inside([0, 0, 0.1], tip.boundingRadius);
  inside([-tip.pos0[0], 0, tip.pos0[2]], tip.boundingRadius);

  for (const name of ['linked_rings_chain', 'gyroid_interlock_array_64']) {
    const { scn, inside } = load(name);
    for (const b of scn.bodies) inside(b.pos0, b.boundingRadius);
  }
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
