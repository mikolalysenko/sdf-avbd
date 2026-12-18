// Stage 4: interactive grab handle (picking, pulling, flinging) and free shape coordinates (squeeze toy, sprung lander).

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import crypto from 'node:crypto';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { ballisticVelocity, cameraRay, pickBody, bodyPoseFromReadback } from '../src/core/picking.js';

const ENGINE_OPTS = { deviceName: 'test', hasTimestampQuery: false, enableSleeping: false };

function tableScene() {
  return {
    format: 'sdp-scenario-2',
    id: 'grab_table',
    title: 'Grab test table',
    dt: 1.0 / 360.0,
    duration: 2.0,
    output_hz: 60,
    gravity: [0, 0, -9.81],
    bodies: [
      { name: 'floor', motion: 'static', shape: { type: 'box', half: [1.0, 1.0, 0.05] }, pos: [0, 0, -0.05], mu: 0.6 },
      { name: 'ball', motion: 'dynamic', shape: { type: 'sphere', r: 0.05 }, pos: [0, 0, 0.05], density: 800, mu: 0.5 },
      { name: 'block', motion: 'dynamic', shape: { type: 'box', half: [0.05, 0.04, 0.03], round: 0.004 }, pos: [0.3, 0, 0.03], density: 600, mu: 0.5 },
    ],
  };
}

const CAM = { eye: [0, -1.0, 0.3], target: [0, 0, 0.05], up: [0, 0, 1], fovY: (42 * Math.PI) / 180 };

/** NDC coordinates of a world point for CAM (inverse of cameraRay). */
function projectToNdc(cam, p, aspect) {
  const mid = cameraRay(cam, 0, 0, aspect);
  const right = cameraRay(cam, 1, 0, aspect);
  const upR = cameraRay(cam, 0, 1, aspect);
  const f = mid.forward;
  const th = Math.tan(0.5 * cam.fovY);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sAxis = right.dir.map((c, i) => c * (1 / dot(right.dir, f)) - f[i]).map((c) => c / (th * aspect));
  const uAxis = upR.dir.map((c, i) => c * (1 / dot(upR.dir, f)) - f[i]).map((c) => c / th);
  const v = [p[0] - cam.eye[0], p[1] - cam.eye[1], p[2] - cam.eye[2]];
  const z = dot(v, f);
  return [dot(v, sAxis) / (z * th * aspect), dot(v, uAxis) / (z * th)];
}

test('Stage 4: picking returns the first SDF surface along the pointer ray', async () => {
  const gpu = await initWebGPU();
  const scn = new ScenarioData(tableScene(), 'grab_table');
  const eng = new GpuSdfEngine(gpu.device, scn, ENGINE_OPTS);
  const { poses } = await eng.readState();
  const aspect = 1.5;

  const hitBall = pickBody(scn, poses, cameraRay(CAM, 0, 0, aspect));
  assert.ok(hitBall, 'ray through the view centre hits something');
  assert.equal(hitBall.name, 'ball');
  assert.equal(hitBall.dynamic, true);
  const dBall = Math.hypot(hitBall.point[0], hitBall.point[1], hitBall.point[2] - 0.05);
  assert.ok(Math.abs(dBall - 0.05) < 5e-4, `hit point lies on the ball surface (|p - c| = ${dBall})`);
  assert.ok(Math.hypot(...hitBall.anchor) > 0.049 && Math.hypot(...hitBall.anchor) < 0.051, 'anchor is the hit point in the body frame');

  const [bx, by] = projectToNdc(CAM, [0.3, 0, 0.03], aspect);
  const hitBlock = pickBody(scn, poses, cameraRay(CAM, bx, by, aspect));
  assert.equal(hitBlock?.name, 'block');

  const [fx, fy] = projectToNdc(CAM, [-0.4, 0.2, 0.0], aspect);
  const hitFloor = pickBody(scn, poses, cameraRay(CAM, fx, fy, aspect));
  assert.equal(hitFloor?.name, 'floor');
  assert.equal(hitFloor.dynamic, false);
  assert.ok(Math.abs(hitFloor.point[2]) < 1e-3, 'floor hit lies on its top face');

  assert.equal(pickBody(scn, poses, cameraRay(CAM, 0, 0.95, aspect)), null, 'a ray into the sky hits nothing');
  eng.destroy();
});

test('Stage 4: the shoot-mode launcher aims a ballistic arc that lands on the target', () => {
  const g = [0, 0, -9.81];
  const fly = (o, v, t) => [0, 1, 2].map((k) => o[k] + v[k] * t + 0.5 * g[k] * t * t);
  for (const [o, target, speed] of [
    [[3, -5, 3], [0.3, 0.1, 0.2], 12],
    [[0, 0, 0], [8, 2, -1], 15],
    [[-20, 4, 10], [1, -1, 0.4], 25],
  ]) {
    const v = ballisticVelocity(o, target, speed, g);
    assert.ok(Math.abs(Math.hypot(...v) - speed) < 1e-9, 'launch speed kept');
    const R = Math.hypot(target[0] - o[0], target[1] - o[1]);
    const p = fly(o, v, R / Math.hypot(v[0], v[1]));
    assert.ok(Math.hypot(p[0] - target[0], p[1] - target[1], p[2] - target[2]) < 1e-6, `lands on ${target} (got ${p})`);
    // the flatter of the two arcs: it climbs less than the steep one would
    assert.ok(v[2] / Math.hypot(v[0], v[1]) < 1.0 + Math.abs(target[2] - o[2]) / R, 'flat arc');
  }
  // out of reach: the arc of furthest reach, still toward the target and at the given speed
  const v = ballisticVelocity([0, 0, 0], [100, 0, 0], 5, g);
  assert.ok(Math.abs(Math.hypot(...v) - 5) < 1e-9 && v[0] > 0 && Math.abs(v[1]) < 1e-12 && Math.abs(v[0] - v[2]) < 1e-9);
});

test('Stage 4: grab handle pulls a body to the target, holds its weight, and releasing flings it', async () => {
  const gpu = await initWebGPU();
  const scn = new ScenarioData(tableScene(), 'grab_table');
  const eng = new GpuSdfEngine(gpu.device, scn, { ...ENGINE_OPTS, enableGrab: true });
  const ball = scn.bodies.findIndex((b) => b.name === 'ball');
  const block = scn.bodies.findIndex((b) => b.name === 'block');

  // hold: the ball is lifted off the floor and hangs at the target
  const target = [0.1, 0.15, 0.3];
  eng.setGrab({ body: ball, anchor: [0, 0, 0], target });
  await eng.stepBatch(360);
  let st = await eng.readState();
  let p = bodyPoseFromReadback(st.poses, ball).pos;
  const err = Math.hypot(p[0] - target[0], p[1] - target[1], p[2] - target[2]);
  assert.ok(err < 2e-3, `ball hangs at the target (error ${err} m)`);
  const speed = Math.hypot(st.vels[ball * 12], st.vels[ball * 12 + 1], st.vels[ball * 12 + 2]);
  assert.ok(speed < 0.02, `ball is at rest in the handle (speed ${speed} m/s)`);
  const pb = bodyPoseFromReadback(st.poses, block).pos;
  assert.ok(Math.hypot(pb[0] - 0.3, pb[1]) < 2e-3, 'the body that was not grabbed stays where it was');

  // drag at 1 m/s along +x, then let go
  const v = 1.0;
  for (let k = 0; k < 20; k++) {
    eng.setGrab({ body: ball, anchor: [0, 0, 0], target: [target[0] + v * (k + 1) * 6 * scn.dt, target[1], target[2]] });
    await eng.stepBatch(6);
  }
  eng.setGrab(null);
  st = await eng.readState();
  const vx0 = st.vels[ball * 12];
  const x0 = bodyPoseFromReadback(st.poses, ball).pos[0];
  assert.ok(vx0 > 0.7 * v && vx0 < 1.3 * v, `ball leaves the handle at about the drag speed (vx = ${vx0})`);
  await eng.stepBatch(36);
  st = await eng.readState();
  const x1 = bodyPoseFromReadback(st.poses, ball).pos[0];
  const z1 = bodyPoseFromReadback(st.poses, ball).pos[2];
  assert.ok(x1 - x0 > 0.07, `released ball keeps flying (${x1 - x0} m in 0.1 s)`);
  assert.ok(z1 < target[2] - 0.03, 'released ball falls under gravity');
  eng.destroy();
});

test('Launcher poses and grab targets retain millimeter offsets in a distant scene', async () => {
  const { device } = await initWebGPU();
  const raw = tableScene();
  const origin = [100000, -100000, 100000];
  raw.bodies = [{ ...raw.bodies[1], pos: origin }];
  const engine = await GpuSdfEngine.create(device, new ScenarioData(raw), { ...ENGINE_OPTS, enableGrab: true });
  const shifted = d => origin.map((v, k) => v + d[k]);
  const error = (pos, target) => Math.hypot(...target.map((x, k) => pos[k] - x));
  try {
    // The f32 spacing at this distance is 7.8125 mm. The first move
    // stays inside one cell and the second crosses a rounding boundary.
    const launch = shifted([0.00125, -0.00075, 0.002625]);
    engine.setBodyStates([{ body: 0, pos: launch }]);
    const placed = bodyPoseFromReadback((await engine.readState()).poses, 0);
    const target = shifted([-0.0031, 0.01115, 0.0024]);
    engine.setGrab({ body: 0, anchor: [0, 0, 0], target });
    await engine.stepBatch(360);
    const held = bodyPoseFromReadback((await engine.readState()).poses, 0);
    const a = error(placed.pos, launch), b = error(held.pos, target);
    assert.ok(a < 1e-8 && b < 1e-5, `launcher error ${a} m, handle error ${b} m`);
    engine.setGrab(null);
    await engine.stepBatch(36);
    const free = bodyPoseFromReadback((await engine.readState()).poses, 0);
    assert.ok(free.pos[2] < held.pos[2] - 0.04, 'released the distant body');
  } finally {
    engine.destroy();
  }
});

test('A rigid batch keeps the work of the grab while the departing contact is still in the graph', async () => {
  const { device } = await initWebGPU();
  const raw = tableScene();
  for (let i = 0; i < 62; ++i) {
    const pos = [0.15 * (i % 8) - 0.6, -0.12 * (1 + (i >> 3)), 0.05];
    raw.bodies.push({ ...raw.bodies[1], name: 'other' + i, pos });
  }
  const scene = new ScenarioData(raw);
  const engine = await GpuSdfEngine.create(device, scene, { ...ENGINE_OPTS, enableGrab: true });
  try {
    assert.ok(engine.multiLaneRigid);
    const i = scene.byName.get('ball').gpuIndex;
    engine.setGrab({ body: i, anchor: [0, 0, 0], target: [0.1, 0.15, 0.3] });
    await engine.stepBatch(scene.stepsPerFrame);
    const { poses, vels } = await engine.readState();
    const z = bodyPoseFromReadback(poses, i).pos[2];
    assert.ok(z > 0.07 && vels[12*i + 2] > 1, `height ${z}, vertical speed ${vels[12*i + 2]}`);
  } finally {
    engine.destroy();
  }
});

test('Stage 4: the grab option is off by default and then changes no shader', async () => {
  const gpu = await initWebGPU();
  const dev = gpu.device;
  const orig = dev.createShaderModule.bind(dev);
  const hashRun = (opts) => {
    const h = crypto.createHash('sha256');
    let grabText = false;
    dev.createShaderModule = (d) => {
      h.update(d.code);
      if (d.code.includes('Interactive grab handle')) grabText = true;
      return orig(d);
    };
    const scn = new ScenarioData(tableScene(), 'grab_table');
    const eng = new GpuSdfEngine(dev, scn, opts);
    dev.createShaderModule = orig;
    return { eng, digest: h.digest('hex'), grabText };
  };
  const a = hashRun(ENGINE_OPTS);
  const b = hashRun({ ...ENGINE_OPTS, enableGrab: false });
  const c = hashRun({ ...ENGINE_OPTS, enableGrab: true });
  assert.equal(a.grabText, false, 'default engine emits no grab code');
  assert.equal(a.digest, b.digest);
  assert.equal(c.grabText, true);
  assert.throws(() => a.eng.setGrab({ body: 1, anchor: [0, 0, 0], target: [0, 0, 1] }), /enableGrab/);
  a.eng.destroy();
  b.eng.destroy();
  c.eng.destroy();
});

test('Stage 4: squeeze toy eyes follow the squash through contact (unilateral coupling on shape coordinates)', async () => {
  const gpu = await initWebGPU();
  const raw = JSON.parse(fs.readFileSync(new URL('../examples/squeeze_toy.json', import.meta.url), 'utf8'));
  const scn = new ScenarioData(raw, 'squeeze_toy');
  assert.equal(scn.hasFreeParam, true);
  const eng = new GpuSdfEngine(gpu.device, scn, ENGINE_OPTS);
  const toy = scn.bodies.findIndex((b) => b.name === 'toy');
  const eyeCoupling = raw.joints.find((j) => j.type === 'coord_coupling' && j.terms[0].coord === 1);
  const w0 = eyeCoupling.terms[1].weight;
  let worst = 0.0;
  let sMax = [0, 0, 0];
  for (let k = 0; k < 30; k++) {
    await eng.stepBatch(6);
    const { poses } = await eng.readState();
    const s = bodyPoseFromReadback(poses, toy).s;
    const want = Math.min(1, Math.max(0, -w0 * s[0]));
    if (want > 0.02) worst = Math.max(worst, Math.abs(s[1] - want));
    sMax = sMax.map((m, i) => Math.max(m, s[i]));
  }
  assert.ok(sMax[0] > 0.25, `jaws pinch the belly (s0 max ${sMax[0]})`);
  assert.ok(sMax[1] > 0.7 && sMax[2] > 0.5, `eyes and ears slide out (s1 max ${sMax[1]}, s2 max ${sMax[2]})`);
  assert.ok(worst < 0.03, `eye coordinate tracks the squash while it pushes the marble (worst error ${worst})`);
  eng.destroy();
});

test('Stage 4: pressing the sandbox squeeze toy down with the grab handle pops its eyes and ears', async () => {
  const gpu = await initWebGPU();
  const raw = JSON.parse(fs.readFileSync(new URL('../examples/toy_box.json', import.meta.url), 'utf8'));
  raw.bodies = raw.bodies.filter((b) => b.name !== 'weight'); // the scripted weight would do the squeezing for us
  const scn = new ScenarioData(raw, 'toy_box_no_weight');
  const eng = new GpuSdfEngine(gpu.device, scn, { ...ENGINE_OPTS, enableGrab: true });
  const toy = scn.bodies.findIndex((b) => b.name === 'squeezy');
  await eng.stepBatch(180);
  let pose = bodyPoseFromReadback((await eng.readState()).poses, toy);
  assert.ok(pose.s[2] < 0.05, `ears are in while nothing presses on the toy (s2 = ${pose.s[2]})`);
  const rest = pose.pos;
  // hold the top of the head and push it 7 cm toward the table
  for (let k = 0; k < 6; k++) {
    eng.setGrab({ body: toy, anchor: [0, 0, 0.09], target: [rest[0], rest[1], rest[2] + 0.09 - 0.012 * (k + 1)] });
    await eng.stepBatch(30);
  }
  pose = bodyPoseFromReadback((await eng.readState()).poses, toy);
  assert.ok(pose.s[0] < -0.18, `toy is squashed against the table (s0 = ${pose.s[0]})`);
  assert.ok(pose.s[1] > 0.45 && pose.s[2] > 0.25, `eyes and ears slide out (s1 = ${pose.s[1]}, s2 = ${pose.s[2]})`);
  assert.ok(Math.hypot(pose.pos[0] - rest[0], pose.pos[1] - rest[1]) < 0.01, 'toy stays under the handle');
  eng.setGrab(null);
  await eng.stepBatch(180);
  pose = bodyPoseFromReadback((await eng.readState()).poses, toy);
  assert.ok(pose.s[2] < 0.1 && pose.s[0] > -0.12, `toy springs back when released (s0 = ${pose.s[0]}, s2 = ${pose.s[2]})`);
  eng.destroy();
});

test('Stage 4: a sprung lander dragged across the table keeps its feet on the surface', async () => {
  // Regression: carried witnesses of bodies with shape coordinates did not follow a sliding rounded foot, and the search
  // may not seed a new point next to a loaded one, so the feet sank about 1 mm and stayed there after release.
  const gpu = await initWebGPU();
  const raw = JSON.parse(fs.readFileSync(new URL('../examples/toy_box.json', import.meta.url), 'utf8'));
  raw.bodies = raw.bodies.filter((b) => b.name === 'table' || b.name === 'lander');
  raw.joints = [];
  const scn = new ScenarioData(raw, 'toy_box_lander_only');
  const eng = new GpuSdfEngine(gpu.device, scn, { ...ENGINE_OPTS, enableGrab: true });
  const li = scn.bodies.findIndex((b) => b.name === 'lander');
  const rotate = (q, v) => {
    const [w, x, y, z] = q;
    const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
  };
  // lowest point of each spherical foot (centre at (+-0.046, +-0.046, -0.062 + 0.04 s_k), radius 0.011); the table top is z = 0
  const lowestFoot = async () => {
    const pose = bodyPoseFromReadback((await eng.readState()).poses, li);
    let low = Infinity;
    let k = 0;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      low = Math.min(low, pose.pos[2] + rotate(pose.quat, [sx * 0.046, sy * 0.046, -0.062 + 0.04 * pose.s[k]])[2] - 0.011);
      k++;
    }
    return { low, pose };
  };
  await eng.stepBatch(180);
  let st = await lowestFoot();
  const rest = st.pose.pos;
  assert.ok(Math.abs(st.low) < 5e-5, `feet rest on the table (lowest foot ${st.low} m)`);
  let deepest = 0;
  for (let k = 0; k < 60; k++) {
    const u = Math.min(1, k / 40);
    eng.setGrab({ body: li, anchor: [0, 0, -0.02], target: [rest[0] - 0.14 * u, rest[1] - 0.04 * u, rest[2] - 0.02] });
    await eng.stepBatch(12);
    st = await lowestFoot();
    deepest = Math.min(deepest, st.low);
  }
  assert.ok(st.pose.pos[0] < rest[0] - 0.1, `lander follows the handle (x = ${st.pose.pos[0]})`);
  eng.setGrab(null);
  await eng.stepBatch(180);
  st = await lowestFoot();
  deepest = Math.min(deepest, st.low);
  assert.ok(deepest > -1.5e-4, `feet stay on the table surface while sliding (deepest ${deepest} m)`);
  assert.ok(Math.abs(st.low) < 1e-4, `feet rest on the surface after release (lowest foot ${st.low} m)`);
  eng.destroy();
});

test('Stage 4: sprung lander legs settle at different lengths and a bottomed-out leg does not kick the hull', async () => {
  const gpu = await initWebGPU();
  const raw = JSON.parse(fs.readFileSync(new URL('../examples/sprung_lander.json', import.meta.url), 'utf8'));
  // drop from higher so the legs on the raised pads hit their stops
  for (const b of raw.bodies) if (b.name.startsWith('lander_')) b.pos[2] += 0.04;
  const scn = new ScenarioData(raw, 'sprung_lander_high_drop');
  const eng = new GpuSdfEngine(gpu.device, scn, ENGINE_OPTS);
  const lander = scn.bodies.findIndex((b) => b.name === 'lander_sprung');
  let sMax = 0.0;
  let wMax = 0.0;
  let st = null;
  for (let k = 0; k < 90; k++) {
    await eng.stepBatch(6);
    st = await eng.readState();
    const s = bodyPoseFromReadback(st.poses, lander).s;
    sMax = Math.max(sMax, s[1], s[2]);
    wMax = Math.max(wMax, Math.hypot(st.vels[lander * 12 + 4], st.vels[lander * 12 + 5], st.vels[lander * 12 + 6]));
  }
  const pose = bodyPoseFromReadback(st.poses, lander);
  const [qw, qx, qy] = pose.quat;
  const tilt = Math.acos(Math.min(1, Math.max(-1, 1 - 2 * (qx * qx + qy * qy))));
  assert.ok(sMax > 0.95, `a leg reaches its stop on the harder landing (max ${sMax})`);
  assert.ok(wMax < 12.0, `hull is not kicked when a leg bottoms out (peak spin ${wMax} rad/s)`);
  assert.ok(Math.abs(pose.pos[0] + 0.11) < 0.02 && Math.abs(pose.pos[1]) < 0.02, 'lander stays over its pads');
  assert.ok(pose.s[1] - pose.s[0] > 0.25 && pose.s[2] - pose.s[3] > 0.25, `legs on the raised pads are shorter (s = ${pose.s})`);
  assert.ok(tilt < 0.05, `hull settles level (tilt ${tilt} rad)`);
  void qw;
  eng.destroy();
});

test('Stage 4: grab handle holds slender bodies (its spin damper is capped per principal axis)', async () => {
  // A rod 30 times longer than thick has m R^2 / I ~ 800 about its long axis: an explicit damper scaled by m R^2
  // reversed and multiplied that spin every step, so the rod went non-finite a few steps after being picked up.
  const gpu = await initWebGPU();
  const raw = tableScene();
  raw.dt = 1.0 / 240.0;
  raw.bodies.push({ name: 'rod', motion: 'dynamic', shape: { type: 'box', half: [0.15, 0.005, 0.005], round: 0.002 }, pos: [0, 0.4, 0.0052], density: 600, mu: 0.5 });
  const scn = new ScenarioData(raw, 'grab_rod');
  const eng = new GpuSdfEngine(gpu.device, scn, { ...ENGINE_OPTS, enableGrab: true });
  const rod = scn.bodies.findIndex((b) => b.name === 'rod');
  const state = async () => {
    const st = await eng.readState();
    const pose = bodyPoseFromReadback(st.poses, rod);
    const v = [0, 1, 2, 4, 5, 6].map((k) => st.vels[rod * 12 + k]);
    return { pose, speed: Math.hypot(v[0], v[1], v[2]), spin: Math.hypot(v[3], v[4], v[5]), finite: [...pose.pos, ...pose.quat, ...v].every(Number.isFinite) };
  };

  // picked up near one end, off its axis, and lifted
  const anchor = [0.12, 0.004, 0.003];
  const target = [0.12, 0.4, 0.3];
  let spinMax = 0.0;
  for (let k = 0; k < 60; k++) {
    eng.setGrab({ body: rod, anchor, target });
    await eng.stepBatch(6);
    const s = await state();
    assert.ok(s.finite, `rod state stays finite while held (step ${6 * (k + 1)})`);
    spinMax = Math.max(spinMax, s.spin);
  }
  let s = await state();
  assert.ok(spinMax < 60.0, `rod does not spin up in the handle (peak ${spinMax} rad/s)`);
  assert.ok(s.speed < 0.1 && s.spin < 1.0, `rod hangs still (speed ${s.speed} m/s, spin ${s.spin} rad/s)`);
  assert.ok(s.pose.pos[2] > 0.1, `rod is lifted off the table (z ${s.pose.pos[2]} m)`);

  // pressed back onto the table, then let go
  for (let k = 0; k < 40; k++) {
    eng.setGrab({ body: rod, anchor, target: [0.12, 0.4, 0.3 - 0.01 * (k + 1)] });
    await eng.stepBatch(6);
    assert.ok((await state()).finite, 'rod state stays finite while pressed onto the table');
  }
  eng.setGrab(null);
  await eng.stepBatch(240);
  s = await state();
  assert.ok(s.finite && s.pose.pos[2] > 0.0 && s.pose.pos[2] < 0.02 && s.speed < 0.1, `rod lies on the table afterwards (z ${s.pose.pos[2]} m, speed ${s.speed} m/s)`);
  eng.destroy();
});

test('Stage 4: a body held far from its centre of mass hangs still (the servo is sized by the mass the anchor feels)', async () => {
  // A ball on a thin stick, held by the tip of the stick: m r^2 / I is about 50 there. With the servo force sized by
  // the body's mass the anchor's velocity error changed sign and grew every step, and the body buzzed at +-50 rad/s.
  const gpu = await initWebGPU();
  const raw = tableScene();
  raw.dt = 1.0 / 240.0;
  raw.shapes = {
    lollipop: {
      type: 'expr',
      expr: 'let px = x - clamp(x, 0, 0.24); min(hypot(hypot(x, y), z) - 0.04, hypot(hypot(px, y), z) - 0.006)',
      bounds: [0.25, 0.045, 0.045],
    },
  };
  raw.bodies.push({ name: 'lollipop', motion: 'dynamic', shape: 'lollipop', pos: [0, 0.4, 0.0405], density: 600, mu: 0.5 });
  const scn = new ScenarioData(raw, 'grab_lollipop');
  const eng = new GpuSdfEngine(gpu.device, scn, { ...ENGINE_OPTS, enableGrab: true });
  const bi = scn.bodies.findIndex((b) => b.name === 'lollipop');
  const anchor = [0.24, 0, 0];
  const target = [0.24, 0.4, 0.35];
  eng.setGrab({ body: bi, anchor, target });
  await eng.stepBatch(480);
  // consecutive single steps: a per-step alternation would hide from a readback every few steps
  let spinMax = 0.0;
  let errMax = 0.0;
  for (let k = 0; k < 8; k++) {
    await eng.stepBatch(1);
    const st = await eng.readState();
    const pose = bodyPoseFromReadback(st.poses, bi);
    const w = [4, 5, 6].map((j) => st.vels[bi * 12 + j]);
    assert.ok([...pose.pos, ...pose.quat, ...w].every(Number.isFinite), 'state stays finite');
    spinMax = Math.max(spinMax, Math.hypot(...w));
    // world position of the anchor (quat is w, x, y, z)
    const [qw, qx, qy, qz] = pose.quat;
    const t = [2 * (qy * anchor[2] - qz * anchor[1]), 2 * (qz * anchor[0] - qx * anchor[2]), 2 * (qx * anchor[1] - qy * anchor[0])];
    const r = [anchor[0] + qw * t[0] + (qy * t[2] - qz * t[1]), anchor[1] + qw * t[1] + (qz * t[0] - qx * t[2]), anchor[2] + qw * t[2] + (qx * t[1] - qy * t[0])];
    errMax = Math.max(errMax, Math.hypot(pose.pos[0] + r[0] - target[0], pose.pos[1] + r[1] - target[1], pose.pos[2] + r[2] - target[2]));
  }
  assert.ok(spinMax < 2.0, `held by the tip of its stick the body does not buzz (peak spin ${spinMax} rad/s over 8 consecutive steps)`);
  assert.ok(errMax < 0.02, `the tip of the stick is at the handle (error ${errMax} m)`);
  const st = await eng.readState();
  const pose = bodyPoseFromReadback(st.poses, bi);
  assert.ok(pose.pos[2] < target[2] - 0.15, `the ball hangs below the handle (ball z ${pose.pos[2]} m, handle z ${target[2]} m)`);
  eng.destroy();
});
