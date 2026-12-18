import assert from 'node:assert/strict';
import test from 'node:test';
import { cameraRay, pickBody } from '../src/core/picking.js';
import { ScenarioData } from '../src/core/scenario.js';
import { initWebGPU } from '../src/gpu/device.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { computeScenarioCameras, GpuSdfRenderer } from '../src/gpu/renderer.js';

function renderTarget(device, renderer, camera) {
  const size = 128;
  const texture = device.createTexture({
    size: [size, size], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const buffer = device.createBuffer({
    size: 4 * size * size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  async function capture() {
    renderer.render(texture.createView(), size, size, camera);
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 4 * size }, [size, size]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const rgba = new Uint8Array(buffer.getMappedRange().slice(0));
    buffer.unmap();
    return rgba;
  }
  return { capture, destroy() { buffer.destroy(); texture.destroy(); } };
}

test('The async live view and the synchronous recorder draw identical frames', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'renderer', dt: 1 / 120, duration: 0.5, output_hz: 4,
    demo: { show_spin: true }, gravity: [0, 0, 0], checks: [],
    bodies: [{ name: 'ball', shape: { type: 'sphere', r: 0.1 }, motion: 'dynamic', mass: 1, pos: [0, 0, 0] }],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  const [camera] = computeScenarioCameras(scene);
  async function draw(renderer) {
    const target = renderTarget(device, renderer, camera);
    try {
      renderer.showContacts = true;
      return await target.capture();
    } finally {
      target.destroy();
      renderer.destroy();
    }
  }
  try {
    const recorded = await draw(new GpuSdfRenderer(device, engine));
    const live = await draw(await GpuSdfRenderer.create(device, engine));
    assert.deepEqual(live, recorded);
    assert.equal(engine.stepIndex, 0);
    assert.equal(engine.onBuffersRebuilt, null);
  } finally {
    engine.destroy();
  }
});

test('Spin marks follow the material of a turning sphere and toggle on a paused frame', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'spin', dt: 1 / 120, duration: 0.25, output_hz: 4,
    demo: { show_spin: true }, gravity: [0, 0, 0], checks: [],
    bodies: [{ name: 'ball', shape: { type: 'sphere', r: 0.1 }, motion: 'dynamic', mass: 1,
      pos: [0, 0, 0], omega: [0, 0, 2 * Math.PI] }],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  const renderer = new GpuSdfRenderer(device, engine);
  const [camera] = computeScenarioCameras(scene);
  const target = renderTarget(device, renderer, camera);
  async function capture() {
    const rgba = await target.capture();
    // The stripe is white against a saturated background. Track its
    // position without depending on exact colour values across GPUs.
    const white = new Set();
    for (let i = 0; i < rgba.length; i += 4) {
      if (Math.min(rgba[i], rgba[i + 1], rgba[i + 2]) > 180) white.add(i);
    }
    return white;
  }
  try {
    assert.equal(renderer.showSpin, true);
    const marked = await capture();
    renderer.showSpin = false;
    const plain = await capture();
    renderer.showSpin = true;
    assert.deepEqual(await capture(), marked);
    assert.equal(engine.stepIndex, 0);
    await engine.stepBatch(scene.stepsPerFrame);
    const turned = await capture();
    assert.ok([...marked].some(i => !plain.has(i) && !turned.has(i)));
    assert.ok([...turned].some(i => !marked.has(i)));
  } finally {
    target.destroy();
    renderer.destroy();
    engine.destroy();
  }
});

test('Distant cameras keep the same projected body before and after a step', async () => {
  const { device } = await initWebGPU();
  async function images(origin) {
    const world = p => origin.map((x, k) => x + p[k]);
    const scene = new ScenarioData({
      format: 'sdp-scenario-2', id: 'distant_camera', dt: 1 / 240, duration: 0.5, output_hz: 4,
      gravity: [0, 0, 0], checks: [], demo: { show_spin: true },
      bodies: [{ name: 'ball', shape: { type: 'sphere', r: 0.012 }, motion: 'dynamic', mass: 1,
        pos: world([0.001, -0.002, 0.003]), vel: [0.024, 0, 0], omega: [0, 0, 4] }],
    });
    const engine = await GpuSdfEngine.create(device, scene);
    const renderer = await GpuSdfRenderer.create(device, engine);
    const camera = { eye: world([0, -0.055, 0.038]), target: world([0.003, 0, 0]),
      near: 0.001, far: 1, up: [0, 0, 1], fovY: Math.PI / 6 };
    const target = renderTarget(device, renderer, camera);
    try {
      const initial = await target.capture();
      await engine.stepBatch(scene.stepsPerFrame);
      const next = await target.capture();
      camera.follow = { origin: scene.bodies[0].pos0, index: 0 };
      const following = await target.capture();
      camera.cutaway = true;
      return [initial, next, following, await target.capture()];
    } finally {
      target.destroy();
      renderer.destroy();
      engine.destroy();
    }
  }
  const near = await images([0, 0, 0]);
  const far = await images([100000, -100000, 100000]);
  assert.notDeepEqual(near[0], near[1]);
  assert.notDeepEqual(near[1], near[2]);
  assert.notDeepEqual(near[2], near[3]);
  for (let i = 0; i < near.length; i++) {
    // Allow a few silhouette pixels and one-byte rounding differences.
    let changed = 0;
    for (let j = 0; j < near[i].length; j++) {
      if (Math.abs(near[i][j] - far[i][j]) > 1) changed++;
    }
    assert.ok(changed < near[i].length * 0.005, `frame ${i} differs in ${changed} channels`);
  }
});

test('A cutaway exposes the interior and picks it through an occluding wall', async () => {
  const { device } = await initWebGPU();
  const scene = new ScenarioData({
    format: 'sdp-scenario-2', id: 'section', dt: 1 / 240, duration: 1, output_hz: 4,
    gravity: [0, 0, 0], checks: [], demo: { show_spin: true },
    bodies: [
      { name: 'screen', shape: { type: 'box', half: [0.15, 0.01, 0.15] },
        motion: 'static', pos: [0, -0.12, 0] },
      { name: 'rotor', shape: { type: 'sphere', r: 0.08 }, motion: 'dynamic', mass: 1, pos: [0, 0, 0] },
    ],
  });
  const engine = await GpuSdfEngine.create(device, scene);
  const renderer = new GpuSdfRenderer(device, engine);
  const camera = { eye: [0, -0.34, 0], target: [0, 0, 0],
    near: 0.001, far: 1, up: [0, 0, 1], fovY: Math.PI / 4 };
  const target = renderTarget(device, renderer, camera);
  try {
    const { poses } = await engine.readState();
    const pick = () => pickBody(scene, poses, cameraRay(camera, 0.25, -0.15, 1));
    assert.equal(pick().name, 'screen');
    const outside = await target.capture();
    camera.cutaway = true;
    const hit = pick();
    assert.equal(hit.name, 'rotor');
    assert.ok(Math.abs(hit.point[1]) < 1e-7);
    assert.ok(Math.hypot(...hit.anchor) < 0.06);
    const section = await target.capture();
    // The rotor has a stronger colour than the grey wall. Check
    // the same off-centre pixel where the ray reached the interior.
    const p = 4 * (73 * 128 + 80);
    const saturation = rgba => {
      const rgb = rgba.subarray(p, p + 3);
      return Math.max(...rgb) - Math.min(...rgb);
    };
    assert.ok(saturation(section) > saturation(outside) + 60);
    camera.cutaway = false;
    assert.deepEqual(await target.capture(), outside);
    assert.equal(engine.stepIndex, 0);
  } finally {
    target.destroy();
    renderer.destroy();
    engine.destroy();
  }
});
