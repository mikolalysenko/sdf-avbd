// Shared-Kernel Live WebGPU Browser Visualizer (`web/demo/app.js`, served at `demo/app.js`).
// Every URL here is relative, so the page works at a site root (`npm start`) and under a path (GitHub Pages).
// Runs the exact same ES modules & WGSL shaders (`ScenarioData`, `GpuSdfEngine`, `GpuSdfRenderer`) as `./sdf-sim`.

import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { GpuSdfRenderer, computeScenarioCameras } from '../src/gpu/renderer.js';
import { ballisticVelocity, cameraRay, pickBody } from '../src/core/picking.js';

const SITE_ROOT = new URL('../', import.meta.url); // the directory that holds demo/, src/, scenarios/, examples/, data/

const $ = (id) => document.getElementById(id);
const canvas = $('viewport');
const sceneSelect = $('scene-select');
const camSelect = $('camera-select');
const btnPlay = $('btn-play');
const btnStep = $('btn-step');
const btnReset = $('btn-reset');
const fileInput = $('file-input');
const speedSelect = $('speed-select');
const chkContacts = $('chk-contacts');
const chkJoints = $('chk-joints');

const elTitle = $('scene-title');
const elTime = $('st-time');
const elStepMs = $('st-step-ms');
const elBodies = $('st-bodies');
const elContacts = $('st-contacts');
const elShapes = $('st-shapes');
const elGpu = $('st-gpu');
const elBuildBadge = $('build-badge');
const elBuildRev = $('build-rev');
const elReloadToast = $('reload-toast');
const elNewRev = $('new-rev');
const btnReloadNow = $('btn-reload-now');
const elError = $('error-banner');
const elGrab = $('grab-status');
const chkShoot = $('chk-shoot');
const shootSpeed = $('shoot-speed');
const elShootRow = $('shoot-row');
const elShots = $('st-shots');

let gpu = null;
let ctx = null;
let canvasFormat = 'bgra8unorm';
let engine = null;
let renderer = null;
let sceneRequest = 0;
let presets = [];
let camera = null;
let isPlaying = false;
let steppingBusy = false;
let buildPoll = 0;
let currentBuildCommit = null;
let lastFrameWall = performance.now();
let simAccum = 0.0;
let smoothStepMs = 0.0;

// Grab-and-fling: a press on a dynamic body picks it (one pose readback, CPU ray trace against the scene's SDFs) and pulls
// the picked point toward the pointer with a spring handle the GPU predictor applies; letting go leaves the body its velocity.
let pendingPick = null; // {x, y} canvas client coordinates of a press waiting for the pick
let pickBusy = false;
let grab = null; // {body, anchor, depth, name}
let pointer = { x: 0, y: 0, down: false };
let dragMode = null; // 'orbit' | 'pan' | 'pick' | 'grab' | 'shoot'

// Launcher: scenes may park dynamic bodies named ammo_* out of view. In shoot mode a press fires the next one from the
// camera along the pointer ray (engine.setBodyStates), holding the button keeps firing, and once every ammo body has
// flown the oldest are fired again.
let ammo = []; // GPU indices of the ammo bodies
let ammoNext = 0;
let shotsFired = 0;
let autoFireTimer = null;
const AUTO_FIRE_MS = 90;

// Read-only handle for the browser console and automated checks of the page.
window.sdfDemo = {
  get engine() { return engine; },
  get camera() { return camera; },
  get grab() { return grab; },
  get isPlaying() { return isPlaying; },
  get busy() { return steppingBusy || pickBusy; },
  get shots() { return shotsFired; },
  get ammo() { return ammo.length; },
  /** Fire one ammo body through the canvas point (ndcX, ndcY) in [-1, 1]; speed in m/s (default: the HUD value). */
  fire(ndcX = 0, ndcY = 0, speed) {
    if (!camera) return false;
    const rect = canvas.getBoundingClientRect();
    return fireShot(cameraRay(camera, ndcX, ndcY, Math.max(rect.width, 1) / Math.max(rect.height, 1)), speed);
  },
};

function fireShot(ray, speedIn) {
  if (!engine || ammo.length === 0) return false;
  const speed = Number(speedIn ?? shootSpeed?.value ?? 12);
  const body = ammo[ammoNext];
  ammoNext = (ammoNext + 1) % ammo.length;
  const b = engine.scenario.bodies[body];
  // start just in front of the camera, clear of the near plane, and spin it a little
  const r0 = 2.0 * b.boundingRadius + camera.near;
  const pos = [0, 1, 2].map((k) => ray.origin[k] + r0 * ray.dir[k]);
  const u = [Math.random(), Math.random(), Math.random()];
  const quat = [
    Math.sqrt(1 - u[0]) * Math.sin(2 * Math.PI * u[1]),
    Math.sqrt(1 - u[0]) * Math.cos(2 * Math.PI * u[1]),
    Math.sqrt(u[0]) * Math.sin(2 * Math.PI * u[2]),
    Math.sqrt(u[0]) * Math.cos(2 * Math.PI * u[2]),
  ];
  const omega = [0, 1, 2].map(() => (Math.random() - 0.5) * 8.0);
  // land where the cursor points: aim at the ray's crossing of the pile-top plane on a ballistic arc
  // (straight along the ray when it never comes down to that plane)
  let vel = ray.dir.map((d) => d * speed);
  const aimZ = Number(engine.scenario.raw?.demo?.aim_z ?? 0);
  if (ray.dir[2] < -1e-3 && pos[2] > aimZ) {
    const tHit = (aimZ - ray.origin[2]) / ray.dir[2];
    const target = [0, 1, 2].map((k) => ray.origin[k] + tHit * ray.dir[k]);
    vel = ballisticVelocity(pos, target, speed, engine.scenario.gravity);
  }
  engine.setBodyStates([{ body, pos, quat, vel, omega }]);
  shotsFired++;
  if (elShots) elShots.textContent = `${shotsFired.toLocaleString()} (${ammo.length} ammo)`;
  if (!isPlaying) setPlaying(true);
  return true;
}

function stopAutoFire() {
  if (autoFireTimer) clearInterval(autoFireTimer);
  autoFireTimer = null;
}

function showError(msg) {
  elError.textContent = msg;
  elError.classList.remove('hidden');
  console.error(msg);
}

function syncCameraEye() {
  if (!camera) return;
  const { target, distance, azimuth, elevation } = camera;
  camera.eye = [
    target[0] + distance * Math.cos(elevation) * Math.cos(azimuth),
    target[1] + distance * Math.cos(elevation) * Math.sin(azimuth),
    target[2] + distance * Math.sin(elevation),
  ];
  camera.near = Math.max(distance * 0.0015, 1e-5);
  camera.far = Math.max(distance * 30.0, 50.0);
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function pointerRay(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
  const ndcY = 1 - ((clientY - rect.top) / Math.max(rect.height, 1)) * 2;
  return cameraRay(camera, ndcX, ndcY, Math.max(rect.width, 1) / Math.max(rect.height, 1));
}

function setGrabStatus(text) {
  if (!elGrab) return;
  elGrab.textContent = text ?? '';
  elGrab.classList.toggle('hidden', !text);
}

function releaseGrab() {
  if (grab && engine) engine.setGrab(null);
  grab = null;
  pendingPick = null;
  canvas.style.cursor = '';
  setGrabStatus(null);
}

/** World point under the pointer on the plane through the grab depth that faces the camera. */
function grabTarget() {
  const ray = pointerRay(pointer.x, pointer.y);
  const t = grab.depth / Math.max(dot(ray.dir, ray.forward), 1e-6);
  return ray.origin.map((o, k) => o + t * ray.dir[k]);
}

async function resolvePick() {
  // called from the frame loop while no step batch is in flight
  const press = pendingPick;
  pickBusy = true;
  try {
    const { poses } = await engine.readState();
    if (pendingPick !== press || !pointer.down) return; // released or superseded while reading back
    const ray = pointerRay(press.x, press.y);
    const hit = pickBody(engine.scenario, poses, ray, { time: engine.simTime });
    pendingPick = null;
    if (hit && hit.dynamic) {
      const depth = dot(hit.point.map((p, k) => p - ray.origin[k]), ray.forward);
      grab = { body: hit.body, anchor: hit.anchor, name: hit.name, depth };
      dragMode = 'grab';
      canvas.style.cursor = 'grabbing';
      setGrabStatus(`Holding ${hit.name}`);
      if (!isPlaying) setPlaying(true);
    } else {
      dragMode = 'orbit';
    }
  } catch (err) {
    pendingPick = null;
    dragMode = 'orbit';
    console.warn('pick failed', err);
  } finally {
    pickBusy = false;
  }
}

function setupOrbitControls() {
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    lastX = e.clientX;
    lastY = e.clientY;
    pointer = { x: e.clientX, y: e.clientY, down: true };
    if (e.button === 2 || e.shiftKey) {
      dragMode = 'pan';
    } else if (e.button === 1 || e.altKey) {
      dragMode = 'orbit';
    } else if (engine && camera && e.button === 0 && chkShoot?.checked && ammo.length > 0) {
      dragMode = 'shoot';
      fireShot(pointerRay(e.clientX, e.clientY));
      stopAutoFire();
      autoFireTimer = setInterval(() => {
        if (dragMode === 'shoot' && pointer.down) fireShot(pointerRay(pointer.x, pointer.y));
        else stopAutoFire();
      }, AUTO_FIRE_MS);
    } else if (engine && camera && e.button === 0) {
      // decide between grabbing a body and orbiting once the pick comes back
      dragMode = 'pick';
      pendingPick = { x: e.clientX, y: e.clientY };
    } else {
      dragMode = 'orbit';
    }
  });
  canvas.addEventListener('pointermove', (e) => {
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    if (!dragMode || !camera) return;
    // while the pick is pending keep the press position: if it turns out to be an orbit, the camera catches up
    if (dragMode === 'pick') return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    if (dragMode === 'orbit') {
      camera.azimuth -= dx * 0.007;
      camera.elevation = Math.max(-1.52, Math.min(1.52, camera.elevation + dy * 0.007));
      syncCameraEye();
    } else if (dragMode === 'pan') {
      const panScale = camera.distance * 0.0014;
      const right = [-Math.sin(camera.azimuth), Math.cos(camera.azimuth), 0];
      const up = [
        -Math.sin(camera.elevation) * Math.cos(camera.azimuth),
        -Math.sin(camera.elevation) * Math.sin(camera.azimuth),
        Math.cos(camera.elevation),
      ];
      for (let k = 0; k < 3; k++) camera.target[k] -= (right[k] * dx - up[k] * dy) * panScale;
      syncCameraEye();
    }
    // 'grab' is applied once per frame in the frame loop
  });
  const endDrag = () => {
    pointer.down = false;
    dragMode = null;
    stopAutoFire();
    releaseGrab();
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (!camera) return;
      const factor = Math.exp(e.deltaY * 0.0012);
      if (grab) {
        // while holding a body the wheel pushes it away or pulls it closer
        grab.depth = Math.max(camera.near * 4.0, grab.depth / factor);
        return;
      }
      camera.distance = Math.max(1e-4, Math.min(500.0, camera.distance * factor));
      syncCameraEye();
    },
    { passive: false }
  );
}

async function loadScenarioData(rawJson, sourceLabel, request) {
  if (request !== sceneRequest) return;
  setPlaying(false);
  releaseGrab();
  dragMode = null;
  const scn = new ScenarioData(rawJson, sourceLabel);

  if (renderer) renderer.destroy();
  if (engine) engine.destroy();
  renderer = null;
  engine = null;

  const nextEngine = await GpuSdfEngine.create(gpu.device, scn, {
    deviceName: gpu.deviceName,
    hasTimestampQuery: false,
    enableSleeping: false,
    enableGrab: true,
  });
  if (request !== sceneRequest) {
    nextEngine.destroy();
    return;
  }
  engine = nextEngine;
  renderer = new GpuSdfRenderer(gpu.device, engine, canvasFormat);

  presets = computeScenarioCameras(scn);
  camSelect.innerHTML = '';
  presets.forEach((p, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = p.name;
    camSelect.appendChild(opt);
  });
  camera = structuredClone(presets[0]);
  syncCameraEye();

  elTitle.textContent = scn.title;
  elBodies.textContent = `${scn.numBodies.toLocaleString()} (${scn.numDynamic.toLocaleString()})`;
  elShapes.textContent = `${scn.shapeRegistry.shapes.length}`;
  ammo = scn.bodies.filter((b) => b.motion === 'dynamic' && b.name.startsWith('ammo_')).map((b) => b.gpuIndex);
  if (elShootRow) elShootRow.classList.toggle('hidden', ammo.length === 0);
  if (chkShoot) chkShoot.checked = ammo.length > 0 && scn.raw?.demo?.shoot === true;
  // a scene's demo.launch_speed picks the default launch speed (a big bin needs a faster shot to reach across it)
  if (shootSpeed) {
    const want = Number(scn.raw?.demo?.launch_speed ?? 12);
    const opts = [...shootSpeed.options].map((o) => Number(o.value));
    shootSpeed.value = String(opts.reduce((best, v) => (Math.abs(v - want) < Math.abs(best - want) ? v : best), opts[0]));
  }
  resetShots();
  updateHudStats();
}

function resetShots() {
  ammoNext = 0;
  shotsFired = 0;
  if (elShots) elShots.textContent = ammo.length ? `0 (${ammo.length} ammo)` : '-';
  smoothStepMs = 0.0;
  simAccum = 0.0;
}

function setPlaying(on) {
  isPlaying = on;
  simAccum = 0.0;
  btnPlay.textContent = isPlaying ? 'Pause' : 'Play';
  btnPlay.classList.toggle('running', isPlaying);
}

function updateHudStats() {
  if (!engine) return;
  elTime.textContent = `${engine.simTime.toFixed(3)} s`;
  elStepMs.textContent = `${smoothStepMs.toFixed(2)} ms`;
  const pairs = engine.lastActivePairs ?? 0;
  const contacts = engine.lastActiveContacts ?? 0;
  elContacts.textContent = `${pairs.toLocaleString()} / ${contacts.toLocaleString()}`;
}

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(window.innerWidth * dpr));
  const h = Math.max(1, Math.floor(window.innerHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

async function frameLoop(now) {
  const wallDt = Math.min(0.05, Math.max(0.0, (now - lastFrameWall) * 1e-3));
  lastFrameWall = now;

  resizeCanvas();

  if (engine && camera && pendingPick && !pickBusy && !steppingBusy) {
    resolvePick();
  }
  if (engine && camera && grab) {
    engine.setGrab({ body: grab.body, anchor: grab.anchor, target: grabTarget() });
  }

  if (isPlaying && engine && !pickBusy) {
    // Wall time keeps accruing while a batch is still on the GPU: a batch that spans several animation frames is followed
    // by one that catches up, so the demo runs in real time whenever the GPU keeps up. Only when it cannot does the
    // backlog cap (a few frames of sim time) let the demo fall behind instead of queueing ever longer batches.
    // A batch is capped by a time budget of ~1.5 frames (25 ms) at the measured step time: enough for a batch to catch up
    // after one that slipped a frame, while a heavy scene keeps short batches so picks and grabs stay responsive.
    // The backlog is capped at two batches.
    const speed = Number(speedSelect.value || 1.0);
    const dt = engine.scenario.dt;
    const budgetSteps = smoothStepMs > 0 ? Math.max(1, Math.floor(25 / smoothStepMs)) : engine.scenario.numBodies > 20000 ? 2 : 8;
    simAccum = Math.min(simAccum + wallDt * speed, 2 * Math.max(2, budgetSteps) * dt);
    const steps = steppingBusy ? 0 : Math.min(budgetSteps, Math.floor(simAccum / dt));
    if (steps > 0) {
      simAccum -= steps * dt;
      steppingBusy = true;
      const t0 = performance.now();
      engine
        .stepBatch(steps)
        .then(() => {
          const perStep = (performance.now() - t0) / steps;
          smoothStepMs = smoothStepMs === 0 ? perStep : 0.85 * smoothStepMs + 0.15 * perStep;
          updateHudStats();
        })
        .catch((err) => showError(err.message))
        .finally(() => {
          steppingBusy = false;
        });
    }
  }

  if (renderer && camera && ctx) {
    renderer.showContacts = chkContacts.checked;
    renderer.showJoints = chkJoints.checked;
    renderer.render(ctx.getCurrentTexture().createView(), canvas.width, canvas.height, camera);
  }

  requestAnimationFrame(frameLoop);
}

async function pollBuildInfo() {
  try {
    const res = await fetch(new URL('data/build.json', SITE_ROOT), { cache: 'no-store' });
    if (!res.ok) return;
    const info = await res.json();
    if (info.static && buildPoll) { clearInterval(buildPoll); buildPoll = 0; } // a published copy never changes under the page
    if (!currentBuildCommit) {
      currentBuildCommit = info.commit;
      elBuildRev.textContent = info.commit;
      elBuildBadge.title = `${info.commit}: ${info.subject}`;
    } else if (info.commit !== currentBuildCommit) {
      elBuildBadge.classList.add('stale');
      elNewRev.textContent = info.commit;
      elReloadToast.classList.remove('hidden');
    }
  } catch {
    // ignore transient poll errors
  }
}

async function init() {
  if (!navigator.gpu) {
    showError('WebGPU is not available in this browser. Please open in Chrome 113+, Edge, or Safari 18+ with WebGPU enabled.');
    return;
  }

  try {
    gpu = await initWebGPU();
    elGpu.textContent = gpu.deviceName;
    ctx = canvas.getContext('webgpu');
    canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({
      device: gpu.device,
      format: canvasFormat,
      alphaMode: 'opaque',
    });

    setupOrbitControls();

    const scenesRes = await fetch(new URL('data/scenes.json', SITE_ROOT));
    const { scenes } = await scenesRes.json();
    for (const s of scenes) s.url = new URL(s.url, SITE_ROOT).href; // listed relative to the site root
    sceneSelect.innerHTML = '';
    const groups = new Map();
    for (const s of scenes) {
      if (!groups.has(s.group)) {
        const og = document.createElement('optgroup');
        og.label = s.group;
        groups.set(s.group, og);
        sceneSelect.appendChild(og);
      }
      const opt = document.createElement('option');
      opt.value = s.url;
      opt.textContent = `${s.id}`;
      groups.get(s.group).appendChild(opt);
    }

    // Baked grid shapes name their sample files relative to the scenario (dropped files: relative to examples/).
    const fetchRelative = (base) => async (rel) => {
      const r = await fetch(new URL(rel, new URL(base, window.location.href)));
      if (!r.ok) throw new Error(`could not load ${rel} (${r.status})`);
      return r.arrayBuffer();
    };
    const loadUrl = async (url) => {
      const request = ++sceneRequest;
      const r = await fetch(url);
      const j = await r.json();
      await resolveShapeAssets(j, fetchRelative(url));
      await loadScenarioData(j, url, request);
    };

    const urlParams = new URLSearchParams(window.location.search);
    const initialSceneParam = urlParams.get('scene');
    if (initialSceneParam) {
      const match = scenes.find((s) => s.id === initialSceneParam) || scenes.find((s) => s.url.includes(initialSceneParam));
      if (match) sceneSelect.value = match.url;
    }

    if (scenes.length > 0) {
      await loadUrl(sceneSelect.value || scenes[0].url);
      // a link from the scene pages asks for a running scene; without it the scene waits for Play, as before
      if (urlParams.get('play') === '1' && engine) setPlaying(true);
    }

    sceneSelect.addEventListener('change', () => loadUrl(sceneSelect.value));
    camSelect.addEventListener('change', () => {
      const idx = Number(camSelect.value) | 0;
      if (presets[idx]) {
        camera = structuredClone(presets[idx]);
        syncCameraEye();
      }
    });

    btnPlay.addEventListener('click', () => setPlaying(!isPlaying));

    btnStep.addEventListener('click', async () => {
      if (!engine || steppingBusy) return;
      setPlaying(false);
      steppingBusy = true;
      const t0 = performance.now();
      await engine.stepBatch(1);
      smoothStepMs = performance.now() - t0;
      steppingBusy = false;
      updateHudStats();
    });

    btnReset.addEventListener('click', () => {
      if (!engine) return;
      setPlaying(false);
      releaseGrab();
      engine.reset();
      resetShots();
      updateHudStats();
    });
    window.addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if ((e.key === 'f' || e.key === 'F') && chkShoot && ammo.length > 0) chkShoot.checked = !chkShoot.checked;
      if (e.key === ' ' && camera && ammo.length > 0) {
        e.preventDefault();
        fireShot(pointerRay(pointer.x, pointer.y));
      }
    });

    const handleFile = async (file) => {
      if (!file) return;
      const request = ++sceneRequest;
      const txt = await file.text();
      const json = JSON.parse(txt);
      await resolveShapeAssets(json, fetchRelative(new URL('examples/', SITE_ROOT).href));
      await loadScenarioData(json, file.name, request);
    };
    fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
    });

    elBuildBadge.addEventListener('click', () => window.location.reload());
    btnReloadNow.addEventListener('click', () => window.location.reload());
    buildPoll = setInterval(pollBuildInfo, 4000);
    await pollBuildInfo();

    lastFrameWall = performance.now();
    requestAnimationFrame(frameLoop);
  } catch (err) {
    showError(err.message || String(err));
  }
}

init();
