// Shared-Kernel Live WebGPU Browser Visualizer (`web/demo/app.js`).
// Runs the exact same ES modules & WGSL shaders (`ScenarioData`, `GpuSdfEngine`, `GpuSdfRenderer`) as `./sdf-sim`.

import { lessons, configureLesson, lessonSteps, lessonLink } from '../collisions/lessons.js';
import { shiftHeight } from '../src/core/translate.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { GpuSdfRenderer, computeScenarioCameras } from '../src/gpu/renderer.js';
import { ballisticVelocity, cameraRay, pickBody } from '../src/core/picking.js';
import { appliedTorqueZ, torqueLabel } from './torque.js';
import { loadingName } from '../scene_titles.js';
import { PlaybackBudget } from './playback.js';

import { ROOT, cameraKey, h, recordingFor, releaseLink, tryJSON } from '../site.js';

const $ = (id) => document.getElementById(id);
const canvas = $('viewport');
const solverDialog = $('solver');
const sceneSelect = $('scene-select');
const camSelect = $('camera-select');
const btnPlay = $('btn-play');
const btnStep = $('btn-step');
const btnReset = $('btn-reset');
const fileInput = $('file-input');
const speedSelect = $('speed-select');
const chkContacts = $('chk-contacts');
const chkJoints = $('chk-joints');
const chkSpin = $('chk-spin');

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
const torqueMeter = $('torque-meter');
const torqueValue = $('torque-value');
const torqueTime = $('torque-time');
let torquePulses = [];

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
const playbackBudget = new PlaybackBudget();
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
  get busy() { return !$('load-status').hidden || steppingBusy || pickBusy; },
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
  if (!engine || canvas.inert || ammo.length === 0) return false;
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

let loadClock;
function setLoading(message, preparing = false) {
  clearInterval(loadClock);
  const wait = $('load-wait');
  wait.hidden = true;
  if (preparing) {
    const start = performance.now();
    loadClock = setInterval(() => {
      const seconds = Math.floor((performance.now() - start) / 1000);
      if (seconds < 5) return;
      $('load-elapsed').textContent = Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0') + ' elapsed';
      wait.hidden = false;
    }, 1000);
  }
  const busy = Boolean(message);
  $('load-message').textContent = message || '';
  $('load-status').hidden = !busy;
  $('hud').classList.toggle('loading', busy);
  canvas.inert = busy || !engine;
  for (const control of [btnPlay, btnStep, btnReset, camSelect]) control.disabled = busy || !engine;
}

function showError(msg) {
  elError.textContent = msg;
  const recording = $('loading-scene');
  if (!recording.hidden) {
    const link = recording.cloneNode(true);
    link.removeAttribute('id');
    elError.append(' ', link);
  }
  elError.classList.remove('hidden');
  console.error(msg);
}

function selectCamera(idx) {
  if (!presets[idx]) return;
  camSelect.value = String(idx);
  camera = structuredClone(presets[idx]);
  syncCameraEye();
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

function pointerRay(clientX, clientY, offset = camera.hold) {
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
  const ndcY = 1 - ((clientY - rect.top) / Math.max(rect.height, 1)) * 2;
  const ray = cameraRay(camera, ndcX, ndcY, Math.max(rect.width, 1) / Math.max(rect.height, 1));
  if (offset) ray.origin = ray.origin.map((v, i) => v + offset[i]);
  return ray;
}

function setGrabStatus(text) {
  if (!elGrab) return;
  elGrab.textContent = text ?? '';
  elGrab.classList.toggle('hidden', !text);
}

function releaseGrab() {
  if (grab && engine) engine.setGrab(null);
  if (camera) delete camera.hold;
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
    // The click already captured these poses for picking. Match the
    // GPU's follow offset and keep the drag plane in that world frame.
    const follow = camera.follow;
    const o = follow && follow.index * 16;
    const offset = follow?.origin.map((v, i) => poses[o + i] - v + poses[o + i + 4]);
    const ray = pointerRay(press.x, press.y, offset);
    const hit = pickBody(engine.scenario, poses, ray, { time: engine.simTime });
    pendingPick = null;
    if (hit && hit.dynamic) {
      if (offset) camera.hold = offset;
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

async function loadScenarioData(rawJson, sourceLabel, request, offset = 0, followName) {
  if (request !== sceneRequest) return;
  shiftHeight(rawJson, offset);
  const scn = new ScenarioData(rawJson, sourceLabel);

  if (renderer) renderer.destroy();
  if (engine) engine.destroy();
  renderer = null;
  engine = null;
  camera = null;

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
  let nextRenderer;
  try {
    nextRenderer = await GpuSdfRenderer.create(gpu.device, nextEngine, canvasFormat);
  } catch (error) {
    nextEngine.destroy();
    throw error;
  }
  if (request !== sceneRequest) {
    nextRenderer.destroy();
    nextEngine.destroy();
    return;
  }
  engine = nextEngine;
  renderer = nextRenderer;
  presets = computeScenarioCameras(scn, followName);
  chkSpin.checked = renderer.showSpin || Boolean(presets[0].showSpin);
  camSelect.innerHTML = '';
  presets.forEach((p, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = p.name;
    camSelect.appendChild(opt);
  });
  selectCamera(0);

  elTitle.textContent = scn.title;
  const height = $('scene-height');
  height.hidden = !offset;
  height.textContent = offset ? 'Vertical offset ' + offset.toLocaleString('en-US', { signDisplay: 'always',
    maximumSignificantDigits: 9 }) + ' m' : '';
  const meterBody = scn.byName.get(scn.raw.demo?.z_torque_meter);
  torquePulses = scn.forces.filter(f => f.bodyGpuIdx === meterBody?.gpuIndex && f.torque[2] !== 0);
  torqueMeter.hidden = !torquePulses.length;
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
  playbackBudget.reset(engine.scenario.numBodies);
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
  if (torquePulses.length) {
    // Display the programmed load at the last predictor midpoint.
    // A reversal of the torque can precede the change of spin.
    const z = appliedTorqueZ(torquePulses, engine.simTime, engine.scenario.dt / engine.substeps);
    torqueValue.dataset.sign = String(Math.sign(z));
    torqueValue.textContent = torqueLabel(z);
    torqueTime.textContent = engine.simTime.toFixed(2) + ' s';
  }
  elStepMs.textContent = `${smoothStepMs.toFixed(2)} ms`;
  const pairs = engine.lastActivePairs ?? 0;
  const contacts = engine.lastActiveContacts ?? 0;
  elContacts.textContent = `${pairs.toLocaleString()} / ${contacts.toLocaleString()}`;
}

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  // Presets are composed in landscape. Preserve their horizontal
  // coverage on a narrow screen and retain the user's relative zoom
  // on rotation. Picking and rendering use this same camera.
  if (camera) {
    const fit = Math.max(1, (camera.fitAspect ?? 1) * h / w);
    if (fit !== camera.fit) {
      camera.distance *= fit / (camera.fit ?? 1);
      camera.fit = fit;
      syncCameraEye();
    }
  }
}

async function advance(steps) {
  const current = engine;
  steppingBusy = true;
  const t0 = performance.now();
  try {
    await current.stepBatch(steps);
    // A reset clears the HUD and an unloaded scene owns no more frames.
    if (current !== engine || current.stepIndex === 0) return;
    const perStep = (performance.now() - t0) / steps;
    if (isPlaying) playbackBudget.observe(perStep);
    smoothStepMs = !isPlaying || smoothStepMs === 0 ? perStep : 0.85 * smoothStepMs + 0.15 * perStep;
    updateHudStats();
  } catch (err) {
    if (current === engine) showError(err.message);
  } finally {
    steppingBusy = false;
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

  // Reading the contact example pauses the clock without changing playback mode.
  if (isPlaying && engine && !pickBusy && !solverDialog.open) {
    // Bound the backlog while the GPU is busy. The budget changes
    // batch sizes, never the simulation dt.
    const speed = Number(speedSelect.value || 1.0);
    const dt = engine.scenario.dt;
    const budgetSteps = playbackBudget.steps;
    simAccum = Math.min(simAccum + wallDt * speed, 2 * Math.max(2, budgetSteps) * dt);
    const steps = steppingBusy ? 0 : Math.min(budgetSteps, Math.floor(simAccum / dt));
    if (steps > 0) {
      simAccum -= steps * dt;
      advance(steps);
    }
  }

  if (renderer && camera && ctx) {
    renderer.showContacts = chkContacts.checked;
    renderer.showJoints = chkJoints.checked;
    renderer.showSpin = chkSpin.checked;
    renderer.render(ctx.getCurrentTexture().createView(), canvas.width, canvas.height, camera);
  }

  requestAnimationFrame(frameLoop);
}

let checkingBuild = false;
async function pollBuildInfo() {
  if (checkingBuild) return;
  checkingBuild = true;
  try {
    const res = await fetch(new URL('data/build.json', ROOT), { cache: 'no-store' });
    if (!res.ok) return;
    const info = await res.json();
    if (info.static) clearInterval(buildPoll);
    if (!currentBuildCommit) {
      currentBuildCommit = info.commit;
      elBuildRev.textContent = info.commit;
      elBuildBadge.title = `${info.commit} · ${info.subject}`;
      if (info.static && info.version) {
        const link = releaseLink(info);
        link.className = 'build-badge';
        elBuildBadge.replaceWith(link);
      }
    } else if (info.commit !== currentBuildCommit) {
      elBuildBadge.classList.add('stale');
      elNewRev.textContent = info.commit;
      elReloadToast.classList.remove('hidden');
    }
  } catch {
    // ignore transient poll errors
  } finally {
    checkingBuild = false;
  }
}

export async function init(context) {
  gpu = context;
  elGpu.textContent = gpu.deviceName;
  ctx = canvas.getContext('webgpu');
  canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({
    device: gpu.device,
    format: canvasFormat,
    alphaMode: 'opaque',
  });

  try {
    setLoading('Loading scenes…');
    setupOrbitControls();

    const scenesRes = await fetch(new URL('data/scenes.json', ROOT));
    const { scenes, hasRecordings } = await scenesRes.json();
    const preview = $('scene-preview');
    const media = hasRecordings && tryJSON('media/media.json');

    // This is optional. Never hold up the live scene for a network request,
    // and never let a late image cover a simulation that has already started.
    async function showPreview(scene, request) {
      const current = () => request === sceneRequest && !$('load-status').hidden;
      const index = await media;
      if (!current() || !index?.scenes?.[scene.id]) return;
      const key = recordingFor(scene.id, index, new URLSearchParams(location.search));
      const img = h('img', { src: new URL('media/' + key + '_0.jpg', ROOT), alt: '' });
      try { await img.decode(); } catch { return; }
      if (!current()) return;
      const url = new URL(location.href);
      url.searchParams.set('scene', scene.id);
      url.searchParams.set('recording', '1');
      url.searchParams.set('play', '1');
      preview.replaceChildren(img, h('figcaption', null, 'Recorded first frame',
        h('a', { href: url, target: '_blank', rel: 'noopener' }, 'Play recording ↗')));
    }

    for (const scene of scenes) scene.url = new URL(scene.url, ROOT).href;
    scenes.push(...lessons);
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
    // Keep the selector usable during shader compilation. Only the most recent
    // request may update the message, install an engine or resume playback.
    async function loadScene(name, source, read, { offset = 0, base = source, scene } = {}) {
      const request = ++sceneRequest;
      setPlaying(false);
      stopAutoFire();
      releaseGrab();
      dragMode = null;
      elError.textContent = '';
      elError.classList.add('hidden');
      const results = $('results-link');
      const checked = scene && !scene.section;
      results.hash = checked ? encodeURIComponent(scene.id) : '';
      results.textContent = checked ? 'Checks' : 'Results';
      const info = $('loading-scene');
      const guide = $('guide-link');
      guide.href = lessonLink(scene, new URLSearchParams(location.search));
      guide.textContent = scene?.section ? 'Back to guide' : 'Collisions';
      info.hidden = !scene || !!scene.section;
      if (scene) info.href = new URL('scenes/index.html#' + encodeURIComponent(scene.id), ROOT);
      setLoading('Loading ' + name + '…');
      preview.replaceChildren();
      const timer = scene && media && setTimeout(() => showPreview(scene, request), 300);
      try {
        const raw = await read();
        if (request !== sceneRequest) return false;
        await resolveShapeAssets(raw, fetchRelative(base));
        if (request !== sceneRequest) return false;
        setLoading('Preparing ' + name + '…', true);
        const followName = scene && new URLSearchParams(location.search).get('follow');
        await loadScenarioData(raw, source, request, offset, followName);
        return request === sceneRequest;
      } catch (err) {
        if (request === sceneRequest) showError(err.message || String(err));
        return false;
      } finally {
        clearTimeout(timer);
        if (request === sceneRequest) {
          preview.replaceChildren();
          setLoading(null);
        }
      }
    }

    function loadUrl(scene, offset = 0) {
      return loadScene(loadingName(scene), scene.url, async () => {
        const response = await fetch(scene.url);
        if (!response.ok) throw Error('Could not load ' + scene.id + ' (HTTP ' + response.status + ')');
        const raw = await response.json();
        return configureLesson(raw, scene, new URLSearchParams(location.search));
      }, { offset, scene });
    }

    const urlParams = new URLSearchParams(window.location.search);
    const controls = $('btn-controls');
    function showControls(expanded) {
      $('hud').classList.toggle('compact', !expanded);
      controls.setAttribute('aria-expanded', String(expanded));
      controls.textContent = expanded ? 'Hide' : 'Controls';
      controls.setAttribute('aria-label', expanded ? 'Hide controls' : 'Show controls');
    }
    showControls(urlParams.get('play') !== '1' && innerWidth >= 720);
    controls.addEventListener('click', () => showControls($('hud').classList.contains('compact')));
    const initialSceneParam = urlParams.get('scene');
    if (initialSceneParam) {
      const match = scenes.find(s => s.id === initialSceneParam) || scenes.find(s => s.url.includes(initialSceneParam));
      if (match) sceneSelect.value = match.url;
    }

    sceneSelect.addEventListener('change', () => {
      const scene = scenes.find(s => s.url === sceneSelect.value);
      if (!scene) return;
      const query = new URLSearchParams({scene: scene.id});
      if (scene.section) speedSelect.value = '0.05';
      else if (speedSelect.value === '0.05') speedSelect.value = '1';
      history.replaceState(null, '', '?' + query);
      loadUrl(scene);
    });
    camSelect.addEventListener('change', () => selectCamera(Number(camSelect.value)));

    btnPlay.addEventListener('click', () => setPlaying(!isPlaying));

    btnStep.addEventListener('click', () => {
      if (!engine || steppingBusy) return;
      setPlaying(false);
      advance(1);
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
      if (canvas.inert || e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if ((e.key === 'f' || e.key === 'F') && chkShoot && ammo.length > 0) chkShoot.checked = !chkShoot.checked;
      if (e.key === ' ' && camera && ammo.length > 0) {
        e.preventDefault();
        fireShot(pointerRay(pointer.x, pointer.y));
      }
    });

    const handleFile = async (file) => {
      if (!file) return;
      if (await loadScene(file.name, file.name, async () => JSON.parse(await file.text()), { base: new URL('examples/', ROOT) })) {
        sceneSelect.selectedIndex = -1;
        history.replaceState(null, '', location.pathname);
      }
      fileInput.value = '';
    };
    fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
    });

    elBuildBadge.addEventListener('click', () => window.location.reload());
    btnReloadNow.addEventListener('click', () => window.location.reload());
    if (!scenes.length) throw Error('No scenes found.');
    const initial = scenes.find(s => s.url === sceneSelect.value) ?? scenes[0];
    const ready = loadUrl(initial, Number(urlParams.get('offset')));
    buildPoll = setInterval(pollBuildInfo, 4000);
    pollBuildInfo();
    lastFrameWall = performance.now();
    requestAnimationFrame(frameLoop);
    if (!(await ready)) return;
    if (urlParams.get('camera')) {
      selectCamera(presets.findIndex(p => cameraKey(p.name) === cameraKey(urlParams.get('camera'))));
    }
    if (urlParams.get('cutaway') === '1') selectCamera(presets.findIndex(p => p.cutaway));
    if (urlParams.has('contacts')) chkContacts.checked = urlParams.get('contacts') === '1';
    if (urlParams.has('spin')) chkSpin.checked = urlParams.get('spin') === '1';
    if (initial.section) {
      speedSelect.value = '0.05';
      const steps = lessonSteps(initial, urlParams, engine.scenario);
      if (steps) await advance(steps);
    }
    if (urlParams.get('play') === '1') setPlaying(true);
  } catch (err) {
    setLoading(null);
    showError(err.message || String(err));
  }
}
