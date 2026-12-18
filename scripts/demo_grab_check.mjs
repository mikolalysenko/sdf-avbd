#!/usr/bin/env node
// Checks the live demo's grab tool in a real browser: headless Chrome with WebGPU, driven over the DevTools protocol.
// It loads examples/toy_box.json, grabs a ball with the pointer, lifts and flings it, presses the squeeze toy until
// its eyes pop, and drags empty space to orbit. Exits non-zero if any of that does not happen.
//
//   PORT=8791 HOST=127.0.0.1 ./serve.sh &
//   node scripts/demo_grab_check.mjs http://127.0.0.1:8791 IMG_DIR
//
// Screenshots (browser_0_loaded.png ... browser_6_orbited.png) go to IMG_DIR. Needs Chrome; set CHROME to its
// binary if it is not in the macOS default place. No npm packages: node's built-in WebSocket and fetch.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { closeBrowser, openDevTools, waitForScene } from './devtools.mjs';
const [baseUrl, imgDir] = process.argv.slice(2);
if (!baseUrl || !imgDir) {
  console.error('usage: node scripts/demo_grab_check.mjs http://HOST:PORT IMG_DIR');
  process.exit(2);
}
const url = baseUrl.replace(/\/$/, '') + '/demo/?scene=toy_box';
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = Number(process.env.CHROME_DEBUG_PORT || 9377);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-demo-check-'));
fs.mkdirSync(imgDir, { recursive: true });
const failures = [];
const check = (ok, what) => { console.log((ok ? '  ok   ' : '  FAIL ') + what); if (!ok) failures.push(what); };
const proc = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profileDir}`, '--enable-gpu', '--disable-gpu-shader-disk-cache',
  '--enable-unsafe-webgpu', '--enable-features=WebGPU', '--use-angle=metal',
  '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-background-networking', '--disable-component-update', '--disable-sync', '--window-size=1280,800', '--hide-scrollbars', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const done = code => closeBrowser(proc, profileDir).then(() => process.exit(code));
try {
  let target = null;
  for (let k = 0; k < 60 && !target; k++) {
    await sleep(250);
    try { const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); target = list.find((t) => t.type === 'page'); } catch {}
  }
  if (!target) throw new Error('Chrome did not open a DevTools page');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  const logs = [];
  const send = await openDevTools(ws, (m) => {
    if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) logs.push(m.params.type + ': ' + m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    else if (m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text).slice(0, 300));
  });
  const evalJs = async (expr) => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  const shot = async (name) => { const r = await send('Page.captureScreenshot', { format: 'png' }); fs.writeFileSync(`${imgDir}/${name}.png`, Buffer.from(r.data, 'base64')); };
  const mouse = (type, x, y, extra = {}) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: type === 'mouseMoved' ? 0 : 1, pointerType: 'mouse', ...extra });
  await send('Page.enable'); await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url });
  const ready = await waitForScene(evalJs, 'toy_box', 30);
  const banner = await evalJs(`(() => { const e = document.getElementById('error-banner'); return e && !e.classList.contains('hidden') ? e.textContent : ''; })()`);
  console.log('page ready:', ready, '| error banner:', JSON.stringify(banner), '| gpu:', await evalJs(`document.getElementById('st-gpu')?.textContent ?? ''`), '| title:', await evalJs(`document.getElementById('scene-title')?.textContent ?? ''`));
  if (!ready) { console.log('console:', logs.join('\n  ')); await shot('browser_failed'); throw new Error('demo did not start'); }
  check(banner === '', 'page loads the toy box without an error banner');
  // in-page helper: pose and screen position of a named body, read while no step batch is in flight
  await evalJs(`window.__probe = async (name) => {
    const d = window.sdfDemo, eng = d.engine, scn = eng.scenario, i = scn.bodies.findIndex((b) => b.name === name);
    for (let k = 0; k < 400 && d.busy; k++) await new Promise((r) => setTimeout(r, 5));
    const { poses, vels } = await eng.readState();
    const o = i * 16, pos = [poses[o] + poses[o + 4], poses[o + 1] + poses[o + 5], poses[o + 2] + poses[o + 6]];
    const cam = d.camera, up = cam.up ?? [0, 0, 1];
    let f = [cam.target[0] - cam.eye[0], cam.target[1] - cam.eye[1], cam.target[2] - cam.eye[2]]; const fl = Math.hypot(...f); f = f.map((v) => v / fl);
    let s = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]]; const sl = Math.hypot(...s); s = s.map((v) => v / sl);
    const u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
    const th = Math.tan(0.5 * (cam.fovY ?? (42 * Math.PI) / 180));
    const rect = document.getElementById('viewport').getBoundingClientRect();
    const v = [pos[0] - cam.eye[0], pos[1] - cam.eye[1], pos[2] - cam.eye[2]]; const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const nx = dot(v, s) / (dot(v, f) * th * (rect.width / rect.height)), ny = dot(v, u) / (dot(v, f) * th);
    const x = rect.left + (nx + 1) * 0.5 * rect.width, y = rect.top + (1 - ny) * 0.5 * rect.height;
    const top = document.elementFromPoint(x, y);
    return JSON.stringify({ pos, vel: [vels[i * 12], vels[i * 12 + 1], vels[i * 12 + 2]], s: [poses[o + 12], poses[o + 13], poses[o + 14]], x, y, onCanvas: top && top.id === 'viewport', time: eng.simTime, playing: d.isPlaying, grab: d.grab ? d.grab.name : null, status: document.getElementById('grab-status').textContent });
  }`);
  const probe = async (name) => JSON.parse(await evalJs(`window.__probe(${JSON.stringify(name)})`));
  const fmt = (o) => `pos=(${o.pos.map((v) => v.toFixed(3))}) vel=(${o.vel.map((v) => v.toFixed(2))}) s=[${o.s.map((v) => v.toFixed(2))}] screen=(${o.x.toFixed(0)},${o.y.toFixed(0)}) onCanvas=${o.onCanvas} t=${o.time.toFixed(2)} playing=${o.playing} grab=${o.grab} status="${o.status}"`;
  const pause = async (want) => { const playing = await evalJs('window.sdfDemo.isPlaying'); if (playing !== want) await evalJs(`document.getElementById('btn-play').click()`); await sleep(120); };

  // Wait for physics time, including on a busy GPU. The falling weight
  // holds the toy down for the first ~1.6 simulated seconds. Measuring
  // the drag while it still rests there hides the response to the hand.
  const playFor = async (seconds) => {
    const until = await evalJs('window.sdfDemo.engine.simTime') + seconds;
    const deadline = Date.now() + 90000;
    await pause(true);
    while (await evalJs('window.sdfDemo.engine.simTime') < until) {
      if (Date.now() >= deadline) throw Error('Simulation did not reach ' + until + ' s');
      await sleep(70);
    }
    await pause(false);
  };

  // Let the weight slide off and the cannonball land on the puffer.
  await shot('browser_0_loaded');
  await playFor(2.5);
  let b = await probe('ball_a'); console.log('ball_a before  :', fmt(b));
  await shot('browser_1_settled');

  // 1. press on the ball: the page should pick it and hold it
  await mouse('mouseMoved', b.x, b.y, { buttons: 0 });
  await mouse('mousePressed', b.x, b.y);
  await sleep(500);
  const pressed = { grab: await evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null'), playing: await evalJs('window.sdfDemo.isPlaying'), status: await evalJs(`document.getElementById('grab-status').textContent`) };
  console.log('after press    :', JSON.stringify(pressed));
  check(pressed.grab === 'ball_a' && pressed.playing && pressed.status.includes('ball_a'), 'pressing on the ball picks it, shows "Holding ball_a" and starts the simulation');
  // 2. lift it: move the pointer up 220 px over about 0.7 s and hold
  let x = b.x, y = b.y;
  for (let k = 0; k < 22; k++) { y -= 10; await mouse('mouseMoved', x, y); await sleep(30); }
  await sleep(600);
  await shot('browser_2_holding');
  check((await evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null')) === 'ball_a', 'the ball stays held while the pointer moves');
  // 3. Keep the eight flick targets exactly 1/60 simulated second apart.
  // A wall-clock wait in addition to the browser's input latency can
  // make the same gesture several times slower on a busy GPU. While
  // paused the page still samples the grab target every animation frame.
  // Use the normal Step button so each target gets the same servo time.
  await pause(false);
  const stepFor = (seconds) => evalJs(`(async () => {
    const demo = window.sdfDemo, step = document.getElementById('btn-step');
    const count = Math.round(${seconds} / demo.engine.scenario.dt);
    const start = performance.now();
    const sync = async () => {
      do {
        await new Promise(requestAnimationFrame);
        if (performance.now() - start > 10000) throw Error('Step timed out during flick');
      } while (demo.busy);
    };
    await sync();
    const first = demo.engine.stepIndex;
    for (let n = 0; n < count; n++) {
      step.click();
      await sync();
    }
    if (demo.engine.stepIndex !== first + count) throw Error('Unexpected step count during flick');
  })()`);
  for (let k = 0; k < 8; k++) { x += 28; y -= 6; await mouse('mouseMoved', x, y); await stepFor(1/60); }
  await mouse('mouseReleased', x, y);
  await stepFor(0.06);
  let a = await probe('ball_a'); console.log('ball_a released:', fmt(a));
  check(a.grab === null && a.pos[2] > b.pos[2] + 0.1, `the ball was lifted (z ${b.pos[2].toFixed(3)} -> ${a.pos[2].toFixed(3)} m) and is let go on release`);
  check(Math.hypot(...a.vel) > 0.5, `the released ball keeps the flick's speed (${Math.hypot(...a.vel).toFixed(2)} m/s)`);
  await shot('browser_3_released');
  await playFor(1.5);
  const a2 = await probe('ball_a'); console.log('ball_a later   :', fmt(a2));
  check(Math.hypot(a2.pos[0] - a.pos[0], a2.pos[1] - a.pos[1]) > 0.1, 'the flung ball keeps travelling');
  await shot('browser_4_after_fling');

  // 4. squeeze toy: press its head down with the pointer
  const t = await probe('squeezy');
  console.log('squeezy before :', fmt(t));
  // aim a little above the toy's origin on screen, at its head: the pick reports what it hit
  x = t.x; y = t.y - 40;
  await mouse('mouseMoved', x, y, { buttons: 0 }); await mouse('mousePressed', x, y); await sleep(500);
  const toyGrab = await evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null');
  check(toyGrab === 'squeezy', `pressing on the squeeze toy picks it (picked ${toyGrab})`);
  for (let k = 0; k < 16; k++) { y += 6; await mouse('mouseMoved', x, y); await sleep(40); }
  await playFor(0.7);
  await shot('browser_5_toy_pressed');
  const t2 = await probe('squeezy'); console.log('squeezy pressed:', fmt(t2));
  check(t2.grab === 'squeezy', 'the toy stays held while pressed');
  await mouse('mouseReleased', x, y);
  check(t2.s[0] < t.s[0] - 0.04 && t2.s[1] > t.s[1] + 0.1, `pushing the toy down squashes it and slides its eyes out (squash ${t.s[0].toFixed(2)} -> ${t2.s[0].toFixed(2)}, eyes ${t.s[1].toFixed(2)} -> ${t2.s[1].toFixed(2)})`);

  await playFor(0.5);
  const free = await probe('squeezy'); console.log('squeezy free   :', fmt(free));
  check(free.grab === null && free.s[0] > t2.s[0] && free.s[1] < t2.s[1],
    'after release the toy springs back and its eyes retract');

  // 5. press on empty space and drag: camera should orbit, nothing grabbed
  const az0 = await evalJs('window.sdfDemo.camera.azimuth');
  await mouse('mouseMoved', 1200, 80, { buttons: 0 }); await mouse('mousePressed', 1200, 80); await sleep(300);
  for (let k = 0; k < 10; k++) { await mouse('mouseMoved', 1200 - 12 * (k + 1), 80); await sleep(20); }
  const grabEmpty = await evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null');
  await mouse('mouseReleased', 1080, 80); await sleep(200);
  const az1 = await evalJs('window.sdfDemo.camera.azimuth');
  check(grabEmpty === null && Math.abs(az1 - az0) > 0.1, `dragging empty space grabs nothing and orbits the camera (azimuth ${az0.toFixed(2)} -> ${az1.toFixed(2)})`);
  await shot('browser_6_orbited');
  check(logs.filter((l) => !l.startsWith('warning')).length === 0, 'no errors on the browser console' + (logs.length ? ':\n    ' + logs.slice(0, 12).join('\n    ') : ''));
  console.log(failures.length ? `${failures.length} check(s) failed` : 'all checks passed');
  done(failures.length ? 1 : 0);
} catch (err) {
  console.log('FAILED:', err.message);
  done(1);
}
