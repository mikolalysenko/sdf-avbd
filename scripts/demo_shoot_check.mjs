#!/usr/bin/env node
// Checks the live demo's launcher in a real browser: headless Chrome with WebGPU, driven over the DevTools protocol.
// It loads a stack-and-shoot scene (default examples/mesh_shoot_4k.json), lets the pile settle, fires single shots
// through window.sdfDemo.fire, then holds the pointer down in shoot mode for automatic fire, and checks that the
// launched bodies leave their parking plate, fly into the bin and come to rest there, and that nothing falls off the
// floor (hits may knock bodies over the low walls onto the floor's rim). Exits non-zero on failure.
//
//   PORT=8791 HOST=127.0.0.1 ./serve.sh &
//   node scripts/demo_shoot_check.mjs http://127.0.0.1:8791 IMG_DIR [SCENE_ID]
//   WALL_SCALE=8 ... mesh_shoot_200k     (longer wall-time caps for a slow scene)
//   CONTROL=1 ...                        (no shots: the pile alone must stay in its bin and come to rest)
//
// Screenshots (shoot_0_loaded.png ... shoot_5_rest.png) go to IMG_DIR. Needs Chrome; set CHROME to its binary if it
// is not in the macOS default place. No npm packages: node's built-in WebSocket and fetch.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const [baseUrl, imgDir, sceneId = 'mesh_shoot_4k'] = process.argv.slice(2);
const WALL = Number(process.env.WALL_SCALE || 1); // multiplies the wall-time caps (a 200k scene steps ~10x/s)
const CONTROL = process.env.CONTROL === '1'; // fire nothing: the pile alone, for the same simulated time
if (!baseUrl || !imgDir) {
  console.error('usage: node scripts/demo_shoot_check.mjs http://HOST:PORT IMG_DIR [SCENE_ID]');
  process.exit(2);
}
const url = baseUrl.replace(/\/$/, '') + `/demo/?scene=${sceneId}`;
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = Number(process.env.CHROME_DEBUG_PORT || 9378);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-shoot-check-'));
fs.mkdirSync(imgDir, { recursive: true });
const failures = [];
const check = (ok, what) => { console.log((ok ? '  ok   ' : '  FAIL ') + what); if (!ok) failures.push(what); };
const proc = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profileDir}`, '--enable-unsafe-webgpu', '--enable-features=WebGPU', '--use-angle=metal',
  '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--window-size=1280,800', '--hide-scrollbars', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const done = (code) => { try { proc.kill('SIGTERM'); } catch {} setTimeout(() => { fs.rmSync(profileDir, { recursive: true, force: true }); process.exit(code); }, 500); };
try {
  let target = null;
  for (let k = 0; k < 60 && !target; k++) {
    await sleep(250);
    try { const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); target = list.find((t) => t.type === 'page'); } catch {}
  }
  if (!target) throw new Error('Chrome did not open a DevTools page');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let nextId = 1; const pending = new Map(); const logs = [];
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result); }
    else if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) logs.push(m.params.type + ': ' + m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    else if (m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text).slice(0, 300));
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const id = nextId++; pending.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
  const evalJs = async (expr) => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  const shot = async (name) => { const r = await send('Page.captureScreenshot', { format: 'png' }); fs.writeFileSync(`${imgDir}/${name}.png`, Buffer.from(r.data, 'base64')); };
  const mouse = (type, x, y, extra = {}) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: type === 'mouseMoved' ? 0 : 1, pointerType: 'mouse', ...extra });
  await send('Page.enable'); await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url });
  let ready = false;
  for (let k = 0; k < 480 && !ready; k++) { await sleep(250); ready = await evalJs('Boolean(window.sdfDemo && window.sdfDemo.engine)').catch(() => false); }
  const banner = await evalJs(`(() => { const e = document.getElementById('error-banner'); return e && !e.classList.contains('hidden') ? e.textContent : ''; })()`);
  console.log('page ready:', ready, '| error banner:', JSON.stringify(banner), '| gpu:', await evalJs(`document.getElementById('st-gpu')?.textContent ?? ''`), '| title:', await evalJs(`document.getElementById('scene-title')?.textContent ?? ''`));
  if (!ready) { console.log('console:', logs.join('\n  ')); await shot('shoot_failed'); throw new Error('demo did not start'); }
  check(banner === '', 'page loads the scene without an error banner');
  const ammoCount = await evalJs('window.sdfDemo.ammo');
  const ui = await evalJs(`JSON.stringify({ row: !document.getElementById('shoot-row').classList.contains('hidden'), on: document.getElementById('chk-shoot').checked })`);
  check(ammoCount > 0 && JSON.parse(ui).row && JSON.parse(ui).on, `the scene has launcher bodies (${ammoCount}) and opens in shoot mode (${ui})`);
  // in-page helper: summary of the launcher bodies and the pile, read while no step batch is in flight
  await evalJs(`window.__ammo = async () => {
    const d = window.sdfDemo, eng = d.engine, scn = eng.scenario;
    const floor = scn.raw.bodies.find((b) => b.name === 'floor');
    const floorTop = floor.pos[2] + floor.shape.half[2], floorHalf = floor.shape.half;
    for (let k = 0; k < 2000 && d.busy; k++) await new Promise((r) => setTimeout(r, 5));
    const { poses, vels } = await eng.readState();
    const box = (scn.raw.checks || []).find((c) => c.type === 'inside_box');
    let parked = 0, flying = 0, inBin = 0, vmaxBin = 0, pileOut = 0, nPile = 0, fastest = 0, fell = 0, vmaxAll = 0; const outList = [];
    if (!window.__ammo0) window.__ammo0 = new Map();
    scn.bodies.forEach((b, i) => {
      if (b.motion !== 'dynamic') return;
      const o = i * 16, p = [poses[o] + poses[o + 4], poses[o + 1] + poses[o + 5], poses[o + 2] + poses[o + 6]];
      const s = Math.hypot(vels[i * 12], vels[i * 12 + 1], vels[i * 12 + 2]);
      const inside = box && p.every((v, k) => v >= box.lo[k] && v <= box.hi[k]);
      const onFloor = p[2] > floorTop - 0.05 && Math.abs(p[0]) < floorHalf[0] + 0.1 && Math.abs(p[1]) < floorHalf[1] + 0.1;
      if (b.name.startsWith('ammo_')) {
        if (!window.__ammo0.has(i)) window.__ammo0.set(i, p);
        const p0 = window.__ammo0.get(i);
        if (Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) < 0.05) { parked++; return; }
        if (inside) { inBin++; vmaxBin = Math.max(vmaxBin, s); } else flying++;
        fastest = Math.max(fastest, s);
      } else { nPile++; if (!inside) pileOut++; }
      if (!onFloor) { fell++; if (outList.length < 4) outList.push(b.name + '@' + p.map((v) => v.toFixed(2)).join(',')); }
      else vmaxAll = Math.max(vmaxAll, s);
    });
    return JSON.stringify({ t: eng.simTime, parked, flying, inBin, vmaxBin, fastest, pileOut, nPile, fell, vmaxAll, outList, shots: d.shots, playing: d.isPlaying });
  }`);
  const ammo = async () => JSON.parse(await evalJs('window.__ammo()'));
  const pause = async (want) => { const playing = await evalJs('window.sdfDemo.isPlaying'); if (playing !== want) await evalJs(`document.getElementById('btn-play').click()`); await sleep(120); };
  const playFor = async (simSeconds, wallCapMs) => {
    await pause(true);
    const t0 = await evalJs('window.sdfDemo.engine.simTime');
    const tw = Date.now();
    while (Date.now() - tw < wallCapMs && (await evalJs('window.sdfDemo.engine.simTime')) < t0 + simSeconds) await sleep(200);
    await pause(false);
  };

  await shot('shoot_0_loaded');
  await playFor(1.0, 60000 * WALL);
  let a0 = await ammo(); console.log('settled      :', JSON.stringify(a0));
  check(a0.parked === ammoCount && a0.pileOut === 0, `before shooting every launcher body is parked (${a0.parked}/${ammoCount}) and the pile is in its bin (${a0.pileOut} out)`);
  await shot('shoot_1_settled');

  if (CONTROL) {
    // control run: no shots, the same simulated time as the shooting run (3 x 0.15 s burst window + 1.5 s + 2 s)
    await playFor(1.6, 120000 * WALL);
    await playFor(1.5, 120000 * WALL);
    await playFor(2.0, 120000 * WALL);
    const c = await ammo(); console.log('control      :', JSON.stringify(c));
    await shot('control_rest');
    check(c.parked === ammoCount, `no launcher body moved (${c.parked}/${ammoCount} parked)`);
    check(c.fell === 0 && c.pileOut === 0, `with no shots nothing leaves the bin (${c.pileOut} of ${c.nPile} out, ${c.fell} off the floor${c.outList.length ? ': ' + c.outList.join(' ') : ''})`);
    check(c.vmaxAll < 0.1, `with no shots the pile comes to rest (fastest ${c.vmaxAll.toFixed(3)} m/s)`);
    console.log(failures.length ? `${failures.length} check(s) failed` : 'all checks passed');
    done(failures.length ? 1 : 0);
    await new Promise(() => {}); // done() exits the process
  }
  // 1. single shots through the centre of the view and a little to each side, at the scene's default launch speed
  const fired = await evalJs(`[window.sdfDemo.fire(0, -0.1), window.sdfDemo.fire(-0.2, -0.15), window.sdfDemo.fire(0.2, -0.15)]`);
  check(fired.every(Boolean) && (await evalJs('window.sdfDemo.shots')) === 3 && (await evalJs('window.sdfDemo.isPlaying')), 'sdfDemo.fire launches a body per call, counts it and starts the simulation');
  await sleep(150); await pause(false);
  let a1 = await ammo(); console.log('just fired   :', JSON.stringify(a1));
  check(a1.parked === ammoCount - 3 && a1.fastest > 5, `three bodies left the plate (${ammoCount - a1.parked}) at launch speed (fastest ${a1.fastest.toFixed(1)} m/s)`);
  await shot('shoot_2_fired');

  // 2. hold the pointer down in shoot mode: automatic fire every 90 ms while held
  await mouse('mouseMoved', 640, 430, { buttons: 0 });
  await mouse('mousePressed', 640, 430);
  for (let k = 0; k < 15; k++) { await mouse('mouseMoved', 600 + 6 * k, 430 + 2 * k); await sleep(100); }
  await mouse('mouseReleased', 690, 460);
  const shots = await evalJs('window.sdfDemo.shots');
  check(shots >= 3 + 8, `holding the button fires repeatedly (${shots - 3} shots in about 1.5 s)`);
  check((await evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null')) === null, 'shoot mode does not grab bodies');
  await shot('shoot_3_burst');

  // 3. the launched bodies land in the bin and come to rest there
  await playFor(1.5, 120000 * WALL);
  let a2 = await ammo(); console.log('after 1.5 s  :', JSON.stringify(a2));
  await shot('shoot_4_landed');
  await playFor(2.0, 120000 * WALL);
  let a3 = await ammo(); console.log('after 3.5 s  :', JSON.stringify(a3));
  await shot('shoot_5_rest');
  const launched = ammoCount - a3.parked;
  check(launched === shots, `every shot left the plate (${launched} launched, ${shots} shots)`);
  check(a3.inBin >= Math.ceil(0.8 * launched), `most launched bodies end inside the bin (${a3.inBin}/${launched}; the rest flew past it: ${a3.flying})`);
  check(a3.fell === 0, `nothing falls off the floor (${a3.fell}${a3.outList.length ? ': ' + a3.outList.join(' ') : ''}); ${a3.pileOut} of ${a3.nPile} pile bodies were knocked over the walls onto the rim`);
  check(a3.pileOut <= Math.max(5, 0.01 * a3.nPile), `the pile stays in its bin under fire (${a3.pileOut} of ${a3.nPile} out)`);
  check(a3.vmaxAll < 1.0, `everything on the floor settles after the shots (fastest ${a3.vmaxAll.toFixed(2)} m/s)`);
  check(logs.filter((l) => !l.startsWith('warning')).length === 0, 'no errors on the browser console' + (logs.length ? ':\n    ' + logs.slice(0, 12).join('\n    ') : ''));
  console.log(failures.length ? `${failures.length} check(s) failed` : 'all checks passed');
  done(failures.length ? 1 : 0);
} catch (err) {
  console.log('FAILED:', err.message);
  done(1);
}
