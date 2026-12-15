#!/usr/bin/env node
// Checks dragging of the locomotion creatures in a real browser: headless Chrome with WebGPU, driven over the DevTools
// protocol (same harness as scripts/demo_grab_check.mjs). It loads examples/loco_pen.json and
//   0. holds the trotter by the tip of its tail and checks that it hangs quietly;
//   1. picks the hexapod up by the top of its back, holds it in the air (its legs keep stepping), puts it back down, and checks
//      that it stands on its feet and walks on;
//   2. drags the millipede along the floor across the pen, through a ball, and holds it against the creatures there;
//   3. presses the worm into the floor;
// and after each of these checks that every body's state is finite, slow and above the floor.
// Each stage starts from the scene's start plus one second of walking, and every wait counts simulated time, so the
// result does not depend on how fast the page happens to run. Exits non-zero if any of that does not happen.
//
//   PORT=8791 HOST=127.0.0.1 ./serve.sh &
//   node scripts/demo_loco_check.mjs http://127.0.0.1:8791 IMG_DIR
//
// Screenshots (loco_0_loaded.png ... loco_6_end.png) go to IMG_DIR. Needs Chrome; set CHROME to its binary if it is
// not in the macOS default place. No npm packages: node's built-in WebSocket and fetch.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const [baseUrl, imgDir] = process.argv.slice(2);
if (!baseUrl || !imgDir) {
  console.error('usage: node scripts/demo_loco_check.mjs http://HOST:PORT IMG_DIR');
  process.exit(2);
}
const url = baseUrl.replace(/\/$/, '') + '/demo/?scene=loco_pen';
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = Number(process.env.CHROME_DEBUG_PORT || 9378);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-loco-check-'));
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
  for (let k = 0; k < 160 && !ready; k++) { await sleep(250); ready = await evalJs('Boolean(window.sdfDemo && window.sdfDemo.engine)').catch(() => false); }
  const banner = await evalJs(`(() => { const e = document.getElementById('error-banner'); return e && !e.classList.contains('hidden') ? e.textContent : ''; })()`);
  console.log('page ready:', ready, '| error banner:', JSON.stringify(banner), '| gpu:', await evalJs(`document.getElementById('st-gpu')?.textContent ?? ''`));
  if (!ready) { console.log('console:', logs.join('\n  ')); await shot('loco_failed'); throw new Error('demo did not start'); }
  check(banner === '', 'page loads the locomotion pen without an error banner');
  // in-page helpers, read while no step batch is in flight: one named body (pose, screen position), and the whole scene
  await evalJs(`window.__state = async () => {
    const d = window.sdfDemo, eng = d.engine;
    for (let k = 0; k < 400 && d.busy; k++) await new Promise((r) => setTimeout(r, 5));
    return eng.readState();
  };
  window.__probe = async (name, at = [0, 0, 0]) => {
    const d = window.sdfDemo, eng = d.engine, scn = eng.scenario, i = scn.bodies.findIndex((b) => b.name === name);
    const { poses, vels } = await window.__state();
    const o = i * 16, pos = [poses[o] + poses[o + 4], poses[o + 1] + poses[o + 5], poses[o + 2] + poses[o + 6]];
    const q = [poses[o + 8], poses[o + 9], poses[o + 10], poses[o + 11]];
    // the body-frame point 'at' in the world (quat is w, x, y, z): this is what gets projected to the screen
    const tq = [2 * (q[2] * at[2] - q[3] * at[1]), 2 * (q[3] * at[0] - q[1] * at[2]), 2 * (q[1] * at[1] - q[2] * at[0])];
    const aim = [pos[0] + at[0] + q[0] * tq[0] + (q[2] * tq[2] - q[3] * tq[1]), pos[1] + at[1] + q[0] * tq[1] + (q[3] * tq[0] - q[1] * tq[2]),
      pos[2] + at[2] + q[0] * tq[2] + (q[1] * tq[1] - q[2] * tq[0])];
    const cam = d.camera, up = cam.up ?? [0, 0, 1];
    let f = [cam.target[0] - cam.eye[0], cam.target[1] - cam.eye[1], cam.target[2] - cam.eye[2]]; const fl = Math.hypot(...f); f = f.map((v) => v / fl);
    let s = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]]; const sl = Math.hypot(...s); s = s.map((v) => v / sl);
    const u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
    const th = Math.tan(0.5 * (cam.fovY ?? (42 * Math.PI) / 180));
    const rect = document.getElementById('viewport').getBoundingClientRect();
    const v = [aim[0] - cam.eye[0], aim[1] - cam.eye[1], aim[2] - cam.eye[2]]; const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const nx = dot(v, s) / (dot(v, f) * th * (rect.width / rect.height)), ny = dot(v, u) / (dot(v, f) * th);
    const x = rect.left + (nx + 1) * 0.5 * rect.width, y = rect.top + (1 - ny) * 0.5 * rect.height;
    // tilt: angle between the body's z axis and world z
    const zz = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
    return JSON.stringify({ pos, vel: [vels[i * 12], vels[i * 12 + 1], vels[i * 12 + 2]], spin: Math.hypot(vels[i * 12 + 4], vels[i * 12 + 5], vels[i * 12 + 6]),
      s: [poses[o + 12], poses[o + 13], poses[o + 14], poses[o + 15]],
      tilt: Math.acos(Math.max(-1, Math.min(1, zz))), x, y, time: eng.simTime, grab: d.grab ? d.grab.name : null });
  };
  window.__all = async () => {
    const eng = window.sdfDemo.engine, scn = eng.scenario;
    const { poses, vels } = await window.__state();
    let finite = true, vmax = 0, zmin = 1e9, fastest = '', lowest = '';
    scn.bodies.forEach((b, i) => {
      if (b.motion !== 'dynamic') return;
      const o = i * 16;
      for (let k = 0; k < 16; k++) if (!Number.isFinite(poses[o + k])) finite = false;
      for (let k = 0; k < 6; k++) if (!Number.isFinite(vels[i * 12 + k])) finite = false;
      const sp = Math.hypot(vels[i * 12], vels[i * 12 + 1], vels[i * 12 + 2]);
      if (sp > vmax) { vmax = sp; fastest = b.name; }
      const z = poses[o + 2] + poses[o + 6];
      if (z < zmin) { zmin = z; lowest = b.name; }
    });
    return JSON.stringify({ finite, vmax, fastest, zmin, lowest });
  }`);
  const probe = async (name, at = [0, 0, 0]) => JSON.parse(await evalJs(`window.__probe(${JSON.stringify(name)}, ${JSON.stringify(at)})`));
  const all = async () => JSON.parse(await evalJs('window.__all()'));
  // JSON turns a non-finite number into null: print those as NaN instead of throwing
  const n = (v, d) => (typeof v === 'number' ? v.toFixed(d) : 'NaN');
  const fmt = (o) => `pos=(${o.pos.map((v) => n(v, 3))}) vel=(${o.vel.map((v) => n(v, 2))}) tilt=${n(o.tilt === null ? null : o.tilt * 180 / Math.PI, 1)} deg screen=(${n(o.x, 0)},${n(o.y, 0)}) t=${n(o.time, 2)}`;
  const pause = async (want) => { const playing = await evalJs('window.sdfDemo.isPlaying'); if (playing !== want) await evalJs(`document.getElementById('btn-play').click()`); await sleep(120); };
  // The headless page sometimes runs far below real time for a second or two (single steps of 40 to 250 ms, after which
  // the frame loop's step budget recovers slowly), so every wait an assertion depends on counts simulated time.
  const simWait = async (sec, maxMs = 20000) => {
    const t0 = await evalJs('window.sdfDemo.engine.simTime'); const w0 = Date.now();
    while (Date.now() - w0 < maxMs && (await evalJs('window.sdfDemo.engine.simTime')) - t0 < sec) await sleep(40);
  };
  // The creatures wander, so where they are depends on how long the earlier stages took (after 15 s the worm is at the
  // fence, which hides it from the pointer; a hexapod can be put down on a trotter that was dropped before). Each stage
  // therefore starts from the scene's start plus one second of walking.
  const fresh = async () => {
    await evalJs(`document.getElementById('btn-reset').click()`); await sleep(200);
    await pause(true); await simWait(1.0); await pause(false);
  };
  const grabbed = () => evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null');
  const sane = async (when) => {
    const a = await all();
    console.log(`scene ${when}:`, JSON.stringify(a));
    check(a.finite && a.vmax < 5.0 && a.zmin > 0.0, `${when}: every body finite, slower than 5 m/s, centre above the floor (fastest ${a.fastest} ${a.vmax.toFixed(2)} m/s, lowest ${a.lowest} ${(1e3 * a.zmin).toFixed(1)} mm)`);
  };
  const press = async (name, dx = 0, dy = 0, at = [0, 0, 0]) => {
    const b = await probe(name, at);
    await mouse('mouseMoved', b.x + dx, b.y + dy, { buttons: 0 });
    await mouse('mousePressed', b.x + dx, b.y + dy);
    await sleep(500);
    return { b, x: b.x + dx, y: b.y + dy, got: await grabbed() };
  };

  // let everyone walk for a moment, then pause
  await shot('loco_0_loaded');
  await pause(true); await simWait(1.0); await pause(false);
  await shot('loco_1_walking');
  await sane('after 2 s of walking');

  // 0. hold the trotter by the tip of its tail: far from its centre of mass, where a handle sized for the body's mass
  // made it buzz. The pointer then stays where it is; the trotter must hang there quietly.
  let p = await press('trotter', 0, 0, [-0.128, 0, 0.046]);
  console.log('trotter before :', fmt(p.b), '| picked:', p.got);
  check(p.got === 'trotter', `pressing on the tip of the trotter's tail picks it (picked ${p.got})`);
  let { x, y } = p;
  for (let k = 0; k < 15; k++) { y -= 9; await mouse('mouseMoved', x, y); await sleep(30); }
  await simWait(1.5);
  const t1 = await probe('trotter');
  await shot('loco_1b_trotter_by_its_tail');
  console.log('trotter held   :', fmt(t1), '| spin', n(t1.spin, 2), 'rad/s');
  check(t1.grab === 'trotter' && t1.pos[2] > p.b.pos[2] + 0.02, `the trotter hangs from the handle by its tail (z ${p.b.pos[2].toFixed(3)} -> ${n(t1.pos[2], 3)} m)`);
  check(t1.spin < 3.0 && Math.hypot(...t1.vel) < 0.3, `and hangs quietly under a pointer that does not move (spin ${n(t1.spin, 2)} rad/s, speed ${n(Math.hypot(...t1.vel), 2)} m/s)`);
  await mouse('mouseReleased', x, y);
  await simWait(1.2); await pause(false);
  await sane('after dropping the trotter');

  // 1. pick the hexapod up by the top of its back, hold it in the air, put it back down. The handle holds one point and
  // the body hangs from it: picked by the top of its back the hexapod hangs level; picked by the near side of its trunk
  // (where a press on the middle of its picture lands) it hangs tilted by 65 degrees and, put down, stayed propped on
  // its legs at 47 degrees in 7 of 10 tries.
  await fresh();
  p = await press('hexapod', 0, 0, [0, 0, 0.028]);
  console.log('hexapod before :', fmt(p.b), '| picked:', p.got);
  check(p.got === 'hexapod' && (await evalJs('window.sdfDemo.isPlaying')), `pressing on the hexapod picks it and starts the simulation (picked ${p.got})`);
  ({ x, y } = p);
  for (let k = 0; k < 20; k++) { y -= 9; await mouse('mouseMoved', x, y); await sleep(30); }
  await simWait(0.6);
  const h1 = await probe('hexapod');
  await simWait(0.15);
  const h2 = await probe('hexapod');
  await shot('loco_2_hexapod_held');
  console.log('hexapod held   :', fmt(h1));
  check(h1.grab === 'hexapod' && h1.pos[2] > p.b.pos[2] + 0.08, `the hexapod is lifted and stays held (z ${p.b.pos[2].toFixed(3)} -> ${h1.pos[2].toFixed(3)} m)`);
  check(Math.max(...h1.s.map((v, k) => Math.abs(v - h2.s[k]))) > 5e-4, `its legs keep stepping while it hangs in the air (mode coordinates ${h1.s.map((v) => (1e3 * v).toFixed(1))} -> ${h2.s.map((v) => (1e3 * v).toFixed(1))} mm)`);
  // put it down: bring the pointer back to 20 px above where it was picked, wait, let go
  for (let k = 0; k < 20; k++) { y += 8; await mouse('mouseMoved', x, y); await sleep(30); }
  await simWait(0.8);
  const h2b = await probe('hexapod');
  console.log('hexapod lowered:', fmt(h2b));
  await mouse('mouseReleased', x, y);
  await simWait(1.2); await pause(false);
  const h3 = await probe('hexapod');
  console.log('hexapod landed :', fmt(h3));
  check(h3.grab === null && Math.abs(h3.pos[2] - p.b.pos[2]) < 0.012 && h3.tilt < 0.3, `put back down, it stands on its feet (z ${h3.pos[2].toFixed(3)} m, tilt ${(h3.tilt * 180 / Math.PI).toFixed(1)} deg)`);
  await pause(true); await simWait(2.0); await pause(false);
  const h4 = await probe('hexapod');
  console.log('hexapod later  :', fmt(h4));
  const walked = Math.hypot(h4.pos[0] - h3.pos[0], h4.pos[1] - h3.pos[1]);
  check(walked > 0.05 * (h4.time - h3.time) && h4.tilt < 0.3, `and walks on (${(1e3 * walked).toFixed(0)} mm in ${(h4.time - h3.time).toFixed(1)} s of simulated time, tilt ${(h4.tilt * 180 / Math.PI).toFixed(1)} deg)`);
  await shot('loco_3_hexapod_walks_on');
  await sane('after dropping the hexapod');

  // 2. drag the millipede sideways along the floor, across the pen. One second after the start a ball stands in the
  // same row of the picture, so a level drag slides the millipede through it and on to where the hexapod and the hopper
  // are. (A drag up the picture would lift it instead: the handle moves in the plane that faces the camera.) Dragged
  // sideways by its back the millipede rolls onto its side; that is friction, not a fault.
  await fresh();
  const hx = await probe('hexapod'), ball0 = await probe('ball_a');
  p = await press('millipede');
  console.log('millipede      :', fmt(p.b), '| picked:', p.got, '| ball_a at screen', ball0.x.toFixed(0), ball0.y.toFixed(0), '| hexapod at screen', hx.x.toFixed(0), hx.y.toFixed(0));
  check(p.got === 'millipede', `pressing on the millipede picks it (picked ${p.got})`);
  ({ x, y } = p);
  for (let k = 1; k <= 30; k++) { await mouse('mouseMoved', x + (hx.x - x) * k / 30, y); await sleep(30); }
  await simWait(1.5);
  await shot('loco_4_millipede_dragged_across');
  const m1 = await probe('millipede'), ball1 = await probe('ball_a'), hx1 = await probe('hexapod');
  console.log('millipede held :', fmt(m1)); console.log('ball_a         :', fmt(ball1)); console.log('hexapod        :', fmt(hx1));
  const slid = Math.hypot(m1.pos[0] - p.b.pos[0], m1.pos[1] - p.b.pos[1]);
  check(m1.grab === 'millipede' && slid > 0.3 && m1.pos[2] < p.b.pos[2] + 0.08, `the millipede follows the pointer along the floor (${(1e3 * slid).toFixed(0)} mm, centre z ${(1e3 * p.b.pos[2]).toFixed(0)} -> ${(1e3 * m1.pos[2]).toFixed(0)} mm)`);
  const pushed = Math.hypot(ball1.pos[0] - ball0.pos[0], ball1.pos[1] - ball0.pos[1]);
  check(pushed > 0.03, `and pushes the ball out of its way (${(1e3 * pushed).toFixed(0)} mm)`);
  await sane('while the millipede is held against the others');
  await mouse('mouseReleased', hx.x, y);
  await simWait(1.2); await pause(false);
  await sane('after letting the millipede go');

  // 3. press the worm into the floor
  await fresh();
  p = await press('worm');
  console.log('worm           :', fmt(p.b), '| picked:', p.got);
  check(p.got === 'worm', `pressing on the worm picks it (picked ${p.got})`);
  ({ x, y } = p);
  for (let k = 0; k < 15; k++) { y += 8; await mouse('mouseMoved', x, y); await sleep(30); }
  await simWait(1.0);
  await shot('loco_5_worm_pressed_down');
  const w1 = await probe('worm');
  console.log('worm pressed   :', fmt(w1));
  check(w1.grab === 'worm' && w1.pos[2] > p.b.pos[2] - 0.004, `pressed down, the worm is not pushed through the floor (centre z ${(1e3 * p.b.pos[2]).toFixed(1)} -> ${(1e3 * w1.pos[2]).toFixed(1)} mm)`);
  await sane('while the worm is pressed into the floor');
  await mouse('mouseReleased', x, y);
  await sleep(200);

  // 4. everyone carries on
  await pause(true); await simWait(2.0); await pause(false);
  await shot('loco_6_end');
  await sane('3 s after the last drag');
  check(logs.filter((l) => !l.startsWith('warning')).length === 0, 'no errors on the browser console' + (logs.length ? ':\n    ' + logs.slice(0, 12).join('\n    ') : ''));
  console.log(failures.length ? `${failures.length} check(s) failed` : 'all checks passed');
  done(failures.length ? 1 : 0);
} catch (err) {
  console.log('FAILED:', err.message);
  done(1);
}
