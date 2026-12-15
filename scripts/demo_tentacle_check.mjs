#!/usr/bin/env node
// Checks the crab, octopus and tentacle scenes in a real browser: headless Chrome with WebGPU, driven over the DevTools
// protocol (same harness as scripts/demo_loco_check.mjs). For each scene it loads the page, lets it run for three
// simulated seconds and checks that there is no error banner or console error, that simulated time advances, and that
// every body's state is finite, slow and above the floor. Then, in the tide pool, it
//   1. picks the octopus up by the top of its mantle, holds it in the air (its arms keep waving), puts it back down, and
//      checks that it sits upright and crawls on;
//   2. picks up the pearl from the anemone and carries it off, and checks that it left the anemone. The tentacles nudge
//      the pearl about 20 mm off the anemone's axis, where one of them hides its centre from the default camera, so the
//      press goes where the demo's own picker says the pearl shows.
// Every wait counts simulated time, so the result does not depend on how fast the page happens to run.
//
//   PORT=8791 HOST=127.0.0.1 ./serve.sh &
//   node scripts/demo_tentacle_check.mjs http://127.0.0.1:8791 IMG_DIR [scene ...]
//
// Screenshots (NAME_0_loaded.png, NAME_1_running.png, tidepool_*.png) go to IMG_DIR. Needs Chrome; set CHROME to its
// binary if it is not in the macOS default place. No npm packages: node's built-in WebSocket and fetch.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const [baseUrl, imgDir, ...only] = process.argv.slice(2);
if (!baseUrl || !imgDir) {
  console.error('usage: node scripts/demo_tentacle_check.mjs http://HOST:PORT IMG_DIR [scene ...]');
  process.exit(2);
}
const SCENES = ['loco_octopus', 'loco_crabs', 'tentacle_conveyor', 'tentacle_anemones', 'tentacle_tangle', 'tentacle_stir', 'loco_tidepool'].filter((s) => !only.length || only.includes(s));
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = Number(process.env.CHROME_DEBUG_PORT || 9379);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-tentacle-check-'));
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
  let nextId = 1; const pending = new Map(); let logs = [];
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result); }
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') logs.push('error: ' + m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    else if (m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text).slice(0, 300));
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const id = nextId++; pending.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
  const evalJs = async (expr) => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  const shot = async (name) => { const r = await send('Page.captureScreenshot', { format: 'png' }); fs.writeFileSync(`${imgDir}/${name}.png`, Buffer.from(r.data, 'base64')); };
  const mouse = (type, x, y, extra = {}) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: type === 'mouseMoved' ? 0 : 1, ...extra });
  await send('Page.enable'); await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });

  const helpers = `window.__state = async () => {
    const d = window.sdfDemo, eng = d.engine;
    for (let k = 0; k < 400 && d.busy; k++) await new Promise((r) => setTimeout(r, 5));
    return eng.readState();
  };
  window.__probe = async (name, at = [0, 0, 0]) => {
    const d = window.sdfDemo, eng = d.engine, scn = eng.scenario, i = scn.bodies.findIndex((b) => b.name === name);
    const { poses, vels } = await window.__state();
    const o = i * 16, pos = [poses[o] + poses[o + 4], poses[o + 1] + poses[o + 5], poses[o + 2] + poses[o + 6]];
    const q = [poses[o + 8], poses[o + 9], poses[o + 10], poses[o + 11]];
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
    const zz = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
    return JSON.stringify({ pos, vel: [vels[i * 12], vels[i * 12 + 1], vels[i * 12 + 2]],
      tilt: Math.acos(Math.max(-1, Math.min(1, zz))), x, y, time: eng.simTime, grab: d.grab ? d.grab.name : null });
  };
  // where to press to pick NAME: the pixel within 12 px of its projected centre that the demo's own picker gives to it
  // and that lies deepest inside the part of it that shows (a body may be half hidden behind another)
  window.__aim = async (name, at = [0, 0, 0]) => {
    const p = JSON.parse(await window.__probe(name, at));
    const { pickBody, cameraRay } = await import('/src/core/picking.js');
    const d = window.sdfDemo, eng = d.engine, { poses } = await window.__state();
    const rect = document.getElementById('viewport').getBoundingClientRect();
    const cells = [];
    for (let j = -6; j <= 6; j++) for (let i = -6; i <= 6; i++) {
      const x = p.x + 2 * i, y = p.y + 2 * j;
      const ray = cameraRay(d.camera, ((x - rect.left) / rect.width) * 2 - 1, 1 - ((y - rect.top) / rect.height) * 2, rect.width / rect.height);
      const hit = pickBody(eng.scenario, poses, ray, { time: eng.simTime });
      cells.push({ i, j, x, y, on: Boolean(hit && hit.name === name) });
    }
    let best = null;
    for (const c of cells) {
      if (!c.on) continue;
      let room = 7;       // distance, in cells, to the nearest cell that is not this body (the border counts)
      room = Math.min(room, 7 - Math.abs(c.i), 7 - Math.abs(c.j));
      for (const o of cells) if (!o.on) room = Math.min(room, Math.hypot(o.i - c.i, o.j - c.j));
      const score = room - 0.01 * Math.hypot(c.i, c.j);
      if (!best || score > best.score) best = { ...c, score, room };
    }
    return JSON.stringify(best ? { ...p, x: best.x, y: best.y, shown: true, off: 2 * Math.hypot(best.i, best.j), room: 2 * best.room, part: cells.filter((c) => c.on).length / cells.length }
      : { ...p, shown: false, off: 0, room: 0, part: 0 });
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
    return JSON.stringify({ finite, vmax, fastest, zmin, lowest, time: eng.simTime });
  }`;
  const probe = async (name, at = [0, 0, 0]) => JSON.parse(await evalJs(`window.__probe(${JSON.stringify(name)}, ${JSON.stringify(at)})`));
  const all = async () => JSON.parse(await evalJs('window.__all()'));
  const aim = async (name, at = [0, 0, 0]) => JSON.parse(await evalJs(`window.__aim(${JSON.stringify(name)}, ${JSON.stringify(at)})`));
  const n = (v, d) => (typeof v === 'number' ? v.toFixed(d) : 'NaN');
  const fmt = (o) => `pos=(${o.pos.map((v) => n(v, 3))}) tilt=${n(o.tilt === null ? null : o.tilt * 180 / Math.PI, 1)} deg screen=(${n(o.x, 0)},${n(o.y, 0)}) t=${n(o.time, 2)}`;
  const pause = async (want) => { const playing = await evalJs('window.sdfDemo.isPlaying'); if (playing !== want) await evalJs(`document.getElementById('btn-play').click()`); await sleep(120); };
  // the headless page sometimes runs far below real time for a second or two, so every wait counts simulated time
  const simWait = async (sec, maxMs = 30000) => {
    const t0 = await evalJs('window.sdfDemo.engine.simTime'); const w0 = Date.now();
    while (Date.now() - w0 < maxMs && (await evalJs('window.sdfDemo.engine.simTime')) - t0 < sec) await sleep(40);
    return (await evalJs('window.sdfDemo.engine.simTime')) - t0;
  };
  const grabbed = () => evalJs('window.sdfDemo.grab ? window.sdfDemo.grab.name : null');
  const sane = async (when) => {
    const a = await all();
    check(a.finite && a.vmax < 5.0 && a.zmin > 0.0, `${when}: every body finite, slower than 5 m/s, centre above the floor (fastest ${a.fastest} ${n(a.vmax, 2)} m/s, lowest ${a.lowest} ${n(1e3 * a.zmin, 1)} mm, t=${n(a.time, 2)})`);
  };
  const load = async (scene) => {
    logs = [];
    await send('Page.navigate', { url: baseUrl.replace(/\/$/, '') + '/demo/?scene=' + scene });
    let ready = false;
    for (let k = 0; k < 480 && !ready; k++) { await sleep(250);    // the first page of a fresh profile compiles every pipeline: allow two minutes
      ready = await evalJs(`Boolean(window.sdfDemo && window.sdfDemo.engine && window.sdfDemo.engine.scenario && window.sdfDemo.engine.scenario.id === ${JSON.stringify(scene)})`).catch(() => false); }
    const banner = ready ? await evalJs(`(() => { const e = document.getElementById('error-banner'); return e && !e.classList.contains('hidden') ? e.textContent : ''; })()`) : 'page did not start';
    check(ready && banner === '', `${scene}: page loads without an error banner${banner ? ' (' + banner.slice(0, 200) + ')' : ''}`);
    if (ready) await evalJs(helpers);
    return ready;
  };
  const press = async (name, at = [0, 0, 0], where = null) => {
    const b = where ?? await probe(name, at);
    await mouse('mouseMoved', b.x, b.y, { buttons: 0 });
    await mouse('mousePressed', b.x, b.y);
    await sleep(500);
    return { b, x: b.x, y: b.y, got: await grabbed() };
  };
  const dragTo = async (from, to, steps = 24) => {
    for (let k = 1; k <= steps; k++) {
      await mouse('mouseMoved', from.x + (to.x - from.x) * k / steps, from.y + (to.y - from.y) * k / steps);
      await simWait(0.04, 2000);
    }
  };

  for (const scene of SCENES) {
    console.log(`== ${scene}`);
    if (!(await load(scene))) { await shot(`${scene}_failed`); continue; }
    await shot(`${scene}_0_loaded`);
    await pause(true);
    const ran = await simWait(3.0);
    await pause(false);
    check(ran >= 3.0, `${scene}: simulated time advances (${n(ran, 2)} s)`);
    await shot(`${scene}_1_running`);
    await sane(`${scene} after 3 s`);
    check(logs.length === 0, `${scene}: no console errors${logs.length ? ': ' + logs.slice(0, 3).join(' | ') : ''}`);

    if (scene !== 'loco_tidepool') continue;
    // 1. the octopus: up by the top of its mantle, held, down again
    let p = await press('octopus', [-0.03, 0, 0.1]);
    check(p.got === 'octopus', `the pointer picks the octopus up by its mantle (got ${p.got})`);
    await pause(true);
    const up = { x: p.x, y: p.y - 150 };
    await dragTo(p, up);
    await simWait(1.0);
    let o = await probe('octopus');
    console.log('octopus held:', fmt(o));
    check(o.pos[2] > 0.08, `the octopus is lifted off the floor (centre at ${n(1e3 * o.pos[2], 0)} mm)`);
    await shot('tidepool_2_octopus_held');
    await dragTo(up, p);
    await mouse('mouseReleased', p.x, p.y);
    await simWait(1.5);
    const o1 = await probe('octopus');
    await simWait(3.0);
    const o2 = await probe('octopus');
    await pause(false);
    console.log('octopus put down:', fmt(o1), '->', fmt(o2));
    check(o2.tilt < 0.35 && o2.pos[2] < 0.06, `put down, the octopus sits upright on its arms (tilt ${n(o2.tilt * 180 / Math.PI, 1)} deg, centre at ${n(1e3 * o2.pos[2], 0)} mm)`);
    const moved = Math.hypot(o2.pos[0] - o1.pos[0], o2.pos[1] - o1.pos[1]);
    check(moved > 0.03, `and crawls on (${n(1e3 * moved, 0)} mm in 3 s)`);
    await shot('tidepool_3_octopus_down');
    await sane('tide pool after the octopus was put down');
    // 2. the pearl: out of the anemone. Wait until the anemone is open (its period is 4 s; it is open near t = 4 k - 0.64 s)
    for (let k = 0; k < 200; k++) {
      const t = await evalJs('window.sdfDemo.engine.simTime');
      const c = 0.5 - 0.5 * Math.cos(2 * Math.PI * t / 4.0 + 1.0);
      if (c < 0.03) break;
      await pause(true); await simWait(0.05, 2000);
    }
    await pause(false);
    // the tentacles nudge the pearl off the anemone's axis and one of them may stand in front of its centre: press
    // where it shows, as a person would
    let where = await aim('pearl');
    for (let k = 0; k < 40 && !(where.shown && where.room >= 4); k++) { await pause(true); await simWait(0.25, 3000); await pause(false); where = await aim('pearl'); }
    console.log(`pearl shows: ${where.shown}, ${n(100 * where.part, 0)}% of the 26 px square about its centre, pressed ${n(where.off, 0)} px from its centre, ${n(where.room, 0)} px inside the part that shows, t=${n(where.time, 2)}`);
    p = await press('pearl', [0, 0, 0], where);
    check(p.got === 'pearl', `the pointer picks the pearl up from the open anemone, pressed where it shows (got ${p.got})`);
    await pause(true);
    const away = { x: p.x + 60, y: p.y - 170 };
    await dragTo(p, away, 16);
    await dragTo(away, { x: away.x + 160, y: away.y + 60 }, 16);
    await mouse('mouseReleased', away.x + 160, away.y + 60);
    await simWait(2.0);
    await pause(false);
    const pearl = await probe('pearl');
    console.log('pearl:', fmt(pearl));
    check(Math.hypot(pearl.pos[0], pearl.pos[1]) > 0.1, `carried off and let go, the pearl is no longer on the anemone (${n(1e3 * Math.hypot(pearl.pos[0], pearl.pos[1]), 0)} mm from its axis)`);
    await shot('tidepool_4_pearl_away');
    await sane('tide pool at the end');
    check(logs.length === 0, `${scene}: no console errors after the drags${logs.length ? ': ' + logs.slice(0, 3).join(' | ') : ''}`);
  }
  console.log(failures.length ? `${failures.length} FAILED` : 'all ok');
  done(failures.length ? 1 : 0);
} catch (err) {
  console.error(err);
  done(1);
}
