#!/usr/bin/env node
// Loads the 2D principles pages (web/principles) in headless Chrome, driven over the DevTools protocol, and saves
// pictures of each: stills at chosen simulated times, then the live pages after they have run and been dragged.
// Exits non-zero if a page throws, logs an error, does not advance its simulated time, or ignores a drag.
//
//   PORT=8492 HOST=127.0.0.1 ./serve.sh &
//   node scripts/principles_check.mjs http://127.0.0.1:8492 IMG_DIR [name-filter]
//
// Needs Chrome (set CHROME to its binary if it is not in the macOS default place). No npm packages. No GPU needed:
// these pages run on the CPU. Waits are in simulated time (window.sim.t), never in wall-clock time.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const [baseUrl, imgDir, filter = ''] = process.argv.slice(2);
if (!baseUrl || !imgDir) {
  console.error('usage: node scripts/principles_check.mjs http://HOST:PORT IMG_DIR [name-filter]');
  process.exit(2);
}
const base = baseUrl.replace(/\/$/, '') + '/principles/';

// name, page and query; `still` pages run to a simulated time by themselves and then set window.ready
const STILLS = [
  ['index', 'index.html', ''],
  ['contact_mouth', 'contact.html', 'still=1'],
  ['contact_rejected', 'contact.html', 'still=1&bx=0.56&by=0.36&ba=0.4'],
  ['contact_tip', 'contact.html', 'still=1&bx=0.33&by=0.42&ba=0.1'],
  ['contact_flat', 'contact.html', 'still=1&a=sharp+box&b=rounded+box&bx=0.05&by=0.371&ba=0'],
  ['contact_ring', 'contact.html', 'still=1&a=ring&b=gear&bx=0.045&by=-0.03&ba=0.5'],
  ['solver_stack_0', 'solver.html', 'still=1&scene=stack&run=0'],
  ['solver_stack_1', 'solver.html', 'still=1&scene=stack&run=0.5'],
  ['solver_stack_2', 'solver.html', 'still=1&scene=stack&run=4'],
  ['solver_stack_few_sweeps', 'solver.html', 'still=1&scene=stack&height=8&iterations=4&run=4'],
  ['solver_slope_0', 'solver.html', 'still=1&scene=slope&run=0'],
  ['solver_slope_1', 'solver.html', 'still=1&scene=slope&run=0.8'],
  ['solver_slope_2', 'solver.html', 'still=1&scene=slope&run=5'],
  ['solver_pile_0', 'solver.html', 'still=1&scene=pile&run=0'],
  ['solver_pile_1', 'solver.html', 'still=1&scene=pile&run=0.45'],
  ['solver_pile_2', 'solver.html', 'still=1&scene=pile&run=5'],
  ['solver_peg_0', 'solver.html', 'still=1&scene=peg&run=0'],
  ['solver_peg_1', 'solver.html', 'still=1&scene=peg&run=0.7'],
  ['solver_peg_2', 'solver.html', 'still=1&scene=peg&run=5'],
  ['moving_crawler_0', 'moving.html', 'still=1&scene=crawler&run=0'],
  ['moving_crawler_1', 'moving.html', 'still=1&scene=crawler&run=3'],
  ['moving_crawler_2', 'moving.html', 'still=1&scene=crawler&run=9'],
  ['moving_crawler_ice', 'moving.html', 'still=1&scene=crawler&friction=0&run=6'],
  ['moving_bump_0', 'moving.html', 'still=1&scene=bump&run=0'],
  ['moving_bump_1', 'moving.html', 'still=1&scene=bump&run=2.4'],
  ['moving_bump_2', 'moving.html', 'still=1&scene=bump&run=6'],
];
// live pages: wait for this much simulated time, then drag from one canvas fraction to another
const LIVE = [
  ['live_contact', 'contact.html', '', 0.5, [0.66, 0.49], [0.3, 0.2]],
  ['live_solver', 'solver.html', 'scene=stack', 1.5, [0.5, 0.5], [0.72, 0.25]],
  ['live_moving', 'moving.html', 'scene=crawler', 2.0, [0.71, 0.725], [0.6, 0.4]],
];

const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = Number(process.env.CHROME_DEBUG_PORT || 9391);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-principles-check-'));
fs.mkdirSync(imgDir, { recursive: true });
const failures = [];
const check = (ok, what) => { console.log((ok ? '  ok   ' : '  FAIL ') + what); if (!ok) failures.push(what); };
const proc = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profileDir}`, '--no-first-run',
  '--no-default-browser-check', '--disable-extensions', '--window-size=1280,900', '--hide-scrollbars', 'about:blank'], { stdio: 'ignore' });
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
  let nextId = 1;
  const pending = new Map();
  let logs = [];
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result); }
    else if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) logs.push(m.params.type + ': ' + m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    else if (m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text).slice(0, 400));
    else if (m.method === 'Network.loadingFailed') logs.push('load failed: ' + m.params.errorText);
    else if (m.method === 'Network.responseReceived' && m.params.response.status >= 400) logs.push(`http ${m.params.response.status}: ${m.params.response.url}`);
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const id = nextId++; pending.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
  const evaluate = async (expr) => (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })).result.value;
  await send('Page.enable'); await send('Runtime.enable'); await send('Network.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

  const open = async (page, q) => {
    logs = [];
    await send('Page.navigate', { url: base + page + (q ? '?' + q : '') });
    for (let k = 0; k < 200; k++) { await sleep(50); if (await evaluate('document.readyState') === 'complete') break; }
  };
  const until = async (expr, what, tries = 600) => {
    for (let k = 0; k < tries; k++) { if (await evaluate(expr)) return true; await sleep(50); }
    check(false, `${what}: gave up waiting for ${expr}`);
    return false;
  };
  const shot = async (name, whole = true) => {
    let clip;
    if (whole) {
      const h = await evaluate('Math.ceil(document.documentElement.scrollHeight)');
      clip = { x: 0, y: 0, width: 1280, height: Math.min(h, 4000), scale: 1 };
    }
    const png = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: whole, ...(clip ? { clip } : {}) });
    fs.writeFileSync(path.join(imgDir, name + '.png'), Buffer.from(png.data, 'base64'));
  };

  for (const [name, page, q] of STILLS) {
    if (!name.includes(filter)) continue;
    await open(page, q);
    const ok = q.includes('still') ? await until('window.ready === true', name) : true;
    await sleep(100);
    await shot(name, name === 'index' || name.endsWith('_2') || name === 'contact_mouth');
    check(ok && logs.length === 0, `${name}: drawn without errors${logs.length ? ' -- ' + logs.join(' | ') : ''}`);
  }

  for (const [name, page, q, t, from, to] of LIVE) {
    if (!name.includes(filter)) continue;
    await open(page, q);
    const ran = await until(`window.sim && window.sim.t >= ${t}`, name);
    const box = await evaluate(`(() => { const r = document.getElementById('view').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()`);
    const at = (f) => [box[0] + f[0] * box[2], box[1] + f[1] * box[3]];
    const [x0, y0] = at(from), [x1, y1] = at(to);
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: x0, y: y0 });
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: x0, y: y0, button: 'left', buttons: 1, clickCount: 1 });
    const t0 = await evaluate('window.sim.t');
    const before = await evaluate('JSON.stringify(window.sim.watch())'); // the body the press took hold of
    for (let k = 1; k <= 12; k++) {
      await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: x0 + (x1 - x0) * k / 12, y: y0 + (y1 - y0) * k / 12, button: 'left', buttons: 1 });
      await until(`window.sim.t >= ${t0 + 0.05 * k}`, name);
    }
    await until(`window.sim.t >= ${t0 + 1.2}`, name);
    const held = await evaluate('JSON.stringify(window.sim.watch())');
    await shot(name + '_held', false);
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: x1, y: y1, button: 'left', buttons: 0, clickCount: 1 });
    await until(`window.sim.t >= ${t0 + 2.5}`, name);
    await shot(name + '_after', false);
    const a = JSON.parse(before), b = JSON.parse(held);
    const moved = Math.hypot(b.x - a.x, b.y - a.y);
    check(ran && logs.length === 0, `${name}: runs without errors${logs.length ? ' -- ' + logs.join(' | ') : ''}`);
    check(a.grabbed && b.grabbed && moved > 0.02, `${name}: the press took hold of a body and it followed the pointer (moved ${moved.toFixed(3)} m)`);
    check(Number.isFinite(b.x) && b.deepest > -2e-3, `${name}: nothing sank while it was held (deepest overlap ${(b.deepest * 1e3).toFixed(2)} mm)`);
  }
} catch (e) {
  check(false, 'check ran to the end: ' + (e && e.message));
}
console.log(failures.length ? `${failures.length} FAILED` : 'all ok');
done(failures.length ? 1 : 0);
