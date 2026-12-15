#!/usr/bin/env node
// Loads every page of the site in headless Chrome, driven over the DevTools protocol, and saves a picture of each.
// Exits non-zero if a page throws, logs an error, asks for a file that is not there, or does not show what it should
// (the results table, the scene cards, the pair counts, a running demo).
//
//   npm start &                                              # or any static server on a built copy of the site
//   node scripts/site_check.mjs http://127.0.0.1:8080 IMG_DIR
//   node scripts/site_check.mjs https://mikolalysenko.github.io/sdf-avbd IMG_DIR
//   WIDTH=390 node scripts/site_check.mjs http://127.0.0.1:8080 IMG_DIR      # as a phone sees it
//
// At every width a page must also fit: nothing may make it scroll sideways (the demo page, a full-window canvas,
// is exempt).
//
// Needs Chrome (set CHROME to its binary if it is not in the macOS default place) with WebGPU for the demo page.
// No npm packages.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const [baseUrl, imgDir] = process.argv.slice(2);
if (!baseUrl || !imgDir) {
  console.error('usage: node scripts/site_check.mjs http://HOST:PORT[/PATH] IMG_DIR');
  process.exit(2);
}
const base = baseUrl.replace(/\/$/, '') + '/';

// name, path, [what must be true, as an expression evaluated in the page, and its description]
const PAGES = [
  ['overview', '', [
    ['document.querySelectorAll("#tiles .tile").length === 4', 'four figures at the top'],
    ['!document.getElementById("status").textContent.includes("Loading")', 'the status box is filled in'],
    ['document.querySelectorAll("#featured figure").length >= 3', 'featured recordings'],
    ['document.querySelector("#hero-media video") !== null', 'a recording at the top'],
  ]],
  ['method', 'method/', [
    ['document.querySelectorAll("#funnel-bar > *").length >= 2', 'the pair counts are drawn'],
    ['document.querySelectorAll("#stack-chart svg .col").length >= 20', 'the counts along the run are drawn'],
    ['document.querySelectorAll("#map tr").length >= 8', 'the table of stages'],
    ['document.querySelectorAll("#contact-clips video").length >= 1', 'recordings with the contact overlay'],
  ]],
  ['results', 'results/', [
    ['document.querySelectorAll("#table tbody tr.row").length === 65', 'a row for each of the 65 scenes'],
    ['document.querySelectorAll("#meters .track").length === 14', 'a meter for each of the 14 benchmark scenes'],
    ['document.querySelectorAll("#scatter circle").length >= 60', 'the scatter plot'],
    ['document.querySelectorAll("#tiles .tile").length === 4', 'four figures at the top'],
    ['document.querySelectorAll("#stages .bar").length >= 5', 'the step time by stage'],
  ]],
  ['scenes', 'scenes/', [
    ['document.querySelectorAll("#cards article").length === 65', 'a card for each of the 65 scenes'],
    ['document.querySelectorAll("#cards .shot.clip img").length === 65', 'a recording on every card'],
    ['[...document.querySelectorAll("#cards .shot.clip img")].slice(0, 3).every((i) => i.complete && i.naturalWidth > 0)', 'the first stills load'],
  ]],
  ['scene_detail', 'scenes/#05_mechanical_clock', [
    ['document.getElementById("detail").open === true', 'the detail dialog opens from the address'],
    ['document.querySelectorAll("#detail .strip img").length === 3', 'three stills in the dialog'],
  ]],
  ['principles', 'principles/index.html', [['document.querySelectorAll("a[href]").length > 3', 'links']]],
  ['principles_contact', 'principles/contact.html', [['document.querySelector("canvas") !== null', 'a canvas']]],
  ['principles_solver', 'principles/solver.html', [['document.querySelector("canvas") !== null', 'a canvas']]],
  ['principles_moving', 'principles/moving.html', [['document.querySelector("canvas") !== null', 'a canvas']]],
  ['demo', 'demo/?scene=05_mechanical_clock&play=1', [
    ['Boolean(window.sdfDemo && window.sdfDemo.engine)', 'the engine starts (needs WebGPU)'],
    ['window.sdfDemo.isPlaying === true && window.sdfDemo.engine.stepIndex > 30', 'the scene runs'],
    ['(() => { const e = document.getElementById("error-banner"); return !e || e.classList.contains("hidden"); })()', 'no error banner'],
    ['!document.getElementById("scene-title").textContent.startsWith("Loading")', 'the scene is loaded and named'],
  ]],
];

const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = Number(process.env.CHROME_DEBUG_PORT || 9393);
const width = Number(process.env.WIDTH || 1280), height = width < 700 ? 844 : 900;
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-site-check-'));
fs.mkdirSync(imgDir, { recursive: true });
const failures = [];
const check = (ok, what) => { console.log((ok ? '  ok   ' : '  FAIL ') + what); if (!ok) failures.push(what); };
const proc = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profileDir}`, '--enable-unsafe-webgpu', '--enable-features=WebGPU', '--use-angle=metal',
  '--autoplay-policy=no-user-gesture-required', '--no-first-run', '--no-default-browser-check', '--disable-extensions', `--window-size=${Math.max(width, 500)},${height}`, '--hide-scrollbars', 'about:blank'], { stdio: 'ignore' });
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
  let requests = 0;
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result); }
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') logs.push('error: ' + m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    else if (m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text).slice(0, 400));
    else if (m.method === 'Network.loadingFailed' && !m.params.canceled) logs.push('load failed: ' + m.params.errorText);
    else if (m.method === 'Network.responseReceived') { requests += 1; if (m.params.response.status >= 400) logs.push(`http ${m.params.response.status}: ${m.params.response.url}`); }
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const id = nextId++; pending.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
  const evaluate = async (expr) => (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })).result.value;
  await send('Page.enable'); await send('Runtime.enable'); await send('Network.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 700 });

  for (const [name, page, wants] of PAGES) {
    logs = []; requests = 0;
    await send('Page.navigate', { url: 'about:blank' });
    await send('Page.navigate', { url: base + page });
    for (let k = 0; k < 400; k++) { await sleep(50); if (await evaluate('document.readyState').catch(() => '') === 'complete') break; }
    for (const [expr, what] of wants) {
      let ok = false;
      for (let k = 0; k < 240 && !ok; k++) { ok = await evaluate(expr).catch(() => false); if (!ok) await sleep(125); }
      check(ok === true, `${name}: ${what}`);
    }
    await sleep(400);
    if (name !== 'demo') {
      // walk down the page so pictures that load only when they come near the screen are asked for, then look at them
      const tall = await evaluate('Math.ceil(document.documentElement.scrollHeight)');
      for (let y = 0; y < tall; y += height) { await evaluate(`window.scrollTo(0, ${y})`); await sleep(60); }
      await evaluate('window.scrollTo(0, 0)');
      let broken = '?';
      for (let k = 0; k < 80; k++) {
        broken = await evaluate('(() => { const im = [...document.images].filter((i) => i.getClientRects().length); const wait = im.filter((i) => !i.complete).length; return wait ? "waiting" : im.filter((i) => i.naturalWidth === 0).map((i) => i.currentSrc.split("/").pop()).slice(0, 4).join(", "); })()');
        if (broken !== 'waiting') break;
        await sleep(125);
      }
      check(broken === '', `${name}: every picture loads${broken ? ' -- ' + broken : ''}`);
      const wide = await evaluate('(() => { const w = document.documentElement.clientWidth; const over = [...document.querySelectorAll("body *")].filter((e) => !e.closest("dialog:not([open])") && e.getBoundingClientRect().right > w + 1 && getComputedStyle(e).position !== "fixed" && ![...(function* (n) { for (let p = n.parentElement; p; p = p.parentElement) yield p; })(e)].some((p) => /auto|scroll|hidden/.test(getComputedStyle(p).overflowX))); return over.slice(0, 4).map((e) => e.tagName.toLowerCase() + (e.id ? "#" + e.id : "") + (e.className && e.className.baseVal === undefined ? "." + String(e.className).trim().split(/\\s+/).join(".") : "") + " to " + Math.round(e.getBoundingClientRect().right)).join(", "); })()');
      check(wide === '', `${name}: fits a ${width} px screen${wide ? ' -- sticking out: ' + wide : ''}`);
    }
    const h = await evaluate('Math.ceil(document.documentElement.scrollHeight)');
    const png = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { x: 0, y: 0, width, height: Math.min(h, width < 700 ? 9000 : 6000), scale: 1 } });
    fs.writeFileSync(path.join(imgDir, name + '.png'), Buffer.from(png.data, 'base64'));
    check(logs.length === 0, `${name}: ${requests} files, no errors${logs.length ? ' -- ' + [...new Set(logs)].join(' | ') : ''}`);
  }
  console.log(failures.length ? `${failures.length} FAILED` : 'all pages ok');
  done(failures.length ? 1 : 0);
} catch (e) {
  console.error(e);
  done(1);
}
