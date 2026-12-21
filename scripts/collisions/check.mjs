// Run after starting the server, or point at a published site root.
// node scripts/collisions/check.mjs http://127.0.0.1:8080/ [--live]
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { closeBrowser, openDevTools, waitForScene } from '../devtools.mjs';
import { checkGLSL } from './check_glsl.mjs';

const base = process.argv[2];
if (!base) throw Error('Supply the site root and optionally --live');
const guide = new URL('collisions/', base.replace(/\/?$/, '/')).href;
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'sdf-guide-'));
const chrome = spawn(process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
  '--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + temp, '--no-first-run',
  '--no-default-browser-check', '--disable-extensions', '--disable-background-networking', '--hide-scrollbars',
  '--disable-component-update', 'about:blank',
], { stdio: 'ignore' });
const errors = [];
let ws;
try {
  let tab;
  for (let i = 0; i < 120 && !tab; ++i) {
    await delay(100);
    try {
      const port = fs.readFileSync(path.join(temp, 'DevToolsActivePort'), 'utf8').split('\n')[0];
      tab = (await (await fetch('http://127.0.0.1:' + port + '/json/list')).json()).find(t => t.type === 'page');
    } catch { /* profile is still opening */ }
  }
  assert.ok(tab, 'Chrome did not start');
  ws = new WebSocket(tab.webSocketDebuggerUrl);
  const send = await openDevTools(ws, ({ method, params: p }) => {
    if (method === 'Runtime.exceptionThrown') errors.push(p.exceptionDetails.exception?.description ?? p.exceptionDetails.text);
    if (method === 'Runtime.consoleAPICalled' && p.type === 'error') errors.push(p.args.map(a => a.value ?? a.description).join(' '));
    if (method === 'Network.responseReceived' && p.response.status >= 400) errors.push(p.response.status + ' ' + p.response.url);
  });
  for (const method of ['Page.enable', 'Runtime.enable', 'Network.enable']) await send(method);
  const evaluate = async expression => {
    const res = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (res.exceptionDetails) throw Error(res.exceptionDetails.exception?.description ?? res.exceptionDetails.text);
    return res.result.value;
  };
  const wait = async expression => {
    for (let i = 0; i < 160; ++i) {
      if (await evaluate(expression).catch(() => false)) return;
      await delay(125);
    }
    throw Error('Timeout waiting for ' + expression + '\n' + errors.join('\n'));
  };
  const resize = width => send('Emulation.setDeviceMetricsOverride',
    { width, height: 870, deviceScaleFactor: 1, mobile: width < 600 });
  await resize(1280);
  await send('Page.navigate', { url: guide + '#solver' });
  await wait('document.body?.dataset.ready === "true"');
  const solverReady = 'document.querySelector("#solver")?.dataset.loaded === "true"';
  await wait(solverReady);
  const source = await evaluate('(' + checkGLSL.toString() + ')()');
  console.log('OK displayed GLSL, copy, download and eight GPU projection checks');
  // This function runs in the test page. Exercise real controls and read only
  // the visible results. Do not advance a simulation to create any figures.
  async function inspect() {
    const $ = selector => document.querySelector(selector);
    const $$ = selector => [...document.querySelectorAll(selector)];
    const expect = (ok, message) => { if (!ok) throw Error(innerWidth + 'px ' + message); };
    const fit = name => {
      const doc = document.documentElement;
      expect(doc.scrollWidth <= doc.clientWidth + 1, name + ' overflows ' + doc.scrollWidth);
    };
    const click = (s, i = 0) => { $$(s)[i].click(); fit(s); };
    const set = (s, value) => {
      $(s).value = value;
      $(s).dispatchEvent(new Event('input', { bubbles: true }));
    };
    for (const detail of $$('details')) detail.open = true;
    fit('expanded details');
    for (const [i, [keyword, load, friction]] of [['return vec3', '0.00', '0.00'],
      ['return F', '4.00', '2.00'], ['inversesqrt', '4.00', '1.20']].entries()) {
      click('#solver .cases button', i);
      expect($('#solver .active').textContent.includes(keyword), 'highlighted branch');
      expect($('#solver .pressure').textContent === load + ' N' &&
        $('#solver .kept').textContent === friction + ' N', 'contact forces');
      for (const el of $$('#solver .lesson, #solver .source, #solver .numbers')) {
        expect(el.scrollWidth <= el.clientWidth + 1, 'solver example clipped');
      }
    }
    click('#stages button', 0);
    click('#stage-controls input');
    click('#next');
    for (const [i, n] of [8, 16, 32].entries()) {
      click('#stage-controls button', i);
      expect($$('#section .cell').length === n*n, 'grid');
      set('#stage-controls input', 1);
      expect($('#stage-story').innerText.includes('Positive'), 'empty cell');
      $('#section [data-cell="5"]').dispatchEvent(new MouseEvent('click', { bubbles: true }));
      expect($('#stage-controls input').value === '6', 'selected cell');
    }
    click('#next');
    set('#stage-controls input', 100);
    expect($('#stage-story').innerText.includes('11.65'), 'seeds');
    click('#next');
    click('#stage-controls button', 1);
    expect($('#stage-story').innerText.includes('0.894'), 'right normal');
    click('#next');
    expect($('#stage-story').innerText.includes('1.955 N'), 'support');
    click('#back');
    click('#sweep-presets button', 2);
    expect($('#chord').value === '1000', 'predicted pose');
    click('#sweep-presets button', 1);
    expect($('#fraction').value === '59.2%', 'entry fraction');

    for (const [j, E] of [3000, 6000].entries()) {
      click('#modulus button', j);
      for (const [i, mu] of [0, .1, .3, .6].entries()) {
        click('#friction button', i);
        click('#peak');
        const json = JSON.parse(decodeURIComponent($('#impact-input').href.split(',')[1]));
        expect(json.bodies.every(b => b.mu === mu) && json.bodies[1].material.E === E, 'download parameters');
        expect(Number($('#impact-time input').value) >= 23 && Number($('#impact-time input').value) <= 25, 'flattest sample');
        click('#impact-view button', 1);
        expect($('#impact').innerHTML.includes('Rest shape') && !$('#material-key').hidden, 'material markers');
        click('#impact-view button', 0);
        set('#impact-time input', 20);
        expect($('#loads').innerText.includes('Unloaded row'), 'unloaded');
      }
    }
    click('#reverse');
    expect($('#contributions').innerText.includes('−1.893') && $('#contributions').innerText.includes('+0.546'), 'friction reversal');
    expect($('#compare').value === 'modulus', 'stiffness outline');
    click('#modulus button', 0);
    click('#impact-view button', 1);
    expect($('#impact').textContent.includes('1.51 mm'), 'tracked height');
    click('#impact-presets button', 1);
    expect($('#loads').innerText.includes('11.39 N'), 'first load');
    click('#modes button', 0);
    expect($('#moving-story').innerText.includes('13.01'), 'wave');
    click('#modes button', 1);
    click('#motion-presets button', 4);
    expect($('#moving-story').innerText.includes('−83.54'), 'cutout');
    for (const [i, no] of [14, 4, 5, 7].entries()) {
      click('#cases button', i);
      const images = $$('#strip img');
      await Promise.all(images.map(im => im.decode()));
      expect(images.length === 3 && images.every(im => im.naturalWidth === 640), 'strip ' + no);
    }
    click('#cases button');
    for (const [i,n] of [[0,0], [2,371], [15,643]]) {
      set('#map-time', i);
      expect(Number($('#brick-count').textContent) === n, 'displacements');
    }
    click('#stat button', 1);
    expect($$('#timings .scene')[13].innerText.includes('4.777'), '95th percentile');
    click('#stat button');
    for (let i = 0; i < 14; ++i) {
      click('#timings .scene button', i);
      expect($('#queue').innerText.includes('steps'), 'queue ' + i);
    }
    expect($('#queue').innerText.includes('91.4%'), 'carried share');
    expect(!/NaN|undefined|Infinity/.test(document.body.innerText), 'invalid values');
    fit('inspection');
  }
  for (const width of [1280, 820, 390, 320, 1024]) {
    await resize(width);
    await delay(150);
    await evaluate('(' + inspect.toString() + ')()');
    console.log('OK ' + width + 'px, all controls, downloads, figures and work queues');
  }
  await evaluate('document.querySelector("#impact-time button").click()');
  await wait('Number(document.querySelector("#impact-time input").value) > 19');
  await evaluate('document.querySelector("#motion-time button").click()');
  await wait('document.querySelector("#impact-time button").textContent === "Play" && Number(document.querySelector("#motion-time input").value) > 72');
  await evaluate('document.querySelector("#motion-time button").click()');
  await send('Page.navigate', { url: guide + '?case=07#results' });
  await wait('document.body?.dataset.ready === "true" && document.querySelector("#result-story").innerText.includes("4.32 mm/s")');
  assert.ok(await evaluate('document.querySelector("#queue").innerText.includes("13,776") && document.getElementById("map").hidden'));
  await send('Page.navigate', { url: guide + '?case=08_portable_hole_and_wave#timing' });
  await wait('document.body?.dataset.ready === "true" && document.querySelector("#queue").innerText.includes("2,874")');
  console.log('OK direct links from the verification results to frames and counts');
  const url = guide + '?mu=0.3&E=6000&frame=25&outline=modulus&view=material#forces';
  await send('Page.navigate', { url });
  await wait('document.body?.dataset.ready === "true" && document.querySelector("#loads").innerText.includes("46.53 mm")');
  assert.equal(await evaluate('document.querySelector("#frame-link").href'), url);
  const live = await evaluate('document.querySelector("[data-live=glancing]").href');
  const cradle = await evaluate('document.querySelector("[data-live=cradle]").href');
  const assets = await evaluate(`Promise.all(['sdf-contact.pdf', 'preview.png'].map(async file => {
    const res = await fetch(file);
    return [res.ok, res.headers.get('content-type').split(';')[0], (await res.arrayBuffer()).byteLength > 10000];
  }))`);
  assert.deepEqual(assets, [[true, 'application/pdf', true], [true, 'image/png', true]]);
  console.log('OK playback, share URL, PDF and preview');
  if (process.argv.includes('--live')) {
    await send('Page.navigate', { url: live + '#solver' });
    assert.ok(await waitForScene(evaluate, 'glancing', 60));
    await wait('!sdfDemo.busy && sdfDemo.engine.stepIndex === 100');
    assert.deepEqual(await evaluate(`[sdfDemo.isPlaying, sdfDemo.engine.scenario.raw.bodies[1].mu,
      sdfDemo.engine.scenario.raw.bodies[1].material.E, document.getElementById("chk-contacts").checked]`),
    [false, .3, 6000, true]);
    const back = new URL(await evaluate('document.getElementById("guide-link").href'));
    for (const [k,v] of new URL(url).searchParams) assert.equal(back.searchParams.get(k), v);
    assert.equal(back.hash, '#forces');
    await wait(solverReady);
    assert.equal(await evaluate('document.querySelector("#solver[open] .source").textContent'), source);
    await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
    await wait('!document.getElementById("solver").open && !location.hash');
    assert.ok(await evaluate('!sdfDemo.isPlaying && sdfDemo.engine.stepIndex === 100'));
    await send('Page.navigate', { url: cradle });
    assert.ok(await waitForScene(evaluate, 'cradle', 60));
    await wait('sdfDemo.engine.stepIndex > 0 && document.getElementById("chk-contacts").checked');
    await evaluate('document.getElementById("solver-link").click()');
    await wait(solverReady);
    await delay(150);
    const held = await evaluate('sdfDemo.engine.stepIndex');
    await delay(250);
    assert.equal(await evaluate('sdfDemo.engine.stepIndex'), held);
    await evaluate('document.querySelector("#solver .close").click()');
    await wait('sdfDemo.engine.stepIndex > ' + held);
    console.log('OK WebGPU handoff, paused frame 25, guide link and solver pause/resume');
  }
  await send('Page.addScriptToEvaluateOnNewDocument', { source: 'Object.defineProperty(navigator, "gpu", {value: undefined})' });
  await send('Page.navigate', { url: live + '#solver' });
  await wait('location.pathname.endsWith("/collisions/") && location.hash === "#solver" && ' + solverReady);
  assert.equal(await evaluate('document.querySelector("#solver .source").textContent'), source);
  await wait('document.body?.dataset.ready === "true" && document.querySelector("#loads").innerText.includes("46.53 mm")');
  await send('Page.navigate', { url: live });
  await wait('location.search.includes("recorded=1") && document.body?.dataset.ready === "true"');
  assert.ok(await evaluate('document.querySelector("[data-live=glancing]").hidden && document.querySelector("#loads").innerText.includes("46.53 mm")'));
  console.log('OK automatic fallback without WebGPU');
  assert.deepEqual(errors, []);
} finally {
  ws?.close();
  await closeBrowser(chrome, temp);
}
