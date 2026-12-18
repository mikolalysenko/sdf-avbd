import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { closeBrowser, openDevTools, startupSeconds, waitForScene, waitForSimulation } from '../scripts/devtools.mjs';

test('A slow compilation allowance only extends the requested WebGPU startup wait', () => {
  for (const initial of [30, 40, 120]) {
    assert.equal(startupSeconds(initial, ''), initial);
    assert.equal(startupSeconds(initial, '1'), initial);
    assert.equal(startupSeconds(initial, '300'), 300);
  }
  for (const invalid of ['0', '1.5', '-1', 'later', 'Infinity']) {
    assert.throws(() => startupSeconds(30, invalid), /WEBGPU_STARTUP_SECONDS/);
  }
});

test('A scene change waits for the requested engine even when the old scene still exists', async () => {
  const { runInNewContext } = await import('node:vm');
  const page = { sdfDemo: { engine: { scenario: { id: 'first' } } } };
  let tries = 0;
  const evaluate = async code => {
    if (++tries === 2) throw Error('document replaced');
    if (tries === 3) page.sdfDemo.engine.scenario.id = 'second';
    return runInNewContext(code, { window: page });
  };
  assert.equal(await waitForScene(evaluate, 'second', 2), true);
  assert.equal(tries, 3);
});

test('browser checks keep their temporary profile until the browser exits', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'profile-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const browser = Object.assign(new EventEmitter(), { exitCode: null, signalCode: null });
  browser.kill = signal => {
    assert.equal(signal, 'SIGTERM');
    setImmediate(() => {
      fs.writeFileSync(path.join(dir, 'last-session'), '');
      browser.signalCode = signal;
      browser.emit('exit', null, signal);
    });
  };
  await closeBrowser(browser, dir);
  assert.equal(fs.existsSync(dir), false);
  await closeBrowser(browser, dir); // handle an already exited browser too
});

test('browser checks revisit a nonempty profile after a late cache write', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'profile-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const remove = t.mock.method(fs, 'rmSync');
  remove.mock.mockImplementationOnce(() => {
    fs.writeFileSync(path.join(dir, 'late-cache'), '');
    throw Object.assign(new Error('cache changed during cleanup'), { code: 'ENOTEMPTY' });
  });
  await closeBrowser({ exitCode: 0 }, dir);
  assert.equal(remove.mock.callCount(), 2);
  assert.equal(fs.existsSync(dir), false);
});

test('Browser checks measure elapsed simulation time and reject partial runs', async () => {
  const clock = (...times) => async expr => {
    assert.equal(expr, 'window.sdfDemo.engine.simTime');
    return times.shift();
  };
  assert.equal(await waitForSimulation(clock(7, 7.1, 8.25), 1, 20000, 1), 1.25);
  await assert.rejects(waitForSimulation(clock(7, 7.125), 1, 0), /timed out.*0\.125 of 1/);
  await assert.rejects(waitForSimulation(clock(7, 0), 1, 20000), /reset/);
  await assert.rejects(waitForSimulation(clock(7, Infinity), 1, 20000), /Invalid simulation/);
  await assert.rejects(waitForSimulation(clock(undefined), 1, 20000), /Invalid simulation/);
});

function connect() {
  const messages = [], events = [];
  const ws = { readyState: WebSocket.OPEN, send: (s) => messages.push(JSON.parse(s)) };
  const client = openDevTools(ws, (e) => events.push(e));
  const emit = (m) => ws.onmessage({ data: JSON.stringify(m) });
  return { ws, messages, events, client, emit };
}

test('DevTools routes events and out-of-order responses without dropping errors', async () => {
  const { ws, messages, events, client, emit } = connect();
  ws.onopen();
  const send = await client;
  const a = send('Page.enable'), b = send('Runtime.evaluate', { expression: '2' });
  const event = { method: 'Runtime.exceptionThrown' };
  emit(event);
  emit({ id: messages[1].id, error: { message: 'bad args' } });
  emit({ id: messages[0].id, result: {} });
  await assert.rejects(b, /Runtime.evaluate.*bad args/);
  assert.deepEqual(await a, {});
  assert.deepEqual(events, [event]);
});

test('browser exit rejects startup, pending and future DevTools requests', async () => {
  const early = connect();
  early.ws.onclose({ code: 1006 });
  await assert.rejects(early.client, /1006/);

  const { ws, messages, client } = connect();
  ws.onopen();
  const send = await client;
  const a = send('Runtime.evaluate'), b = send('Page.captureScreenshot');
  ws.onclose({ code: 1006 });
  await assert.rejects(a, /Runtime.evaluate.*1006/);
  await assert.rejects(b, /Page.captureScreenshot.*1006/);
  await assert.rejects(send('Page.navigate'), /1006/);
  assert.equal(messages.length, 2);
});

test('a renderer crash ends the check even if the browser socket is still open', async () => {
  const { ws, client, emit } = connect();
  ws.onopen();
  const send = await client;
  const a = send('Runtime.evaluate');
  emit({ method: 'Inspector.targetCrashed' });
  await assert.rejects(a, /targetCrashed/);
  await assert.rejects(send('Runtime.evaluate'), /targetCrashed/);
});
