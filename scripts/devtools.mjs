import { once } from 'node:events';
import fs from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';

// A clean browser profile can spend minutes compiling a scene's GPU programs.
// WEBGPU_STARTUP_SECONDS affects only the initial load, never a step, input
// gesture, physics assertion or benchmark. Keep each check's default wait.
export function startupSeconds(normal, value = process.env.WEBGPU_STARTUP_SECONDS) {
  if (value === undefined || value === '') return normal;
  const requested = Number(value);
  if (!Number.isSafeInteger(requested) || requested <= 0) {
    throw Error('WEBGPU_STARTUP_SECONDS must be a positive integer');
  }
  return Math.max(normal, requested);
}

export async function waitForScene(evaluate, scene, seconds) {
  const polls = 4 * startupSeconds(seconds);
  const ready = 'window.sdfDemo?.engine?.scenario?.id === ' + JSON.stringify(scene);
  const start = Date.now();
  for (let i = 0; i < polls; i++) {
    await delay(250);
    if (await evaluate(ready).catch(() => false)) {
      console.log(scene + ' ready in ' + ((Date.now() - start) / 1000).toFixed(1) + ' s');
      return true;
    }
  }
  const message = await evaluate('document.getElementById("load-message")?.textContent').catch(() => '');
  console.error(scene + ' startup timed out after ' + ((Date.now() - start) / 1000).toFixed(1) + ' s', message || '');
  return false;
}

// A stalled demo must fail the check before a partial gesture or a short
// settling interval can be mistaken for a completed physics measurement.
export async function waitForSimulation(evaluate, seconds, maxMs, interval = 40) {
  const read = async () => {
    const time = await evaluate('window.sdfDemo.engine.simTime');
    if (!Number.isFinite(time)) throw Error('Invalid simulation time');
    return time;
  };
  const start = await read();
  const deadline = performance.now() + maxMs;
  let elapsed = 0;
  for (;;) {
    const previous = elapsed;
    elapsed = (await read()) - start;
    if (elapsed < previous) throw Error('Unexpected simulation reset');
    if (elapsed >= seconds) return elapsed;
    const left = deadline - performance.now();
    if (left <= 0) throw Error('Simulation timed out after ' + maxMs + ' ms. Advanced ' +
      elapsed.toFixed(3) + ' of ' + seconds + ' simulation seconds');
    await delay(Math.min(left, interval));
  }
}

// Wait for the browser we launched before removing its profile. On a
// network filesystem a child can keep a .nfs file open a little longer.
export async function closeBrowser(child, profileDir) {
  if (child.exitCode === null && child.signalCode === null) {
    const exited = once(child, 'exit');
    child.kill('SIGTERM');
    const timeout = setTimeout(() => child.kill('SIGKILL'), 10000);
    try { await exited; } finally { clearTimeout(timeout); }
  }
  // Delete serially. Concurrent unlinks of a file and its AppleDouble
  // sidecar can block each other on an NFS mount.
  // A renderer that outlives the main process can still create a cache
  // directory during that walk. A fresh walk picks up the late entries.
  // The network client can retain open files for several seconds after a crash.
  // Keep the total retry time bounded even on an unavailable share.
  const deadline = Date.now() + 30000;
  for (let attempt = 0; ; attempt++) {
    try {
      fs.rmSync(profileDir, { recursive: true, force: true });
      return;
    } catch (error) {
      if (Date.now() >= deadline || !['ENOTEMPTY', 'EBUSY', 'EPERM'].includes(error.code)) throw error;
      await delay(Math.min(2000, 150 * (attempt + 1)));
    }
  }
}

// Chrome can exit while Runtime.evaluate is waiting on a promise in the page.
// Reject every waiter so the calling check prints the error and cleans up its profile.
export async function openDevTools(ws, onEvent) {
  let nextId = 1;
  const pending = new Map();
  let disconnected;
  await new Promise((resolve, reject) => {
    const fail = (why) => {
      disconnected ??= new Error('DevTools disconnected (' + why + ')');
      reject(disconnected);
      for (const p of pending.values()) p.reject(new Error(p.method + ' failed: ' + disconnected.message));
      pending.clear();
    };
    ws.onopen = resolve;
    ws.onerror = (ev) => fail(ev.message || 'socket error');
    ws.onclose = (ev) => fail('socket closed ' + ev.code + (ev.reason ? ' ' + ev.reason : ''));
    ws.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.method === 'Inspector.targetCrashed' || m.method === 'Inspector.detached') {
        fail(m.params?.reason || m.method);
      } else if (m.id === undefined) {
        onEvent(m);
      } else {
        const p = pending.get(m.id);
        if (!p) return;
        pending.delete(m.id);
        if (m.error) p.reject(new Error(p.method + ' failed: ' + JSON.stringify(m.error)));
        else p.resolve(m.result);
      }
    };
  });
  return (method, params = {}) => new Promise((resolve, reject) => {
    if (disconnected) return reject(disconnected);
    if (ws.readyState !== WebSocket.OPEN) return reject(new Error('DevTools socket closed before ' + method));
    const id = nextId++;
    ws.send(JSON.stringify({ id, method, params }));
    pending.set(id, { resolve, reject, method });
  });
}
