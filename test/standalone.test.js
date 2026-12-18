import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const root = new URL('../', import.meta.url);

async function listen(t) {
  const child = spawn(process.execPath, ['src/server.js'], {
    cwd: fileURLToPath(root),
    env: { ...process.env, HOST: '127.0.0.1', PORT: '0' },
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  const stopped = once(child, 'close');
  t.after(async () => {
    child.kill();
    await stopped;
  });
  const [message] = await Promise.race([
    once(child.stdout, 'data'),
    stopped.then(() => { throw Error('App server exited before listening'); }),
  ]);
  const origin = message.toString().match(/http:\/\/127\.0\.0\.1:[1-9]\d*/)?.[0];
  assert.ok(origin, 'Print the bound port when starting with PORT=0');
  return (path, options) => fetch(origin + path, options);
}

test('The source app serves the release pages, byte ranges and shared engine on an assigned port', async t => {
  const get = await listen(t);
  const { scenes } = await (await get('/data/scenes.json')).json();
  const thread = scenes.find(s => s.id === '04_vthread_nut_and_bolt');
  assert.equal(thread.url, 'scenarios/04_vthread_nut_and_bolt.json');
  assert.equal(scenes.length, 70);
  const build = await (await get('/data/build.json')).json();
  const pkg = JSON.parse(await readFile(new URL('package.json', root)));
  assert.equal(build.version, pkg.version);
  for (const [url, source] of [
    ['/?scene=' + thread.id, 'web/index.html'],
    ['/' + thread.url, thread.url],
    ['/src/gpu/engine.js', 'src/gpu/engine.js'],
    ['/demo/start.js', 'web/demo/start.js'],
    ['/benchmarks/', 'web/benchmarks/index.html'],
  ]) {
    const response = await get(url);
    assert.equal(response.status, 200, url);
    assert.equal(await response.text(), await readFile(new URL(source, root), 'utf8'));
  }
  const html = await readFile(new URL('web/index.html', root));
  for (const [range, start, end] of [['0-5', 0, 5], ['-64', html.length - 64, html.length - 1], ['17-', 17, html.length - 1]]) {
    const response = await get('/', { headers: { Range: 'bytes=' + range } });
    assert.equal(response.status, 206);
    assert.equal(response.headers.get('content-range'), 'bytes ' + start + '-' + end + '/' + html.length);
    assert.ok(Buffer.from(await response.arrayBuffer()).equals(html.subarray(start, end + 1)));
  }
  assert.equal((await get('/', { headers: { Range: 'bytes=' + html.length + '-' } })).status, 416);
  const redirect = await get('/benchmarks?run=p95_ms', { redirect: 'manual' });
  assert.equal(redirect.status, 301);
  assert.equal(redirect.headers.get('location'), '/benchmarks/?run=p95_ms');
  assert.equal((await get('/README.md', { method: 'HEAD' })).status, 404);
  assert.equal((await get('/.git/config')).status, 404);
  assert.equal((await get('/%C0')).status, 400);
  const scene = await get('/scenarios/14_gyroid_stack_100k.json');
  await scene.body.cancel();
  const css = await get('/site.css', { method: 'HEAD' });
  assert.equal(css.status, 200);
  assert.match(css.headers.get('content-type'), /^text\/css/);
  assert.ok(Number(css.headers.get('content-length')) > 0);
  assert.equal(await css.text(), '');
});
