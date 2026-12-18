import assert from 'node:assert/strict';
import test from 'node:test';
import { closeRecording, player, recordedViews, recordingFor, viewURL } from '../web/site.js';

const id = 'thread';
const main = { frames: 105, speed: 1, camera: 'Top-Down, 2.0m' };
const view = { ...main, scene: id, preset: 'Cutaway' };
const media = { scenes: {
  thread: main, thread_contacts: main, thread_cutaway: view,
  thread_cutaway_contacts: { ...view, preset: 'Cutaway with contacts' },
  thread_follow_nut_02: { ...view, preset: 'Follow Nut-02', follow: 'Nut-02' },
  thread_early: { ...view, frames: 50 }, thread_slow: { ...view, speed: 0.5 },
  other: { ...view, scene: 'other' },
} };

test('View links round-trip each available angle without changing deployment path, scene settings or speed', () => {
  const views = recordedViews(id, media);
  assert.deepEqual(views.map(([key]) => key), Object.keys(media.scenes).slice(0, 5));
  for (const [key] of views) {
    const url = viewURL('https://localhost/sdf-avbd/demo/?cutaway=1&contacts=1&spin=1&offset=123&recording=1', id, media, key);
    assert.equal(url.pathname, '/sdf-avbd/demo/');
    for (const [name, val] of Object.entries({ scene: id, spin: '1', offset: '123', recording: '1' })) {
      assert.equal(url.searchParams.get(name), val);
    }
    assert.equal(recordingFor(id, media, url.searchParams), key);
  }
  assert.throws(() => viewURL('https://localhost/', id, media, 'thread_slow'));
});

test('Keep a named follow shot distinct from another body with the same URL slug', () => {
  const shot = query => recordingFor(id, media, new URLSearchParams(query));
  assert.equal(shot('follow=Nut-02'), 'thread_follow_nut_02');
  assert.equal(shot('follow=nut_02'), id);
  assert.equal(shot('camera=Cutaway&contacts=1'), 'thread_cutaway_contacts');
  assert.equal(shot('camera=missing&contacts=1'), 'thread_contacts');
  assert.equal(shot('camera=early'), id);
  assert.deepEqual(recordedViews('missing', media), []);
});

// Changing a real video source resets its currentTime and playbackRate before
// loadedmetadata fires. Control the order of those events and of blob downloads.
function setup(t) {
  class Element {
    attrs = {};
    dataset = {};
    children = [];
    isConnected = true;
    paused = true;
    duration = 3.5;
    seekable = { length: 1, end: () => this.duration };
    setAttribute(k, v) { this.attrs[k] = v; }
    getAttribute(k) { return this.attrs[k]; }
    append(child) { this.children.push(child); }
    addEventListener(type, fn) { this[type] = fn; }
    set src(value) {
      this.url = value;
      this.currentTime = 0;
      this.playbackRate = 1;
      this.paused = true;
    }
    get src() { return this.url; }
    pause() { this.paused = true; }
    async play() { this.paused = false; }
  }
  const saved = globalThis.document;
  globalThis.document = { createElement: () => new Element() };
  t.after(() => {
    if (saved) globalThis.document = saved;
    else delete globalThis.document;
  });
  const keys = [];
  const [v, bar] = player(id, media, { onView: key => keys.push(key) }).children;
  t.after(() => closeRecording(v));
  return { v, keys, choose: i => bar.children[i].click() };
}

test('Two quick camera changes preserve the playhead and speed while playing or paused', async t => {
  const { v, keys, choose } = setup(t);
  await v.onloadedmetadata();
  for (const playing of [false, true]) {
    v.currentTime = 1.75;
    v.playbackRate = 0.5;
    if (playing) await v.play();
    choose(2);
    choose(1);
    await v.onloadedmetadata();
    assert.equal(v.currentTime, 1.75);
    assert.equal(v.playbackRate, 0.5);
    assert.equal(v.paused, !playing);
  }
  assert.deepEqual(keys, ['thread_cutaway', 'thread_contacts', 'thread_cutaway', 'thread_contacts']);
});

test('A slow local copy of a linear stream resumes where playback actually reached', async t => {
  const { v } = setup(t);
  const loading = Promise.withResolvers();
  t.mock.method(globalThis, 'fetch', () => loading.promise);
  v.seekable = { length: 0 };
  const done = v.onloadedmetadata();
  await v.play();
  v.currentTime = 1.25;
  v.playbackRate = 0.5;
  loading.resolve(new Response('video'));
  await done;
  assert.match(v.src, /^blob:/);
  await v.onloadedmetadata();
  assert.equal(v.currentTime, 1.25);
  assert.equal(v.playbackRate, 0.5);
  assert.equal(v.paused, false);
});

test('A failed fallback leaves linear playback usable and a late response cannot replace a newer angle', async t => {
  const { v, choose } = setup(t);
  await v.onloadedmetadata();
  v.currentTime = 1.75;
  v.playbackRate = 0.5;
  const loading = Promise.withResolvers();
  let tries = 0;
  t.mock.method(globalThis, 'fetch', () => ++tries === 1 ? loading.promise : new Response('', { status: 503 }));
  v.seekable = { length: 0 };
  choose(2);
  const late = v.onloadedmetadata();
  choose(1);
  await v.onloadedmetadata();
  loading.resolve(new Response('video'));
  await late;
  assert.match(v.src, /thread_contacts\.mp4$/);
  assert.equal(v.playbackRate, 0.5);
  v.currentTime = 1.25;
  v.seekable = { length: 1, end: () => v.duration };
  choose(0);
  await v.onloadedmetadata();
  assert.equal(v.currentTime, 1.25);
  assert.equal(v.playbackRate, 0.5);
});
