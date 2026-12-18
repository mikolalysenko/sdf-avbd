// Small shared helpers for the pages around the demo. No dependencies.

export const ROOT = new URL('./', import.meta.url); // the site root, wherever it is mounted
export const REPO = 'https://github.com/mikolalysenko/sdf-avbd';

export const getJSON = async (rel) => {
  const r = await fetch(new URL(rel, ROOT));
  if (!r.ok) throw new Error(`${rel}: ${r.status}`);
  return r.json();
};
export const tryJSON = (rel) => getJSON(rel).catch(() => null);

// DOM: h('div', { class: 'x', onclick }, child, 'text', ...). Strings always become text nodes.
export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
  return el;
}
// Use the release for this copy of the site, even in an older downloaded build.
export function releaseLink(build) {
  const tag = 'v' + build.version;
  return h('a', {
    id: 'release-link', href: REPO + '/releases/tag/' + tag,
    title: build.commit + ' · ' + build.subject,
    'aria-label': 'GitHub release ' + tag + ', build ' + build.commit,
  }, tag + ' ↗');
}
export function s(tag, attrs, ...kids) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid);
  return el;
}

// numbers
// Run timestamps are UTC. Long collections can span midnight.
export function measurementDates({ started, finished }) {
  const days = [started, finished].filter(Boolean).map(t => t.slice(0, 10));
  return [...new Set(days)].join(' to ') + (days.length ? ' UTC' : '');
}

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const fmtMs = (x) => (x == null ? '–' : x < 0.995 ? `${x.toFixed(3)} ms` : x < 9.95 ? `${x.toFixed(2)} ms` : `${x.toFixed(1)} ms`);
export const compact = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(Math.round(n)));
export const median = (xs) => {
  const v = xs.filter((x) => x != null).sort((a, b) => a - b);
  return v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : 0.5 * (v[v.length / 2 - 1] + v[v.length / 2])) : null;
};

// What a scene's runs say about it: 'pass' (every check, every run), 'fail' (some check fails in every run) or
// 'mixed' (passes some runs and not others).
export function verdict(scene) {
  const ok = scene.runs.filter((r) => r.pass).length;
  return ok === scene.runs.length ? 'pass' : ok === 0 ? 'fail' : 'mixed';
}
export const verdictLabel = (scene) => {
  const v = verdict(scene), n = scene.runs.length, ok = scene.runs.filter((r) => r.pass).length;
  return v === 'pass' ? 'passes' : v === 'fail' ? 'fails' : `passes ${ok} of ${n} runs`;
};
export const statusChip = (scene) => h('span', { class: `status ${verdict(scene)}` }, verdictLabel(scene));
export const stepMs = (scene) => median(scene.runs.map((r) => r.step_ms_p50));
// The fixture title describes nominal motion. Use the measured endpoint
// only if the trace metadata and first-run timings match the table.
export function threadCaption(scene, results, report) {
  const trace = report?.trace;
  if (!scene || !results?.commit || results.commit !== report?.revision || scene.id !== trace?.id ||
      report.date !== results.started?.slice(0, 10) || report.gpu !== results.environment.gpu ||
      trace.columns?.join() !== 'height_mm,clockwise_turns') return null;
  const run = scene.runs?.[0];
  const entry = report.scenes?.find(row => row.id === scene.id);
  if (!entry || !run || entry.p50_ms !== run.step_ms_p50 || entry.p95_ms !== run.step_ms_p95) return null;
  const end = trace.samples?.at(-1);
  if (!end || !Number.isFinite(end[0]) || !Number.isFinite(end[1])) return null;
  return `In the first run the nut turned ${end[1].toFixed(2)} times and finished at ${end[0].toFixed(2)} mm.`;
}

// The verifier credits a skipped consistency check. Count only measured
// checks here, retaining the original score in the downloadable results.
export const measuredScore = (r) => r.sim_failed ? 'no run' : `${r.passed - (r.skipped || 0)}/${r.total - (r.skipped || 0)}`;
// A passing check and an identical trajectory are separate observations.
export function repeatedTrajectory({ runs }) {
  if (runs.length < 2 || !runs.every(r => !r.sim_failed && /^[0-9a-f]{64}$/.test(r.trajectory_sha256))) return null;
  return runs.every(r => r.trajectory_sha256 === runs[0].trajectory_sha256);
}
export const checksLine = (scene) => scene.runs.map(measuredScore).join(' · ');
export function checkBadge(check) {
  const seen = check.runs.filter(Boolean);
  const tested = seen.filter(r => !r.skipped);
  if (seen.length === check.runs.length && !tested.length) return h('span', { class: 'status skipped' }, 'skip');
  const ok = tested.filter(r => r.pass).length;
  const all = seen.length === check.runs.length && ok === tested.length;
  return h('span', { class: 'status ' + (all ? 'pass' : ok ? 'mixed' : 'fail') },
    all ? 'pass' : ok ? ok + '/' + check.runs.length : 'fail');
}

// One tooltip for the page. show(node | string, x, y) in client coordinates.
let tipEl = null;
export const tip = {
  show(content, x, y) {
    if (!tipEl) { tipEl = h('div', { class: 'tip', role: 'status' }); document.body.append(tipEl); }
    tipEl.replaceChildren(content);
    tipEl.hidden = false;
    const r = tipEl.getBoundingClientRect(), pad = 12;
    let left = x + 14, top = y + 14;
    if (left + r.width > innerWidth - pad) left = x - r.width - 14;
    if (top + r.height > innerHeight - pad) top = y - r.height - 14;
    tipEl.style.left = `${Math.max(pad, left)}px`;
    tipEl.style.top = `${Math.max(pad, top)}px`;
  },
  hide() { if (tipEl) tipEl.hidden = true; },
};
// Hover and keyboard focus show the same thing.
export function hoverTip(el, make) {
  const at = (e) => tip.show(make(), e.clientX, e.clientY);
  el.addEventListener('pointerenter', at);
  el.addEventListener('pointermove', at);
  el.addEventListener('pointerleave', tip.hide);
  el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); tip.show(make(), r.left + r.width / 2, r.top); });
  el.addEventListener('blur', tip.hide);
}

// "nice" ticks for a linear axis and decades for a log axis
export function linTicks(lo, hi, count = 5) {
  const span = hi - lo, step0 = 10 ** Math.floor(Math.log10(span / count)), err = span / count / step0;
  const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}
export function decades(lo, hi) {
  const out = [];
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.floor(Math.log10(hi) + 1e-9); e++) out.push(10 ** e);
  return out;
}

export const cameraKey = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_');

// Keep camera and contact controls in sync with live links. A recording can
// stand in for a different view only on the same scene and time grid.
export function recordedViews(id, media) {
  const main = media?.scenes?.[id];
  if (!main) return [];
  const views = [[id, main.camera?.split(',')[0] || 'Overview']];
  for (const [name, shot] of Object.entries(media.scenes)) {
    if (name === id || shot.frames !== main.frames || shot.speed !== main.speed) continue;
    if (shot.scene === id && shot.preset) views.push([name, shot.preset]);
    else if (!shot.scene && name === id + '_contacts') views.push([name, 'Contacts']);
  }
  return views;
}

export function recordingFor(id, media, params) {
  const names = new Set(recordedViews(id, media).map(([key]) => key));
  const camera = params.get('cutaway') === '1' ? 'cutaway' : params.get('camera');
  const follow = params.get('follow');
  const chosen = camera ? id + '_' + cameraKey(camera) : id;
  if (!camera && follow) {
    // A slug can erase differences in case or punctuation. Match the exact body name.
    const key = id + '_follow_' + cameraKey(follow);
    if (params.get('contacts') === '1' && names.has(key + '_contacts') &&
        media.scenes[key + '_contacts'].follow === follow) return key + '_contacts';
    if (names.has(key) && media.scenes[key].follow === follow) return key;
  }
  if (params.get('contacts') === '1') {
    if (names.has(chosen + '_contacts')) return chosen + '_contacts';
    if (!names.has(chosen) && names.has(id + '_contacts')) return id + '_contacts';
  }
  return names.has(chosen) ? chosen : id;
}

// Changing angles updates only the view. Keep the caller’s playback mode,
// vertical offset, spin settings and deployment path intact.
export function viewURL(href, id, media, key) {
  if (!recordedViews(id, media).some(([name]) => name === key)) throw Error('Unknown view for ' + id);
  const url = new URL(href);
  const params = url.searchParams;
  params.set('scene', id);
  for (const name of ['camera', 'cutaway', 'contacts', 'follow']) params.delete(name);
  const suffix = key.slice(id.length);
  const view = suffix.replace(/_contacts$/, '').slice(1);
  const { follow } = media.scenes[key];
  if (suffix.endsWith('_contacts')) params.set('contacts', '1');
  if (follow) params.set('follow', follow);
  else if (view === 'cutaway') params.set('cutaway', '1');
  else if (view) params.set('camera', view);
  return url;
}

// Setting src clears currentTime and playbackRate until metadata arrives.
// Keep the requested position through rapid changes of camera.
const loadingView = new WeakMap();

export function closeRecording(video) {
  loadingView.delete(video);
  video.onloadedmetadata = null;
  video.pause();
  if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
}

function loadRecording(video, src, time = 0, rate = 1) {
  video.dataset.recording = src;
  const target = { time, rate };
  loadingView.set(video, target);
  const restore = () => {
    if (loadingView.get(video) !== target) return;
    loadingView.delete(video);
    video.onloadedmetadata = null;
    if (target.time) video.currentTime = Math.min(target.time, video.duration);
    video.playbackRate = target.rate;
  };
  video.onloadedmetadata = async function ready() {
    if (loadingView.get(video) !== target) return;
    if (video.seekable.length && video.seekable.end(0) > 0) return restore();

    // A static server without byte ranges can still play a clip linearly.
    // Keep that playback available while obtaining a seekable local copy.
    video.playbackRate = target.rate;
    try {
      const response = await fetch(src);
      if (!response.ok) return;
      const blob = await response.blob();
      if (video.onloadedmetadata !== ready || !video.isConnected) return;
      const playing = !video.paused;
      target.time = Math.max(target.time, video.currentTime);
      target.rate = video.playbackRate;
      video.onloadedmetadata = restore;
      video.src = URL.createObjectURL(blob);
      if (playing) video.play().catch(() => {});
    } catch {
      // The original stream is still usable.
    } finally {
      if (video.onloadedmetadata === ready) {
        video.onloadedmetadata = null;
        loadingView.delete(video);
      }
    }
  };
  video.src = src;
}

// Alternate angles use the same frame schedule. Switching cameras keeps
// the playhead at the same point in the simulation, including when paused.
export function player(id, media, { initial = id, autoplay = false, onView } = {}) {
  const video = clip(initial, { controls: true, autoplay });
  const views = recordedViews(id, media);
  if (views.length < 2) return video;
  const buttons = views.map(([key, label], i) => h('button', {
    type: 'button', 'aria-pressed': String(key === initial),
    onclick() {
      if (buttons[i].getAttribute('aria-pressed') === 'true') return;
      const pending = loadingView.get(video);
      const playing = !video.paused;
      const time = Math.max(video.currentTime, pending?.time ?? 0);
      const rate = pending?.rate ?? video.playbackRate;
      closeRecording(video);
      video.autoplay = false;
      video.poster = new URL(`media/${key}_1.jpg`, ROOT).href;
      video.setAttribute('aria-label', `Recording of ${id.replaceAll('_', ' ')} · ${label}`);
      loadRecording(video, new URL(`media/${key}.mp4`, ROOT).href, time, rate);
      if (playing) video.play().catch(() => {});
      buttons.forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
      onView?.(key);
    },
  }, label));
  return h('div', { class: 'player' }, video,
    h('div', { class: 'angles', role: 'group', 'aria-label': 'Recorded view' }, buttons));
}

// A recording. With autoplay or controls it is a plain video with a still as its poster. Otherwise it is the
// still (an image the browser loads lazily) until hover, tap or keyboard activation.
export function clip(id, { autoplay = false, controls = false, thumb = false } = {}) {
  const still = new URL(`media/${id}_${thumb ? 'thumb' : '1'}.jpg`, ROOT).href, src = new URL(`media/${id}.mp4`, ROOT).href;
  const label = `Recording of ${id.replace(/_/g, ' ')}`;
  const video = () => {
    const v = h('video', { loop: true, playsinline: true, preload: autoplay || controls ? 'metadata' : 'auto', 'aria-label': label });
    v.muted = true;
    return v;
  };
  if (autoplay || controls) {
    const v = video();
    v.className = 'shot';
    v.poster = still;
    v.controls = controls;
    v.autoplay = autoplay;
    loadRecording(v, src);
    return v;
  }
  const img = h('img', { src: still, alt: label, loading: 'lazy', decoding: 'async' });
  const box = h('button', { class: 'shot clip', type: 'button', 'aria-label': label, 'aria-pressed': 'false' }, img);
  let v = null;
  const play = () => {
    if (!v) {
      v = video();
      v.src = src;
      const reflect = () => box.setAttribute('aria-pressed', String(!v.paused));
      v.addEventListener('play', reflect);
      v.addEventListener('pause', reflect);
      box.append(v);
    }
    v.play().catch(() => {});
  };
  const stop = () => v?.pause();
  // A tap also emits enter, leave and focus before click. Only the
  // click should toggle playback for touch or keyboard activation.
  box.addEventListener('pointerenter', e => {
    if (e.pointerType === 'mouse' && !matchMedia('(prefers-reduced-motion: reduce)').matches) play();
  });
  box.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') stop(); });
  box.addEventListener('blur', stop);
  box.addEventListener('click', () => (v && !v.paused ? stop() : play()));
  return box;
}
