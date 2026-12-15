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
export function s(tag, attrs, ...kids) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid);
  return el;
}

// numbers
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
export const checksLine = (scene) => scene.runs.map((r) => (r.sim_failed ? 'no run' : `${r.passed}/${r.total}`)).join(' · ');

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

// A recording. With autoplay or controls it is a plain video with a still as its poster. Otherwise it is the
// still (an image the browser loads lazily) and the clip is fetched and laid over it while the pointer is on it
// or it has focus.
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
    v.src = src;
    return v;
  }
  const img = h('img', { src: still, alt: label, loading: 'lazy', decoding: 'async' });
  const box = h('div', { class: 'shot clip', tabindex: '0', role: 'img', 'aria-label': `${label}; plays while pointed at` }, img);
  let v = null;
  const play = () => {
    if (!v) { v = video(); v.src = src; box.append(v); }
    v.play().catch(() => {});
  };
  const stop = () => v && v.pause();
  box.addEventListener('pointerenter', play);
  box.addEventListener('pointerleave', stop);
  box.addEventListener('focus', play);
  box.addEventListener('blur', stop);
  box.addEventListener('click', () => (v && !v.paused ? stop() : play()));
  return box;
}
