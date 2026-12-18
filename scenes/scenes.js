// The scene gallery: data/scenes.json (which scenes exist), data/results.json (how each one did, if built in) and
// media/media.json (recordings, if built in).

import { h, getJSON, tryJSON, fmtInt, fmtMs, verdict, statusChip, stepMs, checksLine, checkBadge, clip, closeRecording, player, threadCaption, viewURL, ROOT } from '../site.js';

const $ = (id) => document.getElementById(id);
const [{ scenes: listed }, results, media, replay] = await Promise.all([
  getJSON('data/scenes.json'), tryJSON('data/results.json'), tryJSON('media/media.json'), tryJSON('benchmarks/latest.json'),
]);
const byId = new Map((results?.scenes || []).map((sc) => [sc.id, sc]));
const scenes = listed.map((s) => ({ ...s, group: s.url.startsWith('scenarios/') ? 'official' : 'example', res: byId.get(s.id) || null, rec: media?.scenes?.[s.id] || null }));
const short = (id) => id.replace(/_/g, ' ');
const judged = (sc) => sc.res && sc.res.runs.some((r) => r.total > 0 || r.sim_failed);
const heavy = (sc) => sc.res && sc.res.dynamic >= 16000;
// a large scene waits for Play, the others start by themselves
const demo = (sc) => `../demo/index.html?scene=${sc.id}${heavy(sc) ? '' : '&play=1'}`;

const state = { group: 'all', status: 'all', q: '' };
const seg = (label, key, options) => h('div', { class: 'seg', role: 'group', 'aria-label': label }, options.map(([v, text]) => h('button', { type: 'button', 'data-k': key, 'data-v': v, 'aria-pressed': String(state[key] === v), onclick: () => { state[key] = v; render(); } }, text)));
const search = h('input', { type: 'search', placeholder: 'Find a scene', 'aria-label': 'Find a scene', oninput: (e) => { state.q = e.target.value.toLowerCase(); render(); } });
const counter = h('span', { class: 'count' });
$('filters').append(seg('Group', 'group', [['all', 'All'], ['official', 'Benchmark'], ['example', 'Examples']]),
  results ? seg('Status', 'status', [['all', 'Any status'], ['pass', 'Passes'], ['notpass', 'Fails or varies']]) : null, search, counter);

const shot = (sc) => (sc.rec ? clip(sc.id, { thumb: true }) : h('div', { class: 'shot noshot' }, 'no recording in this copy'));
const meta = (sc) => (sc.res ? `${fmtInt(sc.res.dynamic)} moving ${sc.res.dynamic === 1 ? 'body' : 'bodies'} · ${fmtMs(stepMs(sc.res))} per step` : '');

function card(sc) {
  return h('article', { class: 'card scene', id: sc.id },
    shot(sc),
    h('div', { class: 'body' },
      h('h3', null, short(sc.id)),
      h('div', { class: 'title', title: sc.title }, threadCaption(sc.res, results, replay) || sc.title),
      h('div', { class: 'meta' }, meta(sc)),
      h('div', { class: 'foot' },
        judged(sc) ? statusChip(sc.res) : h('span', { class: 'dim small' }, ''),
        h('button', { class: 'link', type: 'button', onclick: () => open(sc) }, 'Details'),
        h('a', { href: demo(sc), title: heavy(sc) ? 'A large scene: it needs a strong GPU' : null }, heavy(sc) ? 'Run live (heavy)' : 'Run live'))));
}

function render() {
  for (const b of $('filters').querySelectorAll('button[data-k]')) b.setAttribute('aria-pressed', String(state[b.dataset.k] === b.dataset.v));
  const rows = scenes.filter((sc) => (state.group === 'all' || sc.group === state.group)
    && (state.status === 'all' || (judged(sc) && (state.status === 'pass') === (verdict(sc.res) === 'pass')))
    && (!state.q || sc.id.toLowerCase().includes(state.q) || sc.title.toLowerCase().includes(state.q)));
  counter.textContent = `${rows.length} of ${scenes.length} scenes`;
  $('cards').replaceChildren(...rows.map(card));
}

const dialog = $('detail');
function releaseVideo() {
  for (const video of dialog.querySelectorAll('video')) closeRecording(video);
}
function open(sc) {
  releaseVideo();
  dialog.dataset.scene = sc.id;
  const r = sc.res;
  const live = h('a', { class: 'btn primary', href: demo(sc) }, heavy(sc) ? 'Run it live (heavy)' : 'Run it live');
  const playback = sc.rec && h('a', { class: 'btn', href: demo(sc) + '&recording=1' }, 'Open recording');
  const caption = sc.rec && h('p', { class: 'small dim', style: { margin: '6px 0 0' } });
  const strip = sc.rec && h('div', { class: 'strip' });
  function onView(key) {
    const shot = media.scenes[key];
    live.href = viewURL(live.href, sc.id, media, key);
    playback.href = viewURL(playback.href, sc.id, media, key);
    const rate = shot.speed === 1 ? 'in real time' : 'at ' + shot.speed + '× speed';
    const follow = shot.follow ? ' The camera follows ' + shot.follow + '.' :
      /^follow/i.test(shot.camera) ? ' The camera follows the moving bodies.' : '';
    caption.textContent = (r ? 'The full ' + r.duration + ' s simulation' : 'The full simulation') + ' plays ' + rate + '.' + follow;
    strip.replaceChildren(...['start', 'middle', 'end'].map((label, i) =>
      h('figure', null, h('img', { class: 'shot', loading: 'lazy', alt: short(key) + ', ' + label,
        src: new URL(`media/${key}_${i}.jpg`, ROOT).href }), h('figcaption', null, label))));
  }
  if (sc.rec) onView(sc.id);
  const checks = r && judged(sc) ? h('ul', { class: 'checks' }, r.checks.map((c) => {
    const details = [...new Set(c.runs.filter(Boolean).map((x) => x.detail))];
    return h('li', null, checkBadge(c), h('span', null, c.label),
      h('span', { class: 'detail' }, details.length === 1 ? details[0] : c.runs.map((x, i) => `run ${i + 1}: ${x ? x.detail : 'no result'}`).join('  ·  ')));
  })) : null;
  dialog.replaceChildren(h('div', { class: 'in' },
    h('button', { class: 'close', type: 'button', 'aria-label': 'Close', onclick: () => dialog.close() }, '×'),
    h('h2', { id: 'detail-title' }, short(sc.id), judged(sc) ? statusChip(r) : null),
    h('p', { class: 'dim', title: sc.title, style: { margin: '0 0 12px' } }, threadCaption(sc.res, results, replay) || sc.title),
    sc.rec ? player(sc.id, media, { onView }) : null,
    caption,
    strip,
    h('div', { class: 'cols' },
      h('div', null,
        r ? h('p', { class: 'small dim' }, `${fmtInt(r.bodies)} bodies, ${fmtInt(r.dynamic)} moving · ${Math.round(1 / r.dt)} steps per second · ${fmtMs(stepMs(r))} per step${r.gate_ms ? ` (limit ${r.gate_ms} ms)` : ''}`) : null,
        r && r.notes ? h('p', { class: 'small' }, r.notes) : null,
        r && r.source ? h('p', { class: 'small dim' }, `Source: ${r.source}`) : null,
        h('p', { class: 'btn-row' }, live, playback, r ? h('a', { class: 'btn', href: `../results/index.html#${sc.id}` }, 'In the results table') : null)),
      h('div', null, checks ? h('div', { class: 'small dim' }, `Checks passed per run: ${checksLine(r)}`) : null, checks))));
  if (!dialog.open) dialog.showModal();
  else dialog.querySelector('.close').focus();
  dialog.scrollTop = 0;
  if (location.hash !== '#' + sc.id) history.replaceState(null, '', '#' + sc.id);
}
dialog.addEventListener('close', () => {
  if (dialog.open) return; // A new fragment may already have reopened the dialog.
  releaseVideo();
  if (location.hash === '#' + dialog.dataset.scene) history.replaceState(null, '', location.pathname + location.search);
});
dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });

function showFragment() {
  const want = scenes.find(sc => sc.id === location.hash.slice(1));
  if (want) open(want);
  else if (dialog.open) dialog.close();
}

render();
window.addEventListener('hashchange', showFragment);
showFragment();
