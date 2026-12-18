// The figures of the method page. The pair figure and the stack run the 2D teaching code from ../principles
// (the same search, polish and solver, in two dimensions on the CPU); the pair counts come from the 3D engine.

import * as S from '../principles/sdf2d.js';
import * as SC from '../principles/scenes2d.js';
import * as V from '../principles/view2d.js';
import { h, s, tryJSON, fmtInt, compact, tip, linTicks, clip, REPO } from '../site.js';

const $ = (id) => document.getElementById(id);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

// Figures draw only while they are on screen.
const onScreen = new WeakMap();
const io = new IntersectionObserver((es) => { for (const e of es) onScreen.set(e.target, e.isIntersecting); }, { rootMargin: '100px' });
const watch = (canvas) => { onScreen.set(canvas, true); io.observe(canvas); return () => onScreen.get(canvas); };

// =====================================================================================================================
// 1. One pair, start to finish
// =====================================================================================================================

const STAGES = [
  { key: 'fields', title: 'Shapes are functions', where: 'compiled shape functions', secs: 1.2,
    text: 'The curves around each shape are level sets of its function: a point on the second curve out is at least that far from the surface. From here on the code only ever evaluates the two functions at points, and takes their gradients.',
    engine: 'A scene\'s shapes (primitives, combinations of them, free expressions, grids baked from meshes) are compiled into one shader function each, with gradients by forward differentiation.' },
  { key: 'boxes', title: 'Boxes overlap', where: 'broad phase', secs: 1.2,
    text: 'Each body has a box around it, grown by the contact band and by how far the pair can close in one step. Only pairs whose boxes overlap are looked at.',
    engine: 'A spatial hash with several cell sizes, built and queried on the GPU. It proposes the candidate pairs.' },
  { key: 'probes', title: 'Two probes', where: 'pass 1 · narrow_cull_and_classify', secs: 1.6,
    text: 'Evaluate A\'s function at B\'s centre. The answer is the radius of a circle around that centre that holds none of A (solid). If that circle contains all of B plus the band (dashed), the pair cannot touch, and the same the other way round. Two evaluations reject most pairs whose boxes overlap.',
    engine: 'One GPU thread per candidate pair. The same pass tests the two oriented boxes against each other and decides whether the pair needs a search at all.' },
  { key: 'search', title: 'Search', where: 'pass 3a · narrow_bnb_search', secs: 3.2,
    text: 'T(p) = 2 · max(A(p), B(p)) is never less than the gap between the two surfaces near p, and it changes by at most 2 per unit of length. So a square whose centre reads more than the band plus twice its half-diagonal can be thrown away whole (outlines). The rest are split in four, down to the finest size (filled).',
    engine: 'The same bound over boxes in three dimensions. One workgroup of 32 to 256 GPU threads per pair lays a grid over the overlap of the two boxes and refines the cells that survive, twice.' },
  { key: 'seeds', title: 'Seeds', where: 'pass 3a · seed pick', secs: 1.4,
    text: 'From the squares that are left, take the deepest, then others as far as possible from those already taken. On a flat face every square is as deep as the next, and this spreads the contact points over the face instead of piling them in one corner.',
    engine: 'Deepest first, then farthest-point spread across the contact band, in the same workgroup as the search.' },
  { key: 'polish', title: 'Polish', where: 'pass 3b · narrow_bnb_polish', secs: 2.4,
    text: 'Each seed slides to a witness: along the normal until both functions read the same value, and along the surfaces for as long as the larger of the two keeps going down. Near a corner the functions are read through a small stencil, so the gradient does not jump from one face to the next.',
    engine: 'One thread per seed. The stencil is four points of a tetrahedron; on a crease the gap is extrapolated back to a stencil of zero size, so sharp edges rest at their true depth.' },
  { key: 'rows', title: 'A witness becomes a row', where: 'pass 3c · narrow_bnb_emit', secs: 1.6,
    text: 'A witness is two material points, one on each surface, with the normal between them and the gap. Each one becomes a row for the solver: the two points may not pass each other along the normal, and friction resists their sliding across it.',
    engine: 'Up to eight rows per pair (four on this page), spread over the contact so that a flat face can carry a moment. Rows that persist hand their forces on to the next step.' },
  { key: 'carry', title: 'Next step: carry, do not search', where: 'pass 2 · narrow_polish_carried', secs: 2.0,
    text: 'The witness is stored in the material coordinates of both bodies, so on the next step it is still on both surfaces wherever they have gone. Polishing it again from there costs a few evaluations. The search runs again only when the pair has moved since its last search, by about half a percent of its size, and every sixteenth step regardless.',
    engine: 'One thread per stored witness. In a resting pile nearly every pair takes this path; the counts below are from the engine.' },
];

const names = Object.keys(SC.SHAPES);
const selA = $('shape-a'), selB = $('shape-b');
for (const n of names) { selA.append(h('option', { value: n }, n)); selB.append(h('option', { value: n }, n)); }
selA.value = 'crescent'; selB.value = 'gear';

let sc, spin = 0, trace = {}, wit = [], pass = '', evals = 0, carriedEvals = 0, carriedPaths = [];
let stage = 0, entered = performance.now(), playing = false;
const view = V.makeView($('pair'), [-0.84, -0.56, 0.84, 0.56]);
const pairVisible = watch($('pair'));

function build() {
  sc = SC.pair({ a: selA.value, b: selB.value });
  if (selA.value === 'crescent' && selB.value === 'gear') S.setPose(sc.B, 0.297, 0.018, 0.26);
}
selA.addEventListener('change', build);
selB.addEventListener('change', build);

function step() {
  const w = sc.world, B = sc.B;
  if (spin) B.w = 2.2 * spin;
  S.stepWorld(w);
  const keep = w.grab ? 0.9 : 0.8; // the page's brake, not part of the solver: B stays where it is left
  B.vx *= keep; B.vy *= keep; B.w *= keep;
}

// A full search at the pose on screen, recorded; then what the next step would cost if nothing moved.
function look() {
  const w = sc.world;
  S.beginStep(sc.A, w.t, w.t); S.beginStep(sc.B, w.t, w.t);
  const cache = { id: 0, wit: [], searched: null }, e0 = S.counters.evals;
  trace = {};
  pass = S.pairContacts(sc.A, sc.B, cache, { h: w.h, step: 0, opts: w.opts }, trace);
  evals = S.counters.evals - e0;
  wit = cache.wit;
  carriedEvals = 0; carriedPaths = [];
  if (pass === 'searched') {
    const again = { id: 0, wit: wit.slice(), searched: cache.searched }, t2 = {}, e1 = S.counters.evals;
    const how = S.pairContacts(sc.A, sc.B, again, { h: w.h, step: 1, opts: w.opts }, t2);
    if (how === 'carried') { carriedEvals = S.counters.evals - e1; carriedPaths = t2.paths || []; }
  }
}

const progress = () => (reduced ? 1 : Math.min(1, (performance.now() - entered) / (1000 * STAGES[stage].secs)));
const ease = (t) => t * t * (3 - 2 * t);

function box(b, grow, color, dash) {
  const { ctx } = view;
  ctx.beginPath();
  ctx.rect(b.box[0] - grow, b.box[1] - grow, b.box[2] - b.box[0] + 2 * grow, b.box[3] - b.box[1] + 2 * grow);
  ctx.setLineDash(dash ? [5 * view.px, 5 * view.px] : []);
  ctx.lineWidth = 1.2 * view.px; ctx.strokeStyle = color; ctx.stroke(); ctx.setLineDash([]);
}

function drawPair() {
  if (!pairVisible()) return;
  const { ctx } = view, { A, B, world } = sc, cA = V.colorOf(A), cB = V.colorOf(B);
  look();
  const key = STAGES[stage].key, p = progress(), at = (k) => STAGES.findIndex((x) => x.key === k);
  const reached = (k) => stage >= at(k);
  view.begin();

  if (key === 'fields') { V.drawLevels(view, A, { step: 0.04, count: 6 }); V.drawLevels(view, B, { step: 0.04, count: 6 }); }

  // search cells: thrown away (outline) and kept (filled), in the order the search visits them
  if ((key === 'search' || key === 'seeds') && trace.cells) {
    const shown = key === 'search' ? Math.ceil(ease(p) * trace.cells.length) : trace.cells.length;
    if (key === 'search') {
      ctx.beginPath();
      for (let i = 0; i < shown; i++) { const c = trace.cells[i]; if (!c[4]) ctx.rect(c[0] - c[2], c[1] - c[3], 2 * c[2], 2 * c[3]); }
      ctx.lineWidth = view.px; ctx.strokeStyle = 'rgba(139, 148, 158, 0.38)'; ctx.stroke();
    }
    ctx.beginPath();
    for (let i = 0; i < shown; i++) { const c = trace.cells[i]; if (c[4]) ctx.rect(c[0] - c[2], c[1] - c[3], 2 * c[2], 2 * c[3]); }
    ctx.fillStyle = key === 'search' ? 'rgba(88, 166, 255, 0.55)' : 'rgba(88, 166, 255, 0.28)'; ctx.fill();
  }

  V.drawBody(view, A, { mark: false });
  V.drawBody(view, B);

  if (key === 'boxes') {
    const g = trace.reach ?? 0;
    box(A, g / 2, cA, true); box(B, g / 2, cB, true);
    const x0 = Math.max(A.box[0], B.box[0]) - g, y0 = Math.max(A.box[1], B.box[1]) - g, x1 = Math.min(A.box[2], B.box[2]) + g, y1 = Math.min(A.box[3], B.box[3]) + g;
    if (x1 > x0 && y1 > y0) { ctx.fillStyle = 'rgba(230, 237, 243, 0.07)'; ctx.fillRect(x0, y0, x1 - x0, y1 - y0); }
  }

  if (key === 'probes' && trace.probes) {
    const pr = trace.probes, out = pass === 'rejected';
    const ring = (b, r, color, dash) => { ctx.beginPath(); ctx.arc(b.x, b.y, Math.max(r, 0), 0, 2 * Math.PI); ctx.setLineDash(dash ? [6 * view.px, 5 * view.px] : []); ctx.lineWidth = 1.3 * view.px; ctx.strokeStyle = color; ctx.stroke(); ctx.setLineDash([]); };
    const grow = ease(Math.min(1, 1.6 * p));
    ring(B, pr.fa * grow, out && pr.fa > pr.rb + trace.reach ? V.INK.good : cA, false); ring(B, pr.rb + trace.reach, cB, true);
    ring(A, pr.fb * grow, out && pr.fb > pr.ra + trace.reach ? V.INK.good : cB, false); ring(A, pr.ra + trace.reach, cA, true);
    view.dot(A.x, A.y, 2.5, cA); view.dot(B.x, B.y, 2.5, cB);
  }

  if (key === 'seeds' && trace.seeds) {
    const n = Math.ceil(ease(p) * trace.seeds.length);
    trace.seeds.slice(0, n).forEach((sd, i) => { view.dot(sd.x, sd.y, 4, V.INK.warn); view.text(String(i + 1), sd.x, sd.y, { color: V.INK.text, size: 11, dx: 8, dy: -8 }); });
  }

  // polish paths: from the seeds (after a search) or from the stored witnesses (carried)
  const paths = key === 'polish' ? trace.paths : key === 'carry' ? carriedPaths : null;
  if (paths) {
    for (const { path, full } of paths) {
      const upto = Math.max(1, Math.ceil(ease(p) * (path.length - 1)));
      ctx.beginPath();
      for (let i = 0; i <= upto && i < path.length; i++) (i ? ctx.lineTo(path[i][0], path[i][1]) : ctx.moveTo(path[i][0], path[i][1]));
      ctx.lineWidth = 1.4 * view.px; ctx.strokeStyle = full ? V.INK.warn : 'rgba(240, 136, 62, 0.5)'; ctx.stroke();
      view.dot(path[0][0], path[0][1], 2.2, V.INK.warn);
    }
  }

  // witnesses: the two material points, the segment between them, the gap
  const showWit = reached('rows') || (key === 'polish' && p > 0.85);
  if (showWit) {
    for (const w of wit) {
      const a = S.place(A, w.XA[0], w.XA[1], [0, 0]), b = S.place(B, w.XB[0], w.XB[1], [0, 0]);
      view.line(a[0], a[1], b[0], b[1], V.INK.text, 2);
      view.dot(a[0], a[1], 3.2, cA); view.dot(b[0], b[1], 3.2, cB);
      view.dot(w.px, w.py, 3.4, V.INK.text, 1.4);
      if (key === 'rows') view.arrow(w.px, w.py, 0.09 * w.nx, 0.09 * w.ny, V.INK.text, 1.4);
      view.text(V.fmt.mm(w.gap), w.px, w.py, { color: V.INK.text, dx: 10, dy: -11 });
    }
  }

  V.drawGrab(view, world);
  view.text('A', A.x, A.y, { color: cA, size: 13, dx: 8, dy: 10 });
  view.text('B', B.x, B.y, { color: cB, size: 13, dx: 8, dy: 10 });

  // readout
  const kept = trace.cells ? trace.cells.filter((c) => c[4]).length : 0, visited = trace.cells ? trace.cells.length : 0;
  const outcome = { apart: 'boxes apart: nothing to do', rejected: 'rejected by the probes', searched: 'searched', carried: 'carried' }[pass];
  const items = [['at this pose', outcome]];
  if (pass === 'searched') {
    if (reached('search')) items.push(['squares kept / visited', `${kept} / ${visited}`]);
    if (reached('rows')) items.push(['witnesses', String(wit.length)]);
    items.push(key === 'carry' && carriedEvals ? ['evaluations: search / carry', `${evals} / ${carriedEvals}`] : ['field evaluations', String(evals)]);
  }
  $('pair-hud').replaceChildren(...items.map(([k, v]) => h('span', null, `${k} `, h('b', null, v))));

  if (playing && p >= 1 && performance.now() - entered > 1000 * STAGES[stage].secs + 1400) {
    if (stage < STAGES.length - 1) setStage(stage + 1); else setPlaying(false);
  }
}

function setStage(i) {
  stage = Math.max(0, Math.min(STAGES.length - 1, i));
  entered = performance.now();
  const st = STAGES[stage];
  $('caption').replaceChildren(
    h('h3', null, `${stage + 1}. ${st.title}`),
    h('p', null, st.text),
    h('p', { class: 'engine' }, h('b', null, 'In the engine: '), st.engine),
  );
  [...$('stages').children].forEach((li, k) => li.firstChild.setAttribute('aria-current', k === stage ? 'step' : 'false'));
  $('prev').disabled = stage === 0;
  $('next').disabled = stage === STAGES.length - 1;
}
function setPlaying(on) {
  playing = on;
  $('play').textContent = on ? '❚❚ Pause' : '▶ Play all';
}
STAGES.forEach((st, k) => {
  $('stages').append(h('li', null, h('button', { type: 'button', onclick: () => { setPlaying(false); setStage(k); } },
    h('span', { class: 'n' }, String(k + 1)), h('span', { class: 't' }, st.title), h('span', { class: 'where' }, st.where))));
});
$('prev').addEventListener('click', () => { setPlaying(false); setStage(stage - 1); });
$('next').addEventListener('click', () => { setPlaying(false); setStage(stage + 1); });
$('play').addEventListener('click', () => { if (playing) setPlaying(false); else { setPlaying(true); setStage(stage === STAGES.length - 1 ? 0 : stage); } });

V.grabWithPointer(view, () => sc.world);
window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLElement && (e.target.id === 'stack-chart' || /^(INPUT|SELECT|BUTTON)$/.test(e.target.tagName))) return;
  if (e.key === 'ArrowLeft') spin = 1;
  if (e.key === 'ArrowRight') spin = -1;
});
window.addEventListener('keyup', (e) => { if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') spin = 0; });

build();
setStage(Number(new URLSearchParams(location.search).get('stage') || 1) - 1); // ?stage=4 opens on the search
V.loop({ h: sc.world.h, step: () => { if (pairVisible()) step(); }, draw: drawPair });

// =====================================================================================================================
// 2. Pairs per stage, from the 3D engine's counters
// =====================================================================================================================

const PARTS = [
  { key: 'dropped', name: 'Dropped', note: 'box tests and the two probes', color: '#6b7482' },
  { key: 'carried', name: 'Carried', note: 'stored witnesses polished, no search', color: 'var(--series-1)' },
  { key: 'searched', name: 'Searched', note: 'full branch-and-bound search', color: 'var(--series-2)' },
];
const pct = (x, of) => (of > 0 ? `${(100 * x / of).toFixed(x / of < 0.0995 ? 1 : 0)}%` : '–');

async function funnel() {
  const data = await tryJSON('data/pipeline.json');
  if (!data || !data.scenes?.length) {
    $('funnel').replaceChildren(h('p', { class: 'dim' }, 'The pair counts were not built into this copy of the site (data/pipeline.json).'));
    return;
  }
  let scene = data.scenes.reduce((m, x) => (x.dynamic > m.dynamic ? x : m)), pinned = scene.samples.length - 1, hover = -1; // open on the largest
  const filters = h('div', { class: 'seg', role: 'group', 'aria-label': 'Scene' });
  const buttons = data.scenes.map((sc2) => h('button', { type: 'button', 'aria-pressed': 'false', onclick: () => { scene = sc2; pinned = scene.samples.length - 1; hover = -1; render(); } },
    `${sc2.id.replace(/^(\d\d)_/, '$1 ').replace(/_/g, ' ')}`));
  filters.append(...buttons);
  $('funnel-filters').append(filters);
  $('funnel-legend').append(...PARTS.map((p) => h('li', null, h('span', { class: 'sw', style: { background: p.color } }), `${p.name}: ${p.note}`)));

  function renderSample() {
    const k = hover >= 0 ? hover : pinned, r = scene.samples[k];
    $('funnel-sub').textContent = `${scene.title}. Step ${fmtInt(r.step)}, t = ${r.t.toFixed(2)} s.`;
    const tile = (label, value, note) => h('div', { class: 'card tile' }, h('div', { class: 'label' }, label), h('div', { class: 'value' }, value), h('div', { class: 'note' }, note));
    $('funnel-tiles').replaceChildren(
      tile('Moving bodies', fmtInt(scene.dynamic), `${fmtInt(scene.bodies)} with the fixed ones`),
      tile('Pairs proposed', fmtInt(r.broad), 'by the broad phase, this step'),
      tile('Searched', pct(r.searched, r.broad), `${fmtInt(r.searched)} pairs${r.swept ? `, ${fmtInt(r.swept)} with the swept guard` : ''}`),
      tile('Contact rows', fmtInt(r.contacts), 'handed to the solver'),
    );
    const bar = $('funnel-bar');
    bar.setAttribute('aria-label', PARTS.map((p) => `${p.name} ${fmtInt(r[p.key])} (${pct(r[p.key], r.broad)})`).join(', '));
    bar.replaceChildren(...PARTS.filter((p) => r[p.key] > 0).map((p) => {
      const share = r[p.key] / r.broad, el = h('div', { style: { background: p.color, flex: `${Math.max(share, 0.004)} 1 0` }, tabindex: '0' });
      // print the share only where the block is wide enough for it
      if (share * bar.clientWidth > 46) el.textContent = pct(r[p.key], r.broad);
      const show = (e) => tip.show(h('div', null, h('b', null, `${fmtInt(r[p.key])} pairs`), ` ${p.name.toLowerCase()} (${pct(r[p.key], r.broad)})`, h('div', null, p.note)), e.clientX ?? el.getBoundingClientRect().left, e.clientY ?? el.getBoundingClientRect().top);
      el.addEventListener('pointermove', show); el.addEventListener('pointerleave', tip.hide);
      el.addEventListener('focus', show); el.addEventListener('blur', tip.hide);
      return el;
    }));
    for (const g of $('stack-chart').querySelectorAll('.col')) {
      const i = Number(g.dataset.i);
      g.setAttribute('opacity', i === k ? 1 : hover >= 0 || i !== pinned ? 0.62 : 1);
    }
    const mark = $('stack-chart').querySelector('.pin');
    if (mark) mark.setAttribute('transform', `translate(${mark.dataset.x0 * 1 + pinned * mark.dataset.dx},0)`);
  }

  function render() {
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(data.scenes[i] === scene)));
    const rows = scene.samples, n = rows.length;
    const W = 1040, H = 280, m = { l: 52, r: 12, t: 10, b: 34 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const top = Math.max(...rows.map((r) => r.broad), 1), ticks = linTicks(0, top, 4), ymax = Math.max(top, ticks[ticks.length - 1]);
    const y = (v) => m.t + ph * (1 - v / ymax), dx = pw / n, bw = Math.min(24, dx - 2), tEnd = rows[n - 1].t;
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' });
    svg.append(s('g', { class: 'grid' }, ticks.map((t) => s('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }))));
    svg.append(s('g', { class: 'tick' }, ticks.map((t) => s('text', { x: m.l - 8, y: y(t) + 4, 'text-anchor': 'end' }, compact(t)))));
    svg.append(s('g', { class: 'axis' }, s('line', { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) })));
    const xt = linTicks(0, tEnd, 6).filter((t) => t <= tEnd);
    svg.append(s('g', { class: 'tick' }, xt.map((t) => s('text', { x: m.l + pw * (t / tEnd) * ((n - 0.5) / n), y: H - 12, 'text-anchor': 'middle' }, `${t} s`))));
    rows.forEach((r, i) => {
      const g = s('g', { class: 'col', 'data-i': i }), x = m.l + i * dx + (dx - bw) / 2;
      let base = 0;
      PARTS.forEach((p, pi) => {
        const v = r[p.key];
        if (v <= 0) return;
        const y0 = y(base), y1 = y(base + v), hgt = Math.max(0, y0 - y1 - (pi < PARTS.length - 1 ? 2 : 0)); // 2 px of surface between segments
        base += v;
        if (hgt < 0.5) return;
        const last = PARTS.slice(pi + 1).every((q) => r[q.key] <= 0), rr = last ? Math.min(4, hgt, bw / 2) : 0;
        g.append(s('path', { fill: p.color, d: `M${x},${y0} V${y0 - hgt + rr} q0,${-rr} ${rr},${-rr} H${x + bw - rr} q${rr},0 ${rr},${rr} V${y0} Z` }));
      });
      g.append(s('rect', { x: m.l + i * dx, y: m.t, width: dx, height: ph, fill: 'transparent' })); // the whole slot is the hit target
      g.addEventListener('pointermove', (e) => { hover = i; renderSample(); tip.show(tipFor(r), e.clientX, e.clientY); });
      g.addEventListener('pointerleave', () => { hover = -1; renderSample(); tip.hide(); });
      g.addEventListener('click', () => { pinned = i; renderSample(); });
      svg.append(g);
    });
    const pin = s('path', { class: 'pin', d: `M${-5},${m.t + ph + 4} l5,6 l5,-6 z`, fill: 'var(--text)', 'data-x0': m.l + dx / 2, 'data-dx': dx });
    svg.append(pin);
    $('stack-chart').replaceChildren(svg);
    $('funnel-table').replaceChildren(h('table', { class: 'data' },
      h('thead', null, h('tr', null, ['t (s)', 'step', 'proposed', 'dropped', 'carried', 'searched', 'swept', 'contact rows'].map((c, i) => h('th', { class: i ? 'num' : '' }, c)))),
      h('tbody', null, rows.map((r) => h('tr', null, [r.t.toFixed(2), r.step, r.broad, r.dropped, r.carried, r.searched, r.swept, r.contacts].map((v, i) => h('td', { class: i ? 'num' : '' }, i ? fmtInt(v) : v)))))));
    renderSample();
  }
  const tipFor = (r) => h('div', null, h('div', null, h('b', null, `t = ${r.t.toFixed(2)} s`), ` · ${fmtInt(r.broad)} pairs proposed`),
    ...PARTS.map((p) => h('div', { class: 'row' }, h('span', { class: 'ln', style: { background: p.color } }), p.name, h('span', { class: 'v' }, `${fmtInt(r[p.key])} · ${pct(r[p.key], r.broad)}`))),
    h('div', { class: 'row' }, 'Contact rows', h('span', { class: 'v' }, fmtInt(r.contacts))));
  $('stack-chart').addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    pinned = Math.max(0, Math.min(scene.samples.length - 1, pinned + (e.key === 'ArrowRight' ? 1 : -1)));
    renderSample();
  });
  $('funnel-note').textContent = `Counters read on ${data.gpu} by scripts/pipeline_counts.mjs, ${data.scenes[0].samples.length} samples per run. A pair in contact gives up to eight rows, so rows outnumber pairs.`;
  render();
  addEventListener('resize', renderSample);
}
funnel();

// =====================================================================================================================
// 3. Broad phase (an illustration: bodies in a grid with two cell sizes)
// =====================================================================================================================

{
  const canvas = $('broad'), bv = V.makeView(canvas, [0, 0, 1.6, 1]), visible = watch(canvas);
  let seed = 12345;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const FINE = 0.1, COARSE = 0.4;
  const bodies = [{ x: 0.8, y: 0.05, hx: 0.78, hy: 0.035, level: 2 }];
  for (let i = 0; i < 46; i++) { const r = 0.018 + 0.02 * rnd(); bodies.push({ x: 0.06 + 1.48 * rnd(), y: 0.13 + 0.8 * rnd(), hx: r, hy: r, level: 0, round: true }); }
  for (let i = 0; i < 5; i++) { const r = 0.07 + 0.05 * rnd(); bodies.push({ x: 0.15 + 1.3 * rnd(), y: 0.25 + 0.6 * rnd(), hx: r, hy: r, level: 1, round: true }); }
  const overlap = (a, b) => Math.abs(a.x - b.x) <= a.hx + b.hx && Math.abs(a.y - b.y) <= a.hy + b.hy;
  let pairs = 0;
  for (let i = 0; i < bodies.length; i++) for (let j = i + 1; j < bodies.length; j++) if (overlap(bodies[i], bodies[j])) pairs++;
  // start on the small body with the most candidates
  let pick = bodies.filter((b) => b.level === 0).map((b) => [bodies.filter((o) => o !== b && overlap(o, b)).length, b]).sort((p, q) => q[0] - p[0])[0][1];
  const hit = (x, y) => {
    let best = null, d = Infinity;
    for (const b of bodies) { if (b.level === 2) continue; const q = Math.hypot(b.x - x, b.y - y) - b.hx; if (q < d) { d = q; best = b; } }
    return best;
  };
  canvas.addEventListener('pointermove', (e) => { const p = bv.world(e); pick = hit(p[0], p[1]) || pick; });
  const cellsOf = (b, size) => { const out = []; for (let i = Math.floor((b.x - b.hx) / size); i <= Math.floor((b.x + b.hx) / size); i++) for (let j = Math.floor((b.y - b.hy) / size); j <= Math.floor((b.y + b.hy) / size); j++) out.push([i, j]); return out; };
  const draw = () => {
    requestAnimationFrame(draw);
    if (!visible()) return;
    const { ctx } = bv;
    bv.begin();
    const grid = (size, color) => { ctx.beginPath(); for (let x = 0; x <= 1.6001; x += size) { ctx.moveTo(x, 0); ctx.lineTo(x, 1); } for (let y = 0; y <= 1.0001; y += size) { ctx.moveTo(0, y); ctx.lineTo(1.6, y); } ctx.lineWidth = bv.px; ctx.strokeStyle = color; ctx.stroke(); };
    grid(FINE, 'rgba(139, 148, 158, 0.16)'); grid(COARSE, 'rgba(139, 148, 158, 0.42)');
    const own = pick.level === 0 ? FINE : COARSE, asked = cellsOf(pick, own), up = pick.level === 0 ? cellsOf(pick, COARSE) : [];
    ctx.fillStyle = 'rgba(88, 166, 255, 0.10)'; for (const [i, j] of up) ctx.fillRect(i * COARSE, j * COARSE, COARSE, COARSE);
    ctx.fillStyle = 'rgba(88, 166, 255, 0.30)'; for (const [i, j] of asked) ctx.fillRect(i * own, j * own, own, own);
    const cands = bodies.filter((b) => b !== pick && overlap(b, pick));
    for (const b of bodies) {
      const on = b === pick, c = cands.includes(b);
      ctx.beginPath();
      if (b.round) ctx.arc(b.x, b.y, b.hx, 0, 2 * Math.PI); else ctx.rect(b.x - b.hx, b.y - b.hy, 2 * b.hx, 2 * b.hy);
      ctx.fillStyle = on ? 'rgba(88, 166, 255, 0.5)' : c ? 'rgba(240, 136, 62, 0.45)' : 'rgba(139, 148, 158, 0.18)'; ctx.fill();
      ctx.lineWidth = (on || c ? 1.6 : 1) * bv.px; ctx.strokeStyle = on ? V.INK.cell : c ? V.INK.warn : V.INK.dim; ctx.stroke();
    }
    for (const b of cands) bv.line(pick.x, pick.y, b.x, Math.max(b.y - b.hy, Math.min(pick.y, b.y + b.hy)), V.INK.warn, 1.2);
    const n = bodies.length;
    $('broad-out').replaceChildren(h('b', null, `${n} bodies`), `: ${fmtInt(n * (n - 1) / 2)} possible pairs, `, h('b', null, `${pairs} proposed`),
      `. The body under the pointer asks ${asked.length} cell${asked.length > 1 ? 's' : ''} at its own level${up.length ? ` and ${up.length} above` : ''}, plus the level that holds the floor, and gets `,
      h('b', null, `${cands.length} candidate${cands.length === 1 ? '' : 's'}`), '.');
  };
  draw();
}

// =====================================================================================================================
// 4. Swept guard (an illustration: a ball crossing a thin wall within one step)
// =====================================================================================================================

{
  const canvas = $('swept'), sv = V.makeView(canvas, [-0.12, -0.05, 0.14, 0.05]), visible = watch(canvas);
  const R = 0.02, HALF = 0.002, X0 = -0.055, DT = 1 / 240, N = 64, slider = $('speed'), out = document.querySelector('output[for="speed"]');
  const gap = (x) => Math.abs(x) - HALF - R; // distance between the ball and the wall, negative when they overlap
  const draw = () => {
    requestAnimationFrame(draw);
    if (!visible()) return;
    const v = Number(slider.value), d = v * DT, x1 = X0 + d, { ctx } = sv;
    out.textContent = `${v.toFixed(1)} m/s`;
    sv.begin();
    ctx.fillStyle = 'rgba(139, 148, 158, 0.55)'; ctx.fillRect(-HALF, -0.05, 2 * HALF, 0.1);
    const ball = (x, color, dash, fill) => { ctx.beginPath(); ctx.arc(x, 0, R, 0, 2 * Math.PI); if (fill) { ctx.fillStyle = fill; ctx.fill(); } ctx.setLineDash(dash ? [5 * sv.px, 4 * sv.px] : []); ctx.lineWidth = 1.5 * sv.px; ctx.strokeStyle = color; ctx.stroke(); ctx.setLineDash([]); };
    sv.line(X0, 0, x1, 0, V.INK.line, 1);
    const guard = d > 0.35 * 2 * HALF;
    let first = -1;
    for (let k = 0; k < N; k++) {
      const x = X0 + d * (k + 1) / N, touching = gap(x) <= 0;
      if (touching && first < 0) first = k;
      if (guard) sv.dot(x, 0, 1.6, touching ? V.INK.warn : V.INK.dim);
    }
    ball(X0, V.INK.cell, false, 'rgba(88, 166, 255, 0.18)');
    ball(x1, V.INK.dim, true);
    sv.text('start of the step', X0, R, { dy: -12, align: 'center' });
    sv.text('end of the step', x1, -R, { dy: 13, align: 'center' });
    const g1 = gap(x1), past = x1 > 0;
    const end = g1 > 0 ? (past ? ['misses', 'the ball is clear of the wall, on the far side'] : ['clear', 'the ball has not reached the wall'])
      : past ? ['wrong side', 'they overlap, but the ball\'s centre is past the middle of the wall, so the normal points out of the far side'] : ['contact', 'they overlap on the side the ball came from'];
    let guardText;
    if (!guard) guardText = 'not needed: the ball moves less than a third of the wall\'s thickness.';
    else if (first < 0) guardText = 'no moment of the step touches.';
    else {
      const xe = X0 + d * (first + 1) / N;
      ball(xe, V.INK.text, false);
      sv.arrow(-HALF, 0, -0.03, 0, V.INK.text, 1.6);
      guardText = `first contact at ${(100 * (first + 1) / N).toFixed(0)}% of the step, on the side the ball came from (white outline, normal shown).`;
    }
    $('swept-out').replaceChildren(`The ball moves `, h('b', null, `${(d * 1e3).toFixed(1)} mm`), ` in one step of 1/240 s, ${(d / (2 * HALF)).toFixed(1)} times the wall's 4 mm. `,
      h('b', null, `End of the step alone: ${end[0]}`), ` (${end[1]}). `, h('b', null, 'Guard: '), guardText);
  };
  draw();
}

// =====================================================================================================================
// 5. Rows in a stack
// =====================================================================================================================

{
  const canvas = $('stack');
  let st = SC.stack({ n: 4 });
  const tv = V.makeView(canvas, [-0.75, -0.08, 0.75, 1.0]), visible = watch(canvas);
  const scale = () => 0.5 / (9.81 * st.world.bodies.filter((b) => !b.fixed).reduce((m, b) => m + b.mass, 0));
  $('stack-reset').addEventListener('click', () => { st = SC.stack({ n: 4 }); });
  V.grabWithPointer(tv, () => st.world);
  V.loop({
    h: st.world.h,
    step: () => { if (visible()) S.stepWorld(st.world); },
    draw: () => {
      if (!visible()) return;
      tv.begin();
      for (const b of st.world.bodies) V.drawBody(tv, b, b.fixed ? { mark: false } : {});
      V.drawRows(tv, st.world, { forceScale: scale() });
      V.drawGrab(tv, st.world);
      const rows = st.world.rows, on = rows.filter((r) => r.lam < 0).length;
      $('stack-hud').replaceChildren(h('span', null, 'rows ', h('b', null, String(rows.length))), h('span', null, 'carrying force ', h('b', null, String(on))));
    },
  });
}

// =====================================================================================================================
// 6. Recordings with the contact overlay, and the code map
// =====================================================================================================================

(async () => {
  const media = await tryJSON('media/media.json');
  const ids = media ? Object.keys(media.scenes).filter((k) => k.endsWith('_contacts')) : [];
  if (ids.length === 0) { $('contact-clips').replaceChildren(h('p', { class: 'dim small' }, 'Recordings are not part of this copy of the site.')); return; }
  $('contact-clips').replaceChildren(...ids.map((id) => {
    const { scene = id.replace(/_contacts$/, ''), camera } = media.scenes[id];
    const query = new URLSearchParams({ scene, contacts: 1, play: 1 });
    if (media.scenes[id].follow) query.set('follow', media.scenes[id].follow);
    else if (media.scenes[id].scene && id !== scene + '_contacts') query.set('camera', camera);
    const name = scene.replace(/^\d+_/, '').replace(/_/g, ' ').replace(/^vthread /, 'V-thread ');
    const title = name[0].toUpperCase() + name.slice(1);
    const view = camera?.split(',')[0] || 'Overview';
    return h('figure', null, clip(id, { controls: true }),
      h('figcaption', null, title + ' · ' + view + ' · ',
        h('a', { href: '../demo/index.html?' + query }, 'Run with contacts ↗')));
  }));
})();

const src = (f) => h('a', { href: `${REPO}/blob/main/${f}` }, h('code', null, f.replace(/^src\//, '')));
const MAP = [
  ['Shapes as functions', 'Primitives, combinations, free expressions and baked grids compiled to shader functions with gradients', ['src/core/shapes.js', 'src/core/expr.js', 'src/core/mesh_sdf.js']],
  ['Shapes that move and stretch', 'A map from material to space with up to four coordinates per body, driven or elastic', ['src/core/material_map.js', 'src/gpu/wgsl_deform.js']],
  ['Broad phase', 'Spatial hash with several cell sizes; proposes candidate pairs', ['src/gpu/wgsl_broadphase.js']],
  ['Two probes', 'narrow_cull_and_classify: box tests, two probes, pair cache, the decision to search or carry', ['src/gpu/wgsl_narrowphase.js']],
  ['Carried witnesses', 'narrow_polish_carried: one thread per stored witness', ['src/gpu/wgsl_narrowphase.js']],
  ['Swept guard', 'narrow_swept_guard: 64 threads test moments along a fast pair\'s step', ['src/gpu/wgsl_narrowphase.js']],
  ['Search, seeds', 'narrow_bnb_search: branch and bound over boxes, one workgroup per pair', ['src/gpu/wgsl_narrowphase.js', 'src/gpu/wgsl_subgroup_search.js']],
  ['Polish', 'narrow_bnb_polish: one thread per seed, stencil for creases', ['src/gpu/wgsl_narrowphase.js']],
  ['Rows', 'narrow_bnb_emit: up to eight rows per pair, forces handed on from the last step', ['src/gpu/wgsl_narrowphase.js']],
  ['Colouring', 'Bodies that share no row get the same colour and are solved together', ['src/gpu/wgsl_coloring.js']],
  ['Solve', 'Augmented vertex block descent: one block per body, multipliers kept on the rows', ['src/gpu/wgsl_avbd.js']],
  ['Joints and chains', 'Hinges, ball joints and articulated trees projected exactly along the chain', ['src/gpu/wgsl_joints_tree.js', 'src/gpu/wgsl_hinge.js', 'src/gpu/wgsl_ball_chain.js']],
  ['Prediction and integration', 'Where each body would go with no contact; velocities recovered from the solved poses', ['src/gpu/wgsl_predictor.js']],
];
$('map').replaceChildren(...MAP.map(([stage2, what, files]) => h('tr', null, h('td', null, stage2), h('td', null, what), h('td', null, files.flatMap((f, i) => (i ? [' ', src(f)] : [src(f)]))))));
