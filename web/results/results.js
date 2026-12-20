// The results page, drawn from data/results.json (scripts/collect_results.mjs). Nothing is judged here.

import { h, s, getJSON, tryJSON, fmtInt, fmtMs, median, verdict, statusChip, stepMs, checksLine, checkBadge, measuredScore, threadCaption, measurementDates, repeatedTrajectory, tip, decades } from '../site.js';

const $ = (id) => document.getElementById(id);
const [data, replay] = await Promise.all([getJSON('data/results.json'), tryJSON('benchmarks/latest.json')]);
const scenes = data.scenes.filter((sc) => sc.runs.some((r) => r.total > 0 || r.sim_failed));
const official = scenes.filter((sc) => sc.group === 'official'), examples = scenes.filter((sc) => sc.group === 'example');
const N = data.runs, runsWord = N === 1 ? 'one run' : `${N} runs`;
const dates = measurementDates(data);
const runScope = N === 1 ? 'in one run' : `in all ${runsWord}`;
const short = (id) => id.replace(/_/g, ' ');
const demo = (sc) => `../demo/index.html?scene=${sc.id}${sc.dynamic >= 16000 ? '' : '&play=1'}`; // a large scene waits for Play
const count = (list, v) => list.filter((sc) => verdict(sc) === v).length;

// ---- head and tiles -------------------------------------------------------------------------------------------------
$('lead').textContent = `We ran all ${scenes.length} scenes ${N === 1 ? 'once' : `${N} times`} on ${data.environment.gpu} with sleeping disabled. The tables show every run of ${data.commit} (${dates}).`;

const largest = (list) => list.reduce((m, sc) => (m && m.dynamic >= sc.dynamic ? m : sc), null);
const bigOfficial = largest(official) || largest(scenes);
let checksAll = 0, checksOk = 0, skipped = 0;
for (const sc of scenes) for (const c of sc.checks) {
  if (c.runs.every(r => r?.skipped)) { skipped++; continue; }
  checksAll++;
  if (c.runs.every(r => r?.pass && !r.skipped)) checksOk++;
}
const mixedNote = (list) => { const m = count(list, 'mixed'); return m ? `; ${m} more pass${m === 1 ? 'es' : ''} in some runs` : ''; };
const tile = (label, value, unit, note) => h('div', { class: 'card tile' }, h('div', { class: 'label' }, label), h('div', { class: 'value' }, value, unit ? h('small', null, ` ${unit}`) : null), h('div', { class: 'note' }, note));
$('tiles').replaceChildren(...[
  tile('Benchmark scenes passing', String(count(official, 'pass')), `of ${official.length}`, `${runScope}${mixedNote(official)}`),
  tile('Example scenes passing', String(count(examples, 'pass')), `of ${examples.length}`, `${runScope}${mixedNote(examples)}`),
  tile('Checks passing', fmtInt(checksOk), `of ${fmtInt(checksAll)}`, `${runScope} · ${skipped} skipped`),
  bigOfficial ? tile(official.length ? 'Largest benchmark scene' : 'Largest scene', fmtInt(bigOfficial.dynamic), 'bodies', `${fmtMs(stepMs(bigOfficial))} per step`) : null,
].filter(Boolean));

// ---- meter list: step time against each official scene's limit -------------------------------------------------------
$('meter-sub').textContent = `Median GPU time per step with island sleeping off. Each bar shows the fraction of the scene’s time limit used.${N > 1 ? ' The result is the median of ' + runsWord + '.' : ''}`;
const meters = $('meters');
meters.append(h('div', { class: 'head' }, 'Scene'), h('div', { class: 'head bar' }, 'Share of the limit'), h('div', { class: 'head', style: { textAlign: 'right' } }, 'Step / limit'), h('div', { class: 'head' }, 'Checks'));
for (const sc of official) {
  const ms = stepMs(sc), share = sc.gate_ms && ms != null ? ms / sc.gate_ms : null;
  const fill = h('div', { class: 'fill', style: { width: `${Math.min(100, 100 * (share ?? 0))}%`, background: share > 1 ? 'var(--critical)' : 'var(--series-1)' } });
  const track = h('div', { class: 'track', tabindex: '0', role: 'img', 'aria-label': `${short(sc.id)}: ${fmtMs(ms)} of ${sc.gate_ms} ms` }, fill);
  const show = (e) => tip.show(h('div', null, h('b', null, fmtMs(ms)), ` per step, ${share == null ? '' : `${(100 * share).toFixed(share < 0.1 ? 1 : 0)}% of the ${sc.gate_ms} ms limit`}`,
    h('div', null, `${fmtInt(sc.dynamic)} moving bodies · runs: ${sc.runs.map((r) => fmtMs(r.step_ms_p50)).join(', ')}`)), e.clientX ?? track.getBoundingClientRect().left, e.clientY ?? track.getBoundingClientRect().top);
  track.addEventListener('pointermove', show); track.addEventListener('pointerleave', tip.hide);
  track.addEventListener('focus', show); track.addEventListener('blur', tip.hide);
  meters.append(
    h('a', { class: 'name', href: `#${sc.id}`, title: sc.title, onclick: () => openRow(sc.id) }, short(sc.id)),
    track,
    h('div', { class: 'fig' }, fmtMs(ms).replace(' ms', ''), h('small', null, ` / ${sc.gate_ms} ms`)),
    statusChip(sc),
  );
}

// ---- what fails -------------------------------------------------------------------------------------------------------
const failing = scenes.filter((sc) => verdict(sc) !== 'pass');
$('fails-lead').textContent = failing.length === 0 ? `All ${scenes.length} scenes passed in ${runsWord}. The verifier skips the velocity check when frames are more than 30 ms apart. This affects ${skipped} scenes per run.`
  : `${failing.length} of ${scenes.length} scenes fail at least one check in at least one run: ${failing.filter((x) => x.group === 'official').length} in the benchmark suite and ${failing.filter((x) => x.group === 'example').length} among the examples. The benchmark's rule is that a failing check is an engine bug, not a matter of opinion about the check. The verifier's own words:`;
const mm = m => m > 0 && m < 1e-6 ? '<0.001' : String(Number((m * 1000).toPrecision(4)));
const repeatable = scenes.filter(sc => repeatedTrajectory(sc) !== null);
if (repeatable.length && repeatable.length === scenes.length) {
  const section = $('repeatability');
  const varied = repeatable.filter(sc => !repeatedTrajectory(sc));
  const matches = group => group.filter(repeatedTrajectory).length;
  section.append(h('h3', null, 'Did the runs produce identical motion?'),
    h('p', { class: 'prose' },
      `The binary frames matched byte for byte across all ${N} runs for ${matches(official)} of ${official.length} benchmarks and ${matches(examples)} of ${examples.length} examples. `,
      'The comparison uses SHA-256 hashes of the raw trajectories. It excludes timing data.'));
  if (varied.length) {
    const link = sc => h('a', { href: '#' + sc.id, onclick: () => openRow(sc.id) }, short(sc.id));
    const details = h('details', { class: 'table-toggle' },
      h('summary', null, 'Inspect the ' + varied.length + ' scenes with differences'));
    if (varied.every(sc => sc.center_spread)) {
      varied.sort((a, b) => b.center_spread.peak_m - a.center_spread.peak_m);
      const peak = varied[0].center_spread;
      if (peak.peak_m > 0) {
        section.append(h('p', { class: 'prose' }, 'The largest difference in position was ',
          h('strong', null, mm(peak.peak_m) + ' mm'), ' for ', h('code', null, peak.body),
          ' in ', link(varied[0]), ' at ' + peak.at_s.toFixed(3) + ' s.'));
      }
      const rows = varied.map(sc => {
        const s = sc.center_spread;
        const when = s.body == null ? 'Identical centers' :
          `${s.body} · ${s.at_s.toFixed(3)} s · runs ${s.runs.join(' and ')}`;
        return h('tr', null,
          h('td', null, link(sc), h('div', { class: 'title' }, when)),
          h('td', { class: 'num' }, mm(s.peak_m)), h('td', { class: 'num' }, mm(s.final_m)));
      });
      details.append(
        h('p', { class: 'prose' }, 'We compared each body’s center at matching output times for every pair of runs. ',
          'Peak covers all frames. The last column takes the maximum over all bodies in the final frame. ',
          'A change in rotation or velocity alone can change the hash while leaving the centers in the same place.'),
        h('table', { id: 'position-spread', class: 'data' },
          h('thead', null, h('tr', null, h('th', null, 'Scene and peak'),
            h('th', { class: 'num' }, 'Peak (mm)'), h('th', { class: 'num' }, 'Final (mm)'))),
          h('tbody', null, rows)));
    } else {
      details.append(h('p', { class: 'prose' }, varied.flatMap((sc, i) => [i ? ' · ' : '', link(sc)])));
    }
    section.append(details);
  }
  section.hidden = false;
}
const checkLines = (sc, onlyFailing) => h('ul', { class: 'checks' }, sc.checks.filter((c) => !onlyFailing || c.runs.some((r) => r && !r.pass)).map((c) => {
  const details = [...new Set(c.runs.filter(Boolean).map((r) => r.detail))];
  return h('li', null, checkBadge(c), h('span', null, c.label),
    h('span', { class: 'detail' }, details.length === 1 ? details[0] : c.runs.map((r, i) => `run ${i + 1}: ${r ? r.detail : 'no result'}`).join('  ·  ')));
}));
const failCard = (sc) => h('div', { class: 'card' },
  h('h3', null, h('a', { href: `#${sc.id}`, onclick: () => openRow(sc.id) }, short(sc.id)), statusChip(sc), h('span', { class: 'dim small' }, `${sc.group === 'official' ? 'benchmark' : 'example'} · checks passed per run: ${checksLine(sc)}`)),
  h('p', { class: 'title' }, sc.title),
  sc.runs.some((r) => r.sim_failed) ? h('p', { class: 'small' }, 'The simulator did not finish in at least one run.') : null,
  checkLines(sc, true));
// the examples are many: one line each, which opens to the verifier's lines
const failRow = (sc) => h('details', { class: 'failrow' },
  h('summary', null, h('span', { class: 'nm' }, short(sc.id)), statusChip(sc), h('span', { class: 'dim small' }, `${checksLine(sc)} checks`),
    h('span', { class: 'why' }, sc.checks.filter((c) => c.runs.some((r) => r && !r.pass)).map((c) => c.label).join('; '))),
  h('p', { class: 'title' }, sc.title, ' · ', h('a', { href: `../scenes/index.html#${sc.id}` }, 'recording'), ' · ', h('a', { href: `#${sc.id}`, onclick: () => openRow(sc.id) }, 'every check')),
  sc.runs.some((r) => r.sim_failed) ? h('p', { class: 'small' }, 'The simulator did not finish in at least one run.') : null,
  checkLines(sc, true));
{
  const off = failing.filter((sc) => sc.group === 'official'), ex = failing.filter((sc) => sc.group !== 'official');
  $('fails').replaceChildren(...[...off.map(failCard),
    ex.length ? h('div', { class: 'card' }, h('h3', null, `Examples: ${ex.length} ${ex.length === 1 ? 'scene' : 'scenes'}`),
      h('p', { class: 'title' }, 'The checks that fail are named on each line; open a line for the verifier’s numbers.'), ex.map(failRow)) : null].filter(Boolean));
}

// ---- scatter: step time against moving bodies ---------------------------------------------------------------------------
{
  const SERIES = [{ group: 'official', name: 'Benchmark suite', color: 'var(--series-1)' }, { group: 'example', name: 'Examples', color: 'var(--series-2)' }];
  $('scatter-legend').append(...SERIES.map((x) => h('li', null, h('span', { class: 'dot', style: { background: x.color } }), x.name)));
  const pts = scenes.map((sc) => ({ sc, x: sc.dynamic, y: stepMs(sc) })).filter((p) => p.y != null && p.x > 0);
  const W = 1040, H = 400, m = { l: 62, r: 20, t: 14, b: 44 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  const xlo = 0.8, xhi = Math.max(...pts.map((p) => p.x)) * 1.6, ylo = Math.min(...pts.map((p) => p.y)) * 0.7, yhi = Math.max(...pts.map((p) => p.y)) * 1.6;
  const X = (v) => m.l + pw * (Math.log10(v / xlo) / Math.log10(xhi / xlo)), Y = (v) => m.t + ph * (1 - Math.log10(v / ylo) / Math.log10(yhi / ylo));
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Step time against moving bodies, logarithmic axes' });
  const xt = decades(1, xhi), yt = decades(ylo, yhi);
  svg.append(s('g', { class: 'grid' }, yt.map((t) => s('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) })), xt.map((t) => s('line', { x1: X(t), x2: X(t), y1: m.t, y2: m.t + ph }))));
  svg.append(s('g', { class: 'axis' }, s('line', { x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph })));
  svg.append(s('g', { class: 'tick' }, yt.map((t) => s('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end' }, `${t >= 1 ? t : t.toFixed(Math.ceil(-Math.log10(t)))} ms`)),
    xt.map((t) => s('text', { x: X(t), y: m.t + ph + 18, 'text-anchor': 'middle' }, t >= 1000 ? `${t / 1000}K` : String(t)))));
  svg.append(s('text', { x: m.l + pw / 2, y: H - 6, 'text-anchor': 'middle' }, 'moving bodies'));
  const marks = pts.map((p) => {
    const color = SERIES.find((x) => x.group === p.sc.group).color;
    return s('circle', { class: 'pt', cx: X(p.x), cy: Y(p.y), r: 4.5, fill: color, stroke: 'var(--panel)', 'stroke-width': 2 });
  });
  svg.append(...marks);
  // a few direct labels: the largest scenes
  const labelled = [...pts].sort((a, b) => b.x - a.x).slice(0, 4);
  const taken = [];
  for (const p of labelled) {
    const x = X(p.x) - 9, y = Y(p.y) + 4;
    if (taken.some((q) => Math.abs(q - y) < 13)) continue; // a label that would sit on another is left to the tooltip
    taken.push(y);
    svg.append(s('text', { x, y, 'text-anchor': 'end' }, short(p.sc.id)));
  }
  // the pointer only has to be nearest, not on the mark
  const hit = s('rect', { x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent' });
  let cur = -1;
  const pick = (e) => {
    const r = svg.getBoundingClientRect(), k = W / r.width, px = (e.clientX - r.left) * k, py = (e.clientY - r.top) * k;
    let best = -1, d = 40 * 40;
    pts.forEach((p, i) => { const q = (X(p.x) - px) ** 2 + (Y(p.y) - py) ** 2; if (q < d) { d = q; best = i; } });
    if (cur >= 0) marks[cur].setAttribute('r', 4.5);
    cur = best;
    if (best < 0) { tip.hide(); return; }
    marks[best].setAttribute('r', 6.5);
    const p = pts[best];
    tip.show(h('div', null, h('b', null, short(p.sc.id)), h('div', { class: 'row' }, 'Step', h('span', { class: 'v' }, fmtMs(p.y))), h('div', { class: 'row' }, 'Moving bodies', h('span', { class: 'v' }, fmtInt(p.x))),
      h('div', null, p.sc.group === 'official' ? 'benchmark suite' : 'example')), e.clientX, e.clientY);
  };
  hit.addEventListener('pointermove', pick);
  hit.addEventListener('pointerleave', () => { if (cur >= 0) marks[cur].setAttribute('r', 4.5); cur = -1; tip.hide(); });
  hit.addEventListener('click', () => { if (cur >= 0) { openRow(pts[cur].sc.id); location.hash = pts[cur].sc.id; } });
  svg.append(hit);
  $('scatter').append(svg);
}

// ---- where a step's time goes ---------------------------------------------------------------------------------------------
{
  const st = await tryJSON('data/stages.json');
  if (st && st.scenes?.length) {
    // four groups in the picture, all six stages in the table
    const GROUPS = [
      { name: 'Predict and broad phase', keys: ['predict', 'broad'], color: 'var(--series-1)' },
      { name: 'Contact search', keys: ['narrow'], color: 'var(--series-2)' },
      { name: 'Colouring and solve', keys: ['graph', 'solve'], color: 'var(--series-3)' },
      { name: 'Velocities', keys: ['recover'], color: 'var(--series-4)' },
    ];
    const share = (x, of) => `${(100 * x / of).toFixed(x / of < 0.0995 ? 1 : 0)}%`;
    $('stages-section').hidden = false;
    $('stages-sub').textContent = `Shares of the GPU time of a whole run, measured with timestamps around the engine's own passes on ${st.gpu}. Timing each stage by itself costs time too, most of all in the small scenes, so these are shares; the step times are in the table below.`;
    $('stages-legend').append(...GROUPS.map((g) => h('li', null, h('span', { class: 'sw', style: { background: g.color } }), g.name)));
    const box = $('stages');
    box.append(h('div', { class: 'head' }, 'Scene · moving bodies'), h('div', { class: 'head mid' }, 'Share of the step'), h('div', { class: 'head', style: { textAlign: 'right' } }, 'Largest part'));
    for (const sc of st.scenes) {
      const parts = GROUPS.map((g) => ({ ...g, ms: g.keys.reduce((a, k) => a + sc.ms[k], 0) }));
      const bar = h('div', { class: 'bar', tabindex: '0', role: 'img', 'aria-label': `${short(sc.id)}: ${parts.map((p) => `${p.name} ${share(p.ms, sc.total_ms)}`).join(', ')}` },
        parts.map((p) => h('div', { style: { flex: `${Math.max(1000 * p.ms / sc.total_ms, 0.001)} 0 0`, background: p.color } })));
      const show = (e) => { const r = bar.getBoundingClientRect(); tip.show(h('div', null, h('b', null, short(sc.id)), parts.map((p) => h('div', { class: 'row' }, p.name, h('span', { class: 'v' }, `${share(p.ms, sc.total_ms)} · ${fmtMs(p.ms)}`)))), e.clientX ?? r.left, e.clientY ?? r.top); };
      bar.addEventListener('pointermove', show); bar.addEventListener('pointerleave', tip.hide);
      bar.addEventListener('focus', show); bar.addEventListener('blur', tip.hide);
      const top = parts.reduce((m, x) => (x.ms > m.ms ? x : m));
      box.append(h('div', { class: 'name', title: sc.title }, short(sc.id), h('small', { class: 'dim' }, ` · ${fmtInt(sc.dynamic)}`)), bar,
        h('div', { class: 'fig' }, share(top.ms, sc.total_ms), h('small', null, ` ${top.name.toLowerCase()}`)));
    }
    $('stages-table').append(h('table', { class: 'data' },
      h('thead', null, h('tr', null, h('th', null, 'Scene'), h('th', { class: 'num' }, 'Moving bodies'), st.stages.map((g) => h('th', { class: 'num' }, g.name)), h('th', { class: 'num' }, 'Mean step, timed this way'))),
      h('tbody', null, st.scenes.map((sc) => h('tr', null, h('td', null, short(sc.id)), h('td', { class: 'num' }, fmtInt(sc.dynamic)),
        st.stages.map((g) => h('td', { class: 'num' }, `${fmtMs(sc.ms[g.key]).replace(' ms', '')}`, h('small', { class: 'dim' }, ` ${share(sc.ms[g.key], sc.total_ms)}`))), h('td', { class: 'num' }, fmtMs(sc.total_ms)))))));
  }
}

// ---- every scene: filters, sortable table, details -------------------------------------------------------------------------
const state = { group: 'all', status: 'all', q: '', sort: 'file', dir: 1, open: new Set() };
const seg = (label, key, options) => h('div', { class: 'seg', role: 'group', 'aria-label': label }, options.map(([v, text]) => h('button', { type: 'button', 'data-k': key, 'data-v': v, 'aria-pressed': String(state[key] === v), onclick: () => { state[key] = v; renderTable(); } }, text)));
const search = h('input', { type: 'search', placeholder: 'Find a scene', 'aria-label': 'Find a scene', oninput: (e) => { state.q = e.target.value.toLowerCase(); renderTable(); } });
const counter = h('span', { class: 'count' });
$('filters').append(seg('Group', 'group', [['all', 'All'], ['official', 'Benchmark'], ['example', 'Examples']]), seg('Status', 'status', [['all', 'Any status'], ['pass', 'Passes'], ['notpass', 'Fails or varies']]), search, counter);

const COLS = [
  { key: 'file', name: 'Scene', get: (sc) => (sc.group === 'official' ? '0' : '1') + sc.id },
  { key: 'dynamic', name: 'Moving bodies', num: true, get: (sc) => sc.dynamic },
  { key: 'step', name: 'Step', num: true, get: (sc) => stepMs(sc) ?? Infinity },
  { key: 'checks', name: `Checks passed, per run`, get: (sc) => sc.runs.reduce((a, r) => a + r.passed - (r.skipped || 0), 0) / Math.max(1, sc.runs.reduce((a, r) => a + r.total - (r.skipped || 0), 0)) },
  { key: 'status', name: 'Status', get: (sc) => ({ pass: 2, mixed: 1, fail: 0 })[verdict(sc)] },
  { key: 'live', name: '' },
];

function positionNote(sc) {
  const same = repeatedTrajectory(sc);
  if (same === null) return null;
  const d = sc.center_spread;
  const text = same ? 'All recorded frames matched byte for byte.' :
    d ? `Body centers differed by up to ${mm(d.peak_m)} mm over the run and ${mm(d.final_m)} mm in the final frame.` :
      'The binary frames differed between runs.';
  const hashes = same ? [sc.runs[0]] : sc.runs;
  return h('div', { class: 'small' },
    h('p', null, text, ' ', h('a', { href: '#repeatability' }, 'Compare runs')),
    h('details', { class: 'frame-hashes' },
      h('summary', null, same ? 'Frame hash for all runs' : 'Frame hashes by run'),
      h('p', null, 'Compare the SHA-256 of your .bin file with the digest for the same scene and build.'),
      hashes.map((run, i) => h('div', null, same ? null : 'Run ' + (i + 1),
        h('code', null, run.trajectory_sha256)))));
}

function stepTimings(sc) {
  const time = ms => h('td', null, ms == null ? '–' : ms.toFixed(4));
  return h('table', { class: 'run-times', 'aria-label': 'GPU step time in milliseconds' },
    h('thead', null, h('tr', null,
      h('th', { scope: 'col' }, 'Run'), h('th', { scope: 'col' }, 'Median (ms)'),
      h('th', { scope: 'col', title: '95th percentile' }, 'P95 (ms)'))),
    h('tbody', null, sc.runs.map((r, i) => h('tr', null,
      h('th', { scope: 'row' }, String(i + 1)), time(r.step_ms_p50), time(r.step_ms_p95)))));
}

function detailRow(sc) {
  const motion = threadCaption(sc, data, replay);
  return h('tr', { class: 'detail' }, h('td', { colspan: String(COLS.length) }, h('div', { class: 'cols' },
    h('div', { class: 'run-timing' },
      h('div', { class: 'small dim' }, `${fmtInt(sc.bodies)} bodies, ${fmtInt(sc.dynamic)} moving · ${sc.duration} s at ${Math.round(1 / sc.dt)} steps per second${sc.gate_ms ? ` · Median limit ${sc.gate_ms} ms` : ''}`),
      stepTimings(sc),
      positionNote(sc),
      h('p', { class: 'small' }, h('a', { href: `../scenes/index.html#${sc.id}` }, 'Recording'), ' · ', h('a', { href: demo(sc) }, 'Run it live'), ' · ',
        sc.group === 'official' ? [h('a', { href: `../collisions/?case=${sc.id}#timing` }, 'Contact search'), ' · '] : null,
        h('code', null, sc.file)),
    ),
    h('div', { class: 'run-checks' }, h('div', { class: 'small dim' }, `Checks (${runsWord})`), checkLines(sc, false)),
    h('div', { class: 'run-notes' },
      motion ? h('p', { class: 'small' }, motion, ' ', h('a', { href: '../benchmarks/' }, 'Inspect the trace')) : null,
      sc.notes ? h('p', { class: 'small', style: { marginTop: '8px' } }, sc.notes) : null,
      sc.source ? h('p', { class: 'small dim' }, `Source · ${sc.source}`) : null,
      sc.oracle ? h('div', null, h('div', { class: 'small dim' }, 'Further measurements (first run)'), h('pre', null, sc.oracle)) : null,
    ))));
}

function renderTable() {
  for (const b of $('filters').querySelectorAll('button[data-k]')) b.setAttribute('aria-pressed', String(state[b.dataset.k] === b.dataset.v));
  const col = COLS.find((c) => c.key === state.sort);
  const rows = scenes.filter((sc) => (state.group === 'all' || sc.group === state.group)
    && (state.status === 'all' || (state.status === 'pass') === (verdict(sc) === 'pass'))
    && (!state.q || sc.id.toLowerCase().includes(state.q) || sc.title.toLowerCase().includes(state.q)))
    .sort((a, b) => { const x = col.get(a), y = col.get(b); return state.dir * (x < y ? -1 : x > y ? 1 : 0); });
  counter.textContent = `${rows.length} of ${scenes.length} scenes`;
  const head = h('thead', null, h('tr', null, COLS.map((c) => h('th', { class: c.num ? 'num' : '', 'aria-sort': c.key === state.sort ? (state.dir > 0 ? 'ascending' : 'descending') : null },
    c.get ? h('button', { type: 'button', onclick: () => { if (state.sort === c.key) state.dir = -state.dir; else { state.sort = c.key; state.dir = c.num ? -1 : 1; } renderTable(); } }, c.name, c.key === state.sort ? (state.dir > 0 ? ' ↑' : ' ↓') : '') : c.name))));
  const body = h('tbody');
  for (const sc of rows) {
    const open = state.open.has(sc.id);
    const tr = h('tr', { class: 'row', id: sc.id, tabindex: '0', 'aria-expanded': String(open) },
      h('td', null, h('b', null, short(sc.id)), h('div', { class: 'title', title: sc.title }, threadCaption(sc, data, replay) || sc.title)),
      h('td', { class: 'num' }, fmtInt(sc.dynamic), h('span', { class: 'phone' }, sc.dynamic === 1 ? ' moving body' : ' moving bodies')),
      h('td', { class: 'num' }, fmtMs(stepMs(sc)), h('span', { class: 'phone' }, '/step')),
      h('td', null, h('span', { class: 'runs', title: sc.runs.map((r, i) => `run ${i + 1}: ${measuredScore(r)}`).join(', ') }, sc.runs.map((r) => h('i', { class: r.pass ? '' : 'f' }))), ` ${checksLine(sc)}`),
      h('td', null, statusChip(sc)),
      h('td', null, h('a', { href: demo(sc), onclick: (e) => e.stopPropagation() }, 'Live')));
    const toggle = () => {
      if (state.open.has(sc.id)) state.open.delete(sc.id);
      else state.open.add(sc.id);
      const focused = document.activeElement === tr;
      renderTable();
      if (focused) document.getElementById(sc.id)?.focus({ preventScroll: true });
    };
    tr.addEventListener('click', toggle);
    tr.addEventListener('keydown', e => {
      if (e.target === tr && (e.key === 'Enter' || e.key === ' ')) {
        e.preventDefault();
        toggle();
      }
    });
    body.append(tr);
    if (open) body.append(detailRow(sc));
  }
  $('table').replaceChildren(head, body);
}

function openRow(id) {
  const existing = document.getElementById(id);
  if (existing?.getAttribute('aria-expanded') === 'true') return showTarget(existing);
  Object.assign(state, { group: 'all', status: 'all', q: '' });
  search.value = '';
  state.open.add(id);
  renderTable();
  showTarget(document.getElementById(id));
}

function showTarget(row) {
  if (!row) return;
  // Native fragment navigation can run after the table is built.
  row.style.scrollMarginTop = document.querySelector('header.site').offsetHeight + 12 + 'px';
  requestAnimationFrame(() => row.scrollIntoView({ block: 'start', behavior: 'instant' }));
}
renderTable();
function showFragment() {
  const id = location.hash.slice(1);
  if (scenes.some(sc => sc.id === id)) return openRow(id);
  if (id !== 'repeatability' || $('repeatability').hidden) return;
  const details = $('repeatability').querySelector('details');
  if (details) details.open = true;
  showTarget($('repeatability'));
}
window.addEventListener('hashchange', showFragment);
showFragment();

// ---- environment --------------------------------------------------------------------------------------------------------
const e = data.environment;
$('env').replaceChildren(`${dates} · ${e.gpu} through ${e.backend}, Node ${e.node}, ${e.os}, island sleeping off. Source revision `, h('code', null, data.commit || 'unknown'),
  `. The simulator reports step times. The verifier checks each run independently. Run these commands to repeat the measurements.`);
