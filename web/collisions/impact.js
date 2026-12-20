import { $, colors as c, num, mm, item, label, dot, line, arrow, background, choose, timeline, pressed } from './art.js';
import { lessons, configureLesson } from './lessons.js';
import { showMaterial } from './material.js';

const x = m => 260 + m * 2450, z = m => 259 - m * 2450;
const dash = '5 5';
function silhouette(frame, radius, outline = false) {
  const a = radius * 2450 * Math.exp(-frame.s / 2), b = radius * 2450 * Math.exp(frame.s);
  const shape = `<ellipse rx="${a}" ry="${b}" fill="${outline ? 'none' : 'url(#drop-a)'}"
    stroke="${outline ? '#bed1e3' : c.blue}" stroke-width="${outline ? 1.8 : 2.5}" stroke-dasharray="${outline ? dash : 'none'}"/>`;
  // The radial dot rides the same material pole throughout the recording.
  let stripe = '';
  if (!outline) {
    for (const q of [-.54, 0, .54]) {
      const height = b * Math.sqrt(1 - q * q);
      stripe += line(q * a, -height, q * a, height, '#6cb7ec77', 1.4);
    }
    stripe += dot(0, -b, 6, c.blue) + dot(0, 0, 3, c.ink, 'none');
  }
  return `<g transform="translate(${x(frame.x)} ${z(frame.z)}) rotate(${frame.angle * 180 / Math.PI})">${shape + stripe}</g>`;
}

function picture(track, i, ghost, mu, E) {
  const frame = track.frames[i], r = frame.rows[0];
  let g = background('drop', 640, 320);
  g += `<rect x="0" y="259" width="640" height="61" fill="url(#drop-b)"/>
    <rect x="0" y="259" width="640" height="61" fill="url(#drop-hatch)"/>`;
  g += line(0, 259, 640, 259, c.orange, 2);
  g += silhouette(frame, track.radius);
  if (ghost) g += silhouette(ghost, track.radius, true);
  if (r) {
    const p = x(r.p[0]), q = z(r.p[2]);
    const dn = 14 * r.N * r.n[0], vn = -14 * r.N * r.n[2];
    const dx = 14 * r.ft[0], dz = -14 * r.ft[2];
    if (r.T > .04 && r.N > .04) {
      g += line(p + dn, q + vn, p + dn + dx, q + vn + dz, c.t, 1.5, dash) +
        line(p + dx, q + dz, p + dx + dn, q + dz + vn, c.n, 1.5, dash);
      g += arrow(p, q, dx + dn, dz + vn, c.ink, 2.6, '5 5');
    }
    g += arrow(p, q, dn, vn, c.n, 4.2) + arrow(p, q, dx, dz, c.t, 4.2);
    g += dot(p, q, 5, r.N > 0 ? c.ink : c.bg, r.N > 0 ? c.bg : c.ink);
    if (r.N > 1.8) g += label(p + 14, q + vn + 8, 'N', c.n, 'start', 'back title');
    if (r.T > .6) g += label(p + dx + (dx < 0 ? -12 : 12), q + dz - 7, 'Fₜ', c.t, dx < 0 ? 'end' : 'start', 'back title');
  }
  g += label(23, 302, 'μ = ' + num(mu, 1) + '   ·   E = ' + E / 1000 + ' kPa', '#ffdbb6', 'start', '') +
    label(616, 302, 'fixed pad', '#ffdbb6', 'end', '') + line(473, 34, 543, 34, c.ink, 2.5) +
    line(473, 28, 473, 40, c.ink, 2.5) + line(543, 28, 543, 40, c.ink, 2.5) +
    label(557, 40, '5 N', c.ink) + label(24, 38, 'x–z', c.faint, 'start', 'back fine');
  $('impact').innerHTML = g;
  $('impact').setAttribute('aria-label', `Friction coefficient ${mu}, ball height ${mm(frame.z)} millimetres. ${r ? 'Normal load ' + num(r.N) + ' newtons, friction ' + num(r.T) + ' newtons.' : 'No contact.'}`);
}

const plotX = i => 46 + 555 * i / 60;
function chart(track, index) {
  const plotY = f => 98 - 7.25 * f;
  let g = '';
  for (const y of [0, 6, 12]) g += line(46, plotY(y), 601, plotY(y), c.grid, 1) +
    label(34, plotY(y) + 6, y, c.faint, 'end', '');
  for (const k of [0, 12, 24, 36, 48, 60]) {
    g += label(plotX(k), 122, k === 60 ? '250 ms' : num(k * 1000 / track.fps, 0), c.faint, 'middle', '');
  }
  const curves = [[r => r.N, c.n], [r => r.T, c.t], [r => r.mu * r.N, c.lime]];
  for (const [get, col] of curves) {
    const samples = track.frames.map((a, i) => [plotX(i), plotY(a.rows.length ? get(a.rows[0]) : 0)]);
    g += `<polyline points="${samples.map(p => p.join(',')).join(' ')}" fill="none" stroke="${col}"
      stroke-width="${col === c.lime ? 1.8 : 2.8}" stroke-linejoin="round" stroke-dasharray="${col === c.lime ? dash : 'none'}"/>`;
    g += dot(...samples[index], col === c.lime ? 2.5 : 4, col, c.bg, 1);
  }
  g += line(plotX(index), 5, plotX(index), 99, c.ink, 1.45, '4 4');
  $('load-chart').innerHTML = g;
}

function disk(row, budget, ratio) {
  const normalized = x => budget > 0 ? 33 * x / budget : 0;
  const dx = normalized(row?.ft[0] ?? 0), dy = -normalized(row?.ft[1] ?? 0);
  return `<div class="budget">
    <svg viewBox="0 0 82 82" role="img" aria-label="Tangential force relative to the Coulomb disk">
    ${dot(41, 41, 33, budget > 0 ? '#583c24' : 'none', budget > 0 ? c.t : c.grid, 1.5)}
    ${line(2, 41, 80, 41, '#967555', 1)}${line(41, 2, 41, 80, '#967555', 1)}
    ${arrow(41, 41, dx, dy, c.t, 2.5)}${dot(41 + dx, 41 + dy, 4.5, c.t)}
    </svg><div>${budget > 0 ? `<b>${num(100 * ratio, 1)}% of μN</b>${num(row.T)} of ${num(budget)} N` :
    '<b>No friction budget</b>' + (row?.N > 0 ? 'The coefficient is zero.' : 'The normal load is zero.')} </div></div>`;
}
function readout(track, i, mu) {
  const a = track.frames[i], r = a.rows[0], budget = (r?.N ?? 0) * mu;
  const ratio = budget > 0 ? r.T / budget : 0;
  const title = !r ? 'No row' : r.N === 0 ? 'Unloaded row' : !mu ? 'Normal force only' :
    ratio >= .9999 ? 'At the friction limit' : 'Inside the friction disk';
  const detail = !r ? 'No contact row on this step. The ball can keep rotating and deforming in flight.' :
    !r.N ? 'The detector kept a nearby witness. Its multiplier has released.' :
    'The disk shows the fraction of available friction in use. Its radius represents μN for this sample.';
  $('loads').innerHTML = `<p class="eyebrow">Output ${i} of ${track.frames.length - 1} / 0.05× playback</p><h3>${title}</h3>
    <dl>${item('Gap at detection', r ? mm(r.gap, 3) + ' mm' : '—')}
    ${item('Normal force', num(r?.N ?? 0) + ' N', 'normal')}${item('Friction magnitude', num(r?.T ?? 0) + ' N' + (r?.T > .001 ? r.ft[0] < 0 ? ' ←' : ' →' : ''), 'friction')}</dl>
    ${disk(r, budget, ratio)}<dl>
    ${item('Velocity x / spin y', num(a.vx, 3) + ' m/s · ' + num(a.spin, 1) + ' rad/s')}
    ${item('Slip speed', r ? mm(r.slip, 1) + ' mm/s' : '—')}
    ${item('Moment about y', num(r?.torque ?? 0, 4) + ' N·m')}
    ${item('Axial mode s', num(a.s, 3))}
    ${item('Axial diameter', mm(2 * track.radius * Math.exp(a.s)) + ' mm')}
    ${item('Mode load Qₛ', num(r?.load ?? 0, 3) + ' J')}</dl>
    <p class="explain">${detail}</p>`;
}

// Each column uses the corresponding run's GPU decomposition, at the same
// output time. Even the sign of the tangential reaction can differ.
function comparison(soft, stiff, mu, i, E) {
  const pair = [soft[mu], stiff[mu]].map(track => track.frames[i].rows[0]);
  $('compare-stamp').textContent = num(i * 1000 / soft[mu].fps) + ' ms  /  μ = ' + num(mu, 1);
  const table = $('contributions');
  table.dataset.column = E === 3000 ? '2' : '3';
  table.tBodies[0].innerHTML = ['Translation', 'Rotation', 'Deformation', 'Slip', 'Friction'].map((title, k) => {
    const cells = pair.map(r => {
      if (!r) return '<td>—</td>';
      const v = k === 4 ? r.ft[0] : k === 3 ? r.slipX : r.partsX[k];
      return '<td>' + (v >= .0005 ? '+' : '') + num(v, 3) + '</td>';
    });
    return '<tr><th scope="row">' + title + (k === 4 ? ' (N)' : ' (m/s)') + '</th>' + cells.join('') + '</tr>';
  }).join('');
}

export function impact(soft, stiff, source) {
  const params = new URLSearchParams(location.search);
  const requested = Number(params.get('frame'));
  const lesson = lessons.find(l => l.id === source.id);
  const input = configureLesson(structuredClone(source), lesson, params);
  let mu = input.bodies[0].mu;
  let E = input.bodies.find(b => b.material).material.E;
  const runs = { 3000: soft, 6000: stiff };
  let material = params.get('view') === 'material';
  const outline = $('compare');
  if (['none', 'dry', 'modulus'].includes(params.get('outline'))) outline.value = params.get('outline');
  pressed($('modulus'), lesson.moduli.indexOf(E));
  pressed($('friction'), [...$('friction').querySelectorAll('button')].findIndex(b => Number(b.textContent) === mu));
  const base = soft[0], count = base.frames.length;
  const presets = $('impact-presets');
  const launch = document.querySelector('[data-live="glancing"]');
  const url = new URL(launch.href);
  url.searchParams.delete('play');
  function setup() {
    const current = runs[E][mu].frames;
    pressed($('impact-view'), material ? 1 : 0);
    $('material-key').hidden = !material;
    $('outline-label').hidden = material;
    document.querySelector('#impact-lab .legend .sum').hidden = material;
    if (material) url.searchParams.set('view', 'material');
    else url.searchParams.delete('view');
    const shortest = current.reduce((min, f, j) => f.s < current[min].s ? j : min, 0);
    $('peak').dataset.index = shortest;
    url.searchParams.set('mu', mu);
    url.searchParams.set('E', E);
    const download = $('impact-input');
    const raw = configureLesson(structuredClone(source), lesson, url.searchParams);
    download.download = 'glancing-' + E + 'Pa-mu' + mu + '.json';
    download.href = 'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(raw, null, 2));
  }
  setup();
  const control = timeline($('impact-time'), {
    initial: params.has('frame') && Number.isInteger(requested) && requested >= 0 && requested < count ? requested : 19,
    count, frameSeconds: 1 / base.fps, speed: .05, title: 'impact',
    stamp: i => num(1000 * i / base.fps) + ' ms',
    paint(i) {
      const ghost = outline.value === 'modulus' ? runs[E === 3000 ? 6000 : 3000][mu] :
        outline.value === 'dry' && mu ? runs[E][0] : null;
      if (material) showMaterial(runs[E][mu], i);
      else picture(runs[E][mu], i, ghost?.frames[i], mu, E);
      chart(runs[E][mu], i);
      readout(runs[E][mu], i, mu);
      comparison(soft, stiff, mu, i, E);
      url.searchParams.set('frame', i);
      url.searchParams.set('outline', outline.value);
      launch.href = url.href;
      const share = new URLSearchParams({ mu, E, frame: i, outline: outline.value });
      if (material) share.set('view', 'material');
      $('frame-link').href = '?' + share + '#forces';
      presets.querySelectorAll('button').forEach(btn => btn.setAttribute('aria-pressed', String(Number(btn.dataset.index) === i)));
    },
  });
  function change() {
    control.pause();
    setup();
    control.update();
  }
  choose($('friction'), (_, btn) => { mu = Number(btn.textContent); change(); });
  choose($('modulus'), (_, btn) => { E = Number(btn.dataset.e); change(); });
  choose($('impact-view'), i => { material = i === 1; change(); });
  $('reverse').onclick = () => {
    mu = .3;
    material = false;
    pressed($('friction'), lesson.coefficients.indexOf(mu));
    outline.value = 'modulus';
    setup();
    control.go(25);
  };
  outline.onchange = control.update;
  choose(presets, (_, btn) => control.go(Number(btn.dataset.index)));
  function scrub(e) {
    const r = $('load-chart').getBoundingClientRect();
    const u = (640 * (e.clientX - r.left) / r.width - plotX(0)) / (plotX(count - 1) - plotX(0));
    control.go(u * (count - 1));
  }
  $('load-chart').onpointerdown = e => {
    if (!e.isPrimary) return;
    $('load-chart').setPointerCapture(e.pointerId);
    scrub(e);
  };
  $('load-chart').onpointermove = e => { if ($('load-chart').hasPointerCapture(e.pointerId)) scrub(e); };
}
