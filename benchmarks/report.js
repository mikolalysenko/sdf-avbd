import { titles } from '../scene_titles.js';
import { appliedTorqueZ, torqueLabel } from '../demo/torque.js';
import { showBurr } from './burr.js';
import { showChain } from './chain.js';
import { showNeighbors } from './neighbors.js';
import { replay } from './replay.js';
import { showRotation } from './rotation.js';
import { measuredScore } from '../site.js';
import { loadedThreadPass, exampleReading, nutDescent, previousPeaks, previousSettling, stepComparison, threadLanding } from './compare.js';

const $ = id => document.getElementById(id);
const count = n => n.toLocaleString('en-US');
const demo = id => '../demo/?scene=' + encodeURIComponent(id);

const isSkipped = text => text.includes('(skipped)');
const skippedCount = scene => (scene.results ?? []).filter(([, text]) => isSkipped(text)).length;

const checkedScore = row => measuredScore({ passed: row.passed, total: row.checks, skipped: skippedCount(row) });

function stats(run) {
  const passed = run.scenes.filter(r => r.checks === r.passed).length;
  const total = field => run.scenes.reduce((sum, r) => sum + r[field], 0);
  const skipped = run.scenes.reduce((sum, r) => sum + skippedCount(r), 0);
  // Keep the verifier score distinct from the counts of measured passes.
  const checks = total('checks');
  const credited = total('passed');
  const counts = [`${credited - skipped} checks passed`];
  if (credited < checks) counts.push(`${checks - credited} failed`);
  if (skipped) counts.push(`${skipped} skipped`);
  return { scenarios: `${passed}/${run.scenes.length} scenarios`, score: `${credited}/${checks}`, counts };
}

function checkList(checks) {
  return checks.map(([ok, text]) => {
    const row = document.createElement('li');
    const skipped = isSkipped(text);
    row.className = skipped ? 'skipped' : ok ? 'pass' : 'fail';
    const icon = document.createElement('span');
    icon.textContent = skipped ? '–' : ok ? '✓' : '×';
    icon.setAttribute('role', 'img');
    icon.setAttribute('aria-label', skipped ? 'Skipped' : ok ? 'Passed' : 'Failed');
    row.append(icon, text.replaceAll('<=', '≤').replaceAll('>=', '≥').replaceAll('+-', '±'));
    return row;
  });
}

function compareTimes({ before, after, change }, extent) {
  const percent = Math.abs(change).toFixed(1);
  const sign = change < 0 ? '−' : '+';
  const width = extent ? Math.abs(change) / extent * 50 : 0;
  const side = change < 0 ? 'shorter' : 'longer';
  return `<td>${before.toFixed(4)}</td><td>${after.toFixed(4)}</td>
    <td>${percent === '0.0' ? '' : sign}${percent}%</td>
    <td class="budget"><div class="difference" aria-hidden="true">
      <i class="${side}" style="--value:${width}%"></i>
    </div></td>`;
}

function showScenarioChecks(runs, first, id, title) {
  const menu = $('check-run');
  menu.replaceChildren();
  for (const [label, run] of Object.entries(runs)) {
    const scene = run.scenes.find(r => r.id === id);
    if (scene?.results) menu.add(new Option(label + ' · ' + run.revision, run.revision));
  }
  menu.hidden = menu.length < 2;
  menu.value = first.revision;
  menu.onchange = () => {
    const run = Object.values(runs).find(r => r.revision === menu.value);
    const scene = run.scenes.find(r => r.id === id);
    $('case-revision').textContent = 'Scenario ' + id.slice(0, 2) + ' · ' + checkedScore(scene) + ' measured';
    $('case-list').replaceChildren(...checkList(scene.results));
  };
  menu.onchange();
  $('case-heading').textContent = title;
  $('case-scene').href = demo(id);
  $('details').showModal();
  $('details').scrollTop = 0;
}

function showSuite(run, runs, comparison, metric) {
  const { scenarios, score, counts } = stats(run);
  $('run-head').hidden = Boolean(comparison);
  $('compare-head').hidden = $('compare-note').hidden = !comparison;
  $('rows').classList.toggle('compare', Boolean(comparison));
  const measure = metric === 'p50_ms' ? 'Median' : '95th percentile';
  $('description').textContent = comparison
    ? `${measure} of full step time on ${run.gpu} with sleeping disabled. Earlier build ${runs.Earlier.revision} and fixed build ${run.revision}.`
    : `${scenarios} passed on ${run.gpu} with sleeping disabled. Verifier score ${score} (${counts.join(', ')}).`;
  const rows = run.scenes.map((r, i) => {
    const tr = document.createElement('tr');
    const pass = r.passed === r.checks;
    const share = r.p50_ms / r.limit_ms * 100;
    const timings = comparison ? compareTimes(comparison.rows[i], comparison.extent)
      : `<td>${r.p50_ms.toFixed(3)}</td><td>${r.p95_ms.toFixed(3)}</td>
      <td>${r.limit_ms.toFixed(1)}</td>
      <td class="budget"><div><i style="--value:${Math.min(100, share)}%"></i>${share.toFixed(1)}%</div></td>`;
    tr.innerHTML = `<th scope="row"><a href="${demo(r.id)}"><span>${r.id.slice(0, 2)}</span>${titles[i]}</a></th>
      <td>${count(r.dynamic)}</td>${timings}
      <td class="${pass ? 'pass' : 'fail'}">${pass ? '✓' : '×'} ${checkedScore(r)}</td>`;
    if (r.results) {
      const cell = tr.lastElementChild;
      const button = document.createElement('button');
      const skipped = skippedCount(r);
      button.textContent = cell.textContent + (skipped ? '*' : '');
      button.setAttribute('aria-haspopup', 'dialog');
      button.setAttribute('aria-label', titles[i] + ' measured checks, ' + checkedScore(r) +
        (skipped ? ', ' + skipped + ' skipped' : ''));
      button.onclick = () => showScenarioChecks(runs, run, r.id, titles[i]);
      cell.replaceChildren(button);
    }
    return tr;
  });
  $('rows').replaceChildren(...rows);
}

function compare(a, b) {
  const chart = $('plot'), input = $('scrub');
  const frames = a.samples.length - 1;
  const seat = 78;
  const { seated, stopped } = threadLanding(a, seat);
  const [height, turns] = a.samples.at(-1);
  $('thread').href = demo(a.id) + '&play=1&spin=1';
  $('thread-cutaway').href = $('thread').href + '&cutaway=1';
  function eventTime(index, event) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = (index / a.hz).toFixed(2) + ' s';
    button.setAttribute('aria-label', button.textContent + ' · Inspect turns ' + event);
    button.onclick = () => {
      $('quantity').querySelector('[value="turns"]').checked = true;
      input.value = index;
      draw();
      input.focus({ preventScroll: true });
      input.closest('figure').scrollIntoView({ block: 'nearest' });
    };
    return button;
  }
  const story = $('descent');
  story.replaceChildren();
  if (seated !== null) {
    story.append('The nut reached the seat at ', eventTime(seated, 'at seating'));
    if (stopped !== null && stopped > seated) {
      story.append(' and stopped turning at ', eventTime(stopped, 'when rotation stopped'));
    }
    story.append('. ');
  }
  story.append(`After ${turns.toFixed(2)} turns it finished at ${height.toFixed(2)} mm, down from ${b.samples.at(-1)[0].toFixed(2)} mm on the earlier build.`);
  input.max = frames;
  input.value = frames;
  const speeds = [...a.speed, ...b.speed].flat();
  const speedMin = Math.floor(Math.min(0, ...speeds));
  const speedMax = Math.max(1, Math.ceil(Math.max(...speeds)));
  const modes = {
    height: { min: 70, max: 200, ticks: [200, 160, 120, seat], unit: ' mm', label: 'Nut height in millimeters on both builds' },
    turns: { min: 0, max: 8, ticks: [8, 6, 4, 2, 0], unit: ' turns', label: 'Cumulative nut turns on both builds' },
    speed: { min: speedMin, max: speedMax, unit: ' turns/s',
      ticks: Array.from({ length: speedMax - speedMin + 1 }, (_, i) => speedMax - i) },
  };

  // A native range supplies touch and keyboard interaction. Align the
  // thumb centres with the SVG data rectangle, even at phone widths.
  function draw() {
    const mode = $('quantity').querySelector(':checked').value;
    const { min, max, unit, ticks: levels, label } = modes[mode];
    const speed = mode === 'speed';
    $('speed-info').hidden = !speed;
    const axis = mode === 'turns' ? 1 : 0;
    const run = $('speed-run').value;
    const samples = speed ? (run === 'fixed' ? a : b).speed : a.samples.map((p, i) => [p[axis], b.samples[i][axis]]);
    chart.setAttribute('aria-label', label || `Pose and stored rates in turns per second on the ${run} build`);
    const w = chart.clientWidth, h = chart.clientHeight;
    const x = i => 34 + (w - 49) * i / frames;
    const y = z => 11 + (h - 40) * (max - z) / (max - min);
    const path = column => samples.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(2)} ${y(p[column]).toFixed(2)}`).join('');
    const grid = levels.map(z =>
      `<text x="25" y="${y(z) + 4}" text-anchor="end">${z}</text>
       <path class="grid" d="M34 ${y(z)}H${x(frames)}"/>`);
    const ticks = [0, 1, 2, 3, frames / a.hz].map(t =>
      `<text x="${x(t * a.hz)}" y="${h - 4}" text-anchor="middle">${t}s</text>`);
    chart.innerHTML = grid.join('') + ticks.join('') +
      `<path class="before" d="${path(1)}"/><path class="after" d="${path(0)}"/>
       <line id="marker" y1="4" y2="${h - 25}"/><circle id="dot-a" r="4.5"/><circle id="dot-b" r="4.5"/>`;
    function inspect() {
      const i = Number(input.value), time = (i / a.hz).toFixed(2);
      const [za, zb] = samples[i];
      for (const name of ['x1', 'x2']) $('marker').setAttribute(name, x(i));
      for (const [name, z] of [['dot-a', za], ['dot-b', zb]]) {
        $(name).setAttribute('cx', x(i));
        $(name).setAttribute('cy', y(z));
      }
      $('time').textContent = time + ' s';
      $('current').textContent = (speed ? 'Pose  ' : 'Fixed  ') + za.toFixed(2) + unit;
      $('release').textContent = (speed ? 'Stored  ' : 'Earlier  ') + zb.toFixed(2) + unit;
      input.setAttribute('aria-valuetext', time + ' seconds. ' + $('current').textContent + '. ' + $('release').textContent);
    }
    input.oninput = inspect;
    input.onpointermove = e => {
      if (e.pointerType !== 'mouse' || e.buttons) return;
      const local = e.clientX - chart.getBoundingClientRect().left;
      input.value = Math.round((local - 34) * frames / (w - 49));
      inspect();
    };
    inspect();
  }
  $('quantity').onchange = draw;
  $('speed-run').onchange = draw;
  new ResizeObserver(draw).observe(chart);
  draw();
}

// A top view makes the handedness visible even between complete turns.
// Advance to recorded frames only. Replay at one quarter of the measured rate.
function showOpposed({ bodies, revision, hz }) {
  const nuts = [
    ['nut_right', 'Right-hand', '16 mm pitch'],
    ['nut_left', 'Left-hand', '20 mm pitch'],
    ['nut_held', 'High friction', '16 mm pitch'],
  ];
  const rows = nuts.map(([id, name, pitch]) => {
    const { samples } = bodies.find(b => b.name === id);
    const tile = document.createElement('div');
    tile.className = 'nut ' + id;
    tile.innerHTML = `<svg viewBox="-25 -25 50 50" aria-hidden="true">
      <path fill="currentColor" fill-rule="evenodd"
            d="M24 0 12 20.78H-12L-24 0 -12 -20.78H12Z M11 0a11 11 0 1 0-22 0a11 11 0 1 0 22 0Z"/>
      <path d="M11 0H24" stroke="#101927" stroke-width="6"/>
      <path d="M11 0H24" stroke="white" stroke-width="3"/>
    </svg>
    <strong>${name}</strong><span>${pitch}</span><span class="height"></span><span class="turns"></span>`;
    $('nut-readings').append(tile);
    return { name, samples, dial: tile.querySelector('svg'), height: tile.querySelector('.height'),
      turns: tile.querySelector('.turns') };
  });
  const seek = $('nut-seek'), play = $('nut-play');
  const last = rows[0].samples.length - 1;
  $('nut-build').textContent = revision;
  $('nut-summary').textContent = 'The yellow nut ' + nutDescent(rows[1].samples, hz, 78) +
    '. The red nut ' + nutDescent(rows[0].samples, hz, 78) +
    '. The high-friction blue nut finished at ' + rows[2].samples.at(-1)[0].toFixed(2) + ' mm.';
  function draw(i) {
    seek.value = i;
    const time = (i / hz).toFixed(2) + ' s';
    $('nut-time').value = time;
    const text = [time];
    for (const row of rows) {
      const [z, turns] = row.samples[i];
      row.dial.style.transform = 'rotate(' + 360 * turns + 'deg)';
      row.height.textContent = z.toFixed(3) + ' mm';
      const direction = turns === 0 ? '' : turns > 0 ? ' CW' : ' CCW';
      const digits = turns && Math.abs(turns) < 0.01 ? 4 : 2;
      row.turns.textContent = Math.abs(turns).toFixed(digits) + ' turns' + direction;
      text.push(row.name + ' ' + row.height.textContent + ', ' + row.turns.textContent);
    }
    seek.setAttribute('aria-valuetext', text.join('. '));
  }
  replay({ seek, play, last, hz, speed: 0.25, draw });
  $('nut-motion').hidden = false;
}

function showLoads({ runs, limit_rad_s, hz, baseline, candidate }) {
  const all = runs.flatMap(r => r.cases);
  const passed = key => all.filter(c => loadedThreadPass(c[key], limit_rad_s)).length;
  $('load-summary').textContent = `${candidate} passed ${passed('candidate')} of ${all.length} trials. ${baseline} passed ${passed('baseline')}. A pass requires a climb to 118 mm or higher, a seat error of at most 0.15 mm and spin of at most ${limit_rad_s} rad/s at both stops and after unloading.`;
  const place = $('load-place'), interval = $('load-window');
  function draw() {
    const cases = runs.filter(r => place.value === 'all' || r.offset_m === Number(place.value)).flatMap(r => r.cases);
    const build = (key, revision) => {
      const rates = cases.map(c => interval.value === 'both' ?
        Math.max(c[key].first_rad_s, c[key].second_rad_s) : c[key][interval.value]);
      const pass = rates.filter(w => w <= limit_rad_s).length;
      const result = document.createElement('div');
      result.className = key;
      const label = document.createElement('span');
      label.textContent = revision;
      const bar = document.createElement('div');
      bar.style.setProperty('--value', (100 * pass / cases.length) + '%');
      const score = document.createElement('strong');
      score.textContent = pass + '/' + cases.length;
      const peak = document.createElement('span');
      peak.textContent = 'Peak ' + Number(Math.max(...rates).toPrecision(4)) + ' rad/s';
      result.append(label, bar, score, peak);
      return result;
    };
    $('load-results').replaceChildren(build('baseline', baseline), build('candidate', candidate));
    const height = Math.min(...cases.map(c => c.candidate.peak_mm));
    $('load-range').textContent = 'The counts show how many nuts stayed at or below ' + limit_rad_s +
      ' rad/s at every ' + hz + ' Hz sample in the selected interval. On ' + candidate +
      ' every nut still rose past ' + Math.floor(height) + ' mm when the torque reversed.';
  }
  place.onchange = interval.onchange = draw;
  draw();
  $('thread-loads').hidden = $('load-comparison').hidden = false;
}

function showTorque({ samples, pulses, hz, substep_s, revision }) {
  const chart = $('torque-plot'), seek = $('torque-seek');
  const last = samples.length - 1;
  const height = samples.map(([z]) => z);
  const load = samples.map((_, i) => appliedTorqueZ(pulses, i / hz, substep_s));
  const reverse = load.findIndex((z, i) => z < 0 && load[i - 1] > 0);
  const peak = height.indexOf(Math.max(...height));
  const change = pulses.find(p => p.torque[2] < 0 && p.t0 <= reverse / hz && p.t1 >= reverse / hz);
  const stops = [['reverse', reverse], ['peak', peak], ['end', last]];
  seek.max = last;
  seek.value = peak;
  $('torque-note').textContent = `Clockwise torque resumes at ${change.t0} s. On ${revision}, the nut kept climbing for another ` +
    `${(peak / hz - change.t0).toFixed(3)} s, reached ${height[peak].toFixed(2)} mm and returned to ${height[last].toFixed(2)} mm.`;
  $('torque-trace').hidden = false;

  function draw() {
    const width = chart.clientWidth;
    const x = i => 34 + (width - 49) * i / last;
    const lo = Math.floor(Math.min(...height) / 10) * 10, hi = Math.ceil(height[peak] / 10) * 10;
    const range = Math.max(...load.map(Math.abs));
    const y = z => 9 + (hi - z) * 76 / (hi - lo);
    const torqueY = z => 123 - 19 * z / range;
    const grid = (label, y) => `<text x="27" y="${y + 4}" text-anchor="end">${label}</text>
      <path class="grid" d="M34 ${y}H${x(last)}"/>`;
    const ticks = Array.from({ length: last / hz + 1 }, (_, t) =>
      `<text x="${x(t * hz)}" y="166" text-anchor="middle">${t}s</text>`);
    const line = height.map((z, i) => x(i).toFixed(2) + ',' + y(z).toFixed(2)).join(' ');
    let pulse = 'M34 ' + torqueY(load[0]);
    for (let i = 1; i <= last; i++) {
      if (load[i - 1] !== load[i]) pulse += ' H' + x(i) + ' V' + torqueY(load[i]);
    }
    chart.innerHTML = grid(hi, y(hi)) + grid(lo, y(lo)) + grid('+' + range, torqueY(range)) +
      grid('−' + range, torqueY(-range)) + ticks.join('') +
      `<path class="after" d="M${line}"/><path class="pulse" d="${pulse} H${x(last)}"/>
       <line id="torque-marker" y1="4" y2="148"/>
       <circle id="height-dot" r="4" fill="var(--accent)"/><circle id="load-dot" r="4" fill="var(--prior)"/>`;
    function inspect(index) {
      seek.value = index;
      const i = seek.valueAsNumber, [z, rate] = samples[i];
      const time = (i / hz).toFixed(3) + ' s';
      const spin = (rate > 0 ? '↺ ' : rate < 0 ? '↻ ' : '') + Math.abs(rate).toFixed(2) + ' turns/s';
      $('torque-time').textContent = time;
      $('torque-height').textContent = z.toFixed(2) + ' mm';
      $('torque-load').textContent = torqueLabel(load[i]);
      $('torque-spin').textContent = spin;
      seek.setAttribute('aria-valuetext', `${time}, ${z.toFixed(2)} mm, ${load[i]} newton meters, ${rate.toFixed(2)} turns per second`);
      for (const a of ['x1', 'x2']) $('torque-marker').setAttribute(a, x(i));
      for (const id of ['height-dot', 'load-dot']) $(id).setAttribute('cx', x(i));
      $('height-dot').setAttribute('cy', y(z));
      $('load-dot').setAttribute('cy', torqueY(load[i]));
      for (const [id, j] of stops) $('torque-' + id).setAttribute('aria-pressed', i === j);
    }
    seek.oninput = () => inspect(seek.valueAsNumber);
    seek.onpointermove = e => {
      if (e.pointerType === 'mouse' && !e.buttons) {
        inspect(Math.round((e.clientX - chart.getBoundingClientRect().left - 34) * last / (width - 49)));
      }
    };
    for (const [id, i] of stops) $('torque-' + id).onclick = () => inspect(i);
    inspect(seek.valueAsNumber);
  }
  new ResizeObserver(draw).observe(chart);
  draw();
}

function showImpact(report) {
  const scene = report.scenes.find(s => s.impact);
  if (!scene) return;
  const { grid, samples, threshold_mm: threshold, spacing_mm: [dx, dz], origin_mm: [x0, z0] } = scene.impact;
  const final = samples.at(-1);
  const [nx, ny, nz] = grid;
  const map = $('impact-map'), seek = $('impact-seek'), play = $('impact-play');
  const cells = samples.flatMap(frame => frame.cells);
  const peak = Math.max(1, ...cells.map(c => c[1]));
  const columns = Math.min(nx, Math.max(20, ...cells.map(c => Math.floor(c[0] / nz) + 4)));
  const height = z0 + nz * dz;
  const right = Math.max(x0 + columns * dx, ...samples.map(f => f.center_mm[0] + dx));
  const top = Math.max(height, ...samples.map(f => f.center_mm[1] + dz));
  const base = Math.min(z0 - dz, ...samples.map(f => f.center_mm[1] - dz));
  map.setAttribute('viewBox', `0 ${base} ${right} ${top - base}`);
  const add = (name, attrs) => {
    const el = document.createElementNS(map.namespaceURI, name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    map.append(el);
    return el;
  };
  // Use the same scale and color range across all frames. The projected
  // cell index is x * nz + z and each row extends ny bricks into the page.
  const color = n => n ? `hsl(${205 - 45 * n / peak} 73% ${42 + 32 * n / peak}%)` : '#263343';
  const tiles = Array.from({ length: columns * nz }, (_, i) => add('rect', {
    x: x0 + (Math.floor(i / nz) - 0.45) * dx, y: top + base - z0 - (i % nz + 0.44) * dz,
    width: 0.9 * dx, height: 0.88 * dz, rx: 7, fill: color(0),
  }));
  const trail = add('polyline', { fill: 'none', stroke: 'var(--prior)', 'stroke-width': 10, 'stroke-linejoin': 'round' });
  const dot = add('circle', { r: 42, fill: 'var(--prior)', stroke: '#301e0e', 'stroke-width': 10 });
  const ramp = document.createElement('i');
  ramp.style.background = `linear-gradient(to right, ${color(1)}, ${color(peak)})`;
  $('impact-scale').append(' 1', ramp, String(peak));
  $('impact-source').textContent = `${count(nx * ny * nz)} bricks · ${report.revision}`;
  $('impact-link').href = demo(scene.id) + '&play=1';
  $('impact-distance').textContent = `at least ${threshold} mm from their starting positions`;
  $('impact-verifier').textContent = `At ${final.time_s} s the verifier counted ${count(final.total)} bodies. ` +
    `${count(final.moved)} were bricks${final.total > final.moved ? ' and one was the wrecker' : ''}.`;
  $('impact-caption').textContent = `Side view of the first ${columns} of ${nx} columns, sampled every ` +
    `${Math.round(1000 * (samples[1].time_s - samples[0].time_s))} ms. Each cell represents ${ny} bricks lined up behind one another. ` +
    'Color shows how many meet the distance threshold at the selected time. A brick that moves back no longer counts. ' +
    'Replay runs at half speed.';
  seek.max = samples.length - 1;
  function draw(i) {
    const sample = samples[i], time = sample.time_s.toFixed(2) + ' s';
    const points = samples.slice(0, i + 1).map(({ center_mm: [x, z] }) => [x, top + base - z]);
    trail.setAttribute('points', points.join(' '));
    dot.setAttribute('cx', points.at(-1)[0]);
    dot.setAttribute('cy', points.at(-1)[1]);
    for (const tile of tiles) tile.setAttribute('fill', color(0));
    for (const [j, n] of sample.cells) tiles[j].setAttribute('fill', color(n));
    $('impact-count').textContent = count(sample.moved);
    $('impact-time').value = time;
    seek.value = i;
    const label = `${time}, ${count(sample.moved)} bricks displaced at least ${threshold} mm`;
    seek.setAttribute('aria-valuetext', label);
    map.setAttribute('aria-label', label);
  }
  let timer;
  function pause() {
    clearInterval(timer);
    timer = null;
    play.textContent = seek.value === seek.max ? 'Replay' : 'Play';
  }
  play.onclick = () => {
    if (timer) return pause();
    if (seek.value === seek.max) draw(0);
    play.textContent = 'Pause';
    timer = setInterval(() => {
      if (seek.value !== seek.max) draw(seek.valueAsNumber + 1);
      if (seek.value === seek.max) pause();
    }, 2000 * (samples[1].time_s - samples[0].time_s));
  };
  seek.oninput = () => { pause(); draw(seek.valueAsNumber); };
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  draw(samples.length - 1);
  $('impact').hidden = false;
}

function showProfile(report) {
  const menu = $('profile-scene');
  report.scenes.forEach((s, i) => menu.add(new Option(s.id.slice(0, 2) + ' · ' + titles[i], s.id)));
  $('baseline').textContent = report.baseline + ' (ms)';
  $('candidate').textContent = report.candidate + ' (ms)';
  const ms = value => value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  function update() {
    const scenes = report.scenes.filter(r => !menu.value || r.id === menu.value);
    const steps = scenes.reduce((n, r) => n + r.steps, 0);
    $('profile-info').textContent = report.device + ' · ' + report.date + ' · ' + count(steps) + ' steps · ' +
      report.baseline + ' baseline compared with ' + report.candidate + '. Sleeping off.';
    const stage = key => [0, 1].map(i => scenes.reduce((n, r) => n + r.ms[key][i], 0));
    const solver = stage('solver'), graph = stage('graph'), recovery = stage('recovery');
    const total = solver.map((n, i) => n + graph[i] + recovery[i]);
    const max = Math.max(...total);
    function row(label, times) {
      const tr = document.createElement('tr');
      const th = document.createElement('th');
      th.scope = 'row';
      th.textContent = label;
      tr.append(th);
      times.forEach((value, i) => {
        const cell = tr.insertCell();
        cell.textContent = ms(value);
        cell.dataset.label = $(i ? 'candidate' : 'baseline').textContent;
      });
      const ratio = tr.insertCell();
      ratio.dataset.label = 'Time change';
      const change = 100 * (times[1] / times[0] - 1);
      ratio.textContent = (change > 0 ? '+' : '') + change.toFixed(1) + '%';
      ratio.className = times[0] >= times[1] ? 'pass' : 'fail';
      const plot = tr.insertCell();
      plot.className = 'profile-plot';
      for (const t of times) {
        const bar = document.createElement('i');
        bar.style.width = 100 * t / max + '%';
        plot.append(bar);
      }
      return tr;
    }
    $('profile-rows').replaceChildren(
      row('Solve and cache writeback', solver),
      row('Contact graph and coloring', graph),
      row('Islands and velocity recovery', recovery),
      row('All three stages', total)
    );
  }

  const requested = new URLSearchParams(location.search).get('profile');
  if (report.scenes.some(scene => scene.id === requested)) menu.value = requested;
  menu.onchange = () => {
    const url = new URL(location.href);
    if (menu.value) url.searchParams.set('profile', menu.value);
    else url.searchParams.delete('profile');
    url.hash = 'profile';
    history.replaceState(null, '', url);
    update();
  };
  update();
  $('profile').hidden = false;
  if (location.hash === '#profile') $('profile').scrollIntoView();
}

function showOffsets(report) {
  const select = $('offset-height');
  for (const { offset_m } of report.runs) select.add(new Option(count(offset_m) + ' m', offset_m));
  const params = new URLSearchParams(location.search);
  const requested = params.get('offset');
  select.value = report.runs.some(r => String(r.offset_m) === requested) ? requested : report.runs.at(-1).offset_m;
  const rows = ['candidate', 'baseline'].map((key, i) => {
    const details = document.createElement('details');
    details.className = 'check-group';
    const title = document.createElement('summary');
    const list = document.createElement('ul');
    details.append(title, list);
    $('offset-runs').append(details);
    return run => {
      const { height_mm, results, dtype } = run[key];
      const name = document.createElement('span');
      name.textContent = (i ? 'Earlier' : 'Fixed') + ' · ' + report[key] + ' · ' + dtype;
      const height = document.createElement('strong');
      height.textContent = height_mm.toFixed(3) + ' mm';
      name.append(height);
      title.replaceChildren(name);
      addScore(title, results.filter(([ok]) => ok).length, results.length);
      const checks = results.map(([ok, text]) => {
        // The status is the verifier's. Show the measured window locally
        // because its two absolute positions can round to the same text.
        const label = text.split(': |')[0];
        if (label.startsWith('nut seats on bolt head') && label !== text) {
          text = label + ' · mean ' + run[key].seat_mean_mm.toFixed(3) + ' mm from 3.2 to 3.5 s';
        }
        return [ok, text];
      });
      list.replaceChildren(...checkList(checks));
    };
  });
  function draw() {
    const run = report.runs.find(r => r.offset_m === Number(select.value));
    $('offset-demo').href = $('thread').href + '&offset=' + run.offset_m;
    for (const update of rows) update(run);
  }
  select.onchange = () => {
    draw();
    const url = new URL(location.href);
    url.searchParams.set('offset', select.value);
    url.hash = 'offsets';
    history.replaceState(null, '', url);
  };
  draw();
  $('offset-note').textContent = 'Final nut height after subtracting the offset. The seat is at 78 mm. ' +
    'Expand either build for all eight checks. ' + report.gpu + ' · sleeping off.';
  $('offsets').hidden = $('offset-test').hidden = false;
}

function showRates({ revision, gpu, rates }) {
  const rows = $('rate-rows');
  for (const rate of rates) {
    const row = rows.insertRow();
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = rate.hz + ' Hz';
    row.append(th);
    for (const value of [rate.substeps, rate.output_hz + ' Hz',
      (rate.peak_m * 1000).toFixed(3) + ' mm', (rate.final_m * 1000).toFixed(3) + ' mm',
      rate.speed_m_s.toFixed(4) + ' m/s']) {
      row.insertCell().textContent = value;
    }
  }
  const passed = rates.filter(r => r.pass).length;
  $('rate-build').textContent = `${passed}/${rates.length} rates passed · ${gpu} · ${revision} · sleeping off.`;
}

function showMeshSpeed(report, prior) {
  const scenes = report.groups.meshes?.filter(s => s.settling?.linear_speed);
  if (!scenes?.length) return;
  const menu = $('mesh-case'), range = $('peak-sample'), bars = $('peak-bars');
  const requested = new URLSearchParams(location.search).get('mesh');
  const largest = scenes.reduce((a, b) => a.settling.rigid >= b.settling.rigid ? a : b);
  for (const s of scenes) menu.add(new Option(s.name.replaceAll('_', ' ').replace(/^mesh /, 'Mesh '), s.name));
  menu.value = scenes.find(s => s.name === requested)?.name ?? largest.name;
  const time = t => t.toFixed(2) + ' s';
  function draw() {
    const scene = scenes[menu.selectedIndex];
    const record = scene.settling;
    const { peaks, limit_m_s: limit } = record.linear_speed;
    const previous = previousPeaks(report, scene, prior);
    const maximum = Math.max(limit, ...peaks.map(s => s.max_m_s), ...(previous ?? []).map(s => s.max_m_s));
    $('peak-about').textContent = count(record.rigid) + ' tracked bodies · ' + report.gpu + ' · sleeping off';
    const old = previous && prior.scenes.find(s => s.name === scene.name);
    const score = s => s.checks.filter(([ok]) => ok).length + '/' + s.checks.length + ' checks passed';
    const step = s => s.p50_ms.toFixed(3) + ' ms per step (' + score(s) + ')';
    $('mesh-steps').textContent = old?.p50_ms && old.checks
      ? `Median GPU time was ${step(old)} on ${prior.revision} and ${step(scene)} on ${report.revision}. One run per build.`
      : 'Median GPU time was ' + step(scene) + '.';
    $('peak-threshold').textContent = 'Final limit ' + limit + ' m/s';
    $('peak-previous').hidden = $('peak-source').hidden = !previous;
    if (previous) $('previous-build').textContent = 'Earlier · ' + prior.revision;
    $('peak-build').textContent = 'Current · ' + report.revision;
    const pct = speed => (maximum ? 94 * speed / maximum : 0) + '%';
    $('peak-start').textContent = time(record.start_s);
    $('peak-end').textContent = time(record.end_s);
    $('peak-case-link').href = '?case=' + encodeURIComponent(menu.value) + '#checks';
    $('peak-limit').style.bottom = pct(limit);
    bars.replaceChildren(...peaks.map((sample, i) => {
      const bin = document.createElement('div');
      for (const value of previous ? [previous[i], sample] : [sample]) {
        const bar = document.createElement('i');
        bar.style.height = pct(value.max_m_s);
        bin.append(bar);
      }
      return bin;
    }));
    function read(prefix, { max_m_s: speed, above, fastest }) {
      const peak = speed > 0 && speed < 0.000001 ? '<0.000001' : speed.toFixed(6);
      const value = peak + ' m/s';
      const over = count(above) + ' above the limit';
      const body = fastest ? 'Fastest · ' + fastest : 'Zero linear speed';
      $(prefix + '-value').textContent = value;
      $(prefix + '-count').textContent = over;
      $(prefix + '-body').textContent = body;
      return [$(prefix + '-build').textContent, value, over, body].join(', ');
    }
    function inspect() {
      const i = range.valueAsNumber;
      for (const bin of bars.children) bin.classList.remove('selected');
      bars.children[i].classList.add('selected');
      const stamp = time(peaks[i].time_s) + (i === peaks.length - 1 ? ' · final sample' : '');
      $('peak-time').textContent = stamp;
      const spoken = [stamp];
      if (previous) spoken.push(read('previous', previous[i]));
      spoken.push(read('peak', peaks[i]));
      range.setAttribute('aria-valuetext', spoken.join('. '));
    }
    range.max = peaks.length - 1;
    range.value = range.max;
    range.oninput = inspect;
    // Native ranges put the end values on the edges. Align pointer
    // selection with the actual bar widths, including three-frame runs.
    function pick(e) {
      const rect = bars.getBoundingClientRect();
      range.value = Math.floor((e.clientX - rect.left) * peaks.length / rect.width);
      inspect();
    }
    range.onpointerdown = e => {
      if (e.button !== 0) return;
      e.preventDefault();
      range.focus({ preventScroll: true });
      range.setPointerCapture(e.pointerId);
      pick(e);
    };
    range.onpointermove = e => { if (range.hasPointerCapture(e.pointerId)) pick(e); };
    inspect();
  }
  menu.onchange = () => {
    draw();
    const url = new URL(location.href);
    url.searchParams.set('mesh', menu.value);
    url.hash = 'mesh-speed';
    history.replaceState(null, '', url);
  };
  draw();
  $('mesh-speed').hidden = false;
  if (location.hash === '#mesh-speed') $('mesh-speed').scrollIntoView();
}

function showSettling(suite, examples, prior, endurance) {
  const rows = $('settling-rows');
  const mm = value => value == null ? '–' : value > 0 && value < 0.001 ? '<0.001' : value.toFixed(3);
  function add(id, title, record, source, earlier) {
    if (!record) return;
    const row = rows.insertRow();
    const name = document.createElement('th');
    name.scope = 'row';
    const link = document.createElement('a');
    link.href = demo(id);
    link.textContent = title;
    name.append(link);
    row.append(name);
    const slow = r => count(r.quiet) + ' / ' + count(r.rigid);
    const values = r => [r.travel_bound_mm.p50, r.travel_bound_mm.p99, r.travel_bound_mm.max].map(mm);
    for (const value of [slow(record), record.frames, ...values(record)]) row.insertCell().textContent = value;
    const old = previousSettling(source, record, earlier);
    if (!old) return;
    $('settling-key').hidden = false;
    const secondary = ['Earlier · ' + earlier.revision, slow(old), null, ...values(old)];
    secondary.forEach((value, i) => {
      if (value == null) return;
      const line = document.createElement('div');
      line.className = 'earlier-run';
      line.textContent = value;
      row.cells[i].append(line);
    });
  }
  const menu = $('settling-run');
  function draw() {
    rows.replaceChildren();
    const extended = menu.value === '15';
    $('settling-key').hidden = true;
    $('endurance').hidden = !extended;
    if (extended) {
      const { scenarios, counts } = stats(endurance);
      $('endurance-score').textContent = `${scenarios} · ${counts.join(' · ')}`;
      $('settling-build').textContent = `Measured on ${endurance.revision}, ${endurance.gpu}, with sleeping off.`;
      for (const scene of endurance.scenes) {
        const title = titles[suite.scenes.findIndex(s => s.id === scene.id)] ?? scene.id;
        add(scene.id, title, scene.settling, endurance);
        const button = document.createElement('button');
        button.textContent = 'View checks';
        button.className = scene.passed === scene.checks ? 'pass' : 'fail';
        button.setAttribute('aria-haspopup', 'dialog');
        button.setAttribute('aria-label', title + ' checks at 15 seconds');
        button.onclick = () => showScenarioChecks({ Extended: endurance }, endurance, scene.id, title + ' · 15 s');
        rows.lastElementChild.cells[0].append(button);
      }
      return;
    }
    suite.scenes.forEach((s, i) => add(s.id, titles[i], s.settling, suite, prior?.gyroids));
    for (const s of examples.groups.meshes ?? []) {
      const title = s.name.replaceAll('_', ' ').replace(/^mesh /, 'Mesh ');
      add(s.name, title, s.settling, examples, prior?.meshes);
    }
    $('settling-build').textContent = !examples.groups.meshes || suite.revision === examples.revision
      ? 'Measured on ' + suite.revision + '.'
      : 'Gyroids on ' + suite.revision + ', meshes on ' + examples.revision + '.';
  }
  if (endurance) {
    $('settling-selector').hidden = false;
    if (new URLSearchParams(location.search).get('settling') === '15') menu.value = '15';
    menu.onchange = () => {
      draw();
      const url = new URL(location.href);
      if (menu.value === '15') url.searchParams.set('settling', '15');
      else url.searchParams.delete('settling');
      url.hash = 'settling';
      history.replaceState(null, '', url);
    };
  }
  draw();
  if (!rows.children.length) return;
  $('settling').hidden = false;
  if (location.hash === '#settling') $('settling').scrollIntoView();
}

function showChecks(report, suite) {
  const featured = [...(report.groups.examples ?? []), ...(report.groups.meshes ?? [])];
  for (const link of document.querySelectorAll('.examples a[data-reading]')) {
    const name = new URL(link.href).searchParams.get('case');
    const scene = featured.find(s => s.name === name);
    const text = scene && exampleReading(scene.checks, link.dataset.reading);
    if (text) link.before(text + ' ');
  }
  const titles = {
    examples: 'Analytic examples', meshes: 'Baked mesh examples',
  };
  const grid = report.groups.meshes ? 'Grid scenes used the mesh checker.' : 'This run excludes the baked mesh examples.';
  $('checks-info').textContent = `${report.gpu} · ${report.revision} · ${report.date} · Sleeping off. ${grid}`;
  const groups = [];
  let totalCases = 0, passedCases = 0, totalChecks = 0, passedChecks = 0;
  const normalize = s => s.toLowerCase().replaceAll(/[^a-z0-9]/g, '');
  for (const [id, scenes] of Object.entries(report.groups)) {
    const group = document.createElement('details');
    group.className = 'check-group';
    const summary = document.createElement('summary');
    summary.textContent = titles[id];
    group.append(summary);
    const items = [];
    let passed = 0;
    for (const scene of scenes) {
      const item = document.createElement('details');
      const label = document.createElement('summary');
      const title = document.createElement('span');
      title.textContent = scene.name.replaceAll('__', ' · ').replaceAll('_', ' ');
      const time = document.createElement('span');
      time.textContent = scene.p50_ms.toFixed(3) + ' ms';
      label.append(title, time);
      const score = scene.checks.filter(([ok]) => ok).length;
      const failed = score !== scene.checks.length;
      if (!failed) passed++;
      totalChecks += scene.checks.length;
      passedChecks += score;
      addScore(label, score, scene.checks.length);
      item.append(label);
      const list = document.createElement('ul');
      list.append(...checkList(scene.checks));
      item.append(list);
      if (scene.measurements) {
        const block = document.createElement('div');
        block.className = 'measurements';
        const header = document.createElement('strong');
        header.textContent = 'Additional measurements';
        block.append(header);
        for (const line of scene.measurements) {
          const p = document.createElement('p');
          p.textContent = line;
          block.append(p);
        }
        item.append(block);
      }
      if (id === 'examples' || id === 'meshes') {
        const link = document.createElement('a');
        link.href = demo(scene.name);
        link.textContent = 'Open example ↗';
        item.append(link);
        if (scene.settling?.linear_speed) {
          const peak = document.createElement('a');
          peak.href = '?mesh=' + encodeURIComponent(scene.name) + '#mesh-speed';
          peak.textContent = 'Inspect peak speeds';
          item.append(peak);
        }
      }
      group.append(item);
      items.push({ item, key: normalize(scene.name), failed });
    }
    addScore(summary, passed, scenes.length);
    totalCases += scenes.length;
    passedCases += passed;
    $('check-groups').append(group);
    groups.push({ group, items });
  }
  const cases = `${passedCases}/${totalCases} cases`;
  const checks = `${passedChecks}/${totalChecks} checks passed`;
  $('review-count').textContent = cases + ' passed · ' + checks;
  const summary = $('review-summary');
  summary.classList.toggle('fail', passedCases !== totalCases);
  const detail = document.createElement('span');
  detail.textContent = checks + (report.revision === suite?.revision ? '' : ' · ' + report.revision);
  summary.title = 'Examples · ' + report.revision + ' · ' + report.date;
  summary.replaceChildren((passedCases === totalCases ? '✓ ' : '') + cases + ' ', detail);
  const field = $('filter');
  const failures = $('failed-only');
  const params = new URLSearchParams(location.search);
  const selected = params.get('case');
  field.value = selected ?? '';
  failures.checked = params.get('failed') === '1';
  function filter() {
    const query = normalize(field.value);
    const active = query || failures.checked;
    let count = 0;
    for (const { group, items } of groups) {
      const start = count;
      for (const { item, key, failed } of items) {
        item.hidden = !key.includes(query) || (failures.checked && !failed);
        if (!item.hidden) count++;
      }
      group.hidden = count === start;
      group.open = Boolean(active) && !group.hidden;
    }
    $('matches').textContent = failures.checked && passedCases === totalCases
      ? 'No failed cases. All ' + totalCases + ' cases passed.'
      : active ? count + (count === 1 ? ' matching case' : ' matching cases') : '';
  }
  function changeFilter() {
    filter();
    const url = new URL(location.href);
    if (field.value) url.searchParams.set('case', field.value);
    else url.searchParams.delete('case');
    if (failures.checked) url.searchParams.set('failed', '1');
    else url.searchParams.delete('failed');
    url.hash = 'checks';
    history.replaceState(null, '', url);
  }
  field.oninput = failures.onchange = changeFilter;
  filter();
  if (selected) {
    const item = groups.flatMap(g => g.items).find(i => i.key === normalize(selected));
    if (item) item.item.open = true;
  }
  $('checks').hidden = false;
  if (location.hash === '#checks') $('checks').scrollIntoView();
}

function addScore(label, n, total) {
  const score = document.createElement('span');
  score.className = n === total ? 'pass' : 'fail';
  score.textContent = `${n}/${total} passed`;
  label.append(score);
}


async function load(name) {
  const response = await fetch(name + '.json');
  if (!response.ok) throw new Error('Could not load ' + name);
  return response.json();
}

const latest = load('latest');
try {
  const [fixed, release] = await Promise.all([latest, load('release')]);
  const date = new Date(fixed.date + 'T00:00:00Z').toLocaleDateString('en-US', { dateStyle: 'long', timeZone: 'UTC' });
  $('metadata').textContent = [fixed.gpu, 'Sleeping off', date, fixed.revision].join('  ·  ');
  const passed = fixed.scenes.every(s => s.checks === s.passed);
  $('summary').classList.toggle('fail', !passed);
  const { scenarios, counts } = stats(fixed);
  const checkSummary = document.createElement('span');
  checkSummary.textContent = counts.join(' · ');
  $('summary').replaceChildren((passed ? '✓ ' : '') + scenarios + ' ', checkSummary);
  const runs = { Fixed: fixed, Earlier: release };
  const menu = $('run');
  for (const [label, run] of Object.entries(runs)) menu.add(new Option(label + ' · ' + run.revision, label.toLowerCase()));
  const comparisons = { p50_ms: stepComparison(fixed, release, 'p50_ms'), p95_ms: stepComparison(fixed, release, 'p95_ms') };
  if (comparisons.p50_ms) menu.add(new Option('Compare medians', 'p50_ms'));
  if (comparisons.p95_ms) menu.add(new Option('Compare p95', 'p95_ms'));
  const requested = new URLSearchParams(location.search).get('run');
  if ([...menu.options].some(o => o.value === requested)) menu.value = requested;
  const render = () => showSuite(menu.value === 'earlier' ? release : fixed, runs, comparisons[menu.value], menu.value);
  menu.onchange = () => {
    render();
    const url = new URL(location.href);
    if (menu.value === 'fixed') url.searchParams.delete('run');
    else url.searchParams.set('run', menu.value);
    url.hash = 'suite';
    history.replaceState(null, '', url);
  };
  render();
  $('results').hidden = false;
  compare(fixed.trace, release.trace);
  showImpact(fixed);
} catch (error) {
  $('metadata').textContent = 'Could not load the benchmark report. Reload this page to try again.';
  console.error(error);
}

const opposed = load('opposed').then(showOpposed).catch(error => console.error(error));
const burr = load('burr').then(showBurr).catch(error => console.error(error));
const chain = load('chain').then(showChain).catch(error => console.error(error));
const rotation = load('rotation').then(showRotation).catch(error => console.error(error));
const offsets = load('thread-offsets').then(showOffsets).catch(error => console.error(error));

const rates = load('pile-rates').then(showRates).catch(error => {
  $('rate-build').textContent = 'Could not load the 512-body runs.';
  console.error(error);
});

const neighbors = load('thread-neighbors').then(showNeighbors).catch(error => console.error(error));
const loads = load('thread-loads').then(showLoads).catch(error => console.error(error));
const torque = load('torque').then(showTorque).catch(error => {
  $('torque-trace').hidden = true;
  console.error(error);
});

load('solver').then(showProfile).catch(error => {
  $('profile-info').textContent = 'Could not load the GPU profile. Reload this page to try again.';
  $('profile-scene').disabled = true;
  $('profile').hidden = false;
  console.error(error);
}).finally(async () => {
  await Promise.all([opposed, torque, loads, neighbors, rates, offsets, rotation, chain, burr]);
  // The profiler above these sections is hidden until its data arrives.
  if (['#suite', '#impact', '#rotation', '#measurements', '#thread-frames', '#nut-motion', '#offsets', '#torque', '#thread-loads', '#thread-neighbors', '#chain', '#burr', '#pen', '#pile-rates', '#settling', '#mesh-speed', '#checks'].includes(location.hash)) {
    $(location.hash.slice(1)).scrollIntoView();
  }
});

const endurance = load('endurance').catch(() => null);
const earlierSettling = load('settling-prior').catch(() => null);
const earlierPeaks = load('mesh-prior').catch(() => null);
load('examples').then(async report => {
  const suite = await latest.catch(() => null);
  if (suite) showSettling(suite, report, await earlierSettling, await endurance);
  showMeshSpeed(report, await earlierPeaks);
  showChecks(report, suite);
}).catch(error => {
  $('checks-info').textContent = 'Could not load the example results. Reload this page to try again.';
  $('checks').hidden = false;
  $('filter').disabled = true;
  console.error(error);
});
