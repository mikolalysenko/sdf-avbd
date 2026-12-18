import { assemblyPass } from './compare.js';
import { replay } from './replay.js';

const $ = id => document.getElementById('neighbor-' + id);
const mm = value => value.toFixed(2) + ' mm';

export function showNeighbors({ runs, baseline, candidate, intervals_s }) {
  const passed = key => runs.filter(r => assemblyPass(r[key], r.mode)).length;
  $('summary').textContent = `With up to 1,100 spheres on other platforms, ${candidate} passed ${passed('candidate')} of ${runs.length} trials. ${baseline} passed ${passed('baseline')}. The spheres start over 80 m away and never touch the nut or bolt.`;
  const mode = $('mode'), count = $('count');
  const seek = $('seek'), play = $('play'), chart = $('view');
  const lines = chart.querySelectorAll('polyline'), cursor = chart.querySelector('line');
  const url = new URL(location.href);
  const initial = runs.find(r => url.searchParams.get('neighbors') === r.mode + '-' + r.count) ??
    runs.find(r => r.mode === 'gravity' && r.count === 300);
  for (const n of new Set(runs.map(r => r.count))) count.add(new Option(n.toLocaleString('en-US'), n));
  mode.value = initial.mode;
  count.value = initial.count;

  let dispose;
  function select(event) {
    dispose?.();
    const row = runs.find(r => r.mode === mode.value && r.count === Number(count.value));
    const { hz, baseline: a, candidate: b } = row;
    const last = a.height_mm.length - 1;
    const x = i => 600 * i / last;
    const top = 10 * Math.ceil(Math.max(...a.height_mm, ...b.height_mm) / 10);
    const bottom = 10 * Math.floor(Math.min(...a.height_mm, ...b.height_mm) / 10);
    $('max').textContent = top + ' mm';
    $('min').textContent = bottom + ' mm';
    [a, b].forEach(({ height_mm }, k) => {
      const points = height_mm.map((z, i) => x(i) + ',' + (4 + 118 * (top - z) / (top - bottom)));
      lines[k].setAttribute('points', points.join(' '));
    });
    function draw(i) {
      const time = (i / hz).toFixed(3) + ' s', earlier = mm(a.height_mm[i]), latest = mm(b.height_mm[i]);
      $('prior').textContent = baseline + ' · ' + earlier;
      $('latest').textContent = candidate + ' · ' + latest;
      for (const attr of ['x1', 'x2']) cursor.setAttribute(attr, x(i));
      $('time').value = time;
      seek.value = i;
      seek.setAttribute('aria-valuetext', time + ', earlier ' + earlier + ', new ' + latest);
    }
    function jump(i) {
      seek.value = i;
      seek.dispatchEvent(new Event('input'));
    }
    const delta = a.height_mm.map((z, i) => Math.abs(b.height_mm[i] - z));
    const widest = delta.indexOf(Math.max(...delta));
    $('gap').onclick = () => jump(widest);
    $('gap').disabled = delta[widest] === 0;
    $('end').onclick = () => jump(last);
    const gravity = row.mode === 'gravity';
    const travel = run => gravity ? run.turns.toFixed(4) + ' turns' : 'a peak of ' + mm(run.peak_mm);
    const spin = run => run.stop_spin_rad_s < 0.001 ? 'under 0.001' : Number(run.stop_spin_rad_s.toPrecision(4));
    const windows = intervals_s[row.mode].map(([start, end]) => start + '–' + end + ' s').join(' and ');
    $('result').textContent = 'The dashed line shows ' + baseline + ' with ' + travel(a) + '. ' +
      candidate + ' recorded ' + travel(b) + '. Both runs end at ' + last / hz + ' s.';
    $('stop').textContent = 'Peak spin at the stop' + (gravity ? '' : 's') + ' (' + windows + ') was ' +
      spin(a) + ' rad/s on ' + baseline + ' and ' + spin(b) + ' rad/s on ' + candidate +
      '. Samples are recorded at ' + hz + ' Hz. The seat is at 78 mm.';
    dispose = replay({ play, seek, last, hz, speed: 1, draw });
    if (!gravity && delta[widest] > 0) jump(widest);
    if (event) {
      const link = new URL(location.href);
      link.searchParams.set('neighbors', row.mode + '-' + row.count);
      link.hash = 'thread-neighbors';
      history.replaceState(null, '', link);
    }
  }
  mode.onchange = count.onchange = select;
  select();
  document.getElementById('thread-neighbors').hidden = $('panel').hidden = false;
}
