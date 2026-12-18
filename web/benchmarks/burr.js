import { replay } from './replay.js';

const $ = id => document.getElementById('burr-' + id);
const mm = n => n.toFixed(2) + ' mm';

export function showBurr({ prior, latest }) {
  const seek = $('seek'), play = $('play'), chart = $('view');
  const buttons = $('groups').querySelectorAll('button');
  const lines = chart.querySelectorAll('polyline'), cursor = chart.querySelector('line');
  const last = latest.change_mm.length - 1, hz = latest.hz;
  const x = i => 600 * i / last;
  let group = 0;
  function draw(i) {
    const time = (i / hz).toFixed(3) + ' s';
    const a = mm(prior.change_mm[i][group]), b = mm(latest.change_mm[i][group]);
    $('prior').textContent = prior.revision + ' · ' + a;
    $('latest').textContent = latest.revision + ' · ' + b;
    cursor.setAttribute('x1', x(i));
    cursor.setAttribute('x2', x(i));
    $('time').value = time;
    seek.value = i;
    seek.setAttribute('aria-valuetext', time + ', earlier ' + a + ', new ' + b);
  }
  function jump(i) {
    seek.value = i;
    seek.dispatchEvent(new Event('input'));
  }
  function select(j) {
    group = j;
    buttons.forEach((b, k) => b.setAttribute('aria-pressed', k === j));
    const traces = [prior, latest].map(run => run.change_mm.map(row => row[j]));
    const peaks = traces.map(trace => Math.max(...trace));
    const top = Math.max(...peaks, 0.001);
    $('max').textContent = mm(top);
    lines.forEach((line, k) => line.setAttribute('points',
      traces[k].map((v, i) => x(i) + ',' + (122 - 118 * v / top)).join(' ')));
    $('before').onclick = () => jump(traces[0].indexOf(peaks[0]));
    $('after').onclick = () => jump(traces[1].indexOf(peaks[1]));
    $('summary').textContent = 'Peak change was ' + mm(peaks[0]) + ' on ' + prior.revision + ' and ' + mm(peaks[1]) + ' on ' + latest.revision +
      '. Each frame compares all 15 pairs with their initial spacing. The dashed line shows ' +
      prior.revision + '. Both runs use ' + hz + ' frames per second. Playback is at half speed.';
    jump(seek.valueAsNumber);
  }
  buttons.forEach((button, j) => { button.onclick = () => select(j); });
  replay({ play, seek, last, hz, speed: 0.5, draw });
  select(group);
  $('trace').hidden = false;
}
