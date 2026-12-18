import { replay } from './replay.js';

const $ = id => document.getElementById(id);

// Positions in the side view omit depth. Measure the distance between
// consecutive centres in the original three dimensions.
export function linkSpacing(frame) {
  let longest = 0;
  for (let j = 3; j < frame.length; j += 3) {
    const d = Math.hypot(frame[j] - frame[j-3], frame[j+1] - frame[j-2], frame[j+2] - frame[j-1]);
    longest = Math.max(longest, d);
  }
  return longest;
}

export function showChain({ samples, revision, hz, minimum_mm, checked_s }) {
  const seek = $('chain-seek'), play = $('chain-play'), last = samples.length - 1;
  const n = samples[0].length / 3;
  const low = samples.reduce((best, row, i) => row.at(-1) < samples[best].at(-1) ? i : best, 0);
  const minZ = samples[low].at(-1);
  const chart = $('chain-view');
  const dots = Array.from({ length: n }, (_, i) => {
    const dot = document.createElementNS(chart.namespaceURI, 'circle');
    dot.setAttribute('r', i === n - 1 ? 27 : 15);
    dot.setAttribute('fill', i === n - 1 ? 'var(--prior)' : i ? 'var(--accent)' : 'var(--ink)');
    chart.append(dot);
    return dot;
  });
  $('chain-floor').setAttribute('y1', -minimum_mm);
  $('chain-floor').setAttribute('y2', -minimum_mm);
  $('chain-path').setAttribute('points', samples.map(row => row.at(-3) + ',' + -row.at(-1)).join(' '));
  $('chain-source').textContent = revision + ' · ' + hz + ' Hz · ¼ speed';
  $('chain-summary').textContent = 'The last link weighs 50 times as much as its neighbours. Its centre reached ' +
    minZ.toFixed(3) + ' mm at ' + (low / hz).toFixed(3) + ' s. All ' + (n - 1) +
    ' interlocks held at each of the ' + checked_s.length + ' topology checks.';
  $('chain-limit').textContent = minimum_mm + ' mm';
  $('chain-low').onclick = () => {
    seek.value = low;
    seek.dispatchEvent(new Event('input'));
  };
  function draw(i) {
    const frame = samples[i], time = (i / hz).toFixed(3) + ' s';
    const height = frame.at(-1).toFixed(3) + ' mm';
    $('chain-line').setAttribute('points', dots.map((dot, j) => {
      const x = frame[j*3], y = -frame[j*3+2];
      dot.setAttribute('cx', x);
      dot.setAttribute('cy', y);
      return x + ',' + y;
    }).join(' '));
    $('chain-height').textContent = 'Tip height ' + height;
    $('chain-spacing').textContent = 'Max spacing ' + linkSpacing(frame).toFixed(2) + ' mm';
    $('chain-time').value = time;
    seek.value = i;
    seek.setAttribute('aria-valuetext', time + ', tip height ' + height);
  }
  replay({ play, seek, last, hz, speed: 0.25, draw });
  $('chain-motion').hidden = false;
}
