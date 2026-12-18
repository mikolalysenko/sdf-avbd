// The static server mounts src/ next to the contents of web/.
const { quatToMat } = await import(import.meta.url.startsWith('file:') ? '../../src/core/math.js' : '../src/core/math.js');
import { replay } from './replay.js';

const $ = id => document.getElementById(id);
const percent = x => x > 0 && x < 1e-8 ? '<0.000001%' :
  (100 * x).toLocaleString('en-US', { maximumSignificantDigits: 3 }) + '%';

// Orthographic projection. The box faces and marked axis both come
// from the recorded quaternion, with no assumed angular velocity.
export function projectTop(q, axis, half) {
  const R = quatToMat(q);
  const basis = [0, 1, 2].map(i => {
    const [x, y, z] = [R[i], R[i+3], R[i+6]];
    const horizontal = 0.8*x + 0.6*y, depth = 0.6*x - 0.8*y;
    return [horizontal, 0.6*depth - 0.8*z, 0.8*depth + 0.6*z];
  });
  const faces = basis.map(([,, d], i) => {
    const points = [];
    const j = (i+1) % 3, k = (i+2) % 3;
    for (const [a, b] of [[1,1], [1,-1], [-1,-1], [-1,1]]) {
      points.push([0,1].map(t => 1000 * (Math.sign(d || 1) * half[i] * basis[i][t] +
        a * half[j] * basis[j][t] + b * half[k] * basis[k][t])));
    }
    const light = 0.65*d - 0.6*basis[i][1] - 0.4*basis[i][0];
    return { points, shade: 0.42 + 0.56 * Math.max(0, light * Math.sign(d || 1)) };
  });
  const angle = Math.acos(Math.max(-1, Math.min(1, R[axis * 4]))) * 180 / Math.PI;
  return { faces, tip: basis[axis].slice(0, 2).map(x => 118 * x), angle };
}

function topCard(name, axis) {
  const el = document.createElement('div');
  const label = name[0].toUpperCase() + name.slice(1) + ' axis';
  el.innerHTML = `<strong></strong>
    <svg viewBox="-130 -130 260 260" aria-hidden="true">
      <polygon/><polygon/><polygon/>
      <path stroke="#0d1117" stroke-width="8" />
      <path stroke="white" stroke-width="4" />
      <circle r="9" fill="white" stroke="#0d1117" stroke-width="3" />
    </svg><span></span>`;
  el.querySelector('strong').textContent = label;
  $('rotation-boxes').append(el);
  const polys = el.querySelectorAll('polygon'), marks = el.querySelectorAll('path');
  const dot = el.querySelector('circle'), value = el.querySelector('span');
  return (q, half) => {
    const { faces, tip: [x, y], angle } = projectTop(q, axis, half);
    faces.forEach(({ points, shade }, i) => {
      polys[i].setAttribute('points', points.join(' '));
      polys[i].style.filter = 'brightness(' + shade + ')';
    });
    for (const line of marks) line.setAttribute('d', 'M0 0 L' + x + ' ' + y);
    dot.setAttribute('cx', x);
    dot.setAttribute('cy', y);
    value.textContent = angle.toFixed(1) + '°';
    return label + ' ' + value.textContent;
  };
}

export function showRotation(report) {
  const { replay: { axes, frames, hz, half }, dimensions, rates, spins, runs } = report;
  const cards = axes.map(topCard);
  const seek = $('rotation-seek');
  replay({ seek, play: $('rotation-play'), last: frames.length - 1, hz, speed: 0.5, draw(i) {
    seek.value = i;
    const time = (i / hz).toFixed(2) + ' s';
    $('rotation-time').value = time;
    const values = cards.map((draw, k) => draw(frames[i][k], half));
    seek.setAttribute('aria-valuetext', [time, ...values].join('. '));
  } });

  const menu = $('rotation-shape');
  for (const [i, half] of dimensions.entries()) {
    const sizes = half.map(x => Math.round(20000 * x) / 10);
    menu.add(new Option(sizes.join(' × ') + ' mm', i));
  }
  const group = rates.length * spins.length;
  const update = () => {
    const i = menu.selectedIndex - 1;
    const rows = set => i < 0 ? runs[set] : runs[set].slice(i * group, (i + 1) * group);
    const subset = rows('candidate');
    for (const key of ['baseline', 'candidate']) {
      const data = rows(key);
      $('rotation-' + key).textContent = report[key];
      for (const field of ['energy', 'momentum']) {
        $('rotation-' + key + '-' + field).textContent = percent(Math.max(...data.map(r => r[field])));
      }
    }
    const largest = Math.max(...subset.map(r => r.inertia_ratio));
    const ratio = largest.toLocaleString('en-US', { maximumFractionDigits: largest >= 100 ? 0 : 2 });
    $('rotation-summary').textContent = `The ratio of largest to smallest moment of inertia reaches ${ratio} to 1 among these ${subset.length} boxes. ` +
      `Each value is the largest relative change from the start across ${report.seconds * report.output_hz + 1} samples per box.`;
  };
  menu.onchange = update;
  update();
  $('rotation-method').textContent = `The separate test uses six spin rates and three starting directions per shape. Each box spins freely for ${report.seconds} seconds at ${report.hz} Hz on ${report.gpu}, with sleeping off. ` +
    'We use the stored angular velocity to measure kinetic energy and the change in the angular momentum vector.';
  $('rotation').hidden = false;
}
