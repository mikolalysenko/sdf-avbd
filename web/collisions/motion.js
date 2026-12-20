import { $, colors as c, num, mm, item, label, dot, line, arrow, background, choose, timeline } from './art.js';

// Prescribed surface geometry from scene 08. The coloured ball, contact
// location, multiplier vectors and velocity all use the recorded GPU run.
function ball(x, y, r, a) {
  return dot(x, y, r, 'url(#animated-a)', c.blue, 2.5) +
    line(x, y, x + r * .93 * Math.sin(a), y - r * .93 * Math.cos(a), c.blue, 2.5) +
    dot(x, y, 3.5, c.ink, 'none');
}

function wave(track, index) {
  const f = track.frames[index], row = f.rows[0], t = index / track.fps;
  const x = u => 231 + u * 1720, z = h => 247 - h * 1720;
  const waveHeight = u => .02 + .006 * Math.sin(20 * Math.PI * u + 1.2 * Math.PI * t);
  const height = u => z(waveHeight(u));
  const crest = .125 - .060 * t, marker = .2;
  let g = background('animated', 640, 356), path = '';
  for (let k = -68; k <= 120; k++) {
    const u = k / 500;
    path += (k === -68 ? 'M' : 'L') + x(u) + ' ' + height(u);
  }
  g += `<path d="${path} v69 ${Array.from({ length: 189 }, (_, k) => {
    const u = (120 - k) / 500;
    return `L${x(u)} ${height(u) + 68.8}`;
  }).join('')}Z" fill="url(#animated-b)"/><path d="${path}" stroke="${c.orange}" stroke-width="2.5" fill="none"/>`;
  for (let j = -6; j < 12; ++j) {
    const u = j / 50;
    g += line(x(u), height(u), x(u), height(u) + 65, '#ffbc843a', 1.2) +
      dot(x(u), height(u), 3.2, c.orange, '#723b20', 1);
  }
  g += line(x(marker), 172, x(marker), 257, c.lime, 1.5, '4 4') +
    line(x(marker) - 6, z(.026), x(marker) + 6, z(.026), c.lime, 1.7) +
    line(x(marker) - 6, z(.014), x(marker) + 6, z(.014), c.lime, 1.7) +
    dot(x(marker), height(marker), 6, c.lime) +
    line(x(marker), height(marker) + 10, x(marker), 306, c.lime, 1.3, '4 5') +
    label(609, 331, 'particle at x = 200 mm', c.lime, 'end') +
    label(24, 36, 'crest', c.orange, 'start', 'back title') + arrow(200, 30, -100, 0, c.orange, 2.8) +
    label(215, 36, '60 mm/s', c.orange) +
    line(x(crest), 81, x(crest), height(crest), c.orange, 1.8, '5 6') +
    dot(x(crest), height(crest), 6, c.orange) +
    label(x(crest), 70, 'peak', c.orange, 'middle');
  g += ball(x(f.x), z(f.z), track.radius * 1720, f.angle);
  if (row) {
    const p = x(row.p[0]), q = z(row.p[2]);
    const len = 775, d = row.N * len;
    g += arrow(p, q, row.n[0] * d, -row.n[2] * d, c.n, 3.6) +
      arrow(p, q, row.ft[0] * len, -row.ft[2] * len, c.t, 4.2) +
      dot(p, q, 4, c.ink);
    if (row.N > 0) g += label(p + row.n[0] * d + 9, q - row.n[2] * d - 8, 'N', c.n, 'start', 'back title');
  }
  g += label(22, 330, '0.10 N', c.n) + line(120, 324, 197.5, 324, c.n, 2.8);
  $('moving').innerHTML = g;
  $('moving').setAttribute('aria-label', `Wave crest moving left. The ball is at x ${mm(f.x)} millimetres. A fixed material label moves vertically.`);
  const v = .006 * 1.2 * Math.PI * Math.cos(20 * Math.PI * marker + 1.2 * Math.PI * t);
  const actual = track.frames.at(-1).x - track.frames[2 * track.fps].x;
  const normalX = row ? row.N * row.n[0] : 0, frictionX = row?.ft[0] ?? 0;
  const scale = 116 / Math.max(.018, Math.abs(normalX), Math.abs(frictionX));
  const compare = `<svg viewBox="0 0 290 62" class="parts" role="img" aria-label="Horizontal components on the same magnified scale">
    ${line(145, 1, 145, 59, c.faint, 1)}${line(14, 30, 276, 30, c.grid, 1, '3 5')}
    ${arrow(145, 15, normalX * scale, 0, c.n, 3)}${arrow(145, 46, frictionX * scale, 0, c.t, 3)}
    ${dot(145, 15, 2.8, c.n, 'none')}${dot(145, 46, 2.8, c.t, 'none')}
  </svg>`;
  $('moving-story').innerHTML = `<p class="eyebrow">Driven material map</p><h3>The crest moves left</h3>
    <p>The gold dot moves only up and down. On an incline, a tilted normal can push the ball sideways. Compare the horizontal force components.</p>
    <dl>${item('Particle speed z', mm(v, 1) + ' mm/s', 'limit')}
    ${item('Ball centre x', mm(f.x) + ' mm')}
    ${item('Slip at anchors', row ? mm(row.slip, 2) + ' mm/s' : '—')}
    ${item('Normal part x', mm(normalX) + ' mN', 'normal')}
    ${item('Friction part x', mm(frictionX) + ' mN', 'friction')}</dl>${compare}
    <p class="explain">From 2 to 4 s the ball moved <b>${mm(actual, 3)} mm</b>. The wave moved −120 mm. At 2 s friction points right even as the ball travels left.</p>`;
}

function cut(track, index) {
  const a = track.frames[index], t = index / track.fps;
  const x = u => 307 + u * 1060, z = h => 106 - h * 1060;
  // Draw the cylinder in the plane through the ball centre. The point
  // moves a little out of the y=0 plane as it falls through the rim.
  const center = -.22 + .12 * t, half = Math.sqrt(.044 ** 2 - a.y ** 2);
  const l = x(center - half), r = x(center + half), y = z(.02), h = z(-.02) - y;
  const rect = (left, top, w, h, fill, stroke) =>
    `<rect x="${left}" y="${top}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" stroke-width="1.7"/>`;
  let g = background('animated', 640, 356) + rect(0, y, l, h, 'url(#animated-b)', c.orange) +
    rect(r, y, 655 - r, h, 'url(#animated-b)', c.orange) +
    rect(0, z(-.165), 640, .03 * 1060, '#274358', '#7294ae');
  for (let k = -6; k <= 6; ++k) {
    const px = x(.05 * k);
    if (px + 4 < l || px - 4 > r) g += dot(px, z(0), 3.8, c.orange, '#653622', 1);
  }
  const mid = x(center);
  const right = mid + 68 < 622;
  g += line(mid, 45, mid, 151, c.orange, 1.4, '4 5') +
    arrow(mid - (right ? 0 : 83), 43, 79, 0, c.orange, 3) +
    label(610, 27, '+120 mm/s', c.orange, 'end') +
    label(615, 214, 'stationary slab', c.orange, 'end') +
    line(533, 199, 533, 127, c.orange, 1, '3 4') +
    label(599, 333, 'catch shelf', c.faint, 'end');
  const trajectory = track.frames.slice(0, index + 1).map(q => `${x(q.x)},${z(q.z)}`).join(' ');
  g += `<polyline points="${trajectory}" fill="none" stroke="${c.blue}" stroke-width="2.5" stroke-dasharray="4 6"/>` +
    dot(x(a.x), z(a.z), track.radius * 1060, 'url(#animated-a)', c.blue, 2.5) +
    dot(x(a.x), z(a.z), 3.5, c.ink);
  $('moving').innerHTML = g;
  $('moving').setAttribute('aria-label', `A cylindrical hole moving right through a stationary slab. Ball height ${mm(a.z)} millimetres.`);
  $('moving-story').innerHTML = `<p class="eyebrow">Changing rest field</p><h3>The edge moves right</h3>
    <p>The moving subtraction removes support. The orange marks stay put until the void passes them. The dashed blue line traces the falling ball.</p>
    <dl>${item('Cutout centre x', mm(center, 1) + ' mm', 'orange')}
    ${item('Slab material speed', '0 mm/s')}
    ${item('Ball centre z', mm(a.z) + ' mm', 'blue')}
    ${item('Rows for this ball', a.count)}</dl>
    <p class="explain">The slice follows the ball in y. Row count includes unloaded contacts. The ball ends at <b>${mm(track.frames.at(-1).z, 3)} mm</b>, within the shelf target of −141 ± 4 mm.</p>`;
}

export function moving(waveTrack, holeTrack) {
  const presets = $('motion-presets');
  let cutout = false;
  const marks = [
    [[0, 'Start'], [11, 'Pickup'], [60, '1 s'], [120, '2 s'], [180, '3 s'], [240, '4 s']],
    [[0, 'Start'], [55, 'Support'], [60, 'Rim'], [68, 'Passage'], [72, 'Fall'], [76, 'Shelf'], [240, 'End']],
  ];
  const control = timeline($('motion-time'), {
    initial: 120, count: waveTrack.frames.length, frameSeconds: 1 / waveTrack.fps, speed: .6,
    title: 'moving surface', stamp: i => num(i / waveTrack.fps, 3) + ' s',
    paint(i) {
      if (cutout) cut(holeTrack, i);
      else wave(waveTrack, i);
      presets.querySelectorAll('button').forEach(btn => btn.setAttribute('aria-pressed', String(Number(btn.dataset.frame) === i)));
    },
  });
  function select(k) {
    cutout = k === 1;
    presets.innerHTML = '<span>Inspect</span>' + marks[k].map(([i, text]) =>
      `<button data-frame="${i}">${text}</button>`).join('') + '<span>0.6× playback</span>';
    choose(presets, (_, btn) => control.go(Number(btn.dataset.frame)));
    control.go(cutout ? 68 : 120);
  }
  choose($('modes'), select);
  select(0);
}
