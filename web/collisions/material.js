import { $, arrow, background, colors as c, dot, label, line, mm } from './art.js';

// Side view of the recorded axial stretch. The dots are material labels
// taken from the GPU's normal anchors. This projection is only for drawing.
export function showMaterial(track, index) {
  const f = track.frames[index], row = f.rows[0];
  const first = track.frames.find(a => a.rows[0]?.N > 0).rows[0].rest;
  const a = Math.exp(-f.s / 2), b = Math.exp(f.s);
  const cx = 460, base = 264, scale = 2420, cy = base - scale * f.z;
  const deg = f.angle * 180 / Math.PI;
  const left = ([x, , z]) => [142 + x * scale, 151 - z * scale];
  const right = ([x, , z]) => [
    cx + scale * (a * x * Math.cos(f.angle) + b * z * Math.sin(f.angle)),
    cy - scale * (-a * x * Math.sin(f.angle) + b * z * Math.cos(f.angle)),
  ];
  const old = right(first);
  const height = mm((base - old[1]) / scale);
  let svg = background('labels', 640, 320);
  svg += line(287, 20, 287, 302, c.grid, 1) +
    label(142, 34, 'Rest shape', c.ink, 'middle', 'title') +
    label(cx, 34, 'Current shape', c.ink, 'middle', 'title') +
    arrow(256, 151, 62, 0, c.blue, 2.1) +
    label(287, 130, 'R Φ', c.blue, 'middle', 'back') +
    `<rect x="305" y="${base}" width="335" height="56" fill="url(#labels-b)"/>` +
    line(305, base, 640, base, c.orange, 2);
  function shape(x, y, sx, sz, angle) {
    const rx = track.radius * scale * sx, ry = track.radius * scale * sz;
    let lines = '';
    for (const s of [-.75, -.5, -.25, 0, .25, .5, .75]) {
      const height = Math.sqrt(1 - s * s);
      const color = s === 0 ? c.blue : '#7abcd88a';
      lines += line(rx * s, -ry * height, rx * s, ry * height, color, 1.3);
      lines += line(-rx * height, ry * s, rx * height, ry * s, color, 1.3);
    }
    return `<g transform="translate(${x} ${y}) rotate(${angle})">
      <ellipse rx="${rx}" ry="${ry}" fill="url(#labels-a)" stroke="${c.blue}" stroke-width="2.5"/>
      ${lines}${dot(0, 0, 3.5, c.ink)}${dot(0, -ry, 4.5, c.blue)}</g>`;
  }
  svg += shape(142, 151, 1, 1, 0) + shape(cx, cy, a, b, deg);
  for (const view of [left, right]) {
    svg += dot(...view(first), 8, '#101c26', c.lime, 3);
    if (row) svg += dot(...view(row.rest), 5.2, c.n, c.bg, 1.3);
  }
  const current = row ? 'X = ' + mm(row.rest[0]) + ' mm' : 'No contact row';
  svg += label(142, 286, current, row ? c.n : c.faint, 'middle', '') +
    label(cx, 299, 'z = ' + height + ' mm', c.lime, 'middle', '');
  $('impact').innerHTML = svg;
  $('impact').setAttribute('aria-label', 'Rest and current shapes. First loaded point at height ' + height +
    ' millimetres. ' + (row ? 'Current rest x coordinate ' + mm(row.rest[0]) + ' millimetres.' : 'No row.'));
}
