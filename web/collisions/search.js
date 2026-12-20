import { $, colors as c, num, mm, item, label, dot, line, arrow, background, pressed, choose } from './art.js';

// Draw only the known section from cradle.json. All sampled values, bounds,
// seed positions, normals and force magnitudes come from the GPU recording.
const scale = 3.7, X = x => 320 + x * scale, Y = z => 318 - z * scale;
const ux = p => X(1000 * p[0]), uz = p => Y(1000 * p[2]);
function outline(offset, fill, stroke, opacity) {
  const r = (32 + offset) * scale, y = Y(0), d = Math.sqrt(r * r - (26 * scale) ** 2);
  const arc = `A${r} ${r} 0 1 1 320 `;
  return `<path d="M320 ${y - d} ${arc}${y + d} ${arc}${y - d}Z" fill="${fill}" stroke="${stroke}" stroke-width="${offset === 0 ? 2.5 : 1.2}" opacity="${opacity}"/>`;
}
function cradleArt(z, contours, opacity = 1) {
  let art = background('cr') + `<g opacity="${opacity}">`;
  art += outline(0, 'url(#cr-b)', c.orange, 1);
  art += dot(320, Y(z), 26 * scale, 'url(#cr-a)', c.blue, 2.5);
  if (contours) {
    for (const offset of [-5, 5, 10, 15]) {
      const alpha = offset === -5 ? .27 : .55 - offset * .027;
      art += `<g opacity="${alpha}">${dot(320, Y(z), (26 + offset) * scale, 'none', c.blue, 1.2)}</g>`;
      art += outline(offset, 'none', c.orange, alpha);
    }
  }
  return art + '</g>';
}
function axes(x, y, second = 'z') {
  return arrow(x, y, 34, 0, c.faint, 2.2) + arrow(x, y, 0, -34, c.faint, 2.2) +
    label(x + 42, y + 5, 'x') + label(x, y - 44, second, c.faint, 'middle');
}

export function search(d) {
  const { panel, frames, mass } = d, { grids, gridSizes, seeds } = panel;
  const rows = [...frames[1].rows].sort((a, b) => a.p[0] - b.p[0]);
  const predicted = panel.predicted[2] * 1000;
  const svg = $('section'), story = $('stage-story'), controls = $('stage-controls');
  let stage = 0, level = 1, side = 0, u = 0.38, showContours = true;
  // Select an example grid cell in physical coordinates at each resolution.
  let cell = 0;
  function initialCell() {
    const n = gridSizes[level];
    cell = Math.floor(n * .47) * n + Math.floor(n * .61);
  }
  initialCell();
  const heading = (a, b) => `<p class="eyebrow">${a}</p><h3>${b}</h3>`;

  function fields() {
    let g = cradleArt(predicted, showContours);
    g += label(320, Y(predicted) - 3, 'A  ·  ball', c.ink, 'middle', 'title') +
      label(320, Y(predicted) + 24, 'r = 26 mm', '#badcff', 'middle', '') +
      label(320, 347, 'B  ·  cradle', '#ffe4d0', 'middle', 'title') +
      label(320, 373, 'union of two lobes', '#ffcca8', 'middle', '') +
      axes(46, 367) + label(27, 35, 'x–z section', c.faint) +
      line(421, 131, 491, 86, c.blue) + line(491, 86, 608, 86, c.blue) +
      label(605, 77, 'dA = 0', c.blue, 'end') + dot(416, 131, 3, c.blue) +
      line(130, 246, 80, 178, c.orange) + line(80, 178, 28, 178, c.orange) +
      label(29, 166, 'dB = 0', c.orange) + dot(130, 246, 3, c.orange);
    rows.forEach(r => {
      g += dot(ux(r.p), uz(r.p), 15, '#50e4ca25', c.n, 1.5) + dot(ux(r.p), uz(r.p), 5, c.n);
    });
    svg.innerHTML = g;
    svg.setAttribute('aria-label', 'The upper ball touches the two lobes of a single lower body at two separate places.');
    story.innerHTML = heading('One pair  /  Two patches', 'Start with two zero sets') +
      `<p><span class="blue">A</span> is a ball. <span class="orange">B</span> is the minimum of two lobe fields, so it is one nonconvex body. The two highlighted spots will carry the load.</p>
       <p>Where can both fields be close to zero? Search for a low value of the larger distance at the same point.</p>
       <div class="equation">S(p) = 2 max(<span class="blue">d<sub>A</sub></span>, <span class="orange">d<sub>B</sub></span>)</div>
       <p>The factor of two gives the surface gap at the best point for separated, exact distance fields.</p>`;
  }

  function bounds() {
    const n = gridSizes[level], grid = grids[level], length = 1000 * panel.extent, pitch = length * scale / n;
    const x0 = X(-length / 2), y0 = Y(panel.zMid * 1000 + length / 2);
    const count = grid.filter(v => v[2] > 0).length;
    let g = cradleArt(predicted, false, .64);
    for (let i = 0; i < grid.length; ++i) {
      const x = x0 + (i % n) * pitch, y = y0 + (n - 1 - Math.floor(i / n)) * pitch;
      g += `<rect class="cell" data-cell="${i}" x="${x}" y="${y}" width="${pitch}" height="${pitch}"
        fill="${grid[i][2] > 0 ? '#11212e88' : '#50e4ca88'}" stroke="#718393" stroke-width=".65"/>`;
    }
    const cx = x0 + ((cell % n) + .5) * pitch, cy = y0 + (n - .5 - Math.floor(cell / n)) * pitch;
    g += `<g pointer-events="none"><rect x="${cx - pitch / 2}" y="${cy - pitch / 2}" width="${pitch}" height="${pitch}" fill="#ffe49b44" stroke="${c.lime}" stroke-width="2.5"/>` +
      dot(cx, cy, Math.min(3, .17 * pitch), c.lime, c.bg, 1) + '</g>' + axes(32, 370) +
      label(584, 81, '2D', c.ink, 'middle') + label(584, 107, 'slice', c.faint, 'middle') +
      dot(585, 188, 6, c.n) + label(585, 216, 'keep', c.n, 'middle') +
      dot(585, 266, 6, c.lime) + label(585, 294, 'pick', c.lime, 'middle');
    svg.innerHTML = g;
    svg.setAttribute('aria-label', `Illustrative central grid. ${count} cells excluded out of ${grid.length}. Select a cell to see its bound.`);
    const [da, db, lower] = grid[cell];
    const radius = length * Math.SQRT1_2 / n;
    story.innerHTML = heading(`${count} of ${grid.length} cells excluded`, 'Rule out empty space') +
      `<p>From a cell centre to its farthest corner, the score can fall by at most <b>2r</b>. Pick a square to test its lower bound.</p>
      <dl>${item('dA and dB (mm)', mm(db) + ', ' + mm(da))}${item('Centre score S', mm(2 * Math.max(da, db)) + ' mm')}
      ${item('Allowance 2r', num(2 * radius) + ' mm')}${item('S − 2r', mm(lower) + ' mm', lower > 0 ? 'friction' : 'normal')}</dl>
      <p class="explain">${lower > 0 ? 'Positive. No point in this cell can be inside both solids.' : 'Keep this cell. The bound leaves contact possible, so we need finer samples.'}</p>`;
    controls.querySelector('output').value = `${cell + 1}/${grid.length}`;
    controls.querySelector('input').value = cell + 1;
  }

  function polish() {
    // The plan projection separates seeds hidden behind one another in x-z.
    let g = background('pol'), valid = 0;
    const x = p => 320 + p[0] * 12600, y = p => 205 - p[1] * 12600;
    g += line(46, 205, 594, 205, c.grid, 1.5, '5 5') + line(320, 76, 320, 320, c.grid, 1.5, '5 5');
    for (const [i, s] of seeds.entries()) {
      const a = s.start, b = s.end;
      if (!b) continue;
      ++valid;
      g += line(x(a), y(a), x(b), y(b), '#7d98b0', 1.7, '5 4') +
        dot(x(a), y(a), 6.5, c.bg, c.lime, 2) +
        label(x(a), y(a) + (a[1] > 0 ? -16 : 27), String(i + 1), c.lime, 'middle', 'back fine');
    }
    for (const s of seeds) {
      const a = s.start, b = s.end;
      if (!b) continue;
      g += dot(x(a) + u * (x(b) - x(a)), y(a) + u * (y(b) - y(a)), 5.5, c.ink);
      g += dot(x(b), y(b), 7, c.n, c.bg, 1);
    }
    g += axes(44, 364, 'y') + label(27, 36, 'x–y plan view', c.faint) +
      label(320, 79, 'above the contact patches', c.ink, 'middle', 'title') +
      dot(165, 362, 6, c.bg, c.lime) + label(182, 368, 'seed', c.lime) +
      dot(282, 362, 6) + label(299, 368, 'guide', c.ink) +
      dot(416, 362, 6, c.n) + label(433, 368, 'polished', c.n);
    svg.innerHTML = g;
    svg.setAttribute('aria-label', 'Top view. Eight starting points converge into two clusters at x approximately plus and minus 11.65 millimetres.');
    story.innerHTML = heading(`GPU  /  ${valid} measured seeds`, 'Refine several guesses') +
      `<p>The 3D search keeps promising cells and spreads its starting points. Looking down the z axis separates seeds that coincide in the side view.</p>
      <p>Each seed gets a local search. Balance the two fields, then move sideways to lower the shared value. The answers cluster near <b>x = ±11.65 mm</b>.</p>
      <p>Drag to compare the recorded endpoints. White dots interpolate for orientation. They do not trace solver iterations.</p>`;
  }

  function contacts() {
    const r = rows[side];
    let g = cradleArt(predicted, false);
    for (const [i, row] of rows.entries()) {
      const x = ux(row.p), y = uz(row.p);
      g += dot(x, y, i === side ? 10 : 6, i === side ? c.n : c.faint);
      if (i !== side) continue;
      const dx = row.n[0] * 80, dy = -row.n[2] * 80;
      g += arrow(x, y, dx, dy, c.orange, 3.5) + arrow(x, y, -dx, -dy, c.blue, 3.5) +
        line(x + dy * .8, y - dx * .8, x - dy * .8, y + dx * .8, c.ink, 1.5, '5 5') +
        dot(x, y, 5, c.ink) + label(x + dx, y + dy - 12, '∇dB', c.orange, 'middle') +
        label(x - dx, y - dy + 28, '∇dA', c.blue, 'middle') +
        line(x, y, side ? 488 : 152, 153, c.n, 1.5) + label(side ? 496 : 144, 150, 'p*', c.n, side ? 'start' : 'end');
    }
    g += axes(46, 367) + label(28, 35, 'x–z section') + label(320, 363, 'one shared point per row', c.orange, 'middle');
    svg.innerHTML = g;
    svg.setAttribute('aria-label', `${side ? 'Right' : 'Left'} witness with opposing gradients and the common tangent.`);
    story.innerHTML = heading('Emission  /  Two rows', 'Keep distinct witnesses') +
      `<p>Merge nearby answers and retain both flanks. Each row stores an anchor on each body and a shared application point. Opposing surface gradients give the direction from B to A.</p>
      <div class="equation">n ≈ normalize(∇d<sub>B</sub> − ∇d<sub>A</sub>)</div>
      <dl>${item('Search gap', mm(r.gap, 3) + ' mm', 'normal')}
      ${item('Point x, z (mm)', mm(r.p[0]) + ', ' + mm(r.p[2]))}${item('Normal x, z', num(r.n[0], 3) + ', ' + num(r.n[2], 3))}</dl>`;
  }

  function forces() {
    let g = cradleArt(frames[1].z * 1000, false);
    const px = 95;
    let sum = 0;
    for (const [i, r] of rows.entries()) {
      const x = ux(r.p), y = uz(r.p), dx = px * r.N * r.n[0], dy = -px * r.N * r.n[2];
      sum += r.N * r.n[2];
      g += line(x, y, x, y + dy, c.n, 1.4, '4 5') + line(x, y + dy, x + dx, y + dy, c.n, 1.4, '4 5') +
        arrow(x, y, dx, dy, c.n, 4) + dot(x, y, 5, c.n) +
        line(x, y, i ? 500 : 140, 159, c.n, 1.4) +
        label(i ? 500 : 140, 148, num(r.N, 3) + ' N', c.n, 'middle');
    }
    g += arrow(320, Y(frames[1].z * 1000), 0, mass * 9.81 * px, c.lime, 3.6, '7 6') +
      dot(320, Y(frames[1].z * 1000), 5, c.lime) + label(320, 348, 'weight 1.962 N', c.lime, 'middle') +
      axes(46, 367) + label(27, 35, 'forces on A');
    svg.innerHTML = g;
    svg.setAttribute('aria-label', 'Two upward tilted contact forces have horizontal components that cancel and vertical components that nearly balance gravity.');
    story.innerHTML = heading('Response  /  No friction', 'Two tilted forces hold A up') +
      `<p>With μ = 0 each patch can only push along its normal. The two horizontal components nearly cancel. Add the vertical components.</p>
      <dl>${item('Left N n<sub>z</sub>', num(rows[0].N * rows[0].n[2], 3) + ' N', 'normal')}
      ${item('Right N n<sub>z</sub>', num(rows[1].N * rows[1].n[2], 3) + ' N', 'normal')}
      ${item('Upward total', num(sum, 3) + ' N', 'normal')}${item('Weight mg', num(mass * 9.81, 3) + ' N', 'limit')}</dl>
      <p class="explain">The small difference is the first step’s residual. Later frames approach balance.</p>`;
  }

  function select(i) {
    stage = i;
    pressed($('stages'), stage);
    $('back').disabled = i === 0;
    $('next').textContent = ['Test a bound', 'Refine the seeds', 'Build contacts', 'Resolve forces', 'Add friction'][i] + ' →';
    if (i === 0) {
      controls.innerHTML = `<label><input type="checkbox" ${showContours ? 'checked' : ''}> Show distance contours at 5 mm intervals</label>`;
      controls.querySelector('input').onchange = e => { showContours = e.target.checked; fields(); };
      fields();
    } else if (i === 1) {
      controls.innerHTML = `<div class="buttons"><span>Grid</span>${gridSizes.map(n => `<button>${n} × ${n}</button>`).join('')}</div>
        <input type="range" min="1" max="${grids[level].length}" value="${cell + 1}" aria-label="Selected square, numbered by rows from bottom left">
        <output></output>`;
      const buttons = controls.firstElementChild;
      pressed(buttons, level);
      choose(buttons, k => {
        level = k;
        initialCell();
        controls.querySelector('input').max = grids[level].length;
        bounds();
      });
      controls.querySelector('input').oninput = e => { cell = Number(e.target.value) - 1; bounds(); };
      bounds();
    } else if (i === 2) {
      controls.innerHTML = `<div class="scrub"><span>Seeds</span><input type="range" aria-label="Illustrated position between measured seed and refined point" min="0" max="100" value="${Math.round(u * 100)}"><span>Refined</span></div>`;
      controls.querySelector('input').oninput = e => { u = Number(e.target.value) / 100; polish(); };
      polish();
    } else if (i === 3) {
      controls.innerHTML = '<div class="buttons"><button>Left contact</button><button>Right contact</button></div>';
      pressed(controls, side);
      choose(controls, k => { side = k; contacts(); });
      contacts();
    } else {
      controls.innerHTML = 'First solve · 4.17 ms · forces drawn to scale';
      forces();
    }
  }
  svg.addEventListener('click', e => {
    if (stage !== 1 || !e.target.hasAttribute('data-cell')) return;
    cell = Number(e.target.dataset.cell);
    bounds();
  });
  choose($('stages'), select);
  $('back').onclick = () => select(Math.max(0, stage - 1));
  $('next').onclick = () => { if (stage < 4) select(stage + 1); else location.hash = 'forces'; };
  select(0);
}

export function sweep(guard) {
  const slider = $('chord'), presets = $('sweep-presets');
  const sx = m => 362 + m * 5100, sy = m => 166 - m * 5100;
  const x = t => sx(guard.start[0] * (1 - t) + guard.predicted[0] * t);
  const y = t => sy(guard.start[2] * (1 - t) + guard.predicted[2] * t);
  const marks = [0, guard.fraction, 1], radius = .009 * 5100;
  function render(u) {
    const i = marks.findIndex(t => Math.abs(u - t) <= .0005);
    pressed(presets, i);
    slider.value = Math.round(u * 1000);
    $('fraction').value = num(u * 100, 1) + '%';
    const ox = sx(-.35);
    let g = background('sweep', 640, 256);
    // The obstacle's central section is a curved shell. The panel clips
    // automatically to a small region around the known recorded encounter.
    g += dot(ox, sy(0), .35 * 5100, 'none', c.orange, .003 * 5100) +
      line(x(0), y(0), x(1), y(1), '#bed2e7', 2, '6 6');
    for (const t of marks) g += dot(x(t), y(t), radius, 'none', t === guard.fraction ? c.n : c.faint, 1.6);
    g += dot(x(u), y(u), radius, 'url(#sweep-a)', c.blue, 2.6) + dot(x(u), y(u), 3.5, c.ink) +
      label(x(0), 224, '−55 mm', c.faint, 'middle') +
      label(x(guard.fraction), 224, 'search', c.n, 'middle') +
      label(x(1), 224, '+20 mm', c.faint, 'middle') +
      label(28, 40, '18 m/s', c.blue) + arrow(124, 34, 82, 0, c.blue, 3) +
      label(392, 39, 'shield', c.orange) +
      label(604, 119, 'free', c.faint, 'end') + label(604, 144, 'end', c.faint, 'end');
    if (i === 1) g += arrow(x(u) + radius - 2, y(u), guard.normal[0] * 79, -guard.normal[2] * 79, c.n, 3);
    $('crossing-art').innerHTML = g;
    $('crossing-art').setAttribute('aria-label', `Predicted chord at ${num(100 * u, 1)} percent, search pose at 59.2 percent.`);
  }
  slider.oninput = () => render(Number(slider.value) / 1000);
  choose(presets, i => render(marks[i]));
  render(guard.fraction);
}
