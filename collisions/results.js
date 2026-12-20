import { $, colors as c, item, label, line, num, choose, pressed } from './art.js';

const fmt = n => n.toLocaleString('en-US');
const names = ['Crossed lenses', 'Bowl and jacks', 'Gyroid sorter', 'V-thread', 'Clock', 'Terrain car',
  'Soft toys', 'Hole and wave', 'Conservation', 'Chains and scale', 'Deformable pile', 'Thin plates',
  '16k blocks', '100k impact'];
const evidence = [
  { no: 14, title: 'How far did the impact reach?', times: [0, .20, 1.50], query: '&camera=Impact%20Zone',
    alt: ['Spiked wrecker approaching the stack', 'Gyroid blocks moving around the impact', 'Wrecker below the disturbed area'],
    text: 'The 14 m/s wrecker strikes 102,400 gyroid-carved bricks. The displacement check counts 644 bodies, including the wrecker. The penetration check samples the last frame.',
    stats: [['Bricks moved ≥ 50 mm', '643'], ['Sampled overlap', '1.217 mm'], ['Overlap limit', '8.000 mm']] },
  { no: 4, title: 'A nut follows the thread and stops', times: [0, 1.75, 3.5], query: '&cutaway=1',
    alt: ['Nut near the top of the shaft', 'Nut halfway down the threaded shaft', 'Nut resting against the bolt head'],
    text: 'Thread flanks guide the nut through 7.70 turns. The verifier checks a 16 mm lead from 185 to 95 mm. The nut’s mean height over the final 0.3 s is 78.80 mm, inside the 78 ± 2 mm seat target. It stops at 78.00 mm.',
    stats: [['Lead error', '0.001 mm'], ['Allowed error', '1.500 mm'], ['Final height', '78.00 mm']] },
  { no: 5, title: 'Tooth contacts transmit rotation', times: [0, 1.5, 3], query: '',
    alt: ['Clock train in its starting position', 'Blue balance and escape wheel in motion', 'Clock after three seconds of ticking'],
    text: 'The meshing surfaces reverse the direction of rotation. The measured ratio is inside the −2.00 ± 0.08 interval. The tightest overlap margin in this group is at the clock teeth and hollow lip.',
    stats: [['Escape / barrel', '−1.9842'], ['Sampled overlap', '0.276 mm'], ['Overlap limit', '0.300 mm']] },
  { no: 7, title: 'Changing shape changes the contact', times: [0, .30, 2.5], query: '',
    alt: ['Three toys under a raised load', 'Compressed toys push the paddle', 'Toys settled with paddle deflected'],
    text: 'Compression pushes the lower toy’s eyes into the paddle. The stack settles below the 15 mm/s speed limit. The smallest sampled deformation determinant is 0.3487, above the 0.18 gate.',
    stats: [['Final RMS speed', '4.32 mm/s'], ['Sampled overlap', '0.079 mm'], ['Overlap limit', '1.500 mm']] },
];

function map(data) {
  const slider = $('map-time'), [, ny, nz] = data.dimensions;
  const peak = Math.max(...data.frames.flatMap(f => f.face.map(p => p[2])));
  const maxDepth = Math.max(...data.frames.map(f => f.depth.findLastIndex(n => n > 0) + 1));
  function refresh() {
    const i = Number(slider.value), f = data.frames[i];
    $('map-t').value = num(i / data.fps, 1) + ' s';
    $('brick-count').textContent = fmt(f.bricks);
    const layer = f.depth.findLastIndex(n => n > 0) + 1;
    $('extent').textContent = layer ? `The deepest affected layer is ${layer} of 64.` : 'No layer has moved that far yet.';
    const side = 7.5;
    let g = `<defs><pattern id="facets" width="${side}" height="${side}" patternUnits="userSpaceOnUse">
      <rect width="6.6" height="6.6" fill="#274159"/></pattern></defs>`;
    g += label(20, 24, 'Front elevation', c.ink, 'start', 'title') +
      label(620, 24, '80 columns × 20 courses', c.faint, 'end', '') +
      `<g transform="translate(20,39)"><rect width="${ny * side}" height="${nz * side}" fill="url(#facets)"/>`;
    for (const [col, course, value] of f.face) {
      g += `<rect x="${col * side}" y="${(nz - course - 1) * side}" width="6.9" height="6.9" fill="${c.t}" opacity="${.25 + .75 * value / peak}"/>`;
    }
    g += '</g>' + label(20, 222, 'Bricks moved by depth layer', c.ink, 'start', 'title') +
      label(620, 222, 'front → back', c.faint, 'end', '');
    const bar = 596 / maxDepth;
    for (let k = 0; k < maxDepth; k++) {
      const n = f.depth[k], px = 22 + bar * k, height = n * .86;
      g += `<rect x="${px + 3}" y="${324 - height}" width="${bar - 6}" height="${height}" rx="2" fill="${c.t}"/>` +
        label(px + bar / 2, 316 - height, n, c.t, 'middle', '') +
        label(px + bar / 2, 348, k + 1, c.faint, 'middle', '');
    }
    $('face').innerHTML = g + line(20, 325, 620, 325, c.grid);
    $('face').setAttribute('aria-label', `At ${num(i / data.fps, 1)} seconds ${f.bricks} bricks have moved at least 50 millimetres. From the front of the wall, ${f.depth.slice(0, maxDepth).join(', ')} per layer. No others meet the threshold.`);
  }
  slider.max = data.frames.length - 1;
  slider.value = slider.max;
  slider.oninput = refresh;
  refresh();
}

function gallery(profile, initial) {
  const select = i => {
    const { no, title, times, query, alt, text, stats } = evidence[i];
    const id = profile.scenes[no - 1].id;
    const url = document.body.dataset.demo + '?scene=' + id + '&play=1' + query;
    $('strip').innerHTML = times.map((t, j) => `<figure>
      <img width="640" height="480" src="frames/${id.slice(0, 2)}-${j}.jpg" alt="${alt[j]}">
      <figcaption>${num(t)} s</figcaption></figure>`).join('');
    $('result-story').innerHTML = `<div><h3>${title}</h3><p>${text}</p><div class="links">
      <a href="${url}">View scene ${id.slice(0, 2)} in 3D ↗</a>
      <a href="${document.body.dataset.results}#${document.body.dataset.results.includes('benchmarks') ? 'checks' : id}">See checks ↗</a></div></div>
      <dl>${stats.map(([term, v]) => item(term, v)).join('')}</dl>`;
    $('map').hidden = i !== 0;
  };
  choose($('cases'), select);
  const start = Math.max(0, evidence.findIndex(e => e.no === initial + 1));
  pressed($('cases'), start);
  select(start);
}

export function results(profile, displacements) {
  const table = $('timings').tBodies[0], queue = $('queue');
  const rows = profile.scenes;
  const requested = new URLSearchParams(location.search).get('case');
  const match = rows.findIndex(s => s.id === requested || s.id.slice(0, 2) === requested);
  let selected = match < 0 ? rows.length - 1 : match, stat = 'p50';
  const mobile = matchMedia('(max-width: 820px)');
  const drawer = document.createElement('tr');
  drawer.className = 'drawer';
  const contents = drawer.insertCell();
  contents.colSpan = 4;
  function renderQueue(interaction = false) {
    const { sums, steps, ticksPerStep, id } = rows[selected];
    const { candidates, carried, search, swept, seeds, rows: emitted } = sums;
    const skipped = candidates - carried - search, queued = carried + search;
    const categories = [['Culled or skipped', skipped, '#8297a9'], ['Carried witnesses', carried, c.blue], ['Full searches', search, c.orange]];
    const prev = queue.parentNode;
    if (mobile.matches) {
      table.querySelectorAll('tr.scene')[selected].after(drawer);
      if (prev !== contents) contents.append(queue);
    } else {
      if (prev === contents) table.closest('.measure').append(queue);
      drawer.remove();
    }
    const annotation = carried === 0 ? 'Every queued pair took the search path. ' :
      `${num(100 * carried / queued, 1)}% of queued pairs took the carried path. `;
    const reason = selected === 7 ? 'The wave is driven and the cutout changes the rest field.' :
      selected === 13 ? 'Many neighbouring bricks stay close to their previous contact patches.' :
      'The remaining queue entries went through the full search.';
    queue.innerHTML = `<p class="eyebrow">${id.slice(0, 2)} / Queue totals</p>
      <h3>${names[selected]}</h3>
      <p>${fmt(steps)} steps · ${ticksPerStep} GPU tick${ticksPerStep > 1 ? 's' : ''} per step</p>
      <div class="metric">${fmt(candidates)} <small>pairs</small></div>
      <div class="flow" aria-hidden="true">${categories.map(([, n, color]) => n ? `<i style="background:${color};flex:${n}"></i>` : '').join('')}</div>
      <dl>${categories.map(([k, n, color]) => item(`<span class="key" style="background:${color}"></span>${k}`, fmt(n))).join('')}</dl>
      <p><b>${annotation}</b>${carried || selected === 7 ? reason : ''}</p>
      <dl>${item('Swept tests within search', fmt(swept))}${item('Seeds sent to polish', fmt(seeds))}
      ${item('Rows from both paths', fmt(emitted))}${item('Mean rows per step', fmt(Math.round(emitted / steps)))}</dl>
      <p>One pair can emit several rows, including unloaded ones. A swept test counts a guard invocation even if it finds no crossing.</p>
      <div class="links"><a href="${document.body.dataset.demo}?scene=${id}&amp;play=1">View scene ↗</a>
      <a href="?case=${id.slice(0, 2)}#timing">Link to this profile</a></div>`;
    table.querySelectorAll('tr.scene').forEach((tr, i) => {
      tr.classList.toggle('active', i === selected);
      tr.querySelector('button').setAttribute('aria-pressed', String(i === selected));
    });
    if (interaction && mobile.matches) drawer.previousElementSibling.scrollIntoView({ block: 'start' });
  }
  function update() {
    const stages = ['broadMs', 'narrowMs', 'combinedMs'];
    rows.forEach((r, i) => {
      let tr = table.querySelectorAll('tr.scene')[i];
      if (!tr) {
        tr = table.insertRow();
        tr.className = 'scene';
        tr.innerHTML = `<th scope="row"><button><span>${r.id.slice(0, 2)}</span>${names[i]}</button></th><td></td><td></td><td></td>`;
        tr.onclick = () => { selected = i; renderQueue(true); };
      }
      stages.forEach((s, j) => { tr.cells[j + 1].textContent = num(r[s][stat], 3); });
    });
  }
  choose($('stat'), i => { stat = i === 0 ? 'p50' : 'p95'; update(); });
  mobile.addEventListener('change', () => renderQueue());
  update();
  renderQueue();
  gallery(profile, selected);
  map(displacements);
}
