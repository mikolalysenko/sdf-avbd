// The same short lesson in the guide and the live viewer. These are worked
// examples, checked against the GLSL in scripts/collisions/check.mjs.
// They never read the simulation's contact buffers.
const cases = [
  { name: 'Open', gap: 0.3, mu: 0.3, trialN: -1, force: [0, 0, 0], line: 3,
    note: 'Opening by 0.30 mm removes 3 N from the old 2 N load. A contact cannot pull, so return zero for all three components.' },
  { name: 'Stick', gap: -0.2, mu: 0.6, trialN: 4, force: [4, -1.2, -1.6], line: 7,
    note: 'Closing by 0.20 mm adds 2 N of push. The 2 N friction request fits inside the 2.40 N limit, so the full trial force survives.' },
  { name: 'Slide', gap: -0.2, mu: 0.3, trialN: 4, force: [4, -0.72, -0.96], line: 6,
    note: 'The 2 N request exceeds the 1.20 N limit. Scale both components by 1.20 / 2 = 0.60 to keep their direction. Only sliding needs the inverse square root.' },
];
const file = new URL('contact.glsl', import.meta.url);
const root = document.getElementById('solver');
const modal = root instanceof HTMLDialogElement;
const find = selector => root.querySelector(selector);
const num = n => n.toFixed(2).replace('-', '−');

function diagram([, y, z], limit) {
  // In the contact frame, +y is right, +z up. One newton spans 31 units.
  const x = y * 31, v = -z * 31;
  return `<svg viewBox="-100 -100 200 200" aria-hidden="true">
    <circle r="${31 * limit}" fill="#ffe49b0a" stroke="#ffe49b" stroke-dasharray="4 4"/>
    <path d="M-89 0H89 M0 -89V89" stroke="#465d70"/>
    <text x="85" y="-7">y</text><text x="7" y="-83">z</text>
    <path d="M0 0L-37.2 49.6" fill="none" stroke="#a4b6c7" stroke-width="2" stroke-dasharray="3 4"/>
    <circle cx="-37.2" cy="49.6" r="6" fill="#0b1621" stroke="#c1cdda" stroke-width="1.7"/>
    <path d="M0 0L${x} ${v}" stroke="#ffb666" stroke-width="3.5"/>
    <circle r="2.8" fill="white"/>
    <circle cx="${x}" cy="${v}" r="4.3" fill="#ffb666"/>
  </svg>`;
}

function show(i) {
  const { gap, mu, trialN, force, line, note } = cases[i];
  const [N, y, z] = force;
  const limit = mu * N;
  root.dataset.example = cases[i].name;
  root.querySelectorAll('.cases button').forEach((b, j) => b.setAttribute('aria-pressed', i === j));
  root.querySelectorAll('.source .line').forEach((el, j) => el.classList.toggle('active', j + 1 === line));
  find('.input').textContent = `C = (${num(gap)}, 0.30, 0.40) mm`;
  find('.mu').textContent = `μ = ${mu}`;
  find('.trial').textContent = `Trial = (${num(trialN)}, −1.20, −1.60) N`;
  find('.disk').innerHTML = diagram(force, limit);
  find('.pressure').textContent = num(N) + ' N';
  find('.cap').textContent = num(limit) + ' N';
  find('.kept').textContent = num(Math.hypot(y, z)) + ' N';
  find('.answer').textContent = `Final = (${force.map(num).join(', ')}) N`;
  find('.reason').textContent = note;
}

// Keep the file, selectable text and clipboard payload identical.
async function source() {
  const response = await fetch(file);
  if (!response.ok) throw Error('Missing contact.glsl');
  const glsl = (await response.text()).trim();
  const code = find('.source');
  code.textContent = '';
  glsl.split('\n').forEach((text, i) => {
    if (i) code.append('\n');
    const line = document.createElement('span');
    line.className = 'line';
    // Keep parameter types next to their names when a phone wraps a line.
    const parts = text.split(/\b((?:vec3|float) \w+|vec3|if|return|inversesqrt|dot)\b/);
    parts.forEach((part, j) => {
      if (j % 2 === 0) return line.append(part);
      const word = document.createElement('span');
      word.className = /^(if|return)$/.test(part) ? 'keyword' : 'type';
      word.textContent = part;
      line.append(word);
    });
    code.append(line);
  });
  const copy = find('.copy');
  copy.disabled = false;
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(glsl);
      copy.textContent = 'Copied';
    } catch {
      getSelection().selectAllChildren(code);
      copy.textContent = 'Code selected';
    }
    setTimeout(() => { copy.textContent = 'Copy GLSL'; }, 1800);
  };
  root.dataset.loaded = 'true';
  show(cases.findIndex(c => c.name === root.dataset.example));
}

function mount() {
  const measured = modal ? new URL('./?mu=0.3&frame=25#forces', import.meta.url) : '#forces';
  root.innerHTML = `
    <div class="solver-title">
      <h3 id="solver-title">Resolve one contact in GLSL</h3>
      ${modal ? '<button class="close" aria-label="Close solver" autofocus>×</button>' : ''}
    </div>
    <p>Use the SDF contact normal from B to A as <b>x</b> and two perpendicular tangents as <b>y</b> and <b>z</b>.
      <code>F -= k * C</code> opposes closing and slip. Discard any pull, then cap friction at <b>μ</b> times the remaining push.</p>
    <div class="lesson">
      <div class="listing">
        <div class="code-bar"><a href="${file}" download="contact.glsl">contact.glsl ↓</a><button class="copy" aria-live="polite" disabled>Copy GLSL</button></div>
        <pre><code class="source">Loading GLSL…</code></pre>
        <div class="variables">
          <p><code>F</code> Stored force on A (−λ). Start a new contact at zero.</p>
          <p><code>C</code> Corrected gap error (negative for closing), then relative displacement of the sticking points (A − B) along y and z. Move both points with the material.</p>
          <p><code>k</code> One stiffness for x, another shared by y and z.</p>
          <p><code>mu</code> Nonnegative friction coefficient for the pair.</p>
        </div>
      </div>
      <div class="example">
        <div class="cases" role="group" aria-label="Worked contact examples">${cases.map(c => `<button>${c.name}</button>`).join('')}</div>
        <div class="values">
          <div class="disk"></div>
          <div class="forces">
            <div>Normal N <strong class="pressure"></strong></div>
            <div>Trial friction <strong>2.00 N</strong></div>
            <div>Limit μN <strong class="cap"></strong></div>
            <div>Applied friction <strong class="kept"></strong></div>
          </div>
        </div>
        <div class="numbers" aria-live="polite" aria-atomic="true">
          <div class="inputs"><code class="input"></code><code class="mu"></code></div>
          <code class="trial"></code>
          <code class="answer"></code>
          <p class="reason"></p>
        </div>
      </div>
    </div>
    <p class="setup"><b>Worked example.</b> Start with <code>F = (2, 0, 0) N</code> and <code>k = (10, 4, 4) N/mm</code>.
      The dashed circle limits friction. The hollow point shows the trial, the orange point the result.</p>
    <p class="coupling"><b>Inside augmented vertex block descent (AVBD).</b> Rotate <code>F</code> into world space and apply equal and opposite forces at the shared contact point.
      Each body adjusts its pose and free shape modes. Recompute <code>C</code> at the moved anchors and store
      <code>F = contact(F, C, k, mu)</code> for the next sweep.</p>
    <div class="further"><a href="${measured}">See a measured impact</a><a href="https://github.com/mikolalysenko/sdf-avbd/blob/b0a4b7f/src/gpu/wgsl_avbd.js#L3066-L3093">Full WGSL solver ↗</a></div>`;
  root.querySelectorAll('.cases button').forEach((b, i) => b.onclick = () => show(i));
  show(2);
  source().catch(() => { find('.source').textContent = 'GLSL unavailable. Use the file link above to retry.'; });
}

if (modal) {
  const launch = document.getElementById('solver-link');
  launch.onclick = event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (!root.firstElementChild) {
      mount();
      find('.close').onclick = () => root.close();
      root.onclose = () => {
        if (location.hash === '#solver') history.replaceState(history.state, '', location.pathname + location.search);
      };
    }
    root.showModal();
  };
  root.onkeydown = event => event.stopPropagation();
  if (location.hash === '#solver') launch.click();
} else if (root) mount();
