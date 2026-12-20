// Drawing helpers for the recorded measurements. All force and contact
// calculations live in WGSL. A side view drops y only when placing a mark.
export const $ = id => document.getElementById(id);
export const colors = { blue: '#81bcff', orange: '#ffac77', n: '#50e4ca', t: '#ffb666',
  ink: '#f1f5fa', faint: '#9eafbf', grid: '#3e5669', lime: '#ffe49b', bg: '#0b1621' };
export const num = (x, digits = 2) => {
  const v = Math.abs(x) < 0.5 * 10 ** -digits ? 0 : x;
  return v.toFixed(digits).replace('-', '−');
};
export const mm = (x, digits = 2) => num(x * 1000, digits);
export const item = (term, value, key = '') => `<div><dt>${term}</dt><dd class="${key}">${value}</dd></div>`;
export const label = (x, y, text, color = colors.faint, anchor = 'start', style = 'back') =>
  `<text class="${style}" x="${x}" y="${y}" fill="${color}" text-anchor="${anchor}">${text}</text>`;
export const line = (x, y, X, Y, color = colors.grid, width = 1.4, dash = '') =>
  `<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-dasharray="${dash || 'none'}"/>`;
export const dot = (x, y, r = 4, fill = colors.ink, stroke = colors.bg, width = 2) =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
export function arrow(x, y, dx, dy, color, width = 3, dash = '') {
  const length = Math.hypot(dx, dy);
  if (length < 1.5) return '';
  const head = Math.min(width * 3.8, length * .55);
  return `<g transform="translate(${x} ${y}) rotate(${Math.atan2(dy, dx) * 180 / Math.PI})">` +
    line(0, 0, length - head * .8, 0, color, width, dash) +
    `<path fill="${color}" d="M${length} 0 l${-head} ${.46 * head} v${-.92 * head} Z"/></g>`;
}
export function background(key, w = 640, h = 414) {
  return `<defs>
    <pattern id="${key}-grid" x="0" y="0" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M32 0H0V32" fill="none" stroke="#37516b" stroke-width="1" opacity=".35"/>
    </pattern>
    <radialGradient id="${key}-a" cx="38%" cy="30%" r="80%">
      <stop offset="0" stop-color="#275f94"/><stop offset=".72" stop-color="#17416b"/><stop offset="1" stop-color="#142e4b"/>
    </radialGradient>
    <linearGradient id="${key}-b" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0" stop-color="#73391e"/><stop offset="1" stop-color="#2d211e"/>
    </linearGradient>
    <pattern id="${key}-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(32)">
      <path d="M0 0V9" stroke="#ffd0a8" stroke-width="1.5" opacity=".28"/>
    </pattern>
  </defs><rect width="${w}" height="${h}" fill="url(#${key}-grid)"/>`;
}
export function pressed(root, selected) {
  root.querySelectorAll('button').forEach((btn, i) => btn.setAttribute('aria-pressed', String(i === selected)));
}
export function choose(root, callback) {
  [...root.querySelectorAll('button')].forEach((btn, i) => btn.addEventListener('click', () => {
    pressed(root, i);
    callback(i, btn);
  }));
}

// One user-initiated playback at a time. Always display whole recorded frames.
let activePause;
export function timeline(root, { count, initial, frameSeconds, speed, title, stamp, paint }) {
  root.innerHTML = `<button aria-label="Play ${title}">Play</button>
    <input type="range" min="0" step="1" max="${count - 1}" value="${initial}" aria-label="${title} time">
    <output></output>`;
  const play = root.querySelector('button'), slider = root.querySelector('input'), time = root.querySelector('output');
  let index = initial, handle = 0;
  const render = () => {
    slider.value = index;
    time.textContent = stamp(index);
    slider.setAttribute('aria-valuetext', time.textContent);
    paint(index);
  };
  function pause() {
    if (handle) cancelAnimationFrame(handle);
    handle = 0;
    play.textContent = 'Play';
    play.setAttribute('aria-label', 'Play ' + title);
    if (activePause === pause) activePause = null;
  }
  function go(i) {
    pause();
    index = Math.min(count - 1, Math.max(0, Math.round(i)));
    render();
  }
  slider.addEventListener('input', () => go(Number(slider.value)));
  play.addEventListener('click', () => {
    if (handle) return pause();
    activePause?.();
    activePause = pause;
    if (index === count - 1) index = 0;
    const from = index, start = performance.now();
    play.textContent = 'Pause';
    play.setAttribute('aria-label', 'Pause ' + title);
    render();
    function animate(now) {
      const i = from + Math.floor(Math.max(0, now - start) * speed / (1000 * frameSeconds));
      if (i >= count - 1) return go(count - 1);
      if (i !== index) { index = i; render(); }
      handle = requestAnimationFrame(animate);
    }
    handle = requestAnimationFrame(animate);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  render();
  return { go, update: render, pause };
}
