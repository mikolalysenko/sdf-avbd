// view2d.js: drawing and pointer handling shared by the pages. Everything is drawn from the fields themselves:
// an outline is the zero contour of the body's field, carried to the world by the body's material map and pose.

import * as S from './sdf2d.js';

export const COLORS = ['#58a6ff', '#f0883e', '#bc8cff', '#3fb950', '#f778ba', '#e3b341', '#39c5cf', '#ff7b72'];
export const colorOf = (b) => b.color ?? COLORS[Math.max(b.index, 0) % COLORS.length];
export const INK = { bg: '#0d1117', text: '#e6edf3', dim: '#8b949e', line: '#30363d', good: '#3fb950', warn: '#f0883e', bad: '#ff7b72', cell: '#58a6ff' };

export const query = new URLSearchParams(typeof location === 'undefined' ? '' : location.search);
export const num = (key, fallback) => (query.has(key) && Number.isFinite(Number(query.get(key))) ? Number(query.get(key)) : fallback);

// ---------------------------------------------------------------------------------------------------------------
// A canvas that shows a rectangle of the world, y up.
// ---------------------------------------------------------------------------------------------------------------

export function makeView(canvas, bounds) {
  const ctx = canvas.getContext('2d');
  const view = { canvas, ctx, bounds: bounds.slice(), s: 1, ox: 0, oy: 0, dpr: 1, w: 1, h: 1, px: 1 };
  view.setBounds = (b) => { view.bounds = b.slice(); canvas.style.aspectRatio = `${b[2] - b[0]} / ${b[3] - b[1]}`; };
  view.setBounds(bounds);
  view.resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), r = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const [x0, y0, x1, y1] = view.bounds;
    view.s = Math.min(w / (x1 - x0), h / (y1 - y0));
    view.ox = w / 2 - view.s * (x0 + x1) / 2;
    view.oy = h / 2 + view.s * (y0 + y1) / 2;
    Object.assign(view, { dpr, w, h, px: dpr / view.s }); // px: one CSS pixel, in world units
  };
  // start a frame: clear, then draw in world units
  view.begin = () => {
    view.resize();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = INK.bg;
    ctx.fillRect(0, 0, view.w, view.h);
    ctx.setTransform(view.s, 0, 0, -view.s, view.ox, view.oy);
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  };
  view.world = (ev) => {
    const r = canvas.getBoundingClientRect();
    return [((ev.clientX - r.left) * view.dpr - view.ox) / view.s, (view.oy - (ev.clientY - r.top) * view.dpr) / view.s];
  };
  view.visible = () => [-view.ox / view.s, (view.oy - view.h) / view.s, (view.w - view.ox) / view.s, view.oy / view.s];
  view.text = (str, x, y, { color = INK.dim, size = 11, align = 'left', dx = 0, dy = 0 } = {}) => {
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.font = `${size * view.dpr}px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`;
    ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = 'middle';
    ctx.fillText(str, view.ox + view.s * x + dx * view.dpr, view.oy - view.s * y + dy * view.dpr);
    ctx.restore();
  };
  view.line = (x0, y0, x1, y1, color, width = 1, dash = null) => {
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
    ctx.setLineDash(dash ? dash.map((d) => d * view.px) : []);
    ctx.lineWidth = width * view.px; ctx.strokeStyle = color; ctx.stroke(); ctx.setLineDash([]);
  };
  view.dot = (x, y, r, color, ring = null) => {
    ctx.beginPath(); ctx.arc(x, y, r * view.px, 0, 2 * Math.PI);
    if (ring) { ctx.lineWidth = ring * view.px; ctx.strokeStyle = color; ctx.stroke(); } else { ctx.fillStyle = color; ctx.fill(); }
  };
  view.arrow = (x, y, vx, vy, color, width = 1.5) => {
    const l = Math.hypot(vx, vy);
    if (l < 2 * view.px) return;
    const ux = vx / l, uy = vy / l, a = Math.min(6 * view.px, 0.45 * l), tx = x + vx, ty = y + vy;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(tx, ty);
    ctx.moveTo(tx - a * (ux + 0.5 * uy), ty - a * (uy - 0.5 * ux)); ctx.lineTo(tx, ty); ctx.lineTo(tx - a * (ux - 0.5 * uy), ty - a * (uy + 0.5 * ux));
    ctx.lineWidth = width * view.px; ctx.strokeStyle = color; ctx.stroke();
  };
  return view;
}

// ---------------------------------------------------------------------------------------------------------------
// Contours of a function on a grid (marching squares), joined into loops. With `closed`, the rim of the grid counts
// as outside, so a shape that runs off the grid still gives loops that can be filled.
// ---------------------------------------------------------------------------------------------------------------

export function contours(f, [x0, y0, x1, y1], nx, ny, level = 0, closed = false) {
  const dx = (x1 - x0) / nx, dy = (y1 - y0) / ny, W = nx + 1, v = new Float64Array(W * (ny + 1));
  for (let j = 0; j <= ny; j++) {
    for (let i = 0; i <= nx; i++) {
      const rim = closed && (i === 0 || j === 0 || i === nx || j === ny);
      v[j * W + i] = rim ? Math.max(dx, dy) : f(x0 + i * dx, y0 + j * dy) - level;
    }
  }
  const pts = new Map(), link = new Map();
  const hKey = (i, j) => 2 * (j * W + i), vKey = (i, j) => 2 * (j * W + i) + 1;
  const point = (key, i0, j0, i1, j1) => {
    if (!pts.has(key)) {
      const p = v[j0 * W + i0], q = v[j1 * W + i1], t = p / (p - q);
      pts.set(key, [x0 + (i0 + t * (i1 - i0)) * dx, y0 + (j0 + t * (j1 - j0)) * dy]);
    }
    return key;
  };
  const join = (a, b) => {
    if (!link.has(a)) link.set(a, []);
    if (!link.has(b)) link.set(b, []);
    link.get(a).push(b); link.get(b).push(a);
  };
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const a = v[j * W + i], b = v[j * W + i + 1], c = v[(j + 1) * W + i + 1], d = v[(j + 1) * W + i];
      const code = (a < 0 ? 1 : 0) | (b < 0 ? 2 : 0) | (c < 0 ? 4 : 0) | (d < 0 ? 8 : 0);
      if (code === 0 || code === 15) continue;
      const B = () => point(hKey(i, j), i, j, i + 1, j), T = () => point(hKey(i, j + 1), i, j + 1, i + 1, j + 1);
      const L = () => point(vKey(i, j), i, j, i, j + 1), R = () => point(vKey(i + 1, j), i + 1, j, i + 1, j + 1);
      const mid = a + b + c + d < 0;
      switch (code) {
        case 1: case 14: join(L(), B()); break;
        case 2: case 13: join(B(), R()); break;
        case 4: case 11: join(R(), T()); break;
        case 8: case 7: join(T(), L()); break;
        case 3: case 12: join(L(), R()); break;
        case 6: case 9: join(B(), T()); break;
        case 5: if (mid) { join(B(), R()); join(T(), L()); } else { join(L(), B()); join(R(), T()); } break;
        default: if (mid) { join(L(), B()); join(R(), T()); } else { join(B(), R()); join(T(), L()); } // 10
      }
    }
  }
  const seen = new Set(), loops = [];
  for (const start of link.keys()) {
    if (seen.has(start)) continue;
    const loop = [];
    let prev = -1, cur = start;
    while (cur !== undefined && !seen.has(cur)) {
      seen.add(cur); loop.push(pts.get(cur));
      const nb = link.get(cur), next = nb[0] !== prev ? nb[0] : nb[1];
      prev = cur; cur = next;
    }
    if (loop.length > 2) loops.push(loop);
  }
  return loops;
}

// The outline of a body in its own material space. Cached, unless the field itself changes in time.
const outlines = new WeakMap();

export function restLoops(b, view, level = 0) {
  const sh = b.shape, key = `${level}|${b.finite ? '' : view.bounds.join(',')}`;
  let entry = outlines.get(b);
  if (!entry) outlines.set(b, (entry = new Map()));
  if (!sh.animated && entry.has(key)) return entry.get(key);
  let loops;
  if (b.finite) {
    const bd = sh.bound, pad = 0.04 * Math.max(bd[2] - bd[0], bd[3] - bd[1]) + Math.max(level, 0);
    const box = [bd[0] - pad, bd[1] - pad, bd[2] + pad, bd[3] + pad], n = sh.animated ? 90 : 150;
    const w = box[2] - box[0], h = box[3] - box[1], nx = Math.max(12, Math.round(n * w / Math.max(w, h))), ny = Math.max(12, Math.round(n * h / Math.max(w, h)));
    loops = contours((x, y) => sh(x, y, b.t1), box, nx, ny, level);
  } else {
    // an unbounded shape (the ground) is fixed where it was made: contour the part of it in view
    const vb = view.bounds, w = vb[2] - vb[0], h = vb[3] - vb[1], box = [vb[0] - 0.3 * w, vb[1] - 0.6 * h, vb[2] + 0.3 * w, vb[3] + 0.6 * h];
    const nx = sh.animated ? 260 : 420, ny = Math.max(40, Math.round(nx * (box[3] - box[1]) / (box[2] - box[0])));
    loops = contours((x, y) => sh(x, y, b.t1), box, nx, ny, level, true);
  }
  if (!sh.animated) entry.set(key, loops);
  return loops;
}

const P = [0, 0];

function tracePath(view, b, loops) {
  const { ctx } = view;
  ctx.beginPath();
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      S.place(b, loop[i][0], loop[i][1], P);
      if (i) ctx.lineTo(P[0], P[1]); else ctx.moveTo(P[0], P[1]);
    }
    ctx.closePath();
  }
}

export function drawBody(view, b, { color = colorOf(b), fill = null, width = 1.5, mark = true, alpha = 0.2 } = {}) {
  const { ctx } = view;
  tracePath(view, b, restLoops(b, view));
  ctx.globalAlpha = fill ? 1 : alpha;
  ctx.fillStyle = fill ?? color;
  ctx.fill('evenodd');
  ctx.globalAlpha = 1;
  ctx.lineWidth = width * view.px; ctx.strokeStyle = color; ctx.stroke();
  if (mark && !b.fixed) {
    // a spoke from the centre of mass, so that turning shows on round shapes
    const c = b.st1.ybar, r = 0.45 * b.scale;
    S.place(b, c[0], c[1], P);
    const cx = P[0], cy = P[1];
    S.place(b, c[0] + r, c[1], P);
    view.line(cx, cy, P[0], P[1], color, 1);
    view.dot(cx, cy, 1.6, color);
  }
}

// Level sets of a body's field outside its surface: the picture of "a shape is a function".
export function drawLevels(view, b, { step, count = 5, color = colorOf(b) } = {}) {
  const { ctx } = view;
  for (let k = 1; k <= count; k++) {
    tracePath(view, b, restLoops(b, view, k * step));
    ctx.globalAlpha = 0.34 * (1 - (k - 1) / count);
    ctx.lineWidth = view.px; ctx.strokeStyle = color; ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

// Lines of constant material coordinate inside a body: they move with the material, so they show the map at work.
const grids = new WeakMap();

export function drawMaterial(view, b, spacing, color = colorOf(b)) {
  let lines = grids.get(b);
  if (!lines) {
    lines = [];
    const bd = b.shape.bound, n = 64;
    for (const axis of [0, 1]) {
      const lo = bd[axis], hi = bd[axis + 2], o0 = bd[1 - axis], o1 = bd[3 - axis];
      for (let c = Math.ceil(lo / spacing) * spacing; c <= hi; c += spacing) {
        let run = null;
        for (let i = 0; i <= n; i++) {
          const o = o0 + (o1 - o0) * i / n, X = axis ? [o, c] : [c, o];
          if (b.shape(X[0], X[1], 0) < 0) { if (!run) lines.push((run = [])); run.push(X); } else run = null;
        }
      }
    }
    grids.set(b, lines);
  }
  const { ctx } = view;
  ctx.beginPath();
  for (const line of lines) {
    line.forEach((X, i) => { S.place(b, X[0], X[1], P); if (i) ctx.lineTo(P[0], P[1]); else ctx.moveTo(P[0], P[1]); });
  }
  ctx.globalAlpha = 0.45; ctx.lineWidth = view.px; ctx.strokeStyle = color; ctx.stroke(); ctx.globalAlpha = 1;
}

// A contact row: its two material points where they are now, and the force it carries on body A.
const QA = [0, 0], QB = [0, 0];

export function rowPoints(w) {
  S.place(w.A, w.XA[0], w.XA[1], QA);
  S.place(w.B, w.XB[0], w.XB[1], QB);
  return [QA, QB];
}

export function drawRows(view, world, { forceScale = 0.05, anchors = false } = {}) {
  for (const w of world.rows) {
    const [a, b] = rowPoints(w), on = w.lam < 0, color = !on ? INK.dim : w.stick || w.mu === 0 ? INK.good : INK.warn;
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    if (on) {
      // force on B, drawn from the contact: normal part along -n, friction along the tangent t = (-ny, nx)
      const fx = w.lam * w.nx + w.lamT * -w.ny, fy = w.lam * w.ny + w.lamT * w.nx;
      view.arrow(mx, my, fx * forceScale, fy * forceScale, color, 1.6);
    }
    view.dot(mx, my, on ? 2.6 : 1.8, color);
    if (anchors && on && w.mu > 0) {
      S.place(w.A, w.XAs[0], w.XAs[1], QA); S.place(w.B, w.XBs[0], w.XBs[1], QB);
      view.dot(QA[0], QA[1], 3.4, INK.text, 1); view.dot(QB[0], QB[1], 2.2, INK.text, 1);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Pointer, loop and controls.
// ---------------------------------------------------------------------------------------------------------------

// The dynamic body under a world point, if any (the one the point is deepest inside, with a few pixels of slack).
export function bodyAt(view, world, x, y) {
  let best = null, depth = 6 * view.px;
  for (const b of world.bodies) {
    if (b.fixed) continue;
    const f = S.pick(b, x, y).f;
    if (f < depth) { depth = f; best = b; }
  }
  return best;
}

export function drag(view, { down, move, up }) {
  const c = view.canvas;
  let active = false;
  c.addEventListener('pointerdown', (e) => {
    const p = view.world(e);
    if (down(p[0], p[1], e) === false) return;
    active = true; c.setPointerCapture(e.pointerId); e.preventDefault();
  });
  c.addEventListener('pointermove', (e) => { if (active) { const p = view.world(e); move(p[0], p[1], e); } });
  const end = (e) => { if (active) { active = false; if (up) up(e); } };
  c.addEventListener('pointerup', end);
  c.addEventListener('pointercancel', end);
}

// Hold a body by the pointer through the solver's own grab row.
export function grabWithPointer(view, getWorld, onChange) {
  drag(view, {
    down: (x, y) => {
      const world = getWorld(), b = bodyAt(view, world, x, y);
      if (!b) return false;
      S.grabBody(world, b, x, y);
      if (onChange) onChange(b);
      return true;
    },
    move: (x, y) => { const g = getWorld().grab; if (g) { g.tx = x; g.ty = y; } },
    up: () => { getWorld().grab = null; if (onChange) onChange(null); },
  });
}

export function drawGrab(view, world) {
  const g = world.grab;
  if (!g) return;
  S.place(g.body, g.X[0], g.X[1], P);
  view.line(P[0], P[1], g.tx, g.ty, INK.text, 1, [4, 4]);
  view.dot(P[0], P[1], 3, INK.text); view.dot(g.tx, g.ty, 4, INK.text, 1.2);
}

// Fixed time step: simulated time advances by whole steps of h, a few per frame. `window.sim` lets a script that
// drives the page read simulated time instead of trusting the wall clock.
export function loop({ h, step, draw, paused = () => false, maxSteps = 8 }) {
  let last = performance.now(), acc = 0;
  const frame = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!paused()) {
      acc += dt;
      let n = 0;
      while (acc >= h && n < maxSteps) { step(); acc -= h; n++; }
      if (n === maxSteps) acc = 0; // a slow frame slows the scene down; it never makes it jump
    }
    draw();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

// <input type=range id=...> with an <output for=...> beside it.
export function slider(id, onInput, format = (v) => String(v)) {
  const el = document.getElementById(id), out = document.querySelector(`output[for="${id}"]`);
  const read = () => Number(el.value);
  const show = () => { if (out) out.textContent = format(read()); };
  if (query.has(id)) el.value = query.get(id);
  el.addEventListener('input', () => { show(); onInput(read()); });
  show();
  return { el, get value() { return read(); }, set: (v) => { el.value = v; show(); } };
}

export function toggle(id, onChange) {
  const el = document.getElementById(id);
  if (query.has(id)) el.checked = query.get(id) !== '0';
  el.addEventListener('change', () => onChange(el.checked));
  return { el, get on() { return el.checked; } };
}

export function choice(id, options, onChange) {
  const el = document.getElementById(id);
  for (const o of options) { const op = document.createElement('option'); op.value = o; op.textContent = o; el.append(op); }
  if (query.has(id) && options.includes(query.get(id))) el.value = query.get(id);
  el.addEventListener('change', () => onChange(el.value));
  return { el, get value() { return el.value; }, set: (v) => { el.value = v; } };
}

export const fmt = {
  mm: (v) => `${(v * 1e3).toFixed(Math.abs(v) < 1e-3 ? 2 : 1)} mm`,
  sci: (v) => (v === 0 ? '0' : v.toExponential(1)),
};
