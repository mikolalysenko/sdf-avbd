// sdf2d.js: a two-dimensional, CPU, double-precision reduction of the engine, written to be read.
//
// The same ideas in the same order as the GPU engine under src/gpu, with the machinery taken away:
//
//   fields    a shape is a function f(X, t) that is negative inside; shapes combine with min and max. A body is a
//             field, a pose, and optionally a material map that deforms it.
//   contact   one search serves every pair of fields: two probes to reject, a branch and bound on
//             T = 2 max(dA, dB), a polish on a mollified field, and witnesses carried as pairs of material points.
//   solver    augmented vertex block descent: one small linear solve per body, a multiplier and a stiffness per row,
//             friction between material anchors, and a correction of old overlap that adds no velocity.
//
// No function here knows which two shapes it is looking at. What the engine does beyond this file (the swept guard
// for thin walls, joints, free elastic coordinates, colouring, everything about scale) is listed in index.html.
// This file touches no DOM, so the pages and the Node test (test/principles2d.test.js) run the same code.
//
// Where it departs from the engine on purpose:
//   - bodies are swept one after another in double precision; the engine sweeps colours of bodies in parallel in f32;
//   - a row's stiffness is fixed. The engine raises it while a row is violated and lets it decay; swept
//     sequentially with these few rows that schedule made tall stacks ring, and the multipliers alone are enough;
//   - multipliers are carried whole from step to step; the engine keeps a fraction;
//   - no islands: the engine also projects each island's momentum and caps its energy after the solve.
// What a stack then costs is plain to see on the solver page: the sweeps needed grow with its height and with the
// ratio of the masses in it.

const INF = Infinity;
const { abs, min, max, hypot, sqrt, cos, sin, exp } = Math;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

// ---------------------------------------------------------------------------------------------------------------
// Fields. f(x, y, t, g) returns the value at a point of the shape's own space and, when g is given, writes the
// gradient to g[0], g[1]. Each carries a bounding box, a Lipschitz bound (1 for a true distance) and whether it
// depends on time.
// ---------------------------------------------------------------------------------------------------------------

function field(fn, bound, lip = 1, animated = false) {
  fn.bound = bound;
  fn.lip = lip;
  fn.animated = animated;
  return fn;
}

const hull = (fs) => fs.reduce((b, f) => [min(b[0], f.bound[0]), min(b[1], f.bound[1]), max(b[2], f.bound[2]), max(b[3], f.bound[3])], [INF, INF, -INF, -INF]);
const overlap = (fs) => fs.reduce((b, f) => [max(b[0], f.bound[0]), max(b[1], f.bound[1]), min(b[2], f.bound[2]), min(b[3], f.bound[3])], [-INF, -INF, INF, INF]);
const grow = (b, r) => [b[0] - r, b[1] - r, b[2] + r, b[3] + r];
const maxLip = (fs) => fs.reduce((l, f) => max(l, f.lip), 1);
const anyAnimated = (fs) => fs.some((f) => f.animated);

export function circle(r) {
  return field((x, y, t, g) => {
    const l = hypot(x, y);
    if (g) { g[0] = l > 1e-12 ? x / l : 1; g[1] = l > 1e-12 ? y / l : 0; }
    return l - r;
  }, [-r, -r, r, r]);
}

// A box of half-sizes hx, hy with corners rounded by r.
export function box(hx, hy, r = 0) {
  const bx = hx - r, by = hy - r;
  return field((x, y, t, g) => {
    const qx = abs(x) - bx, qy = abs(y) - by, sx = x < 0 ? -1 : 1, sy = y < 0 ? -1 : 1;
    if (qx > 0 && qy > 0) {
      const l = hypot(qx, qy);
      if (g) { g[0] = sx * qx / l; g[1] = sy * qy / l; }
      return l - r;
    }
    if (qx > qy) { if (g) { g[0] = sx; g[1] = 0; } return qx - r; }
    if (g) { g[0] = 0; g[1] = sy; }
    return qy - r;
  }, [-hx, -hy, hx, hy]);
}

// Everything on the side of a line that its normal (nx, ny) points away from: n . p <= c.
export function halfPlane(nx, ny, c = 0) {
  const l = hypot(nx, ny);
  nx /= l; ny /= l;
  return field((x, y, t, g) => {
    if (g) { g[0] = nx; g[1] = ny; }
    return nx * x + ny * y - c;
  }, [-INF, -INF, INF, INF]);
}

// A segment from (-hx, 0) to (hx, 0) thickened by r.
export function capsule(hx, r) {
  return field((x, y, t, g) => {
    const dx = x - clamp(x, -hx, hx), l = hypot(dx, y);
    if (g) { g[0] = l > 1e-12 ? dx / l : 0; g[1] = l > 1e-12 ? y / l : 1; }
    return l - r;
  }, [-hx - r, -r, hx + r, r]);
}

export function union(...fs) {
  const tmp = [0, 0];
  return field((x, y, t, g) => {
    let best = INF;
    for (const f of fs) {
      const v = f(x, y, t, g && tmp);
      if (v < best) { best = v; if (g) { g[0] = tmp[0]; g[1] = tmp[1]; } }
    }
    return best;
  }, hull(fs), maxLip(fs), anyAnimated(fs));
}

export function intersect(...fs) {
  const tmp = [0, 0];
  return field((x, y, t, g) => {
    let best = -INF;
    for (const f of fs) {
      const v = f(x, y, t, g && tmp);
      if (v > best) { best = v; if (g) { g[0] = tmp[0]; g[1] = tmp[1]; } }
    }
    return best;
  }, overlap(fs), maxLip(fs), anyAnimated(fs));
}

// a with b cut out of it.
export function subtract(a, b) {
  const tmp = [0, 0];
  return field((x, y, t, g) => {
    const va = a(x, y, t, g), vb = -b(x, y, t, g && tmp);
    if (vb > va) { if (g) { g[0] = -tmp[0]; g[1] = -tmp[1]; } return vb; }
    return va;
  }, a.bound, max(a.lip, b.lip), a.animated || b.animated);
}

// Union with the crease between the two blended over a width k. The result is no longer a distance (its slope
// drops below 1 in the blend), which is why contact uses f / |grad f| and not f.
export function smoothUnion(a, b, k) {
  const ga = [0, 0], gb = [0, 0];
  return field((x, y, t, g) => {
    const va = a(x, y, t, g && ga), vb = b(x, y, t, g && gb);
    const h = clamp(0.5 + 0.5 * (vb - va) / k, 0, 1);
    if (g) { g[0] = gb[0] + (ga[0] - gb[0]) * h; g[1] = gb[1] + (ga[1] - gb[1]) * h; }
    return vb + (va - vb) * h - k * h * (1 - h);
  }, hull([a, b]), max(a.lip, b.lip), a.animated || b.animated);
}

// The surface pushed outward by r.
export function round(f, r) {
  return field((x, y, t, g) => f(x, y, t, g) - r, grow(f.bound, r), f.lip, f.animated);
}

// The surface alone, thickened to a wall of half-width w.
export function shell(f, w) {
  return field((x, y, t, g) => {
    const v = f(x, y, t, g);
    if (v < 0 && g) { g[0] = -g[0]; g[1] = -g[1]; }
    return abs(v) - w;
  }, grow(f.bound, w), f.lip, f.animated);
}

export function move(f, dx, dy) {
  const b = f.bound;
  return field((x, y, t, g) => f(x - dx, y - dy, t, g), [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy], f.lip, f.animated);
}

// A shape that slides along a path (t) => [dx, dy] inside its body: the field changes while the material it is
// cut from or added to stays where it is. `bound` must cover the whole sweep.
export function slide(f, path, bound) {
  return field((x, y, t, g) => { const d = path(t); return f(x - d[0], y - d[1], t, g); }, bound, f.lip, true);
}

export function turn(f, angle) {
  const c = cos(angle), s = sin(angle), b = f.bound;
  let bound = b;
  if (b.every(Number.isFinite)) {
    const xs = [b[0], b[2], b[0], b[2]].map((x, i) => c * x - s * (i < 2 ? b[1] : b[3]));
    const ys = [b[0], b[2], b[0], b[2]].map((x, i) => s * x + c * (i < 2 ? b[1] : b[3]));
    bound = [min(...xs), min(...ys), max(...xs), max(...ys)];
  } else if (angle !== 0) {
    bound = [-INF, -INF, INF, INF];
  }
  return field((x, y, t, g) => {
    const v = f(c * x + s * y, -s * x + c * y, t, g);
    if (g) { const gx = g[0], gy = g[1]; g[0] = c * gx - s * gy; g[1] = s * gx + c * gy; }
    return v;
  }, bound, f.lip, f.animated);
}

// A formula and not a distance: r - R (1 + amp cos(n phi)), a disc with n lobes. Its slope exceeds 1 on the flanks
// of the lobes, so it declares a bound on that slope; the search divides by it and everything else works unchanged.
// (The bound holds on and outside the surface. Near the centre the slope has no bound, and it does not matter:
// the search only ever divides positive values.)
export function lobed(R, amp, n) {
  const lip = sqrt(1 + (amp * n / (1 - amp)) ** 2), ro = R * (1 + amp);
  return field((x, y, t, g) => {
    const r = max(hypot(x, y), 1e-9), ph = Math.atan2(y, x);
    if (g) {
      const dph = R * amp * n * sin(n * ph) / (r * r);
      g[0] = x / r - dph * y; g[1] = y / r + dph * x;
    }
    return r - R * (1 + amp * cos(n * ph));
  }, [-ro, -ro, ro, ro], lip);
}

// ---------------------------------------------------------------------------------------------------------------
// Bodies. A material point X of the shape sits at  x = c + R(a) (Phi(X, s) - ybar)  in the world, where c is the
// centre of mass, a the angle, and Phi the material map: the identity for a rigid body, otherwise
//
//   Phi(X, s) = diag(exp(sum s_k g_k)) X + sum s_k c_k trig(k_k . X + phase_k)
//
// with each coordinate s_k(t) driven by a program. ybar(s) is the centre of mass of the deformed shape, so driving
// a coordinate can never move the centre of mass by itself: only contact can.
// ---------------------------------------------------------------------------------------------------------------

const QUAD_N = 56; // quadrature cells along the longer side of the bounding box

export function makeBody(spec) {
  const shape = spec.shape, bd = shape.bound;
  const modes = (spec.modes ?? []).map((m, index) => ({ phase: 0, ...m, index }));
  const b = {
    name: spec.name ?? '', color: spec.color, shape, fixed: !!spec.fixed, mu: spec.mu ?? 0.5,
    x: 0, y: 0, a: spec.angle ?? 0, vx: spec.vx ?? 0, vy: spec.vy ?? 0, w: spec.w ?? 0,
    pvx: spec.vx ?? 0, pvy: spec.vy ?? 0, fall: 1,
    modes, trig: modes.filter((m) => m.kind === 'trig'), deforms: modes.length > 0,
    animated: modes.length > 0 || shape.animated, finite: bd.every(Number.isFinite),
    flowHint: spec.surfaceSpeed ?? 0, rows: [], index: -1,
  };
  if (!b.finite) {
    if (!b.fixed || b.deforms) throw new Error('an unbounded shape must be fixed and rigid');
    Object.assign(b, { mass: INF, inertia: INF, invMass: 0, invInertia: 0, radius: INF, scale: spec.scale ?? INF, hs: 0 });
    b.st0 = b.st1 = { t: 0, s: [], ax: 1, ay: 1, ybar: [0, 0], inertia: INF, radius: INF, lip: 1, hs: 0, flow: 0 };
  } else {
    // quadrature over the rest shape: cell centres weighted by how much of the cell is inside
    const bw = bd[2] - bd[0], bh = bd[3] - bd[1], nx = max(8, Math.round(QUAD_N * bw / max(bw, bh))), ny = max(8, Math.round(QUAD_N * bh / max(bw, bh)));
    const cx = bw / nx, cy = bh / ny, cell = max(cx, cy), pts = [], wts = [];
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const X = bd[0] + (i + 0.5) * cx, Y = bd[1] + (j + 0.5) * cy, cover = clamp(0.5 - shape(X, Y, 0) / min(cx, cy), 0, 1);
        if (cover > 0) { pts.push(X, Y); wts.push(cover); }
      }
    }
    b.quad = Float64Array.from(pts);
    b.weight = Float64Array.from(wts);
    b.cell = cell;
    b.area = wts.reduce((s, w) => s + w, 0) * cx * cy;
    b.mass = spec.mass ?? (spec.density ?? 1) * b.area;
    b.st0 = b.st1 = shapeState(b, 0, null, 1);
    b.inertia = b.st0.inertia;
    b.hs = 0;
    b.invMass = b.fixed ? 0 : 1 / b.mass;
    b.invInertia = b.fixed ? 0 : 1 / b.inertia;
    b.radius = b.st0.radius;
    b.scale = spec.scale ?? min(bd[2] - bd[0], bd[3] - bd[1]) / 2;
  }
  // the pose given in the spec places the shape's own origin; the body stores its centre of mass
  const c = cos(b.a), s = sin(b.a), yb = b.st0.ybar;
  b.x = (spec.x ?? 0) + c * yb[0] - s * yb[1];
  b.y = (spec.y ?? 0) + s * yb[0] + c * yb[1];
  b.c = c; b.s = s;
  beginStep(b, 0, 0);
  return b;
}

function phi(b, st, X0, X1, out) {
  let y0 = st.ax * X0, y1 = st.ay * X1;
  for (const m of b.trig) {
    const a = m.k[0] * X0 + m.k[1] * X1 + m.phase, v = st.s[m.index] * (m.fn === 'sin' ? sin(a) : cos(a));
    y0 += v * m.c[0]; y1 += v * m.c[1];
  }
  out[0] = y0; out[1] = y1;
}

// F = dPhi/dX, as [F00, F01, F10, F11].
function defGrad(b, st, X0, X1, F) {
  F[0] = st.ax; F[1] = 0; F[2] = 0; F[3] = st.ay;
  for (const m of b.trig) {
    const a = m.k[0] * X0 + m.k[1] * X1 + m.phase, d = st.s[m.index] * (m.fn === 'sin' ? cos(a) : -sin(a));
    F[0] += d * m.c[0] * m.k[0]; F[1] += d * m.c[0] * m.k[1];
    F[2] += d * m.c[1] * m.k[0]; F[3] += d * m.c[1] * m.k[1];
  }
}

const PH = [0, 0], FM = [1, 0, 0, 1];

// X with Phi(X) = Y: closed form for a stretch, a few Newton steps otherwise.
function phiInverse(b, st, Y0, Y1, out) {
  let X0 = Y0 / st.ax, X1 = Y1 / st.ay;
  if (b.trig.length) {
    for (let it = 0; it < 8; it++) {
      phi(b, st, X0, X1, PH);
      const r0 = PH[0] - Y0, r1 = PH[1] - Y1;
      if (r0 * r0 + r1 * r1 < 1e-24) break;
      defGrad(b, st, X0, X1, FM);
      const det = FM[0] * FM[3] - FM[1] * FM[2];
      X0 -= (FM[3] * r0 - FM[1] * r1) / det;
      X1 -= (-FM[2] * r0 + FM[0] * r1) / det;
    }
  }
  out[0] = X0; out[1] = X1;
}

// Everything about a body's shape at one time: its coordinates, centre of mass, inertia, reach, how much the map
// can steepen the field, and (given the state one step earlier) the angular momentum and speed of the driven flow.
function shapeState(b, t, prev, h) {
  const st = { t, s: b.modes.map((m) => m.s(t)), ax: 1, ay: 1, ybar: [0, 0], inertia: 0, radius: 0, lip: 1, hs: 0, flow: 0, r: null };
  let ex = 0, ey = 0;
  for (const m of b.modes) if (m.kind === 'stretch') { ex += st.s[m.index] * m.g[0]; ey += st.s[m.index] * m.g[1]; }
  st.ax = exp(ex); st.ay = exp(ey);
  const q = b.quad, wq = b.weight, N = wq.length, r = new Float64Array(2 * N), o = [0, 0], F = [1, 0, 0, 1];
  let sw = 0, sx = 0, sy = 0;
  for (let i = 0; i < N; i++) {
    phi(b, st, q[2 * i], q[2 * i + 1], o);
    r[2 * i] = o[0]; r[2 * i + 1] = o[1];
    sw += wq[i]; sx += wq[i] * o[0]; sy += wq[i] * o[1];
  }
  st.ybar = [sx / sw, sy / sw];
  let I = 0, R2 = 0, H = 0, flow2 = 0, sMin = min(st.ax, st.ay);
  for (let i = 0; i < N; i++) {
    const rx = (r[2 * i] -= st.ybar[0]), ry = (r[2 * i + 1] -= st.ybar[1]);
    I += wq[i] * (rx * rx + ry * ry);
    R2 = max(R2, rx * rx + ry * ry);
    if (prev) {
      const dx = rx - prev.r[2 * i], dy = ry - prev.r[2 * i + 1];
      H += wq[i] * (prev.r[2 * i] * dy - prev.r[2 * i + 1] * dx);
      flow2 = max(flow2, dx * dx + dy * dy);
    }
    if (b.trig.length) {
      defGrad(b, st, q[2 * i], q[2 * i + 1], F);
      const S = (F[0] * F[0] + F[1] * F[1] + F[2] * F[2] + F[3] * F[3]) / 2, det = F[0] * F[3] - F[1] * F[2];
      sMin = min(sMin, sqrt(max(S - sqrt(max(S * S - det * det, 0)), 1e-12)));
    }
  }
  st.inertia = b.mass * I / sw;
  st.radius = sqrt(R2) + b.cell;
  st.lip = 1 / sMin;
  st.hs = prev ? b.mass * H / (sw * h) : 0;
  st.flow = prev ? sqrt(flow2) / h : 0;
  st.r = r;
  return st;
}

// Fix the start-of-step pose and the shape at both ends of the step [t0, t1]. Contact is found at the start; the
// solve moves the pose and uses the end-of-step shape.
export function beginStep(b, t0, t1) {
  b.x0 = b.x; b.y0 = b.y; b.a0 = b.a; b.c0 = cos(b.a); b.s0 = sin(b.a); b.t0 = t0; b.t1 = t1;
  if (b.deforms) {
    b.st0 = b.st1.t === t0 ? b.st1 : shapeState(b, t0, null, 1);
    b.st1 = t1 === t0 ? b.st0 : shapeState(b, t1, b.st0, t1 - t0);
    b.radius = max(b.st0.radius, b.st1.radius);
  }
  b.lip = b.shape.lip * b.st0.lip;
  b.flow = b.deforms ? b.st1.flow : b.flowHint;
  // world bounding box at the start pose
  if (!b.finite) {
    b.box = [-INF, -INF, INF, INF];
  } else if (b.deforms) {
    b.box = [b.x - b.radius, b.y - b.radius, b.x + b.radius, b.y + b.radius];
  } else {
    const bd = b.shape.bound, yb = b.st0.ybar, c = b.c0, s = b.s0;
    const hx = (bd[2] - bd[0]) / 2, hy = (bd[3] - bd[1]) / 2, mx = (bd[0] + bd[2]) / 2 - yb[0], my = (bd[1] + bd[3]) / 2 - yb[1];
    const cx = b.x + c * mx - s * my, cy = b.y + s * mx + c * my, ex = abs(c) * hx + abs(s) * hy, ey = abs(s) * hx + abs(c) * hy;
    b.box = [cx - ex, cy - ey, cx + ex, cy + ey];
  }
}

// World point -> material point, and back, at the start of the step.
export function toRest(b, px, py, out) {
  const dx = px - b.x0, dy = py - b.y0, yb = b.st0.ybar;
  const l0 = b.c0 * dx + b.s0 * dy + yb[0], l1 = -b.s0 * dx + b.c0 * dy + yb[1];
  if (b.deforms) phiInverse(b, b.st0, l0, l1, out);
  else { out[0] = l0; out[1] = l1; }
  return out;
}

export function toWorld(b, X0, X1, out) {
  if (b.deforms) phi(b, b.st0, X0, X1, out);
  else { out[0] = X0; out[1] = X1; }
  const l0 = out[0] - b.st0.ybar[0], l1 = out[1] - b.st0.ybar[1];
  out[0] = b.x0 + b.c0 * l0 - b.s0 * l1; out[1] = b.y0 + b.s0 * l0 + b.c0 * l1;
  return out;
}

// Material point -> point of the body's frame (centre of mass at the origin) with the end-of-step shape. The solve
// only ever sees these: a driven coordinate moves them, and that is the whole of how a moving field pushes.
function toFrameEnd(b, X, out) {
  if (b.deforms) phi(b, b.st1, X[0], X[1], out);
  else { out[0] = X[0]; out[1] = X[1]; }
  out[0] -= b.st1.ybar[0]; out[1] -= b.st1.ybar[1];
  return out;
}

// Material point -> world, at the body's CURRENT pose and end-of-step shape (for drawing).
export function place(b, X0, X1, out) {
  if (b.deforms) phi(b, b.st1, X0, X1, out);
  else { out[0] = X0; out[1] = X1; }
  const l0 = out[0] - b.st1.ybar[0], l1 = out[1] - b.st1.ybar[1];
  out[0] = b.x + b.c * l0 - b.s * l1; out[1] = b.y + b.s * l0 + b.c * l1;
  return out;
}

// Put a body somewhere by hand (the pages do this when a shape is dragged outside a simulation).
export function setPose(b, x, y, a) {
  b.x = x; b.y = y; b.a = a; b.c = cos(a); b.s = sin(a);
}

// World point -> material point at the body's CURRENT pose and end-of-step shape (for picking with the pointer).
export function pick(b, px, py) {
  const dx = px - b.x, dy = py - b.y, c = cos(b.a), s = sin(b.a), yb = b.st1.ybar, out = [0, 0];
  const l0 = c * dx + s * dy + yb[0], l1 = -s * dx + c * dy + yb[1];
  if (b.deforms) phiInverse(b, b.st1, l0, l1, out);
  else { out[0] = l0; out[1] = l1; }
  return { X: out, f: b.shape(out[0], out[1], b.t1) };
}

// ---------------------------------------------------------------------------------------------------------------
// The field of a body in the world, at the start of the step.
// ---------------------------------------------------------------------------------------------------------------

export const counters = { evals: 0 }; // field evaluations, for the pages to show what a search costs

const GR = [0, 0], XR = [0, 0], FI = [1, 0, 0, 1];

// Value at a world point. With g: g[0..1] the world gradient R F^-T grad f0, g[2..3] the material point,
// g[4..7] the inverse deformation gradient there.
export function evalWorld(b, px, py, g) {
  counters.evals++;
  toRest(b, px, py, XR);
  if (!g) return b.shape(XR[0], XR[1], b.t0);
  const f = b.shape(XR[0], XR[1], b.t0, GR);
  let i00 = 1, i01 = 0, i10 = 0, i11 = 1;
  if (b.deforms) {
    defGrad(b, b.st0, XR[0], XR[1], FI);
    const det = FI[0] * FI[3] - FI[1] * FI[2];
    i00 = FI[3] / det; i01 = -FI[1] / det; i10 = -FI[2] / det; i11 = FI[0] / det;
  }
  const l0 = i00 * GR[0] + i10 * GR[1], l1 = i01 * GR[0] + i11 * GR[1]; // F^-T grad f0
  g[0] = b.c0 * l0 - b.s0 * l1; g[1] = b.s0 * l0 + b.c0 * l1;
  g[2] = XR[0]; g[3] = XR[1]; g[4] = i00; g[5] = i01; g[6] = i10; g[7] = i11;
  return f;
}

// A lower bound on the distance to the body: the field over its Lipschitz bound.
export function lowerBound(b, px, py) {
  return evalWorld(b, px, py) / b.lip;
}

// The field as the polish sees it. A raw gradient jumps across a crease (the tip of a lens, the corner of a box),
// so the polish reads three points on a small circle instead: their mean is the value, their plane the gradient.
// Both vary smoothly across the crease. The distance is the field over its slope at the centre, f / |grad f|.
const V3 = [[0, 1], [-0.8660254037844386, -0.5], [0.8660254037844386, -0.5]];
const GS = new Float64Array(8);

function sample(b, px, py, eps, mollify, out) {
  const f = evalWorld(b, px, py, GS), ign = 1 / max(hypot(GS[0], GS[1]), 1e-9);
  out.dc = f * ign; // first-order distance at the centre itself
  out.ign = ign;
  if (!mollify) {
    out.d = out.dc; out.gx = GS[0] * ign; out.gy = GS[1] * ign;
    return out;
  }
  let sum = 0, sx = 0, sy = 0;
  for (const v of V3) {
    // the stencil offset, carried back to the material by the linearised map
    const wx = eps * v[0], wy = eps * v[1], lx = b.c0 * wx + b.s0 * wy, ly = -b.s0 * wx + b.c0 * wy;
    counters.evals++;
    const d = b.shape(GS[2] + GS[4] * lx + GS[5] * ly, GS[3] + GS[6] * lx + GS[7] * ly, b.t0) * ign;
    sum += d; sx += d * v[0]; sy += d * v[1];
  }
  out.d = sum / 3; out.gx = sx * 2 / (3 * eps); out.gy = sy * 2 / (3 * eps);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Contact between two fields.
//
// At any point p, dA(p) + dB(p) is at least the gap between the two surfaces, with equality on the segment that
// joins their closest points; T(p) = 2 max(dA, dB) is at least that sum, with equality where dA = dB. So the
// minima of T are the midpoints of the closest pairs, the value there is the gap, and T rises at most 2 per unit
// length: a cell of half-diagonal h whose centre has T > reach + 2h holds no contact and is dropped whole.
// ---------------------------------------------------------------------------------------------------------------

export const DEFAULTS = {
  // contact
  margin: 0.02,       // contact band, as a share of the pair's feature size, on top of what the pair can close in a step
  stencil: 0.008,     // radius of the mollifying stencil, same unit
  mollify: true,
  cell: 0.04,         // half-diagonal of the finest search cell, same unit
  maxCells: 6000,
  maxWitness: 4,      // rows per pair
  nms: 0.25,          // two witnesses of a pair sit at least this far apart
  polishIters: 24,
  balance: 0.02,      // a witness has dA = dB to within this share of the feature size
  facing: 0.2,        // ... and, while still apart, the two surface normals this close to opposite
  conform: 0.05,      // a row held away from a closest point needs them this close
  noise: 0.005,       // a new witness takes the place of a row only when deeper than it by this share of the size
  gate: 0.005,        // relative motion (share of the feature size) below which a pair is not searched again
  refresh: 16,        // ... except every so many steps
  anchor: 0.02,       // how far a witness may wander from its friction anchors before they follow it
  // solver
  warmStart: true,    // a row starts the step with the multipliers it ended the last one with
  iterations: 20,     // primal sweeps, each followed by a multiplier update
  settle: 2,          // primal sweeps after the last multiplier update
  postSweeps: 2,      // sweeps that remove old overlap without adding velocity
  stiffness: 12,      // row stiffness, in units of (effective mass of the pair / h^2)
  postStiffness: 64,  // ... of an overlapping row during the correction sweeps
  maxTurn: 0.35,      // largest rotation of one block solve, rad
  grabStiffness: 0.05, grabPull: 40, // pointer row: stiffness in (mass / h^2), force cap in body weights
};

const SA = {}, SB = {}, TA = {}, TB = {};

// The point of the segment [ga, gb] nearest the origin: the steepest-descent direction of max(dA, dB) where the two
// are equal. It vanishes when the two gradients oppose, which is the condition for a witness.
function minNorm(ax, ay, bx, by, out) {
  const dx = ax - bx, dy = ay - by, t = clamp((ax * dx + ay * dy) / max(dx * dx + dy * dy, 1e-12), 0, 1);
  out[0] = ax - t * dx; out[1] = ay - t * dy;
}

const G0 = [0, 0], G1 = [0, 0];

// Move a seed to a witness: balance (step along the normal until dA = dB) and, when `full`, descend max(dA, dB)
// along the surfaces, keeping a step only if the larger distance did not grow. `full = false` leaves the witness
// where it is along the surfaces: that is how extra rows stay spread over a flat contact.
function polish(A, B, px, py, sPair, full, opts, trace) {
  const eps = opts.stencil * sPair, cap = 0.35 * sPair, moll = opts.mollify;
  let sa = sample(A, px, py, eps, moll, SA), sb = sample(B, px, py, eps, moll, SB), ta = TA, tb = TB;
  let nx = 0, ny = 1, st = 0.25 * sPair;
  const path = trace ? [[px, py]] : null;
  for (let it = 0; it < opts.polishIters; it++) {
    let ux = sa.gx - sb.gx, uy = sa.gy - sb.gy;
    const l = hypot(ux, uy);
    if (l > 1e-6) { nx = ux / l; ny = uy / l; }
    const bal = clamp((sb.d - sa.d) / max(l, 0.5), -cap, cap);
    let tx = 0, ty = 0;
    if (full) {
      minNorm(sa.gx, sa.gy, sb.gx, sb.gy, G0);
      tx = -G0[0] * st; ty = -G0[1] * st;
      const tl = hypot(tx, ty);
      if (tl > cap) { tx *= cap / tl; ty *= cap / tl; }
    }
    const qx = px + bal * nx + tx, qy = py + bal * ny + ty;
    sample(A, qx, qy, eps, moll, ta); sample(B, qx, qy, eps, moll, tb);
    const ok = !full || max(ta.d, tb.d) <= max(sa.d, sb.d) + 1e-9 * sPair;
    if (full) {
      // secant step length for the next try; a rejected step shortens it
      minNorm(ta.gx, ta.gy, tb.gx, tb.gy, G1);
      const d2 = tx * tx + ty * ty, sec = tx * (G1[0] - G0[0]) + ty * (G1[1] - G0[1]);
      // (the step itself stays capped above; its length may be whatever the curvature asks, 1 / curvature)
      let sn = sec > 1e-9 * d2 ? d2 / sec : 2 * st;
      if (!ok) sn = min(sn, 0.25 * st);
      st = min(sn, 1e3 * sPair);
    }
    if (ok) {
      const moved2 = (qx - px) ** 2 + (qy - py) ** 2;
      px = qx; py = qy;
      const sw = sa; sa = ta; ta = sw;
      const sx = sb; sb = tb; tb = sx;
      if (path) path.push([px, py]);
      if (moved2 < 4e-9 * sPair * sPair) break;
    }
  }
  // normal from B to A; gap from the fields at the witness itself; the pair of surface points it stands between
  let ux = sb.gx - sa.gx, uy = sb.gy - sa.gy;
  const l = hypot(ux, uy);
  if (l > 1e-6) { ux /= l; uy /= l; } else { ux = -nx; uy = -ny; }
  minNorm(sa.gx, sa.gy, sb.gx, sb.gy, G0); // zero where the two surfaces face each other squarely
  const w = {
    px, py, nx: ux, ny: uy, gap: sa.dc + sb.dc, dA: sa.dc, dB: sb.dc, ignA: sa.ign, ignB: sb.ign,
    slopeA: hypot(sa.gx, sa.gy), slopeB: hypot(sb.gx, sb.gy), basin: full, skew: hypot(G0[0], G0[1]),
    XA: toRest(A, px + sa.dc * ux, py + sa.dc * uy, [0, 0]), XB: toRest(B, px - sb.dc * ux, py - sb.dc * uy, [0, 0]),
  };
  if (path) trace.paths.push({ path, full });
  return w;
}

const near = (w, list, r) => list.some((o) => (o.px - w.px) ** 2 + (o.py - w.py) ** 2 < r * r);

// What the polish returns is a witness only if it ended where it should. The two distances must be equal: then a
// negative gap means the point is inside both shapes, a real overlap, and never one field's large value added to
// the other's. And the two surfaces must face each other there: closely for a row held away from a closest point
// (on a flat or conforming contact every point is a closest point, and the extra rows carry the moment; anywhere
// else a held row would push along a normal that belongs to neither surface), loosely for a basin's own witness
// while it is still apart.
function sound(w, sPair, reach, opts) {
  if (!(w.gap <= reach) || abs(w.dA - w.dB) > opts.balance * sPair) return false;
  return w.basin ? w.gap <= 0 || w.skew <= opts.facing : w.skew <= opts.conform;
}

// A seed becomes the witness of its own basin or, if that basin is taken, a row held where the seed was.
function settle(A, B, sx, sy, sPair, reach, opts, taken, trace) {
  let w = polish(A, B, sx, sy, sPair, true, opts, trace);
  if (near(w, taken, opts.nms * sPair)) {
    w = polish(A, B, sx, sy, sPair, false, opts, trace);
    if (near(w, taken, opts.nms * sPair)) return null;
  }
  return sound(w, sPair, reach, opts) ? w : null;
}

// Branch and bound over the overlap of the two bounding boxes. Returns the finest cells that may hold a contact.
function search(A, B, reach, sPair, opts, trace) {
  const x0 = max(A.box[0], B.box[0]) - reach, y0 = max(A.box[1], B.box[1]) - reach;
  const x1 = min(A.box[2], B.box[2]) + reach, y1 = min(A.box[3], B.box[3]) + reach;
  const leaves = [];
  if (!(x1 > x0 && y1 > y0)) return leaves;
  const w = x1 - x0, h = y1 - y0, short = min(w, h), hMin = opts.cell * sPair;
  const nx = clamp(Math.round(4 * w / short), 4, 16), ny = clamp(Math.round(4 * h / short), 4, 16);
  const stack = [];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) stack.push([x0 + (i + 0.5) * w / nx, y0 + (j + 0.5) * h / ny, w / (2 * nx), h / (2 * ny)]);
  if (trace) trace.region = [x0, y0, x1, y1];
  while (stack.length) {
    const [cx, cy, hx, hy] = stack.pop(), hd = hypot(hx, hy);
    const T = 2 * max(lowerBound(A, cx, cy), lowerBound(B, cx, cy));
    if (T - 2 * hd > reach) {
      if (trace) trace.cells.push([cx, cy, hx, hy, 0]);
    } else if (hd <= hMin || leaves.length + stack.length > opts.maxCells) {
      leaves.push({ x: cx, y: cy, T });
      if (trace) trace.cells.push([cx, cy, hx, hy, 1]);
    } else {
      for (const sx of [-0.5, 0.5]) for (const sy of [-0.5, 0.5]) stack.push([cx + sx * hx, cy + sy * hy, hx / 2, hy / 2]);
    }
  }
  return leaves;
}

// The deepest cell, then cells as far as possible from those already chosen: on a flat face, where every cell is as
// deep as any other, this spreads the rows over the face.
function pickSeeds(leaves, count, spacing) {
  if (!leaves.length) return [];
  const seeds = [leaves.reduce((m, c) => (c.T < m.T ? c : m))];
  const far = leaves.map((c) => (c.x - seeds[0].x) ** 2 + (c.y - seeds[0].y) ** 2);
  while (seeds.length < count) {
    let best = 0;
    for (let i = 1; i < leaves.length; i++) if (far[i] > far[best]) best = i;
    if (far[best] < spacing * spacing) break;
    const s = leaves[best];
    seeds.push(s);
    for (let i = 0; i < leaves.length; i++) far[i] = min(far[i], (leaves[i].x - s.x) ** 2 + (leaves[i].y - s.y) ** 2);
  }
  return seeds;
}

function closingSpeed(A, B) {
  const spin = (b) => (b.fixed ? 0 : abs(b.w) * b.radius);
  return hypot(A.vx - B.vx, A.vy - B.vy) + spin(A) + spin(B) + A.flow + B.flow;
}

// Pose of A as seen from B, to tell whether the pair moved since it was last searched.
function relativePose(A, B) {
  const dx = A.x0 - B.x0, dy = A.y0 - B.y0;
  return [B.c0 * dx + B.s0 * dy, -B.s0 * dx + B.c0 * dy, A.a0 - B.a0];
}

const dist2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
const fresh = (w) => Object.assign(w, { lam: 0, lamT: 0, stick: false, age: 0, XAs: w.XA.slice(), XBs: w.XB.slice() });
const carry = (w, c) => Object.assign(w, { lam: c.lam, lamT: c.lamT, stick: c.stick, age: c.age + 1, XAs: c.XAs, XBs: c.XBs });

const P0 = [0, 0], P1 = [0, 0];

// All contact rows between two bodies. `cache` is the pair's memory between steps: { id, wit: [], searched }.
// Returns the pass that produced them: 'apart', 'rejected', 'carried' or 'searched'.
export function pairContacts(A, B, cache, ctx, trace) {
  const opts = ctx.opts, sPair = min(A.scale, B.scale), reach = opts.margin * sPair + ctx.h * closingSpeed(A, B);
  const K = opts.maxWitness, spacing = opts.nms * sPair;
  if (trace) Object.assign(trace, { reach, sPair, cells: [], seeds: [], paths: [], region: null, probes: null });
  if (A.box[0] > B.box[2] + reach || B.box[0] > A.box[2] + reach || A.box[1] > B.box[3] + reach || B.box[1] > A.box[3] + reach) {
    cache.wit = []; cache.searched = null;
    return 'apart';
  }
  // pass 1: two probes. If B's centre is farther from A than B's own radius plus the band, nothing of B touches A.
  const fa = lowerBound(A, B.x0, B.y0), fb = lowerBound(B, A.x0, A.y0);
  if (trace) trace.probes = { fa, fb, ra: A.radius, rb: B.radius };
  if (fa > B.radius + reach || fb > A.radius + reach) {
    cache.wit = []; cache.searched = null;
    return 'rejected';
  }
  // pass 2: every witness the pair already has is polished again from its two material points. One that found a
  // basin may slide to the new closest point; the others stay with their material, spread over the contact.
  const wit = [];
  for (const c of [...cache.wit].sort((p, q) => q.basin - p.basin)) {
    toWorld(A, c.XA[0], c.XA[1], P0); toWorld(B, c.XB[0], c.XB[1], P1);
    const w = polish(A, B, (P0[0] + P1[0]) / 2, (P0[1] + P1[1]) / 2, sPair, c.basin, opts, trace);
    if (sound(w, sPair, reach, opts) && !near(w, wit, spacing)) wit.push(carry(w, c));
  }
  cache.wit = wit;
  // A pair that has hardly moved since its last search is not searched again (except every so many steps).
  const rel = relativePose(A, B), was = cache.searched;
  const moved = !was || A.animated || B.animated
    || hypot(rel[0] - was[0], rel[1] - was[1]) + abs(rel[2] - was[2]) * min(A.radius, B.radius) > opts.gate * sPair;
  if (!moved && (ctx.step + cache.id) % opts.refresh !== 0) return 'carried';
  // pass 3: search, seed, polish. New witnesses fill free places; when the pair is full, one that is deeper than
  // the shallowest row (by more than noise) takes that row's place. A resting contact therefore keeps its rows,
  // and a new contact never waits for a place.
  const leaves = search(A, B, reach, sPair, opts, trace), seeds = pickSeeds(leaves, K, spacing);
  if (trace) trace.seeds = seeds;
  for (const s of seeds) {
    const w = settle(A, B, s.x, s.y, sPair, reach, opts, wit, trace);
    if (!w) continue;
    if (wit.length < K) { wit.push(fresh(w)); continue; }
    let far = 0;
    for (let i = 1; i < K; i++) if (wit[i].gap > wit[far].gap) far = i;
    if (w.gap < wit[far].gap - opts.noise * sPair) wit[far] = fresh(w);
  }
  cache.searched = rel;
  return 'searched';
}

// ---------------------------------------------------------------------------------------------------------------
// The world and its step.
// ---------------------------------------------------------------------------------------------------------------

export function makeWorld({ gravity = [0, -9.81], h = 1 / 240, ...opts } = {}) {
  return {
    bodies: [], gravity, h, t: 0, step: 0, opts: { ...DEFAULTS, ...opts }, pairs: new Map(), rows: [], grab: null, onSweep: null,
    stats: { rows: 0, active: 0, pairs: 0, apart: 0, rejected: 0, carried: 0, searched: 0, evals: 0, minGap: 0 },
  };
}

export function addBody(world, spec) {
  const b = makeBody(spec);
  b.index = world.bodies.length;
  world.bodies.push(b);
  return b;
}

// Broad phase (every pair of boxes: fine for a few dozen bodies), then the pair search, then one row per witness.
function findContacts(world) {
  const { bodies, pairs, stats } = world, ctx = { h: world.h, step: world.step, opts: world.opts };
  const evals0 = counters.evals;
  world.rows = [];
  for (const b of bodies) b.rows = [];
  Object.assign(stats, { pairs: 0, apart: 0, rejected: 0, carried: 0, searched: 0 });
  for (let i = 0; i < bodies.length; i++) {
    for (let j = i + 1; j < bodies.length; j++) {
      const A = bodies[i], B = bodies[j];
      if (A.fixed && B.fixed) continue;
      const key = i * 65536 + j;
      let cache = pairs.get(key);
      if (!cache) pairs.set(key, (cache = { id: (i * 7 + j * 13) % 1024, wit: [], searched: null }));
      const pass = pairContacts(A, B, cache, ctx);
      stats.pairs++; stats[pass]++;
      for (const w of cache.wit) emitRow(world, A, B, w);
    }
  }
  stats.evals = counters.evals - evals0;
}

// Turn a witness into a solver row. The row is the pair of material points XA, XB: its gap is
// n . (xA - xB) with both points riding on their bodies, so it needs no linearised position and no shape test.
function emitRow(world, A, B, w) {
  const o = world.opts, ih2 = 1 / (world.h * world.h), sPair = min(A.scale, B.scale);
  // both moment arms are taken at the one shared witness, so the pair of forces carries no net torque
  const ca = (w.px - A.x0) * w.ny - (w.py - A.y0) * w.nx, cb = (w.px - B.x0) * w.ny - (w.py - B.y0) * w.nx;
  w.A = A; w.B = B; w.sPair = sPair;
  w.meff = 1 / (A.invMass + ca * ca * A.invInertia + B.invMass + cb * cb * B.invInertia);
  w.k = o.stiffness * w.meff * ih2; w.kt = 0.5 * w.k;
  w.mu = sqrt(A.mu * B.mu);
  w.g0 = w.gap;
  // A row that was there last step starts from the multipliers it ended with (a new one from zero). Its friction
  // anchors stay with the material while it sticks and the witness stays on them: static friction is then a spring
  // between two material points. When the witness moves on (rolling, sliding) the anchors follow it.
  const r2 = (o.anchor * sPair) ** 2;
  if (!(w.stick && dist2(w.XA, w.XAs) < r2 && dist2(w.XB, w.XBs) < r2)) { w.XAs = w.XA.slice(); w.XBs = w.XB.slice(); }
  if (!o.warmStart) { w.lam = 0; w.lamT = 0; }
  w.lamT = clamp(w.lamT, w.mu * w.lam, -w.mu * w.lam);
  // the four material points in their bodies' frames, with the shape each body will have at the end of the step
  w.ya = toFrameEnd(A, w.XA, [0, 0]); w.yb = toFrameEnd(B, w.XB, [0, 0]);
  w.yas = toFrameEnd(A, w.XAs, [0, 0]); w.ybs = toFrameEnd(B, w.XBs, [0, 0]);
  // a field that changes at a fixed material point (a sliding cut) moves the surface without moving material:
  // that part of the gap's change is known in advance
  w.shift = 0;
  if (A.shape.animated) w.shift += (A.shape(w.XA[0], w.XA[1], A.t1) - A.shape(w.XA[0], w.XA[1], A.t0)) * w.ignA;
  if (B.shape.animated) w.shift += (B.shape(w.XB[0], w.XB[1], B.t1) - B.shape(w.XB[0], w.XB[1], B.t0)) * w.ignB;
  world.rows.push(w); A.rows.push(w); B.rows.push(w);
}

// Gap and tangential offset of a row at the current poses.
function rowState(w, out) {
  const A = w.A, B = w.B;
  const ax = A.x + A.c * w.ya[0] - A.s * w.ya[1], ay = A.y + A.s * w.ya[0] + A.c * w.ya[1];
  const bx = B.x + B.c * w.yb[0] - B.s * w.yb[1], by = B.y + B.s * w.yb[0] + B.c * w.yb[1];
  out.gap = w.nx * (ax - bx) + w.ny * (ay - by) + w.shift;
  const sx = A.x + A.c * w.yas[0] - A.s * w.yas[1] - (B.x + B.c * w.ybs[0] - B.s * w.ybs[1]);
  const sy = A.y + A.s * w.yas[0] + A.c * w.yas[1] - (B.y + B.s * w.ybs[0] + B.c * w.ybs[1]);
  out.slip = -w.ny * sx + w.nx * sy; // along the tangent t = (-ny, nx)
  return out;
}

const RS = { gap: 0, slip: 0 };
const ROW = { C: [], k: [], lam: [], jx: [], jy: [], ja: [], on: [] };

// One body's block: the exact minimum, over this body's pose alone, of its inertia term plus the energy of its rows,
//
//   E(q) = |q - q~|^2_M / (2 h^2) + sum over rows of min(0, lam + k C(q))^2 / (2 k) + friction,
//
// with every other body held still. A row contributes only while it pushes (lam + k C < 0), so E is a quadratic in
// pieces: solve  (M / h^2 + sum k J^T J) dq = -(M (q - q~) / h^2 + sum J^T (lam + k C))  over the rows taken to push,
// look at which rows push at the answer, and solve again if that set changed.
//
// C is the gap less whatever overlap the row already had at the start of the step: the main solve only stops the
// pair from sinking further, because pushing old overlap out here would turn it into velocity. In the correction
// sweeps (`post`, after velocities are taken) C is the gap itself.
function solveBody(world, b, post) {
  const ih2 = 1 / (world.h * world.h), o = world.opts, rows = b.rows, n = rows.length, R = ROW;
  let m00 = b.mass * ih2, m01 = 0, m02 = 0, m11 = m00, m12 = 0, m22 = b.inertia * ih2;
  let c0 = m00 * (b.x - b.xt), c1 = m11 * (b.y - b.yt), c2 = m22 * (b.a - b.at);
  for (let i = 0; i < n; i++) {
    // the moment arm runs from where the body was when the witness was found to that one frozen world point
    const w = rows[i], sgn = b === w.A ? 1 : -1, rx = w.px - b.x0, ry = w.py - b.y0;
    rowState(w, RS);
    R.C[i] = post ? RS.gap : RS.gap - min(w.g0, 0);
    R.k[i] = post && RS.gap < 0 ? max(w.k, o.postStiffness * w.meff * ih2) : w.k;
    R.jx[i] = sgn * w.nx; R.jy[i] = sgn * w.ny; R.ja[i] = rx * R.jy[i] - ry * R.jx[i];
    R.on[i] = w.lam + R.k[i] * R.C[i] < 0;
    const fmax = -w.mu * w.lam;
    if (fmax > 1e-12) {
      // friction: a spring between the two anchors, with its force held inside the Coulomb cone
      const raw = w.lamT + w.kt * RS.slip, ft = clamp(raw, -fmax, fmax), kt = raw === ft ? w.kt : w.kt * fmax / abs(raw);
      const jx = -sgn * w.ny, jy = sgn * w.nx, ja = rx * jy - ry * jx;
      c0 += ft * jx; c1 += ft * jy; c2 += ft * ja;
      m00 += kt * jx * jx; m01 += kt * jx * jy; m02 += kt * jx * ja; m11 += kt * jy * jy; m12 += kt * jy * ja; m22 += kt * ja * ja;
    }
  }
  const G = world.grab;
  if (G && G.body === b) {
    // the pointer: a row like any other, with a finite stiffness and a cap on its force
    const rx = b.c * G.y[0] - b.s * G.y[1], ry = b.s * G.y[0] + b.c * G.y[1];
    let k = o.grabStiffness * b.mass * ih2, fx = k * (b.x + rx - G.tx), fy = k * (b.y + ry - G.ty);
    const fl = hypot(fx, fy), cap = o.grabPull * b.mass * max(hypot(world.gravity[0], world.gravity[1]), 1);
    if (fl > cap) { k *= cap / fl; fx *= cap / fl; fy *= cap / fl; }
    c0 += fx; c1 += fy; c2 += rx * fy - ry * fx;
    m00 += k; m11 += k; m02 -= k * ry; m12 += k * rx; m22 += k * (rx * rx + ry * ry);
  }
  let dx = 0, dy = 0, da = 0;
  for (let pass = 0; pass < 4; pass++) {
    let h00 = m00, h01 = m01, h02 = m02, h11 = m11, h12 = m12, h22 = m22, g0 = c0, g1 = c1, g2 = c2;
    for (let i = 0; i < n; i++) {
      if (!R.on[i]) continue;
      const f = rows[i].lam + R.k[i] * R.C[i], k = R.k[i], jx = R.jx[i], jy = R.jy[i], ja = R.ja[i];
      g0 += f * jx; g1 += f * jy; g2 += f * ja;
      h00 += k * jx * jx; h01 += k * jx * jy; h02 += k * jx * ja; h11 += k * jy * jy; h12 += k * jy * ja; h22 += k * ja * ja;
    }
    // 3 x 3 solve by L D L^T
    const l10 = h01 / h00, l20 = h02 / h00, d1 = h11 - l10 * h01, l21 = (h12 - l20 * h01) / d1, d2 = h22 - l20 * h02 - l21 * l21 * d1;
    const y1 = g1 - l10 * g0, y2 = g2 - l20 * g0 - l21 * y1;
    da = clamp(-y2 / d2, -o.maxTurn, o.maxTurn); // with the turn held, the next line solves the rest exactly
    dy = -y1 / d1 - l21 * da; dx = -g0 / h00 - l10 * dy - l20 * da;
    let changed = false;
    for (let i = 0; i < n; i++) {
      const on = rows[i].lam + R.k[i] * (R.C[i] + R.jx[i] * dx + R.jy[i] * dy + R.ja[i] * da) < 0;
      if (on !== R.on[i]) { R.on[i] = on; changed = true; }
    }
    if (!changed) break;
  }
  b.x += dx; b.y += dy; b.a += da; b.c = cos(b.a); b.s = sin(b.a);
}

// After each sweep every row adds its violation, times its stiffness, to its multiplier, and friction is projected
// onto the cone. The multiplier is the row's memory: it lets a soft row hold a heavy load with no violation, and
// carried into the next step it lets a resting contact start already in balance.
function dualUpdate(world) {
  for (const w of world.rows) {
    rowState(w, RS);
    w.lam = min(0, w.lam + w.k * (RS.gap - min(w.g0, 0)));
    const fmax = -w.mu * w.lam;
    w.lamT = fmax > 1e-12 ? clamp(w.lamT + w.kt * RS.slip, -fmax, fmax) : 0;
  }
}

export function stepWorld(world) {
  const { bodies, gravity, h, opts } = world, t0 = world.t, t1 = (world.step + 1) * h;
  const g2 = max(gravity[0] ** 2 + gravity[1] ** 2, 1e-12);
  // 1. where each body would go by itself
  for (const b of bodies) {
    beginStep(b, t0, t1);
    if (b.fixed) continue;
    // share of gravity's acceleration the body actually took over the last step (1 in free fall, 0 at rest)
    b.fall = clamp(((b.vx - b.pvx) * gravity[0] + (b.vy - b.pvy) * gravity[1]) / (h * g2), 0, 1);
    b.pvx = b.vx; b.pvy = b.vy;
    b.vx += h * gravity[0]; b.vy += h * gravity[1];
    if (b.deforms) {
      // free flight keeps L = I w + (angular momentum of the driven flow); what the flow takes, the frame gives
      const L = b.inertia * b.w + b.hs;
      b.inertia = b.st1.inertia; b.invInertia = 1 / b.inertia; b.hs = b.st1.hs;
      b.w = (L - b.hs) / b.inertia;
    }
    b.xt = b.x + h * b.vx; b.yt = b.y + h * b.vy; b.at = b.a + h * b.w;
  }
  // 2. contact rows, found at the start-of-step poses
  findContacts(world);
  if (world.grab) world.grab.y = toFrameEnd(world.grab.body, world.grab.X, [0, 0]);
  // 3. first guess: a body that did not gain speed along gravity over the last step is being held up, so its guess
  //    leaves the fall out (a resting body starts where it rests, with its rows in balance); a falling one starts
  //    at its inertial target. Then descend, one body at a time, and update the multipliers after every sweep.
  for (const b of bodies) {
    if (b.fixed) continue;
    b.x = b.xt - h * h * gravity[0] * (1 - b.fall); b.y = b.yt - h * h * gravity[1] * (1 - b.fall); b.a = b.at;
    b.c = cos(b.a); b.s = sin(b.a);
  }
  for (let it = 0; it < opts.iterations; it++) {
    for (const b of bodies) if (!b.fixed) solveBody(world, b, false);
    dualUpdate(world);
    if (world.onSweep) world.onSweep(it); // for the pages: watch the rows converge inside one step
  }
  for (let p = 0; p < opts.settle; p++) for (const b of bodies) if (!b.fixed) solveBody(world, b, false);
  // 4. velocity is the change of pose over the step
  for (const b of bodies) if (!b.fixed) { b.vx = (b.x - b.x0) / h; b.vy = (b.y - b.y0) / h; b.w = (b.a - b.a0) / h; }
  // 5. overlap that was there before the step is removed now, after the velocities were taken
  for (let p = 0; p < opts.postSweeps; p++) for (const b of bodies) if (!b.fixed) solveBody(world, b, true);
  // 6. what the rows remember
  let active = 0, minGap = 0;
  for (const w of world.rows) {
    w.stick = w.lam < 0 && abs(w.lamT) < -0.99 * w.mu * w.lam;
    if (w.lam < 0) active++;
    minGap = min(minGap, rowState(w, RS).gap);
  }
  Object.assign(world.stats, { rows: world.rows.length, active, minGap });
  world.t = t1; world.step++;
}

// Take hold of a body at a world point; move the hold by setting grab.tx, grab.ty; let go with world.grab = null.
export function grabBody(world, b, px, py) {
  world.grab = { body: b, X: pick(b, px, py).X, y: [0, 0], tx: px, ty: py };
  world.grab.y = toFrameEnd(b, world.grab.X, [0, 0]);
}

export function kineticEnergy(world) {
  let e = 0;
  for (const b of world.bodies) if (!b.fixed) e += 0.5 * b.mass * (b.vx * b.vx + b.vy * b.vy) + 0.5 * b.inertia * b.w * b.w;
  return e;
}
