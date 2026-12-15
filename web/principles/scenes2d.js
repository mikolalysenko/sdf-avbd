// scenes2d.js: the scenes of the pages, built on sdf2d.js. No DOM here either: test/principles2d.test.js runs them.
//
// Every builder returns { world, view: [x0, y0, x1, y1], ... }. Lengths are metres, the step is 1/240 s.

import * as S from './sdf2d.js';

const TAU = 2 * Math.PI;
const GROUND = '#30363d';

// ---------------------------------------------------------------------------------------------------------------
// Shapes for the contact page and the pile: each is a field written with the constructors of sdf2d.js. `scale` is
// the size of the thinnest feature the search has to find; a plain shape takes it from its bounding box.
// ---------------------------------------------------------------------------------------------------------------

export const SHAPES = {
  'rounded box': (s = 1) => ({ shape: S.box(0.16 * s, 0.1 * s, 0.025 * s) }),
  'sharp box': (s = 1) => ({ shape: S.box(0.15 * s, 0.1 * s) }),
  disc: (s = 1) => ({ shape: S.circle(0.12 * s) }),
  capsule: (s = 1) => ({ shape: S.capsule(0.13 * s, 0.06 * s) }),
  // a formula, not a distance: its slope is not 1
  gear: (s = 1) => ({ shape: S.lobed(0.12 * s, 0.16, 6), scale: 0.07 * s }),
  // a disc with a disc cut out of it: not convex, two sharp tips
  crescent: (s = 1) => ({ shape: S.subtract(S.circle(0.15 * s), S.move(S.circle(0.12 * s), 0.09 * s, 0)), scale: 0.05 * s }),
  // two bars joined at a corner: not convex, with an inside corner
  bracket: (s = 1) => ({ shape: S.union(S.move(S.box(0.15 * s, 0.04 * s, 0.01 * s), 0, -0.11 * s), S.move(S.box(0.04 * s, 0.15 * s, 0.01 * s), -0.11 * s, 0)), scale: 0.04 * s }),
  // the surface of a disc, thickened: a hole right through
  ring: (s = 1) => ({ shape: S.shell(S.circle(0.2 * s), 0.025 * s), scale: 0.025 * s }),
  // two discs blended into one smooth body
  peanut: (s = 1) => ({ shape: S.smoothUnion(S.move(S.circle(0.09 * s), -0.08 * s, 0), S.move(S.circle(0.07 * s), 0.08 * s, 0), 0.06 * s), scale: 0.07 * s }),
};

// Two bodies and nothing else, with gravity off: the contact page drags B against A. The band is wide, so that a
// witness shows before the two touch. B starts up and to the right, far enough out to be clear of A.
export function pair({ a = 'crescent', b = 'gear', ...opts } = {}) {
  const world = S.makeWorld({ gravity: [0, 0], margin: 0.35, cell: 0.05, ...opts });
  const A = S.addBody(world, { ...SHAPES[a](1.8), x: 0, y: 0, fixed: true, name: 'A' });
  const B = S.addBody(world, { ...SHAPES[b](1.8), x: 0, y: 0, angle: -0.97, name: 'B' });
  // is B clear of A at this pose? (its centre outside A, and no witness closer than a centimetre)
  const clear = (x, y) => {
    S.setPose(B, x, y, -0.97);
    S.beginStep(A, 0, 0); S.beginStep(B, 0, 0);
    const cache = { id: 0, wit: [], searched: null };
    S.pairContacts(A, B, cache, { h: world.h, step: 0, opts: { ...world.opts, margin: 0.6 } });
    return S.evalWorld(A, B.x, B.y) > 0 && cache.wit.every((w) => w.gap > 0.01);
  };
  // inside A's hollow if it has one and B fits there (the ring); otherwise outside
  if (!clear(-B.st0.ybar[0], -B.st0.ybar[1])) for (let d = 0.5; d < 0.9 && !clear(0.82 * d, 0.57 * d); d += 0.04);
  return { world, A, B, view: [-0.95, -0.68, 0.95, 0.68] };
}

// ---------------------------------------------------------------------------------------------------------------
// Scenes of the solver page.
// ---------------------------------------------------------------------------------------------------------------

const ground = (world, mu = 0.6) => S.addBody(world, { shape: S.halfPlane(0, 1, 0), fixed: true, mu, name: 'ground', color: GROUND });

// n boxes on the ground, each a little off the one below. `ratio` makes the top one that many times denser.
export function stack({ n = 5, ratio = 1, ...opts } = {}) {
  const world = S.makeWorld(opts), hx = 0.25, hy = 0.1, boxes = [];
  ground(world);
  for (let i = 0; i < n; i++) {
    boxes.push(S.addBody(world, {
      shape: S.box(hx, hy, 0.02), x: (i % 2 ? 0.012 : -0.012), y: hy + 2 * hy * i + 0.004 * (i + 1),
      density: i === n - 1 ? ratio : 1, name: `box ${i + 1}`, color: i === n - 1 && ratio > 1 ? '#f0883e' : undefined,
    }));
  }
  return { world, boxes, rest: (i) => hy + 2 * hy * i, view: [-1.3, -0.12, 1.3, Math.max(1.5, 2 * hy * n + 0.45)] };
}

// A ramp that runs out onto level ground (one field: the union of two half planes), two boxes of different friction
// and a disc. The pair coefficient is the geometric mean of the two bodies', and the ground's is 1.
export function slope({ angle = 0.35, mus = [0.64, 0.04], discMu = 0.64, ...opts } = {}) {
  const world = S.makeWorld(opts), sn = Math.sin(angle), cs = Math.cos(angle);
  const land = S.addBody(world, { shape: S.union(S.halfPlane(sn, cs, 0), S.halfPlane(0, 1, -0.3), S.halfPlane(-1, 0, -1.62)), fixed: true, mu: 1, name: 'ramp', color: GROUND });
  // a point at distance s along the ramp from its top, lifted by d off the surface
  const on = (s, d) => ({ x: -1.6 + s * cs + d * sn, y: 1.6 * sn / cs - s * sn + d * cs, angle: -angle });
  const boxes = mus.map((mu, i) => S.addBody(world, { shape: S.box(0.12, 0.07, 0.015), ...on(0.25 + 0.75 * i, 0.071), mu, name: `box, friction ${Math.sqrt(mu).toFixed(1)}` }));
  const disc = S.addBody(world, { shape: S.circle(0.09), ...on(1.6, 0.091), mu: discMu, name: 'disc' });
  return { world, land, boxes, disc, angle, view: [-1.75, -0.5, 1.75, 0.95] };
}

// A bin and a mix of shapes, dropped in rows. The two shapes with sharp creases stay out: single sharp corners rest
// (the test has them), but a heap of sharp-cornered shapes keeps a small jitter in this reduction.
export const PILE_SHAPES = Object.keys(SHAPES).filter((n) => n !== 'sharp box' && n !== 'crescent');

export function pile({ rows = 3, ...opts } = {}) {
  const world = S.makeWorld(opts);
  S.addBody(world, { shape: S.union(S.halfPlane(0, 1, 0), S.halfPlane(1, 0, -1.05), S.halfPlane(-1, 0, -1.05)), fixed: true, mu: 0.6, name: 'bin', color: GROUND });
  const names = PILE_SHAPES, bodies = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < 5; c++) {
      const k = (r * 5 + c) % names.length;
      bodies.push(S.addBody(world, {
        ...SHAPES[names[k]](names[k] === 'ring' ? 0.7 : 0.95), x: -0.76 + 0.38 * c + (r % 2 ? 0.07 : -0.07), y: 0.3 + 0.42 * r,
        angle: 0.7 * r + 1.9 * c, mu: 0.5, name: names[k],
      }));
    }
  }
  return { world, bodies, view: [-1.45, -0.12, 1.45, 1.75] };
}

// A ring hung on a fixed peg and let go from the side: contact on the inside of a shape.
export function peg(opts = {}) {
  const world = S.makeWorld(opts);
  ground(world);
  const pin = S.addBody(world, { shape: S.circle(0.06), x: 0, y: 1.0, fixed: true, mu: 0.5, name: 'peg', color: GROUND });
  const ring = S.addBody(world, { shape: S.shell(S.circle(0.3), 0.035), scale: 0.035, x: 0.18, y: 0.87, mu: 0.5, name: 'ring' });
  const hook = S.addBody(world, { ...SHAPES.crescent(1.6), x: -0.75, y: 1.5, angle: -1.2, mu: 0.5, name: 'crescent' });
  return { world, pin, ring, hook, view: [-1.3, -0.12, 1.3, 1.6] };
}

export const SOLVER_SCENES = { stack, slope, pile, peg };

// ---------------------------------------------------------------------------------------------------------------
// Scenes of the "field that moves" page.
// ---------------------------------------------------------------------------------------------------------------

// Parameters that the page changes while the scene runs. A program is a pure function of time between two changes,
// so the shape a step ends with is exactly the shape the next one starts with.
function programs(init, rate) {
  const p = { ...init, t0: 0, th0: 0, a0: 0, on0: 0 };
  const lim = (base, target, dt, r) => base + Math.max(-r * dt, Math.min(r * dt, target - base));
  p.amp = (t) => lim(p.a0, p.amplitude, t - p.t0, rate);          // amplitudes move at a limited rate
  p.theta = (t) => p.th0 + TAU * p.frequency * p.direction * (t - p.t0);
  p.set = (t, changes) => {
    const a = p.amp(t), th = p.theta(t);
    Object.assign(p, changes, { t0: t, a0: a, th0: th });
  };
  return p;
}

// A bar whose material map carries a travelling wave: every point is displaced by
//   (b cos(k X + theta), a sin(k X + theta)),   theta = 2 pi f t,
// written as four coordinates (cos and sin of k X, along x and along y) driven by programs. Where the underside
// touches the ground its material is moving backwards relative to the bar, and friction does the rest.
export function crawler({ mu = 0.8, amplitude = 0.012, frequency = 1.5, direction = 1, waves = 3, obstacle = true, ...opts } = {}) {
  const world = S.makeWorld(opts), L = 0.45, k = TAU * waves / (2 * L);
  const p = programs({ amplitude, frequency, direction }, 0.04);
  const floorShape = obstacle ? S.union(S.halfPlane(0, 1, 0), S.move(S.circle(0.4), -1.35, -0.365)) : S.halfPlane(0, 1, 0);
  const land = S.addBody(world, { shape: floorShape, fixed: true, mu: 1, name: 'ground', color: GROUND });
  const bar = S.addBody(world, {
    shape: S.box(L, 0.05, 0.025), x: 0.75, y: 0.08, mu: mu * mu, name: 'crawler', scale: 0.05, color: '#3fb950',
    modes: [
      { kind: 'trig', fn: 'cos', k: [k, 0], c: [0, 1], s: (t) => p.amp(t) * Math.sin(p.theta(t)) },
      { kind: 'trig', fn: 'sin', k: [k, 0], c: [0, 1], s: (t) => p.amp(t) * Math.cos(p.theta(t)) },
      { kind: 'trig', fn: 'cos', k: [k, 0], c: [1, 0], s: (t) => p.amp(t) * Math.cos(p.theta(t)) },
      { kind: 'trig', fn: 'sin', k: [k, 0], c: [1, 0], s: (t) => -p.amp(t) * Math.sin(p.theta(t)) },
    ],
  });
  const load = obstacle ? S.addBody(world, { shape: S.box(0.07, 0.07, 0.015), x: 0.1, y: 0.075, mu: 0.25, density: 0.4, name: 'crate' }) : null;
  return { world, land, bar, load, params: p, set: (c) => p.set(world.t, c), ideal: () => TAU * p.frequency * p.amplitude, view: [-1.9, -0.25, 1.5, 0.95] };
}

// The ground itself changes: a bump travels along it. This is a field that depends on time, with no material map:
// the surface rises and falls under the box but no material moves sideways, so nothing drags the box along.
export function bump({ speed = 0.5, height = 0.06, mu = 0.6, ...opts } = {}) {
  const world = S.makeWorld(opts), R = 0.5, span = 1.1;
  const p = { speed, height, t0: 0, x0: 0 };
  const tri = (u) => { const m = ((u % 4) + 4) % 4; return m < 2 ? m - 1 : 3 - m; }; // back and forth between -1 and 1
  p.x = (t) => span * tri(p.x0 + p.speed * (t - p.t0) / span);
  const hill = S.slide(S.move(S.circle(R), 0, height - R), (t) => [p.x(t), 0], [-span - R, -R, span + R, height]);
  const land = S.addBody(world, { shape: S.union(S.halfPlane(0, 1, 0), S.halfPlane(1, 0, -1.6), S.halfPlane(-1, 0, -1.6), hill), fixed: true, mu: 1, surfaceSpeed: Math.abs(speed), name: 'ground', color: GROUND });
  const box = S.addBody(world, { shape: S.box(0.16, 0.08, 0.02), x: 0.1, y: 0.081, mu: mu * mu, name: 'box' });
  const ball = S.addBody(world, { shape: S.circle(0.07), x: -0.55, y: 0.071, mu: mu * mu, name: 'ball' });
  return { world, land, box, ball, params: p, view: [-1.7, -0.25, 1.7, 0.95] };
}

export const MOVING_SCENES = { crawler, bump };
