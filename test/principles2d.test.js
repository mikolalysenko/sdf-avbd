// The 2D teaching reduction under web/principles (sdf2d.js + scenes2d.js): CPU only, no GPU needed.
// These are the claims the three pages make, checked on the code the pages run.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as S from '../web/principles/sdf2d.js';
import * as SC from '../web/principles/scenes2d.js';

const run = (world, steps, each) => {
  let pen = 0;
  for (let s = 0; s < steps; s++) { S.stepWorld(world); pen = Math.min(pen, world.stats.minGap); if (each) each(s); }
  return pen;
};
const speedOf = (bodies) => Math.max(...bodies.map((b) => Math.hypot(b.vx, b.vy) + Math.abs(b.w) * b.radius));
// largest speed over consecutive single steps: a per-step sign flip cannot hide between samples
const restSpeed = (world, bodies, steps = 8) => {
  let worst = 0;
  for (let s = 0; s < steps; s++) { S.stepWorld(world); worst = Math.max(worst, speedOf(bodies)); }
  return worst;
};

test('contact and solver never look at which shapes they were given', () => {
  const src = fs.readFileSync(new URL('../web/principles/sdf2d.js', import.meta.url), 'utf8');
  const from = src.indexOf('// Contact between two fields.');
  assert.ok(from > 0);
  const code = src.slice(from).split('\n').filter((l) => !l.trim().startsWith('//')).join('\n');
  for (const name of ['circle', 'box(', 'halfPlane', 'capsule', 'lobed', 'union', 'subtract', 'shell(', 'smoothUnion', '.name', '.kind']) {
    assert.ok(!code.includes(name), `the contact and solver code mentions "${name}"`);
  }
});

test('every shape is a field: gradients match differences and the declared slope bound holds', () => {
  for (const [name, make] of Object.entries(SC.SHAPES)) {
    const { shape } = make(1), b = shape.bound, g = [0, 0], e = 1e-6;
    let seed = 12345;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    let smooth = 0;
    for (let i = 0; i < 400; i++) {
      const x = b[0] - 0.05 + rnd() * (b[2] - b[0] + 0.1), y = b[1] - 0.05 + rnd() * (b[3] - b[1] + 0.1);
      shape(x, y, 0, g);
      const dx = (shape(x + e, y, 0) - shape(x - e, y, 0)) / (2 * e), dy = (shape(x, y + e, 0) - shape(x, y - e, 0)) / (2 * e);
      // the bound is owed on and outside the surface: the search only ever divides positive values by it
      if (shape(x, y, 0) >= 0) assert.ok(Math.hypot(dx, dy) <= shape.lip * 1.001 + 1e-6, `${name}: slope ${Math.hypot(dx, dy)} above its bound ${shape.lip}`);
      if (Math.hypot(g[0] - dx, g[1] - dy) < 1e-4) smooth++;
    }
    assert.ok(smooth > 380, `${name}: gradient agrees with differences at ${smooth} of 400 points`); // the rest sit on creases
  }
});

test('one search for every pair: reject, single witness, spread rows on a flat face', () => {
  const opts = { ...S.DEFAULTS }, ctx = { h: 1 / 240, step: 0, opts };
  const body = (spec) => { const b = S.makeBody(spec); S.beginStep(b, 0, 0); return b; };
  // two discs 5 mm apart
  let A = body({ shape: S.circle(0.2), fixed: true }), B = body({ shape: S.circle(0.1), x: 0.305 * Math.cos(0.7), y: 0.305 * Math.sin(0.7) });
  let cache = { id: 0, wit: [], searched: null };
  ctx.opts = { ...opts, margin: 0.2 };
  assert.equal(S.pairContacts(A, B, cache, ctx), 'searched');
  assert.equal(cache.wit.length, 1);
  assert.ok(Math.abs(cache.wit[0].gap - 0.005) < 2e-5, `gap ${cache.wit[0].gap}`);
  assert.ok(Math.abs(cache.wit[0].nx + Math.cos(0.7)) < 1e-3 && Math.abs(cache.wit[0].ny + Math.sin(0.7)) < 1e-3, 'normal runs from B to A');
  // the same discs far apart inside overlapping boxes: the two probes say no
  B = body({ shape: S.circle(0.1), x: 0.27, y: 0.27 });
  cache = { id: 0, wit: [], searched: null };
  ctx.opts = opts;
  assert.equal(S.pairContacts(A, B, cache, ctx), 'rejected');
  // a box lying on a box: several rows, spread over the face
  A = body({ shape: S.box(0.3, 0.1), fixed: true });
  B = body({ shape: S.box(0.2, 0.1), x: 0.05, y: 0.2005 });
  cache = { id: 0, wit: [], searched: null };
  assert.equal(S.pairContacts(A, B, cache, ctx), 'searched');
  const xs = cache.wit.map((w) => w.px);
  assert.ok(cache.wit.length >= 3, `rows on a flat face: ${cache.wit.length}`);
  assert.ok(Math.max(...xs) - Math.min(...xs) > 0.3, 'rows span the face');
  for (const w of cache.wit) assert.ok(Math.abs(w.gap - 0.0005) < 1e-5 && Math.abs(w.ny + 1) < 1e-6, `flat row gap ${w.gap}`);
  // a shape that is a formula and not a distance, sitting in the mouth of one that is not convex
  const sc = SC.pair({ a: 'crescent', b: 'gear' });
  S.setPose(sc.B, 0.297, 0.018, 0.26);
  S.beginStep(sc.A, 0, 0); S.beginStep(sc.B, 0, 0);
  cache = { id: 0, wit: [], searched: null };
  const trace = {};
  S.pairContacts(sc.A, sc.B, cache, { h: 1 / 240, step: 0, opts: sc.world.opts }, trace);
  assert.ok(cache.wit.length >= 2, 'more than one place where the two come close');
  const area = (cells) => cells.reduce((a, c) => a + 4 * c[2] * c[3], 0), kept = area(trace.cells.filter((c) => c[4]));
  assert.ok(kept < 0.25 * area(trace.cells), `the bound drops most of the region: kept ${kept} of ${area(trace.cells)}`);
  // the closest witness stands between two points that lie on the two surfaces, and its gap is the distance between them
  const w = cache.wit.reduce((m, c) => (c.gap < m.gap ? c : m));
  assert.ok(w.gap > 0.002 && w.gap < trace.reach);
  assert.ok(Math.abs(sc.A.shape(w.XA[0], w.XA[1], 0)) < 1e-4 && Math.abs(sc.B.shape(w.XB[0], w.XB[1], 0)) < 1e-4);
  const a = S.place(sc.A, w.XA[0], w.XA[1], [0, 0]), b = S.place(sc.B, w.XB[0], w.XB[1], [0, 0]);
  assert.ok(Math.abs(Math.hypot(a[0] - b[0], a[1] - b[1]) - w.gap) < 1e-5);
});

test('a shape dragged against another is held at the surface, and no row claims an overlap that is not there', () => {
  // the contact page's own drag: gravity off, a wide band, the gear pulled out of the crescent's mouth across a tip
  const sc = SC.pair({ a: 'crescent', b: 'gear' }), w = sc.world, B = sc.B;
  S.setPose(B, 0.297, 0.018, 0.26);
  const step = () => { S.stepWorld(w); const keep = w.grab ? 0.9 : 0.8; B.vx *= keep; B.vy *= keep; B.w *= keep; };
  for (let i = 0; i < 120; i++) step();
  S.grabBody(w, B, 0.304, 0.014);
  let deepest = 0;
  for (let s = 0; s < 600; s++) {
    const u = Math.min(1, s / 150);
    w.grab.tx = 0.304 + (-0.38 - 0.304) * u; w.grab.ty = 0.014 + (0.408 - 0.014) * u;
    step();
    deepest = Math.min(deepest, w.stats.minGap);
    for (const r of w.rows) assert.ok(Math.abs(r.dA - r.dB) < 0.02 * r.sPair + 1e-9, `step ${s}: a row with dA ${r.dA} and dB ${r.dB}`);
  }
  assert.ok(deepest > -1e-3, `deepest overlap while dragging ${deepest}`);
  // the true overlap, from the two fields themselves on a grid
  S.beginStep(sc.A, w.t, w.t); S.beginStep(B, w.t, w.t);
  let inside = 0;
  for (let x = -0.4; x < 0.6; x += 0.004) for (let y = -0.4; y < 0.4; y += 0.004) inside = Math.min(inside, Math.max(S.evalWorld(sc.A, x, y), S.evalWorld(B, x, y)));
  assert.ok(inside > -1e-3, `the shapes overlap by ${inside}`);
});

test('a stack comes to rest and stays there', () => {
  for (const n of [5, 8]) {
    const sc = SC.stack({ n }), pen = run(sc.world, 1200);
    assert.ok(pen > -5e-4, `stack of ${n}: deepest overlap ${pen}`);
    assert.ok(restSpeed(sc.world, sc.boxes) < 1e-6, `stack of ${n} at rest`);
    sc.boxes.forEach((b, i) => assert.ok(Math.abs(b.y - sc.rest(i)) < 1e-4, `box ${i} sits at its height`));
    // every contact carries the weight above it
    const g = 9.81, weightAbove = (i) => sc.boxes.slice(i).reduce((s, b) => s + b.mass * g, 0);
    for (let i = 0; i < n; i++) {
      const load = -sc.world.rows.filter((r) => r.B === sc.boxes[i] && r.A.index === i).reduce((s, r) => s + r.lam, 0);
      assert.ok(Math.abs(load - weightAbove(i)) < 1e-3 * weightAbove(i), `load under box ${i}: ${load} v ${weightAbove(i)}`);
    }
  }
});

test('a re-search of a resting pair returns the rows it already had', () => {
  const sc = SC.stack({ n: 2 });
  let prev = '', changes = 0, searches = 0;
  run(sc.world, 960, (s) => {
    searches += sc.world.stats.searched;
    const sig = sc.world.rows.map((r) => `${r.A.index}${r.B.index}:${r.XB[0].toFixed(4)}`).join(' ');
    if (s > 240 && sig !== prev) changes++;
    prev = sig;
  });
  assert.ok(searches > 50);
  assert.equal(changes, 0);
});

test('more sweeps are needed as the mass ratio grows', () => {
  const few = SC.stack({ n: 3, ratio: 100, iterations: 20 }), many = SC.stack({ n: 3, ratio: 100, iterations: 40 });
  run(few.world, 1200); run(many.world, 1200);
  assert.ok(restSpeed(many.world, many.boxes) < 1e-5, 'a 100 : 1 stack rests with 40 sweeps');
  assert.ok(restSpeed(few.world, few.boxes) > 1e-3, 'the page says 20 sweeps are not enough for 100 : 1; if this fails, the text is out of date');
});

test('friction: one box holds, one slides at g (sin - mu cos), a disc rolls at 2/3 g sin', () => {
  const sc = SC.slope(), w = sc.world, th = sc.angle, g = 9.81;
  const along = (b) => b.vx * Math.cos(th) - b.vy * Math.sin(th);
  const [holds, slides] = sc.boxes;
  run(w, 60);
  const v0 = [slides, sc.disc].map(along);
  run(w, 60);
  const acc = [slides, sc.disc].map((b, i) => (along(b) - v0[i]) / 0.25);
  assert.ok(Math.hypot(holds.vx, holds.vy) < 1e-8, 'the box with friction 0.8 does not move');
  const wantSlide = g * (Math.sin(th) - 0.2 * Math.cos(th)), wantRoll = 2 / 3 * g * Math.sin(th);
  assert.ok(Math.abs(acc[0] - wantSlide) < 0.01 * wantSlide, `sliding ${acc[0]} v ${wantSlide}`);
  assert.ok(Math.abs(acc[1] - wantRoll) < 0.02 * wantRoll, `rolling ${acc[1]} v ${wantRoll}`);
  assert.ok(Math.abs(along(sc.disc) + sc.disc.w * 0.09) < 0.01 * along(sc.disc), 'the disc rolls without slipping');
  const pen = run(w, 1800);
  assert.ok(pen > -5e-4, `deepest overlap ${pen}`);
  assert.ok(restSpeed(w, [...sc.boxes, sc.disc]) < 1e-6, 'everything has stopped against the wall');
});

test('a pile of mixed shapes stays in its bin and comes to rest', () => {
  const sc = SC.pile(), pen = run(sc.world, 1440);
  assert.ok(pen > -1e-3, `deepest overlap ${pen}`);
  for (const b of sc.bodies) assert.ok(Math.abs(b.x) < 1.05 && b.y > 0 && b.y < 2, `${b.name} is in the bin`);
  assert.ok(restSpeed(sc.world, sc.bodies) < 1e-4, 'pile at rest');
});

test('a ring swings on a peg without passing through it', () => {
  const sc = SC.peg();
  const pen = run(sc.world, 1440, () => assert.ok(Math.hypot(sc.ring.x - sc.pin.x, sc.ring.y - sc.pin.y) < 0.24, 'the ring stays on the peg'));
  assert.ok(pen > -1e-3, `deepest overlap ${pen}`);
});

test('a driven field crawls by friction, and only by friction', () => {
  const trial = (o) => {
    const sc = SC.crawler({ obstacle: false, ...o }), x0 = sc.bar.x;
    const pen = run(sc.world, 480), x1 = sc.bar.x;
    run(sc.world, 480);
    return { start: x1 - x0, speed: (sc.bar.x - x1) / 2, ideal: sc.ideal(), pen, sc };
  };
  const grip = trial({}), back = trial({ direction: -1 }), ice = trial({ mu: 0 }), still = trial({ amplitude: 0 });
  assert.ok(grip.ideal > 0.1);
  assert.ok(Math.abs(grip.speed + grip.ideal) < 0.05 * grip.ideal, `crawl speed ${grip.speed} v ${-grip.ideal}`);
  assert.ok(Math.abs(back.speed - back.ideal) < 0.05 * back.ideal, `reversed ${back.speed}`);
  assert.ok(Math.abs(ice.start) < 1e-3 && Math.abs(ice.speed) < 1e-3, `without friction it goes nowhere: ${ice.start}, ${ice.speed}`);
  assert.ok(Math.abs(still.start) < 1e-6 && Math.abs(still.speed) < 1e-6, 'without the wave it goes nowhere');
  for (const t of [grip, back, ice]) assert.ok(t.pen > -5e-4, `deepest overlap ${t.pen}`);
  // parameters changed while it runs: shape stays continuous, so nothing jumps
  const sc = SC.crawler({ obstacle: true });
  run(sc.world, 240);
  sc.set({ frequency: 3, amplitude: 0.006 });
  let jump = 0, lastY = sc.bar.y;
  run(sc.world, 240, () => { jump = Math.max(jump, Math.abs(sc.bar.y - lastY)); lastY = sc.bar.y; });
  assert.ok(jump < 2e-3, `largest move of the centre in one step after a change: ${jump}`);
  assert.ok(sc.load.x < 0.09, 'the crawler pushes the crate');
});

test('a field that changes in time lifts a box without dragging it', () => {
  const sc = SC.bump(), x0 = sc.box.x;
  let top = 0;
  const pen = run(sc.world, 2400, () => { top = Math.max(top, sc.box.y); });
  assert.ok(top > 0.08 + 0.05, `the bump lifts the box: ${top}`);
  assert.ok(Math.abs(sc.box.x - x0) < 0.05, `and leaves it where it was: moved ${sc.box.x - x0}`);
  assert.ok(pen > -1e-3, `deepest overlap ${pen}`);
});
