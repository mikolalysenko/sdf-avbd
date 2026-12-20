import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const json = path => JSON.parse(readFileSync(new URL('../' + path, import.meta.url)));
const profile = json('web/collisions/profile.json');

test('GPU contact profile includes every configured step and accounts for both queues', () => {
  const reference = json('web/benchmarks/latest.json');
  assert.equal(profile.sleeping, false);
  assert.match(profile.revision, /^[a-f0-9]{7,40}$/);
  assert.deepEqual(profile.scenes.map(s => s.id), reference.scenes.map(s => s.id));
  for (const row of profile.scenes) {
    const input = json('scenarios/' + row.id + '.json');
    assert.equal(row.steps, Math.round(input.duration / input.dt));
    assert.ok(Number.isSafeInteger(row.ticksPerStep) && row.ticksPerStep >= 1);
    for (const value of Object.values(row.sums)) assert.ok(Number.isSafeInteger(value) && value >= 0);
    const { candidates, carried, search, swept, seeds, rows } = row.sums;
    assert.ok(candidates >= carried + search && search >= swept);
    assert.ok(seeds <= 16 * search && rows <= 8 * (search + carried));
    for (const stage of [row.broadMs, row.narrowMs, row.combinedMs]) {
      assert.ok(stage.p50 > 0 && stage.p50 <= stage.p95 && Number.isFinite(stage.p95));
      assert.ok(row.combinedMs.p50 >= stage.p50 && row.combinedMs.p95 >= stage.p95);
    }
  }
});

const trace = json('web/collisions/trace.json');
const drop = json('web/collisions/glancing.json');
const cradle = json('web/collisions/cradle.json');
const animation = json('scenarios/08_portable_hole_and_wave.json');
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const near = (x, y, tol) => assert.ok(Math.abs(x - y) <= tol, `${x} vs ${y} (±${tol})`);

test('recorded glyphs are unilateral 3D point loads with Coulomb friction and a shared application point', () => {
  assert.equal(trace.revision, profile.revision);
  const tracks = [[trace.cradle, cradle], [trace.wave, animation],
    ...[trace.drops, trace.stiff].flatMap(runs => Object.values(runs).map(t => [t, drop]))];
  for (const [track, input] of tracks) {
    assert.equal(track.fps, input.output_hz);
    assert.equal(track.frames.length, 1 + input.duration * track.fps);
    for (const frame of track.frames) {
      for (const row of frame.rows) {
        const { p, n, ft, T, N, mu } = row;
        near(Math.hypot(...n), 1, 1e-6);
        near(Math.hypot(...ft), T, 1e-6);
        near(dot(n, ft), 0, 1e-6);
        near(row.partsX.reduce((sum, v) => sum + v, 0), row.slipX, 3e-7);
        assert.ok(Math.abs(row.slipX) <= row.slip + 3e-7);
        assert.ok(N >= 0 && T >= 0 && T <= mu * N + 5e-6);
        const force = n.map((v, i) => v * N + ft[i]);
        near((p[2] - frame.z) * force[0] - (p[0] - frame.x) * force[2], row.torque, 1e-6);
      }
    }
  }
});

test('the 2D teaching grid is bounded separately from the recorded 3D search and two supporting rows', () => {
  const { panel, frames, mass } = trace.cradle;
  assert.equal(panel.seeds.length, 8);
  for (const [i, n] of panel.gridSizes.entries()) {
    assert.equal(panel.grids[i].length, n * n);
    for (const [a, b, bound] of panel.grids[i]) {
      near(2 * Math.max(a, b) - Math.SQRT2 * panel.extent / n, bound, 2e-7);
    }
  }
  const { rows } = frames[1];
  assert.equal(rows.length, 2);
  assert.ok(rows[0].n[0] * rows[1].n[0] < 0);
  for (const r of rows) {
    assert.ok(r.gap < 0);
    assert.ok(panel.seeds.some(s => s.end && Math.abs(s.end[0] - r.p[0]) < 0.00001));
  }
  const net = axis => rows.reduce((v, r) => v + r.N * r.n[axis], 0);
  near(net(0), 0, 0.001);
  near(net(2), mass * 9.81, 0.01);
});

test('the replay distinguishes an unloaded row, saturated friction and friction below the limit', () => {
  for (const [k, { frames }] of Object.entries(trace.drops)) {
    for (const f of frames) for (const r of f.rows) near(r.mu, Number(k), 1e-6);
  }
  const dry = trace.drops[0].frames;
  const f = trace.drops[0.3].frames;
  near(dry[32].vx, 0.7, 0.0001);
  assert.ok(f[32].vx < 0.25 && f[25].s < -0.45);
  const first = f[19].rows[0], nearMiss = f[20].rows[0], later = f[27].rows[0];
  near(first.N, 11.39, 0.01);
  near(first.T, first.N * first.mu, 0.00001);
  assert.ok(first.ft[0] < 0 && first.load < 0 && first.torque > 0);
  assert.ok(nearMiss.gap > 0 && nearMiss.N === 0 && nearMiss.T === 0);
  assert.ok(later.T > 0 && later.T < later.mu * later.N);
});

test('the wave, the moving cut and the swept search correspond to the published examples', () => {
  const { wave, hole, guard } = trace;
  near(wave.frames.at(-1).x - wave.frames[2 * wave.fps].x, -0.120079, 0.000001);
  assert.ok(wave.frames[120].rows[0].ft[0] > 0 && wave.frames[120].rows[0].n[0] < 0);
  assert.equal(hole.frames.length, 1 + animation.duration * animation.output_hz);
  near(hole.frames.at(-1).z, -0.141032, 0.000001);
  const plate = json('scenarios/12_thin_plates_and_cards.json');
  const p = plate.bodies.find(b => b.name === guard.moving);
  near(guard.predicted[0] - guard.start[0], p.vel[0] * guard.tickDt, 1e-7);
  assert.ok(guard.start[0] < -p.shape.r && guard.predicted[0] > p.shape.r);
  near(guard.fraction, 0.592, 0.001);
  assert.ok(guard.normal[0] < -0.99);
});

test('each impact map counts the same displaced bricks in both projections', () => {
  const data = json('web/collisions/displacements.json');
  assert.deepEqual(data.dimensions, [64, 80, 20]);
  assert.equal(data.frames.length, 16);
  assert.equal(data.threshold, 0.05);
  for (const f of data.frames) {
    assert.equal(f.depth.length, 64);
    assert.equal(f.depth.reduce((sum, n) => sum + n, 0), f.bricks);
    assert.equal(f.face.reduce((sum, [y, z, n]) => {
      assert.ok(y >= 0 && z >= 0 && y < 80 && z < 20 && n > 0 && n <= 12);
      return sum + n;
    }, 0), f.bricks);
    assert.ok(f.depth.slice(12).every(n => n === 0));
  }
  const last = data.frames.at(-1);
  assert.equal(last.bricks, 643);
  assert.equal(last.wrecker, true);
  assert.equal(last.bricks + Number(last.wrecker), 644);
});

test('the second material compresses less at every measured coefficient', () => {
  const minimum = track => 2000 * track.radius * Math.exp(Math.min(...track.frames.map(f => f.s)));
  assert.deepEqual(Object.keys(trace.stiff), Object.keys(trace.drops));
  for (const [key, track] of Object.entries(trace.stiff)) {
    assert.ok(minimum(track) > minimum(trace.drops[key]));
    for (const f of track.frames) {
      assert.ok(f.rows.length <= 1);
      for (const r of f.rows) near(r.mu, Number(key), 1e-6);
    }
  }
  near(minimum(trace.stiff[0.3]), 44.14, 0.005);
  near(minimum(trace.drops[0.3]), 37.53, 0.005);
  near(trace.stiff[0.3].frames[23].s, -0.3070351, 1e-6);
});

test('at 104.17 ms a faster recovering material reverses slip and friction while both centres move right', () => {
  const a = trace.drops[.3].frames[25], b = trace.stiff[.3].frames[25];
  near(a.vx, b.vx, .001);
  assert.ok(a.vx > 0 && b.vx > 0);
  const soft = a.rows[0], stiff = b.rows[0];
  near(soft.slipX, .247, .0005);
  near(stiff.slipX, -.026, .0005);
  assert.ok(stiff.partsX[0] + stiff.partsX[1] > 0 && stiff.partsX[2] < -.20);
  near(soft.ft[0], -1.893, .0005);
  near(stiff.ft[0], .546, .0005);
});

test('only teaching inputs accept material settings or a paused frame', async () => {
  const { lessons, configureLesson, lessonSteps, lessonLink } = await import('../web/collisions/lessons.js');
  const input = structuredClone(drop), lesson = lessons.find(l => l.id === drop.id);
  const playback = { nFrames: 61, stepsPerFrame: 4 };
  const query = new URLSearchParams('mu=0.6&frame=25&E=6000&outline=modulus');
  assert.equal(lessonSteps(lesson, query, playback), 100);
  assert.equal(lessonSteps(lesson, new URLSearchParams('frame=500'), playback), 0);
  assert.equal(lessonSteps({}, query, playback), 0);
  assert.deepEqual(configureLesson(input, {}, query), drop);
  assert.ok(configureLesson(input, lesson, query).bodies.every(b => b.mu === 0.6));
  assert.equal(input.bodies[1].material.E, 6000);
  const link = new URL(lessonLink(lesson, query));
  assert.equal(link.hash, '#forces');
  for (const [name, value] of query) assert.equal(link.searchParams.get(name), value);
  const invalid = configureLesson(structuredClone(drop), lesson, new URLSearchParams('mu=-1&E=300'));
  assert.deepEqual(invalid.bodies, drop.bodies);
});
