import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';
import { previousPeaks, previousSettling, stepComparison, threadLanding } from '../web/benchmarks/compare.js';

const read = path => JSON.parse(readFileSync(new URL('../' + path, import.meta.url), 'utf8'));
const report = name => read('web/benchmarks/' + name + '.json');

test('Every translated thread compares the same checks with an unshifted seat height', () => {
  const data = report('thread-offsets');
  const fixture = read('scenarios/04_vthread_nut_and_bolt.json');
  assert.equal(data.sleeping, false);
  assert.notEqual(data.candidate, data.baseline);
  assert.deepEqual(data.runs.map(r => r.offset_m), [0, 123, -4444, 4444, 100000]);
  for (const row of data.runs) {
    for (const run of [row.baseline, row.candidate]) {
      assert.ok(Number.isFinite(run.height_mm));
      assert.ok(Number.isFinite(run.seat_mean_mm));
      const seat = fixture.checks.findIndex(c => c.observable === 'pos.z');
      assert.equal(run.results[seat + 1][0], Math.abs(run.seat_mean_mm - 78) <= 2);
      assert.equal(run.results.length, fixture.checks.length + 1);
      assert.equal(run.pass, run.results.every(([pass]) => pass));
      assert.ok(run.results[1][1].startsWith(fixture.checks[0].label));
    }
    assert.equal(row.candidate.dtype, row.offset_m ? 'float64' : 'float32');
    assert.equal(row.candidate.pass, true);
    assert.ok(Math.abs(row.candidate.height_mm - 78) <= 0.01);
  }
});

test('The step-rate report includes the shipped 512-body pile and its coarse rates', () => {
  const data = report('pile-rates');
  const example = read('examples/mesh_pile_512.json');
  assert.equal(data.sleeping, false);
  assert.match(data.revision, /^[a-f0-9]{7,40}$/);
  assert.deepEqual(data.rates.map(row => row.hz), [30, 60, 120]);
  const full = data.rates.at(-1);
  assert.equal(1 / full.hz, example.dt);
  assert.equal(full.output_hz, example.output_hz);
  const limit = (type, frames = 'final') =>
    example.checks.find(c => c.type === type && (c.frames ?? 'final') === frames).max;
  for (const row of data.rates) {
    assert.ok(row.pass);
    assert.ok(Number.isInteger(row.substeps) && row.substeps >= 1);
    assert.equal(row.hz % row.output_hz, 0);
    assert.ok(row.final_m >= 0 && row.final_m <= limit('penetration'));
    assert.ok(row.peak_m >= row.final_m && row.peak_m <= limit('penetration', 'all'));
    assert.ok(row.speed_m_s >= 0 && row.speed_m_s <= limit('speed'));
  }
});

test('Settling comparisons require matching time windows, targets and definitions of slow motion', () => {
  const { gyroids, meshes } = report('settling-prior');
  const suite = report('latest'), examples = report('examples');
  for (const [run, scenes, earlier] of [[suite, suite.scenes.filter(s => s.settling), gyroids],
    [examples, examples.groups.meshes, meshes]]) {
    assert.equal(earlier.records.length, scenes.length);
    const prior = { ...earlier, revision: 'earlier' };
    for (const { settling: current } of scenes) {
      const old = previousSettling(run, current, prior);
      assert.equal(old?.scene, current.scene);
      for (const props of [{ revision: run.revision }, { gpu: 'other' }, { sleeping: true }, { records: [] }]) {
        assert.equal(previousSettling(run, current, { ...prior, ...props }), null);
      }
      for (const props of [{ start_s: current.start_s + 0.1 }, { end_s: 0 }, { frames: current.frames + 1 },
        { rigid: current.rigid - 1 }, { speed_limit_m_s: 1 }, { skip_prefix: 'different' },
        { quiet: -1 }, { quiet: current.rigid + 1 }, { travel_bound_mm: { p50: 2, p99: 1, max: 5 } }]) {
        assert.equal(previousSettling(run, current, { ...prior, records: [{ ...old, ...props }] }), null);
      }
    }
  }
});

test('Peak comparisons pair the same targets, samples and speed limit on the same GPU', () => {
  const prior = report('mesh-prior');
  const data = report('examples');
  for (const scene of data.groups.meshes) {
    const different = { ...prior, revision: 'earlier' };
    const speed = scene.settling.linear_speed;
    const peaks = previousPeaks(data, scene, different);
    assert.deepEqual(peaks.map(p => p.time_s), speed.peaks.map(p => p.time_s));
    const old = prior.scenes.find(s => s.name === scene.name);
    for (const peak of peaks) {
      assert.equal(peak.above > 0, peak.max_m_s > speed.limit_m_s);
      assert.ok(peak.fastest || peak.max_m_s === 0);
    }
    for (const props of [{ gpu: 'other' }, { sleeping: true }, { revision: data.revision }, { scenes: [] }]) {
      assert.equal(previousPeaks(data, scene, { ...different, ...props }), null);
    }
    for (const props of [{ rigid: old.rigid + 1 }, { limit_m_s: 1 }, { peaks: peaks.slice(1) },
      { peaks: peaks.map(p => ({ ...p, time_s: p.time_s + 0.01 })) }]) {
      assert.equal(previousPeaks(data, scene, { ...different, scenes: [{ ...old, ...props }] }), null);
    }
  }
});

test('Full-step comparisons match scenarios by ID and retain both signs before rounding', () => {
  const fixed = report('latest'), release = report('release');
  release.scenes.reverse();
  for (const metric of ['p50_ms', 'p95_ms']) {
    const { rows, extent } = stepComparison(fixed, release, metric);
    assert.equal(extent, Math.max(...rows.map(r => Math.abs(r.change))));
    for (const [i, scene] of fixed.scenes.entries()) {
      const prior = release.scenes.find(s => s.id === scene.id);
      const { before, after, change } = rows[i];
      assert.equal(before, prior[metric]);
      assert.equal(after, scene[metric]);
      assert.ok(Math.abs((1 + change / 100) * before - after) < 1e-10);
    }
  }
  const same = stepComparison(fixed, fixed, 'p50_ms');
  assert.ok(same.rows.every(r => r.change === 0));
  assert.equal(same.extent, 0);
});

test('A comparison requires matching devices, workloads and positive step times', () => {
  const data = report('latest');
  const compare = other => stepComparison(data, other, 'p50_ms');
  for (const field of [{ gpu: 'Other' }, { sleeping: true }, { scenes: data.scenes.slice(1) }]) {
    assert.equal(compare({ ...data, ...field }), null);
  }
  for (const field of [{ id: 'unknown' }, { steps: 0 }, { dynamic: 0 }, { p50_ms: 0 }, { p50_ms: NaN }]) {
    const other = structuredClone(data);
    Object.assign(other.scenes[0], field);
    assert.equal(compare(other), null);
  }
});

test('The benchmark table and profiler describe the same ordered set of complete runs', () => {
  const files = readdirSync(new URL('../scenarios/', import.meta.url)).filter(f => /^\d\d_.*\.json$/.test(f)).sort();
  const scenarios = files.map(f => read('scenarios/' + f));
  const steps = scenarios.map(s => [s.id, Math.round(s.duration / s.dt)]);
  for (const build of [report('latest'), report('release'), report('solver')]) {
    assert.deepEqual(build.scenes.map(s => [s.id, s.steps]), steps);
    if (build.order) {
      assert.deepEqual(build.order, ['baseline', 'candidate', 'candidate', 'baseline']);
      for (const scene of build.scenes) for (const stage of ['graph', 'solver', 'recovery']) {
        const times = scene.ms[stage];
        assert.equal(times.length, 2);
        assert.ok(times.every(t => Number.isFinite(t) && t > 0));
      }
      continue;
    }
    assert.equal(build.sleeping, false);
    for (const [i, scene] of build.scenes.entries()) {
      assert.equal(scene.checks, scenarios[i].checks.length + 1);
      assert.equal(scene.results.length, scene.checks);
      assert.equal(scene.results.filter(([ok]) => ok).length, scene.passed);
      assert.ok(scene.p95_ms >= scene.p50_ms && scene.p50_ms > 0);
    }
  }
});

test('Seating and stopping use sustained height, unchanged turns and zero stored spin', () => {
  const sample = (z, turns, spin = 0) => [[z, turns], [0, spin]];
  const trace = rows => ({ samples: rows.map(r => r[0]), speed: rows.map(r => r[1]) });
  const seat = sample(78, 1);
  const above = sample(80, 1);
  const end = sample(78, 1.2);
  const rows = [seat, above, seat, sample(78, 1.1), sample(78, 1.2, 0.1), end, end];
  assert.deepEqual(threadLanding(trace(rows), 78), { seated: 2, stopped: 5 });
  assert.deepEqual(threadLanding(trace(rows.slice(0, -1)), 78), { seated: 2, stopped: null });
  assert.deepEqual(threadLanding(trace([above, seat]), 78), { seated: null, stopped: null });
  assert.deepEqual(threadLanding(report('release').trace, 78), { seated: null, stopped: null });
  const current = report('latest').trace;
  const { seated, stopped } = threadLanding(current, 78);
  assert.ok(seated > 0 && stopped >= seated);
  assert.ok(current.samples.slice(seated).every(([z]) => Math.abs(z - 78) <= 0.05));
  assert.ok(current.samples.slice(stopped).every(([, turns]) => turns === current.samples.at(-1)[1]));
  assert.ok(current.speed.slice(stopped).every(([, spin]) => spin === 0));
});

test('The V-thread scrubber aligns both builds and differentiates unwrapped turns', () => {
  const { trace: a } = report('latest'), { trace: b } = report('release');
  const s = read('scenarios/' + a.id + '.json');
  for (const trace of [a, b]) {
    const { hz, samples, speed } = trace;
    assert.equal(trace.id, s.id);
    assert.equal(hz, s.output_hz);
    assert.equal(samples.length, Math.round(s.duration * hz) + 1);
    assert.equal(speed.length, samples.length);
    for (const [i, [pose, stored]] of speed.entries()) {
      assert.ok(Number.isFinite(stored) && Number.isFinite(pose));
      const lo = Math.max(0, i - 1), hi = Math.min(samples.length - 1, i + 1);
      const change = samples[hi][1] - samples[lo][1];
      // Published turns round to 1e-4, speed to 1e-5. The generator
      // takes the difference before rounding either endpoint.
      const dt = (hi - lo) / hz;
      assert.ok(Math.abs(change - pose * dt) <= 1e-4 + 5e-6 * dt, 'frame ' + i);
    }
  }
});

test('Near-rest measurements cover the large official scenes and each published mesh trajectory', () => {
  const large = report('latest').scenes.filter(s => s.dynamic >= 1024);
  const meshes = report('examples').groups.meshes ?? [];
  assert.equal(large.length, 2);
  for (const { id, name, dynamic, settling } of [...large, ...meshes]) {
    assert.equal(settling.scene, id ?? name);
    const scene = read((id ? 'scenarios/' : 'examples/') + settling.scene + '.json');
    if (id) assert.equal(settling.rigid, dynamic);
    assert.equal(settling.speed_limit_m_s, 0.001);
    assert.equal(settling.frames, Math.floor(0.5 * scene.output_hz) + 1);
    assert.equal(settling.end_s, scene.duration);
    assert.ok(settling.quiet >= 0 && settling.quiet <= settling.rigid);
    const { p50, p99, max } = settling.travel_bound_mm;
    if (!settling.quiet) assert.deepEqual([p50, p99, max], [null, null, null]);
    else assert.ok(Number.isFinite(max) && p50 >= 0 && p50 <= p99 && p99 <= max);
  }
});

test('Searchable reports link to the input scenes and keep supplemental measurements separate', () => {
  const { groups, sleeping } = report('examples');
  assert.equal(sleeping, false);
  for (const [set, entries] of Object.entries(groups)) {
    assert.ok(set === 'examples' || set === 'meshes');
    const folder = 'examples';
    assert.equal(new Set(entries.map(e => e.name)).size, entries.length);
    for (const entry of entries) {
      const scene = read(folder + '/' + entry.name + '.json');
      const grid = Object.values(scene.shapes ?? {}).some(s => s.type === 'grid');
      assert.equal(entry.checks.length, scene.checks.length + 1, entry.name);
      assert.equal(set === 'meshes', grid, entry.name);
      if (grid) assert.match(entry.checks[0][1], /^all trajectory values finite: /, entry.name);
      assert.ok(entry.p50_ms > 0 && Number.isFinite(entry.p50_ms));
      assert.ok(entry.checks.every(([ok, text]) => typeof ok === 'boolean' && text.length));
      if (entry.measurements) assert.ok(entry.measurements.every(m => typeof m === 'string' && m.length));
    }
  }
});

test('Mesh speed histories cover the last samples and reproduce the final-speed check', () => {
  for (const { name, checks, settling } of report('examples').groups.meshes) {
    const scene = read('examples/' + name + '.json');
    const index = scene.checks.findIndex(c => c.type === 'speed' && (c.frames ?? 'final') === 'final');
    if (index < 0) continue;
    const { limit_m_s: limit, peaks } = settling.linear_speed;
    assert.equal(limit, scene.checks[index].max);
    assert.equal(settling.skip_prefix, scene.checks[index].skip_prefix ?? '');
    assert.equal(peaks.length, settling.frames);
    assert.equal(peaks[0].time_s, settling.start_s);
    assert.equal(peaks.at(-1).time_s, settling.end_s);
    for (const [i, sample] of peaks.entries()) {
      const { max_m_s: speed, above, fastest } = sample;
      assert.ok(i === 0 || sample.time_s > peaks[i-1].time_s);
      assert.ok(Number.isFinite(speed) && speed >= 0);
      assert.equal(Boolean(fastest), speed > 0);
      assert.ok(!fastest || !settling.skip_prefix || !fastest.startsWith(settling.skip_prefix));
      assert.ok(Number.isInteger(above) && above >= 0 && above <= settling.rigid);
      assert.equal(above > 0, speed > limit);
    }
    // The checker prepends its finite-state test.
    assert.equal(peaks.at(-1).above === 0, checks[index + 1][0], name);
    assert.ok(checks[index + 1][1].includes(peaks.at(-1).max_m_s.toPrecision(6) + ' <='), name);
  }
});

test('Scene tables and benchmark traces agree on the revision, timings and the 15 active step limits', () => {
  const data = read('web/data/results.json');
  const latest = report('latest');
  const examples = report('examples');
  assert.equal(data.commit, latest.revision);
  assert.equal(data.commit, examples.revision);
  assert.equal(data.commit, report('solver').candidate);
  assert.equal(data.environment.gpu, latest.gpu);
  assert.equal(data.environment.gpu, examples.gpu);
  assert.equal(data.environment.sleeping, false);
  const names = new Set();
  let limits = 0;
  for (const scene of data.scenes) {
    const raw = read(scene.file);
    assert.equal(scene.id, raw.id);
    assert.equal(names.has(scene.id), false);
    names.add(scene.id);
    const gate = raw.checks.find(c => c.key === 'step_ms_nosleep_p50');
    assert.equal(scene.gate_ms, gate?.max ?? null);
    if (gate) limits++;
    assert.equal(scene.runs.length, data.runs);
    for (const run of scene.runs) {
      assert.equal(run.pass, true, scene.id);
      assert.equal(run.sim_failed, false, scene.id);
      assert.equal(run.steps, Math.round(raw.duration / raw.dt));
      assert.match(run.trajectory_sha256, /^[a-f0-9]{64}$/);
      assert.ok(0 < run.step_ms_p50 && run.step_ms_p50 <= run.step_ms_p95);
      if (gate) assert.ok(run.step_ms_p50 <= gate.max, scene.id);
    }
    const row = scene.group === 'official' ? latest.scenes.find(s => s.id === scene.id)
      : Object.values(examples.groups).flat().find(s => s.name === scene.id);
    assert.equal(row.p50_ms, scene.runs[0].step_ms_p50, scene.id);
    if (scene.group === 'official') assert.equal(row.p95_ms, scene.runs[0].step_ms_p95, scene.id);
  }
  assert.equal(limits, 15);
  assert.equal(names.size, 70);
});

test('Measured counts exclude only automatic 10 Hz consistency skips', () => {
  const data = read('web/data/results.json');
  for (const [group, count, passes, skips] of [['official', 14, 96, 2], ['example', 56, 531, 0]]) {
    const rows = data.scenes.filter(s => s.group === group);
    assert.equal(rows.length, count);
    for (let i = 0; i < data.runs; i++) {
      let done = 0, omitted = 0;
      for (const row of rows) {
        const raw = read(row.file);
        const checks = row.checks.map(c => c.runs[i]);
        assert.equal(checks.length, raw.checks.length + 1, row.id);
        assert.equal(row.runs[i].total, checks.length);
        assert.equal(row.runs[i].passed, checks.filter(c => c.pass).length);
        assert.equal(row.runs[i].skipped, checks.filter(c => c.skipped).length);
        for (const [j, result] of checks.entries()) {
          assert.equal(result.pass, true);
          if (result.skipped) {
            assert.equal(row.checks[j].label, 'velocity-motion consistency');
            assert.equal(raw.output_hz, 10);
            assert.match(result.detail, /\(skipped\)$/);
            omitted++;
          } else done++;
        }
      }
      assert.equal(done, passes);
      assert.equal(omitted, skips);
    }
  }
});
