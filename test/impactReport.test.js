import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { impactReport } from '../scripts/impact_report.mjs';

test('Impact counts use center of mass, original rows and current displacement', () => {
  const raw = {
    bodies: [{ motion: 'dynamic', generator: 'grid_3d', name_prefix: 'tile_',
      count: [2, 2, 2], origin: [1, 2, 3], spacing: [0.12, 0.12, 0.1] }],
    checks: [{ type: 'displaced_count', min_displacement: 0.05, at: 0.2 }],
  };
  const bodies = Array.from({ length: 9 }, (_, i) => ({
    name: i ? 'tile_' + i : 'projectile', comRef: [0.03, 0, 0],
  }));
  const initial = new Float32Array(13 * bodies.length);
  for (let i = 0; i < bodies.length; i++) initial[i * 13 + 3] = 1;
  const middle = initial.slice();
  middle[2] = 0.25;
  // A half turn around z moves the first center by 60 mm. For the second
  // body the origin translates just enough to keep its center still.
  for (const i of [1, 2]) middle.set([0, 0, 0, 1], i * 13 + 3);
  middle[13 * 2] = 0.06;
  middle[13 * 3 + 1] = 2;
  middle[13 * 8] = -1;
  const final = middle.slice();
  final[13 * 3 + 1] = 0;
  const run = { raw, bodies, times: [0, 0.1, 0.2], framesFrom: i => [initial, middle, final].slice(i) };
  const data = impactReport(run);
  assert.deepEqual(data.spacing_mm, [120, 100]);
  assert.deepEqual(data.origin_mm, [1000, 3000]);
  assert.deepEqual(data.samples, [
    { time_s: 0, moved: 0, total: 0, cells: [], center_mm: [30, 0] },
    { time_s: 0.1, moved: 3, total: 4, cells: [[0, 2], [3, 1]], center_mm: [30, 250] },
    { time_s: 0.2, moved: 2, total: 3, cells: [[0, 1], [3, 1]], center_mm: [30, 250] },
  ]);
  assert.equal(impactReport({ ...run, raw: { ...raw, checks: [] } }), undefined);
});

test('Published impact replay accounts for the verifier total and every sample', () => {
  const read = path => JSON.parse(readFileSync(new URL('../' + path, import.meta.url), 'utf8'));
  const scene = read('web/benchmarks/latest.json').scenes.find(s => s.impact);
  const raw = read('scenarios/' + scene.id + '.json');
  const { grid: [nx, ny, nz], samples, threshold_mm } = scene.impact;
  const check = raw.checks.findIndex(c => c.type === 'displaced_count');
  assert.equal(threshold_mm, raw.checks[check].min_displacement * 1000);
  assert.equal(samples.length, Math.round(raw.duration * raw.output_hz) + 1);
  assert.equal(samples[0].total, 0);
  for (const [i, { time_s, cells, moved, total }] of samples.entries()) {
    assert.ok(Math.abs(time_s - i / raw.output_hz) < 1e-8);
    assert.ok(cells.every(([k, n]) => k >= 0 && k < nx * nz && n > 0 && n <= ny));
    assert.equal(new Set(cells.map(([k]) => k)).size, cells.length);
    assert.equal(cells.reduce((sum, [, n]) => sum + n, 0), moved);
    assert.ok(total === moved || total === moved + 1);
  }
  const result = scene.results[check + 1][1];
  assert.ok(result.includes(': ' + samples.at(-1).total + ' bodies displaced'));
});
