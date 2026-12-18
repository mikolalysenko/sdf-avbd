import assert from 'node:assert/strict';
import { matVec, quatToMat } from '../src/core/math.js';

// Use the same center of mass as the displacement check. A rotating
// asymmetric body can move its origin while keeping its center fixed.
function center(b, frame, i) {
  const k = 13 * i;
  const r = matVec(quatToMat(frame.subarray(k + 3, k + 7)), b.comRef);
  return [frame[k] + r[0], frame[k + 1] + r[1], frame[k + 2] + r[2]];
}

// Side elevation of a rigid grid and one impactor. A cell counts
// members of its original row along y, wherever they have moved.
export function impactReport({ raw, bodies, times, framesFrom }) {
  const check = raw.checks?.find(c => c.type === 'displaced_count' && !c.bodies);
  if (!check || times.length < 2 || times.at(-1) !== check.at) return;
  const grid = raw.bodies.find(b => b.motion === 'dynamic' && b.generator === 'grid_3d');
  if (!grid?.name_prefix || bodies.some(b => b.m)) return;
  const [nx, ny, nz] = grid.count;
  if (nx * ny * nz + 1 !== bodies.length || grid.stagger?.[0] || !(grid.spacing[0] > 0 && grid.spacing[2] > 0)) return;
  const index = bodies.findIndex(b => !b.name.startsWith(grid.name_prefix));
  assert.ok(index >= 0);
  const samples = [];
  let start;
  for (const frame of framesFrom(0)) {
    assert.equal(frame.length, 13 * bodies.length);
    if (!start) start = bodies.map((b, i) => center(b, frame, i));
    const bins = new Uint32Array(nx * nz);
    let moved = 0, total = 0;
    const projectile = center(bodies[index], frame, index);
    for (let i = 0; i < bodies.length; i++) {
      const [x, y, z] = i === index ? projectile : center(bodies[i], frame, i);
      const [x0, y0, z0] = start[i];
      const distance = Math.hypot(x - x0, y - y0, z - z0);
      assert.ok(Number.isFinite(distance));
      if (distance < check.min_displacement) continue;
      total++;
      if (i === index) continue;
      // grid_3d expands in x, y, z order, with z changing fastest.
      const k = i < index ? i : i - 1;
      bins[Math.floor(k / (ny * nz)) * nz + k % nz]++;
      moved++;
    }
    const cells = [];
    bins.forEach((n, i) => { if (n) cells.push([i, n]); });
    samples.push({ time_s: times[samples.length], moved, total, cells,
      center_mm: [projectile[0], projectile[2]].map(v => Math.round(v * 1000)) });
  }
  assert.equal(samples.length, times.length);
  const xz = a => [a[0], a[2]].map(v => Math.round(v * 1e6) / 1e3);
  return { grid: grid.count, origin_mm: xz(grid.origin), spacing_mm: xz(grid.spacing),
    threshold_mm: check.min_displacement * 1000, samples };
}
