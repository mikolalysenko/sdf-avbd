#!/usr/bin/env node
// node scripts/benchmark_report.mjs REVISION OUTPUT_DIR SUITE_LOG [CHECKS_DIR]
// Publish a small, reproducible subset of a completed run. Read both
// passes and failures from the actual verifier, including its automatic
// velocity check. No trajectories or GPU access are needed by the site.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { threadTraces } from './thread_report.mjs';
import { jsonReport, reportChecks } from './report_checks.mjs';
import { openTrajectory, settlingReport } from './settling_report.mjs';
import { impactReport } from './impact_report.mjs';

const [revision, dir, log, checksDir] = process.argv.slice(2);
assert.ok(log && /^[a-f0-9]{7,40}$/.test(revision), 'Expected REVISION OUTPUT_DIR SUITE_LOG');
const report = fs.readFileSync(log, 'utf8');
const rows = [...report.matchAll(/^\[(PASS|FAIL)\]\s+(\w+)\s+\((\d+)\/(\d+) checks\)\s+p50=([.\d]+) ms/gm)];
const files = fs.readdirSync('scenarios').filter(f => /^\d\d_.*\.json$/.test(f)).sort();
assert.equal(rows.length, files.length, 'Missing suite results');
const passed = rows.filter(r => r[1] === 'PASS').length;
assert.ok(report.includes(`Summary: ${passed}/${files.length} scenarios passed.`), 'Missing suite summary');

let gpu, threadId;
const scenes = files.map((file, i) => {
  const [, status, id, done, total, p50] = rows[i];
  const s = JSON.parse(fs.readFileSync(path.join('scenarios', file), 'utf8'));
  const header = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
  const st = header.stats;
  assert.equal(id, s.id);
  assert.equal(header.scenario_id, id);
  assert.equal(header.format, 'sdp-trajectory-bin-1');
  assert.equal(header.times.at(-1), s.duration);
  assert.equal(st.sleeping_enabled, false);
  assert.equal(st.total_steps, Math.round(s.duration / s.dt));
  gpu ??= st.gpu_device;
  assert.equal(st.gpu_device, gpu);
  const median = st.step_ms_nosleep_p50;
  assert.ok(Number.isFinite(median) && median > 0 && Math.abs(median - Number(p50)) <= 0.000501, id);
  assert.ok(st.step_ms_p95 >= median);
  assert.equal(Number(total), s.checks.length + 1);
  assert.equal(status === 'PASS', done === total);
  const limit = s.checks.find(c => c.key === 'step_ms_nosleep_p50').max;
  assert.ok(status === 'FAIL' || median <= limit);
  const dynamic = s.bodies.filter(b => b.motion === 'dynamic').reduce((count, body) =>
    count + (body.generator ? body.count.reduce((a, b) => a * b, 1) : 1), 0);
  if (dynamic === 1 && s.checks.some(c => c.type === 'screw_lead')) threadId = s.id;
  const results = checksDir && reportChecks(path.join(checksDir, id + '.verify.txt'), s);
  if (results) assert.equal(results.filter(([ok]) => ok).length, Number(done), id);
  return { id, dynamic, checks: Number(total), passed: Number(done), results,
    steps: st.total_steps, p50_ms: median, p95_ms: st.step_ms_p95, limit_ms: limit };
});
assert.ok(threadId);
const thread = await openTrajectory(path.join('scenarios', threadId + '.json'), path.join(dir, threadId));
const [{ samples, speed }] = threadTraces(thread);
const trace = { id: threadId, hz: thread.raw.output_hz, columns: ['height_mm', 'clockwise_turns'], samples,
  speed_columns: ['pose_turns_per_second', 'stored_turns_per_second'], speed };
// Track motion between samples on the large piles, where the
// automatic velocity check skips the sparsely sampled trajectory.
for (const scene of scenes) {
  if (scene.dynamic < 1024) continue;
  const trajectory = await openTrajectory(path.join('scenarios', scene.id + '.json'), path.join(dir, scene.id));
  scene.settling = settlingReport(trajectory);
  scene.impact = impactReport(trajectory);
  if (scene.impact && scene.results) {
    const k = trajectory.raw.checks.findIndex(c => c.type === 'displaced_count' && !c.bodies);
    const count = scene.results[k + 1][1].match(/: (\d+) bodies displaced/);
    assert.equal(scene.impact.samples.at(-1).total, Number(count?.[1]), scene.id);
  }
}
const date = fs.statSync(log).mtime.toISOString().slice(0, 10);
console.log(jsonReport({ revision, date, gpu, sleeping: false, scenes, trace }));
