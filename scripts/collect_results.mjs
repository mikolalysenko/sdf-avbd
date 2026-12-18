#!/usr/bin/env node
// Gathers what scripts/run_results.sh left in OUT_DIR into the one JSON document the pages and RESULTS.md are
// drawn from:   node scripts/collect_results.mjs OUT_DIR > OUT_DIR/results.json
//
// Nothing is judged here. A check passes or fails as the verifier printed it; a scene passes a run when the
// simulator finished and every one of its checks passed.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { cleanRevision } from '../src/revision.js';
import { fileURLToPath } from 'node:url';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { listScenes } from '../src/site_data.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = process.argv[2];
if (!out) {
  console.error('usage: node scripts/collect_results.mjs OUT_DIR > OUT_DIR/results.json');
  process.exit(2);
}
const runDirs = fs.readdirSync(out).filter((d) => /^run\d+$/.test(d)).sort((a, b) => Number(a.slice(3)) - Number(b.slice(3)));
if (runDirs.length === 0) throw new Error(`no runN directories in ${out}`);
const commit = cleanRevision(ROOT);
for (const [i, name] of runDirs.entries()) {
  assert.equal(name, 'run' + (i + 1), 'Missing repetition');
  assert.equal(fs.readFileSync(path.join(out, name, 'revision'), 'utf8').trim(), commit,
    'Collect results in the clean checkout used for the simulation');
  for (const marker of ['started', 'finished']) {
    const value = fs.readFileSync(path.join(out, name, marker), 'utf8').trim();
    assert.ok(Number.isFinite(Date.parse(value)), name + ' is incomplete');
  }
}

function trajectoryHash(file) {
  if (!fs.existsSync(file)) return null;
  const fd = fs.openSync(file, 'r');
  const hash = createHash('sha256');
  const buf = Buffer.alloc(1024 * 1024);
  try {
    for (;;) {
      const count = fs.readSync(fd, buf, 0, buf.length, null);
      if (!count) break;
      hash.update(buf.subarray(0, count));
    }
    return hash.digest('hex');
  } finally {
    fs.closeSync(fd);
  }
}

const read = (p) => (fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null);
const round = (x, digits) => (Number.isFinite(x) ? Number(x.toFixed(digits)) : null);

// "  [PASS] label: detail". Labels may hold colons themselves, so the scene's own labels are matched first.
function parseChecks(text, labels) {
  const rows = [];
  for (const line of (text || '').split('\n')) {
    const m = /^\s*\[(PASS|FAIL)\]\s+(.*)$/.exec(line);
    if (!m) continue;
    const rest = m[2];
    const known = labels.filter((l) => rest.startsWith(l + ':') || rest === l).sort((a, b) => b.length - a.length)[0];
    const cut = known !== undefined ? known.length : rest.lastIndexOf(': ');
    const label = cut >= 0 ? rest.slice(0, cut) : rest;
    const detail = cut >= 0 ? rest.slice(cut).replace(/^:\s*/, '') : '';
    rows.push({ label, pass: m[1] === 'PASS', detail,
      ...(label === 'velocity-motion consistency' && detail.endsWith('(skipped)') && { skipped: true }) });
  }
  return rows;
}

const scenes = [];
let gpu = null;
for (const s of listScenes(ROOT)) {
  const file = path.join(ROOT, s.url);
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  const declared = (raw.checks || []).map((c) => c.label).filter(Boolean);
  const gate = (raw.checks || []).find((c) => c.type === 'self_reported' && /step_ms/.test(c.key || ''));
  const notes = raw.notes || null;
  const source = raw.source || null;
  await resolveShapeAssets(raw, (rel) => fs.promises.readFile(path.resolve(path.dirname(file), rel)));
  const scn = new ScenarioData(raw, file);

  const runs = [];
  const checks = new Map(); // label -> per-run {pass, detail}
  let oracle = null;
  runDirs.forEach((dir, r) => {
    const stem = path.join(out, dir, s.id);
    const log = read(stem + '.log') || '';
    const header = read(stem + '.json');
    const document = header && JSON.parse(header);
    const stats = document?.stats;
    if (stats) {
      assert.equal(document.scenario_id, s.id);
      assert.equal(document.format, 'sdp-trajectory-bin-1');
      assert.equal(document.binary_file, s.id + '.bin');
      assert.equal(document.times.length, scn.nFrames);
      assert.equal(document.times.at(-1), raw.duration);
      assert.equal(stats.sleeping_enabled, false, s.id);
      assert.equal(stats.total_steps, scn.totalSteps, s.id);
      assert.ok(stats.step_ms_nosleep_p50 > 0 && stats.step_ms_p95 >= stats.step_ms_nosleep_p50, s.id);
      assert.ok(stats.gpu_device);
      if (gpu) assert.equal(gpu, stats.gpu_device, s.id);
    }
    const rows = parseChecks(read(stem + '.verify.txt'), declared);
    const simFailed = /SIM-FAILED/.test(log) || !stats;
    const digest = trajectoryHash(stem + '.bin');
    const complete = digest && rows.length === (raw.checks || []).length + 1 && !/CHECK-FAILED/.test(log);
    for (const row of rows) {
      if (!checks.has(row.label)) checks.set(row.label, new Array(runDirs.length).fill(null));
      checks.get(row.label)[r] = { pass: row.pass, detail: row.detail, ...(row.skipped && { skipped: true }) };
    }
    if (stats && stats.gpu_device) gpu = stats.gpu_device;
    runs.push({
      pass: !simFailed && Boolean(complete) && rows.every((x) => x.pass),
      passed: rows.filter((x) => x.pass).length,
      skipped: rows.filter(row => row.skipped).length,
      total: rows.length,
      sim_failed: simFailed,
      trajectory_sha256: digest,
      step_ms_p50: stats ? round(stats.step_ms_nosleep_p50, 4) : null,
      step_ms_p95: stats ? round(stats.step_ms_p95, 4) : null,
      steps: stats ? stats.total_steps : null,
      substeps: stats ? stats.substeps_per_step : null,
    });
    if (r === 0) {
      const text = (read(stem + '.oracle.txt') || '').split('\n').filter((l) => !/no extra oracle/.test(l)).join('\n').trim();
      if (text) oracle = text;
    }
  });

  scenes.push({
    id: s.id,
    title: s.title,
    group: s.url.startsWith('scenarios/') ? 'official' : 'example',
    file: s.url,
    bodies: scn.numBodies,
    dynamic: scn.numDynamic,
    dt: raw.dt,
    duration: raw.duration,
    gate_ms: gate ? gate.max : null,
    source,
    notes,
    runs,
    checks: [...checks].map(([label, perRun]) => ({ label, runs: perRun })),
    oracle,
  });
}

const started = read(path.join(out, runDirs[0], 'started'));
const finished = read(path.join(out, runDirs[runDirs.length - 1], 'finished'));
const doc = {
  what: 'Every scene simulated by ./sdf-sim with island sleeping off and checked by verify.py (scripts/mesh_check.mjs for baked-grid scenes). Written by scripts/collect_results.mjs.',
  commit,
  runs: runDirs.length,
  started: started ? started.trim() : null,
  finished: finished ? finished.trim() : null,
  environment: {
    gpu,
    backend: `Dawn (npm webgpu ${JSON.parse(fs.readFileSync(path.join(ROOT, 'node_modules/webgpu/package.json'), 'utf8')).version}), headless`,
    node: process.version,
    os: `${os.type()} ${os.release()} ${os.arch()}`,
    sleeping: false,
  },
  scenes,
};
process.stdout.write(JSON.stringify(doc, null, 1) + '\n');
