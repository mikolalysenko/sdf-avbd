#!/usr/bin/env node
// Writes RESULTS.md from web/data/results.json (scripts/collect_results.mjs): the same numbers the results page
// draws, as tables.
//
//   node scripts/results_md.mjs > RESULTS.md

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const data = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', 'data', 'results.json'), 'utf8'));
const N = data.runs;
const median = (xs) => { const v = xs.filter((x) => x != null).sort((a, b) => a - b); return v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null; };
const ms = (x) => (x == null ? '–' : x < 0.995 ? x.toFixed(3) : x < 9.95 ? x.toFixed(2) : x.toFixed(1));
const int = (n) => Math.round(n).toLocaleString('en-US');
const passes = (sc) => sc.runs.filter((r) => r.pass).length;
const status = (sc) => (passes(sc) === N ? 'passes' : passes(sc) === 0 ? '**fails**' : `**passes ${passes(sc)} of ${N} runs**`);
const perRun = (sc) => sc.runs.map((r) => (r.sim_failed ? 'no run' : `${r.passed - (r.skipped || 0)}/${r.total - (r.skipped || 0)}`)).join(', ');
const step = (sc) => median(sc.runs.map((r) => r.step_ms_p50));
const cell = (t) => String(t).replace(/\|/g, '\\|').replace(/\s+/g, ' ').trim();

const official = data.scenes.filter((sc) => sc.group === 'official');
const examples = data.scenes.filter((sc) => sc.group === 'example');
const failing = data.scenes.filter((sc) => passes(sc) !== N);
const e = data.environment;
const day = [...new Set([data.started, data.finished].filter(Boolean).map(t => t.slice(0, 10)))].join(' to ') + ' UTC';
const out = [];
const p = (...lines) => out.push(...lines);

const runs = data.scenes.flatMap(s => s.runs);
const skipped = runs.reduce((n, r) => n + (r.skipped || 0), 0);
const measured = runs.reduce((n, r) => n + r.passed - (r.skipped || 0), 0);
p('# Results', '',
  `**${official.filter(s => passes(s) === N).length}/${official.length} official scenarios** and **${examples.filter(s => passes(s) === N).length}/${examples.length} examples** passed in every measured run.`,
  `The checkers reported ${int(measured)} measured passes and ${skipped} automatic skips. The tables exclude skipped checks.`, '',
  `Each scene ran ${N === 1 ? 'once' : N + ' times'} on ${day}. The engine ran with sleeping off on ${e.gpu} through ${e.backend}, Node ${e.node}, ${e.os}.`,
  `The measurement build was ${data.commit}. See [every check](https://mikolalysenko.github.io/sdf-avbd/results/) or the [raw results](web/data/results.json).`, '',
  'The CLI ran each input through the GPU solver. The verifier checked the output trajectories, with the mesh checker handling baked grids.',
  'At 10 Hz the verifier skips the automatic velocity check. See the [settling data](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#settling) for those piles.', '');
if (N > 1) {
  const withHashes = data.scenes.filter(s => s.runs.every(r => r.trajectory_sha256));
  const identical = withHashes.filter(s => new Set(s.runs.map(r => r.trajectory_sha256)).size === 1);
  p(`Of the ${withHashes.length} scenes with complete trajectory hashes, ${identical.length} matched byte for byte across the runs.`, '');
}

p('## Benchmark suite', '',
  'Step is the median GPU step time with sleeping disabled. Each limit comes from the scene itself.', '',
  '| Scene | Moving bodies | Step (ms) | Limit (ms) | Measured passes per run | Status |', '|---|---:|---:|---:|---|---|');
for (const sc of official) p(`| \`${sc.id}\` | ${int(sc.dynamic)} | ${ms(step(sc))} | ${sc.gate_ms ?? '–'} | ${perRun(sc)} | ${status(sc)} |`);

p('', '## What fails', '');
if (failing.length === 0) p('Nothing.');
for (const sc of failing) {
  p(`### \`${sc.id}\` (${sc.group === 'official' ? 'benchmark' : 'example'}): ${status(sc).replace(/\*\*/g, '')}`, '', cell(sc.title), '');
  if (sc.runs.some((r) => r.sim_failed)) p('The simulator did not finish in at least one run.', '');
  for (const c of sc.checks.filter((x) => x.runs.some((r) => r && !r.pass))) {
    const ok = c.runs.filter((r) => r && r.pass).length;
    p(`- **${cell(c.label)}** (passes ${ok} of ${N} runs)`);
    c.runs.forEach((r, i) => p(`  - run ${i + 1}: ${r ? `${r.pass ? 'pass' : 'FAIL'}, ${cell(r.detail)}` : 'no result'}`));
  }
  p('');
}

p('## Examples', '', '| Scene | Moving bodies | Step (ms) | Measured passes per run | Status |', '|---|---:|---:|---|---|');
for (const sc of examples) p(`| \`${sc.id}\` | ${int(sc.dynamic)} | ${ms(step(sc))} | ${sc.gate_ms ?? '–'} | ${perRun(sc)} | ${status(sc)} |`);

p('', '## Making them again', '', '```sh', 'npm ci',
  `scripts/run_results.sh OUT_DIR ${N}`,
  'node scripts/collect_results.mjs OUT_DIR > OUT_DIR/results.json',
  'cp OUT_DIR/results.json web/data/results.json',
  'node scripts/results_md.mjs > RESULTS.md', '```', '');
process.stdout.write(out.join('\n'));
