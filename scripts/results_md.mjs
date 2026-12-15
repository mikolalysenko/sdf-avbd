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
const perRun = (sc) => sc.runs.map((r) => (r.sim_failed ? 'no run' : `${r.passed}/${r.total}`)).join(', ');
const step = (sc) => median(sc.runs.map((r) => r.step_ms_p50));
const cell = (t) => String(t).replace(/\|/g, '\\|').replace(/\s+/g, ' ').trim();

const official = data.scenes.filter((sc) => sc.group === 'official');
const examples = data.scenes.filter((sc) => sc.group === 'example');
const failing = data.scenes.filter((sc) => passes(sc) !== N);
const e = data.environment;
const day = (data.finished || data.started || '').slice(0, 10);
const out = [];
const p = (...lines) => out.push(...lines);

p('# Results', '',
  `Every scene was simulated ${N === 1 ? 'once' : `${N} times`} with \`./sdf-sim\` and checked with \`verify.py\` on ${day}`,
  `(${e.gpu} through ${e.backend}, Node ${e.node}, ${e.os}, island sleeping off, source revision \`${data.commit}\`).`,
  'This file is generated from `web/data/results.json` by `scripts/results_md.mjs`; the',
  '[results page](https://mikolalysenko.github.io/sdf-avbd/results/) shows the same data with every check of every run.', '',
  `- Benchmark suite: **${official.filter((sc) => passes(sc) === N).length} of ${official.length}** scenes pass every check in all ${N} runs.`,
  `- Examples: **${examples.filter((sc) => passes(sc) === N).length} of ${examples.length}** scenes pass every check in all ${N} runs.`,
  `- ${failing.length} scenes fail at least one check in at least one run; they are listed below with the verifier's output.`, '',
  'Two runs of a scene are not identical bit for bit, and several scenes are chaotic enough that a check close to its',
  'limit passes in one run and fails in the next. That is why each scene was run more than once.', '');

p('## Benchmark suite', '',
  'Step is the median GPU time of one step over the run (median of the runs), limit is the scene\'s own gate for it.', '',
  '| Scene | Moving bodies | Step (ms) | Limit (ms) | Checks passed, per run | Status |', '|---|---:|---:|---:|---|---|');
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

p('## Examples', '', '| Scene | Moving bodies | Step (ms) | Checks passed, per run | Status |', '|---|---:|---:|---|---|');
for (const sc of examples) p(`| \`${sc.id}\` | ${int(sc.dynamic)} | ${ms(step(sc))} | ${perRun(sc)} | ${status(sc)} |`);

p('', '## Making them again', '', '```sh', 'npm ci',
  'scripts/run_results.sh OUT_DIR 3            # simulate and check every scene, three times (two to three hours here; most of it is the checker)',
  'node scripts/collect_results.mjs OUT_DIR > web/data/results.json',
  'node scripts/results_md.mjs > RESULTS.md', '```', '');
process.stdout.write(out.join('\n'));
