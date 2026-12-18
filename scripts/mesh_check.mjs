#!/usr/bin/env node
// Checker for scenes that verify.py cannot read (grid shapes baked from meshes; verify.py is read-only and knows the
// 14 analytic operators only). Same output format as `verify.py check`: one [PASS]/[FAIL] line per check.
//
//   node scripts/mesh_check.mjs SCENE.json OUTPUT_STEM [--json]
//
// Penetration is measured like verify.py: surface samples of each body are evaluated in the SDF of every body whose
// box overlaps it (statics included); the deepest negative value over the checked frames is reported. Surface samples
// come from the shapes' own CPU evaluation (shapes.js), so any shape type works. Large scenes evaluate at most
// --max-pairs pairs per frame, half of them the closest centre pairs and half a uniform stride over the rest.
//
// Check types read from the scene's "checks": penetration {max, frames?, bodies?}, inside_box {lo, hi, frames?},
// kinetic_energy {max, frames?}, speed {max, frames?}; frames: "final" (default for energy and speed), "all", or a
// list of times; skip_prefix (inside_box, speed, kinetic_energy) leaves out bodies whose name starts with it (a
// demo's parked launcher bodies). Every run also fails on non-finite values.
import fs from 'node:fs';
import path from 'node:path';
import { trajectoryArray } from '../src/core/trajectory.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';

const args = process.argv.slice(2);
const [scenePath, stem] = args;
const asJson = args.includes('--json');
const maxPairsArg = args.indexOf('--max-pairs');
const MAX_PAIRS = maxPairsArg >= 0 ? Number(args[maxPairsArg + 1]) : 12000;

const raw = JSON.parse(fs.readFileSync(scenePath, 'utf8'));
await resolveShapeAssets(raw, (rel) => fs.promises.readFile(path.resolve(path.dirname(scenePath), rel)));
const scn = new ScenarioData(raw, scenePath);
const header = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
const bin = fs.readFileSync(stem + '.bin');
const ArrayType = trajectoryArray(header.dtype);
if (bin.byteLength % ArrayType.BYTES_PER_ELEMENT) throw Error('Partial trajectory value');
const data = new ArrayType(bin.buffer, bin.byteOffset, bin.byteLength / ArrayType.BYTES_PER_ELEMENT);
const times = header.times;
const dyn = scn.dynamicInScenarioOrder;
const strideOf = (b) => 13 + 2 * (b.m ?? 0);
const offs = [];
let fl = 0;
for (const b of dyn) { offs.push(fl); fl += strideOf(b); }
const nFrames = times.length;
if (data.length !== fl * nFrames) throw new Error(`trajectory size ${data.length} != ${fl} x ${nFrames}`);

function quatMat(w, x, y, z) {
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}

// Surface samples on the zero set: lattice points near the surface pulled onto it with Newton steps.
const sampleCache = new Map();
function surfaceSamples(shape, target = 600) {
  const key = shape.canonicalKey();
  if (sampleCache.has(key)) return sampleCache.get(key);
  const [lo, hi] = shape.bbox();
  const ext = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const pts = [];
  for (let n = 24; pts.length < target && n <= 96; n *= 2) {
    pts.length = 0;
    const h = ext / n;
    for (let x = lo[0]; x <= hi[0]; x += h) {
      for (let y = lo[1]; y <= hi[1]; y += h) {
        for (let z = lo[2]; z <= hi[2]; z += h) {
          let p = [x, y, z];
          let f = shape.sdfPoint(...p);
          if (Math.abs(f) > 0.9 * h) continue;
          for (let it = 0; it < 4 && Math.abs(f) > 1e-7; it++) {
            const g = shape.gradPoint(p[0], p[1], p[2], null, 0, 1e-6);
            const g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            if (!(g2 > 1e-12)) break;
            p = [p[0] - (f * g[0]) / g2, p[1] - (f * g[1]) / g2, p[2] - (f * g[2]) / g2];
            f = shape.sdfPoint(...p);
          }
          if (Math.abs(f) < 1e-5 * ext) pts.push(p);
        }
      }
    }
  }
  const stride = Math.max(1, Math.floor(pts.length / target));
  const out = pts.filter((_, i) => i % stride === 0);
  sampleCache.set(key, out);
  return out;
}

function bodyState(k, j) {
  const o = k * fl + offs[j];
  return { c: [data[o], data[o + 1], data[o + 2]], R: quatMat(data[o + 3], data[o + 4], data[o + 5], data[o + 6]), v: [data[o + 7], data[o + 8], data[o + 9]] };
}
const statics = scn.bodies
  .filter((b) => b.motion === 'static')
  .map((b) => ({ shape: b.shape, c: b.pos0, R: quatMat(...b.quat0), r: radiusOf(b.shape), name: b.name }));
const centreDist = (a, b) => Math.hypot(a.c[0] - b.c[0], a.c[1] - b.c[1], a.c[2] - b.c[2]);
const skipped = (chk, name) => Boolean(chk?.skip_prefix && name.startsWith(chk.skip_prefix));

function radiusOf(shape) {
  const [lo, hi] = shape.bbox();
  let r = 0;
  for (const sx of [lo[0], hi[0]]) for (const sy of [lo[1], hi[1]]) for (const sz of [lo[2], hi[2]]) r = Math.max(r, Math.hypot(sx, sy, sz));
  return r;
}

// deepest value of B's SDF over A's surface samples (A, B: {shape, c, R})
function pairDepth(A, B, nSamples) {
  const S = surfaceSamples(A.shape);
  const step = Math.max(1, Math.floor(S.length / nSamples));
  let m = Infinity;
  const Ra = A.R, Rb = B.R;
  for (let i = 0; i < S.length; i += step) {
    const s = S[i];
    const wx = A.c[0] + Ra[0] * s[0] + Ra[1] * s[1] + Ra[2] * s[2] - B.c[0];
    const wy = A.c[1] + Ra[3] * s[0] + Ra[4] * s[1] + Ra[5] * s[2] - B.c[1];
    const wz = A.c[2] + Ra[6] * s[0] + Ra[7] * s[1] + Ra[8] * s[2] - B.c[2];
    const lx = Rb[0] * wx + Rb[3] * wy + Rb[6] * wz;
    const ly = Rb[1] * wx + Rb[4] * wy + Rb[7] * wz;
    const lz = Rb[2] * wx + Rb[5] * wy + Rb[8] * wz;
    const d = B.shape.sdfPoint(lx, ly, lz);
    if (d < m) m = d;
  }
  return m;
}

function selectFrames(spec, dflt) {
  const f = spec ?? dflt;
  if (f === 'all') return times.map((_, k) => k);
  if (f === 'final') return [nFrames - 1];
  return f.map((t) => times.reduce((best, tt, k) => (Math.abs(tt - t) < Math.abs(times[best] - t) ? k : best), 0));
}

const radii = dyn.map((b) => radiusOf(b.shape));
const frameStates = (k) => dyn.map((b, j) => ({ shape: b.shape, ...bodyState(k, j), r: radii[j], name: b.name }));
function penetration(frames, nSamples) {
  let worst = 0, where = null;
  const big = 3 * radii.slice().sort((a, b) => a - b)[radii.length >> 1];
  for (const k of frames) {
    const st = frameStates(k);
    // statics
    for (const s of statics) {
      for (const a of st) {
        if (centreDist(a, s) > a.r + s.r) continue;
        const d = pairDepth(a, s, nSamples);
        if (-d > worst) { worst = -d; where = { t: times[k], a: a.name, b: s.name }; }
      }
    }
    // dynamic pairs via a uniform hash on centres
    const cell = 2 * Math.min(radii.reduce((a, r) => Math.max(a, r), 0), big);
    const hash = new Map();
    st.forEach((a, i) => {
      const key = `${Math.floor(a.c[0] / cell)},${Math.floor(a.c[1] / cell)},${Math.floor(a.c[2] / cell)}`;
      if (!hash.has(key)) hash.set(key, []);
      hash.get(key).push(i);
    });
    const pairs = [];
    st.forEach((a, i) => {
      const cx = Math.floor(a.c[0] / cell), cy = Math.floor(a.c[1] / cell), cz = Math.floor(a.c[2] / cell);
      const reach = Math.ceil(a.r * 2 / cell);
      for (let dx = -reach; dx <= reach; dx++) for (let dy = -reach; dy <= reach; dy++) for (let dz = -reach; dz <= reach; dz++) {
        for (const j of hash.get(`${cx + dx},${cy + dy},${cz + dz}`) ?? []) {
          if (j <= i) continue;
          const dist = centreDist(a, st[j]);
          if (dist < a.r + st[j].r) pairs.push([dist, i, j]);
        }
      }
    });
    let chosen = pairs;
    if (pairs.length > MAX_PAIRS) {
      pairs.sort((p, q) => p[0] - q[0]);
      const half = MAX_PAIRS >> 1;
      const stride = Math.max(1, Math.floor((pairs.length - half) / half));
      chosen = pairs.slice(0, half).concat(pairs.slice(half).filter((_, i) => i % stride === 0).slice(0, half));
    }
    for (const [, i, j] of chosen) {
      const d = Math.min(pairDepth(st[i], st[j], nSamples), pairDepth(st[j], st[i], nSamples));
      if (-d > worst) { worst = -d; where = { t: times[k], a: st[i].name, b: st[j].name }; }
    }
  }
  return { worst, where };
}

const results = [];
let nonFinite = 0;
for (let i = 0; i < data.length; i++) if (!Number.isFinite(data[i])) nonFinite++;
results.push({ label: 'all trajectory values finite', pass: nonFinite === 0, value: nonFinite, detail: `${nonFinite} non-finite values` });
const nSamples = dyn.length > 2000 ? 200 : 600;
for (const chk of raw.checks ?? []) {
  const label = chk.label ?? chk.type;
  if (chk.type === 'penetration') {
    const { worst, where } = penetration(selectFrames(chk.frames, 'all'), nSamples);
    results.push({ label, pass: worst <= chk.max, value: worst, detail: `${worst.toPrecision(6)} m <= ${chk.max} m${where ? ` (t=${where.t.toFixed(3)} ${where.a} in ${where.b})` : ''}` });
  } else if (chk.type === 'inside_box') {
    let out = 0, first = null;
    for (const k of selectFrames(chk.frames, 'final')) {
      dyn.forEach((b, j) => {
        if (skipped(chk, b.name)) return;
        const { c } = bodyState(k, j);
        if (c.some((v, a) => v < chk.lo[a] || v > chk.hi[a])) { out++; first = first ?? `${b.name} at t=${times[k].toFixed(3)}`; }
      });
    }
    results.push({ label, pass: out === 0, value: out, detail: `${out} outside${first ? ` (first: ${first})` : ''}` });
  } else if (chk.type === 'kinetic_energy' || chk.type === 'speed') {
    let worst = 0;
    for (const k of selectFrames(chk.frames, 'final')) {
      let ke = 0, vmax = 0;
      dyn.forEach((b, j) => {
        if (skipped(chk, b.name)) return;
        const { v } = bodyState(k, j);
        const s = Math.hypot(...v);
        ke += 0.5 * b.mass * s * s;
        vmax = Math.max(vmax, s);
      });
      worst = Math.max(worst, chk.type === 'speed' ? vmax : ke);
    }
    results.push({ label, pass: worst <= chk.max, value: worst, detail: `${worst.toPrecision(6)} <= ${chk.max}` });
  } else {
    results.push({ label, pass: false, value: null, detail: `unknown check type '${chk.type}'` });
  }
}
// Per shape type (body name without its trailing index): bodies outside the last inside_box, final speed and final depth.
if (args.includes('--by-type')) {
  const k = nFrames - 1;
  const box = (raw.checks ?? []).find((c) => c.type === 'inside_box');
  const types = new Map();
  for (const a of frameStates(k)) {
    const type = a.name.replace(/_?\d+$/, '');
    const skip = skipped(box, a.name);
    if (!types.has(type)) types.set(type, { n: 0, out: skip ? '-' : 0, vmax: 0, v95: [], pen: 0 });
    const T = types.get(type);
    T.n++;
    if (box && !skip && a.c.some((v, i) => v < box.lo[i] || v > box.hi[i])) T.out++;
    const sp = Math.hypot(...a.v);
    T.vmax = Math.max(T.vmax, sp);
    T.v95.push(sp);
    for (const s of statics) {
      if (centreDist(a, s) > a.r + s.r) continue;
      T.pen = Math.max(T.pen, -pairDepth(a, s, 200));
    }
  }
  console.log('  by type (final frame): type n out vmax v95 static-depth-mm');
  for (const [t, T] of types) {
    T.v95.sort((x, y) => x - y);
    console.log(`    ${t.padEnd(18)} ${String(T.n).padStart(6)} ${String(T.out).padStart(4)} ${T.vmax.toFixed(3).padStart(8)} ${T.v95[Math.floor(0.95 * (T.n - 1))].toFixed(3).padStart(7)} ${(T.pen * 1000).toFixed(2).padStart(7)}`);
  }
}
const ok = results.every((r) => r.pass);
if (asJson) console.log(JSON.stringify({ pass: ok, results }, null, 1));
else {
  console.log(`${ok ? 'PASS' : 'FAIL'} ${path.basename(scenePath)} (${dyn.length} dynamic bodies, ${nFrames} frames)`);
  for (const r of results) console.log(`  [${r.pass ? 'PASS' : 'FAIL'}] ${r.label}: ${r.detail}`);
}
process.exit(ok ? 0 : 1);
