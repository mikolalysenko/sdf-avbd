#!/usr/bin/env node
// Bake triangle meshes into sampled SDF grid files for "grid" shapes.
//
//   node scripts/mesh_sdf.mjs obj IN.obj OUT.sdfgrid [--res 96] [--scale S] [--center]
//       any OBJ (triangles or polygons; positions only); --scale multiplies coordinates, --center moves the
//       bounding-box centre to the origin. Prints the mesh topology report and the measured Lipschitz bound.
//   node scripts/mesh_sdf.mjs challenge OUT_DIR [--res 96] [--obj]
//       the procedural challenge set of src/core/mesh_gen.js (knots, urchin, gear, cup, S hook, Menger sponge,
//       rock); --obj also writes each source mesh as OUT_DIR/src/NAME.obj.
//
// Use a baked file in a scenario as {"type": "grid", "file": "meshes/NAME.sdfgrid"} (relative to the scenario).
import fs from 'node:fs';
import path from 'node:path';
import { bakeMeshSdf, encodeGridFile, parseObj, writeObj } from '../src/core/mesh_sdf.js';
import { challengeMeshes } from '../src/core/mesh_gen.js';

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : dflt;
};
const flag = (name) => args.includes(name);
const res = Number(opt('--res', 96)); // 48 leaves knot tubes a few cells thick: piles of them gain energy

// Bakes, writes OUT_PATH and prints the topology and Lipschitz report.
function bake(mesh, name, outPath) {
  const g = bakeMeshSdf(mesh, { res, name });
  const bytes = encodeGridFile(g);
  fs.writeFileSync(outPath, bytes);
  const s = g.stats;
  console.log(
    `${name}: ${s.triangles} triangles, closed=${s.closed} (boundary ${s.boundaryEdges}, non-manifold ${s.nonManifoldEdges}, ` +
      `misoriented ${s.misorientedEdges}), grid ${g.dims.join('x')} cell ${(g.cell * 1000).toFixed(3)} mm, ` +
      `sign disagreements ${s.signDisagreements}, measured Lipschitz ${s.lipschitzMax.toFixed(3)} ` +
      `(near surface ${s.lipschitzNearSurface.toFixed(3)}), ${(bytes.length / 1024).toFixed(0)} KiB`
  );
  return g;
}

if (args[0] === 'obj') {
  const [, inPath, outPath] = args;
  const mesh = parseObj(fs.readFileSync(inPath, 'utf8'));
  const sc = Number(opt('--scale', 1));
  const P = mesh.positions;
  for (let i = 0; i < P.length; i++) P[i] *= sc;
  if (flag('--center')) {
    for (let k = 0; k < 3; k++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = k; i < P.length; i += 3) { lo = Math.min(lo, P[i]); hi = Math.max(hi, P[i]); }
      const c = 0.5 * (lo + hi);
      for (let i = k; i < P.length; i += 3) P[i] -= c;
    }
  }
  const g = bake(mesh, path.basename(outPath).replace(/\.sdfgrid$/, ''), outPath);
  if (!g.stats.closed) console.log('  warning: the mesh is not closed; signs next to its holes come from the flood fill and may be off by a cell');
} else if (args[0] === 'challenge') {
  const outDir = args[1];
  fs.mkdirSync(outDir, { recursive: true });
  for (const [name, { mesh, note }] of Object.entries(challengeMeshes())) {
    bake(mesh, name, path.join(outDir, `${name}.sdfgrid`));
    console.log(`  ${note}`);
    if (flag('--obj')) {
      fs.mkdirSync(path.join(outDir, 'src'), { recursive: true });
      fs.writeFileSync(path.join(outDir, 'src', `${name}.obj`), writeObj(mesh));
    }
  }
} else {
  console.log(fs.readFileSync(new URL(import.meta.url), 'utf8').split('\n').slice(1, 12).map((l) => l.replace(/^\/\/ ?/, '')).join('\n'));
  process.exit(args.length ? 1 : 0);
}
