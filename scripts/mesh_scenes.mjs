#!/usr/bin/env node
// Writes the large mixed-mesh scenes in examples/ from the baked challenge set in examples/meshes.
//
//   node scripts/mesh_scenes.mjs [OUT_DIR=examples]
//
// Each pile holds all eight meshes (trefoil and (2,5) knots, urchin, gear, cup, S hook, Menger sponge, rock) in an
// interleaved lattice inside a walled bin: eight grid_3d blocks, one per mesh, offset by one lattice cell in x, y and
// z, so every 2x2x2 cell holds one of each. Checks are for scripts/mesh_check.mjs (verify.py has no grid shapes).
//
// Two layouts:
// - "stacked" (mesh_pile_*): every mesh lies flat (its thinnest axis vertical) with a yaw step per layer, and the pitch
//   along each axis is the largest extent of the rotated shapes plus 4 mm, so bodies start a few millimetres apart
//   and settle into a stack instead of falling onto it.
// - "rain" (mesh_rain_4k_stress): tumbled orientations on a pitch of the largest bounding diameter, so the top layers
//   fall 1.5 m and land at 5.6 m/s, about 47 mm per 1/120 s step for 50 mm bodies with 3 mm walls.
import fs from 'node:fs';
import path from 'node:path';
import { decodeGridFile } from '../src/core/mesh_sdf.js';
import { GridShape } from '../src/core/shapes.js';

export const MESHES = ['trefoil_knot', 'cinquefoil_knot', 'urchin', 'gear', 'cup', 's_hook', 'menger_sponge', 'rock'];
const GAP = 0.004;

// fixed, well-spread orientations for the rain layout (unit quaternions, w first)
const TUMBLED = [
  [1, 0, 0, 0],
  [0.7071068, 0.7071068, 0, 0],
  [0.7071068, 0, 0.7071068, 0],
  [0.8660254, 0.25, 0.25, 0.3535534],
  [0.5, 0.5, 0.5, 0.5],
  [0.9238795, 0, 0.3826834, 0],
  [0.6532815, 0.2705981, 0.6532815, 0.2705981],
  [0.8, 0.0, 0.6, 0.0],
];

function rotate(q, p) {
  const [w, x, y, z] = q;
  const tx = 2 * (y * p[2] - z * p[1]), ty = 2 * (z * p[0] - x * p[2]), tz = 2 * (x * p[1] - y * p[0]);
  return [p[0] + w * tx + (y * tz - z * ty), p[1] + w * ty + (z * tx - x * tz), p[2] + w * tz + (x * ty - y * tx)];
}

export function loadMeshes(meshDir) {
  const out = {};
  for (const m of MESHES) {
    const g = decodeGridFile(new Uint8Array(fs.readFileSync(path.join(meshDir, `${m}.sdfgrid`))));
    const shape = new GridShape({ type: 'grid', ...g });
    const [lo, hi] = shape.bbox();
    const corners = [];
    for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) corners.push([x, y, z]);
    // lying flat: turn the thinnest box axis to z
    const ext = [0, 1, 2].map((k) => hi[k] - lo[k]);
    const thin = ext.indexOf(Math.min(...ext));
    const flat = thin === 2 ? [1, 0, 0, 0] : thin === 1 ? [0.7071068, 0.7071068, 0, 0] : [0.7071068, 0, 0.7071068, 0];
    out[m] = { spec: { type: 'grid', file: `meshes/${m}.sdfgrid` }, corners, radius: Math.max(...corners.map((c) => Math.hypot(...c))), flat };
  }
  return out;
}

// Extents of the shape's box under orientation q followed by any yaw: horizontal radius about the body origin, z range.
function orientedExtent(mesh, q) {
  let rxy = 0, zlo = Infinity, zhi = -Infinity;
  for (const c of mesh.corners) {
    const r = rotate(q, c);
    rxy = Math.max(rxy, Math.hypot(r[0], r[1]));
    zlo = Math.min(zlo, r[2]);
    zhi = Math.max(zhi, r[2]);
  }
  return { rxy, zlo, zhi };
}

function wallBox(name, half, pos, mu = 0.45) {
  return { name, motion: 'static', shape: { type: 'box', half, round: 0.01 }, pos, mu };
}

/**
 * @param {object} o
 *   meshes: loadMeshes() result; n: [nx, ny, nz] (even); layout: 'stacked' | 'rain'; dt, duration (3 s), outputHz;
 *   checks: {penFinal, penAll?, speedFinal}; extraBodies: appended after the pile (ammo, props); floorRim: floor
 *   width beyond the walls
 */
export function meshPile(o) {
  const { meshes, n, layout } = o;
  const SET = o.set ?? MESHES; // eight block meshes (repeats allowed)
  const quats = SET.map((m, k) => (layout === 'rain' ? TUMBLED[k] : meshes[m].flat));
  const yawStep = (k) => 0.37 + 0.11 * k;
  let pxy = 0, pz = 0, zlo = 0;
  SET.forEach((m, k) => {
    // rain: the bounding sphere, which covers any tumble
    const r = meshes[m].radius;
    const e = layout === 'rain' ? { rxy: r, zlo: -r, zhi: r } : orientedExtent(meshes[m], quats[k]);
    pxy = Math.max(pxy, 2 * e.rxy + GAP);
    pz = Math.max(pz, e.zhi - e.zlo + GAP);
    zlo = Math.min(zlo, e.zlo);
  });
  pxy = Math.ceil(pxy * 1000) / 1000;
  pz = Math.ceil(pz * 1000) / 1000;
  const ext = [n[0] * pxy, n[1] * pxy, n[2] * pz];
  const half = [0.5 * ext[0] + 0.5 * pxy, 0.5 * ext[1] + 0.5 * pxy];
  const z0 = -zlo + GAP;
  const wallH = 0.5 * (ext[2] + 2 * pz);
  const T = 0.05;
  const rim = o.floorRim ?? 0; // floor beyond the walls (the demo's splashes land there)
  const bodies = [
    wallBox('floor', [half[0] + 2 * T + rim, half[1] + 2 * T + rim, T], [0, 0, -T], 0.55),
    wallBox('wall_x0', [T, half[1] + 2 * T, wallH], [-half[0] - T, 0, wallH]),
    wallBox('wall_x1', [T, half[1] + 2 * T, wallH], [half[0] + T, 0, wallH]),
    wallBox('wall_y0', [half[0], T, wallH], [0, -half[1] - T, wallH]),
    wallBox('wall_y1', [half[0], T, wallH], [0, half[1] + T, wallH]),
  ];
  const shapes = {};
  const unique = new Set(SET).size === SET.length;
  SET.forEach((m, k) => {
    shapes[m] = meshes[m].spec;
    const off = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
    bodies.push({
      generator: 'grid_3d',
      name_prefix: unique ? `${m}_` : `${m}${k}_`,
      motion: 'dynamic',
      shape: m,
      count: [n[0] / 2, n[1] / 2, n[2] / 2],
      origin: [-0.5 * ext[0] + (off[0] + 0.5) * pxy, -0.5 * ext[1] + (off[1] + 0.5) * pxy, z0 + off[2] * pz],
      spacing: [2 * pxy, 2 * pxy, 2 * pz],
      quat: quats[k],
      yaw_step_per_z: yawStep(k),
      density: o.density?.[m] ?? 1200,
      mu: 0.5,
    });
  });
  bodies.push(...(o.extraBodies ?? []));
  Object.assign(shapes, o.extraShapes ?? {});
  const count = n[0] * n[1] * n[2];
  const c = o.checks;
  const checks = [
    { type: 'inside_box', label: `all ${count.toLocaleString('en-US')} bodies end inside the bin`, lo: [-half[0], -half[1], 0.0], hi: [half[0], half[1], 2 * wallH + pz] },
    { type: 'penetration', label: `sampled penetration at the end <= ${c.penFinal * 1000} mm`, max: c.penFinal, frames: 'final' },
  ];
  if (c.penAll) checks.push({ type: 'penetration', label: `sampled penetration in every frame <= ${c.penAll * 1000} mm`, max: c.penAll, frames: 'all' });
  checks.push({ type: 'speed', label: `pile at rest at the end: every body under ${c.speedFinal} m/s`, max: c.speedFinal });
  return {
    format: 'sdp-scenario-2',
    id: o.id,
    title: o.title,
    source: 'review (scripts/mesh_scenes.mjs)',
    notes:
      `${count.toLocaleString('en-US')} bodies, sampled-SDF meshes baked by scripts/mesh_sdf.mjs (res 96) from src/core/mesh_gen.js: ` +
      `${[...new Set(SET)].map((m) => MESH_NAMES[m] ?? m).join(', ')}, ` +
      `about 50 mm across, interleaved on a ${(pxy * 1000).toFixed(0)} x ${(pxy * 1000).toFixed(0)} x ${(pz * 1000).toFixed(0)} mm lattice ` +
      `(${layout === 'rain' ? 'tumbled, bounding-sphere pitch' : 'lying flat, pitch from the rotated extents'}). ${o.notes ?? ''}`.trim(),
    dt: o.dt ?? 1 / 120,
    duration: o.duration ?? 3.0,
    output_hz: o.outputHz,
    gravity: [0, 0, -9.81],
    shapes,
    bodies,
    checks,
    _layout: { pxy, pz, half, wallH, z0, ext },
  };
}

// Meshes without the cup: cup-in-cup nesting creates energy (see the stress cases), so the demo leaves it out.
const MESH_NAMES = {
  trefoil_knot: 'a trefoil knot', cinquefoil_knot: 'a (2,5) knot', urchin: 'a 42-spike urchin', gear: 'an 18-tooth gear',
  cup: 'a thin-walled cup', s_hook: 'an S hook', menger_sponge: 'a level-2 Menger sponge', rock: 'a rock',
};
export const DEMO_SET = ['trefoil_knot', 'cinquefoil_knot', 'urchin', 'gear', 's_hook', 'menger_sponge', 'rock', 'menger_sponge'];

/**
 * Stack-and-shoot demo: a shallow stacked pile of DEMO_SET meshes plus launcher bodies named ammo_*, parked in one
 * layer on a static plate 50 m under the floor. The live demo (web/demo/app.js) fires them from the camera
 * (engine.setBodyStates) and reuses the oldest once all have flown. `ammo` is the least launcher count (rounded up to fill the lattice).
 */
export function meshShootDemo(o) {
  const { meshes, n, ammo } = o;
  const set = o.set ?? DEMO_SET;
  const probe = meshPile({ meshes, n, layout: 'stacked', set, checks: { penFinal: 1, speedFinal: 1 } })._layout;
  const { pxy, pz, z0 } = probe;
  // ammo lattice ax x ay in 8 interleaved blocks of ax/2 x ay/4 (ax even, ay a multiple of 4), at least `ammo` bodies
  const ax = 2 * Math.ceil(Math.sqrt(ammo) / 2);
  const ay = 4 * Math.ceil(ammo / ax / 4);
  // far below the bin, out of every camera's view
  const plateZ = -50.0;
  const half = [0.5 * ax * pxy + 0.5 * pxy, 0.5 * ay * pxy + 0.5 * pxy];
  const extra = [{ name: 'ammo_plate', motion: 'static', shape: { type: 'box', half: [half[0], half[1], 0.05], round: 0.01 }, pos: [0, 0, plateZ - 0.05], mu: 0.6 }];
  set.forEach((m, k) => {
    const off = [k & 1, (k >> 1) & 1];
    extra.push({
      generator: 'grid_3d',
      name_prefix: `ammo_${m}${k}_`,
      motion: 'dynamic',
      shape: m,
      count: [ax / 2, ay / 4, 1],
      origin: [-0.5 * ax * pxy + (off[0] + 0.5) * pxy, -0.5 * ay * pxy + (off[1] + 0.5) * pxy + (k >> 2) * 0.5 * ay * pxy, plateZ + z0],
      spacing: [2 * pxy, 2 * pxy, 1],
      quat: meshes[m].flat,
      density: o.density?.[m] ?? 1200,
      mu: 0.5,
    });
  });
  // the floor runs 40 m past the walls: a 12 m/s shot from the camera, or a body it knocks out, lands on it
  const s = meshPile({ ...o, layout: 'stacked', set, extraBodies: extra, floorRim: 40.0 });
  // aim_z: the height of the pile's top, where a shot aimed through the cursor should land
  // frame_exclude: name prefixes the camera framing leaves out (the parked launchers and the wide floor);
  // launch_speed: the demo's default, enough to reach the far wall from the overview camera
  s.demo = { shoot: true, aim_z: n[2] * pz, frame_exclude: ['ammo_', 'floor'], launch_speed: o.launchSpeed ?? 12 };
  for (const c of s.checks) if (c.type === 'inside_box' || c.type === 'speed') c.skip_prefix = 'ammo_';
  return s;
}

export function standardScenes(meshes) {
  const ck = { penFinal: 0.003, penAll: 0.008, speedFinal: 0.1 };
  return [
    meshPile({ meshes, id: 'mesh_pile_512', title: '512 mixed baked meshes (knots, urchins, gears, cups, hooks, sponges, rocks) settling into a stack in a bin', n: [8, 8, 8], layout: 'stacked', outputHz: 60, checks: ck }),
    meshPile({ meshes, id: 'mesh_pile_4k', title: '4,096 mixed baked meshes settling into a stack in a bin', n: [16, 16, 16], layout: 'stacked', outputHz: 30, checks: ck }),
    meshPile({ meshes, id: 'mesh_pile_16k', title: '16,384 mixed baked meshes settling into a stack in a bin', n: [32, 32, 16], layout: 'stacked', outputHz: 10, checks: { penFinal: 0.004, speedFinal: 0.15 } }),
    meshPile({ meshes, id: 'mesh_rain_4k_stress', title: '4,096 tumbled baked meshes dropped from up to 1.5 m into a bin (impact stress case)', n: [16, 16, 16], layout: 'rain', outputHz: 30, checks: ck,
      notes: 'The top layers land at 5.6 m/s, about 47 mm per step, on bodies with 3-8 mm walls and rods.' }),
  ];
}

export function writeScene(outDir, s) {
  const { _layout, ...scene } = s;
  const p = path.join(outDir, `${scene.id}.json`);
  fs.writeFileSync(p, JSON.stringify(scene, null, 1) + '\n');
  return { p, _layout };
}

export function demoScenes(meshes) {
  const ck = { penFinal: 0.003, speedFinal: 0.1 };
  return [
    meshShootDemo({ meshes, id: 'mesh_shoot_4k', title: 'Stack and shoot: 4,096 baked meshes in a bin, 256 launcher bodies (shoot mode: click or hold to fire)', n: [32, 32, 4], ammo: 256, outputHz: 30, checks: ck }),
    meshShootDemo({ meshes, id: 'mesh_shoot_16k', title: 'Stack and shoot: 16,384 baked meshes in a bin, 576 launcher bodies (shoot mode: click or hold to fire)', n: [64, 64, 4], ammo: 576, outputHz: 10, checks: ck }),
    meshShootDemo({ meshes, id: 'mesh_shoot_200k', title: 'Stack and shoot: 200,704 baked meshes in an 18.4 m bin, 2,208 launcher bodies (shoot mode: click or hold to fire)', n: [224, 224, 4], ammo: 2048, launchSpeed: 20, outputHz: 4, checks: ck,
      notes: 'mesh_check samples pairs at this size.' }),
  ];
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const outDir = process.argv[2] ?? 'examples';
  const meshes = loadMeshes(path.join(outDir, 'meshes'));
  for (const s of [...standardScenes(meshes), ...demoScenes(meshes)]) {
    const { p, _layout } = writeScene(outDir, s);
    console.log(`${p}: pitch ${(_layout.pxy * 1000).toFixed(0)} x ${(_layout.pz * 1000).toFixed(0)} mm, bin ${(2 * _layout.half[0]).toFixed(2)} m`);
  }
}
