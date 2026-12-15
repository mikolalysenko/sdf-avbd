// Procedural triangle meshes for the mesh-shape tests and demos. Every generator returns a closed, outward-oriented
// mesh {positions: Float64Array, indices: Uint32Array}; sizes are in metres (about 5 cm across).

function finish(pos, idx) {
  return { positions: Float64Array.from(pos), indices: Uint32Array.from(idx) };
}

export function icosphere(subdiv = 3, radius = 1) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  let faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
    [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7],
    [9, 8, 1],
  ];
  const nrm = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
  verts = verts.map(nrm);
  for (let s = 0; s < subdiv; s++) {
    const mid = new Map();
    const getMid = (a, b) => {
      const k = a < b ? `${a},${b}` : `${b},${a}`;
      if (!mid.has(k)) { mid.set(k, verts.length); verts.push(nrm(verts[a].map((x, i) => (x + verts[b][i]) / 2))); }
      return mid.get(k);
    };
    const nf = [];
    for (const [a, b, c] of faces) {
      const ab = getMid(a, b), bc = getMid(b, c), ca = getMid(c, a);
      nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nf;
  }
  return finish(verts.flatMap((v) => v.map((x) => x * radius)), faces.flat());
}

// Move every vertex of a unit-sphere mesh to radius f(direction).
export function radialMesh(subdiv, f) {
  const m = icosphere(subdiv, 1);
  const P = m.positions;
  for (let i = 0; i < P.length; i += 3) {
    const r = f(P[i], P[i + 1], P[i + 2]);
    P[i] *= r; P[i + 1] *= r; P[i + 2] *= r;
  }
  return m;
}

export function boxMesh(hx, hy, hz) {
  const p = [];
  for (let i = 0; i < 8; i++) p.push(i & 1 ? hx : -hx, i & 2 ? hy : -hy, i & 4 ? hz : -hz);
  const q = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
  return finish(p, q.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]));
}

// Tube of radius r around a closed curve c(u), u in [0, 1). Rotation-minimizing frames with the holonomy twist spread
// evenly so the tube closes without a seam.
export function closedTube(curve, nSeg, nRing, r) {
  const C = [];
  for (let i = 0; i < nSeg; i++) C.push(curve(i / nSeg));
  const T = C.map((_, i) => normalize(sub(C[(i + 1) % nSeg], C[(i - 1 + nSeg) % nSeg])));
  const frames = transportFrames(T, nSeg);
  // twist mismatch between frames[nSeg] and frames[0]
  const nEnd = frames[nSeg], b0 = cross(T[0], frames[0]);
  const twist = Math.atan2(dot(nEnd, b0), dot(nEnd, frames[0]));
  const pos = [], idx = [];
  for (let i = 0; i < nSeg; i++) {
    const t = T[i];
    const a = -twist * (i / nSeg);
    const n1 = frames[i], b1 = cross(t, n1);
    const n = add(scale(n1, Math.cos(a)), scale(b1, Math.sin(a)));
    const b = cross(t, n);
    for (let j = 0; j < nRing; j++) {
      const th = (2 * Math.PI * j) / nRing;
      const d = add(scale(n, Math.cos(th)), scale(b, Math.sin(th)));
      pos.push(...add(C[i], scale(d, r)));
    }
  }
  ringQuads(0, nSeg, nRing, true, (a, b, c, d) => idx.push(a, d, c, a, b, d));
  return finish(pos, idx);
}

// Tube around an open curve with hemispherical end caps (a curved capsule).
export function openTube(curve, nSeg, nRing, r, capRings = 6) {
  const C = [];
  for (let i = 0; i <= nSeg; i++) C.push(curve(i / nSeg));
  const T = C.map((_, i) => normalize(sub(C[Math.min(i + 1, nSeg)], C[Math.max(i - 1, 0)])));
  const frames = transportFrames(T, nSeg);
  const rings = []; // [center, n, b, radius scale, axial offset, tangent]
  const ring = (i, rs, ax) => [C[i], frames[i], cross(T[i], frames[i]), rs, ax, T[i]];
  const cap = (k) => (Math.PI / 2) * (k / capRings);
  for (let k = capRings; k >= 1; k--) rings.push(ring(0, Math.cos(cap(k)), -Math.sin(cap(k)) * r));
  for (let i = 0; i <= nSeg; i++) rings.push(ring(i, 1, 0));
  for (let k = 1; k <= capRings; k++) rings.push(ring(nSeg, Math.cos(cap(k)), Math.sin(cap(k)) * r));
  const pos = [], idx = [];
  // pole vertices at both ends
  pos.push(...add(C[0], scale(T[0], -r)));
  for (const [c, n, b, rs, ax, t] of rings) {
    for (let j = 0; j < nRing; j++) {
      const th = (2 * Math.PI * j) / nRing;
      const d = add(scale(n, Math.cos(th)), scale(b, Math.sin(th)));
      pos.push(...add(add(c, scale(d, r * rs)), scale(t, ax)));
    }
  }
  pos.push(...add(C[nSeg], scale(T[nSeg], r)));
  // triangles wind counter-clockwise seen from outside, so normals face out
  const nr = rings.length, last = 1 + nr * nRing;
  for (let j = 0; j < nRing; j++) idx.push(0, 1 + j, 1 + ((j + 1) % nRing));
  ringQuads(1, nr, nRing, false, (a, b, c, d) => idx.push(a, d, c, a, b, d));
  for (let j = 0; j < nRing; j++) idx.push(last, last - nRing + ((j + 1) % nRing), last - nRing + j);
  return finish(pos, idx);
}

// Surface of revolution of a profile [[r, z], ...] that starts and ends on the axis (r = 0), traversed so that the
// solid lies on the left (counter-clockwise in the r-z half plane).
export function revolveProfile(profile, nSeg) {
  const pos = [0, 0, profile[0][1]], idx = [];
  const mids = profile.slice(1, -1);
  for (const [r, z] of mids) {
    for (let j = 0; j < nSeg; j++) {
      const a = (2 * Math.PI * j) / nSeg;
      pos.push(r * Math.cos(a), r * Math.sin(a), z);
    }
  }
  pos.push(0, 0, profile[profile.length - 1][1]);
  const m = mids.length, top = 1 + m * nSeg;
  for (let j = 0; j < nSeg; j++) idx.push(0, 1 + ((j + 1) % nSeg), 1 + j);
  ringQuads(1, m, nSeg, false, (a, b, c, d) => idx.push(a, b, d, a, d, c));
  for (let j = 0; j < nSeg; j++) idx.push(top, top - nSeg + j, top - nSeg + ((j + 1) % nSeg));
  return finish(pos, idx);
}

// Rotation-minimizing frame normals along the tangents T, transported from T[0] over nSeg steps (T wraps).
function transportFrames(T, nSeg) {
  const frames = [normalize(cross(T[0], Math.abs(T[0][2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]))];
  for (let i = 1; i <= nSeg; i++) {
    const n = frames[i - 1], t = T[i % T.length];
    frames.push(normalize(sub(n, scale(t, dot(n, t)))));
  }
  return frames;
}

// quad(a, b, c, d) for consecutive rings of nRing vertices from vertex `base` (a, b on one ring, c, d on the next, b
// and d one step further round); `wrap` also joins the last ring to the first.
function ringQuads(base, nRows, nRing, wrap, quad) {
  for (let i = 0; i < (wrap ? nRows : nRows - 1); i++) {
    const r0 = base + i * nRing, r1 = base + ((i + 1) % nRows) * nRing;
    for (let j = 0; j < nRing; j++) quad(r0 + j, r0 + ((j + 1) % nRing), r1 + j, r1 + ((j + 1) % nRing));
  }
}

// Spur gear with a centre hole: outline radius(theta) sampled at nPerTooth points per tooth, extruded to +-hz.
export function gearMesh(teeth, rRoot, rTip, rHole, hz, nPerTooth = 12) {
  const n = teeth * nPerTooth;
  const outer = [], inner = [];
  for (let i = 0; i < n; i++) {
    const a = (2 * Math.PI * i) / n;
    const ph = ((i % nPerTooth) + 0.5) / nPerTooth; // 0..1 within a tooth
    // trapezoidal tooth: flank-tip-flank-root
    const w = ph < 0.2 ? ph / 0.2 : ph < 0.5 ? 1 : ph < 0.7 ? (0.7 - ph) / 0.2 : 0;
    const r = rRoot + (rTip - rRoot) * w;
    outer.push([r * Math.cos(a), r * Math.sin(a)]);
    inner.push([rHole * Math.cos(a), rHole * Math.sin(a)]);
  }
  const pos = [], idx = [];
  const ring = (pts, z) => { const base = pos.length / 3; for (const [x, y] of pts) pos.push(x, y, z); return base; };
  const ob = ring(outer, -hz), ot = ring(outer, hz), ib = ring(inner, -hz), it = ring(inner, hz);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    idx.push(ob + i, ob + j, ot + j, ob + i, ot + j, ot + i); // outer wall, normal outward
    idx.push(ib + i, it + j, ib + j, ib + i, it + i, it + j); // hole wall, normal toward the axis
    idx.push(ot + i, ot + j, it + j, ot + i, it + j, it + i); // top annulus (+z)
    idx.push(ob + i, ib + j, ob + j, ob + i, ib + i, ib + j); // bottom annulus (-z)
  }
  return finish(pos, idx);
}

// Boundary faces of a voxel set (occ[x + n*(y + n*z)] truthy), voxel size h, centred at the origin.
export function voxelSurface(occ, n, h) {
  const pos = [], idx = [];
  const vmap = new Map();
  const vid = (x, y, z) => {
    const k = `${x},${y},${z}`;
    if (!vmap.has(k)) { vmap.set(k, pos.length / 3); pos.push((x - n / 2) * h, (y - n / 2) * h, (z - n / 2) * h); }
    return vmap.get(k);
  };
  const filled = (x, y, z) => x >= 0 && y >= 0 && z >= 0 && x < n && y < n && z < n && occ[x + n * (y + n * z)];
  // [neighbour, outward quad of cube corners (bit 0: +x, bit 1: +y, bit 2: +z)] for the faces -x, +x, -y, +y, -z, +z
  const faces = [
    [[-1, 0, 0], [0, 4, 6, 2]],
    [[1, 0, 0], [1, 3, 7, 5]],
    [[0, -1, 0], [0, 1, 5, 4]],
    [[0, 1, 0], [2, 6, 7, 3]],
    [[0, 0, -1], [0, 2, 3, 1]],
    [[0, 0, 1], [4, 5, 7, 6]],
  ];
  for (let z = 0; z < n; z++) {
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        if (!filled(x, y, z)) continue;
        for (const [[dx, dy, dz], corners] of faces) {
          if (filled(x + dx, y + dy, z + dz)) continue;
          const [a, b, c, d] = corners.map((k) => vid(x + (k & 1), y + ((k >> 1) & 1), z + (k >> 2)));
          idx.push(a, b, c, a, c, d);
        }
      }
    }
  }
  return finish(pos, idx);
}

export function mengerOccupancy(level) {
  const n = 3 ** level;
  const occ = new Uint8Array(n * n * n);
  for (let z = 0; z < n; z++) {
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) occ[x + n * (y + n * z)] = mengerKeeps(x, y, z);
    }
  }
  return { occ, n };
}

// A Menger sponge drops a cell when, at some scale, two or more of its base-3 digits are 1.
function mengerKeeps(a, b, c) {
  for (; a > 0 || b > 0 || c > 0; a = Math.floor(a / 3), b = Math.floor(b / 3), c = Math.floor(c / 3)) {
    if ((a % 3 === 1) + (b % 3 === 1) + (c % 3 === 1) >= 2) return 0;
  }
  return 1;
}

// Smallest distance between curve samples further apart than `skip` along the curve (closed curves wrap).
export function curveClearance(curve, n, skipFrac, closed = true) {
  const C = [];
  for (let i = 0; i < n; i++) C.push(curve(closed ? i / n : i / (n - 1)));
  const skip = Math.ceil(skipFrac * n);
  let m = Infinity;
  for (let i = 0; i < n; i++) {
    for (let j = i + skip; j < n; j++) {
      const gap = closed ? Math.min(j - i, n - (j - i)) : j - i;
      if (gap < skip) continue;
      m = Math.min(m, Math.hypot(C[i][0] - C[j][0], C[i][1] - C[j][1], C[i][2] - C[j][2]));
    }
  }
  return m;
}

// The demo/test set: name -> {mesh, note}
export function challengeMeshes() {
  const out = {};
  const trefoil = (u) => {
    const t = 2 * Math.PI * u;
    const s = 0.0075;
    return [s * (Math.sin(t) + 2 * Math.sin(2 * t)), s * (Math.cos(t) - 2 * Math.cos(2 * t)), s * -Math.sin(3 * t)];
  };
  checkTube('trefoil_knot', trefoil, 0.0032, true);
  out.trefoil_knot = {
    mesh: closedTube(trefoil, 240, 20, 0.0032),
    note: 'knotted tube (genus 1), strands 1.4 mm apart at the crossings',
  };

  const cinque = (u) => {
    const t = 2 * Math.PI * u;
    const R = 0.017, a = 0.0075;
    const r = R + a * Math.cos(5 * t);
    return [r * Math.cos(2 * t), r * Math.sin(2 * t), a * Math.sin(5 * t)];
  };
  checkTube('cinquefoil_knot', cinque, 0.0026, true);
  out.cinquefoil_knot = { mesh: closedTube(cinque, 400, 16, 0.0026), note: '(2,5) torus knot: five tight crossings' };

  const dirs = icosphere(1, 1).positions; // 42 spike directions
  const spikes = [];
  for (let i = 0; i < dirs.length; i += 3) spikes.push([dirs[i], dirs[i + 1], dirs[i + 2]]);
  const cos0 = Math.cos((11 * Math.PI) / 180);
  out.urchin = {
    mesh: radialMesh(5, (x, y, z) => {
      let s = 0;
      for (const d of spikes) {
        const c = x * d[0] + y * d[1] + z * d[2];
        if (c > cos0) s = Math.max(s, ((c - cos0) / (1 - cos0)) ** 2.2);
      }
      return 0.012 * (1 + 1.2 * s);
    }),
    note: 'sphere with 42 sharp spikes (tips under one grid cell wide)',
  };

  out.gear = { mesh: gearMesh(18, 0.019, 0.025, 0.007, 0.0055), note: '18-tooth spur gear with a centre hole' };

  const cupProfile = [[0, 0], [0.019, 0], [0.021, 0.042], [0.0178, 0.042], [0.016, 0.004], [0, 0.004]];
  out.cup = {
    mesh: revolveProfile(cupProfile.map(([r, z]) => [r, z - 0.021]), 72),
    note: 'thin-walled tapered cup (3 mm wall), open cavity',
  };

  const sHook = (u) => {
    const R = 0.0115;
    const a = Math.PI * 1.5 * (2 * u - 1);
    // two arcs joined at the origin: u < 0.5 upper hook, u >= 0.5 lower hook
    if (a < 0) { const th = -a; return [R * Math.sin(th) * -1, R - R * Math.cos(th), 0]; }
    return [R * Math.sin(a), -R + R * Math.cos(a), 0];
  };
  checkTube('s_hook', sHook, 0.003, false);
  out.s_hook = {
    mesh: openTube(sHook, 160, 16, 0.003),
    note: 'S hook: two 270-degree open arcs; hooks can catch one another',
  };

  const { occ, n } = mengerOccupancy(2);
  out.menger_sponge = {
    mesh: voxelSurface(occ, n, 0.046 / n),
    note: 'level-2 Menger sponge: 400 cubes, 72 tunnels, sharp edges',
  };

  out.rock = {
    mesh: radialMesh(4, (x, y, z) => {
      const f =
        1 + 0.18 * Math.sin(5.1 * x + 1.3) * Math.cos(4.3 * y - 0.7) + 0.12 * Math.sin(7.7 * z + 2.1 * x) +
        0.07 * Math.cos(11.3 * y + 3.1 * z);
      const sx = 1.25, sy = 1.0, sz = 0.72;
      return 0.017 * f / Math.hypot(x / sx, y / sy, z / sz) * Math.hypot(x, y, z);
    }),
    note: 'lumpy flattened rock (non-convex, no symmetry)',
  };
  return out;
}

function checkTube(name, curve, r, closed) {
  const c = curveClearance(curve, 600, 0.12, closed);
  if (c < 2.2 * r) throw new Error(`${name}: strands ${c.toFixed(5)} m apart, tube diameter ${2 * r}`);
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function normalize(a) {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [1, 0, 0];
}
