// Triangle meshes to sampled signed distance grids ("grid" shapes).
//
// bakeMeshSdf(mesh, opts) samples the exact signed distance of a triangle mesh on a regular grid:
// - distance: closest point on the triangle set, found through a bounding volume hierarchy;
// - sign near the surface (|d| < 1.5 cells): the angle-weighted pseudonormal of the closest feature (face, edge or
//   vertex), which is exact for closed, consistently oriented meshes;
// - sign away from it: a flood fill from the padded grid boundary that only steps between samples whose distances
//   both exceed half a cell (so it can never cross the surface). Holes narrower than a cell, a missing face, or a
//   badly oriented patch therefore change the sign only next to the defect, not across the whole interior.
// The result is a plain object (the "grid" shape spec, see shapes.js GridShape) with the samples in `values`
// (Float32Array, x fastest). encodeGridFile/decodeGridFile store it as a small binary file: the 8-byte magic
// SDPGRID1, a u32 header length, a UTF-8 JSON header, then little-endian int16 samples scaled by header.range.
//
// The trilinear interpolant of exact distance samples has gradient components bounded by the sample differences,
// so its Lipschitz constant can exceed 1 (up to sqrt(3) near ridges of the distance field); measureLipschitz
// computes the actual bound cell by cell and the baker records it as lipschitz_measured (GridShape explains why the
// shape still declares 1).

export function parseObj(text) {
  const pos = [];
  const idx = [];
  for (const line of text.split(/\r?\n/)) {
    if (line.startsWith('v ')) {
      const p = line.trim().split(/\s+/);
      pos.push(Number(p[1]), Number(p[2]), Number(p[3]));
    } else if (line.startsWith('f ')) {
      const p = line.trim().split(/\s+/).slice(1).map((tok) => {
        const k = parseInt(tok.split('/')[0], 10);
        return k < 0 ? pos.length / 3 + k : k - 1;
      });
      for (let i = 1; i + 1 < p.length; i++) idx.push(p[0], p[i], p[i + 1]);
    }
  }
  return { positions: Float64Array.from(pos), indices: Uint32Array.from(idx) };
}

export function writeObj(mesh) {
  const out = [];
  const P = mesh.positions;
  for (let i = 0; i < P.length; i += 3) out.push(`v ${P[i]} ${P[i + 1]} ${P[i + 2]}`);
  const I = mesh.indices;
  for (let i = 0; i < I.length; i += 3) out.push(`f ${I[i] + 1} ${I[i + 1] + 1} ${I[i + 2] + 1}`);
  return out.join('\n') + '\n';
}

// Merge vertices closer than tol (relative to the bounding box) and drop degenerate triangles.
export function weldMesh(mesh, relTol = 1e-7) {
  const P = mesh.positions;
  const n = P.length / 3;
  const [lo, hi] = meshBounds(mesh);
  const ext = Math.max(0, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const q = 1 / Math.max(ext * relTol, 1e-30);
  const map = new Map();
  const remap = new Uint32Array(n);
  const outP = [];
  for (let i = 0; i < n; i++) {
    const key = `${Math.round(P[3 * i] * q)},${Math.round(P[3 * i + 1] * q)},${Math.round(P[3 * i + 2] * q)}`;
    let id = map.get(key);
    if (id === undefined) {
      id = outP.length / 3;
      map.set(key, id);
      outP.push(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
    }
    remap[i] = id;
  }
  const I = mesh.indices;
  const outI = [];
  for (let t = 0; t < I.length; t += 3) {
    const a = remap[I[t]], b = remap[I[t + 1]], c = remap[I[t + 2]];
    if (a !== b && b !== c && c !== a) outI.push(a, b, c);
  }
  return { positions: Float64Array.from(outP), indices: Uint32Array.from(outI) };
}

export function meshBounds(mesh) {
  const P = mesh.positions;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], P[i + k]);
      hi[k] = Math.max(hi[k], P[i + k]);
    }
  }
  return [lo, hi];
}

// Edge use counts: a closed, consistently oriented mesh uses every directed edge exactly once and its reverse once.
export function meshTopology(mesh) {
  const I = mesh.indices;
  const directed = new Map();
  for (let t = 0; t < I.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      const a = I[t + e], b = I[t + ((e + 1) % 3)];
      const k = `${a},${b}`;
      directed.set(k, (directed.get(k) ?? 0) + 1);
    }
  }
  let boundaryEdges = 0, nonManifoldEdges = 0, misorientedEdges = 0;
  for (const [k, c] of directed) {
    const [a, b] = k.split(',');
    const r = directed.get(`${b},${a}`) ?? 0;
    if (c > 1) misorientedEdges += 1;
    if (r === 0) boundaryEdges += 1;
    else if (c + r > 2) nonManifoldEdges += 1;
  }
  const triangles = I.length / 3, vertices = mesh.positions.length / 3;
  const closed = boundaryEdges === 0 && nonManifoldEdges === 0 && misorientedEdges === 0;
  return { triangles, vertices, boundaryEdges, nonManifoldEdges, misorientedEdges, closed };
}

// ---------------------------------------------------------------------------------------------------------------
// Closest point queries

class TriangleBvh {
  constructor(mesh) {
    const P = mesh.positions, I = mesh.indices;
    const nt = I.length / 3;
    this.P = P;
    this.I = I;
    const cen = new Float64Array(3 * nt);
    const tlo = new Float64Array(3 * nt), thi = new Float64Array(3 * nt);
    for (let t = 0; t < nt; t++) {
      for (let k = 0; k < 3; k++) {
        const a = P[3 * I[3 * t] + k], b = P[3 * I[3 * t + 1] + k], c = P[3 * I[3 * t + 2] + k];
        tlo[3 * t + k] = Math.min(a, b, c);
        thi[3 * t + k] = Math.max(a, b, c);
        cen[3 * t + k] = (a + b + c) / 3;
      }
    }
    const order = Uint32Array.from({ length: nt }, (_, t) => t);
    const nodes = []; // [lo0,lo1,lo2,hi0,hi1,hi2,left,right,start,count]
    const build = (s, e) => {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = s; i < e; i++) {
        const t = order[i];
        for (let k = 0; k < 3; k++) {
          lo[k] = Math.min(lo[k], tlo[3 * t + k]);
          hi[k] = Math.max(hi[k], thi[3 * t + k]);
        }
      }
      const id = nodes.length;
      nodes.push(null);
      if (e - s <= 4) {
        nodes[id] = [...lo, ...hi, -1, -1, s, e - s];
        return id;
      }
      let ax = 0;
      const ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
      if (ext[1] > ext[ax]) ax = 1;
      if (ext[2] > ext[ax]) ax = 2;
      const sub = Array.from(order.subarray(s, e)).sort((u, v) => cen[3 * u + ax] - cen[3 * v + ax]);
      order.set(sub, s);
      const m = (s + e) >> 1;
      const l = build(s, m);
      const r = build(m, e);
      nodes[id] = [...lo, ...hi, l, r, s, e - s];
      return id;
    };
    build(0, nt);
    this.order = order;
    this.nodes = Float64Array.from(nodes.flat());
  }

  // Returns [dist2, triangle, region, qx, qy, qz]; region 0 face, 1..3 vertex a/b/c, 4 edge ab, 5 edge bc, 6 edge ca.
  closest(px, py, pz, out) {
    const N = this.nodes, P = this.P, I = this.I, order = this.order;
    let best = Infinity, bt = -1, br = 0, bx = 0, by = 0, bz = 0;
    const stack = [0];
    const q = [0, 0, 0, 0];
    while (stack.length) {
      const n = stack.pop() * 10;
      const dx = Math.max(N[n] - px, 0, px - N[n + 3]);
      const dy = Math.max(N[n + 1] - py, 0, py - N[n + 4]);
      const dz = Math.max(N[n + 2] - pz, 0, pz - N[n + 5]);
      if (dx * dx + dy * dy + dz * dz >= best) continue;
      if (N[n + 6] < 0) {
        const s = N[n + 8], c = N[n + 9];
        for (let i = s; i < s + c; i++) {
          const t = order[i];
          const ia = 3 * I[3 * t], ib = 3 * I[3 * t + 1], ic = 3 * I[3 * t + 2];
          closestPointTriangle(
            px, py, pz, P[ia], P[ia + 1], P[ia + 2], P[ib], P[ib + 1], P[ib + 2], P[ic], P[ic + 1], P[ic + 2], q
          );
          const ex = px - q[0], ey = py - q[1], ez = pz - q[2];
          const d2 = ex * ex + ey * ey + ez * ez;
          if (d2 < best) { best = d2; bt = t; br = q[3]; bx = q[0]; by = q[1]; bz = q[2]; }
        }
      } else {
        stack.push(N[n + 6], N[n + 7]);
      }
    }
    out.set([best, bt, br, bx, by, bz]);
    return out;
  }
}

// Ericson, Real-Time Collision Detection 5.1.5, with the Voronoi region of the closest point.
function closestPointTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, out) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) return setPoint(out, ax, ay, az, 1);
  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return setPoint(out, bx, by, bz, 2);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return setPoint(out, ax + v * abx, ay + v * aby, az + v * abz, 4);
  }
  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return setPoint(out, cx, cy, cz, 3);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return setPoint(out, ax + w * acx, ay + w * acy, az + w * acz, 6);
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return setPoint(out, bx + w * (cx - bx), by + w * (cy - by), bz + w * (cz - bz), 5);
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom, w = vc * denom;
  setPoint(out, ax + abx * v + acx * w, ay + aby * v + acy * w, az + abz * v + acz * w, 0);
}

function setPoint(out, x, y, z, region) {
  out[0] = x;
  out[1] = y;
  out[2] = z;
  out[3] = region;
}

// Face normals, angle-weighted vertex normals and edge normals (sum of the two face normals) for sign tests.
function pseudoNormals(mesh) {
  const P = mesh.positions, I = mesh.indices;
  const nt = I.length / 3, nv = P.length / 3;
  const fn = new Float64Array(3 * nt);
  const vn = new Float64Array(3 * nv);
  const en = new Map();
  for (let t = 0; t < nt; t++) {
    const v = [I[3 * t], I[3 * t + 1], I[3 * t + 2]];
    const p = v.map((i) => [P[3 * i], P[3 * i + 1], P[3 * i + 2]]);
    const n = norm3(cross3(sub3(p[1], p[0]), sub3(p[2], p[0])));
    fn.set(n, 3 * t);
    for (let k = 0; k < 3; k++) {
      const e1 = norm3(sub3(p[(k + 1) % 3], p[k])), e2 = norm3(sub3(p[(k + 2) % 3], p[k]));
      const ang = Math.acos(Math.max(-1, Math.min(1, dot3(e1, e2))));
      for (let j = 0; j < 3; j++) vn[3 * v[k] + j] += ang * n[j];
      const key = edgeKey(v[k], v[(k + 1) % 3]);
      const cur = en.get(key) ?? [0, 0, 0];
      en.set(key, [cur[0] + n[0], cur[1] + n[1], cur[2] + n[2]]);
    }
  }
  return { fn, vn, en };
}

function featureNormal(mesh, pn, t, region) {
  const I = mesh.indices;
  if (region === 0) return [pn.fn[3 * t], pn.fn[3 * t + 1], pn.fn[3 * t + 2]];
  if (region <= 3) {
    const v = I[3 * t + region - 1];
    return [pn.vn[3 * v], pn.vn[3 * v + 1], pn.vn[3 * v + 2]];
  }
  const e = region - 4;
  return pn.en.get(edgeKey(I[3 * t + e], I[3 * t + ((e + 1) % 3)]));
}

const edgeKey = (a, b) => (a < b ? `${a},${b}` : `${b},${a}`);

// ---------------------------------------------------------------------------------------------------------------
// Baking

// Sample grid for the box [mlo, mhi]: res cells along its longest side plus padCells (>= 2) on every side, centred.
function gridLayout([mlo, mhi], opts) {
  const res = Math.max(8, Math.round(opts.res ?? 48));
  const h = Math.max(mhi[0] - mlo[0], mhi[1] - mlo[1], mhi[2] - mlo[2]) / res;
  const pad = Math.max(2, Math.round(opts.padCells ?? 4));
  const dims = [0, 1, 2].map((k) => Math.ceil((mhi[k] - mlo[k]) / h) + 1 + 2 * pad);
  const lo = [0, 1, 2].map((k) => 0.5 * (mlo[k] + mhi[k]) - 0.5 * (dims[k] - 1) * h);
  return { dims, lo, h };
}

// The "grid" shape spec for baked samples; stats starts with the mesh topology counts.
function gridSpec(name, { dims, lo, h }, values, topo, signDisagreements, meshBounds) {
  const lip = measureLipschitz(values, dims, h);
  return {
    type: 'grid',
    name,
    dims,
    lo,
    cell: h,
    lipschitz_measured: lip.max,
    values,
    stats: { ...topo, signDisagreements, lipschitzMax: lip.max, lipschitzNearSurface: lip.near, meshBounds },
  };
}

// Calls f(ix, iy, iz, i) for every sample, x fastest (i = ix + nx * (iy + ny * iz)).
function forEachSample([nx, ny, nz], f) {
  for (let iz = 0, i = 0; iz < nz; iz++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++, i++) f(ix, iy, iz, i);
    }
  }
}

function onBoundary([nx, ny, nz], x, y, z) {
  return x === 0 || y === 0 || z === 0 || x === nx - 1 || y === ny - 1 || z === nz - 1;
}

/**
 * @param {{positions: Float64Array, indices: Uint32Array}} meshIn triangle mesh (any units; welded here)
 * @param {{res?: number, padCells?: number, name?: string}} opts res: cells along the longest side of the mesh box
 */
export function bakeMeshSdf(meshIn, opts = {}) {
  const mesh = weldMesh(meshIn);
  const topo = meshTopology(mesh);
  const bounds = meshBounds(mesh);
  const layout = gridLayout(bounds, opts);
  const { dims, lo, h } = layout;
  const n = dims[0] * dims[1] * dims[2];
  const bvh = new TriangleBvh(mesh);
  const pn = pseudoNormals(mesh);
  const dist = new Float64Array(n);
  const near = new Int8Array(n); // +1 / -1 pseudonormal sign for near samples, 0 otherwise
  const q = new Float64Array(6);
  forEachSample(dims, (ix, iy, iz, i) => {
    const px = lo[0] + ix * h, py = lo[1] + iy * h, pz = lo[2] + iz * h;
    bvh.closest(px, py, pz, q);
    const d = Math.sqrt(q[0]);
    dist[i] = d;
    if (d < 1.5 * h) {
      const nrm = featureNormal(mesh, pn, q[1], q[2]);
      const s = (px - q[3]) * nrm[0] + (py - q[4]) * nrm[1] + (pz - q[5]) * nrm[2];
      near[i] = s >= 0 ? 1 : -1;
    }
  });
  // Flood fill the outside from the grid boundary through steps that cannot cross the surface.
  const outside = new Uint8Array(n);
  const queue = new Int32Array(n);
  let qh = 0, qt = 0;
  const half = 0.5 * h;
  forEachSample(dims, (ix, iy, iz, i) => {
    if (onBoundary(dims, ix, iy, iz) && dist[i] > half) {
      outside[i] = 1;
      queue[qt++] = i;
    }
  });
  const [nx, ny] = dims;
  const strides = [1, -1, nx, -nx, nx * ny, -nx * ny];
  while (qh < qt) {
    const i = queue[qh++];
    const c = [i % nx, ((i / nx) | 0) % ny, (i / (nx * ny)) | 0];
    for (let k = 0; k < 6; k++) {
      // even k steps up axis k >> 1, odd k down; never off the grid
      if (c[k >> 1] === (k & 1 ? 0 : dims[k >> 1] - 1)) continue;
      const j = i + strides[k];
      if (!outside[j] && dist[j] > half) {
        outside[j] = 1;
        queue[qt++] = j;
      }
    }
  }
  const values = new Float32Array(n);
  let disagree = 0;
  for (let i = 0; i < n; i++) {
    const flood = outside[i] ? 1 : -1;
    const s = near[i] || flood;
    if (dist[i] > half && s !== flood) disagree += 1;
    values[i] = s * dist[i];
  }
  return gridSpec(opts.name ?? 'mesh', layout, values, topo, disagree, bounds);
}

/**
 * Sample any SDF into a grid of the same layout as bakeMeshSdf: `sdf(x, y, z)` gives the signed distance, `bounds` the
 * [lo, hi] box of the zero set. Used to precompute expensive analytic shapes, and for analytic/grid twins in tests.
 */
export function bakeFieldSdf(sdf, bounds, opts = {}) {
  const layout = gridLayout(bounds, opts);
  const { dims, lo, h } = layout;
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  forEachSample(dims, (ix, iy, iz, i) => {
    values[i] = sdf(lo[0] + ix * h, lo[1] + iy * h, lo[2] + iz * h);
  });
  const topo = { triangles: 0, closed: true, boundaryEdges: 0, nonManifoldEdges: 0, misorientedEdges: 0 };
  return gridSpec(opts.name ?? 'field', layout, values, topo, 0, [bounds[0], bounds[1]]);
}

// Exact bound of |grad| of the trilinear interpolant, cell by cell. Each partial derivative is bilinear in the other
// two coordinates and constant in its own, so |grad|^2 is convex in each coordinate and peaks at a cell corner, where
// the partials are the three edge differences leaving that corner. Next to edges and corners of the shape the exact
// distance drops by a full cell along all three axes at once, so this reaches sqrt(3) there even for a box.
export function measureLipschitz(values, dims, h) {
  const [nx, ny, nz] = dims;
  const at = (x, y, z) => values[x + nx * (y + ny * z)];
  let max = 0, near = 0;
  for (let z = 0; z + 1 < nz; z++) {
    for (let y = 0; y + 1 < ny; y++) {
      for (let x = 0; x + 1 < nx; x++) {
        let L2 = 0;
        for (let c = 0; c < 8; c++) {
          const a = c & 1, b = (c >> 1) & 1, e = (c >> 2) & 1;
          const v = at(x + a, y + b, z + e);
          const dx = at(x + 1 - a, y + b, z + e) - v;
          const dy = at(x + a, y + 1 - b, z + e) - v;
          const dz = at(x + a, y + b, z + 1 - e) - v;
          L2 = Math.max(L2, dx * dx + dy * dy + dz * dz);
        }
        const L = Math.sqrt(L2) / h;
        if (L > max) max = L;
        if (Math.abs(at(x, y, z)) < 2 * h && L > near) near = L;
      }
    }
  }
  return { max, near };
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation (CPU reference; shapes.js emits the same arithmetic in WGSL)

// Trilinear value at a point clamped into the sample box, plus the distance from the point to that box.
export function gridEvalClamped(g, x, y, z) {
  const [nx, ny, nz] = g.dims;
  const h = g.cell;
  const cx = Math.min(Math.max(x, g.lo[0]), g.lo[0] + (nx - 1) * h);
  const cy = Math.min(Math.max(y, g.lo[1]), g.lo[1] + (ny - 1) * h);
  const cz = Math.min(Math.max(z, g.lo[2]), g.lo[2] + (nz - 1) * h);
  const ux = (cx - g.lo[0]) / h, uy = (cy - g.lo[1]) / h, uz = (cz - g.lo[2]) / h;
  const ix = Math.min(Math.floor(ux), nx - 2);
  const iy = Math.min(Math.floor(uy), ny - 2);
  const iz = Math.min(Math.floor(uz), nz - 2);
  const fx = ux - ix, fy = uy - iy, fz = uz - iz;
  const V = g.values;
  const b = ix + nx * (iy + ny * iz);
  const sx = 1, sy = nx, sz = nx * ny;
  const c00 = V[b] * (1 - fx) + V[b + sx] * fx;
  const c10 = V[b + sy] * (1 - fx) + V[b + sy + sx] * fx;
  const c01 = V[b + sz] * (1 - fx) + V[b + sz + sx] * fx;
  const c11 = V[b + sz + sy] * (1 - fx) + V[b + sz + sy + sx] * fx;
  const c0 = c00 * (1 - fy) + c10 * fy;
  const c1 = c01 * (1 - fy) + c11 * fy;
  const v = c0 * (1 - fz) + c1 * fz;
  const out = Math.hypot(x - cx, y - cy, z - cz);
  return { v, out };
}

// Smallest sample on the boundary of the sample box: d(X) >= dist(X, box) + boundaryMin - cell (Lipschitz slack).
// Visits only the boundary samples (rows inside the box touch it at x = 0 and x = nx - 1): this runs per grid shape
// at scene load.
export function gridBoundaryMin({ dims: [nx, ny, nz], values }) {
  let m = Infinity;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      const step = z > 0 && z < nz - 1 && y > 0 && y < ny - 1 ? Math.max(nx - 1, 1) : 1;
      for (let x = 0, i = nx * (y + ny * z); x < nx; x += step) m = Math.min(m, values[i + x]);
    }
  }
  return m;
}

// ---------------------------------------------------------------------------------------------------------------
// File format

const MAGIC = 'SDPGRID1';

export function encodeGridFile(g) {
  let range = 0;
  for (let i = 0; i < g.values.length; i++) range = Math.max(range, Math.abs(g.values[i]));
  range = range > 0 ? range : 1;
  const header = {
    format: 'sdp-grid-1',
    name: g.name,
    dims: g.dims,
    lo: g.lo,
    cell: g.cell,
    lipschitz_measured: g.lipschitz_measured ?? null,
    range,
    encoding: 'int16-le',
    stats: g.stats ?? null,
  };
  const hb = new TextEncoder().encode(JSON.stringify(header));
  const hlen = (hb.length + 3) & ~3;
  const buf = new ArrayBuffer(12 + hlen + 2 * g.values.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < 8; i++) u8[i] = MAGIC.charCodeAt(i);
  new DataView(buf).setUint32(8, hlen, true);
  u8.fill(32, 12, 12 + hlen);
  u8.set(hb, 12);
  const dv = new DataView(buf, 12 + hlen);
  for (let i = 0; i < g.values.length; i++) dv.setInt16(2 * i, Math.round((g.values[i] / range) * 32767), true);
  return new Uint8Array(buf);
}

export function decodeGridFile(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const magic = String.fromCharCode(...u8.subarray(0, 8));
  if (magic !== MAGIC) throw new Error('not an sdp-grid-1 file (bad magic)');
  const dvh = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const hlen = dvh.getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(u8.subarray(12, 12 + hlen)).trim());
  const { name, dims, lo, cell, lipschitz_measured, stats } = header;
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  const off = 12 + hlen;
  for (let i = 0; i < values.length; i++) values[i] = (dvh.getInt16(off + 2 * i, true) / 32767) * header.range;
  return { type: 'grid', name, dims, lo, cell, lipschitz_measured, values, stats };
}

function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm3(a) { const l = Math.hypot(a[0], a[1], a[2]); return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0]; }
