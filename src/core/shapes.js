// Composable 14-operator Signed Distance Field (SDF) DAG:
// - Exact CPU evaluation & bounding boxes matching verify.py bit-for-bit
// - Shape deduplication & JIT WGSL compiler emitting both scalar eval_shape()
//   and analytic forward-mode AD eval_shape_grad() + parametric rates.
//
// Each shape emits the bodies of three WGSL functions of (p_in: vec3<f32>, s_in: vec4<f32>, t_in: f32) for its DAG
// node id `nid`, given its children's node ids `c`: wgslVal (sdf_val_<nid>, the f32 value), wgslLb (sdf_lb_<nid>,
// with f_cut_in: a lower bound once the value is known to reach f_cut_in) and wgslD3 (sdf_d3_<nid>, a Dual3).

import { quatToMat, matVec, matTVec, fmtF32 } from './math.js';
import { CompiledExpr, WGSL_DUAL3_HELPERS, smin, roundEven } from './expr.js';
import { gridEvalClamped, gridBoundaryMin } from './mesh_sdf.js';

const v3 = (a) => `vec3<f32>(${fmtF32(a[0])}, ${fmtF32(a[1])}, ${fmtF32(a[2])})`;
// WGSL mat3x3 from its three columns
const mat3 = (cols) => `mat3x3<f32>(\n${cols.map((c) => `    ${v3(c)}`).join(',\n')}\n  )`;
const padBox = ([lo, hi], pad) => [lo.map((v) => v - pad), hi.map((v) => v + pad)];
const wgslReturn = (em) => `${em.lines.join('\n')}\n  return ${em.expr};`;

export class Shape {
  constructor(type, child = null) {
    this.type = type;
    this.child = child;
    this.lipschitz = child ? child.lipschitz : 1.0;
    this.parametric = child ? child.parametric : false;
    this._bboxCache = null;
    this._minExtCache = null;
    this._minFeatCache = null;
  }

  /**
   * Evaluate N points packed in Float64Array X (length 3*N) -> Float64Array(N).
   */
  sdfBatch(X, N, s = null, t = 0.0, out = null) {
    const res = out ?? new Float64Array(N);
    for (let i = 0; i < N; i++) {
      res[i] = this.sdfPoint(X[3 * i], X[3 * i + 1], X[3 * i + 2], s, t);
    }
    return res;
  }

  gradPoint(x, y, z, s = null, t = 0.0, eps = 1e-6) {
    const gx = (this.sdfPoint(x + eps, y, z, s, t) - this.sdfPoint(x - eps, y, z, s, t)) / (2 * eps);
    const gy = (this.sdfPoint(x, y + eps, z, s, t) - this.sdfPoint(x, y - eps, z, s, t)) / (2 * eps);
    const gz = (this.sdfPoint(x, y, z + eps, s, t) - this.sdfPoint(x, y, z - eps, s, t)) / (2 * eps);
    return [gx, gy, gz];
  }

  bbox() {
    if (!this._bboxCache) this._bboxCache = this._computeBbox();
    return [this._bboxCache[0].slice(), this._bboxCache[1].slice()];
  }

  cullBbox() {
    if (!this._cullBboxCache) this._cullBboxCache = this._computeCullBbox();
    return [this._cullBboxCache[0].slice(), this._cullBboxCache[1].slice()];
  }

  _computeCullBbox() {
    return this.bbox();
  }

  // Box of the cells near the surface: 12^3 cells, then 4^3 and again 4^3 sub-cells of the cells on the hull of the
  // near-surface set, a cell counting as near when its centre value / L is within its half diagonal.
  // Everything is written out in this one method (no helper closures, no recursion, no small inner loops): compacted
  // versions of it made scene loading 15-25% slower on bbox-heavy scenes, as V8 then inlines less of sdfPoint here.
  _tightenLipschitzBbox() {
    const [lo, hi] = this.bbox();
    if (this.parametric) return [lo, hi];
    const invLip = 1.0 / Math.max(this.lipschitz, 1.0);
    const n0 = 12;
    const dx0 = (hi[0] - lo[0]) / n0;
    const dy0 = (hi[1] - lo[1]) / n0;
    const dz0 = (hi[2] - lo[2]) / n0;
    const hd0 = 0.5 * Math.hypot(dx0, dy0, dz0) + 1e-6;
    const active = [];
    let minIx = n0, maxIx = -1, minIy = n0, maxIy = -1, minIz = n0, maxIz = -1;
    for (let ix = 0; ix < n0; ix++) {
      const cx = lo[0] + (ix + 0.5) * dx0;
      for (let iy = 0; iy < n0; iy++) {
        const cy = lo[1] + (iy + 0.5) * dy0;
        for (let iz = 0; iz < n0; iz++) {
          const cz = lo[2] + (iz + 0.5) * dz0;
          if (this.sdfPoint(cx, cy, cz, null, 0.0) * invLip <= hd0) {
            active.push([ix, iy, iz]);
            if (ix < minIx) minIx = ix;
            if (ix > maxIx) maxIx = ix;
            if (iy < minIy) minIy = iy;
            if (iy > maxIy) maxIy = iy;
            if (iz < minIz) minIz = iz;
            if (iz > maxIz) maxIz = iz;
          }
        }
      }
    }
    if (active.length === 0) return [lo, hi];

    const sub = 4;
    const dxs = dx0 / sub;
    const dys = dy0 / sub;
    const dzs = dz0 / sub;
    const hds = 0.5 * Math.hypot(dxs, dys, dzs) + 1e-6;
    const tLo = [lo[0] + (minIx + 1) * dx0, lo[1] + (minIy + 1) * dy0, lo[2] + (minIz + 1) * dz0];
    const tHi = [lo[0] + maxIx * dx0, lo[1] + maxIy * dy0, lo[2] + maxIz * dz0];
    let anyHit = false;
    for (let k = 0; k < active.length; k++) {
      const [ix, iy, iz] = active[k];
      const onSkin =
        ix === minIx || ix === maxIx ||
        iy === minIy || iy === maxIy ||
        iz === minIz || iz === maxIz;
      const bx0 = lo[0] + ix * dx0;
      const by0 = lo[1] + iy * dy0;
      const bz0 = lo[2] + iz * dz0;
      if (!onSkin) {
        anyHit = true;
        if (bx0 < tLo[0]) tLo[0] = bx0;
        if (by0 < tLo[1]) tLo[1] = by0;
        if (bz0 < tLo[2]) tLo[2] = bz0;
        if (bx0 + dx0 > tHi[0]) tHi[0] = bx0 + dx0;
        if (by0 + dy0 > tHi[1]) tHi[1] = by0 + dy0;
        if (bz0 + dz0 > tHi[2]) tHi[2] = bz0 + dz0;
        continue;
      }
      for (let sx = 0; sx < sub; sx++) {
        const x0 = bx0 + sx * dxs;
        const cx = x0 + 0.5 * dxs;
        for (let sy = 0; sy < sub; sy++) {
          const y0 = by0 + sy * dys;
          const cy = y0 + 0.5 * dys;
          for (let sz = 0; sz < sub; sz++) {
            const z0 = bz0 + sz * dzs;
            const cz = z0 + 0.5 * dzs;
            if (this.sdfPoint(cx, cy, cz, null, 0.0) * invLip <= hds) {
              const sub2 = 4;
              const dx2 = dxs / sub2, dy2 = dys / sub2, dz2 = dzs / sub2;
              const hd2 = 0.5 * Math.hypot(dx2, dy2, dz2) + 1e-6;
              for (let ux = 0; ux < sub2; ux++) {
                const ux0 = x0 + ux * dx2;
                for (let uy = 0; uy < sub2; uy++) {
                  const uy0 = y0 + uy * dy2;
                  for (let uz = 0; uz < sub2; uz++) {
                    const uz0 = z0 + uz * dz2;
                    if (this.sdfPoint(ux0 + 0.5 * dx2, uy0 + 0.5 * dy2, uz0 + 0.5 * dz2, null, 0.0) * invLip <= hd2) {
                      anyHit = true;
                      if (ux0 < tLo[0]) tLo[0] = ux0;
                      if (uy0 < tLo[1]) tLo[1] = uy0;
                      if (uz0 < tLo[2]) tLo[2] = uz0;
                      if (ux0 + dx2 > tHi[0]) tHi[0] = ux0 + dx2;
                      if (uy0 + dy2 > tHi[1]) tHi[1] = uy0 + dy2;
                      if (uz0 + dz2 > tHi[2]) tHi[2] = uz0 + dz2;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    if (!anyHit) return [lo, hi];
    return [
      [Math.max(lo[0], tLo[0] - 4e-4), Math.max(lo[1], tLo[1] - 4e-4), Math.max(lo[2], tLo[2] - 4e-4)],
      [Math.min(hi[0], tHi[0] + 4e-4), Math.min(hi[1], tHi[1] + 4e-4), Math.min(hi[2], tHi[2] + 4e-4)],
    ];
  }

  minExtent() {
    if (this._minExtCache === null) {
      const [lo, hi] = this.bbox();
      this._minExtCache = Math.min(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    }
    return this._minExtCache;
  }

  minFeatureThickness() {
    if (this._minFeatCache === null) {
      this._minFeatCache = Math.max(1e-6, this._computeMinFeature());
    }
    return this._minFeatCache;
  }

  _computeMinFeature() {
    return this.minExtent();
  }

  wgslLb(nid) {
    return `  void_unused_lb(f_cut_in);\n  return sdf_val_${nid}(p_in, s_in, t_in);`;
  }
}

export class SphereShape extends Shape {
  constructor(r) {
    super('sphere');
    this.r = Number(r);
    if (!(this.r > 0)) throw new Error('sphere radius must be positive');
  }
  sdfPoint(x, y, z) {
    return Math.hypot(x, y, z) - this.r;
  }
  _computeBbox() {
    return [[-this.r, -this.r, -this.r], [this.r, this.r, this.r]];
  }
  _computeMinFeature() {
    return 2.0 * this.r;
  }
  canonicalKey() {
    return `sphere(${this.r})`;
  }
  wgslVal() {
    return `  return length(p_in) - ${fmtF32(this.r)};`;
  }
  wgslD3() {
    return `  let l = length(p_in);
  let g = select(vec3<f32>(0.0, 0.0, 1.0), p_in / l, l > 1e-12);
  return Dual3(l - ${fmtF32(this.r)}, g);`;
  }
}

export class BoxShape extends Shape {
  constructor(half, round = 0.0) {
    super('box');
    this.h = half.map(Number);
    this.rr = Number(round);
    const minH = Math.min(this.h[0], this.h[1], this.h[2]);
    if (this.h.length !== 3 || minH <= 0 || this.rr < 0 || this.rr > minH + 1e-12) {
      throw new Error(`Invalid box half=${half}, round=${round}`);
    }
    this.core = [this.h[0] - this.rr, this.h[1] - this.rr, this.h[2] - this.rr];
  }
  sdfPoint(x, y, z) {
    const qx = Math.abs(x) - this.core[0];
    const qy = Math.abs(y) - this.core[1];
    const qz = Math.abs(z) - this.core[2];
    const out = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
    const ins = Math.min(Math.max(qx, qy, qz), 0);
    return out + ins - this.rr;
  }
  _computeBbox() {
    return [[-this.h[0], -this.h[1], -this.h[2]], [this.h[0], this.h[1], this.h[2]]];
  }
  _computeMinFeature() {
    return 2.0 * Math.min(this.h[0], this.h[1], this.h[2]);
  }
  canonicalKey() {
    return `box(${this.h.join(',')};${this.rr})`;
  }
  wgslVal() {
    return `  let q = abs(p_in) - ${v3(this.core)};
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - ${fmtF32(this.rr)};`;
  }
  wgslD3() {
    return `  let sx = select(-1.0, 1.0, p_in.x >= 0.0);
  let sy = select(-1.0, 1.0, p_in.y >= 0.0);
  let sz = select(-1.0, 1.0, p_in.z >= 0.0);
  let sgn = vec3<f32>(sx, sy, sz);
  let q = abs(p_in) - ${v3(this.core)};
  let qp = max(q, vec3<f32>(0.0));
  let lp = length(qp);
  let qmax = max(q.x, max(q.y, q.z));
  let val = lp + min(qmax, 0.0) - ${fmtF32(this.rr)};
  var g_in = vec3<f32>(0.0, 0.0, sz);
  if (q.x >= q.y && q.x >= q.z) {
    g_in = vec3<f32>(sx, 0.0, 0.0);
  } else if (q.y >= q.z) {
    g_in = vec3<f32>(0.0, sy, 0.0);
  }
  let g = select(g_in, sgn * (qp / lp), lp > 1e-12);
  return Dual3(val, g);`;
  }
}

export class CapsuleShape extends Shape {
  constructor(r, halfLength) {
    super('capsule');
    this.r = Number(r);
    this.a = Number(halfLength);
    if (!(this.r > 0) || this.a < 0) throw new Error('Invalid capsule dimensions');
  }
  sdfPoint(x, y, z) {
    const zc = Math.max(-this.a, Math.min(this.a, z));
    return Math.hypot(x, y, z - zc) - this.r;
  }
  _computeBbox() {
    return [[-this.r, -this.r, -(this.r + this.a)], [this.r, this.r, this.r + this.a]];
  }
  _computeMinFeature() {
    return 2.0 * this.r;
  }
  canonicalKey() {
    return `capsule(${this.r},${this.a})`;
  }
  wgslVal() {
    return `  let zc = clamp(p_in.z, ${fmtF32(-this.a)}, ${fmtF32(this.a)});
  return length(vec3<f32>(p_in.x, p_in.y, p_in.z - zc)) - ${fmtF32(this.r)};`;
  }
  wgslD3() {
    return `  let zc = clamp(p_in.z, ${fmtF32(-this.a)}, ${fmtF32(this.a)});
  let p = vec3<f32>(p_in.x, p_in.y, p_in.z - zc);
  let l = length(p);
  let g = select(vec3<f32>(1.0, 0.0, 0.0), p / l, l > 1e-12);
  return Dual3(l - ${fmtF32(this.r)}, g);`;
  }
}

export class TorusShape extends Shape {
  constructor(R, r) {
    super('torus');
    this.R = Number(R);
    this.r = Number(r);
    if (!(this.R > 0) || !(this.r > 0)) throw new Error('Invalid torus radii');
  }
  sdfPoint(x, y, z) {
    const q0 = Math.hypot(x, y) - this.R;
    return Math.hypot(q0, z) - this.r;
  }
  _computeBbox() {
    const xy = this.R + this.r;
    return [[-xy, -xy, -this.r], [xy, xy, this.r]];
  }
  _computeMinFeature() {
    return 2.0 * this.r;
  }
  canonicalKey() {
    return `torus(${this.R},${this.r})`;
  }
  wgslVal() {
    return `  let q0 = sdp_hypot(p_in.x, p_in.y) - ${fmtF32(this.R)};
  return sdp_hypot(q0, p_in.z) - ${fmtF32(this.r)};`;
  }
  wgslD3() {
    return `  let rho = sdp_hypot(p_in.x, p_in.y);
  let q0 = rho - ${fmtF32(this.R)};
  let l = sdp_hypot(q0, p_in.z);
  let uxy = select(vec2<f32>(1.0, 0.0), p_in.xy / rho, rho > 1e-12);
  let g = select(vec3<f32>(uxy, 0.0), vec3<f32>(uxy * (q0 / l), p_in.z / l), l > 1e-12);
  return Dual3(l - ${fmtF32(this.r)}, g);`;
  }
}

export class TransformShape extends Shape {
  constructor(child, offset = null, quat = null, scale = 1.0, coordOffset = null) {
    super('transform', child);
    this.offset = offset ? offset.map(Number) : [0, 0, 0];
    this.quat = quat ? quat.map(Number) : [1, 0, 0, 0];
    this.R = quatToMat(this.quat);
    this.scale = Number(scale);
    if (!(this.scale > 0)) throw new Error('transform scale must be positive');
    this.coordOffset = (coordOffset ?? []).map((row) => ({
      k: row[0] | 0,
      d: [Number(row[1]), Number(row[2]), Number(row[3])],
    }));
    this.parametric = child.parametric || this.coordOffset.length > 0;
  }
  sdfPoint(x, y, z, s = null, t = 0.0) {
    let ox = this.offset[0], oy = this.offset[1], oz = this.offset[2];
    if (this.coordOffset.length > 0 && s) {
      for (const co of this.coordOffset) {
        if (co.k < s.length) {
          ox += s[co.k] * co.d[0];
          oy += s[co.k] * co.d[1];
          oz += s[co.k] * co.d[2];
        }
      }
    }
    const local = matTVec(this.R, [x - ox, y - oy, z - oz]);
    const invS = 1.0 / this.scale;
    return this.scale * this.child.sdfPoint(local[0] * invS, local[1] * invS, local[2] * invS, s, t);
  }
  _computeBbox() {
    const [lo, hi] = this.child.bbox();
    const minW = [Infinity, Infinity, Infinity];
    const maxW = [-Infinity, -Infinity, -Infinity];
    for (const cx of [lo[0], hi[0]]) {
      for (const cy of [lo[1], hi[1]]) {
        for (const cz of [lo[2], hi[2]]) {
          const w = matVec(this.R, [cx * this.scale, cy * this.scale, cz * this.scale]);
          for (let d = 0; d < 3; d++) {
            const v = w[d] + this.offset[d];
            if (v < minW[d]) minW[d] = v;
            if (v > maxW[d]) maxW[d] = v;
          }
        }
      }
    }
    const pad = [0, 0, 0];
    for (const co of this.coordOffset) {
      for (let d = 0; d < 3; d++) pad[d] += Math.abs(co.d[d]);
    }
    return [minW.map((v, d) => v - pad[d]), maxW.map((v, d) => v + pad[d])];
  }
  _computeMinFeature() {
    return this.scale * this.child.minFeatureThickness();
  }
  canonicalKey() {
    const coKey = this.coordOffset.map((c) => `${c.k}:${c.d.join(',')}`).join(';');
    return `xform(${this.offset.join(',')}|${this.R.join(',')}|${this.scale}|${coKey}|${this.child.canonicalKey()})`;
  }
  // offset (with the s-driven coordinate offsets), RT = R^T (and RM = R), and the child's point `loc`. RT takes parent
  // deltas to the child; RM takes child gradients back to the parent.
  _wgslLocal(withRM) {
    const R = this.R;
    const lines = [`  var off = ${v3(this.offset)};`];
    for (const co of this.coordOffset) {
      if (co.k >= 0 && co.k < 4) lines.push(`  off = off + s_in.${'xyzw'[co.k]} * ${v3(co.d)};`);
    }
    // WGSL matrices take columns: the columns of R^T are the rows of R
    lines.push(`  let RT = ${mat3([R.slice(0, 3), R.slice(3, 6), R.slice(6, 9)])};`);
    if (withRM) lines.push(`  let RM = ${mat3([0, 1, 2].map((j) => [R[j], R[3 + j], R[6 + j]]))};`);
    lines.push(`  let loc = (RT * (p_in - off)) * ${fmtF32(1.0 / this.scale)};`);
    return lines.join('\n');
  }
  wgslVal(nid, c) {
    return `${this._wgslLocal(false)}\n  return ${fmtF32(this.scale)} * sdf_val_${c[0]}(loc, s_in, t_in);`;
  }
  wgslLb(nid, c) {
    const local = this._wgslLocal(false);
    const scale = fmtF32(this.scale);
    return `${local}\n  return ${scale} * sdf_lb_${c[0]}(loc, s_in, t_in, f_cut_in * ${fmtF32(1.0 / this.scale)});`;
  }
  wgslD3(nid, c) {
    return `${this._wgslLocal(true)}
  let cd = sdf_d3_${c[0]}(loc, s_in, t_in);
  return Dual3(${fmtF32(this.scale)} * cd.v, RM * cd.g);`;
  }
}

// res = combine(res, x, shape) in the val and d3 folds of each n-ary boolean
const BOOLEAN_FOLDS = {
  union: [(x) => `min(res, ${x})`, (x) => `d3_min(res, ${x})`],
  smooth_union: [
    (x, sh) => `sdp_smin(res, ${x}, ${fmtF32(sh.k)})`,
    (x, sh) => `d3_smin(res, ${x}, d3_const(${fmtF32(sh.k)}))`,
  ],
  intersect: [(x) => `max(res, ${x})`, (x) => `d3_max(res, ${x})`],
};

export class BooleanShape extends Shape {
  constructor(kind, children, round = 0.0, k = 0.0) {
    super(kind);
    this.kind = kind;
    this.children = children;
    this.rr = Number(round);
    this.k = Number(k);
    this.parametric = children.some((c) => c.parametric);
    this.lipschitz = Math.max(...children.map((c) => c.lipschitz));
  }
  // One loop per kind (separate call sites): this is the hot path of load-time quadrature and bbox tightening.
  sdfPoint(x, y, z, s = null, t = 0.0) {
    if (this.kind === 'union') {
      let res = Infinity;
      for (const c of this.children) {
        const v = c.sdfPoint(x, y, z, s, t);
        if (v < res) res = v;
      }
      return res - this.rr;
    }
    if (this.kind === 'smooth_union') {
      let res = this.children[0].sdfPoint(x, y, z, s, t);
      for (let i = 1; i < this.children.length; i++) {
        res = smin(res, this.children[i].sdfPoint(x, y, z, s, t), this.k);
      }
      return res - this.rr;
    }
    if (this.kind === 'intersect') {
      let res = -Infinity;
      for (const c of this.children) {
        const v = c.sdfPoint(x, y, z, s, t);
        if (v > res) res = v;
      }
      return res - this.rr;
    }
    const a = this.children[0].sdfPoint(x, y, z, s, t);
    const b = this.children[1].sdfPoint(x, y, z, s, t);
    return Math.max(a, -b) - this.rr;
  }
  _computeBbox() {
    if (this.kind === 'difference') return padBox(this.children[0].bbox(), this.rr);
    const isect = this.kind === 'intersect';
    const lo = Array(3).fill(isect ? -Infinity : Infinity);
    const hi = Array(3).fill(isect ? Infinity : -Infinity);
    for (const c of this.children) {
      const [clo, chi] = c.bbox();
      for (let d = 0; d < 3; d++) {
        if (isect ? clo[d] > lo[d] : clo[d] < lo[d]) lo[d] = clo[d];
        if (isect ? chi[d] < hi[d] : chi[d] > hi[d]) hi[d] = chi[d];
      }
    }
    return padBox([lo, hi], isect ? this.rr : this.rr + this.k);
  }
  _computeCullBbox() {
    if (!this.parametric && (this.kind === 'intersect' || this.kind === 'difference')) {
      return this._tightenLipschitzBbox();
    }
    return this.bbox();
  }
  _computeMinFeature() {
    if (this.kind === 'union' || this.kind === 'smooth_union') {
      return Math.min(...this.children.map((c) => c.minFeatureThickness())) + 2 * this.rr;
    }
    const kids = this.kind === 'difference' ? this.children.slice(0, 1) : this.children;
    return Math.min(...kids.map((c) => c.minFeatureThickness() + 2 * this.rr), this.minExtent());
  }
  canonicalKey() {
    return `${this.kind}(${this.rr},${this.k}|${this.children.map((c) => c.canonicalKey()).join(',')})`;
  }
  // var res = first child; res = combine(res, next child)...
  _wgslFold(calls, combine) {
    return [`  var res = ${calls[0]};`, ...calls.slice(1).map((x) => `  res = ${combine(x, this)};`)].join('\n');
  }
  wgslVal(nid, c) {
    const val = (id) => `sdf_val_${id}(p_in, s_in, t_in)`;
    if (this.kind === 'difference') return `  return max(${val(c[0])}, -${val(c[1])}) - ${fmtF32(this.rr)};`;
    return `${this._wgslFold(c.map(val), BOOLEAN_FOLDS[this.kind][0])}\n  return res - ${fmtF32(this.rr)};`;
  }
  wgslLb(nid, c) {
    if (this.kind !== 'intersect' && this.kind !== 'difference') return super.wgslLb(nid);
    const rr = fmtF32(this.rr);
    const lb = (id) => `sdf_lb_${id}(p_in, s_in, t_in, f_cut_in + ${rr})`;
    if (this.kind === 'difference') {
      return `  let b0 = ${lb(c[0])};
  if (b0 - ${rr} >= f_cut_in) { return b0 - ${rr}; }
  return max(b0, -sdf_val_${c[1]}(p_in, s_in, t_in)) - ${rr};`;
    }
    const lines = [`  var res = ${lb(c[0])};`];
    for (const id of c.slice(1)) {
      lines.push(`  if (res - ${rr} >= f_cut_in) { return res - ${rr}; }`, `  res = max(res, ${lb(id)});`);
    }
    lines.push(`  return res - ${rr};`);
    return lines.join('\n');
  }
  wgslD3(nid, c) {
    const d3 = (id) => `sdf_d3_${id}(p_in, s_in, t_in)`;
    const body = this.kind === 'difference'
      ? `  let a = ${d3(c[0])};\n  let b = ${d3(c[1])};\n  let res = d3_max(a, d3_neg(b));`
      : this._wgslFold(c.map(d3), BOOLEAN_FOLDS[this.kind][1]);
    return `${body}\n  return Dual3(res.v - ${fmtF32(this.rr)}, res.g);`;
  }
}

export class ShellShape extends Shape {
  constructor(child, thickness, round = 0.0) {
    super('shell', child);
    this.w = Number(thickness);
    this.rr = Number(round);
    if (!(this.w > 0)) throw new Error('shell thickness must be positive');
  }
  sdfPoint(x, y, z, s = null, t = 0.0) {
    return Math.abs(this.child.sdfPoint(x, y, z, s, t)) - this.w - this.rr;
  }
  _computeBbox() {
    return padBox(this.child.bbox(), this.w + this.rr);
  }
  _computeCullBbox() {
    return padBox(this.child.cullBbox(), this.w + this.rr);
  }
  _computeMinFeature() {
    return 2.0 * (this.w + this.rr);
  }
  canonicalKey() {
    return `shell(${this.w},${this.rr}|${this.child.canonicalKey()})`;
  }
  wgslVal(nid, c) {
    return `  return abs(sdf_val_${c[0]}(p_in, s_in, t_in)) - ${fmtF32(this.w + this.rr)};`;
  }
  wgslD3(nid, c) {
    return `  let cd = sdf_d3_${c[0]}(p_in, s_in, t_in);
  let res = d3_abs(cd);
  return Dual3(res.v - ${fmtF32(this.w + this.rr)}, res.g);`;
  }
}

export class ExtrudeShape extends Shape {
  constructor(child, halfHeight, round = 0.0) {
    super('extrude', child);
    this.h = Number(halfHeight);
    this.rr = Number(round);
  }
  sdfPoint(x, y, z, s = null, t = 0.0) {
    const d2 = this.child.sdfPoint(x, y, 0.0, s, t);
    const dz = Math.abs(z) - this.h;
    return Math.hypot(Math.max(d2, 0.0), Math.max(dz, 0.0)) + Math.min(Math.max(d2, dz), 0.0) - this.rr;
  }
  _computeBbox() {
    const [lo, hi] = this.child.bbox();
    const rr = this.rr;
    return [[lo[0] - rr, lo[1] - rr, -this.h - rr], [hi[0] + rr, hi[1] + rr, this.h + rr]];
  }
  _computeMinFeature() {
    return Math.min(2.0 * (this.h + this.rr), this.child.minFeatureThickness() + 2.0 * this.rr);
  }
  canonicalKey() {
    return `extrude(${this.h},${this.rr}|${this.child.canonicalKey()})`;
  }
  wgslVal(nid, c) {
    return `  let d2 = sdf_val_${c[0]}(vec3<f32>(p_in.x, p_in.y, 0.0), s_in, t_in);
  let dz = abs(p_in.z) - ${fmtF32(this.h)};
  return sdp_hypot(max(d2, 0.0), max(dz, 0.0)) + min(max(d2, dz), 0.0) - ${fmtF32(this.rr)};`;
  }
  wgslLb(nid, c) {
    const rr = fmtF32(this.rr);
    return `  let dz = abs(p_in.z) - ${fmtF32(this.h)};
  if (dz - ${rr} >= f_cut_in) { return dz - ${rr}; }
  let d2 = sdf_lb_${c[0]}(vec3<f32>(p_in.x, p_in.y, 0.0), s_in, t_in, f_cut_in + ${rr});
  return sdp_hypot(max(d2, 0.0), max(dz, 0.0)) + min(max(d2, dz), 0.0) - ${rr};`;
  }
  wgslD3(nid, c) {
    return `  let cd = sdf_d3_${c[0]}(vec3<f32>(p_in.x, p_in.y, 0.0), s_in, t_in);
  let d2 = cd.v;
  let g2 = cd.g.xy;
  let sz = select(-1.0, 1.0, p_in.z >= 0.0);
  let dz = abs(p_in.z) - ${fmtF32(this.h)};
  let val = sdp_hypot(max(d2, 0.0), max(dz, 0.0)) + min(max(d2, dz), 0.0) - ${fmtF32(this.rr)};
  var g = vec3<f32>(0.0, 0.0, sz);
  if (d2 > 0.0 && dz > 0.0) {
    let r = max(sdp_hypot(d2, dz), 1e-12);
    g = vec3<f32>(g2 * (d2 / r), sz * (dz / r));
  } else if (d2 >= dz) {
    g = vec3<f32>(g2, 0.0);
  }
  return Dual3(val, g);`;
  }
}

export class RevolveShape extends Shape {
  constructor(child, R, round = 0.0) {
    super('revolve', child);
    this.R = Number(R);
    this.rr = Number(round);
  }
  sdfPoint(x, y, z, s = null, t = 0.0) {
    return this.child.sdfPoint(Math.hypot(x, y) - this.R, z, 0.0, s, t) - this.rr;
  }
  _computeBbox() {
    const [lo, hi] = this.child.bbox();
    const rmax = this.R + Math.max(Math.abs(lo[0]), Math.abs(hi[0])) + this.rr;
    return [[-rmax, -rmax, lo[1] - this.rr], [rmax, rmax, hi[1] + this.rr]];
  }
  _computeMinFeature() {
    return this.child.minFeatureThickness() + 2.0 * this.rr;
  }
  canonicalKey() {
    return `revolve(${this.R},${this.rr}|${this.child.canonicalKey()})`;
  }
  wgslVal(nid, c) {
    return `  let q = vec3<f32>(sdp_hypot(p_in.x, p_in.y) - ${fmtF32(this.R)}, p_in.z, 0.0);
  return sdf_val_${c[0]}(q, s_in, t_in) - ${fmtF32(this.rr)};`;
  }
  wgslD3(nid, c) {
    return `  let rho = sdp_hypot(p_in.x, p_in.y);
  let cd = sdf_d3_${c[0]}(vec3<f32>(rho - ${fmtF32(this.R)}, p_in.z, 0.0), s_in, t_in);
  let uxy = select(vec2<f32>(1.0, 0.0), p_in.xy / rho, rho > 1e-12);
  return Dual3(cd.v - ${fmtF32(this.rr)}, vec3<f32>(uxy * cd.g.x, cd.g.y));`;
  }
}

export class PolarRepeatShape extends Shape {
  constructor(count, child) {
    super('polar_repeat', child);
    this.count = count | 0;
    if (this.count < 1) throw new Error('polar_repeat count must be >= 1');
    this.pitch = (2.0 * Math.PI) / this.count;
  }
  sdfPoint(x, y, z, s = null, t = 0.0) {
    const ang = Math.atan2(y, x);
    const sector = roundEven(ang / this.pitch) * this.pitch;
    const cs = Math.cos(sector);
    const sn = Math.sin(sector);
    const u = x * cs + y * sn;
    const v = -x * sn + y * cs;
    return this.child.sdfPoint(u, v, z, s, t);
  }
  _computeBbox() {
    const [lo, hi] = this.child.bbox();
    const rmax = Math.hypot(Math.max(Math.abs(lo[0]), Math.abs(hi[0])), Math.max(Math.abs(lo[1]), Math.abs(hi[1])));
    return [[-rmax, -rmax, lo[2]], [rmax, rmax, hi[2]]];
  }
  _computeMinFeature() {
    return this.child.minFeatureThickness();
  }
  canonicalKey() {
    return `polar(${this.count}|${this.child.canonicalKey()})`;
  }
  // the point rotated back into sector 0: (u, v, p_in.z)
  _wgslSector() {
    const pitch = fmtF32(this.pitch);
    return `  let ang = atan2(p_in.y, p_in.x);
  let sector = round(ang / ${pitch}) * ${pitch};
  let cs = cos(sector);
  let sn = sin(sector);
  let u = p_in.x * cs + p_in.y * sn;
  let v = -p_in.x * sn + p_in.y * cs;`;
  }
  wgslVal(nid, c) {
    return `${this._wgslSector()}\n  return sdf_val_${c[0]}(vec3<f32>(u, v, p_in.z), s_in, t_in);`;
  }
  wgslD3(nid, c) {
    return `${this._wgslSector()}
  let cd = sdf_d3_${c[0]}(vec3<f32>(u, v, p_in.z), s_in, t_in);
  let gx = cd.g.x * cs - cd.g.y * sn;
  let gy = cd.g.x * sn + cd.g.y * cs;
  return Dual3(cd.v, vec3<f32>(gx, gy, cd.g.z));`;
  }
}

export class ExprShape extends Shape {
  constructor(expr, bounds, lipschitz = 1.0, vars = null) {
    super('expr');
    this.b = bounds.map(Number);
    if (this.b.length !== 3 || Math.min(this.b[0], this.b[1], this.b[2]) <= 0) {
      throw new Error(`Invalid expr bounds ${bounds}`);
    }
    this.compiled = new CompiledExpr(expr, vars, this.b);
    this.lipschitz = Number(lipschitz);
    if (!(this.lipschitz > 0)) throw new Error('lipschitz bound must be positive');
    this.parametric = this.compiled.parametric;
  }
  sdfPoint(x, y, z, s = null, t = 0.0) {
    return this.compiled.evalPoint(x, y, z, s, t);
  }
  sdfBatch(X, N, s = null, t = 0.0, out = null) {
    return this.compiled.evalBatch(X, N, s, t, out);
  }
  _computeBbox() {
    return [[-this.b[0], -this.b[1], -this.b[2]], [this.b[0], this.b[1], this.b[2]]];
  }
  _computeCullBbox() {
    return this._tightenLipschitzBbox();
  }
  // twice the largest inradius -f / L over a 20^3 grid of cell centres
  _computeMinFeature() {
    const ext = this.minExtent();
    if (this.parametric) return ext;
    const n = 20;
    const invLip = 1.0 / Math.max(this.lipschitz, 1e-6);
    const fCenter = this.sdfPoint(0.0, 0.0, 0.0, null, 0.0);
    let maxInradius = fCenter < 0.0 ? -fCenter * invLip : 0.0;
    const [bx, by, bz] = this.b;
    for (let ix = 0; ix < n; ix++) {
      const x = -bx + ((ix + 0.5) / n) * (2.0 * bx);
      for (let iy = 0; iy < n; iy++) {
        const y = -by + ((iy + 0.5) / n) * (2.0 * by);
        for (let iz = 0; iz < n; iz++) {
          const z = -bz + ((iz + 0.5) / n) * (2.0 * bz);
          const f = this.sdfPoint(x, y, z, null, 0.0);
          if (f < 0.0 && -f * invLip > maxInradius) maxInradius = -f * invLip;
        }
      }
    }
    if (maxInradius > 0.0) {
      return Math.min(ext, Math.max(2.0 * maxInradius, 0.05 * ext));
    }
    return ext;
  }
  canonicalKey() {
    const vKey = Object.entries(this.compiled.extraVars)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, v]) => `${k}=${v}`)
      .join(',');
    return `expr(${this.b.join(',')}|${this.lipschitz}|${vKey}|${this.compiled.source})`;
  }
  wgslVal(nid) {
    return wgslReturn(this.compiled.emitWgslScalar(`n${nid}`));
  }
  wgslLb(nid) {
    return wgslReturn(this.compiled.emitWgslScalarLb(`nlb${nid}`));
  }
  wgslD3(nid) {
    return wgslReturn(this.compiled.emitWgslDual3(`n${nid}`));
  }
}

// Sampled signed distance grid (mesh_sdf.js bakes one from a triangle mesh). Values are trilinear inside the sample
// box; outside it the value is the clamped sample plus the distance to the box, which keeps the field continuous with
// an outward gradient. The lower bound used for culling outside the box is that distance plus the smallest boundary
// sample, which no surface point can beat.
//
// Lipschitz: the trilinear interpolant of exact distance samples reaches |grad| = sqrt(3) in single cells next to
// sharp edges and corners (mesh_sdf.js measureLipschitz). Declaring that bound would make the narrowphase clamp every
// gradient length to [0.72 L, L] and under-report penetration depth by a fifth; the shape declares 1 (the raw-gradient
// path, as for the exact primitives) unless the spec gives `lipschitz`, and keeps the measured value in
// `measuredLipschitz`.
export class GridShape extends Shape {
  constructor(spec) {
    super('grid');
    if (!spec.values) {
      const file = spec.file ? `'${spec.file}' ` : '';
      throw new Error(`grid shape ${file}has no samples: load it with resolveShapeAssets() first`);
    }
    this.name = String(spec.name ?? 'grid');
    this.dims = spec.dims.map((v) => Math.round(Number(v)));
    this.lo = spec.lo.map(Number);
    this.cell = Number(spec.cell);
    this.values = spec.values instanceof Float32Array ? spec.values : Float32Array.from(spec.values);
    const count = this.dims[0] * this.dims[1] * this.dims[2];
    if (this.dims.some((d) => d < 2) || this.values.length !== count || !(this.cell > 0)) {
      throw new Error(`grid shape '${this.name}': dims ${this.dims} do not match ${this.values.length} samples`);
    }
    this.hi = [0, 1, 2].map((k) => this.lo[k] + (this.dims[k] - 1) * this.cell);
    this.lipschitz = Number(spec.lipschitz ?? 1.0);
    this.measuredLipschitz = spec.lipschitz_measured ?? null;
    this.boundaryMin = gridBoundaryMin(this);
    // content hash for deduplication (canonicalKey is called per body, so it must not walk the samples)
    let hsh = 2166136261 >>> 0;
    const u32 = new Uint32Array(this.values.buffer, this.values.byteOffset, this.values.length);
    for (let i = 0; i < u32.length; i++) hsh = Math.imul(hsh ^ u32[i], 16777619) >>> 0;
    const dimsKey = `${this.dims.join(',')}|${this.lo.join(',')}|${this.cell}`;
    this._key = `grid(${this.name}|${dimsKey}|${this.lipschitz}|${hsh.toString(16)})`;
  }
  sdfPoint(x, y, z) {
    const { v, out } = gridEvalClamped(this, x, y, z);
    return v + out;
  }
  _computeBbox() {
    // box of the samples within one cell of the surface, grown by a cell
    const [nx, ny, nz] = this.dims;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          if (this.values[x + nx * (y + ny * z)] <= this.cell) {
            const p = [x, y, z];
            for (let k = 0; k < 3; k++) {
              const c = this.lo[k] + p[k] * this.cell;
              lo[k] = Math.min(lo[k], c - this.cell);
              hi[k] = Math.max(hi[k], c + this.cell);
            }
          }
        }
      }
    }
    if (!(lo[0] <= hi[0])) return [this.lo.slice(), this.hi.slice()];
    return [lo.map((v, k) => Math.max(v, this.lo[k])), hi.map((v, k) => Math.min(v, this.hi[k]))];
  }
  _computeMinFeature() {
    // twice the deepest interior sample: the thickest inscribed ball
    let deepest = 0;
    for (let i = 0; i < this.values.length; i++) deepest = Math.max(deepest, -this.values[i]);
    const ext = this.minExtent();
    return deepest > 0 ? Math.min(ext, Math.max(2 * deepest, 2 * this.cell)) : ext;
  }
  canonicalKey() {
    return this._key;
  }
  // atlas offset, dims, sample box and 1 / cell, as the sdp_grid_* functions take them
  _wgslArgs() {
    const dims = `vec3<u32>(${this.dims.map((d) => `${d}u`).join(', ')})`;
    return `${this._gridOff}u, ${dims}, ${v3(this.lo)}, ${v3(this.hi)}, ${fmtF32(1 / this.cell)}`;
  }
  wgslVal() {
    return `  return sdp_grid_val(p_in, ${this._wgslArgs()});`;
  }
  wgslLb() {
    return `  void_unused_lb(f_cut_in);\n  return sdp_grid_lb(p_in, ${this._wgslArgs()}, ${fmtF32(this.boundaryMin)});`;
  }
  wgslD3() {
    return `  return sdp_grid_d3(p_in, ${this._wgslArgs()});`;
  }
}

const transformOf = (s, child) =>
  new TransformShape(child, s.offset ?? null, s.quat ?? null, s.scale ?? 1.0, s.coord_offset ?? null);

// union / smooth_union / intersect children may be { shape, offset?, quat?, scale?, coord_offset? }
function booleanOf(spec, sub) {
  const children = spec.children.map((c) => {
    if (!(c && typeof c === 'object' && 'shape' in c)) return sub(c);
    const moved = 'offset' in c || 'quat' in c || 'scale' in c || 'coord_offset' in c;
    return moved ? transformOf(c, sub(c.shape)) : sub(c.shape);
  });
  return new BooleanShape(spec.type, children, spec.round ?? 0.0, spec.k ?? 0.0);
}

const SHAPE_MAKERS = {
  sphere: (s) => new SphereShape(s.r),
  box: (s) => new BoxShape(s.half, s.round ?? 0.0),
  capsule: (s) => new CapsuleShape(s.r, s.half_length),
  torus: (s) => new TorusShape(s.R, s.r),
  transform: (s, sub) => transformOf(s, sub(s.child)),
  union: booleanOf,
  smooth_union: booleanOf,
  intersect: booleanOf,
  difference: (s, sub) => {
    const [baseS, subS] = s.children ? s.children : [s.base, s.subtract];
    return new BooleanShape('difference', [sub(baseS), sub(subS)], s.round ?? 0.0, 0.0);
  },
  shell: (s, sub) => new ShellShape(sub(s.child), s.thickness, s.round ?? 0.0),
  extrude: (s, sub) => new ExtrudeShape(sub(s.child), s.half_height, s.round ?? 0.0),
  revolve: (s, sub) => new RevolveShape(sub(s.child), s.R, s.round ?? 0.0),
  polar_repeat: (s, sub) => new PolarRepeatShape(s.count, sub(s.child)),
  expr: (s) => new ExprShape(s.expr, s.bounds, s.lipschitz ?? 1.0, s.vars ?? null),
  grid: (s) => new GridShape(s),
};

export function makeShape(spec, lib = {}, builtLib = null) {
  if (typeof spec === 'string') {
    if (builtLib && builtLib.has(spec)) return builtLib.get(spec);
    if (!Object.hasOwn(lib, spec)) throw new Error(`Unknown library shape '${spec}'`);
    const sh = makeShape(lib[spec], lib, builtLib);
    if (builtLib) builtLib.set(spec, sh);
    return sh;
  }
  if (!Object.hasOwn(SHAPE_MAKERS, spec.type)) throw new Error(`Unknown shape type '${spec.type}'`);
  return SHAPE_MAKERS[spec.type](spec, (c) => makeShape(c, lib, builtLib));
}

const dispatchWgsl = (name, args, ret, cases, dflt) => `fn ${name}(shape_id: u32, ${args}) -> ${ret} {
  switch (shape_id) {
${cases.join('\n')}
    default: { return ${dflt}; }
  }
}`;

/**
 * Deduplicates Shape DAGs and compiles them into inlineable WGSL functions:
 * - eval_shape(shape_id: u32, X: vec3<f32>, s: vec4<f32>, t: f32) -> f32
 * - eval_shape_lb(shape_id: u32, X: vec3<f32>, s: vec4<f32>, t: f32, f_cut: f32) -> f32 (Lipschitz lower bound)
 * - eval_shape_grad(shape_id: u32, X: vec3<f32>, s: vec4<f32>, t: f32) -> vec4<f32> (x=val, yzw=grad_X)
 */
export class ShapeRegistry {
  constructor() {
    this.keyToId = new Map();
    this.shapes = [];
  }

  register(shape) {
    const key = shape.canonicalKey();
    if (this.keyToId.has(key)) return this.keyToId.get(key);
    const id = this.shapes.length;
    this.keyToId.set(key, id);
    this.shapes.push(shape);
    return id;
  }

  emitWgsl() {
    // Deduplicate all internal DAG subnodes so shared subshapes compile once
    const nodeMap = new Map();
    const orderedNodes = [];
    const visit = (node) => {
      const k = node.canonicalKey();
      if (nodeMap.has(k)) return nodeMap.get(k);
      for (const c of node.children ?? (node.child ? [node.child] : [])) visit(c);
      const nid = orderedNodes.length;
      nodeMap.set(k, nid);
      orderedNodes.push(node);
      return nid;
    };

    const rootNodeIds = this.shapes.map((sh) => visit(sh));
    const fnLines = [WGSL_DUAL3_HELPERS];

    // Sampled grids share one storage buffer (binding GRID_BINDING of group 0 in every module that evaluates shapes).
    const grids = orderedNodes.filter((n) => n.type === 'grid');
    this.gridAtlas = null;
    if (grids.length) {
      let total = 0;
      for (const g of grids) {
        g._gridOff = total;
        total += g.values.length;
      }
      this.gridAtlas = new Float32Array(total);
      for (const g of grids) this.gridAtlas.set(g.values, g._gridOff);
      fnLines.push(WGSL_GRID_HELPERS);
    }

    const params = 'p_in: vec3<f32>, s_in: vec4<f32>, t_in: f32';
    orderedNodes.forEach((node, nid) => {
      const c = (node.children ?? (node.child ? [node.child] : [])).map((ch) => nodeMap.get(ch.canonicalKey()));
      fnLines.push(
        `fn sdf_val_${nid}(${params}) -> f32 {\n${node.wgslVal(nid, c)}\n}\n`,
        `fn sdf_lb_${nid}(${params}, f_cut_in: f32) -> f32 {\n${node.wgslLb(nid, c)}\n}\n`,
        `fn sdf_d3_${nid}(${params}) -> Dual3 {\n${node.wgslD3(nid, c)}\n}\n`,
      );
    });

    // Dispatchers by shape_id
    const evalCases = [];
    const evalLbCases = [];
    const gradCases = [];
    rootNodeIds.forEach((nid, sid) => {
      evalCases.push(`    case ${sid}u: { return sdf_val_${nid}(X, s, t); }`);
      evalLbCases.push(`    case ${sid}u: { return sdf_lb_${nid}(X, s, t, f_cut); }`);
      gradCases.push(`    case ${sid}u: { let d = sdf_d3_${nid}(X, s, t); return vec4<f32>(d.v, d.g); }`);
    });

    const shapeArgs = 'X: vec3<f32>, s: vec4<f32>, t: f32';
    fnLines.push(`\n${[
      dispatchWgsl('eval_shape', shapeArgs, 'f32', evalCases, '1e6'),
      dispatchWgsl('eval_shape_lb', `${shapeArgs}, f_cut: f32`, 'f32', evalLbCases, '1e6'),
      dispatchWgsl('eval_shape_grad', shapeArgs, 'vec4<f32>', gradCases, 'vec4<f32>(1e6, 0.0, 0.0, 1.0)'),
    ].join('\n\n')}\n`);
    return fnLines.join('\n');
  }
}

export const GRID_BINDING = 15;

// Trilinear sampling of a grid in the shared atlas; same arithmetic as mesh_sdf.js gridEvalClamped.
const WGSL_GRID_HELPERS = /* wgsl */ `
@group(0) @binding(${GRID_BINDING}) var<storage, read> sdf_grids: array<f32>;

fn sdp_grid_val(p: vec3<f32>, off: u32, n: vec3<u32>, lo: vec3<f32>, hi: vec3<f32>, inv_h: f32) -> f32 {
  let c = clamp(p, lo, hi);
  let u = (c - lo) * inv_h;
  let i0 = min(vec3<u32>(floor(u)), n - vec3<u32>(2u));
  let f = u - vec3<f32>(i0);
  let sy = n.x;
  let sz = n.x * n.y;
  let b = off + i0.x + sy * i0.y + sz * i0.z;
  let c00 = mix(sdf_grids[b], sdf_grids[b + 1u], f.x);
  let c10 = mix(sdf_grids[b + sy], sdf_grids[b + sy + 1u], f.x);
  let c01 = mix(sdf_grids[b + sz], sdf_grids[b + sz + 1u], f.x);
  let c11 = mix(sdf_grids[b + sz + sy], sdf_grids[b + sz + sy + 1u], f.x);
  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z) + length(p - c);
}

// Outside the sample box no surface point is closer than the box distance plus the smallest boundary sample.
fn sdp_grid_lb(p: vec3<f32>, off: u32, n: vec3<u32>, lo: vec3<f32>, hi: vec3<f32>, inv_h: f32, \
boundary_min: f32) -> f32 {
  let o = length(p - clamp(p, lo, hi));
  if (o > 0.0) { return o + boundary_min; }
  return sdp_grid_val(p, off, n, lo, hi, inv_h);
}

fn sdp_grid_d3(p: vec3<f32>, off: u32, n: vec3<u32>, lo: vec3<f32>, hi: vec3<f32>, inv_h: f32) -> Dual3 {
  let c = clamp(p, lo, hi);
  let u = (c - lo) * inv_h;
  let i0 = min(vec3<u32>(floor(u)), n - vec3<u32>(2u));
  let f = u - vec3<f32>(i0);
  let sy = n.x;
  let sz = n.x * n.y;
  let b = off + i0.x + sy * i0.y + sz * i0.z;
  let v000 = sdf_grids[b];
  let v100 = sdf_grids[b + 1u];
  let v010 = sdf_grids[b + sy];
  let v110 = sdf_grids[b + sy + 1u];
  let v001 = sdf_grids[b + sz];
  let v101 = sdf_grids[b + sz + 1u];
  let v011 = sdf_grids[b + sz + sy];
  let v111 = sdf_grids[b + sz + sy + 1u];
  let v = mix(mix(mix(v000, v100, f.x), mix(v010, v110, f.x), f.y), \
mix(mix(v001, v101, f.x), mix(v011, v111, f.x), f.y), f.z);
  let dx = mix(mix(v100 - v000, v110 - v010, f.y), mix(v101 - v001, v111 - v011, f.y), f.z);
  let dy = mix(mix(v010 - v000, v110 - v100, f.x), mix(v011 - v001, v111 - v101, f.x), f.z);
  let dz = mix(mix(v001 - v000, v101 - v100, f.x), mix(v011 - v010, v111 - v110, f.x), f.y);
  // clamped axes do not move the sample point; the distance to the box adds its own gradient
  var g = select(vec3<f32>(0.0), vec3<f32>(dx, dy, dz) * inv_h, (p >= lo) & (p <= hi));
  let d = p - c;
  let o = length(d);
  if (o > 0.0) { g = g + d / o; }
  return Dual3(v + o, g);
}
`;
