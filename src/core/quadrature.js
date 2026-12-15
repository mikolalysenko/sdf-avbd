// Reference SDF volume quadrature (matching verify.py shape_reference_moments bit-for-bit),
// exact deformable basis moments for GPU mass/momentum matrices, and Neo-Hookean cubature.

const _MOMENT_CACHE = new Map();

/**
 * Boundary-subdivided Gauss/subcell quadrature over reference solid {f_0(X, 0, 0) < 0}.
 * Matches verify.py shape_reference_moments(shape, n) identically.
 */
export function shapeReferenceMoments(shape, n = 24) {
  const key = `${shape.canonicalKey()}@${n}`;
  if (_MOMENT_CACHE.has(key)) return _MOMENT_CACHE.get(key);

  const [lo, hi] = shape.bbox();
  const [hx, hy, hz] = [0, 1, 2].map((k) => (hi[k] - lo[k]) / n);
  const cellVol = hx * hy * hz;
  const halfDiag = 0.5 * Math.hypot(hx, hy, hz) * shape.lipschitz;

  const n3 = n * n * n;
  const cen = new Float64Array(3 * n3);
  let p = 0;
  for (let i = 0; i < n; i++) {
    const cx = lo[0] + (i + 0.5) * hx;
    for (let j = 0; j < n; j++) {
      const cy = lo[1] + (j + 0.5) * hy;
      for (let k = 0; k < n; k++) {
        cen[p++] = cx;
        cen[p++] = cy;
        cen[p++] = lo[2] + (k + 0.5) * hz;
      }
    }
  }

  const dCen = shape.sdfBatch(cen, n3);
  const insideIdx = [];
  const boundIdx = [];
  for (let idx = 0; idx < n3; idx++) {
    const d = dCen[idx];
    if (d <= -halfDiag) insideIdx.push(idx);
    else if (Math.abs(d) < halfDiag) boundIdx.push(idx);
  }

  // Cell-centre offsets: 2x2x2 Gauss points for inside cells, 4x4x4 subcell centres for boundary cells
  const grid3 = (u) => u.flatMap((a) => u.flatMap((b) => u.map((c) => [a * hx, b * hy, c * hz])));
  const g = 0.5 / Math.sqrt(3.0);
  const gOff = grid3([-g, g]);
  const subOff = grid3([0, 1, 2, 3].map((a) => (a + 0.5) / 4 - 0.5));

  const candCount = boundIdx.length * 64;
  const candPts = new Float64Array(3 * candCount);
  let q = 0;
  for (const c of boundIdx) {
    for (const o of subOff) {
      candPts[q++] = cen[3 * c] + o[0];
      candPts[q++] = cen[3 * c + 1] + o[1];
      candPts[q++] = cen[3 * c + 2] + o[2];
    }
  }
  const dBd = candCount > 0 ? shape.sdfBatch(candPts, candCount) : [];
  const keptBd = [];
  for (let i = 0; i < candCount; i++) if (dBd[i] < 0.0) keptBd.push(i);

  const totalPts = insideIdx.length * 8 + keptBd.length;
  if (totalPts === 0 && n < 64) {
    return shapeReferenceMoments(shape, Math.min(64, n * 2));
  }

  const P = new Float64Array(3 * totalPts);
  const W = new Float64Array(totalPts);
  let dst = 0;
  const put = (x, y, z, w) => {
    P[3 * dst] = x;
    P[3 * dst + 1] = y;
    P[3 * dst + 2] = z;
    W[dst++] = w;
  };
  for (const c of insideIdx) {
    for (const o of gOff) put(cen[3 * c] + o[0], cen[3 * c + 1] + o[1], cen[3 * c + 2] + o[2], cellVol / 8.0);
  }
  for (const i of keptBd) put(candPts[3 * i], candPts[3 * i + 1], candPts[3 * i + 2], cellVol / 64.0);

  // Both sums run once per quadrature point: written out, since a per-point array and inner loops doubled
  // the time of this function.
  let vol = 0.0;
  let mx = 0.0, my = 0.0, mz = 0.0;
  for (let i = 0; i < totalPts; i++) {
    const w = W[i];
    vol += w;
    mx += P[3 * i] * w;
    my += P[3 * i + 1] * w;
    mz += P[3 * i + 2] * w;
  }
  const comRef = [mx / vol, my / vol, mz / vol];

  // S_ij = int (X - com)_i (X - com)_j dV_0
  const S = new Float64Array(9);
  for (let i = 0; i < totalPts; i++) {
    const w = W[i];
    const dx = P[3 * i] - comRef[0], dy = P[3 * i + 1] - comRef[1], dz = P[3 * i + 2] - comRef[2];
    S[0] += dx * dx * w; S[1] += dx * dy * w; S[2] += dx * dz * w;
    S[3] += dy * dx * w; S[4] += dy * dy * w; S[5] += dy * dz * w;
    S[6] += dz * dx * w; S[7] += dz * dy * w; S[8] += dz * dz * w;
  }
  const trS = S[0] + S[4] + S[8];
  const IUnit = [
    trS - S[0], -S[1], -S[2],
    -S[3], trS - S[4], -S[5],
    -S[6], -S[7], trS - S[8],
  ];

  const res = { P, W, count: totalPts, vol, comRef, IUnit };
  _MOMENT_CACHE.set(key, res);
  return res;
}

/**
 * Precompute exact unit-density spatial basis moments for a deformable (shape, materialMap) pair:
 * Basis vectors phi_0 = (X_x,0,0), phi_1 = (0,X_y,0), phi_2 = (0,0,X_z),
 * and phi_{3+j} = psi_{linIdx[j]}(X) for j = 0..|L|-1 (up to B <= 7 basis vectors).
 * Also builds compact Neo-Hookean cubature points (exact 1-point for pure exp_diag,
 * or spatially binned <= 126 points when linear modes are present).
 */
export function buildDeformableArchetype(shape, materialMap) {
  const quad = shapeReferenceMoments(shape, 28);
  const { P, W, count, vol } = quad;
  const lin = materialMap.linIdx;
  const B = 3 + lin.length; // <= 7

  const mu = new Float64Array(B * 3);
  const Q = new Float64Array(B * B * 9); // Q[(a*B + b)*9 + u*3 + v] = int phi_{a,u} phi_{b,v} dV0

  // Hot loop (one pass per quadrature point): kept written out; phi.fill, nested u/v loops and a forEach
  // closure here made scene loading 2-3x slower on deformable scenes.
  const phi = new Float64Array(B * 3);
  for (let i = 0; i < count; i++) {
    const w = W[i];
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
    phi[0] = x; phi[1] = 0; phi[2] = 0;
    phi[3] = 0; phi[4] = y; phi[5] = 0;
    phi[6] = 0; phi[7] = 0; phi[8] = z;
    for (let j = 0; j < lin.length; j++) {
      const { psi } = materialMap.psiAndDpsiPoint(lin[j], x, y, z);
      phi[9 + 3 * j] = psi[0];
      phi[10 + 3 * j] = psi[1];
      phi[11 + 3 * j] = psi[2];
    }
    for (let a = 0; a < B; a++) {
      const ax = phi[a * 3], ay = phi[a * 3 + 1], az = phi[a * 3 + 2];
      mu[a * 3] += ax * w;
      mu[a * 3 + 1] += ay * w;
      mu[a * 3 + 2] += az * w;
      for (let b = a; b < B; b++) {
        const bx = phi[b * 3], by = phi[b * 3 + 1], bz = phi[b * 3 + 2];
        const ab = (a * B + b) * 9;
        Q[ab] += ax * bx * w; Q[ab + 1] += ax * by * w; Q[ab + 2] += ax * bz * w;
        Q[ab + 3] += ay * bx * w; Q[ab + 4] += ay * by * w; Q[ab + 5] += ay * bz * w;
        Q[ab + 6] += az * bx * w; Q[ab + 7] += az * by * w; Q[ab + 8] += az * bz * w;
      }
    }
  }
  // Fill symmetric lower triangle b < a as transpose
  for (let a = 0; a < B; a++) {
    for (let b = 0; b < a; b++) {
      const src = (b * B + a) * 9;
      const dst = (a * B + b) * 9;
      for (let u = 0; u < 3; u++) {
        for (let v = 0; v < 3; v++) {
          Q[dst + u * 3 + v] = Q[src + v * 3 + u];
        }
      }
    }
  }

  // Neo-Hookean cubature points; acc = [sum x*w, sum y*w, sum z*w, sum w] over quadrature points i (by index: no
  // per-point arrays, since this loop runs over every quadrature point)
  const cubature = [];
  const accumulate = (acc, i) => {
    for (let k = 0; k < 3; k++) acc[k] += P[3 * i + k] * W[i];
    acc[3] += W[i];
  };
  const centroid = (acc) => ({ x: acc[0] / acc[3], y: acc[1] / acc[3], z: acc[2] / acc[3], w: acc[3] });
  if (lin.length === 0) {
    // F(X, s) = diag(a(s)) is uniform across the body, so one point is exact
    cubature.push({ x: quad.comRef[0], y: quad.comRef[1], z: quad.comRef[2], w: vol });
  } else {
    // Points where every linear dpsi(X) vanishes (constant F = diag(a)) collapse to one point; the spatially
    // varying rest is binned on a 5x5x5 grid over its bounding box to resolve localized strain gradients.
    let uniformPoint = -1;
    let uniformWeight = 0;
    const active = [];
    const axLo = [Infinity, Infinity, Infinity];
    const axHi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < count; i++) {
      let dpsiNorm = 0.0;
      for (const k of lin) {
        const { J } = materialMap.psiAndDpsiPoint(k, P[3 * i], P[3 * i + 1], P[3 * i + 2]);
        for (let m = 0; m < 9; m++) dpsiNorm += Math.abs(J[m]);
      }
      if (dpsiNorm < 1e-14) {
        if (uniformPoint < 0) uniformPoint = i;
        uniformWeight += W[i];
      } else {
        active.push(i);
        for (let k = 0; k < 3; k++) {
          if (P[3 * i + k] < axLo[k]) axLo[k] = P[3 * i + k];
          if (P[3 * i + k] > axHi[k]) axHi[k] = P[3 * i + k];
        }
      }
    }
    if (uniformWeight > 0) {
      // The centroid of a region surrounding a local deformation can lie *inside* that
      // deformation. An actual sample from the uniform region has the required zero gradient.
      const j = 3 * uniformPoint;
      cubature.push({ x: P[j], y: P[j + 1], z: P[j + 2], w: uniformWeight });
    }
    const g = 5;
    const bins = new Array(g * g * g).fill(null);
    const ext = [0, 1, 2].map((k) => Math.max(axHi[k] - axLo[k], 1e-9));
    const bin = (i, k) => Math.min(g - 1, Math.max(0, Math.floor(((P[3 * i + k] - axLo[k]) / ext[k]) * g)));
    for (const i of active) accumulate((bins[(bin(i, 0) * g + bin(i, 1)) * g + bin(i, 2)] ??= [0, 0, 0, 0]), i);
    for (const acc of bins) if (acc && acc[3] > 0) cubature.push(centroid(acc));
  }

  return { B, vol, mu, Q, cubature, materialMap };
}
