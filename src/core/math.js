// Shared mathematical, quaternion, eigen-decomposition, Morton, and procedural generator utilities.
// Conventions match signed-distance-physics.md and verify.py:
// Quaternions are scalar-first [w, x, y, z], active body-to-world rotation.

// f32 rounding beyond this point can lose more than 1/4096 of a
// feature. Select higher precision once at scene load, never per step.
export function needsSplitOrigin(body) {
  return body.pos0?.some(x => Math.abs(x) > 4096 * body.minFeature);
}

export function quatNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (n < 1e-15) return [1, 0, 0, 0];
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

export function quatConj(q) {
  return [q[0], -q[1], -q[2], -q[3]];
}

export function quatMul(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

export function quatToMat(q) {
  const [w, x, y, z] = quatNormalize(q);
  // Row-major 3x3 [r00, r01, r02, r10, r11, r12, r20, r21, r22]
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

export function matToQuat(R) {
  const r00 = R[0], r01 = R[1], r02 = R[2];
  const r10 = R[3], r11 = R[4], r12 = R[5];
  const r20 = R[6], r21 = R[7], r22 = R[8];
  const tr = r00 + r11 + r22;
  let q;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    q = [0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s];
  } else if (r00 > r11 && r00 > r22) {
    const s = Math.sqrt(1.0 + r00 - r11 - r22) * 2;
    q = [(r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s];
  } else if (r11 > r22) {
    const s = Math.sqrt(1.0 + r11 - r00 - r22) * 2;
    q = [(r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s];
  } else {
    const s = Math.sqrt(1.0 + r22 - r00 - r11) * 2;
    q = [(r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s];
  }
  return quatNormalize(q);
}

export function axisAngleQuat(axis, angle) {
  const n = Math.hypot(axis[0], axis[1], axis[2]);
  if (n < 1e-15 || Math.abs(angle) < 1e-15) return [1, 0, 0, 0];
  const h = 0.5 * angle;
  const s = Math.sin(h) / n;
  return [Math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s];
}

export function matVec(R, v) {
  return [
    R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
    R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
    R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
  ];
}

export function matTVec(R, v) {
  return [
    R[0] * v[0] + R[3] * v[1] + R[6] * v[2],
    R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
    R[2] * v[0] + R[5] * v[1] + R[8] * v[2],
  ];
}

export function det3(M) {
  return (
    M[0] * (M[4] * M[8] - M[5] * M[7]) -
    M[1] * (M[3] * M[8] - M[5] * M[6]) +
    M[2] * (M[3] * M[7] - M[4] * M[6])
  );
}

/**
 * Exact symmetric 3x3 Jacobi eigensolver: M = Q * diag(eig) * Q^T with det(Q) = +1.
 * Returns { eig: [d0, d1, d2], Q: row-major 3x3, quat: [w, x, y, z] }.
 */
export function symmetricEigen3x3(M) {
  const A = M.slice();
  const V = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const pairs = [[0, 1], [0, 2], [1, 2]];
  for (let sweep = 0; sweep < 24; sweep++) {
    const off = Math.hypot(A[1], A[2], A[5]);
    if (off < 1e-15 * (Math.abs(A[0]) + Math.abs(A[4]) + Math.abs(A[8]) + 1e-30)) break;
    for (const [p, q] of pairs) {
      const apq = A[3 * p + q];
      if (Math.abs(apq) < 1e-30) continue;
      const app = A[3 * p + p];
      const aqq = A[3 * q + q];
      const tau = (aqq - app) / (2 * apq);
      const t = tau >= 0 ? 1 / (tau + Math.hypot(1, tau)) : -1 / (-tau + Math.hypot(1, tau));
      const c = 1 / Math.hypot(1, t);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        if (k !== p && k !== q) {
          const akp = A[3 * k + p];
          const akq = A[3 * k + q];
          A[3 * k + p] = A[3 * p + k] = c * akp - s * akq;
          A[3 * k + q] = A[3 * q + k] = s * akp + c * akq;
        }
      }
      A[3 * p + p] = c * c * app - 2 * s * c * apq + s * s * aqq;
      A[3 * q + q] = s * s * app + 2 * s * c * apq + c * c * aqq;
      A[3 * p + q] = A[3 * q + p] = 0;
      for (let k = 0; k < 3; k++) {
        const vkp = V[3 * k + p];
        const vkq = V[3 * k + q];
        V[3 * k + p] = c * vkp - s * vkq;
        V[3 * k + q] = s * vkp + c * vkq;
      }
    }
  }
  // Ensure right-handed orthonormal basis (det(V) = +1)
  if (det3(V) < 0) {
    V[2] = -V[2];
    V[5] = -V[5];
    V[8] = -V[8];
  }
  const eig = [Math.max(A[0], 1e-30), Math.max(A[4], 1e-30), Math.max(A[8], 1e-30)];
  return { eig, Q: V, quat: matToQuat(V) };
}

/**
 * 30-bit 3D Morton code for 10-bit integer coordinates [0..1023].
 */
export function expandBits10(v) {
  let x = Math.max(0, Math.min(1023, v | 0)) >>> 0;
  x = (x | (x << 16)) & 0x030000ff;
  x = (x | (x << 8)) & 0x0300f00f;
  x = (x | (x << 4)) & 0x030c30c3;
  x = (x | (x << 2)) & 0x09249249;
  return x >>> 0;
}

export function morton3D(ix, iy, iz) {
  return ((expandBits10(ix) | (expandBits10(iy) << 1) | (expandBits10(iz) << 2)) >>> 0);
}

/**
 * Exact zero-jump prescribed trajectory matching verify.py eval_program:
 * val(t)  = base + v*t + amp*(sin(w*t + ph) - sin(ph))
 * rate(t) = v + amp*w*cos(w*t + ph)
 * acc(t)  = -amp*w^2*sin(w*t + ph)
 */
export function evalProgram(prog, t, base) {
  const isVec = Array.isArray(base);
  if (!prog) {
    if (isVec) return { val: base.slice(), rate: [0, 0, 0], acc: [0, 0, 0] };
    return { val: Number(base), rate: 0, acc: 0 };
  }
  const w = Number(prog.omega ?? 0);
  const ph = Number(prog.phase ?? 0);
  const sDiff = Math.sin(w * t + ph) - Math.sin(ph);
  const cRate = w * Math.cos(w * t + ph);
  const sAcc = -w * w * Math.sin(w * t + ph);
  if (isVec) {
    const vec3 = (x) => (Array.isArray(x) ? x : [0, 0, 0].fill(Number(x ?? 0)));
    const v = vec3(prog.v);
    const amp = vec3(prog.amp);
    return {
      val: [0, 1, 2].map((k) => base[k] + v[k] * t + amp[k] * sDiff),
      rate: [0, 1, 2].map((k) => v[k] + amp[k] * cRate),
      acc: [0, 1, 2].map((k) => amp[k] * sAcc),
    };
  }
  const b = Number(prog.s0 ?? base);
  const v = Number(prog.v ?? 0);
  const amp = Number(prog.amp ?? 0);
  return { val: b + v * t + amp * sDiff, rate: v + amp * cRate, acc: amp * sAcc };
}

const GRID_3D_KEYS = new Set([
  'generator', 'name_prefix', 'count', 'origin', 'spacing', 'stagger', 'quat', 'yaw_step_per_z',
]);

/**
 * Deterministic expansion of `"generator": "grid_3d"` blocks matching verify.py expand_body_specs.
 */
export function expandBodySpecs(rawBodies) {
  const expanded = [];
  for (const item of rawBodies) {
    if (!item.generator) {
      expanded.push(item);
      continue;
    }
    if (item.generator !== 'grid_3d') throw new Error(`Unknown body generator: ${item.generator}`);
    const [nx, ny, nz] = item.count.map((c) => c | 0);
    const [ox, oy, oz] = item.origin.map(Number);
    const [dx, dy, dz] = item.spacing.map(Number);
    const stagger = item.stagger ?? [0, 0];
    const [stx, sty] = [Number(stagger[0]), Number(stagger[1])];
    const baseQ = quatNormalize((item.quat ?? [1, 0, 0, 0]).map(Number));
    const yawStep = Number(item.yaw_step_per_z ?? 0);
    const prefix = String(item.name_prefix ?? 'item_');
    const template = Object.fromEntries(Object.entries(item).filter(([k]) => !GRID_3D_KEYS.has(k)));
    const qByZ = new Array(nz);
    for (let iz = 0; iz < nz; iz++) {
      qByZ[iz] = Math.abs(yawStep) > 0 ? quatMul(axisAngleQuat([0, 0, 1], iz * yawStep), baseQ) : baseQ.slice();
    }
    let idx = 0;
    for (let ix = 0; ix < nx; ix++) {
      const xBase = ox + ix * dx;
      for (let iy = 0; iy < ny; iy++) {
        const yBase = oy + iy * dy;
        for (let iz = 0; iz < nz; iz++) {
          const odd = iz & 1;
          expanded.push({
            ...template,
            name: `${prefix}${String(idx).padStart(6, '0')}`,
            pos: [xBase + odd * stx, yBase + odd * sty, oz + iz * dz],
            quat: qByZ[iz],
          });
          idx++;
        }
      }
    }
  }
  return expanded;
}

export function fmtF32(v) {
  if (!Number.isFinite(v)) throw new Error(`Non-finite WGSL constant: ${v}`);
  const s = Number(v).toPrecision(9);
  return /[.eE]/.test(s) ? s : `${s}.0`;
}
