// Smooth rest-space material maps Phi(X, s), deformation gradient F(X, s),
// mode sensitivity U(X, s), and Newton inverse Phi^{-1}(Y, s).
// Provides both CPU evaluators (matching verify.py MaterialMap) and JIT WGSL emitters.

import { det3, fmtF32 } from './math.js';

function intPow(v, p) {
  if (p <= 0) return 1.0;
  if (p === 1) return v;
  if (p === 2) return v * v;
  if (p === 3) return v * v * v;
  return Math.pow(v, p);
}

export class MaterialMap {
  constructor(modes = []) {
    this.modes = modes ?? [];
    this.m = this.modes.length;
    if (this.m > 4) {
      throw new Error(`MaterialMap supports up to 4 modes per body in WGSL registers, got ${this.m}`);
    }
    this.expIdx = [];
    this.linIdx = [];
    for (let k = 0; k < this.m; k++) {
      if (this.modes[k].type === 'exp_diag') this.expIdx.push(k);
      else if (this.modes[k].type === 'linear') this.linIdx.push(k);
      else throw new Error(`Unknown mode type '${this.modes[k].type}'`);
    }
  }

  canonicalKey() {
    if (this.m === 0) return 'rigid';
    return JSON.stringify(this.modes);
  }

  diag(s) {
    let ex = 0, ey = 0, ez = 0;
    for (const k of this.expIdx) {
      const sk = s[k] ?? 0;
      const g = this.modes[k].g;
      ex += sk * g[0];
      ey += sk * g[1];
      ez += sk * g[2];
    }
    return [Math.exp(ex), Math.exp(ey), Math.exp(ez)];
  }

  // Value and gradient of one term: trig(k . X + phase) or x^a y^b z^c, times an optional (1 - |u|^2)^3 bump
  static termValGradPoint(term, x, y, z) {
    let val = 0;
    let dx = 0, dy = 0, dz = 0;
    if ('trig' in term) {
      const kv = term.k;
      const ph = Number(term.phase ?? 0);
      const arg = x * kv[0] + y * kv[1] + z * kv[2] + ph;
      const isSin = term.trig === 'sin';
      val = isSin ? Math.sin(arg) : Math.cos(arg);
      const dArg = isSin ? Math.cos(arg) : -Math.sin(arg);
      dx = dArg * kv[0];
      dy = dArg * kv[1];
      dz = dArg * kv[2];
    } else {
      const pow = term.pow ?? [0, 0, 0];
      const a = pow[0] | 0, b = pow[1] | 0, c = pow[2] | 0;
      const xa = intPow(x, a);
      const yb = intPow(y, b);
      const zc = intPow(z, c);
      val = xa * yb * zc;
      dx = a > 0 ? a * intPow(x, a - 1) * yb * zc : 0;
      dy = b > 0 ? xa * b * intPow(y, b - 1) * zc : 0;
      dz = c > 0 ? xa * yb * c * intPow(z, c - 1) : 0;
    }
    if ('bump' in term) {
      const b0 = term.bump;
      const rho = Number(term.radius);
      const invRho = 1.0 / rho;
      const ux = (x - b0[0]) * invRho;
      const uy = (y - b0[1]) * invRho;
      const uz = (z - b0[2]) * invRho;
      const q = ux * ux + uy * uy + uz * uz;
      if (q >= 1.0) {
        return { val: 0, dx: 0, dy: 0, dz: 0 };
      }
      const omq = 1.0 - q;
      const w = omq * omq * omq;
      const dwScale = -6.0 * omq * omq * invRho;
      dx = dx * w + val * (dwScale * ux);
      dy = dy * w + val * (dwScale * uy);
      dz = dz * w + val * (dwScale * uz);
      val = val * w;
    }
    return { val, dx, dy, dz };
  }

  psiAndDpsiPoint(k, x, y, z) {
    let px = 0, py = 0, pz = 0;
    const J = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (const term of this.modes[k].terms) {
      const c = term.c;
      const { val, dx, dy, dz } = MaterialMap.termValGradPoint(term, x, y, z);
      px += val * c[0];
      py += val * c[1];
      pz += val * c[2];
      // written out, no inner loop: this is inlined into quadrature's per-point loops
      J[0] += c[0] * dx;
      J[1] += c[0] * dy;
      J[2] += c[0] * dz;
      J[3] += c[1] * dx;
      J[4] += c[1] * dy;
      J[5] += c[1] * dz;
      J[6] += c[2] * dx;
      J[7] += c[2] * dy;
      J[8] += c[2] * dz;
    }
    return { psi: [px, py, pz], J };
  }

  phiPoint(X, s) {
    if (this.m === 0) return [X[0], X[1], X[2]];
    const d = this.diag(s);
    let ox = X[0] * d[0], oy = X[1] * d[1], oz = X[2] * d[2];
    for (const k of this.linIdx) {
      const sk = s[k] ?? 0;
      if (sk !== 0) {
        const { psi } = this.psiAndDpsiPoint(k, X[0], X[1], X[2]);
        ox += sk * psi[0];
        oy += sk * psi[1];
        oz += sk * psi[2];
      }
    }
    return [ox, oy, oz];
  }

  FPoint(X, s) {
    if (this.m === 0) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const d = this.diag(s);
    const J = [d[0], 0, 0, 0, d[1], 0, 0, 0, d[2]];
    for (const k of this.linIdx) {
      const sk = s[k] ?? 0;
      if (sk !== 0) {
        const { J: dpsi } = this.psiAndDpsiPoint(k, X[0], X[1], X[2]);
        for (let i = 0; i < 9; i++) J[i] += sk * dpsi[i];
      }
    }
    return J;
  }

  inversePoint(Y, s, iters = 12) {
    if (this.m === 0) return [Y[0], Y[1], Y[2]];
    const d = this.diag(s);
    let x = Y[0] / d[0], y = Y[1] / d[1], z = Y[2] / d[2];
    if (this.linIdx.length === 0 || this.linIdx.every((k) => (s[k] ?? 0) === 0)) {
      return [x, y, z];
    }
    const scale = Math.max(Math.abs(Y[0]), Math.abs(Y[1]), Math.abs(Y[2]), 1e-6);
    for (let it = 0; it < iters; it++) {
      const p = this.phiPoint([x, y, z], s);
      const rx = p[0] - Y[0], ry = p[1] - Y[1], rz = p[2] - Y[2];
      if (Math.max(Math.abs(rx), Math.abs(ry), Math.abs(rz)) < 1e-11 * scale) break;
      const F = this.FPoint([x, y, z], s);
      const det = det3(F);
      if (Math.abs(det) < 1e-12) break;
      const invDet = 1.0 / det;
      // Newton step F^{-1} r = adj(F) r / det; adj(F)[i][j] is the (j, i) cofactor of the row-major F
      const adj = (i, j) => {
        const r1 = ((j + 1) % 3) * 3;
        const r2 = ((j + 2) % 3) * 3;
        const c1 = (i + 1) % 3;
        const c2 = (i + 2) % 3;
        return F[r1 + c1] * F[r2 + c2] - F[r1 + c2] * F[r2 + c1];
      };
      const step = (i) => (adj(i, 0) * rx + adj(i, 1) * ry + adj(i, 2) * rz) * invDet;
      x -= step(0);
      y -= step(1);
      z -= step(2);
    }
    return [x, y, z];
  }
}

export const EMPTY_MAP = new MaterialMap([]);

const v3 = (a) => `vec3<f32>(${fmtF32(a[0])}, ${fmtF32(a[1])}, ${fmtF32(a[2])})`;
const IDENTITY_M3 = 'mat3x3<f32>(vec3<f32>(1.0,0.0,0.0), vec3<f32>(0.0,1.0,0.0), vec3<f32>(0.0,0.0,1.0))';
const ZERO_M3 = 'mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0))';
const DIAG_M3 = 'mat3x3<f32>(vec3<f32>(d.x,0.0,0.0), vec3<f32>(0.0,d.y,0.0), vec3<f32>(0.0,0.0,d.z))';

// Dispatchers by mode group: arguments after mode_group, return type, and the value for the rigid group 0 (also the
// default case)
const MAP_DISPATCHERS = {
  map_exp_diag: ['s: vec4<f32>', 'vec3<f32>', 'vec3<f32>(1.0, 1.0, 1.0)'],
  map_mode_info: ['k: u32', 'vec4<f32>', 'vec4<f32>(0.0, 0.0, 0.0, -2.0)'],
  map_phi: ['X: vec3<f32>, s: vec4<f32>', 'vec3<f32>', 'X'],
  map_F: ['X: vec3<f32>, s: vec4<f32>', 'mat3x3<f32>', IDENTITY_M3],
  map_U_col: ['k: u32, X: vec3<f32>, s: vec4<f32>', 'vec3<f32>', 'vec3<f32>(0.0)'],
  map_dF_ds: ['k: u32, X: vec3<f32>, s: vec4<f32>', 'mat3x3<f32>', ZERO_M3],
  map_inverse: ['Y: vec3<f32>, s: vec4<f32>', 'vec3<f32>', 'Y'],
};

// Body lines computing psi (and the columns c0..c2 of dpsi) of a linear mode at X
function psiLines(terms) {
  const lines = [
    '  var psi = vec3<f32>(0.0);',
    '  var c0 = vec3<f32>(0.0); var c1 = vec3<f32>(0.0); var c2 = vec3<f32>(0.0);',
  ];
  terms.forEach((term, ti) => {
    const pfx = `t${ti}`;
    if ('trig' in term) {
      const kv = v3(term.k);
      lines.push(`  let ${pfx}_arg = dot(X, ${kv}) + ${fmtF32(term.phase ?? 0)};`);
      if (term.trig === 'sin') {
        lines.push(`  var ${pfx}_val = sin(${pfx}_arg);`, `  var ${pfx}_dv = cos(${pfx}_arg) * ${kv};`);
      } else {
        lines.push(`  var ${pfx}_val = cos(${pfx}_arg);`, `  var ${pfx}_dv = -sin(${pfx}_arg) * ${kv};`);
      }
    } else {
      const pow = term.pow ?? [0, 0, 0];
      const p = [0, 1, 2].map((i) => pow[i] | 0);
      const f = [`${pfx}_xa`, `${pfx}_yb`, `${pfx}_zc`];
      const ipow = (i, e) => `sdp_ipow(X.${'xyz'[i]}, ${e})`;
      lines.push(`  let ${f[0]} = ${ipow(0, p[0])}; let ${f[1]} = ${ipow(1, p[1])}; let ${f[2]} = ${ipow(2, p[2])};`);
      lines.push(`  var ${pfx}_val = ${f.join(' * ')};`);
      // d/dx_i replaces the i-th factor by p_i * x_i^(p_i - 1)
      const dv = p.map((e, i) => {
        if (e <= 0) return '0.0';
        return f.map((fj, j) => (j === i ? `${fmtF32(e)} * ${ipow(i, e - 1)}` : fj)).join(' * ');
      });
      lines.push(`  var ${pfx}_dv = vec3<f32>(${dv.join(', ')});`);
    }
    if ('bump' in term) {
      const b0 = v3(term.bump);
      const invRho = fmtF32(1.0 / Number(term.radius));
      lines.push(
        `  let ${pfx}_u = (X - ${b0}) * ${invRho};`,
        `  let ${pfx}_q = dot(${pfx}_u, ${pfx}_u);`,
        `  if (${pfx}_q < 1.0) {`,
        `    let ${pfx}_omq = 1.0 - ${pfx}_q;`,
        `    let ${pfx}_w = ${pfx}_omq * ${pfx}_omq * ${pfx}_omq;`,
        `    let ${pfx}_dw = (-6.0 * ${pfx}_omq * ${pfx}_omq * ${invRho}) * ${pfx}_u;`,
        `    ${pfx}_dv = ${pfx}_dv * ${pfx}_w + ${pfx}_val * ${pfx}_dw;`,
        `    ${pfx}_val = ${pfx}_val * ${pfx}_w;`,
        '  } else {',
        `    ${pfx}_val = 0.0; ${pfx}_dv = vec3<f32>(0.0);`,
        '  }',
      );
    }
    lines.push(`  let ${pfx}_c = ${v3(term.c)};`, `  psi = psi + ${pfx}_val * ${pfx}_c;`);
    // dpsi_ij = c_i * dv_j -> column j of dpsi is c * dv_j!
    for (let j = 0; j < 3; j++) lines.push(`  c${j} = c${j} + ${pfx}_c * ${pfx}_dv.${'xyz'[j]};`);
  });
  return lines;
}

/**
 * Deduplicates MaterialMaps across bodies and compiles inline WGSL functions:
 * - map_phi(mode_group: u32, X: vec3<f32>, s: vec4<f32>) -> vec3<f32>
 * - map_F(mode_group: u32, X: vec3<f32>, s: vec4<f32>) -> mat3x3<f32>  (WGSL column-major!)
 * - map_U_col(mode_group: u32, k: u32, X: vec3<f32>, s: vec4<f32>) -> vec3<f32>
 * - map_inverse(mode_group: u32, Y: vec3<f32>, s: vec4<f32>) -> vec3<f32>
 */
export class MaterialMapRegistry {
  constructor() {
    this.keyToId = new Map();
    this.maps = [];
    this.register(EMPTY_MAP); // group 0 is always rigid identity
  }

  register(map) {
    const key = map.canonicalKey();
    if (this.keyToId.has(key)) return this.keyToId.get(key);
    const id = this.maps.length;
    this.keyToId.set(key, id);
    this.maps.push(map);
    return id;
  }

  emitWgsl({ selectPhi = false } = {}) {
    const lines = [/* wgsl */ `
fn sdp_ipow(v: f32, p: i32) -> f32 {
  if (p <= 0) { return 1.0; }
  if (p == 1) { return v; }
  if (p == 2) { return v * v; }
  if (p == 3) { return v * v * v; }
  var out = 1.0;
  for (var i = 0; i < p; i = i + 1) { out = out * v; }
  return out;
}

fn sdp_inv3(M: mat3x3<f32>) -> mat3x3<f32> {
  let c0 = M[0];
  let c1 = M[1];
  let c2 = M[2];
  let r0 = cross(c1, c2);
  let r1 = cross(c2, c0);
  let r2 = cross(c0, c1);
  let det = dot(c0, r0);
  let inv_det = select(0.0, 1.0 / det, abs(det) > 1e-18);
  // Rows of M^{-1} are r0, r1, r2 * inv_det -> columns are transpose:
  return mat3x3<f32>(
    vec3<f32>(r0.x, r1.x, r2.x) * inv_det,
    vec3<f32>(r0.y, r1.y, r2.y) * inv_det,
    vec3<f32>(r0.z, r1.z, r2.z) * inv_det
  );
}
`];

    // the cases of each dispatcher, starting with the rigid group 0
    const cases = {};
    for (const [name, [, , rigid]] of Object.entries(MAP_DISPATCHERS)) {
      cases[name] = [`    case 0u: { return ${rigid}; }`];
    }
    const blockCase = (gid, body) => `    case ${gid}u: {\n${body.join('\n')}\n    }`;
    // a case switching on the mode index k, with the dispatcher's rigid value as its default
    const modeCase = (name, gid, sub) => blockCase(gid, [
      '      switch (k) {',
      ...sub,
      `        default: { return ${MAP_DISPATCHERS[name][2]}; }`,
      '      }',
    ]);
    const sk = (k) => `s.${'xyzw'[k]}`;

    for (let gid = 1; gid < this.maps.length; gid++) {
      const mp = this.maps[gid];
      // Emit helper functions for this mode group
      const diagTerms = ['vec3<f32>(0.0)', ...mp.expIdx.map((k) => `${sk(k)} * ${v3(mp.modes[k].g)}`)];
      lines.push(`fn mg_diag_${gid}(s: vec4<f32>) -> vec3<f32> {\n  return exp(${diagTerms.join(' + ')});\n}`);
      for (const k of mp.linIdx) {
        const body = psiLines(mp.modes[k].terms).join('\n');
        lines.push(`fn mg_psi_${gid}_${k}(X: vec3<f32>) -> vec3<f32> {\n${body}\n  return psi;\n}`);
        const dpsi = `fn mg_dpsi_${gid}_${k}(X: vec3<f32>) -> mat3x3<f32>`;
        lines.push(`${dpsi} {\n${body}\n  return mat3x3<f32>(c0, c1, c2);\n}`);
      }

      // exp_diag and mode_info: (g, -1) for an exp_diag mode, (0, 0, 0, j) for the j-th linear mode
      cases.map_exp_diag.push(`    case ${gid}u: { return mg_diag_${gid}(s); }`);
      const miSub = mp.expIdx.map((k) => {
        const g = mp.modes[k].g;
        return `        case ${k}u: { return vec4<f32>(${fmtF32(g[0])}, ${fmtF32(g[1])}, ${fmtF32(g[2])}, -1.0); }`;
      });
      mp.linIdx.forEach((k, j) => miSub.push(`        case ${k}u: { return vec4<f32>(0.0, 0.0, 0.0, ${fmtF32(j)}); }`));
      cases.map_mode_info.push(modeCase('map_mode_info', gid, miSub));

      // phi and F (column-major mat3x3): the diagonal part plus the active linear modes
      const diagPlusLinear = (acc, init, fn) => blockCase(gid, [
        `      let d = mg_diag_${gid}(s);`,
        `      var ${acc} = ${init};`,
        ...mp.linIdx.map((k) => `      if (${sk(k)} != 0.0) { ${acc} = ${acc} + ${sk(k)} * ${fn}_${gid}_${k}(X); }`),
        `      return ${acc};`,
      ]);
      cases.map_phi.push(diagPlusLinear('out', 'X * d', 'mg_psi'));
      cases.map_F.push(diagPlusLinear('J', DIAG_M3, 'mg_dpsi'));

      // U_col(k) and dF_ds(k)
      const uSub = [];
      const dfSub = [];
      for (const k of mp.expIdx) {
        const gv = v3(mp.modes[k].g);
        uSub.push(`        case ${k}u: { let d = mg_diag_${gid}(s); return X * d * ${gv}; }`);
        dfSub.push(`        case ${k}u: { let d = mg_diag_${gid}(s) * ${gv}; return ${DIAG_M3}; }`);
      }
      for (const k of mp.linIdx) {
        uSub.push(`        case ${k}u: { return mg_psi_${gid}_${k}(X); }`);
        dfSub.push(`        case ${k}u: { return mg_dpsi_${gid}_${k}(X); }`);
      }
      cases.map_U_col.push(modeCase('map_U_col', gid, uSub));
      cases.map_dF_ds.push(modeCase('map_dF_ds', gid, dfSub));

      // inverse
      if (mp.linIdx.length === 0) {
        cases.map_inverse.push(`    case ${gid}u: { return Y / mg_diag_${gid}(s); }`);
      } else {
        const linZeroCond = mp.linIdx.map((k) => `${sk(k)} == 0.0`).join(' && ');
        cases.map_inverse.push(`    case ${gid}u: {
      var X = Y / mg_diag_${gid}(s);
      if (${linZeroCond}) { return X; }
      let sc = max(max(abs(Y.x), max(abs(Y.y), abs(Y.z))), 1e-6);
      for (var it = 0; it < 5; it = it + 1) {
        let r = map_phi(${gid}u, X, s) - Y;
        if (max(abs(r.x), max(abs(r.y), abs(r.z))) < 1e-6 * sc) { break; }
        let Fm = map_F(${gid}u, X, s);
        let dx = sdp_inv3(Fm) * r;
        X = X - dx;
      }
      return X;
    }`);
      }
    }

    // In a contact sweep lanes can alternate between the two endpoints.
    // With one short material map, selecting the result lets the whole
    // subgroup evaluate the same expression, including rigid neighbours.
    const phi = [];
    if (selectPhi && this.maps.length === 2) {
      phi.push('  var y = X * mg_diag_1(s);');
      for (const k of this.maps[1].linIdx) {
        phi.push(`  y += select(vec3f(0), ${sk(k)} * mg_psi_1_${k}(X), ${sk(k)} != 0.0);`);
      }
      phi.push('  return select(X, y, mode_group == 1u);');
    }
    const dispatchers = Object.entries(MAP_DISPATCHERS).map(([name, [args, ret, rigid]]) => [
      `fn ${name}(mode_group: u32, ${args}) -> ${ret} {`,
      ...(name === 'map_phi' && phi.length ? phi : [
        '  switch (mode_group) {',
        ...cases[name],
        `    default: { return ${rigid}; }`,
        '  }',
      ]),
      '}',
    ].join('\n'));
    lines.push(`\n${dispatchers.join('\n\n')}\n`);
    return lines.join('\n');
  }
}
