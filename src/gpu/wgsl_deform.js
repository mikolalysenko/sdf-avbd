// GPU Deformable Continuum Mass-Moment & Neo-Hookean Elasticity Helpers.
// Uses pre-integrated basis moments (mu_a, Q_ab) from `deform_data`
// so deformable mass, COM, I_com(s), H_com(s), and M_ss(s) match verify.py's 28^3 quadrature
// to f32 machine precision in O(B^2) register multiply-adds.

import { det3 } from '../core/math.js';
import { WGSL_STRETCH } from './wgsl_stretch.js';

export const DEFORM_ARCH_STRIDE_VEC4 = 320;

// One exponential and one linear mode give F = diag(a) + t D. The
// displacement gradient D depends only on the material point. Store its
// invariants once for both the predictor and every Newton iteration.
export function singleLinearMode(archetypes) {
  const k = archetypes[0]?.materialMap?.linIdx[0];
  return k !== undefined && archetypes.every(({ materialMap: m }) =>
    m.m === 2 && m.expIdx.length === 1 && m.linIdx[0] === k) ? k : -1;
}

// Up to 126 binned samples after the 155 moment records.
const deformStride = (linear) => linear >= 0 ? 416 : DEFORM_ARCH_STRIDE_VEC4;

export function packDeformArchetypes(archetypes, linear = -1) {
  const count = Math.max(1, archetypes.length);
  const stride = deformStride(linear);
  const buf = new Float32Array(count * stride * 4);
  for (let aid = 0; aid < archetypes.length; aid++) {
    const arch = archetypes[aid];
    const base = aid * stride * 4;
    const B = arch.B;
    const nCub = arch.cubature.length;
    if ((linear >= 0 ? 2 : 1) * nCub > stride - 155) throw new RangeError('Too many material samples');

    // [0]: (B, vol, nCub, integral ||D||^2 for the two-mode basis)
    buf[base + 0] = B;
    buf[base + 1] = arch.vol;
    buf[base + 2] = nCub;
    buf[base + 3] = 0.0;

    // [1..7]: mu[0..6]
    for (let a = 0; a < B; a++) {
      const dst = base + (1 + a) * 4;
      buf[dst + 0] = arch.mu[a * 3 + 0];
      buf[dst + 1] = arch.mu[a * 3 + 1];
      buf[dst + 2] = arch.mu[a * 3 + 2];
    }

    // [8 .. 8 + 49*3 - 1]: Q[(a*7 + b)*3 + col] as column-major 3x3!
    // arch.Q[(a*B + b)*9 + row*3 + col] -> col `c` is (Q[0*3+c], Q[1*3+c], Q[2*3+c])
    for (let a = 0; a < B; a++) {
      for (let b = 0; b < B; b++) {
        const src = (a * B + b) * 9;
        const slot = 8 + (a * 7 + b) * 3;
        for (let col = 0; col < 3; col++) {
          const dst = base + (slot + col) * 4;
          buf[dst + 0] = arch.Q[src + 0 * 3 + col];
          buf[dst + 1] = arch.Q[src + 1 * 3 + col];
          buf[dst + 2] = arch.Q[src + 2 * 3 + col];
        }
      }
    }

    // [155 .. end]: cubature positions or the diagonal and the principal
    // minors of D. Together they determine the cubic det(diag(a) + t D).
    if (linear < 0) {
      arch.cubature.forEach(({ x, y, z, w }, i) => {
        buf.set([x, y, z, w], base + (155 + i) * 4);
      });
      continue;
    }
    // Compactly supported fields often have the same gradient over
    // most of the body. Identical determinant polynomials contribute
    // identical stresses, so sum their weights once in double precision.
    const groups = new Map();
    let norm2 = 0;
    for (const { x, y, z, w } of arch.cubature) {
      const { J: D } = arch.materialMap.psiAndDpsiPoint(linear, x, y, z);
      for (const d of D) norm2 += w * d * d;
      const coeff = [D[0], D[4], D[8], D[4] * D[8] - D[5] * D[7], D[8] * D[0] - D[6] * D[2],
        D[0] * D[4] - D[1] * D[3], det3(D)];
      const key = coeff.join(',');
      const entry = groups.get(key);
      if (entry) entry.weight += w;
      else groups.set(key, { coeff, weight: w });
    }
    let dst = base + 155 * 4;
    for (const { coeff, weight } of groups.values()) {
      buf.set([coeff[0], coeff[1], coeff[2], weight], dst);
      buf.set(coeff.slice(3), dst + 4 * groups.size);
      dst += 4;
    }
    buf[base + 2] = groups.size;
    buf[base + 3] = norm2;
  }
  return buf;
}

/**
 * WGSL helpers assuming `deform_data` storage buffer is bound in scope:
 *   var<storage, read> deform_data: array<vec4<f32>>;
 */
const DEFORM_TYPES = /* wgsl */ `
struct DeformKinematics {
  y_com: vec3<f32>,
  ydot_com: vec3<f32>,
  I_com: mat3x3<f32>,
  h_com: vec3<f32>,
  // Per-mode columns (up to m <= 4)
  Ps0: vec3<f32>, Ps1: vec3<f32>, Ps2: vec3<f32>, Ps3: vec3<f32>,
  Hs0: vec3<f32>, Hs1: vec3<f32>, Hs2: vec3<f32>, Hs3: vec3<f32>,
  Mss: mat4x4<f32>,
};

struct DeformSweepKinematics {
  y_com: vec3<f32>,
  I_com: mat3x3<f32>,
  Ps0: vec3<f32>, Ps1: vec3<f32>, Ps2: vec3<f32>, Ps3: vec3<f32>,
  Hs0: vec3<f32>, Hs1: vec3<f32>, Hs2: vec3<f32>, Hs3: vec3<f32>,
  Mss_mid: mat4x4<f32>,
  Mss_cur_diag: vec4<f32>,
  Mss_prev_diag: vec4<f32>,
};

struct NeoHookeanEval {
  f_el: vec4<f32>,    // generalized elastic force -dV/ds_k
  K_diag: vec4<f32>,  // SPD diagonal tangent stiffness d^2V/ds_k^2
};
`;

const WGSL_DEFORM_HELPERS = /* wgsl */ `
fn deform_Q_mat(base: u32, a: u32, b: u32) -> mat3x3<f32> {
  let slot = base + 8u + (a * 7u + b) * 3u;
  return mat3x3<f32>(
    deform_data[slot + 0u].xyz,
    deform_data[slot + 1u].xyz,
    deform_data[slot + 2u].xyz
  );
}

fn deform_Q_trace(base: u32, a: u32, b: u32) -> f32 {
  let slot = base + 8u + (a * 7u + b) * 3u;
  return deform_data[slot + 0u].x + deform_data[slot + 1u].y + deform_data[slot + 2u].z;
}

// Fast O(B) deformed COM evaluation (<= 7 vec4 loads instead of 155!)
fn eval_deform_y_com(
  arch_id: u32,
  mode_group: u32,
  m_modes: u32,
  s: vec4<f32>
) -> vec3<f32> {
  let base = arch_id * DEFORM_STRIDE;
  let hdr = deform_data[base];
  let B = u32(hdr.x);
  let vol = max(hdr.y, 1e-18);
  let a_exp = map_exp_diag(mode_group, s);
  var theta = array<f32, 7>(a_exp.x, a_exp.y, a_exp.z, 0.0, 0.0, 0.0, 0.0);
  let s_arr = array<f32, 4>(s.x, s.y, s.z, s.w);
  for (var k = 0u; k < m_modes; k = k + 1u) {
    let info = map_mode_info(mode_group, k);
    if (info.w >= 0.0) {
      theta[3u + u32(info.w)] = s_arr[k];
    }
  }
  var y_com = vec3<f32>(0.0);
  for (var a = 0u; a < B; a = a + 1u) {
    y_com = y_com + theta[a] * deform_data[base + 1u + a].xyz;
  }
  return y_com / vol;
}

// Fast upper-triangle trace-only diagonal modal mass evaluation for predictor
fn eval_deform_mss_diag(
  arch_id: u32,
  mode_group: u32,
  m_modes: u32,
  mass: f32,
  s: vec4<f32>
) -> vec4<f32> {
  let base = arch_id * DEFORM_STRIDE;
  let hdr = deform_data[base];
  let B = u32(hdr.x);
  let vol = max(hdr.y, 1e-18);
  let rho = mass / vol;
  let a_exp = map_exp_diag(mode_group, s);
  var D_flat = array<f32, 28>();
  for (var z = 0u; z < 28u; z = z + 1u) { D_flat[z] = 0.0; }
  for (var k = 0u; k < m_modes; k = k + 1u) {
    let info = map_mode_info(mode_group, k);
    if (info.w < 0.0) {
      let g = info.xyz;
      D_flat[0u * 4u + k] = g.x * a_exp.x;
      D_flat[1u * 4u + k] = g.y * a_exp.y;
      D_flat[2u * 4u + k] = g.z * a_exp.z;
    } else {
      D_flat[(3u + u32(info.w)) * 4u + k] = 1.0;
    }
  }
  var diag_m = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var a = 0u; a < B; a = a + 1u) {
    let tr_aa = deform_Q_trace(base, a, a);
    for (var k = 0u; k < m_modes; k = k + 1u) {
      let dak = D_flat[a * 4u + k];
      diag_m[k] = diag_m[k] + rho * dak * dak * tr_aa;
    }
    for (var b = a + 1u; b < B; b = b + 1u) {
      let tr_ab = deform_Q_trace(base, a, b);
      for (var k = 0u; k < m_modes; k = k + 1u) {
        diag_m[k] = diag_m[k] + (2.0 * rho * D_flat[a * 4u + k] * D_flat[b * 4u + k]) * tr_ab;
      }
    }
  }
  return vec4<f32>(diag_m[0], diag_m[1], diag_m[2], diag_m[3]);
}

`;

// With one diagonal stretch, each basis vector has only one nonzero
// component. Read the three first moments and six independent second
// moments directly. Keep the products of inertia for asymmetric bodies.
const diagonalMode = exactTangent => /* wgsl */ `
fn eval_deform_y_com(arch: u32, mg: u32, modes: u32, s: vec4f) -> vec3f {
  let b = arch * DEFORM_STRIDE;
  let p = vec3f(deform_data[b+1u].x, deform_data[b+2u].y, deform_data[b+3u].z);
  return p * map_exp_diag(mg, s) / max(deform_data[b].y, 1e-18);
}

// Q_ij is at slot 8 + 3*(7*i+j), column j, row i.
fn second_diagonal(b: u32) -> vec3f {
  return vec3f(deform_data[b+8u].x, deform_data[b+33u].y, deform_data[b+58u].z);
}

fn eval_deform_mss_diag(arch: u32, mg: u32, modes: u32, mass: f32, s: vec4f) -> vec4f {
  let b = arch * DEFORM_STRIDE;
  let rho = mass / max(deform_data[b].y, 1e-18);
  let da = map_exp_diag(mg, s) * map_mode_info(mg, 0u).xyz;
  return vec4f(dot(da * da, rho * second_diagonal(b)), 0, 0, 0);
}

fn eval_deform_sweep_fused(arch: u32, mg: u32, modes: u32, mass: f32, s: vec4f, prev: vec4f) -> DeformSweepKinematics {
  let b = arch * DEFORM_STRIDE;
  let rho = mass / max(deform_data[b].y, 1e-18);
  let g = map_mode_info(mg, 0u).xyz;
  let a = map_exp_diag(mg, s);
  let p = map_exp_diag(mg, prev);
  let y = eval_deform_y_com(arch, mg, modes, s);
  let q = rho * second_diagonal(b);
  let yz_xz_xy = rho * vec3f(deform_data[b+37u].y, deform_data[b+16u].x, deform_data[b+12u].x);
  let mixed = yz_xz_xy * a.yzx * a.zxy;
  let d = q * a * a - mass * y * y;
  let off = mixed - mass * y.yzx * y.zxy;
  let inertia = mat3x3f(vec3f(d.y+d.z, -off.z, -off.y), vec3f(-off.z, d.z+d.x, -off.x), vec3f(-off.y, -off.x, d.x+d.y));
  let ps = mass * g * y;
  let hs = mixed * (g.zxy - g.yzx);
  let w = q * g * g;
  // exp(g*(s+prev)/2)^2 = exp(g*s)*exp(g*prev).
  let mid = mat4x4f(vec4f(dot(w, a*p), 0, 0, 0), vec4f(0), vec4f(0), vec4f(0));
  let z = vec3f(0);
  return DeformSweepKinematics(y, inertia, ps,z,z,z, hs,z,z,z, mid,
    vec4f(dot(w, a*a), 0, 0, 0), vec4f(dot(w, p*p), 0, 0, 0));
}

fn eval_deform_kinematics(arch: u32, mg: u32, modes: u32, mass: f32, s: vec4f, sd: vec4f) -> DeformKinematics {
  let k = eval_deform_sweep_fused(arch, mg, modes, mass, s, s);
  let z = vec3f(0);
  return DeformKinematics(k.y_com, k.y_com * map_mode_info(mg, 0u).xyz * sd.x, k.I_com,
    (k.Hs0 - cross(k.y_com, k.Ps0)) * sd.x, k.Ps0,z,z,z, k.Hs0,z,z,z, k.Mss_mid);
}

// F is uniform over the rest volume. Contract the stress and projected
// tangent analytically, with the same determinant barrier as cubature.
fn eval_neohookean(arch: u32, mg: u32, modes: u32, G: f32, lam: f32, s: vec4f,
                    first: u32, stride: u32) -> NeoHookeanEval {
  if (first != 0u) { return NeoHookeanEval(); }
  let g = map_mode_info(mg, 0u).xyz;
  // Work in log stretch. Near rest, directly subtracting stresses
  // of magnitude G loses the force that balances a light load. This
  // also preserves zero volumetric stress in isochoric modes.
  let x = 2.0 * g * s.x;
  let a2 = exp(x);
  let strain = select(a2 - 1.0, x * (1.0 + x * (0.5 + x / 6.0)), abs(x) < vec3f(0.01));
  let trace = g.x + g.y + g.z;
  let logDet = trace * s.x;
  let logJ = max(logDet, log(0.05));
  let ratio = exp(logDet - logJ);
  let p = G * (strain + (1.0 - ratio)) + vec3f(lam * logJ * ratio);
  let tr = trace * ratio;
  let k = G * dot(a2, g*g);
  let projected = k + max(G + lam * (1.0 - logJ), 0.5 * G) * tr * tr + dot(g*g, p);
  // The full diagonal derivative is positive outside the determinant
  // barrier. Include both stretch factors in d(exp(2gs))/ds so a
  // stiff, lightly loaded material cannot overshoot on each sweep.
  let h = ${exactTangent ? 'select(projected, 2.0*k + lam*trace*trace, logDet > log(0.05))' : 'projected'};
  let vol = deform_data[arch * DEFORM_STRIDE].y;
  return NeoHookeanEval(vec4f(-vol * dot(g, p), 0, 0, 0), vec4f(vol * max(h, 0.25*k), 0, 0, 0));
}
`;

const GENERAL_ELASTICITY = /* wgsl */ `

// Evaluate Neo-Hookean elastic force f_el = -dV_NH/ds and SPD diagonal stiffness K_diag
// over the archetype's pre-binned cubature points (every \`stride\`-th point from \`first\`: the solver shares them out).
fn eval_neohookean(
  arch_id: u32,
  mode_group: u32,
  m_modes: u32,
  lame_G: f32,
  lame_lam: f32,
  s: vec4<f32>,
  first: u32,
  stride: u32
) -> NeoHookeanEval {
  if (lame_G <= 0.0 && lame_lam <= 0.0) {
    return NeoHookeanEval(vec4<f32>(0.0), vec4<f32>(0.0));
  }
  let base = arch_id * DEFORM_STRIDE;
  let n_cub = u32(deform_data[base].z);
  var f_arr = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var k_arr = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

  for (var ci = first; ci < n_cub; ci = ci + stride) {
    let cw = deform_data[base + 155u + ci];
    let X = cw.xyz;
    let w = cw.w;
    let Fm = map_F(mode_group, X, s);
    let c0 = Fm[0]; let c1 = Fm[1]; let c2 = Fm[2];
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let J_raw = dot(c0, r0);
    // Barrier protection if J approaches 0 during Newton trials
    let J = max(J_raw, 0.05);
    let invJ = 1.0 / J;
    // F^{-T}: columns of F^{-T} are rows of F^{-1} = r0/J, r1/J, r2/J!
    let FinvT = mat3x3<f32>(r0 * invJ, r1 * invJ, r2 * invJ);
    let lnJ = log(J);
    let P_pk1 = lame_G * (Fm - FinvT) + (lame_lam * lnJ) * FinvT;

    for (var k = 0u; k < m_modes; k = k + 1u) {
      let dF = map_dF_ds(mode_group, k, X, s);
      // Double contraction P : dF
      let dV_dk = dot(P_pk1[0], dF[0]) + dot(P_pk1[1], dF[1]) + dot(P_pk1[2], dF[2]);
      f_arr[k] = f_arr[k] - w * dV_dk;

      // Positive-definite Gauss-Newton / projected Hessian of Neo-Hookean wrt s_k:
      // ||dF||_F^2 * lame_G + (FinvT : dF)^2 * (lame_G + lame_lam) + geometric exp_diag curvature
      let dF_norm2 = dot(dF[0], dF[0]) + dot(dF[1], dF[1]) + dot(dF[2], dF[2]);
      let tr_FinvdF = dot(FinvT[0], dF[0]) + dot(FinvT[1], dF[1]) + dot(FinvT[2], dF[2]);
      var h_kk = lame_G * dF_norm2 + max(lame_G + lame_lam * (1.0 - lnJ), lame_G * 0.5) * tr_FinvdF * tr_FinvdF;
      let minfo = map_mode_info(mode_group, k);
      if (minfo.w < 0.0) {
        // Exact second derivative term d^2 F / ds_k^2 : P for exp_diag (F_dd = a_d, d^2 a_d/ds_k^2 = g_d^2 a_d)
        let g = minfo.xyz;
        let g2P = dot(g, vec3f(P_pk1[0][0] * dF[0][0], P_pk1[1][1] * dF[1][1], P_pk1[2][2] * dF[2][2]));
        h_kk = max(h_kk + g2P, 0.25 * lame_G * dF_norm2);
      }
      k_arr[k] = k_arr[k] + w * max(h_kk, 0.0);
    }
  }

  return NeoHookeanEval(
    vec4<f32>(f_arr[0], f_arr[1], f_arr[2], f_arr[3]),
    vec4<f32>(k_arr[0], k_arr[1], k_arr[2], k_arr[3])
  );
}
`;

// Deformable kinematics from the pre-integrated moments in O(B^2): eval_deform_sweep_fused (the primal sweeps: reads
// Q_ab once for b >= a and evaluates cur y_com, I_com, Ps, Hs, Mss diagonal, prev Mss diagonal and mid Mss) and
// eval_deform_kinematics (predictor: full sums plus ydot_com and h_com). Every basis row (< maxB) and mode (< maxM) is
// written out, guarded by the archetype's B and the body's mode count, so each per-row and per-mode value is a named
// local. Loops over runtime B and m_modes index private arrays at run time, which the GPU keeps in thread memory:
// written as loops these cost toy_box 0.22 ms of predict_step and 0.47 ms of the fused solve per step.
const XYZW = ['x', 'y', 'z', 'w'];
function unrolledDeformWgsl(maxB, maxM) {
  const RB = Math.max(3, Math.min(7, maxB));
  const M = Math.max(1, Math.min(4, maxM));
  const rows = [...Array(RB).keys()];
  const modes = [...Array(M).keys()];
  const four = [0, 1, 2, 3];
  const head = (sig, ret) => `fn ${sig} -> ${ret} {
  let base = arch_id * DEFORM_STRIDE;
  let hdr = deform_data[base];
  let B = u32(hdr.x);
  let vol = max(hdr.y, 1e-18);
  let rho = mass / vol;
`;
  const zeros = (names) => names.map((n) => `  var ${n} = 0.0;\n`).join('');
  const zeros3 = (names) => names.map((n) => `  var ${n} = vec3<f32>(0.0);\n`).join('');
  const qparts = `let cross_ab = vec3<f32>(Qab[2][1] - Qab[1][2], Qab[0][2] - Qab[2][0], Qab[1][0] - Qab[0][1]);
      let trQ = Qab[0][0] + Qab[1][1] + Qab[2][2];`;
  const tail = (mName) => `  let Sig_com = Sig - mat3x3<f32>(
    (mass * y_com.x) * y_com,
    (mass * y_com.y) * y_com,
    (mass * y_com.z) * y_com
  );
  let trSc = Sig_com[0][0] + Sig_com[1][1] + Sig_com[2][2];
  let I_com = mat3x3<f32>(
    vec3<f32>(trSc, 0.0, 0.0) - Sig_com[0],
    vec3<f32>(0.0, trSc, 0.0) - Sig_com[1],
    vec3<f32>(0.0, 0.0, trSc) - Sig_com[2]
  );
  let ${mName} = mat4x4<f32>(${four.map((j) => `vec4<f32>(${four.map((k) => `mm${j}_${k}`).join(', ')})`).join(', ')});
`;

  // ---- eval_deform_sweep_fused
  let o = head('eval_deform_sweep_fused(arch_id: u32, mode_group: u32, m_modes: u32, mass: f32, s_cur: vec4<f32>, s_prev: vec4<f32>)', 'DeformSweepKinematics');
  o += `  let s_mid = 0.5 * (s_prev + s_cur);
  let a_cur = map_exp_diag(mode_group, s_cur);
  let a_prev = map_exp_diag(mode_group, s_prev);
  let a_mid = map_exp_diag(mode_group, s_mid);
`;
  o += rows.map((r) => `  var th${r} = ${r < 3 ? `a_cur.${XYZW[r]}` : '0.0'};\n`).join('');
  o += zeros(rows.flatMap((r) => modes.flatMap((k) => [`dc${r}_${k}`, `dp${r}_${k}`, `dm${r}_${k}`])));
  for (const k of modes) {
    o += `  if (m_modes > ${k}u) {
    let info = map_mode_info(mode_group, ${k}u);
    if (info.w < 0.0) {
      let g = info.xyz;
${['c', 'p', 'm'].map((t) => [0, 1, 2].map((r) => `      d${t}${r}_${k} = g.${XYZW[r]} * a_${{ c: 'cur', p: 'prev', m: 'mid' }[t]}.${XYZW[r]};\n`).join('')).join('')}    } else {
      let idx = 3u + u32(info.w);
${rows.filter((r) => r >= 3).map((r) => `      if (idx == ${r}u) { th${r} = s_cur.${XYZW[k]}; dc${r}_${k} = 1.0; dp${r}_${k} = 1.0; dm${r}_${k} = 1.0; }\n`).join('')}    }
  }
`;
  }
  o += `  var y_com = vec3<f32>(0.0);\n` + zeros3(four.map((k) => `ps${k}`));
  for (const a of rows) {
    o += `  if (B > ${a}u) {
    let mu_a = deform_data[base + ${1 + a}u].xyz;
    y_com = y_com + th${a} * mu_a;
${modes.map((k) => `    if (m_modes > ${k}u) { ps${k} = ps${k} + (rho * dc${a}_${k}) * mu_a; }\n`).join('')}  }
`;
  }
  o += `  y_com = y_com / vol;
  var Sig = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
` + zeros3(four.map((k) => `hs${k}`)) + zeros(four.flatMap((j) => four.map((k) => `mm${j}_${k}`))) + zeros(four.flatMap((k) => [`mc${k}`, `mp${k}`]));
  for (const a of rows) {
    o += `  if (B > ${a}u) {
    let ta = th${a};
    {
      let Qaa = deform_Q_mat(base, ${a}u, ${a}u);
      Sig = Sig + (rho * ta * ta) * Qaa;
      let trQ = Qaa[0][0] + Qaa[1][1] + Qaa[2][2];
      let r_tr = rho * trQ;
${modes.map((k) => `      if (m_modes > ${k}u) {
        let d_ck = dc${a}_${k};
        let d_pk = dp${a}_${k};
        let d_mk = dm${a}_${k};
        mc${k} = mc${k} + r_tr * d_ck * d_ck;
        mp${k} = mp${k} + r_tr * d_pk * d_pk;
        if (d_mk != 0.0) {
${modes.map((j) => `          if (m_modes > ${j}u) { mm${j}_${k} = mm${j}_${k} + r_tr * dm${a}_${j} * d_mk; }\n`).join('')}        }
      }
`).join('')}    }
`;
    for (const b of rows.filter((x) => x > a)) {
      o += `    if (B > ${b}u) {
      let Qab = deform_Q_mat(base, ${a}u, ${b}u);
      let tb = th${b};
      Sig = Sig + (rho * ta * tb) * (Qab + transpose(Qab));
      ${qparts}
      let r_tr = rho * trQ;
${modes.map((k) => `      if (m_modes > ${k}u) {
        let dak_c = dc${a}_${k};
        let dbk_c = dc${b}_${k};
        let w_cross = ta * dbk_c - tb * dak_c;
        if (w_cross != 0.0) { hs${k} = hs${k} + (rho * w_cross) * cross_ab; }
        mc${k} = mc${k} + (2.0 * r_tr * dak_c * dbk_c);
        mp${k} = mp${k} + (2.0 * r_tr * dp${a}_${k} * dp${b}_${k});
        let dak_m = dm${a}_${k};
        let dbk_m = dm${b}_${k};
${modes.map((j) => `        if (m_modes > ${j}u) { let sym_m = dm${a}_${j} * dbk_m + dm${b}_${j} * dak_m; mm${j}_${k} = mm${j}_${k} + r_tr * sym_m; }\n`).join('')}      }
`).join('')}    }
`;
    }
    o += `  }\n`;
  }
  o += tail('Mss_mid') + `  return DeformSweepKinematics(
    y_com, I_com,
    ps0, ps1, ps2, ps3,
    hs0, hs1, hs2, hs3,
    Mss_mid,
    vec4<f32>(mc0, mc1, mc2, mc3),
    vec4<f32>(mp0, mp1, mp2, mp3)
  );
}

`;

  // ---- eval_deform_kinematics
  o += head('eval_deform_kinematics(arch_id: u32, mode_group: u32, m_modes: u32, mass: f32, s: vec4<f32>, sdot: vec4<f32>)', 'DeformKinematics');
  o += `  let a_exp = map_exp_diag(mode_group, s);\n`;
  o += rows.map((r) => `  var th${r} = ${r < 3 ? `a_exp.${XYZW[r]}` : '0.0'};\n  var td${r} = 0.0;\n`).join('');
  o += zeros(rows.flatMap((r) => modes.map((k) => `d${r}_${k}`)));
  for (const k of modes) {
    o += `  if (m_modes > ${k}u) {
    let info = map_mode_info(mode_group, ${k}u);
    if (info.w < 0.0) {
      let g = info.xyz;
      let d0 = g.x * a_exp.x;
      let d1 = g.y * a_exp.y;
      let d2 = g.z * a_exp.z;
      d0_${k} = d0;
      d1_${k} = d1;
      d2_${k} = d2;
      td0 = td0 + d0 * sdot.${XYZW[k]};
      td1 = td1 + d1 * sdot.${XYZW[k]};
      td2 = td2 + d2 * sdot.${XYZW[k]};
    } else {
      let idx = 3u + u32(info.w);
${rows.filter((r) => r >= 3).map((r) => `      if (idx == ${r}u) { th${r} = s.${XYZW[k]}; td${r} = sdot.${XYZW[k]}; d${r}_${k} = 1.0; }\n`).join('')}    }
  }
`;
  }
  o += `  var y_com = vec3<f32>(0.0);\n  var ydot_com = vec3<f32>(0.0);\n` + zeros3(four.map((k) => `ps${k}`));
  for (const a of rows) {
    o += `  if (B > ${a}u) {
    let mu_a = deform_data[base + ${1 + a}u].xyz;
    y_com = y_com + th${a} * mu_a;
    ydot_com = ydot_com + td${a} * mu_a;
${modes.map((k) => `    if (m_modes > ${k}u) { ps${k} = ps${k} + (rho * d${a}_${k}) * mu_a; }\n`).join('')}  }
`;
  }
  o += `  y_com = y_com / vol;
  ydot_com = ydot_com / vol;
  var Sig = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
` + zeros3(four.map((k) => `hs${k}`)) + zeros(four.flatMap((j) => four.map((k) => `mm${j}_${k}`)));
  for (const a of rows) {
    o += `  if (B > ${a}u) {
    let ta = th${a};
`;
    for (const b of rows) {
      o += `    if (B > ${b}u) {
      let Qab = deform_Q_mat(base, ${a}u, ${b}u);
      let tb = th${b};
      Sig = Sig + (rho * ta * tb) * Qab;
      ${qparts}
${modes.map((k) => `      if (m_modes > ${k}u) {
        let dbk = d${b}_${k};
        if (dbk != 0.0) {
          hs${k} = hs${k} + (rho * ta * dbk) * cross_ab;
${modes.map((j) => `          if (m_modes > ${j}u) { mm${j}_${k} = mm${j}_${k} + rho * d${a}_${j} * dbk * trQ; }\n`).join('')}        }
      }
`).join('')}    }
`;
    }
    o += `  }\n`;
  }
  o += tail('Mss') + `  var h_com = vec3<f32>(0.0);
${modes.map((k) => `  if (m_modes > ${k}u) {
    let hc_k = hs${k} - cross(y_com, ps${k});
    h_com = h_com + hc_k * sdot.${XYZW[k]};
  }
`).join('')}  return DeformKinematics(
    y_com, ydot_com, I_com, h_com,
    ps0, ps1, ps2, ps3,
    hs0, hs1, hs2, hs3,
    Mss
  );
}

`;
  return o;
}

// y = diag(a) X + t U(X). The three reference-coordinate bases have
// disjoint components. Read only their nonzero moments, including
// all nine entries of the mixed moment integral U X^T.
function twoModeKinematics(linear) {
  const e = 1 - linear;
  const pair = (u, v) => linear === 0 ? `${v}, ${u}` : `${u}, ${v}`;
  return /* wgsl */ `
fn stretch_first(b: u32) -> vec3f {
  return vec3f(deform_data[b+1u].x, deform_data[b+2u].y, deform_data[b+3u].z);
}
fn stretch_second(b: u32) -> vec3f {
  return vec3f(deform_data[b+8u].x, deform_data[b+33u].y, deform_data[b+58u].z);
}
fn field_second(b: u32) -> vec3f {
  return vec3f(deform_data[b+80u].x, deform_data[b+81u].y, deform_data[b+82u].z);
}

fn eval_deform_y_com(arch: u32, mg: u32, modes: u32, s: vec4f) -> vec3f {
  let b = arch * DEFORM_STRIDE;
  let y = map_exp_diag(mg, s) * stretch_first(b) + s[${linear}] * deform_data[b+4u].xyz;
  return y / max(deform_data[b].y, 1e-18);
}

fn eval_deform_mss_diag(arch: u32, mg: u32, modes: u32, mass: f32, s: vec4f) -> vec4f {
  let b = arch * DEFORM_STRIDE;
  let rho = mass / max(deform_data[b].y, 1e-18);
  let da = map_exp_diag(mg, s) * map_mode_info(mg, ${e}u).xyz;
  let me = dot(da * da, rho * stretch_second(b));
  let ml = dot(vec3f(rho), field_second(b));
  return vec4f(${pair('me', 'ml')}, 0, 0);
}

fn eval_deform_sweep_fused(arch: u32, mg: u32, modes: u32, mass: f32, s: vec4f, prev: vec4f) -> DeformSweepKinematics {
  let b = arch * DEFORM_STRIDE;
  let vol = max(deform_data[b].y, 1e-18);
  let rho = mass / vol;
  let g = map_mode_info(mg, ${e}u).xyz;
  let t = s[${linear}];
  let a = map_exp_diag(mg, s);
  let da = a * g;
  let dp = map_exp_diag(mg, prev) * g;
  let dm = map_exp_diag(mg, 0.5 * (s + prev)) * g;
  let mx = stretch_first(b);
  let mu = deform_data[b+4u].xyz;
  let y = (a * mx + t * mu) / vol;
  let pe = rho * da * mx;
  let pl = rho * mu;
  let q = rho * stretch_second(b);
  let u = rho * field_second(b);
  let ux = rho * deform_data[b+71u].xyz;
  let uy = rho * deform_data[b+75u].xyz;
  let uz = rho * deform_data[b+79u].xyz;
  let d = vec3f(ux.x, uy.y, uz.z);
  let upper = vec3f(uy.z, uz.x, ux.y);
  let lower = vec3f(uz.y, ux.z, uy.x);

  // The off-diagonal entries are stored in cyclic order yz, zx, xy.
  let qoff = rho * vec3f(deform_data[b+37u].y, deform_data[b+16u].x, deform_data[b+12u].x);
  let uoff = rho * vec3f(deform_data[b+82u].y, deform_data[b+80u].z, deform_data[b+81u].x);
  let diag = a*a*q + t * (2.0*a*d + t*u) - mass * y*y;
  let mixed = a.yzx * a.zxy * qoff;
  let off = mixed + t * (a.yzx * upper + a.zxy * lower + t*uoff) - mass * y.yzx*y.zxy;
  let inertia = mat3x3f(vec3f(diag.y+diag.z, -off.z, -off.y), vec3f(-off.z, diag.z+diag.x, -off.x),
                        vec3f(-off.y, -off.x, diag.x+diag.y));
  let hl = a.yzx * upper - a.zxy * lower;
  let he = mixed * (g.zxy - g.yzx) - t * (da.yzx * upper - da.zxy * lower);
  let ml = u.x + u.y + u.z;
  let cross_mass = dot(dm, d);
  let m = vec2f(${pair('dot(dm * dm, q)', 'ml')});
  let mid = mat4x4f(vec4f(m.x, cross_mass, 0, 0), vec4f(cross_mass, m.y, 0, 0), vec4f(0), vec4f(0));
  let z = vec3f(0);
  return DeformSweepKinematics(y, inertia, ${pair('pe','pl')}, z,z, ${pair('he','hl')}, z,z, mid,
    vec4f(${pair('dot(da * da, q)', 'ml')}, 0, 0), vec4f(${pair('dot(dp * dp, q)', 'ml')}, 0, 0));
}

fn eval_deform_kinematics(arch: u32, mg: u32, modes: u32, mass: f32, s: vec4f, sd: vec4f) -> DeformKinematics {
  let k = eval_deform_sweep_fused(arch, mg, modes, mass, s, s);
  let momentum = sd.x * k.Ps0 + sd.y * k.Ps1;
  let h = sd.x * k.Hs0 + sd.y * k.Hs1 - cross(k.y_com, momentum);
  let z = vec3f(0);
  return DeformKinematics(k.y_com, momentum / mass, k.I_com, h,
    k.Ps0, k.Ps1, z,z, k.Hs0, k.Hs1, z,z, k.Mss_mid);
}

`;
}

function twoModeElasticity(linear) {
  const exp = 1 - linear;
  return /* wgsl */ `
fn eval_neohookean(arch: u32, group_id: u32, modes: u32, G: f32, lam: f32, s: vec4f,
                    first: u32, stride: u32) -> NeoHookeanEval {
  let base = arch * DEFORM_STRIDE;
  let header = deform_data[base];
  let n = u32(header.z);
  let g = map_mode_info(group_id, ${exp}u).xyz;
  let a = map_exp_diag(group_id, s);
  let t = s[${linear}u];
  let da = a * g;
  let cof_a = a.yzx * a.zxy;
  let j0 = a.x * a.y * a.z;
  let ke = G * dot(da, da);
  // The |D|² term has already been integrated. Count it once per body.
  let kl = select(0.0, G * header.w, first == 0u);
  var sum = vec4f(0, t * kl, 0, kl);
  for (var i = first; i < n; i += stride) {
    let d = deform_data[base + 155u + i];
    let m = deform_data[base + 155u + n + i];
    let j1 = dot(cof_a, d.xyz);
    let j2 = dot(a, m.xyz);
    let J = max(0.05, j0 + t * (j1 + t * (j2 + t * m.w)));
    let cof = cof_a + t * (a.yzx * d.zxy + a.zxy * d.yzx + t * m.xyz);
    let inv = 1.0 / J;
    let logJ = log(J);
    let p = lam * logJ - G;
    let stress = G * (a + t * d.xyz) + p * inv * cof;
    let tr_e = inv * dot(cof, da);
    let tr_l = inv * (j1 + t * (2.0 * j2 + 3.0 * t * m.w));
    let grad_e = dot(stress, da);
    let grad_l = G * dot(a, d.xyz) + p * tr_l;
    let h = max(G + lam * (1.0 - logJ), 0.5 * G);
    let he = max(ke + h * tr_e * tr_e + dot(da * g, stress), 0.25 * ke);
    sum += d.w * vec4f(grad_e, grad_l, he, h * tr_l * tr_l);
  }
  return NeoHookeanEval(vec4f(-sum.${linear ? 'xy' : 'yx'}, 0, 0), vec4f(sum.${linear ? 'zw' : 'wz'}, 0, 0));
}
`;
}

export function deformHelpersWgsl(maxB, maxM, linear = -1, exactTangent = false, freeStretch = false) {
  const common = `const DEFORM_STRIDE: u32 = ${deformStride(linear)}u;\n` + DEFORM_TYPES +
    (freeStretch ? WGSL_STRETCH : '');
  // B = 3 + number of linear modes in the largest basis.
  if (maxB === 3 && maxM === 1) return common + diagonalMode(exactTangent);
  if (linear >= 0) return common + twoModeKinematics(linear) + twoModeElasticity(linear);
  return common + WGSL_DEFORM_HELPERS + GENERAL_ELASTICITY + unrolledDeformWgsl(maxB, maxM);
}
