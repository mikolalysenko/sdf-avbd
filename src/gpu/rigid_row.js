// Three vec4u per rigid contact. The first two are immutable. The third
// holds normal force, two tangent fractions, point z + stiffness, penalty.
// The start and predicted gaps both stay f32. The point is relative to
// a.home, with one shared exponent in the high byte of the second ID.
// A component rounds by at most max(|p|) / 32767. The original choice of
// tangent axis survives quantization of normals near the basis switch.
export const RIGID_STRIDE = 3;

// At most two CSR entries per 48-byte row in a <= 2 GiB binding.
// Reserve five bits above the address for rows with a fixed neighbour.
// Any higher bits count manifolds. When that count wraps we may check
// an extra body for support, but can never exclude a path of degree 1 or 2.
export const WGSL_RIGID_CURSOR = /* wgsl */ `
const CURSOR_BITS = max(22u, 32u - countLeadingZeros(MAX_ADJ_ITEMS));
const_assert CURSOR_BITS <= 27u;
const CURSOR_MASK = (1u << CURSOR_BITS) - 1u;
const MANIFOLD_INC = select(0u, 1u << min(31u, CURSOR_BITS + 5u), CURSOR_BITS < 27u);
`;

export const WGSL_SUPPORT_AXIS = /* wgsl */ `
fn nearest_axis(d: vec3f) -> vec3f {
  let a = abs(d);
  let i = select(select(2u, 1u, a.y > a.z), 0u, a.x > max(a.y, a.z));
  var n = vec3f(0);
  n[i] = sign(d[i]);
  return n;
}

fn support_axis(q: vec4f, up: vec3f) -> vec3f {
  let n = normalize(q_rot(q, nearest_axis(q_rot_inv(q, up))));
  return select(n, up, length(cross(n, up)) < 1e-6);
}
`;

export const WGSL_RIGID_ROW = /* wgsl */ `
// With a large mass contrast, this penalty stays below the heavier
// endpoint's inertial diagonal since m_eff cannot exceed the lighter
// mass. Also use it for rapid shared travel. The sign of sqrt(m_eff)
// carries the bound to every dual, including cache writeback.
const IMPACT_PENALTY_LIMIT = 64.0;

// When the load moves to one corner, a stale penalty can dominate
// inertia. Scale the limit by m_eff / h² at emission and on each dual.
// Short gravity ticks refresh the geometry several times per step.
// Limit the dimensionless multiplier so that adjacent ridges can
// trade pressure before the patch is rebuilt. Swept rows start fresh.
fn rigid_penalty_limit(p: SimParams) -> f32 {
  return select(256., 16., p.counts1.w > 1u);
}

// margin = min(a * closing, cap). Given the padded gap we observe
// closing + margin, so the inverse uses a / (1 + a) with the same cap.
fn rigid_margin(g_ref: f32, gap: f32, size: f32, p: SimParams, inverse: bool) -> f32 {
  let dense = p.counts0.y > 32768u;
  // A speculative raise replaces the impact margin when the row is packed.
  if (g_ref > 0.) { return 0.; }
  // Do not pad the gravity kick of a supported feature. Subtract
  // the same dead band when unpacking a physical gap.
  let fall = select(0., length(p.gravity.xyz) * p.dt * p.dt, p.counts1.w >= 1u);
  let closing = max(0., min(g_ref, 0.) - gap - max(0.005 * size, 1.4 * fall));
  let a = select(0.30, 0.20, dense);
  return min(select(a, a / (1. + a), inverse) * closing, select(0.024, 0.01, dense) * size);
}

fn rigid_normal_code(n: vec3f) -> u32 {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let sign_xy = select(vec2f(-1), vec2f(1), p >= vec2f(0));
  return pack2x16snorm(select(p, (1.0 - abs(p.yx)) * sign_xy, n.z < 0.0));
}

fn rigid_normal(code: u32) -> vec3f {
  let p = unpack2x16snorm(code);
  let z = 1.0 - abs(p.x) - abs(p.y);
  let sign_xy = select(vec2f(-1), vec2f(1), p >= vec2f(0));
  return normalize(vec3f(p + min(z, 0.0) * sign_xy, z));
}

fn rigid_point(b: u32, xy: u32, z_kt: u32) -> vec3f {
  let scale = bitcast<f32>((b >> 24u) << 23u);
  return scale * vec3f(unpack2x16snorm(xy), unpack2x16snorm(z_kt).x);
}

fn rigid_tangent(n: vec3f, b: u32) -> vec3f {
  let axis = select(vec3f(1, 0, 0), vec3f(0, 0, 1), (b & 0x00800000u) != 0u);
  return normalize(cross(n, axis));
}
`;

// Diagnostic output only. The renderer decodes the same data on the GPU.
const snorm = word => Math.max(-1, ((word << 16) >> 16) / 32767);
export function rigidPoint(words, i) {
  const scale = 2 ** ((words[i + 1] >>> 24) - 127);
  const xy = words[i + 4];
  return [snorm(xy) * scale, snorm(xy >>> 16) * scale, snorm(words[i + 10]) * scale];
}

export function rigidNormal(word) {
  const x = snorm(word), y = snorm(word >>> 16);
  const z = 1 - Math.abs(x) - Math.abs(y);
  const a = x + Math.min(0, z) * (x < 0 ? -1 : 1);
  const b = y + Math.min(0, z) * (y < 0 ? -1 : 1);
  const norm = Math.hypot(a, b, z);
  return [a / norm, b / norm, z / norm];
}
