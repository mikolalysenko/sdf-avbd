// One unconstrained exponential material coordinate. With u = sqrt(M) * sdot,
// its internal kinetic energy is u²/2. For d = mean(sqrt(M0), sqrt(M1))
// use a weighted midpoint step
//
//   d * ds / h = (1-theta) * u0 + theta * u1
//   d * (u1-u0) / h = -F
//
// F interpolates between the discrete gradient dV/ds = (V1-V0)/ds
// and V'(s1), with weight r = 2*theta-1. At a root of the free equation
// the energy change is -r/2 * (u1-u0)² + r * (V1-V0-V'(s1)*ds).
// This vanishes for resolved modes and is nonpositive for convex V.
// AVBD adds contact forces and rigid coupling to the same equation.
export const WGSL_STRETCH = /* wgsl */ `
fn free_stretch(st: BodyStatic) -> bool {
  return (st.info.w & (1u << 29u)) != 0u;
}

// Translation is solved at the current COM. Subtract its contribution
// from the diagonal second moments before contracting with the map.
fn stretch_moments(st: BodyStatic) -> vec3f {
  let b = (st.info.z - 1u) * DEFORM_STRIDE;
  let q = vec3f(deform_data[b+8u].x, deform_data[b+33u].y, deform_data[b+58u].z);
  let c = st.com_mass.xyz;
  return st.com_mass.w * max(q / st.lame_vol.z - c*c, vec3f(0));
}

fn stretch_weights(st: BodyStatic, g: vec3f) -> vec3f {
  return stretch_moments(st) * g * g;
}

fn stretch_mass(w: vec3f, g: vec3f, s: f32) -> f32 {
  return sqrt(max(dot(w, exp(2.0*g*s)), 1e-24));
}

fn stretch_start(st: BodyStatic, g: vec3f, w: vec3f, s0: f32) -> vec2f {
  // Use stiffness and mass at the same strain. An axial compression
  // changes both, even when the local oscillation period barely moves.
  let a = exp(2.0*g*s0);
  let sm0 = sqrt(max(dot(w, a), 1e-24));
  let tr = g.x + g.y + g.z;
  let k = st.lame_vol.z * (2.0*st.lame_vol.x*dot(g*g,a) + st.lame_vol.y*tr*tr) + st.sp_k.x;
  // h times the natural angular frequency. The centered rule resolves
  // a period with ~32 steps, the implicit endpoint damps it below four.
  return vec2f(sm0, smoothstep(0.2, 1.6, params.dt * sqrt(max(k, 0.0)) / sm0));
}

fn stretch_strain(x: vec3f) -> vec3f {
  return select(exp(x)-1.0, x*(1.0+x*(0.5+x/6.0)), abs(x)<vec3f(0.01));
}

// Neo-Hookean force and its tangent. For exp_diag, log(det F) is
// exactly tr(g)*s. Use divided differences of exp and their series near
// zero so tiny displacements and weak springs retain their full force.
fn stretch_gradient(st: BodyStatic, g: vec3f, strain0: vec3f, s0: f32, ds: f32, r: f32) -> vec2f {
  let x = 2.0*g*ds;
  let small = abs(x) < vec3f(0.05);
  let z = select(x, vec3f(1), small);
  let y = exp(x)-1.0;
  let rel = select((y-x)/z, x*(0.5+x*(1./6.+x*(1./24.+x/120.))), small);
  let deriv = select((y-rel)/z, 0.5+x*(1./3.+x*(1./8.+x/30.)), small);
  let endpoint = select(y, x*(1.+x*(0.5+x*(1./6.+x/24.))), small);
  let avg = strain0 + (1.0+strain0)*mix(rel, endpoint, r);
  let slope = (1.0+strain0)*mix(deriv, 1.0+y, r);
  let vg = st.lame_vol.z * st.lame_vol.x;
  let tr = g.x + g.y + g.z;
  let k = st.lame_vol.z * st.lame_vol.y * tr*tr + st.sp_k.x;
  let theta = 0.5 + 0.5*r;
  let f = vg*dot(g,avg) + k*(s0+theta*ds) - st.sp_k.x*st.sp_rest.x;
  return vec2f(f, max(2.0*vg*dot(g*g,slope) + k*theta, 0.0));
}

fn stretch_scale(g: vec3f) -> f32 {
  return 1.0 / max(max(abs(g.x), abs(g.y)), max(abs(g.z), 1e-12));
}
`;

export const WGSL_STRETCH_PREDICT = /* wgsl */ `
fn spin_inertia(d: vec3f, off: vec3f) -> mat3x3f {
  return mat3x3f(vec3f(d.y+d.z, off.z, off.y), vec3f(off.z, d.z+d.x, off.x), vec3f(off.y, off.x, d.x+d.y));
}

fn spin_cross(x: vec3f) -> mat3x3f {
  return mat3x3f(vec3f(0,x.z,-x.y), vec3f(-x.z,0,x.x), vec3f(x.y,-x.x,0));
}

// The body momentum ell rotates opposite to the material frame. Its
// midpoint m satisfies m - ell = m cross (c + B*m). The Cayley turn
// rotates ell into 2*m-ell, conserving spatial momentum even at large
// angles. Return zero to request subdivision on a failed Newton solve.
fn spin_turn(ell: vec3f, c: vec3f, B: mat3x3f) -> vec4f {
  let id = mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1));
  let tol = 4e-14*dot(ell,ell);
  var m = ell;
  for (var i = 0u; i < 6u; i++) {
    let x = c + B*m;
    let res = (ell-m) + cross(m,x);
    if (dot(res,res) <= tol) { return q_norm(vec4f(1,x)); }
    m += sdp_inv3(id + spin_cross(x) - spin_cross(m)*B) * res;
  }
  return vec4f(0);
}

struct SpinWork {
  turn: vec4f,
  gradient: f32,
};

// After completing the square in the kinetic energy, the angular
// velocity is A*(ell-H*sdot), where A is inverse inertia. The change
// of 0.5*ell' A ell over a turn, divided by ds, is the centrifugal
// term in the discrete gradient. Use A1-A0 = -A1*(I1-I0)*A0 and
// the midpoint equation above to avoid dividing by small ds.
fn spin_work(l0: vec3f, A0: mat3x3f, A1: mat3x3f, dI: mat3x3f, ah: vec3f, ds: f32) -> SpinWork {
  let l2 = dot(l0,l0);
  if (l2 == 0.0) { return SpinWork(q_norm(vec4f(1, -0.5*ds*ah)), 0.0); }
  let h = params.dt;
  for (var count = 1u; count <= 8u; count *= 2u) {
    let frac = 1.0 / f32(count);
    var q = vec4f(1,0,0,0);
    var ell = l0;
    var w = A0*ell;
    var work = 0.0;
    for (var j = 1u; j <= count; j++) {
      let A = A0 + (frac*f32(j))*(A1-A0);
      let c = frac*(0.25*h*(w-A*ell) - 0.5*ds*ah);
      let dq = spin_turn(ell, c, (0.5*frac*h)*A);
      if (dq.x == 0.0) { break; }
      q = q_norm(q_mul(q, dq));
      let next = q_rot_inv(q, l0);
      let wn = A*next;
      work += -0.5*dot(A1*next, dI*(A0*ell)) + 0.25*dot(ah, cross(ell+next, w+wn));
      if (j == count) { return SpinWork(q, frac*work); }
      w = wn;
      ell = next;
    }
  }
  // Unresolved precession. Keep the rotation about spatial momentum
  // and its exact work, with no change of body momentum in this turn.
  let half = 0.25*h*dot(l0,(A0+A1)*l0)*inverseSqrt(l2);
  let q = vec4f(cos(half), l0*(sin(half)*inverseSqrt(l2)));
  return SpinWork(q, -0.5*dot(A1*l0, dI*(A0*l0)));
}

fn spin_divided_exp(g: vec3f, ds: f32) -> vec3f {
  let x = g*ds;
  return select((exp(x)-1.0)/select(ds, 1.0, ds == 0.0), g*(1.0+x*(0.5+x*(1./6.+x/24.))), abs(x)<vec3f(0.04));
}

struct StretchStep {
  s: f32,
  v: f32,
  inertial: f32,
  turn: vec4f,
};

// Return the unconstrained predictor (coordinate, rate). Bracket the
// root and limit Newton travel in log stretch, independent of the units
// of the coordinate. A stop removes the incident modal velocity.
fn predict_stretch(st: BodyStatic, g: vec3f, s0: f32, v0: f32,
                   dk: DeformKinematics, l0: vec3f, unit: f32) -> StretchStep {
  let moments = stretch_moments(st);
  let w = moments*g*g;
  let start = stretch_start(st, g, w, s0);
  // Eliminate angular velocity at fixed spatial angular momentum.
  // The reduced shape inertia is Mss - H' inv(I) H.
  let A0 = sdp_inv3(dk.I_com*unit)*unit;
  let h0 = dk.Hs0 - cross(dk.y_com, dk.Ps0);
  let ah0 = A0*h0;
  let sm0 = sqrt(max(start.x*start.x-dot(h0,ah0), 1e-24));
  let d0 = moments*exp(2.0*g*s0);
  let off = vec3f(dk.I_com[1][2], dk.I_com[0][2], dk.I_com[0][1]);
  let mixed = g.yzx+g.zxy;
  let u0 = sm0*v0;
  let r = start.y;
  let theta = 0.5 + 0.5*r;
  let strain0 = stretch_strain(2.0*g*s0);
  let scale = stretch_scale(g);
  let h = params.dt;
  let a = st.s_min.x - s0;
  let b = st.s_max.x - s0;
  var lo = a;
  var hi = b;
  var ds = clamp(clamp(h*v0, -0.75*scale, 0.75*scale), a, b);
  var best = StretchStep(s0, v0, h*v0, vec4f(1,0,0,0));
  var prev_ds = 0.0;
  var prev_work = 0.0;
  for (var i = 0u; i < 20u; i++) {
    let ms = w*exp(2.0*g*(s0+ds));
    let e = exp(mixed*ds);
    let I1 = spin_inertia(d0*exp(2.0*g*ds), off*e);
    let A1 = sdp_inv3(I1*unit)*unit;
    let h1 = h0*e;
    let ah1 = A1*h1;
    let sm1 = sqrt(max(ms.x+ms.y+ms.z-dot(h1,ah1), 1e-24));
    let d = 0.5*(sm0+sm1);
    let dI = spin_inertia(d0*spin_divided_exp(2.0*g,ds), off*spin_divided_exp(mixed,ds));
    let rot = spin_work(l0, A0, A1, dI, 0.5*(ah0+ah1), ds);
    let fk = stretch_gradient(st, g, strain0, s0, ds, r);
    let f = fk.x+rot.gradient;
    let j = d*params.inv_dt*params.inv_dt/theta;
    let res = j*(d*ds-h*u0) + f;
    // Restore the full mass for the coupled AVBD block and carry
    // the angular work in its inertial target. The two residuals
    // then agree at the free prediction, even at a stop.
    let full = 0.5*(start.x + sqrt(max(ms.x+ms.y+ms.z, 1e-24)));
    let inertial = (full*ds - (d*(d*ds-h*u0) + theta*h*h*rot.gradient)/full)/start.x;
    if (ds <= a && res >= 0.0) { return StretchStep(st.s_min.x, 0.0, inertial, rot.turn); }
    if (ds >= b && res <= 0.0) { return StretchStep(st.s_max.x, 0.0, inertial, rot.turn); }
    if (res < 0.0) { lo = ds; } else { hi = ds; }
    let base = j*d + fk.y;
    var slope = base;
    if (i > 0u && abs(ds-prev_ds) > 1e-7*scale) {
      slope = max(0.2*base, base + (rot.gradient-prev_work)/(ds-prev_ds));
    }
    prev_ds = ds;
    prev_work = rot.gradient;
    let dd = 0.5*dot(ms,g)/sm1;
    let delta = res / max(0.2*slope, slope + j*dd*(2.0*ds-h*u0/d));
    var next = ds - clamp(delta, -scale, scale);
    if (next < lo) { next = select(0.5*(lo+ds), lo, lo == a); }
    if (next > hi) { next = select(0.5*(hi+ds), hi, hi == b); }
    let u1 = (d*ds*params.inv_dt - (1.0-theta)*u0) / theta;
    let s1 = clamp(s0+ds, st.s_min.x, st.s_max.x);
    if (abs(res) <= base*max(1e-9*scale, 4e-7*abs(ds))) {
      // In the resolved regime the impulse avoids cancellation in ds.
      // Very stiff forces instead amplify residual error in the impulse.
      return StretchStep(s1, select(u1, u0-h*f/d, r == 0.0) / sm1, inertial, rot.turn);
    }
    // An inexact root contributes res*ds to the energy balance.
    if (res*ds <= 0.0) { best = StretchStep(s1, u1/sm1, inertial, rot.turn); }
    if (next == ds) { break; }
    ds = next;
  }
  return best;
}
`;
