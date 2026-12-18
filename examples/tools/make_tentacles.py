#!/usr/bin/env python3
"""Generate the tentacle example scenes: fields of tentacles that carry, stir and squirm.

usage: python3 examples/tools/make_tentacles.py [OUT_DIR] [NAME...]     (default: examples/, every scene)

A bed of tentacles is ONE body: a signed distance field of one tentacle, repeated on a grid by rounding the point's
coordinates. Its tentacles move because the body's material map has driven modes (see make_locomotion.py), and they
move in a wave because the modes' patterns are plane waves: the product of a profile along the tentacle and a wave
across the bed is a sum of two plane waves,
    sin(q z) cos(k x) = [sin(k x + q z) - sin(k x - q z)] / 2,     sin(q z) sin(k x) = [cos(k x - q z) - cos(k x + q z)] / 2,
so a bed that is still at its roots and sways most at its tips, each tentacle a little later than the one before it,
needs two coordinates and four plane waves per coordinate. The beds here are static bodies: nothing in the format
says a body with driven modes has to be dynamic.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_locomotion import (COMMON_NOTES, PI, crab_body, crab_shape, expr_shape, fenced_floor, mode, num, octopus_body,  # noqa: E402
                             octopus_shape, prog, ring_fence, round_pen, scene, slab, toy_ball, trig, upright_check, wave_modes)


def bed_shape(nx, ny, p, H, R0, R1, sway=0.0):
    """(2 nx + 1) x (2 ny + 1) upright tentacles every p, rooted at z = 0, H tall, tapering from R0 to R1 at a round tip.
    `sway` widens the declared box sideways by as much as the tips will move. The engine's first box for a body,
    before the first step, is this box and takes no account of where the driven coordinates start, and the picture
    is clipped to it: tentacles that start leaning out of it by 60 mm were drawn sliced until Play was pressed."""
    taper = (R0 - R1) / H
    lines = [f"let qx = x - clamp(round(x / {num(p)}), {num(-nx)}, {nx}) * {num(p)}",
             f"let qy = y - clamp(round(y / {num(p)}), {num(-ny)}, {ny}) * {num(p)}",
             f"let h = clamp(z, 0, {num(H)})",
             # the radius shrinks with height, so distance-minus-radius has slope up to 1 + taper: scaled back to a bound
             f"return (hypot(hypot(qx, qy), z - h) - {num(R0)} + {num(taper)} * h) * {num(1.0 / (1.0 + taper))}"]
    return expr_shape(lines, (nx * p + R0 + 0.003 + sway, ny * p + R0 + 0.003 + sway, H + R1 + 0.003))


def sway_modes(k, q, A, B, w, second=(0, 0, 1), direction=1.0, theta0=0.0, axis=(1, 0, 0)):
    """u = sin(q z) [A axis cos(k.X - d theta) + B second sin(k.X - d theta)],   theta = w t + theta0,   k = k * axis.
    second = z: every tip goes round an ellipse in the plane of the wave, and is highest while it moves along +d axis,
    so whatever rests on the tips is carried that way at up to A w. second = the other horizontal axis: every tip
    goes round a horizontal ellipse (a whirl), each a little later than its neighbour along `axis`."""
    N = max(A, B)
    kv = [k * v for v in axis]

    def prod(c, kind):
        kp, km = (kv[0], kv[1], q), (kv[0], kv[1], -q)
        half, neg = [0.5 * v for v in c], [-0.5 * v for v in c]
        if kind == "cos":    # sin(q z) cos(k.X)
            return [trig(half, "sin", kp), trig(neg, "sin", km)]
        return [trig(half, "cos", km), trig(neg, "cos", kp)]    # sin(q z) sin(k.X)

    a1, b1 = [A / N * v for v in axis], [B / N * v for v in second]
    m1 = prod(a1, "cos") + prod(b1, "sin")
    m2 = prod(a1, "sin") + prod([-v for v in b1], "cos")
    return [mode(*m1), mode(*m2)], [prog(N, w, theta0 + 0.5 * PI), prog(direction * N, w, theta0)]


def bed_body(name, pos, shape, modes, coords, mu=0.8, yaw=0.0):
    body = {"name": name, "motion": "static", "shape": shape, "pos": [pos[0], pos[1], 0.0], "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


def anemone_shape(n=10, L=0.16, R0=0.013, R1=0.006, rho0=0.05, z0=0.03, tilt=0.9, k_open=3.0, k_shut=19.0, period=4.0,
                  phase=0.0, disc=0.062, rim=0.016, stalk=0.045, hold=0.0):
    """a sea anemone: a stalk with a round disc on top and n tentacles round its edge that curl shut over the disc
    and open again. This is not a material mode: the tentacles' shape itself depends on time. Each tentacle is an
    arc of a circle, of length L and curvature kap(t), that leaves the disc's edge leaning outward by `tilt` and
    curls inward; the distance to an arc is exact for any curvature, so the curl can be as large as the shape
    allows (here from nearly straight to more than a full half turn). Five arcs of the same curvature, each
    shorter and thicker than the last, are blended into one tapering tentacle.
    kap(t) = k_open + (k_shut - k_open) c(t)^2 with c = (1 - cos(2 pi t / period + phase)) / 2: open for most of the
    cycle, shut briefly (`hold` > 0 flattens the top of the curve: shut for longer).
    The n tentacles are one tentacle seen in n sectors (the angle about the axis, rounded), which is exact because
    the tentacle lies in its sector's mirror plane."""
    sector = 2 * PI / n
    dx, dz = math.sin(tilt), math.cos(tilt)       # the arc's direction at its root, in the (radial, up) plane
    nx, nz = -dz, dx                              # toward the centre of curvature: it curls inward
    w = 2 * PI / period
    lines = [f"let c0 = 0.5 - 0.5 * cos({num(w)} * t + {num(phase)})",
             f"let c1 = clamp(c0 * {num(1.0 + hold)}, 0, 1)",
             f"let kap = {num(k_open)} + {num(k_shut - k_open)} * c1 * c1",
             "let rc = 1 / kap",
             f"let th = atan2(y, x)", f"let tf = th - {num(sector)} * round(th / {num(sector)})",
             "let rr = hypot(x, y)", "let ra = rr * cos(tf)", "let la = rr * sin(tf)",
             f"let ux = ra - {num(rho0)} - {num(nx)} * rc", f"let uz = z - {num(z0)} - {num(nz)} * rc",
             f"let ang = atan2(ux * {num(dx)} + uz * {num(dz)}, 0 - ux * {num(nx)} - uz * {num(nz)})"]
    # the nearest point of the whole arc: the angle about the centre, measured from the arc's middle, clamped to it
    lines += [f"let hw = {num(0.5 * L)} * kap",
              "let wr = ang - hw - 6.2831853 * round((ang - hw) / 6.2831853)",
              "let a0 = clamp(wr, 0 - hw, hw) + hw"]
    stages = 5
    for j in range(stages):
        frac, r = 1.0 - j / stages, R1 + (R0 - R1) * j / (stages - 1)
        # a shorter, thicker arc from the same root: its nearest point is the whole arc's, or its own end
        # (behind the root, inside the disc, this takes the end where the root is nearer: the disc covers that)
        if j:
            lines.append(f"let a{j} = min(a0, {num(frac * L)} * kap)")
        lines += [f"let px{j} = ux + rc * ({num(nx)} * cos(a{j}) - {num(dx)} * sin(a{j}))",
                  f"let pz{j} = uz + rc * ({num(nz)} * cos(a{j}) - {num(dz)} * sin(a{j}))",
                  f"let d{j} = hypot(hypot(px{j}, pz{j}), la) - {num(r)}"]
    arm = "d0"
    for j in range(1, stages):
        arm = f"smin({arm}, d{j}, 0.012)"
    lines += [f"let arm = {arm}",
              f"let top = hypot(max(rr - {num(disc - rim)}, 0), z - {num(z0 - rim + 0.004)}) - {num(rim)}",
              f"let col = hypot(max(rr - {num(stalk - 0.012)}, 0), z - clamp(z, 0, {num(z0 - rim)})) - 0.012",
              "return smin(smin(top, col, 0.012), arm, 0.01)"]
    reach = rho0 + L + R0
    return expr_shape(lines, (reach + 0.003, reach + 0.003, z0 + L + R0 + 0.003))


def dish(name, R, c, mu=0.7, depth=0.012):
    """a round floor that rises toward its rim, z = c r^2: what is pushed outward rolls back"""
    cs = 1.0 / math.sqrt(1.0 + (2 * c * R) ** 2)      # z - h has slope up to sqrt(1 + (2 c R)^2): scaled to a distance bound
    lines = [f"let h = {num(c)} * (x * x + y * y)",
             f"return max(max((z - h) * {num(cs)}, 0 - z - {num(depth)}), hypot(x, y) - {num(R)})"]
    return {"name": name, "motion": "static", "pos": [0.0, 0.0, 0.0], "mu": mu, "shape": expr_shape(lines, (R, R, max(depth, c * R * R)))}


def tentacle_stir(sid="tentacle_stir", duration=12.0, mu=0.7, A=0.06, f=0.6, seed=11, R=0.4, balls=110, c=0.3):
    """nine tall tentacles in a dish of marbles, each tip going round a circle and each column a little later than
    the one before it. The tentacles are rooted 0.12 m under the floor, so at the floor they already sweep a circle
    of half the tips' radius: they push the marbles about, the dish lets the marbles roll back, and four hoops that
    lie round four of the tentacles are swung round."""
    p, H, root, R0, R1 = 0.2, 0.3, 0.12, 0.03, 0.012
    q = 0.9 * PI / (2 * H)
    k = 2 * PI / (8 * p)
    modes, coords = sway_modes(k, q, A, A, 2 * PI * f, second=(0, 1, 0))
    bed = bed_body("tentacles", (0.0, 0.0), "bed", modes, coords, mu=0.5)
    bed["pos"][2] = -root
    rim = c * R * R
    wall = ring_fence("wall", R, wall=0.03, height=0.03)
    wall["pos"][2] = rim + 0.02
    bodies = [slab(half=(R + 1.2, R + 1.2, 0.01), mu=mu, pos=(0.0, 0.0, -0.022)), dish("dish", R + 0.03, c, mu=mu), wall, bed]
    posts = [(i * p, j * p) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    # where each tentacle is at the floor when the scene starts (theta = 0), and how thick it is there
    sweep = A * math.sin(q * root)
    now = [(px + sweep * math.cos(k * px), py + sweep * math.sin(k * px)) for px, py in posts]
    thick = R0 - (R0 - R1) * root / H
    hoops = [0, 8, 2, 6]
    for i, j in enumerate(hoops):
        x, y = now[j]
        # Keep the original scaled norm. math.hypot rounds the last bit
        # differently between Python releases for the two diagonal hoops.
        lo, hi = sorted((abs(x), abs(y)))
        radius = hi * math.sqrt(1.0 + (lo / hi) ** 2) if hi else 0.0
        # a level hoop over a floor that rises outward: it starts clear of the floor under its outer edge (level with
        # the floor under its centre, it started 7 mm inside the dish) and settles onto the slope
        bodies.append({"name": f"hoop_{i + 1}", "motion": "dynamic", "shape": {"type": "torus", "R": 0.05, "r": 0.009},
                       "pos": [x, y, c * (radius + 0.059) ** 2 + 0.01], "density": 400.0, "mu": 0.5})
    rng = random.Random(seed)
    names, placed = [], []
    tries = 0
    while len(names) < balls and tries < 40000:
        tries += 1
        r = rng.uniform(0.013, 0.019)
        th, rad = rng.uniform(0.0, 2 * PI), (R - 0.03) * math.sqrt(rng.uniform(0.0, 1.0))
        x, y = rad * math.cos(th), rad * math.sin(th)
        if any(math.hypot(x - nx, y - ny) < (0.062 + r if j in hoops else thick + r + 0.004) for j, (nx, ny) in enumerate(now)):
            continue
        if any(math.hypot(x - px, y - py) < r + pr + 0.002 for px, py, pr in placed):
            continue
        name = f"marble_{len(names) + 1}"
        names.append(name)
        placed.append((x, y, r))
        bodies.append({"name": name, "motion": "dynamic", "shape": {"type": "sphere", "r": round(r, 4)},
                       "pos": [round(x, 4), round(y, 4), round(c * (x * x + y * y) + r * math.sqrt(1.0 + (2 * c * rad) ** 2) + 0.001, 4)],
                       "density": 500.0, "mu": 0.5})
    # eight starts: the hoops turn 524 to 737 degrees
    checks = [{"label": f"hoop_{i + 1} is swung round: it turns at least 340 degrees clockwise between 1 s and {duration:g} s", "type": "value",
               "body": f"hoop_{i + 1}", "observable": "angle_z", "at": duration, "delta_from": 1.0, "max": -round(math.radians(340.0), 3)}
              for i in range(len(hoops))]
    checks += [{"label": "everything stays inside the dish", "type": "contained", "at": duration,
               "box": [[-R - 0.04, -R - 0.04, -0.01], [R + 0.04, R + 0.04, 0.4]], "max_outside": 0},
              {"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:24", "max": 0.003}]
    return scene(sid, f"Tentacle stir: nine tall tentacles whirl in a dish of {len(names)} marbles and swing four hoops round",
                 bodies, checks, duration, shapes={"bed": bed_shape(1, 1, p, H, R0, R1, sway=A)}, notes=NOTES,
                 demo={"frame_exclude": ["ground"]})


ANEMONES = {
    "big": dict(n=12, L=0.2, R0=0.016, R1=0.007, rho0=0.062, z0=0.04, k_open=2.4, k_shut=15.0, period=5.0, disc=0.076, rim=0.02, stalk=0.055),
    "middle": dict(period=4.0, phase=1.0),
    "small": dict(n=8, L=0.11, R0=0.01, R1=0.005, rho0=0.036, z0=0.024, k_open=4.5, k_shut=27.0, period=3.0, phase=2.0, disc=0.045, rim=0.012,
                  stalk=0.032),
}


def anemone_body(name, pos, shape, mu=0.6):
    return {"name": name, "motion": "static", "shape": shape, "pos": [pos[0], pos[1], 0.0], "mu": mu}


def tentacle_anemones(sid="tentacle_anemones", duration=12.0, mu=0.8):
    """three sea anemones that curl shut and open again, each at its own pace, with a ball on each one's disc and
    one more resting between two of the big one's open tentacles (it rolls in when they curl)"""
    spots = {"big": (-0.2, 0.0), "middle": (0.14, 0.13), "small": (0.17, -0.13)}
    seat = {"big": 0.034, "middle": 0.028, "small": 0.018}
    bodies = fenced_floor(0.5, 0.4, mu=mu)
    checks = []
    for kind, (x, y) in spots.items():
        g = ANEMONES[kind]
        z0 = g.get("z0", 0.03)
        bodies.append(anemone_body(f"anemone_{kind}", (x, y), f"anemone_{kind}"))
        r = seat[kind]
        ball = f"ball_{kind}"
        bodies.append({"name": ball, "motion": "dynamic", "shape": {"type": "sphere", "r": r}, "pos": [x, y, z0 + 0.004 + r + 0.001],
                       "density": 300.0, "mu": 0.6})
        for axis, c in (("x", x), ("y", y)):
            checks.append({"label": f"{ball} is still on its anemone at the end ({axis})", "type": "value", "body": ball,
                           "observable": f"pos.{axis}", "at": duration, "min": round(c - 0.03, 3), "max": round(c + 0.03, 3)})
    # one ball rests between two open tentacles of the big anemone, and one between two of the middle one
    for kind, name, rad, height in (("big", "ball_caught", 0.03, 0.15), ("middle", "ball_caught_2", 0.022, 0.12)):
        x, y = spots[kind]
        n = ANEMONES[kind].get("n", 10)
        th = PI / n
        bodies.append({"name": name, "motion": "dynamic", "shape": {"type": "sphere", "r": rad},
                       "pos": [x + 0.085 * math.cos(th), y + 0.085 * math.sin(th), height], "density": 300.0, "mu": 0.6})
    bodies += [toy_ball("ball_loose_1", (-0.02, -0.22)), toy_ball("ball_loose_2", (0.36, 0.0), r=0.03), toy_ball("ball_loose_3", (-0.38, 0.26), r=0.026)]
    checks.append({"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:6", "max": 0.003})
    return scene(sid, "Sea anemones: tentacles that curl shut over a ball and open again (a shape that depends on time)", bodies, checks,
                 duration, shapes={f"anemone_{k}": anemone_shape(**g) for k, g in ANEMONES.items()},
                 notes=("Each anemone is one static body. Its tentacles are arcs of a circle whose curvature is a function of time, written "
                        "into the signed distance expression itself (the variable t), so they can curl by more than half a turn; the "
                        "engine reads how fast the surface moves from the expression's time derivative. Generated by "
                        "examples/tools/make_tentacles.py. In the live demo, drag a ball over an open anemone and let go."),
                 demo={"frame_exclude": ["ground"]})


def tentacle_shape(L=0.26, R0=0.014, R1=0.006):
    """one loose tentacle: a capsule along x that tapers from R0 at x = -L/2 to R1 at x = +L/2"""
    taper = (R0 - R1) / L
    lines = [f"let u = clamp(x, {num(-0.5 * L)}, {num(0.5 * L)})",
             f"return (hypot(hypot(x - u, y), z) - {num(0.5 * (R0 + R1))} + {num(taper)} * u) * {num(1.0 / (1.0 + taper))}"]
    return expr_shape(lines, (0.5 * L + R0 + 0.003, R0 + 0.003, R0 + 0.003))


def tentacle_body(name, pos, quat=None, f=1.5, a=0.010, b=0.005, lam=0.16, direction=1.0, theta0=0.0, mu=0.7, density=600.0):
    """a tentacle that sidewinds: its wave strides sideways and lifts, as the snake's does in make_locomotion.py"""
    modes, coords = wave_modes(2 * PI / lam, a, b, 2 * PI * f, direction, stride_axis=(0, 1, 0), theta0=theta0)
    body = {"name": name, "motion": "dynamic", "shape": "tentacle", "pos": list(pos), "density": density, "mu": mu,
            "modes": modes, "coords": coords}
    if quat:
        body["quat"] = list(quat)
    return body


def tentacle_tangle(sid="tentacle_tangle", duration=10.0, mu=0.7, count=16, seed=5, R=0.24, f=1.5, a=0.010, b=0.005, every=30):
    """a heap of loose tentacles in a bowl, every one sidewinding: deforming bodies in contact with each other"""
    rng = random.Random(seed)
    bodies = round_pen(R=R, wall=0.03, height=0.05, mu=mu)
    names = []
    per = 4
    for i in range(count):
        layer, j = divmod(i, per)
        yaw = (0.5 * PI if layer % 2 else 0.0) + rng.uniform(-0.1, 0.1)    # 0.3 crossed the ends of neighbours at the start
        off = (j - 0.5 * (per - 1)) * 0.07
        x, y = (off, rng.uniform(-0.02, 0.02)) if layer % 2 else (rng.uniform(-0.02, 0.02), off)
        name = f"tentacle_{i + 1}"
        names.append(name)
        bodies.append(tentacle_body(name, (x, y, 0.03 + 0.045 * layer), quat=[math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
                                    f=f, a=a, b=b, direction=rng.choice((1.0, -1.0)), theta0=rng.uniform(0.0, 2 * PI), mu=mu))
    checks = [{"label": "everything stays inside the bowl", "type": "contained", "at": duration,
               "box": [[-R - 0.04, -R - 0.04, -0.01], [R + 0.04, R + 0.04, 0.4]], "max_outside": 0},
              # no det F check: the wave displaces along y and z as a function of x alone, a shear, so det F is 1
              {"label": "overlap <= 3 mm", "type": "penetration", "frames": f"every:{every}", "max": 0.003}]
    return scene(sid, f"Tentacle tangle: {count} loose tentacles squirm over each other in a bowl", bodies, checks, duration,
                 shapes={"tentacle": tentacle_shape()}, notes=NOTES, demo={"frame_exclude": ["ground"]})


NOTES = ("A bed of tentacles is one body: the signed distance field of one tentacle repeated on a grid, deformed by "
         "driven material modes whose patterns are plane waves, so the tentacles sway in a wave that travels across "
         "the bed. Generated by examples/tools/make_tentacles.py. In the live demo, press on anything loose and drag.")


def tentacle_conveyor(sid="tentacle_conveyor", duration=10.0, mu=0.8, A=0.005, B=0.005, f=2.5, p=0.03, rows=4.0, nx=12, ny=5,
                      H=0.06, R0=0.009, R1=0.006, scale=1.0):
    """a carpet of short tentacles whose tips go round ellipses, each row a little later than the row before: what
    lies on the carpet is carried along at up to A w. The cargo has to be longer than the wave: it then rests on the
    rows that are highest, which are the rows moving forward (cargo shorter than the wave rides it like a boat,
    up and down and nowhere)."""
    q = 0.9 * PI / (2 * H)
    modes, coords = sway_modes(2 * PI / (rows * p), q, A, B, 2 * PI * f)
    half_x, half_y = nx * p + 0.03, ny * p + 0.03
    top = H + R1
    bodies = [slab(half=(half_x + 1.2, half_y + 1.2, 0.01), mu=mu),
              bed_body("carpet", (0.0, 0.0), "bed", modes, coords, mu=mu)]
    # low side rails and an end stop keep the cargo on the carpet
    rail = lambda name, x, y, hx, hy: {"name": name, "motion": "static", "pos": [x, y, 0.5 * (top + 0.03)], "mu": 0.2,
                                       "shape": {"type": "box", "half": [hx, hy, 0.5 * (top + 0.03)], "round": 0.003}}
    bodies += [rail("rail_left", 0.0, half_y + 0.01, half_x + 0.02, 0.01), rail("rail_right", 0.0, -half_y - 0.01, half_x + 0.02, 0.01),
               rail("rail_end", half_x + 0.01, 0.0, 0.01, half_y), rail("rail_start", -half_x - 0.01, 0.0, 0.01, half_y)]
    c = scale
    x0 = -nx * p + 0.1 * c
    cargo = [("plate", {"type": "box", "half": [0.08 * c, 0.05 * c, 0.006], "round": 0.002}, (x0, 0.08 * c, top + B + 0.007), 500.0),
             ("ball", {"type": "sphere", "r": 0.04 * c}, (x0, -0.08 * c, top + B + 0.04 * c + 0.001), 200.0),
             ("ring", {"type": "torus", "R": 0.055 * c, "r": 0.012 * c}, (x0 + 0.2 * c, -0.07 * c, top + B + 0.012 * c + 0.001), 400.0),
             ("block", {"type": "box", "half": [0.045 * c, 0.035 * c, 0.02 * c], "round": 0.005}, (x0 + 0.2 * c, 0.08 * c, top + B + 0.02 * c + 0.001), 400.0)]
    for name, shape, pos, rho in cargo:
        bodies.append({"name": name, "motion": "dynamic", "shape": shape, "pos": list(pos), "density": rho, "mu": 0.6})
    checks = [{"label": f"{name} is carried at least {1e3 * dist:.0f} mm along +x between 1 s and 5 s", "type": "value", "body": name,
               "observable": "pos.x", "at": 5.0, "delta_from": 1.0, "min": dist} for name, dist in (("plate", 0.10), ("ring", 0.11), ("block", 0.08))]    # eight starts: 153 to 240, 171 to 198, 121 to 202 mm
    checks += [{"label": "the cargo is still on the carpet at the end", "type": "contained", "at": duration,
                "box": [[-half_x, -half_y, top - 0.01], [half_x, half_y, top + 0.2]], "max_outside": 0},
               {"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:12", "max": 0.003}]
    n = (2 * nx + 1) * (2 * ny + 1)
    return scene(sid, f"Tentacle conveyor: a carpet of {n} tentacles passes a plate, a ball, a ring and a block along in a wave",
                 bodies, checks, duration, shapes={"bed": bed_shape(nx, ny, p, H, R0, R1)}, notes=NOTES,
                 demo={"frame_exclude": ["ground"]})


def loco_tidepool(sid="loco_tidepool", duration=16.0, mu=0.8, turn=65.0):
    """the scene to play in: an octopus circles a sea anemone one way, two crabs circle them both the other way,
    facing inward, each pushing a light ball, and pebbles and shells lie along the rim to be dragged in.
    Nothing steers a creature back to its circle, so the circles are laid out clear of each other and of everything
    else: the octopus's arms sweep 0.105 to 0.535 m from the anemone's axis (its stalk and disc end at 0.062 m), the
    crabs' claws and backs 0.595 to 0.77 m, and the loose things lie at 0.88 m. With a shell on the octopus's circle
    it was turned inward into the anemone's stalk after 18 s and then walked off into a crab."""
    R = 1.0
    orbit_o, orbit_c, rim = 0.32, 0.72, 0.88
    # the whole layout is turned by `turn` about the anemone, so that neither crab walks behind the demo's control
    # panel (which hides the pool's -x edge) during the scene: they cover 45..135 and 225..315 degrees
    at = lambda r, deg: (r * math.cos(math.radians(deg + turn)), r * math.sin(math.radians(deg + turn)))
    yaw0 = math.radians(turn)
    bodies = round_pen(R=R, mu=mu) + [
        anemone_body("anemone", (0.0, 0.0), "anemone"),
        {"name": "pearl", "motion": "dynamic", "shape": {"type": "sphere", "r": 0.028}, "pos": [0.0, 0.0, 0.063], "density": 300.0, "mu": 0.6},
        # measured alone, over 28 s: the octopus walks a circle of radius 0.1495 m / steer (0.374, 0.325 and 0.290 m
        # at 0.40, 0.46 and 0.517, within 1.3 mm of a circle), a crab one of 0.147 m / steer
        octopus_body("octopus", at(orbit_o, 0.0), steer=0.1495 / orbit_o, yaw=yaw0 + 0.5 * PI, mu=mu),
        crab_body("crab", at(orbit_c, 70.0), steer=-0.147 / orbit_c, yaw=yaw0 + math.radians(70.0) + PI, mu=mu),
        crab_body("crab_2", at(orbit_c, 250.0), steer=-0.147 / orbit_c, yaw=yaw0 + math.radians(250.0) + PI, theta0=0.0, mu=mu)]
    # light balls ahead of the crabs (a crab pushes a light ball along; it climbed onto pebbles that were heavier,
    # and tilted by 12 and 25 degrees); pebbles, shells and a block along the rim, out of everybody's way
    toys = [("ball_1", {"type": "sphere", "r": 0.025}, at(orbit_c, 45.0), 200.0),
            ("ball_2", {"type": "sphere", "r": 0.025}, at(orbit_c, 225.0), 200.0),
            ("pebble_1", {"type": "sphere", "r": 0.02}, at(rim, 10.0), 400.0),
            ("pebble_2", {"type": "sphere", "r": 0.016}, at(rim, 190.0), 400.0),
            ("shell", {"type": "torus", "R": 0.03, "r": 0.009}, at(rim, 160.0), 400.0),
            ("shell_2", {"type": "torus", "R": 0.024, "r": 0.008}, at(rim, 340.0), 400.0),
            ("block", {"type": "box", "half": [0.02, 0.02, 0.02], "round": 0.004}, at(rim, 205.0), 300.0)]
    for name, shape, (x, y), rho in toys:
        h = shape.get("r", 0.02) if shape["type"] != "box" else 0.02
        bodies.append({"name": name, "motion": "dynamic", "shape": shape, "pos": [x, y, h + 0.001], "density": rho, "mu": 0.6})
    names = ("octopus", "crab", "crab_2")
    # limits at about two thirds of what eight starts gave: octopus 85.7 to 87.1 degrees, crabs 85.9 to 87.5, balls 0.94 to
    # 0.96 m, pearl up to 19 mm off the axis (eight more, before crab_2's start was raised by 5 mm: 84.7 to 87.5, 83.9 to 87.4)
    checks = [{"label": "octopus circles the anemone: it turns at least 55 degrees counter-clockwise between 1 s and 15 s", "type": "value",
               "body": "octopus", "observable": "angle_z", "at": 15.0, "delta_from": 1.0, "min": round(math.radians(55.0), 3)}]
    checks += [{"label": f"{n} circles the other way: it turns at least 55 degrees clockwise between 1 s and 15 s", "type": "value",
                "body": n, "observable": "angle_z", "at": 15.0, "delta_from": 1.0, "max": -round(math.radians(55.0), 3)} for n in names[1:]]
    checks += [{"label": "each crab pushes its ball along: both balls are at least 0.6 m from their starts at 15 s", "type": "displaced_count",
                "bodies": ["ball_1", "ball_2"], "at": 15.0, "min_displacement": 0.6, "min": 2}]
    checks += [{"label": f"the pearl is still on the anemone at the end ({axis})", "type": "value", "body": "pearl",
                "observable": f"pos.{axis}", "at": duration, "min": -0.03, "max": 0.03} for axis in ("x", "y")]
    checks += [upright_check(n, 0.1, duration) for n in names]
    checks += [{"label": "everything stays inside the pool", "type": "contained", "at": duration,
                "box": [[-R - 0.04, -R - 0.04, -0.01], [R + 0.04, R + 0.04, 0.4]], "max_outside": 0},
               {"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:60", "max": 0.003},
               {"label": "deformation stays invertible", "type": "min_detF", "frames": "every:6", "min": 0.4}]
    return scene(sid, "Tide pool: an octopus and two crabs circle a sea anemone, with pebbles and shells to push about, all draggable",
                 bodies, checks, duration,
                 shapes={"octopus": octopus_shape(), "crab": crab_shape(), "anemone": anemone_shape(**ANEMONES["middle"])},
                 notes=COMMON_NOTES, demo={"frame_exclude": ["ground"]})


SCENES = {
    "tentacle_conveyor": tentacle_conveyor,
    "tentacle_tangle": tentacle_tangle,
    "tentacle_stir": tentacle_stir,
    "tentacle_anemones": tentacle_anemones,
    "loco_tidepool": loco_tidepool,
}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..")
    names = sys.argv[2:] or list(SCENES)
    os.makedirs(out, exist_ok=True)
    for n in names:
        s = SCENES[n]()
        with open(os.path.join(out, s["id"] + ".json"), "w") as fh:
            json.dump(s, fh, indent=1)
            fh.write("\n")
        print("wrote", s["id"])


if __name__ == "__main__":
    main()
