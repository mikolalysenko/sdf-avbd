#!/usr/bin/env python3
"""Generate the locomotion example scenes (bodies that move themselves by changing shape).

usage: python3 examples/tools/make_locomotion.py [OUT_DIR] [NAME...]     (default: examples/, every scene)

Every creature is ONE dynamic body. Its signed distance field is deformed by up to four material
modes (`modes` of type `linear`), and each mode's coordinate is `driven`: it follows a program
`s(t) = s0 + amp (sin(omega t + phase) - sin(phase))`. Nothing pushes the body's pose. The only
thing that moves a creature is contact: where the body touches the ground its material moves
backward, static friction holds that material, and the body goes the other way.

Two rules follow from the scene format (four coordinates per body, one sine per coordinate):

* a gait is at most two quadrature pairs of modes: one pair moves material along the body
  ("stride"), the other moves it up and down ("lift");
* which part of the body is at which phase of the gait is written into the modes' spatial
  patterns: a travelling wave `cos(k x - omega t) = cos(k x) cos(omega t) + sin(k x) sin(omega t)`
  needs the two patterns `cos(k x)` and `sin(k x)`; legs in two groups that alternate need one
  pattern that is +1 on one group and -1 on the other.

Mode patterns are dimensionless with magnitude <= 1 on the body, so a coordinate's value is the
displacement in metres (the engine pads a body's bounding box by 1.25 |s| per linear mode).
Keep the deformation gradient mild (|s| times the pattern's gradient below about 0.25): the
contact search assumes the deformed field's slope stays within 35 % of the rest field's.
"""
import json
import math
import os
import random
import sys

PI = math.pi
DT = 1.0 / 240.0


def prog(amp, w, psi=0.0):
    """driven coordinate following amp * sin(w t + psi)"""
    return {"role": "driven", "s0": amp * math.sin(psi), "program": {"amp": amp, "omega": w, "phase": psi}}


def num(v):
    """number as expr text (negative numbers in parentheses)"""
    t = f"{v:.8g}"
    return f"({t})" if v < 0 else t


def seg_lets(tag, p, a, b):
    """expr statements defining d<tag> = distance from the point p (three expr texts) to the segment a -> b"""
    e = [b[i] - a[i] for i in range(3)]
    ee = sum(c * c for c in e)
    dot = " + ".join(f"({p[i]} - {num(a[i])}) * {num(e[i])}" for i in range(3) if e[i] != 0.0)
    comp = [f"{p[i]} - {num(a[i])} - t{tag} * {num(e[i])}" if e[i] != 0.0 else f"{p[i]} - {num(a[i])}" for i in range(3)]
    return [f"let t{tag} = clamp(({dot}) / {num(ee)}, 0, 1)",
            f"let d{tag} = hypot(hypot({comp[0]}, {comp[1]}), {comp[2]})"]


def expr_shape(lines, bounds, lipschitz=1.0):
    return {"type": "expr", "bounds": [round(v, 5) for v in bounds], "lipschitz": lipschitz, "expr": "; ".join(lines)}


def foot_gait(feet, phases, a, b, w, radius, theta0=0.5 * PI, steer=None, stride=(1, 0, 0), turn=0.0):
    """Modes and programs that move each foot i (a bump of the given radius around feet[i]) on the ellipse
         x_i = -a sin(theta - phases[i]),   z_i = -b cos(theta - phases[i]),   theta = w t + theta0,
    so a foot is low, and moving backward, for half of each cycle. Two modes if every phase is 0 or pi (two groups of
    legs that alternate), four otherwise. `steer` = per-foot factors: one more mode that lengthens the stride of the
    feet with factor +1 and shortens it for -1 by the fraction steer_gain (the coordinate is returned last).
    `stride` = the body axis the feet stroke along (x; a crab's is y: it walks sideways).
    `turn` = g: one more mode in which every foot also strokes around the body's centre, by g a at the outermost
    foot, so the body turns counter-clockwise as it walks, on a circle of radius about (outermost foot's distance) / g.
    Unlike `steer` it asks no foot to slide, wherever the feet are (a crab's feet are further out to the sides than
    fore and aft: with a longer stride in front and a shorter one behind they mostly held each other back)."""
    cs = [math.cos(ph) for ph in phases]
    sn = [math.sin(ph) for ph in phases]
    two = all(abs(v) < 1e-9 for v in sn)

    def pattern(axis, coef):
        return mode(*[poly([axis[k] * coef[i] for k in range(3)], (0, 0, 0), bump=feet[i], radius=radius)
                      for i in range(len(feet)) if abs(coef[i]) > 1e-9])

    X, Z = tuple(stride), (0, 0, 1)
    # x_i = -a sin(theta) cos(ph_i) + a cos(theta) sin(ph_i);  z_i = -b cos(theta) cos(ph_i) - b sin(theta) sin(ph_i)
    modes = [pattern(X, cs), pattern(Z, cs)]
    coords = [prog(-a, w, theta0), prog(-b, w, theta0 + 0.5 * PI)]
    if not two:
        modes += [pattern(X, sn), pattern(Z, sn)]
        coords += [prog(a, w, theta0 + 0.5 * PI), prog(-b, w, theta0)]
    if steer is not None:
        factors, gain = steer
        if not two:
            raise ValueError("steering needs a two-group gait (four coordinates per body)")
        modes.append(pattern(X, [cs[i] * factors[i] for i in range(len(feet))]))
        coords.append(prog(-a * gain, w, theta0))
    if turn:
        if not two:
            raise ValueError("turning needs a two-group gait (four coordinates per body)")
        rmax = max(math.hypot(p[0], p[1]) for p in feet)
        modes.append(mode(*[poly([-feet[i][1] / rmax * cs[i], feet[i][0] / rmax * cs[i], 0.0], (0, 0, 0), bump=feet[i], radius=radius)
                            for i in range(len(feet))]))
        coords.append(prog(-abs(a) * turn, w, theta0))
    return modes, coords


def trig(c, kind, k, phase=0.0, bump=None, radius=None):
    t = {"c": list(c), "trig": kind, "k": list(k)}
    if phase:
        t["phase"] = phase
    if bump is not None:
        t["bump"] = list(bump)
        t["radius"] = radius
    return t


def poly(c, pw, bump=None, radius=None):
    t = {"c": list(c), "pow": list(pw)}
    if bump is not None:
        t["bump"] = list(bump)
        t["radius"] = radius
    return t


def mode(*terms):
    return {"type": "linear", "terms": list(terms)}


def slab(half=(0.8, 0.3, 0.01), mu=0.8, name="ground", pos=None):
    return {"name": name, "motion": "static", "shape": {"type": "box", "half": list(half)},
            "pos": list(pos) if pos else [0.0, 0.0, -half[2]], "mu": mu}


def scene(sid, title, bodies, checks, duration, shapes=None, notes=None, demo=None, dt=DT):
    s = {"format": "sdp-scenario-2", "id": sid, "title": title, "dt": dt, "duration": duration,
         "output_hz": 60, "gravity": [0.0, 0.0, -9.81]}
    if notes:
        s["notes"] = notes
    if demo:
        s["demo"] = demo
    s["shapes"] = shapes or {}
    s["bodies"] = bodies
    s["checks"] = checks
    return s


def about_face(sc):
    """the scene turned by half a turn about z: the same scene, with its creatures starting on the +x side and heading
    for -x. The demo's camera looks from the -y side and its control panel covers the left of the picture; creatures
    that start at -x in the near lanes start underneath it (in the walkers' scene the runner and the bounder did)."""
    for b in sc["bodies"]:
        assert "vel" not in b and "omega" not in b
        b["pos"] = [0.0 - b["pos"][0], 0.0 - b["pos"][1], b["pos"][2]]
        shape = b["shape"] if isinstance(b["shape"], dict) else {}
        if shape.get("type") in ("box", "sphere") and "quat" not in b:
            continue    # the same under half a turn
        w, x, y, z = b.get("quat", [1.0, 0.0, 0.0, 0.0])
        b["quat"] = [0.0 - z, 0.0 - y, x, w]    # (0, 0, 0, 1) * q
    for c in sc["checks"]:
        assert c["type"] != "contained" and c.get("observable", "") not in ("com.y", "pos.y", "pos.x")
        if c.get("observable") == "com.x":
            assert "target" not in c and "max" not in c
            c["max"] = 0.0 - c.pop("min")
            c["label"] = c["label"].replace("along +x", "along -x")
    return sc


# ----------------------------------------------------------------------------------------------
# legged walkers: a trunk, a head, and legs whose feet are moved by bump modes
# ----------------------------------------------------------------------------------------------
HEX = dict(Lt=0.085, R=0.028, X=0.07, hip=(0.0, 0.02, 0.0), knee=(0.0, 0.065, 0.022), foot=(0.0, 0.085, -0.07),
           rl=0.011, k=0.012, head=(0.118, 0.0, 0.012), rh=0.03, bump=0.06)


def hexapod_shape(g=HEX):
    lines = ["let ay = abs(y)",
             f"let xc = x - {num(g['X'])} * clamp(round(x / {num(g['X'])}), -1, 1)",
             f"let trunk = hypot(hypot(x - clamp(x, {num(-g['Lt'])}, {num(g['Lt'])}), y), z) - {num(g['R'])}",
             f"let head = hypot(hypot(x - {num(g['head'][0])}, y), z - {num(g['head'][2])}) - {num(g['rh'])}"]
    lines += seg_lets("a", ("xc", "ay", "z"), g["hip"], g["knee"])
    lines += seg_lets("b", ("xc", "ay", "z"), g["knee"], g["foot"])
    lines.append(f"return smin(smin(trunk, head, 0.015), min(da, db) - {num(g['rl'])}, {num(g['k'])})")
    bx = max(g["Lt"] + g["R"], g["head"][0] + g["rh"], g["X"] + g["rl"]) + 0.003
    by = g["foot"][1] + g["rl"] + 0.003
    bz = max(-g["foot"][2] + g["rl"], g["knee"][2] + g["rl"], g["head"][2] + g["rh"]) + 0.003
    return expr_shape(lines, (bx, by, bz))


def hexapod_feet(g=HEX):
    """feet (body frame), tripod phases (front-left, middle-right, rear-left step together) and sides (+1 = left)"""
    feet, phases, sides = [], [], []
    for i in (1, 0, -1):
        for side in (1, -1):
            feet.append((i * g["X"], side * g["foot"][1], g["foot"][2]))
            phases.append(0.0 if (i != 0) == (side > 0) else PI)
            sides.append(float(side))
    return feet, phases, sides


def hexapod_body(name, pos, f=2.0, a=0.010, b=0.005, steer=0.0, yaw=0.0, mu=0.8, density=500.0, theta0=0.5 * PI, g=HEX):
    feet, phases, sides = hexapod_feet(g)
    modes, coords = foot_gait(feet, phases, a, b, 2 * PI * f, g["bump"], theta0=theta0, steer=(sides, steer) if steer else None)
    body = {"name": name, "motion": "dynamic", "shape": "hexapod",
            "pos": [pos[0], pos[1], -g["foot"][2] + g["rl"] + 0.0008], "density": density, "mu": mu,
            "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


QUAD = dict(Lt=0.07, R=0.03, X=0.06, hip=(0.0, 0.03, -0.005), foot=(0.0, 0.05, -0.075), rl=0.012, rp=0.016,
            k=0.012, neck=(0.07, 0.0, 0.012), head=(0.118, 0.0, 0.04), rh=0.028, rn=0.017,
            tail0=(-0.08, 0.0, 0.015), tail1=(-0.135, 0.0, 0.05), rt=0.008, bump=0.06)
QUAD_GAITS = {  # phase of (front-left, front-right, hind-left, hind-right)
    "trot": (0.0, PI, PI, 0.0),          # diagonal pairs
    "bound": (0.0, 0.0, PI, PI),         # front pair, hind pair
    "pace": (0.0, PI, 0.0, PI),          # left pair, right pair
    "walk": (0.5 * PI, 1.5 * PI, 0.0, PI),   # hind-left, front-left, hind-right, front-right in turn (four coordinates)
}


def quadruped_shape(g=QUAD):
    lines = ["let ay = abs(y)", f"let xc = abs(x) - {num(g['X'])}",
             f"let trunk = hypot(hypot(x - clamp(x, {num(-g['Lt'])}, {num(g['Lt'])}), y), z) - {num(g['R'])}"]
    lines += seg_lets("l", ("xc", "ay", "z"), g["hip"], g["foot"])
    f = g["foot"]
    lines.append(f"let paw = hypot(hypot(xc, ay - {num(f[1])}), z - {num(f[2])}) - {num(g['rp'])}")
    lines += seg_lets("n", ("x", "y", "z"), g["neck"], g["head"])
    h = g["head"]
    lines.append(f"let head = hypot(hypot(x - {num(h[0])}, y), z - {num(h[2])}) - {num(g['rh'])}")
    lines += seg_lets("t", ("x", "y", "z"), g["tail0"], g["tail1"])
    lines.append(f"let top = smin(smin(trunk, min(dn - {num(g['rn'])}, head), 0.012), dt - {num(g['rt'])}, 0.008)")
    lines.append(f"return smin(top, min(dl - {num(g['rl'])}, paw), {num(g['k'])})")
    bx = max(h[0] + g["rh"], -g["tail1"][0] + g["rt"]) + 0.003
    by = f[1] + g["rp"] + 0.003
    bz = max(-f[2] + g["rp"], h[2] + g["rh"], g["tail1"][2] + g["rt"]) + 0.003
    return expr_shape(lines, (bx, by, bz))


def quadruped_body(name, pos, gait="trot", f=2.5, a=0.010, b=0.005, steer=0.0, yaw=0.0, mu=0.8, density=500.0,
                   theta0=0.5 * PI, g=QUAD):
    X, fy, fz = g["X"], g["foot"][1], g["foot"][2]
    feet = [(X, fy, fz), (X, -fy, fz), (-X, fy, fz), (-X, -fy, fz)]
    modes, coords = foot_gait(feet, QUAD_GAITS[gait], a, b, 2 * PI * f, g["bump"], theta0=theta0,
                              steer=((1.0, -1.0, 1.0, -1.0), steer) if steer else None)
    body = {"name": name, "motion": "dynamic", "shape": "quadruped",
            "pos": [pos[0], pos[1], -fz + g["rp"] + 0.0008], "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


def segmented_shape(N, p, r, k, sy=1.0, legs=None, head=None, trunk=None, wide=0.0):
    """N balls of radius r every p along x (the two nearest are smooth-min'd; past an end ball's centre the second
    nearest is its inner neighbour), flattened by sy in y (sy < 1 = wider).
    wide = half-width of a flat middle strip: each ball is swept sideways by +-wide, which gives the body a flat belly.
    legs = dict(hip, knee|None, foot, r, first, last): a mirrored leg pair under each ball first..last.
    head = (x, z, r): one more ball. trunk = (half_length, radius): a capsule along x instead of the balls."""
    half = 0.5 * N
    cmin, cmax = (0.5 - half) * p, (N - 0.5 - half) * p
    lines = [f"let u = clamp(floor(x / {num(p)} + {num(half)}), 0, {N - 1})",
             f"let c1 = (u + 0.5 - {num(half)}) * {num(p)}",
             f"let side = 1 - 2 * floor(1.5 - (x / {num(p)} + {num(half)} - u))",
             f"let cn = c1 + side * {num(p)}",
             f"let c2 = 2 * clamp(cn, {num(cmin)}, {num(cmax)}) - cn",
             f"let yy = max(abs(y) - {num(wide)}, 0) * {num(sy)}"]
    if trunk:
        lines.append(f"let body = hypot(hypot(x - clamp(x, {num(-trunk[0])}, {num(trunk[0])}), yy), z) - {num(trunk[1])}")
    else:
        lines += [f"let b1 = hypot(hypot(x - c1, yy), z) - {num(r)}",
                  f"let b2 = hypot(hypot(x - c2, yy), z) - {num(r)}",
                  f"let body = smin(b1, b2, {num(k)})"]
    out = "body"
    if head:
        lines.append(f"let head = hypot(hypot(x - {num(head[0])}, yy), z - {num(head[1])}) - {num(head[2])}")
        lines.append(f"let bh = smin(body, head, {num(k)})")
        out = "bh"
    if legs:
        lines.append("let ay = abs(y)")
        lines.append(f"let xl = x - (clamp(u, {legs['first']}, {legs['last']}) + 0.5 - {num(half)}) * {num(p)}")
        if legs.get("knee"):
            lines += seg_lets("a", ("xl", "ay", "z"), legs["hip"], legs["knee"])
            lines += seg_lets("b", ("xl", "ay", "z"), legs["knee"], legs["foot"])
            dleg = "min(da, db)"
        else:
            lines += seg_lets("a", ("xl", "ay", "z"), legs["hip"], legs["foot"])
            dleg = "da"
        lines.append(f"let leg = {dleg} - {num(legs['r'])}")
        lines.append(f"return smin({out}, leg, {num(legs.get('k', 0.5 * legs['r']))})")
    else:
        lines.append(f"return {out}")
    xs = [cmax + r, trunk[0] + trunk[1] if trunk else 0.0, (head[0] + head[2]) if head else 0.0]
    ys = [(trunk[1] if trunk else r) / sy + wide, (legs["foot"][1] + legs["r"]) if legs else 0.0,
          (legs["knee"][1] + legs["r"]) if legs and legs.get("knee") else 0.0]
    zs = [trunk[1] if trunk else r, (head[1] + head[2]) if head else 0.0, (-legs["foot"][2] + legs["r"]) if legs else 0.0,
          (legs["knee"][2] + legs["r"]) if legs and legs.get("knee") else 0.0]
    return expr_shape(lines, (max(xs) + 0.003, max(ys) + 0.003, max(zs) + 0.003))


def wave_modes(K, a, b, w, direction=1.0, stride_axis=(1, 0, 0), lift_axis=(0, 0, 1), side_window=None, theta0=0.0,
               taper=None):
    """travelling wave u_stride = a cos(K x - d theta), u_lift = b sin(K x - d theta), theta = w t + theta0.
    A body resting on its lowest material travels along +d * stride_axis at about a * w.
    side_window = kappa: the wave is multiplied by sin^2(kappa y / 2), which is 0 on the body's axis and 1 at
    |y| = pi / kappa (the feet of legs that stick out sideways), so the trunk stays still while the legs stroke. The
    product is written as three plane waves per mode, cos(Kx) (1 - cos(kappa y)) / 2 = cos(Kx) / 2 - cos(Kx + kappa y) / 4
    - cos(Kx - kappa y) / 4, so the map stays bounded and invertible everywhere in space."""
    d = direction

    def pattern(axis, kind):
        if taper is not None and axis is stride_axis:
            # taper = (c, kappa): the stride is multiplied by (1 + c sin(kappa x)) / (1 + c), so one end of the body
            # strides further than the other and the body turns as it goes. Written as plane waves again:
            # cos(Kx) sin(kx) = (sin((K + k) x) - sin((K - k) x)) / 2, sin(Kx) sin(kx) = (cos((K - k) x) - cos((K + k) x)) / 2
            c, kap = taper
            n = 1.0 / (1.0 + abs(c))
            side = "sin" if kind == "cos" else "cos"
            sg = 1.0 if kind == "cos" else -1.0
            return mode(trig([n * v for v in axis], kind, (K, 0, 0)),
                        trig([0.5 * sg * c * n * v for v in axis], side, (K + kap, 0, 0)),
                        trig([-0.5 * sg * c * n * v for v in axis], side, (K - kap, 0, 0)))
        if side_window is None:
            return mode(trig(axis, kind, (K, 0, 0)))
        half = [0.5 * v for v in axis]
        quarter = [-0.25 * v for v in axis]
        return mode(trig(half, kind, (K, 0, 0)), trig(quarter, kind, (K, side_window, 0)), trig(quarter, kind, (K, -side_window, 0)))

    modes = [pattern(stride_axis, "cos"), pattern(stride_axis, "sin"), pattern(lift_axis, "cos"), pattern(lift_axis, "sin")]
    # a cos(Kx - d th) = a cos(Kx) cos(th) + d a sin(Kx) sin(th);  b sin(Kx - d th) = b sin(Kx) cos(th) - d b cos(Kx) sin(th)
    coords = [prog(a, w, theta0 + 0.5 * PI), prog(d * a, w, theta0), prog(-d * b, w, theta0), prog(b, w, theta0 + 0.5 * PI)]
    return modes, coords


WORM = dict(N=12, p=0.022, r=0.015, k=0.008, sy=1.0, wide=0.011)


def worm_body(name, pos, f=2.0, a=0.0045, b=0.004, waves=2.0, direction=1.0, yaw=0.0, mu=0.8, density=600.0, g=WORM):
    lam = g["N"] * g["p"] / waves
    modes, coords = wave_modes(2 * PI / lam, a, b, 2 * PI * f, direction)
    body = {"name": name, "motion": "dynamic", "shape": "worm", "pos": [pos[0], pos[1], g["r"] + b + 0.0008],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


def worm_shape(g=WORM):
    return segmented_shape(g["N"], g["p"], g["r"], g["k"], sy=g["sy"], wide=g["wide"])


CATERPILLAR = dict(N=9, p=0.026, r=0.02, k=0.01, sy=0.85, head=(0.118, 0.006, 0.025),
                   legs=dict(hip=(0.0, 0.012, -0.012), knee=None, foot=(0.0, 0.026, -0.034), r=0.0065, first=1, last=7, k=0.006))


def caterpillar_shape(g=CATERPILLAR):
    return segmented_shape(g["N"], g["p"], g["r"], g["k"], sy=g["sy"], legs=g["legs"], head=g["head"])


def caterpillar_body(name, pos, f=1.5, a=0.006, b=0.007, waves=1.5, direction=1.0, yaw=0.0, mu=0.8, density=600.0, g=CATERPILLAR):
    lam = g["N"] * g["p"] / waves
    modes, coords = wave_modes(2 * PI / lam, a, b, 2 * PI * f, direction)
    z0 = -g["legs"]["foot"][2] + g["legs"]["r"] + b + 0.0008
    body = {"name": name, "motion": "dynamic", "shape": "caterpillar", "pos": [pos[0], pos[1], z0],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


MILLIPEDE = dict(N=24, p=0.016, r=0.011, k=0.005, trunk=(0.19, 0.011), head=(0.2, 0.002, 0.014),
                 legs=dict(hip=(0.0, 0.007, -0.004), knee=(0.0, 0.028, 0.006), foot=(0.0, 0.038, -0.022), r=0.0032,
                           first=0, last=23, k=0.003))


def millipede_shape(g=MILLIPEDE):
    return segmented_shape(g["N"], g["p"], g["r"], g["k"], legs=g["legs"], head=g["head"], trunk=g["trunk"])


def millipede_body(name, pos, f=2.0, a=0.003, b=0.003, legs_per_wave=6.0, direction=1.0, yaw=0.0, mu=0.8, density=600.0,
                   windowed=True, g=MILLIPEDE):
    lam = legs_per_wave * g["p"]
    fz = g["legs"]["foot"][2]
    modes, coords = wave_modes(2 * PI / lam, a, b, 2 * PI * f, direction,
                               side_window=PI / g["legs"]["foot"][1] if windowed else None)
    body = {"name": name, "motion": "dynamic", "shape": "millipede", "pos": [pos[0], pos[1], -fz + g["legs"]["r"] + b + 0.0008],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


SNAKE = dict(N=22, p=0.014, r=0.009, k=0.005, sy=1.0, wide=0.007, head=(0.158, 0.002, 0.0115))


def snake_shape(g=SNAKE):
    return segmented_shape(g["N"], g["p"], g["r"], g["k"], sy=g["sy"], head=g["head"], wide=g["wide"])


def sidewinder_body(name, pos, f=1.5, a=0.012, b=0.005, waves=2.0, direction=1.0, yaw=0.0, mu=0.8, density=600.0, turn=0.0,
                    g=SNAKE):
    """the stride of the wave is sideways (body y): the snake lies in an S, lifts the parts that move and sets them
    down again, and travels along +direction * y at about a * omega. turn = c in (-1, 1): the head end strides
    further than the tail end (c > 0) or the reverse, so the snake sidewinds in a circle."""
    L = g["N"] * g["p"]
    lam = L / waves
    stride = (0, 1, 0)
    modes, coords = wave_modes(2 * PI / lam, a, b, 2 * PI * f, direction, stride_axis=stride,
                               taper=(turn, 0.9 * PI / L) if turn else None)
    body = {"name": name, "motion": "dynamic", "shape": "snake", "pos": [pos[0], pos[1], g["r"] + b + 0.0008],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


HOP = dict(r=0.034, rf=0.028, tf=0.008, zf=-0.034, eye=(0.026, 0.013, 0.016), re=0.009, H=0.04)


def hopper_shape(g=HOP):
    e = g["eye"]
    lines = [f"let blob = hypot(hypot(x, y), z) - {num(g['r'])}",
             f"let foot = hypot(max(hypot(x, y) - {num(g['rf'])}, 0), z - {num(g['zf'])}) - {num(g['tf'])}",
             f"let eyes = hypot(hypot(x - {num(e[0])}, abs(y) - {num(e[1])}), z - {num(e[2])}) - {num(g['re'])}",
             "return smin(smin(blob, foot, 0.012), eyes, 0.004)"]
    return expr_shape(lines, (g["rf"] + g["tf"] + 0.003, g["rf"] + g["tf"] + 0.003, -g["zf"] + g["tf"] + 0.003))


def hopper_body(name, pos, f=5.0, A=0.35, A2=0.0, phi2=0.0, lean=0.008, lean_phase=0.5 * PI, yaw=0.0, mu=0.8, density=500.0, g=HOP):
    """stretch s(t) = A sin(theta) + A2 sin(2 theta + phi2) (height factor exp(s)); the top leans forward by
    lean * sin(theta), in step with the stretch, so each launch throws the body forward"""
    w = 2 * PI * f
    squash = {"type": "exp_diag", "g": [-0.5, -0.5, 1.0]}
    modes, coords = [squash], [prog(A, w, 0.0)]
    if A2:
        modes.append(dict(squash))
        coords.append(prog(A2, 2 * w, phi2))
    if lean:
        modes.append(mode(poly((1.0 / g["H"], 0.0, 0.0), (0, 0, 1))))
        coords.append(prog(lean, w, lean_phase))
    body = {"name": name, "motion": "dynamic", "shape": "hopper", "pos": [pos[0], pos[1], -g["zf"] + g["tf"] + 0.0008],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


# ----------------------------------------------------------------------------------------------
# an octopus (eight arms that carry travelling waves) and a crab (eight legs that step sideways, two claws)
# ----------------------------------------------------------------------------------------------
def arm_wave_modes(arms, lam, a, b, w, direction=1.0, theta0=0.0):
    """One travelling wave per arm, all of them driven by the same two coordinates.
    arms = [(axis d, bump centre, bump radius, stride vector e, phase)]: inside its bump, arm i moves by
         u = a e_i cos(K d_i.X + phase_i - theta) + b z sin(K d_i.X + phase_i - theta),   theta = w t + theta0,
    a wave that runs along d_i (toward the arm's tip). Where an arm is lowest its material moves by -a w e_i, so an
    arm lying on the ground pushes the body along +e_i. The arms agree, and none of them slides, when the e_i are the
    velocities of one rigid motion: the same vector for every arm (the body goes that way), or that vector plus a
    multiple of the arm's sideways direction (the body turns as it goes). The stride and the lift of one arm are in
    quadrature, so the whole wave needs two coordinates, not four:
         cos(th) [e cos(phi) + z (b/a) sin(phi)] + sin(th) [e sin(phi) - z (b/a) cos(phi)],   phi = K d.X + phase.
    direction = -1 runs the waves toward the body, and the body goes the other way."""
    K = 2 * PI / lam
    A = max(a, b, max(a * math.hypot(e[0], e[1]) for _, _, _, e, _ in arms))
    m1, m2 = [], []
    for d, centre, radius, e, phase in arms:
        k = [K * v for v in d]
        st, up = [a / A * v for v in (e[0], e[1], 0.0)], b / A
        m1 += [trig(st, "cos", k, phase, bump=centre, radius=radius), trig((0, 0, up), "sin", k, phase, bump=centre, radius=radius)]
        m2 += [trig(st, "sin", k, phase, bump=centre, radius=radius), trig((0, 0, -up), "cos", k, phase, bump=centre, radius=radius)]
    return [mode(*m1), mode(*m2)], [prog(A, w, theta0 + 0.5 * PI), prog(direction * A, w, theta0)]


def puff_mode(centre, radius):
    """a swelling about `centre` inside a bump: u = (X - centre) w(X) / (0.238 radius), at most 1 in magnitude"""
    n = 1.0 / (0.238 * radius)
    terms = []
    for i in range(3):
        c, pw = [0.0, 0.0, 0.0], [0, 0, 0]
        c[i], pw[i] = n, 1
        terms.append(poly(c, pw, bump=centre, radius=radius))
    terms.append(poly([-n * v for v in centre], (0, 0, 0), bump=centre, radius=radius))
    return mode(*terms)


OCT = dict(r0=0.02, z0=0.012, r1=0.075, r2=0.215, R0=0.014, R2=0.006, zg=0.03, k=0.02,
           head=(0.0, 0.04, 0.04), mantle=(-0.032, 0.072, 0.048), eye=(0.034, 0.02, 0.052), re=0.009, rc=0.155, Rw=0.115)


def octopus_shape(g=OCT):
    """head, mantle and eyes above eight arms. The arms are one arm on the bisector of a 45 degree wedge, seen through
    three mirrors (|x|, |y|, and x <-> y): it leaves the hub above the ground, comes down, and lies along the ground
    out to r2, tapering from R0 to R2."""
    C, S = math.cos(PI / 8), math.sin(PI / 8)
    taper = (g["R0"] - g["R2"]) / (g["r2"] - g["r0"])
    rad = lambda r: g["R0"] - taper * (r - g["r0"])
    z1, z2 = rad(g["r1"]) - g["zg"], g["R2"] - g["zg"]
    hx, hz, rh = g["head"]
    mx, mz, rm = g["mantle"]
    e = g["eye"]
    lines = ["let ax = abs(x)", "let ay = abs(y)", "let fx = max(ax, ay)", "let fy = min(ax, ay)",
             f"let ra = fx * {num(C)} + fy * {num(S)}", f"let la = fy * {num(C)} - fx * {num(S)}"]
    lines += seg_lets("a", ("ra", "la", "z"), (g["r0"], 0.0, g["z0"]), (g["r1"], 0.0, z1))
    lines += seg_lets("b", ("ra", "la", "z"), (g["r1"], 0.0, z1), (g["r2"], 0.0, z2))
    # the radius shrinks along the arm, so distance-minus-radius has slope up to 1 + taper: scaled back to a bound
    lines += [f"let rad = {num(g['R0'])} - {num(taper)} * clamp(ra - {num(g['r0'])}, 0, {num(g['r2'] - g['r0'])})",
              f"let arm = (min(da, db) - rad) * {num(1.0 / (1.0 + taper))}",
              f"let head = hypot(hypot(x - {num(hx)}, y), z - {num(hz)}) - {num(rh)}",
              f"let mantle = hypot(hypot(x - {num(mx)}, y), z - {num(mz)}) - {num(rm)}",
              f"let eyes = hypot(hypot(x - {num(e[0])}, ay - {num(e[1])}), z - {num(e[2])}) - {num(g['re'])}",
              f"return smin(smin(smin(head, mantle, 0.02), eyes, 0.005), arm, {num(g['k'])})"]
    bxy = g["r2"] * C + g["R2"] + 0.003
    return expr_shape(lines, (bxy, bxy, max(g["zg"], mz + rm) + 0.003))


def octopus_body(name, pos, f=1.5, a=0.006, b=0.006, lam=0.14, heading=0.0, crawl=1.0, steer=0.0, direction=1.0,
                 puff=0.0039, puff_hz=0.45, yaw=0.0, mu=0.8, density=500.0, theta0=0.0, g=OCT):
    """heading = the way it crawls, an angle in its own frame (0 = the way it looks). steer = sigma: every arm's
    stride also has sigma times the arm's sideways direction, which turns the body counter-clockwise as it goes, on
    a circle of radius about rc / sigma (measured alone over 28 s: 0.1495 m / sigma at sigma = 0.40, 0.46 and 0.517,
    the path within 1.3 mm of a circle). crawl = 0 leaves only the turning: it spins on the spot.
    Neighbouring arms are 3/8 of a cycle apart, so four arms spread round the body carry it at any time."""
    ex, ey = crawl * math.cos(heading), crawl * math.sin(heading)
    n = 1.0 / (abs(crawl) + abs(steer))
    arms = []
    for i in range(8):
        al = (i + 0.5) * PI / 4
        d = (math.cos(al), math.sin(al), 0.0)
        e = (n * (ex - steer * d[1]), n * (ey + steer * d[0]))
        centre = (g["rc"] * d[0], g["rc"] * d[1], 0.5 * (g["R0"] + g["R2"]) - g["zg"])
        arms.append((d, centre, g["Rw"], e, (0.75 * PI * i) % (2 * PI)))
    modes, coords = arm_wave_modes(arms, lam, a, b, 2 * PI * f, direction, theta0)
    if puff:
        mx, mz, rm = g["mantle"]
        modes.append(puff_mode((mx, 0.0, mz), 1.7 * rm))
        coords.append(prog(puff, 2 * PI * puff_hz, 0.0))
    body = {"name": name, "motion": "dynamic", "shape": "octopus", "pos": [pos[0], pos[1], g["zg"] + b + 0.0008],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


CRAB = dict(wy=0.04, ks=0.7, rd=0.032, zc=-0.002, belly=-0.016,
            legs=((0.014, 0.07, -0.006), (0.02, 0.108, 0.022), (0.026, 0.138, -0.03)),      # hip, knee, foot (inner pair)
            legs2=((0.036, 0.06, -0.006), (0.056, 0.098, 0.022), (0.076, 0.126, -0.03)),    # (outer pair)
            rl=0.0075, rt=0.004, kl=0.006, shoulder=(0.035, 0.055, -0.004), elbow=(0.075, 0.075, 0.004),
            palm=(0.098, 0.05, 0.0105), ra=0.007, rp=0.013, tip_up=(0.118, 0.022, 0.021), tip_dn=(0.118, 0.022, 0.0),
            rf=(0.0055, 0.0045), eye0=(0.036, 0.016, 0.02), eye1=(0.046, 0.018, 0.044), rs=0.004, re=0.007,
            bump=0.055, claw_bump=0.05, snap_bump=0.03)


def crab_shape(g=CRAB):
    """a domed shell with a flat belly, four legs on each side (two legs, mirrored in x and in y) that taper to a
    point, and in front two arms with claws (a palm and two fingers, one above the other) and two eyes on stalks
    (mirrored in y)"""
    k = g["ks"]
    sph = lambda c, r: f"hypot(hypot(x - {num(c[0])}, ay - {num(c[1])}), z - {num(c[2])}) - {num(r)}"
    lines = ["let ay = abs(y)", "let axx = abs(x)",
             f"let dome = hypot(hypot(x * {num(k)}, max(ay - {num(g['wy'])}, 0) * {num(k)}), z - {num(g['zc'])}) - {num(g['rd'])}",
             f"let shell = 0 - smin(0 - dome, z - {num(g['belly'])}, 0.006)"]
    legs = ("axx", "ay", "z")
    lines += seg_lets("a", legs, g["legs"][0], g["legs"][1]) + seg_lets("b", legs, g["legs"][1], g["legs"][2])
    lines += seg_lets("c", legs, g["legs2"][0], g["legs2"][1]) + seg_lets("d", legs, g["legs2"][1], g["legs2"][2])
    front = ("x", "ay", "z")
    lines += seg_lets("e", front, g["shoulder"], g["elbow"]) + seg_lets("f", front, g["elbow"], g["palm"])
    lines += seg_lets("g", front, g["palm"], g["tip_up"]) + seg_lets("h", front, g["palm"], g["tip_dn"])
    lines += seg_lets("i", front, g["eye0"], g["eye1"])
    # the lower legs taper from rl at the knee to rt at the foot: slope up to 1 + (rl - rt) / length, scaled back
    dr = g["rl"] - g["rt"]
    shortest = min(math.dist(leg[1], leg[2]) for leg in (g["legs"], g["legs2"]))
    lines += [f"let lower = min(db - {num(g['rl'])} + {num(dr)} * tb, dd - {num(g['rl'])} + {num(dr)} * td)",
              f"let legs = min(min(da, dc) - {num(g['rl'])}, lower) * {num(1.0 / (1.0 + dr / shortest))}",
              f"let claw = smin({sph(g['palm'], g['rp'])}, min(dg - {num(g['rf'][0])}, dh - {num(g['rf'][1])}), 0.004)",
              f"let arms = smin(min(de, df) - {num(g['ra'])}, claw, 0.006)",
              f"let eyes = min(di - {num(g['rs'])}, {sph(g['eye1'], g['re'])})",
              f"return smin(smin(smin(shell, legs, {num(g['kl'])}), arms, 0.006), eyes, 0.003)"]
    bx = max(g["tip_up"][0] + g["rf"][0], g["legs2"][2][0] + g["rl"]) + 0.003
    by = g["legs"][2][1] + g["rl"] + 0.003
    bz = max(-g["legs"][2][2] + g["rt"], g["eye1"][2] + g["re"]) + 0.003
    return expr_shape(lines, (bx, by, bz))


def crab_feet(g=CRAB):
    """feet from back to front on the left (+y), then on the right; neighbours along a side step in turn, and so do
    the two feet of a pair, so each group of four has two feet on either side"""
    feet, phases = [], []
    for side in (1.0, -1.0):
        for j, (sx, leg) in enumerate(((-1.0, g["legs2"]), (-1.0, g["legs"]), (1.0, g["legs"]), (1.0, g["legs2"]))):
            fx, fy, fz = leg[2]
            feet.append((sx * fx, side * fy, fz))
            phases.append(0.0 if (j % 2 == 0) == (side > 0) else PI)
    return feet, phases


def crab_body(name, pos, f=2.5, a=0.008, b=0.005, direction=1.0, steer=0.0, wave=0.008, wave_hz=0.6, snap=0.005, snap_hz=1.7,
              yaw=0.0, mu=0.8, density=500.0, theta0=0.5 * PI, g=CRAB):
    """walks sideways: along its own +y (to its left), or to its right with direction = -1. steer = g: its feet also
    stroke around its centre, and it turns counter-clockwise on a circle of radius about 0.15 m / g. Its claws rise
    and fall in turn (wave) and their fingers open and close (snap); with steer there is no coordinate left for the
    snap."""
    feet, phases = crab_feet(g)
    modes, coords = foot_gait(feet, phases, direction * a, b, 2 * PI * f, g["bump"], theta0=theta0, stride=(0, 1, 0), turn=steer)
    px, py, pz = g["palm"]
    if wave:
        modes.append(mode(poly((0, 0, 1), (0, 0, 0), bump=(px, py, pz), radius=g["claw_bump"]),
                          poly((0, 0, -1), (0, 0, 0), bump=(px, -py, pz), radius=g["claw_bump"])))
        coords.append(prog(wave, 2 * PI * wave_hz, 0.0))
    if snap and len(modes) < 4:
        # the fingers part: u_z = (z - zm) / h inside a bump between them
        tx, ty = 0.5 * (px + g["tip_up"][0]), 0.5 * (py + g["tip_up"][1])
        zm, h = 0.5 * (g["tip_up"][2] + g["tip_dn"][2]), 0.5 * (g["tip_up"][2] - g["tip_dn"][2])
        terms = []
        for sy in (1.0, -1.0):
            centre = (tx, sy * ty, zm)
            terms += [poly((0, 0, 1.0 / h), (0, 0, 1), bump=centre, radius=g["snap_bump"]),
                      poly((0, 0, -zm / h), (0, 0, 0), bump=centre, radius=g["snap_bump"])]
        modes.append(mode(*terms))
        coords.append(prog(snap, 2 * PI * snap_hz, 0.0))
    # at t = 0 one group of feet is b |cos(theta0)| below its rest height (nothing at the default phase): start that
    # much higher (a crab with theta0 = 0 started 4 mm inside the floor)
    drop = b * abs(math.cos(theta0))
    body = {"name": name, "motion": "dynamic", "shape": "crab",
            "pos": [pos[0], pos[1], -g["legs"][2][2] + g["rt"] + 0.0008 + (drop if drop > 1e-9 else 0.0)],
            "density": density, "mu": mu, "modes": modes, "coords": coords}
    if yaw:
        body["quat"] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    return body


# ----------------------------------------------------------------------------------------------
# lane scenes (the walking and crawling demos), close-ups, and the pen
# ----------------------------------------------------------------------------------------------
APRON = 1.2   # the ground reaches this far beyond the fence: a creature tossed over the fence lands and can be fetched back
DEMO = {"frame_exclude": ["ground"]}   # the camera frames the fenced part, not the whole ground


def fenced_floor(half_x, half_y, mu=0.8, height=0.025, t=0.012):
    """ground slab with a low fence around its middle, so nothing walks off the edge when the demo runs on past the
    scene's duration"""
    out = [slab(half=(half_x + APRON, half_y + APRON, 0.01), mu=mu)]
    walls = [("fence_far", (half_x + t, 0.0), (t, half_y + 2 * t)), ("fence_near", (-half_x - t, 0.0), (t, half_y + 2 * t)),
             ("fence_left", (0.0, half_y + t), (half_x, t)), ("fence_right", (0.0, -half_y - t), (half_x, t))]
    for name, (x, y), (hx, hy) in walls:
        out.append({"name": name, "motion": "static", "pos": [x, y, height], "mu": 0.3,
                    "shape": {"type": "box", "half": [hx, hy, height], "round": 0.003}})
    return out


def toy_ball(name, pos, r=0.022, density=250.0):
    return {"name": name, "motion": "dynamic", "shape": {"type": "sphere", "r": r}, "pos": [pos[0], pos[1], r + 0.0005],
            "density": density, "mu": 0.6}


def travel_check(body, dist, t0, t1, axis="x", sign=1.0):
    bound = {"min": dist} if sign > 0 else {"max": -dist}
    return {"label": f"{body} travels at least {1e3 * dist:.0f} mm along {'+' if sign > 0 else '-'}{axis} between {t0:g} s and {t1:g} s",
            "type": "value", "body": body, "observable": f"com.{axis}", "at": t1, "delta_from": t0, **bound}


def upright_check(body, tilt, duration):
    return {"label": f"{body} stays upright", "type": "value", "body": body, "observable": "tilt",
            "window": [0.0, duration], "reduce": "max", "max": tilt}


COMMON_NOTES = ("Each creature is one dynamic body whose signed distance field is deformed by driven material modes "
                "(coords with role 'driven' and a sine program). Nothing pushes its pose: it moves because the material "
                "that touches the ground moves backward and friction holds it. Generated by "
                "examples/tools/make_locomotion.py. In the live demo, press on a creature and drag to pick it up; "
                "the ground reaches 1.2 m beyond the fence, so one that is tossed out can be fetched back.")


def loco_wave_bars(sid="loco_wave_bars", duration=6.0, mu=0.8, a=0.004, b=0.003, f=2.0):
    """the mechanism by itself, with an oracle: a flat bar whose material carries a travelling wave
    u_x = a cos(K x - w t), u_z = b sin(K x - w t). The bar rests on the troughs of the wave, where the material moves
    backward at a w, so with friction it travels forward at a w = 50.3 mm/s; with the wave reversed it travels
    backward at the same speed; without friction it stays where it is."""
    half, lam = (0.12, 0.03, 0.012), 0.12
    w = 2 * PI * f

    def bar(name, x, y, direction, mu_bar):
        modes, coords = wave_modes(2 * PI / lam, a, b, w, direction)
        return {"name": name, "motion": "dynamic", "shape": {"type": "box", "half": list(half), "round": 0.006},
                "pos": [x, y, half[2] + b + 0.0005], "density": 600.0, "mu": mu_bar, "modes": modes, "coords": coords}

    bodies = fenced_floor(0.6, 0.2, mu=mu) + [bar("bar_forward", -0.25, 0.12, 1.0, mu), bar("bar_backward", 0.25, 0.0, -1.0, mu),
                                              bar("bar_frictionless", 0.0, -0.12, 1.0, 0.0)]
    dist = a * w * (duration - 1.0)
    checks = [{"label": f"bar_forward travels with its wave: {1e3 * dist:.0f} mm in {duration - 1:g} s, within 10 %", "type": "value",
               "body": "bar_forward", "observable": "com.x", "at": duration, "delta_from": 1.0, "min": 0.9 * dist, "max": 1.1 * dist},
              {"label": "bar_backward travels the other way at the same speed, within 10 %", "type": "value",
               "body": "bar_backward", "observable": "com.x", "at": duration, "delta_from": 1.0, "min": -1.1 * dist, "max": -0.9 * dist},
              {"label": "bar_frictionless stays within 15 mm of where it was", "type": "value", "body": "bar_frictionless",
               "observable": "com.x", "at": duration, "delta_from": 1.0, "min": -0.015, "max": 0.015},
              upright_check("bar_forward", 0.15, duration), upright_check("bar_backward", 0.15, duration),
              {"label": "bar/ground overlap <= 1 mm", "type": "penetration", "frames": "every:4", "max": 0.001},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.5}]
    return scene(sid, "Wave bars: a travelling wave of its own material carries a bar forward, backward, or nowhere without friction",
                 bodies, checks, duration, notes=COMMON_NOTES, demo=DEMO)


def loco_walkers(sid="loco_walkers", duration=10.0, mu=0.8):
    """four lanes, slowest to fastest: a hexapod walking on alternating tripods, a quadruped at a trot, the same
    quadruped at a running trot (twice the cadence, longer stride), and one that bounds (front pair, then hind pair)"""
    x0, lane = -0.85, 0.26
    ys = [1.5 * lane, 0.5 * lane, -0.5 * lane, -1.5 * lane]
    stand = -QUAD["foot"][2] + QUAD["rp"]
    bodies = fenced_floor(1.05, 2 * lane + 0.04, mu=mu) + [
        hexapod_body("hexapod", (x0, ys[0]), f=2.0, mu=mu),
        quadruped_body("trotter", (x0, ys[1]), gait="trot", f=2.5, mu=mu),
        # twice the cadence needs a lower lift: the feet stay loaded while b w^2 stays well below g (here 0.5 g)
        quadruped_body("runner", (x0, ys[2]), gait="trot", f=5.0, a=0.012, b=0.005, mu=mu),
        quadruped_body("bounder", (x0, ys[3]), gait="bound", f=5.0, a=0.012, b=0.010, mu=mu),
    ] + [toy_ball(f"ball_{i + 1}", (0.85, y)) for i, y in enumerate(ys)]
    checks = [travel_check("hexapod", 0.14, 1.0, 5.0), travel_check("trotter", 0.13, 1.0, 5.0),
              travel_check("runner", 0.36, 1.0, 5.0), travel_check("bounder", 0.14, 1.0, 5.0),
              {"label": "runner is at least twice as fast as trotter", "type": "value", "body": "runner", "observable": "com.x",
               "at": 5.0, "delta_from": 1.0, "min": 0.5},
              {"label": "bounder's centre rises 8 mm above its standing height", "type": "value", "body": "bounder",
               "observable": "pos.z", "window": [1.0, 5.0], "reduce": "max", "min": stand + 0.008},
              upright_check("hexapod", 0.2, duration), upright_check("trotter", 0.3, duration),
              upright_check("runner", 0.3, duration), upright_check("bounder", 0.4, duration),
              {"label": "feet/ground overlap <= 1.5 mm", "type": "penetration", "frames": "every:12", "max": 0.0015},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return about_face(scene(sid, "Walkers: a hexapod on alternating tripods and quadrupeds that trot, run and bound", bodies, checks,
                            duration, shapes={"hexapod": hexapod_shape(), "quadruped": quadruped_shape()}, notes=COMMON_NOTES, demo=DEMO))


def loco_crawlers(sid="loco_crawlers", duration=10.0, mu=0.8):
    """three lanes: worm, caterpillar, millipede; beside them a snake sidewinds in a circle (a sidewinder that runs
    straight into a fence rolls up it and over)"""
    x0 = -0.5
    ys = [0.68, 0.48, 0.28]
    bodies = fenced_floor(0.72, 0.8, mu=mu) + [
        worm_body("worm", (x0, ys[0]), mu=mu),
        caterpillar_body("caterpillar", (x0, ys[1]), mu=mu),
        millipede_body("millipede", (x0 - 0.02, ys[2]), mu=mu),
        # it lies across its path and sweeps a disc of radius 0.4 m about (-0.1, -0.3)
        sidewinder_body("snake", (-0.1, -0.54), yaw=-0.5 * PI, turn=0.6, mu=mu),
        # no ball in the caterpillar's lane: it climbs onto a ball instead of pushing it, and falls over
    ] + [toy_ball("ball_1", (0.5, ys[0])), toy_ball("ball_2", (0.5, ys[2])), toy_ball("ball_3", (-0.1, -0.3))]
    checks = [travel_check("worm", 0.11, 1.0, 5.0), travel_check("caterpillar", 0.08, 1.0, 5.0),
              travel_check("millipede", 0.07, 1.0, 5.0),
              {"label": "snake sidewinds in a circle: it turns at least 70 degrees between 1 s and 9 s", "type": "value",
               "body": "snake", "observable": "angle_z", "at": 9.0, "delta_from": 1.0, "min": 1.22},
              {"label": "snake keeps moving (top speed above 50 mm/s)", "type": "value", "body": "snake", "observable": "speed",
               "window": [1.0, duration], "reduce": "max", "min": 0.05},
              upright_check("worm", 0.2, duration), upright_check("caterpillar", 0.4, duration),
              upright_check("millipede", 0.2, duration), upright_check("snake", 0.6, duration),
              {"label": "overlap <= 1.5 mm", "type": "penetration", "frames": "every:12", "max": 0.0015},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return scene(sid, "Crawlers: worm, caterpillar and millipede on travelling waves, and a snake that sidewinds in a circle",
                 bodies, checks, duration,
                 shapes={"worm": worm_shape(), "caterpillar": caterpillar_shape(), "millipede": millipede_shape(),
                         "snake": snake_shape()}, notes=COMMON_NOTES, demo=DEMO)


def loco_millipede(sid="loco_millipede", duration=10.0, mu=0.8):
    """close-up: the millipede walks over a strip of low round bumps"""
    bodies = fenced_floor(0.6, 0.16, mu=mu)
    for i, (x, h) in enumerate([(-0.12, 0.004), (-0.05, 0.005), (0.0, 0.003), (0.08, 0.006), (0.13, 0.004), (0.22, 0.005)]):
        r = 0.012
        bodies.append({"name": f"bump_{i + 1}", "motion": "static", "pos": [x, 0.0, h - r], "mu": mu,
                       "quat": [math.cos(0.25 * PI), math.sin(0.25 * PI), 0.0, 0.0],
                       "shape": {"type": "capsule", "r": r, "half_length": 0.13}})
    bodies += [millipede_body("millipede", (-0.36, 0.0), mu=mu), toy_ball("ball", (0.42, 0.0))]
    checks = [travel_check("millipede", 0.2, 1.0, 9.0), upright_check("millipede", 0.3, duration),
              {"label": "overlap <= 1.5 mm", "type": "penetration", "frames": "every:6", "max": 0.0015},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return about_face(scene(sid, "Millipede: a wave of strokes runs along 24 leg pairs and carries it over a strip of bumps", bodies,
                            checks, duration, shapes={"millipede": millipede_shape()}, notes=COMMON_NOTES, demo=DEMO))


def loco_caterpillar(sid="loco_caterpillar", duration=10.0, mu=0.8):
    """close-up: two caterpillars, one with a long slow hump, one with short quick ripples"""
    bodies = fenced_floor(0.5, 0.2, mu=mu) + [
        caterpillar_body("caterpillar", (-0.3, 0.08), mu=mu),
        caterpillar_body("rippler", (-0.3, -0.08), f=3.0, a=0.004, b=0.004, waves=2.5, mu=mu)]
    checks = [travel_check("caterpillar", 0.14, 1.0, 9.0), travel_check("rippler", 0.14, 1.0, 9.0),
              upright_check("caterpillar", 0.4, duration), upright_check("rippler", 0.4, duration),
              {"label": "overlap <= 1.5 mm", "type": "penetration", "frames": "every:6", "max": 0.0015},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return scene(sid, "Caterpillars: a hump travels from tail to head and carries the prolegs forward", bodies, checks, duration,
                 shapes={"caterpillar": caterpillar_shape()}, notes=COMMON_NOTES, demo=DEMO)


def loco_hoppers(sid="loco_hoppers", duration=8.0, mu=0.8):
    """three hoppers: squash, stretch and lean; the lean leads the stretch by a quarter cycle. Each has a lane of its
    own between low dividers: their headings wander, and in one open pen two of them met in two of five starts and one
    was knocked onto its side"""
    rest = -HOP["zf"] + HOP["tf"]
    lane, t = 0.216, 0.008
    bodies = fenced_floor(0.7, 1.5 * lane, mu=mu) + [
        {"name": f"divider_{i + 1}", "motion": "static", "pos": [0.0, y, 0.025], "mu": 0.3,
         "shape": {"type": "box", "half": [0.7, t, 0.025], "round": 0.003}} for i, y in enumerate((0.5 * lane, -0.5 * lane))] + [
        hopper_body("hopper", (-0.5, lane), mu=mu),
        hopper_body("hopper_keen", (-0.5, 0.0), f=4.5, A=0.38, lean=0.009, mu=mu),
        hopper_body("hopper_lazy", (-0.5, -lane), f=4.0, A=0.42, lean=0.01, mu=mu),
        toy_ball("ball_1", (0.5, lane)), toy_ball("ball_2", (0.5, 0.0)), toy_ball("ball_3", (0.5, -lane))]
    # over twelve starts: 454 to 520 mm between 1 s and 5 s, centres rising 20 to 24 mm, tilt at most 11 degrees
    names = ("hopper", "hopper_keen", "hopper_lazy")
    checks = [travel_check(n, 0.3, 1.0, 5.0) for n in names]
    checks += [{"label": f"{n} leaves the ground (centre rises 12 mm above its rest height)", "type": "value", "body": n,
                "observable": "pos.z", "window": [1.0, 5.0], "reduce": "max", "min": round(rest + 0.012, 4)} for n in names]
    checks += [upright_check(n, 0.4, duration) for n in names]
    checks += [{"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:6", "max": 0.003},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    # not turned about (see about_face): the hoppers cross their pen within its 8 s, and turned about they end
    # underneath the demo's control panel instead of one of them starting there
    return scene(sid, "Hoppers: blobs that squash, stretch and lean, and so hop forward", bodies, checks, duration,
                 shapes={"hopper": hopper_shape()}, notes=COMMON_NOTES, demo=DEMO)


def loco_circle(sid="loco_circle", duration=16.0, mu=0.8):
    """steering: one more mode lengthens the stride on one side, so the walkers go round and round"""
    # the hexapod circles the post (radius about 0.2 m), the trotter circles a ball about (0.4, 0.07); 0.2 m between them
    bodies = fenced_floor(0.7, 0.45, mu=mu) + [
        {"name": "post", "motion": "static", "pos": [-0.35, 0.0, 0.04], "mu": 0.5,
         "shape": {"type": "capsule", "r": 0.025, "half_length": 0.04}},
        hexapod_body("hexapod", (-0.35, 0.17), steer=0.5, mu=mu),
        quadruped_body("trotter", (0.4, -0.13), steer=-0.5, mu=mu),
        toy_ball("ball_1", (0.4, 0.07)), toy_ball("ball_2", (0.03, -0.36))]
    checks = [{"label": "hexapod turns more than half a turn", "type": "value", "body": "hexapod", "observable": "angle_z",
               "at": duration, "delta_from": 1.0, "max": -PI},
              upright_check("hexapod", 0.2, duration), upright_check("trotter", 0.3, duration),
              {"label": "overlap <= 1.5 mm", "type": "penetration", "frames": "every:12", "max": 0.0015},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return scene(sid, "Steering walkers: a longer stride on one side makes a hexapod and a trotter walk in circles", bodies, checks,
                 duration, shapes={"hexapod": hexapod_shape(), "quadruped": quadruped_shape()}, notes=COMMON_NOTES, demo=DEMO)


def round_pen(R=0.62, wall=0.03, height=0.03, mu=0.8):
    """floor disc and a low ring fence; creatures that reach the fence are turned along it"""
    floor = {"name": "ground", "motion": "static", "pos": [0.0, 0.0, -0.01], "mu": mu,
             "shape": {"type": "extrude", "half_height": 0.01, "child": {"type": "sphere", "r": R + wall + APRON}}}
    fence = {"name": "fence", "motion": "static", "pos": [0.0, 0.0, height], "mu": 0.3,
             "shape": {"type": "difference", "base": {"type": "extrude", "half_height": height, "round": 0.004,
                                                      "child": {"type": "sphere", "r": R + wall}},
                       "subtract": {"type": "extrude", "half_height": 2 * height, "child": {"type": "sphere", "r": R}}}}
    return [floor, fence]


def ring_fence(name, R, wall=0.02, height=0.03):
    """a low ring fence of inner radius R"""
    return {"name": name, "motion": "static", "pos": [0.0, 0.0, height], "mu": 0.3,
            "shape": {"type": "difference", "base": {"type": "extrude", "half_height": height, "round": 0.004,
                                                     "child": {"type": "sphere", "r": R + wall}},
                      "subtract": {"type": "extrude", "half_height": 2 * height, "child": {"type": "sphere", "r": R}}}}


def loco_pen(sid="loco_pen", duration=12.0, mu=0.8):
    """Every creature in one round pen with loose toys. The walkers and crawlers start
    counter-clockwise around the hopper. The fence turns the ones that reach it."""
    shapes = {"hexapod": hexapod_shape(), "quadruped": quadruped_shape(), "worm": worm_shape(),
              "caterpillar": caterpillar_shape(), "millipede": millipede_shape(), "snake": snake_shape(),
              "hopper": hopper_shape()}
    ring = 0.46
    at = lambda i: (ring * math.cos(2 * PI * i / 6), ring * math.sin(2 * PI * i / 6))
    head = lambda i: 2 * PI * i / 6 + 0.5 * PI
    bodies = round_pen(R=0.75, mu=mu) + [
        # Leave room to land on all six feet when the sidewinder and
        # hopper pass through the start area while the walker is held.
        hexapod_body("hexapod", (ring + 0.08, 0.0), steer=-0.25, yaw=head(0), mu=mu),
        quadruped_body("trotter", at(1), steer=-0.2, yaw=head(1), mu=mu),
        worm_body("worm", at(2), yaw=head(2), mu=mu),
        caterpillar_body("caterpillar", at(3), yaw=head(3), mu=mu),
        millipede_body("millipede", at(4), yaw=head(4), mu=mu),
        sidewinder_body("snake", at(5), yaw=head(5) - 0.5 * PI, turn=0.6, mu=mu),
        hopper_body("hopper", (0.0, 0.0), lean=0.003, mu=mu),      # hops almost on the spot, in the middle
    ]
    toys = [("ball_a", {"type": "sphere", "r": 0.022}, (0.2, -0.16, 0.023), 300.0),
            ("ball_b", {"type": "sphere", "r": 0.03}, (-0.18, 0.2, 0.031), 200.0),
            ("block", {"type": "box", "half": [0.02, 0.02, 0.02], "round": 0.004}, (0.17, 0.22, 0.021), 300.0),
            ("ring", {"type": "torus", "R": 0.035, "r": 0.008}, (-0.2, -0.2, 0.009), 400.0)]
    for name, shape, pos, rho in toys:
        bodies.append({"name": name, "motion": "dynamic", "shape": shape, "pos": list(pos), "density": rho, "mu": 0.6})
    names = ["hexapod", "trotter", "worm", "caterpillar", "millipede", "snake", "hopper"]
    checks = [{"label": f"{n} gets going (top speed above 20 mm/s)", "type": "value", "body": n, "observable": "speed",
               "window": [1.0, duration], "reduce": "max", "min": 0.02} for n in names]
    checks += [{"label": "everything stays inside the pen", "type": "contained", "at": duration,
                "box": [[-0.79, -0.79, -0.01], [0.79, 0.79, 0.3]], "max_outside": 0},
               {"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:60", "max": 0.003},
               {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return scene(sid, "Locomotion pen: walker, trotter, worm, caterpillar, millipede, sidewinder and hopper, all draggable",
                 bodies, checks, duration, shapes=shapes, notes=COMMON_NOTES, demo=DEMO)


def loco_crowd(sid="loco_crowd", duration=12.0, mu=0.8, seed=7):
    """many walkers and crawlers in one big pen, arranged so that they do not meet: nothing rights a creature that has
    been knocked over, and with the kinds mixed on every ring a third of 63 creatures lay on their sides after a
    minute. Hexapods circle on three rings, each ring at its own cadence (so nobody catches up) and steered to the
    ring's radius, which they hold to a few millimetres; every one starts at its own point of the stride. Crawlers
    cannot steer: they start on the outermost ring along its tangent and fan out to the fence, the faster kind ahead
    of the slower. Three hoppers have a corral in the middle. No trotters: steered to a ring of 0.85 m they were
    anywhere between 0.67 and 1.13 m from the centre after 30 s, and 9 of 14 had fallen after a minute."""
    rng = random.Random(seed)
    shapes = {"hexapod": hexapod_shape(), "worm": worm_shape(), "caterpillar": caterpillar_shape(),
              "millipede": millipede_shape(), "hopper": hopper_shape()}
    R = 1.9
    bodies, names, placed = round_pen(R=R, mu=mu) + [ring_fence("corral", 0.25)], [], []

    def place(kind, k, r, i, n):
        th = 2 * PI * i / n
        pos, yaw = (r * math.cos(th), r * math.sin(th)), th + 0.5 * PI
        name = f"{kind}_{k}"
        names.append(name)
        placed.append((name, kind, r, yaw))
        return name, pos, yaw

    # measured: a hexapod turns on a radius of 0.100 m / steer (steer 0.2, 0.1 and 0.06 gave 0.498, 1.004 and 1.663 m)
    k = {"hexapod": 0, "worm": 0, "caterpillar": 0, "millipede": 0}
    for r, n, f in ((0.5, 9, 2.0), (0.85, 15, 2.2), (1.2, 21, 1.8)):
        for i in range(n):
            k["hexapod"] += 1
            name, pos, yaw = place("hexapod", k["hexapod"], r, i, n)
            bodies.append(hexapod_body(name, pos, f=f, steer=-0.1 / r, yaw=yaw, theta0=rng.uniform(0.0, 2 * PI), mu=mu))
    # going round counter-clockwise: seven caterpillars, eight worms ahead of them, one empty place, eight millipedes
    r, n = 1.55, 24
    for i in range(n):
        kind = "caterpillar" if i < 7 else "worm" if i < 15 else None if i == 15 else "millipede"
        if kind is None:
            continue
        k[kind] += 1
        name, pos, yaw = place(kind, k[kind], r, i, n)
        make = {"caterpillar": caterpillar_body, "worm": worm_body, "millipede": millipede_body}[kind]
        bodies.append(make(name, pos, yaw=yaw, mu=mu))
    # each hopper has its own third of the corral: sharing it, two of them met in one of six starts and one leaned over
    # by 30 degrees (and in a 3 minute run one lay on its side for half a minute)
    hoppers = []
    for i in range(3):
        th = 2 * PI * i / 3
        name = f"hopper_{i + 1}"
        bodies.append(hopper_body(name, (0.13 * math.cos(th), 0.13 * math.sin(th)), f=4.5 + 0.25 * i, lean=0.006, yaw=th, mu=mu))
        names.append(name)
        hoppers.append((name, bodies[-1]["pos"][2]))
        tw = th + PI / 3
        bodies.append({"name": f"corral_wall_{i + 1}", "motion": "static", "pos": [0.13 * math.cos(tw), 0.13 * math.sin(tw), 0.03],
                       "quat": [math.cos(0.5 * tw), 0.0, 0.0, math.sin(0.5 * tw)], "mu": 0.3,
                       "shape": {"type": "box", "half": [0.13, 0.008, 0.03], "round": 0.003}})
    # Every creature has to get somewhere, read from its pose alone: the verifier's centre-of-mass speed integrates over
    # the deformed body on every frame, and with one such check per creature the verification took more than an hour.
    # Limits are two thirds of what six starts gave between 1 s and 12 s:
    #   hexapods turn 90 to 91, 58 to 59 and 34 to 35 degrees on the rings of 0.5, 0.85 and 1.2 m (72, 79, 65 mm/s);
    #   caterpillars travel 408 to 480 mm, worms 593 to 606, millipedes 387 to 417 along their start headings;
    #   hoppers' centres rise 19 to 20 mm above where they stand.
    turn = {0.5: 60, 0.85: 38, 1.2: 22}
    travel = {"caterpillar": 0.27, "worm": 0.39, "millipede": 0.25}
    checks = []
    for name, kind, r, yaw in placed:
        if kind == "hexapod":
            checks.append({"label": f"{name} walks round its ring: it turns at least {turn[r]} degrees between 1 s and {duration:g} s",
                           "type": "value", "body": name, "observable": "angle_z", "at": duration, "delta_from": 1.0,
                           "min": round(math.radians(turn[r]), 3)})
        else:   # along the axis its start heading is closer to (a value check reads one axis)
            c, sn = math.cos(yaw), math.sin(yaw)
            axis, along = ("x", c) if abs(c) >= abs(sn) else ("y", sn)
            dist = round(travel[kind] * abs(along), 3)
            bound = {"min": dist} if along > 0 else {"max": -dist}
            checks.append({"label": f"{name} crawls at least {1e3 * dist:.0f} mm along {'+' if along > 0 else '-'}{axis} between 1 s and {duration:g} s",
                           "type": "value", "body": name, "observable": f"pos.{axis}", "at": duration, "delta_from": 1.0, **bound})
    checks += [{"label": f"{name} hops: its centre rises at least 12 mm above where it stands", "type": "value", "body": name,
                "observable": "pos.z", "window": [1.0, duration], "reduce": "max", "min": round(z0 + 0.012, 4)} for name, z0 in hoppers]
    checks += [upright_check(n, 0.2 if n.startswith("hexapod") else 0.4, duration) for n in names]
    checks += [{"label": "everything stays inside the pen", "type": "contained", "at": duration,
                "box": [[-R - 0.04, -R - 0.04, -0.01], [R + 0.04, R + 0.04, 0.4]], "max_outside": 0},
               {"label": "overlap at the end <= 3 mm", "type": "penetration", "frames": "last", "max": 0.003},
               {"label": "deformation stays invertible (every 7th frame)", "type": "min_detF", "frames": "every:7", "min": 0.4}]
    return scene(sid, f"Crowd: {len(names)} walkers, crawlers and hoppers in one pen, all draggable", bodies, checks,
                 duration, shapes=shapes, notes=COMMON_NOTES, demo=DEMO)


def rough_patch(name, pos, half=(0.3, 0.25), A=0.005, lam=0.1, mu=0.8, depth=0.012):
    """rough ground as one static expression shape: the height field A sin(kx) sin(ky) with its lows under the floor,
    so what shows is a chequerboard of low domes, A high and lam / 2 across. half must be a multiple of lam / 2 (the
    field is zero on the patch's edges, no step)."""
    k = 2 * PI / lam
    c = 1.0 / math.sqrt(1.0 + (A * k) ** 2)      # z - h has slope at most sqrt(1 + (A k)^2): scale it to a distance bound
    lines = [f"let h = {num(A)} * sin({num(k)} * x) * sin({num(k)} * y)",
             f"max(max((z - h) * {num(c)}, -z - {num(depth)}), max(abs(x) - {num(half[0])}, abs(y) - {num(half[1])}))"]
    return {"name": name, "motion": "static", "pos": [pos[0], pos[1], 0.0], "mu": mu,
            "shape": expr_shape(lines, (half[0], half[1], depth))}


def hill(name, pos, half=(0.3, 0.25), H=0.025, mu=0.8, depth=0.012):
    """a smooth hill across the lane, H (1 + cos(pi x / w)) / 2: no edge, steepest slope pi H / (2 w)"""
    k = PI / half[0]
    c = 1.0 / math.sqrt(1.0 + (0.5 * H * k) ** 2)
    lines = [f"let h = {num(0.5 * H)} * (1 + cos({num(k)} * x))",
             f"max(max((z - h) * {num(c)}, -z - {num(depth)}), max(abs(x) - {num(half[0])}, abs(y) - {num(half[1])}))"]
    return {"name": name, "motion": "static", "pos": [pos[0], pos[1], 0.0], "mu": mu,
            "shape": expr_shape(lines, (half[0], half[1], max(depth, H)))}


def loco_course(sid="loco_course", duration=16.0, mu=0.8):
    """rough ground and obstacles: a hexapod and a caterpillar cross a patch of low domes, a trotter and a worm go over
    a smooth hill, and a millipede walks through loose pebbles. (The other way round, the worm rode up on the pebbles:
    it tilted by 4 to 29 degrees and left its line by up to 0.19 m, differently in every run.)"""
    # the trotter has 0.3 m of hill and 0.4 m of room on either side: going over the hill it leaves its line by up to
    # 0.19 m, to either side, and with a 0.26 m lane it walked into the worm in one of six starts
    ys = [0.72, 0.48, 0.0, -0.42, -0.75]
    # They walk toward -x. The demo's camera looks from the -y side and its control panel covers the left of the
    # picture: walking toward +x, the worm and the millipede started underneath it. The slow ones have the near lanes,
    # so everyone stays in view for the scene's 16 s.
    d, yaw = -1.0, PI
    rng = random.Random(3)
    bodies = fenced_floor(0.85, 0.9, mu=mu) + [
        rough_patch("rough_ground", (0.0, 0.6), half=(0.3, 0.25), mu=mu),
        hill("hill", (0.0, -0.15), half=(0.3, 0.45), mu=mu),
        hexapod_body("hexapod", (-0.62 * d, ys[0]), yaw=yaw, mu=mu),
        caterpillar_body("caterpillar", (-0.45 * d, ys[1]), yaw=yaw, mu=mu),
        quadruped_body("trotter", (-0.62 * d, ys[2]), yaw=yaw, mu=mu),
        worm_body("worm", (-0.45 * d, ys[3]), yaw=yaw, mu=mu),
        millipede_body("millipede", (-0.5 * d, ys[4]), yaw=yaw, mu=mu),
    ]
    for i in range(12):
        r = rng.uniform(0.008, 0.013)
        bodies.append({"name": f"pebble_{i + 1}", "motion": "dynamic", "shape": {"type": "sphere", "r": round(r, 4)},
                       "pos": [round(d * (-0.24 + 0.045 * i + rng.uniform(-0.01, 0.01)), 4), round(ys[4] + rng.uniform(-0.035, 0.035), 4),
                               round(r + 0.0005, 4)], "density": 400.0, "mu": 0.6})
    stand_t, stand_w = -QUAD["foot"][2] + QUAD["rp"], WORM["r"] + 0.004
    checks = [travel_check("hexapod", 0.69, 1.0, 15.0, sign=d), travel_check("caterpillar", 0.38, 1.0, 15.0, sign=d),
              travel_check("trotter", 0.6, 1.0, 15.0, sign=d), travel_check("worm", 0.45, 1.0, 15.0, sign=d),
              travel_check("millipede", 0.35, 1.0, 15.0, sign=d),
              {"label": "trotter goes over the hill: its centre rises 15 mm above its standing height", "type": "value",
               "body": "trotter", "observable": "pos.z", "window": [1.0, duration], "reduce": "max", "min": round(stand_t + 0.015, 4)},
              {"label": "worm goes over the hill: its centre rises 15 mm above its height on the flat", "type": "value",
               "body": "worm", "observable": "pos.z", "window": [1.0, duration], "reduce": "max", "min": round(stand_w + 0.015, 4)},
              upright_check("hexapod", 0.2, duration), upright_check("caterpillar", 0.4, duration),
              upright_check("trotter", 0.4, duration), upright_check("millipede", 0.3, duration),
              upright_check("worm", 0.3, duration),
              {"label": "overlap <= 1.5 mm", "type": "penetration", "frames": "every:24", "max": 0.0015},
              {"label": "deformation stays invertible", "type": "min_detF", "min": 0.4}]
    return scene(sid, "Obstacle course: walkers and crawlers over rough ground, over a hill and through pebbles", bodies, checks,
                 duration, shapes={"hexapod": hexapod_shape(), "quadruped": quadruped_shape(), "worm": worm_shape(),
                                   "caterpillar": caterpillar_shape(), "millipede": millipede_shape()},
                 notes=COMMON_NOTES, demo=DEMO)


def loco_octopus(sid="loco_octopus", duration=12.0, mu=0.8):
    """three octopuses. Each arm lies on the ground and carries its own travelling wave, and all eight are driven by
    the same two coordinates: one crawls on short quick waves, one on long slow ones, and one whose arms all stride
    sideways turns on the spot."""
    lane = 0.5
    bodies = fenced_floor(0.8, 0.78, mu=mu) + [
        octopus_body("octopus", (0.5, lane), yaw=PI, mu=mu),
        octopus_body("octopus_lazy", (0.5, -lane), lam=0.2, a=0.008, b=0.008, f=1.2, yaw=PI, mu=mu),
        octopus_body("octopus_dancer", (0.3, 0.0), crawl=0.0, steer=1.0, yaw=PI, mu=mu),
        toy_ball("ball_1", (0.12, lane + 0.03)), toy_ball("ball_2", (0.12, -lane - 0.03)), toy_ball("ball_3", (-0.2, 0.0), r=0.03)]
    names = ("octopus", "octopus_lazy", "octopus_dancer")
    checks = [travel_check("octopus", 0.33, 1.0, 11.0, sign=-1.0), travel_check("octopus_lazy", 0.35, 1.0, 11.0, sign=-1.0),
              {"label": "octopus_dancer turns on the spot: at least 120 degrees between 1 s and 11 s", "type": "value",
               "body": "octopus_dancer", "observable": "angle_z", "at": 11.0, "delta_from": 1.0, "min": round(math.radians(120.0), 3)},
              {"label": "octopus_dancer stays within 15 mm of where it was (along x)", "type": "value", "body": "octopus_dancer",
               "observable": "pos.x", "at": 11.0, "delta_from": 1.0, "min": -0.015, "max": 0.015}]
    checks += [upright_check(n, 0.1, duration) for n in names]
    checks += [{"label": "overlap <= 3 mm", "type": "penetration", "frames": "every:12", "max": 0.003},
               {"label": "deformation stays invertible (every 6th frame)", "type": "min_detF", "frames": "every:6", "min": 0.4}]
    return scene(sid, "Octopuses: eight arms, each carrying a travelling wave, crawl on short waves, on long waves, and turn on the spot",
                 bodies, checks, duration, shapes={"octopus": octopus_shape()}, notes=COMMON_NOTES, demo=DEMO)


def loco_crabs(sid="loco_crabs", duration=10.0, mu=0.8):
    """three crabs, all facing the camera. They walk sideways on two groups of four legs that step in turn; their
    claws rise and fall, and the fingers of two of them open and close. One circles a post, facing it all the way
    round: its feet also stroke around its centre."""
    R, centre = 0.245, (0.1, -0.34)
    bodies = fenced_floor(0.8, 0.75, mu=mu) + [
        {"name": "post", "motion": "static", "pos": [centre[0], centre[1], 0.04], "mu": 0.5,
         "shape": {"type": "capsule", "r": 0.025, "half_length": 0.04}},
        crab_body("crab", (0.55, 0.52), direction=-1.0, yaw=-0.5 * PI, mu=mu),
        crab_body("crab_quick", (0.6, 0.24), f=3.5, b=0.004, direction=-1.0, yaw=-0.5 * PI, mu=mu),
        crab_body("crab_circling", (centre[0] + R, centre[1]), steer=-0.6, yaw=PI, mu=mu),
        toy_ball("ball_1", (0.2, 0.52)), toy_ball("ball_2", (-0.35, 0.24))]
    names = ("crab", "crab_quick", "crab_circling")
    checks = [travel_check("crab", 0.4, 1.0, 9.0, sign=-1.0), travel_check("crab_quick", 0.55, 1.0, 9.0, sign=-1.0),
              {"label": "crab_circling goes round the post: it turns at least 90 degrees clockwise between 1 s and 9 s", "type": "value",
               "body": "crab_circling", "observable": "angle_z", "at": 9.0, "delta_from": 1.0, "max": -round(math.radians(90.0), 3)}]
    checks += [upright_check(n, 0.1, duration) for n in names]
    checks += [{"label": "overlap <= 1.5 mm", "type": "penetration", "frames": "every:12", "max": 0.0015},
               {"label": "deformation stays invertible (every 6th frame)", "type": "min_detF", "frames": "every:6", "min": 0.4}]
    return scene(sid, "Crabs: sideways on eight legs, claws waving and snapping; one circles a post and faces it all the way round",
                 bodies, checks, duration, shapes={"crab": crab_shape()}, notes=COMMON_NOTES, demo=DEMO)


SCENES = {
    "loco_wave_bars": loco_wave_bars,
    "loco_walkers": loco_walkers,
    "loco_crawlers": loco_crawlers,
    "loco_millipede": loco_millipede,
    "loco_caterpillar": loco_caterpillar,
    "loco_hoppers": loco_hoppers,
    "loco_circle": loco_circle,
    "loco_pen": loco_pen,
    "loco_crowd": loco_crowd,
    "loco_course": loco_course,
    "loco_octopus": loco_octopus,
    "loco_crabs": loco_crabs,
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
