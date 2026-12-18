#!/usr/bin/env python3
"""Generate the parametric-toy example scenes (bodies whose SDF has free shape coordinates).

usage: python3 examples/tools/make_parametric_toys.py [OUT_DIR]     (default: examples/)

Every toy uses the same two ingredients of the sdp-scenario-2 format:

* a material mode (`exp_diag` squash) that contact can deform, and
* shape coordinates on empty `linear` modes that slide SDF features through the body with
  `transform.coord_offset` (an eye on a stalk, a spike, a telescoping leg). They have no mass,
  so each one needs a spring or a damper.

`coord_coupling` joints tie the two together (squeeze the belly, the eyes come out), inside one
body or across bodies. Shape coordinates stay in [0, 1]; the travel is in the offset vector,
because the shape's bounding box is padded by one unit of each coordinate.
"""
import json
import math
import os
import sys

DT = 1.0 / 360.0
PI = math.pi


def norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def quat_z_to(d):
    """Unit quaternion [w, x, y, z] rotating +z onto the unit vector d."""
    d = norm(d)
    c = d[2]
    if c > 1.0 - 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    if c < -1.0 + 1e-12:
        return [0.0, 1.0, 0.0, 0.0]
    ax = norm([-d[1], d[0], 0.0])
    half = 0.5 * math.acos(c)
    s = math.sin(half)
    return [round(math.cos(half), 12), round(ax[0] * s, 12), round(ax[1] * s, 12), 0.0]


def r6(v):
    return [round(float(c), 6) for c in v]


def linear_modes(n):
    """n empty `linear` modes: shape coordinates that move only SDF features (transform.coord_offset)."""
    return [{"type": "linear", "terms": []} for _ in range(n)]


def coord_range(lo, hi, k, d):
    """Coordinate range [lo, hi] held towards 0 by a spring of stiffness k and damping d."""
    return {"min": lo, "max": hi, "spring": {"k": k, "d": d, "rest": 0.0}}


def value(label, body, observable, **kw):
    """A "value" check of one body's observable; kw in output order (window + reduce or at, then min / max)."""
    return {"label": label, "type": "value", "body": body, "observable": observable, **kw}


def scene(sid, title, notes, duration, shapes, bodies, checks, joints=None):
    s = {"format": "sdp-scenario-2", "id": sid, "title": title, "source": "examples/tools/make_parametric_toys.py",
         "notes": notes, "dt": DT, "duration": duration, "output_hz": 60, "gravity": [0.0, 0.0, -9.81],
         "shapes": shapes, "bodies": bodies}
    if joints is not None:
        s["joints"] = joints
    s["checks"] = checks
    return s


def stalk_feature(coord, base, direction, travel, r_ball, r_stalk):
    """A ball on a stalk that slides out of the body along `direction` as coordinate `coord` goes 0 -> 1."""
    d = norm(direction)
    length = travel + 2.0 * r_stalk
    return {
        "type": "transform",
        "offset": r6(base),
        "quat": quat_z_to(d),
        "coord_offset": [[coord] + r6([travel * c for c in d])],
        "child": {
            "type": "union",
            "children": [
                {"shape": {"type": "sphere", "r": r_ball}},
                {"shape": {"type": "capsule", "r": r_stalk, "half_length": round(0.5 * length, 6)}, "offset": [0.0, 0.0, round(-0.5 * length, 6)]},
            ],
        },
    }


# ----------------------------------------------------------------------------------------------
# Squeeze toy: belly + head, two eyes and two ears on stalks
# ----------------------------------------------------------------------------------------------
HEAD_Z = 0.066
EYE_TRAVEL = 0.05
EAR_TRAVEL = 0.05
EYE_BASE, EYE_R = 0.019, 0.0115
EAR_BASE, EAR_R = 0.018, 0.0125


def eye_dir(sy):
    return norm([math.cos(math.radians(26)), sy * math.sin(math.radians(26)), 0.30])


def ear_dir(sy):
    return norm([-0.15, sy * 0.85, 0.5])


def toy_feature_world(toy_pos, squash_g, s0, base, travel, d, s_feat, lift=0.0):
    """World centre of a stalk ball for an upright toy at squash s0 and feature coordinate s_feat."""
    loc = [(HEAD_Z if i == 2 else 0.0) + (base + travel * s_feat) * d[i] for i in range(3)]
    return [toy_pos[i] + math.exp(squash_g[i] * s0) * loc[i] + (lift if i == 2 else 0.0) for i in range(3)]


def squeeze_toy_shape(eye_coord=1, ear_coord=2):
    head = [0.0, 0.0, HEAD_Z]
    feats = []
    for k, dir_of, base, travel, r_ball in ((eye_coord, eye_dir, EYE_BASE, EYE_TRAVEL, EYE_R),
                                            (ear_coord, ear_dir, EAR_BASE, EAR_TRAVEL, EAR_R)):
        for sy in (-1.0, 1.0):
            d = dir_of(sy)
            feats.append(stalk_feature(k, [head[i] + base * d[i] for i in range(3)], d, travel, r_ball, 0.005))
    body = {
        "type": "smooth_union",
        "k": 0.018,
        "children": [
            {"shape": {"type": "sphere", "r": 0.05}},
            {"shape": {"type": "sphere", "r": 0.036}, "offset": head},
            {"shape": {"type": "box", "half": [0.034, 0.034, 0.008], "round": 0.007}, "offset": [0.0, 0.0, -0.044]},
        ],
    }
    return {"type": "union", "children": [body] + feats}


TOY_BASE_Z = 0.0556  # height of the toy origin when its foot rests on z = 0 (the smooth union bulges 3.6 mm below the foot box)


def squeeze_toy_body(name, pos, squash_g, quat=None, E=4500.0, density=900.0):
    b = {
        "name": name,
        "motion": "dynamic",
        "shape": "squeeze_toy",
        "pos": r6(pos),
        "density": density,
        "mu": 0.6,
        "modes": [{"type": "exp_diag", "g": squash_g}] + linear_modes(2),
        "coords": [
            # the squash stops at 0.36, where the couplings below ask for 95 % of the eye travel: a coupling must not ask a
            # feature to go past its own stop
            coord_range(-0.36, 0.36, 0.0, 0.6),
            coord_range(0.0, 1.0, 0.6, 0.05),
            coord_range(0.0, 1.0, 0.6, 0.05),
        ],
        "material": {"E": E, "nu": 0.35},
    }
    if quat:
        b["quat"] = quat
    return b


def squeeze_toy_couplings(name, sign, eye_full=0.38, ear_start=0.10, ear_full=0.42, both_signs=False):
    """Unilateral couplings: eyes >= squash / eye_full, ears >= (squash - ear_start) / (ear_full - ear_start).

    `sign` is the sign of the squash coordinate under compression; with both_signs the toy pops
    when it is squeezed along the mode axis or across it.
    """
    out = []
    signs = (1.0, -1.0) if both_signs else (sign,)
    for sg in signs:
        out.append({"type": "coord_coupling", "unilateral": True, "bias": 0.0,
                    "terms": [{"body": name, "coord": 1, "weight": 1.0}, {"body": name, "coord": 0, "weight": round(-sg / eye_full, 6)}]})
        w = 1.0 / (ear_full - ear_start)
        out.append({"type": "coord_coupling", "unilateral": True, "bias": round(ear_start * w, 6),
                    "terms": [{"body": name, "coord": 2, "weight": 1.0}, {"body": name, "coord": 0, "weight": round(-sg * w, 6)}]})
    return out


def scene_squeeze_toy():
    """Two jaws pinch the belly from the sides; eyes and ears slide out and knock targets."""
    g = [0.5, -1.0, 0.5]
    toy_pos = [0.0, 0.0, TOY_BASE_Z]
    bodies = [
        {"name": "floor", "motion": "static", "shape": {"type": "box", "half": [0.17, 0.15, 0.02], "round": 0.002}, "pos": [0.03, 0.0, -0.02], "mu": 0.7},
        squeeze_toy_body("toy", toy_pos, g),
    ]
    jaw_half_y = 0.009
    for sy, nm in ((-1.0, "jaw_left"), (1.0, "jaw_right")):
        bodies.append({
            "name": nm, "motion": "kinematic",
            "shape": {"type": "box", "half": [0.03, jaw_half_y, 0.02], "round": 0.006},
            "pos": r6([0.0, sy * (0.05 + 0.003 + jaw_half_y), TOY_BASE_Z + 0.002]), "mu": 0.6,
            "kinematic": {"osc_pos": {"axis": [0.0, 1.0, 0.0], "amp": round(-sy * 0.016, 6), "omega": PI, "phase": 0.0}},
        })
    # Targets: a marble on a pedestal in the path of each eye, and a hanging bell above each ear.
    # They are placed where the eye arrives at 40 % and the ear at 20 % of its travel with the belly pinched.
    s0_hit, lift_hit = 0.23, 0.0095
    joints = squeeze_toy_couplings("toy", +1.0)
    for sy, tag in ((-1.0, "l"), (1.0, "r")):
        d = eye_dir(sy)
        e = toy_feature_world(toy_pos, g, s0_hit, EYE_BASE, EYE_TRAVEL, d, 0.40, lift_hit)
        # the marble is larger than the eye and the pedestal is thin, so the eye passes 2.7 mm clear of the pedestal top after the marble is gone
        r_m = 0.016
        c = [e[i] + (EYE_R + r_m) * d[i] for i in range(3)]
        top = c[2] - r_m
        bodies.append({"name": "pedestal_" + tag, "motion": "static", "shape": {"type": "box", "half": [0.004, 0.004, round(0.5 * top, 6)]},
                       "pos": r6([c[0], c[1], 0.5 * top]), "mu": 0.5})
        bodies.append({"name": "marble_" + tag, "motion": "dynamic", "shape": {"type": "sphere", "r": r_m}, "pos": r6([c[0], c[1], c[2] + 0.0001]), "density": 400.0, "mu": 0.4})
        d = ear_dir(sy)
        e = toy_feature_world(toy_pos, g, s0_hit, EAR_BASE, EAR_TRAVEL, d, 0.20, lift_hit)
        c = [e[i] + (EAR_R + 0.009) * d[i] for i in range(3)]
        arm = 0.04
        bodies.append({"name": "bell_" + tag, "motion": "dynamic", "shape": {"type": "sphere", "r": 0.009}, "pos": r6(c), "mass": 0.006, "mu": 0.3})
        joints.append({"type": "hinge", "a": None, "pa": r6([c[0], c[1], c[2] + arm]), "b": "bell_" + tag, "pb": [0.0, 0.0, arm],
                       "axis_a": [1, 0, 0], "axis_b": [1, 0, 0],
                       "spring": {"stiffness": 0.0, "damping": 1.5e-4, "rest": 0.0, "ref_a": [0, 0, -1], "ref_b": [0, 0, -1]}})
    checks = [
        value("jaws pinch the belly (squash coordinate >= 0.25)", "toy", "s.0", window=[0.2, 4.0], reduce="max", min=0.25),
        value("eyes slide out past 70 % of their travel", "toy", "s.1", window=[0.2, 4.0], reduce="max", min=0.70),
        value("ears slide out past 50 % of their travel", "toy", "s.2", window=[0.2, 4.0], reduce="max", min=0.50),
        value("eyes and ears are back in when the jaws open (t = 1.5 s)", "toy", "s.1", at=1.5, max=0.12),
        value("left eye knocks its marble off the pedestal", "marble_l", "com.z", at=4.0, max=0.03),
        value("right eye knocks its marble off the pedestal", "marble_r", "com.z", at=4.0, max=0.03),
        value("left ear swings its bell >= 10 deg", "bell_l", "rot_from_initial", window=[0.2, 4.0], reduce="max", min=0.175),
        value("right ear swings its bell >= 10 deg", "bell_r", "rot_from_initial", window=[0.2, 4.0], reduce="max", min=0.175),
        value("marbles and bells are not touched before the jaws close (t = 0.1 s)", "marble_l", "speed", window=[0.0, 0.1], reduce="max", max=0.01),
        value("toy stays between the jaws", "toy", "com.x", window=[0.0, 4.0], reduce="maxabs", max=0.02),
        {"label": "material map stays invertible (det F >= 0.3)", "type": "min_detF", "min": 0.3},
        {"label": "deepest overlap", "type": "penetration", "frames": "every:3", "max": 0.0015},
    ]
    return scene(
        "squeeze_toy",
        "Squeeze toy: jaws pinch the belly, eyes and ears slide out on stalks and knock marbles and bells",
        "One body, three coordinates. s0 is a volume-preserving squash along the jaw axis (material mode). s1 and s2 are shape "
        "coordinates: they slide the eye and ear SDF features out of the head (transform.coord_offset on empty linear modes). "
        "Unilateral coord_couplings make the eyes follow the squash and the ears follow it past a threshold.",
        4.0, {"squeeze_toy": squeeze_toy_shape()}, bodies, checks, joints)


# ----------------------------------------------------------------------------------------------
# Lander: a rigid hull on four telescoping legs, each leg its own sprung shape coordinate
# ----------------------------------------------------------------------------------------------
LEG_TRAVEL = 0.04
LEG_XY = 0.046
LEG_FOOT_Z = -0.062  # foot centre below the hull origin with the leg extended
LEG_FOOT_R = 0.011
LEG_CORNERS = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))  # (sx, sy) of legs 0..3


def lander_shape(sprung=True):
    legs = []
    for k, (sx, sy) in enumerate(LEG_CORNERS):
        leg = {
            "type": "transform", "offset": [sx * LEG_XY, sy * LEG_XY, 0.0],
            "child": {"type": "union", "children": [
                {"shape": {"type": "capsule", "r": 0.006, "half_length": 0.031}, "offset": [0.0, 0.0, -0.031]},
                {"shape": {"type": "sphere", "r": LEG_FOOT_R}, "offset": [0.0, 0.0, LEG_FOOT_Z]},
            ]},
        }
        if sprung:
            leg["coord_offset"] = [[k, 0.0, 0.0, LEG_TRAVEL]]
        legs.append(leg)
    hull = {"type": "smooth_union", "k": 0.012, "children": [
        {"shape": {"type": "box", "half": [0.062, 0.062, 0.016], "round": 0.008}, "offset": [0.0, 0.0, 0.006]},
        {"shape": {"type": "sphere", "r": 0.03}, "offset": [0.0, 0.0, 0.026]},
    ]}
    return {"type": "union", "children": [hull] + legs}


def lander_body(name, pos, k_leg=0.38, d_leg=0.008, mass=0.6, sprung=True, shape=None):
    b = {"name": name, "motion": "dynamic", "shape": shape or ("lander" if sprung else "lander_rigid"), "pos": r6(pos), "mass": mass, "mu": 0.7}
    if sprung:
        b["modes"] = linear_modes(4)
        b["coords"] = [coord_range(0.0, 1.0, k_leg, d_leg) for _ in range(4)]
    return b


def scene_sprung_lander():
    """Two landers drop on pads that are raised under one diagonal: sprung legs keep the hull level, rigid legs leave it rocked over."""
    pad_h = 0.016
    bodies = [{"name": "ground", "motion": "static", "shape": {"type": "box", "half": [0.24, 0.14, 0.02], "round": 0.002}, "pos": [0.0, 0.0, -0.02], "mu": 0.8}]
    rest_z = -LEG_FOOT_Z + LEG_FOOT_R
    for tag, cx, sprung in (("sprung", -0.11, True), ("rigid", 0.11, False)):
        for k, (sx, sy) in enumerate(LEG_CORNERS):
            if sx * sy < 0.0:
                bodies.append({"name": "pad_%s_%d" % (tag, k), "motion": "static", "shape": {"type": "box", "half": [0.02, 0.02, round(0.5 * pad_h, 6)], "round": 0.002},
                               "pos": r6([cx + sx * LEG_XY, sy * LEG_XY, 0.5 * pad_h]), "mu": 0.8})
        # both start tipped 2 degrees about the raised diagonal, so the rigid twin does not balance on two feet
        body = lander_body("lander_" + tag, [cx, 0.0, rest_z + pad_h + 0.015], sprung=sprung)
        half = 0.5 * math.radians(2.0)
        body["quat"] = [round(math.cos(half), 12), round(math.sin(half) / math.sqrt(2.0), 12), round(-math.sin(half) / math.sqrt(2.0), 12), 0.0]
        bodies.append(body)
    checks = [
        value("sprung hull settles level over the uneven pads (tilt <= 2 deg)", "lander_sprung", "tilt", at=3.0, max=0.035),
        value("rigid-legged twin is left rocked over on the same pads (tilt >= 8 deg)", "lander_rigid", "tilt", at=3.0, min=0.14),
        value("leg on a raised pad is shorter (s.1 >= 0.35)", "lander_sprung", "s.1", at=3.0, min=0.35),
        value("other leg on a raised pad is shorter (s.2 >= 0.35)", "lander_sprung", "s.2", at=3.0, min=0.35),
        value("leg on bare ground carries load (s.0 >= 0.02)", "lander_sprung", "s.0", at=3.0, min=0.02),
        value("leg on bare ground stays long (s.0 <= 0.25)", "lander_sprung", "s.0", at=3.0, max=0.25),
        value("legs take up the landing (leg 1 compresses past 0.6 at touchdown)", "lander_sprung", "s.1", window=[0.0, 1.0], reduce="max", min=0.6),
        {"label": "sprung lander comes to rest", "type": "rms_speed", "bodies": ["lander_sprung"], "at": 3.0, "max": 0.004},
        {"label": "deepest overlap", "type": "penetration", "frames": "every:3", "max": 0.001},
    ]
    return scene(
        "sprung_lander",
        "Two landers on uneven pads: four sprung telescoping legs keep one hull level, the rigid-legged twin rocks over",
        "Both hulls are rigid and both sets of pads are raised 16 mm under one diagonal. On the left each leg is an SDF feature that slides into the hull "
        "along its own free shape coordinate (spring + damper, no mass); ground contact on a foot pushes that coordinate directly, so the four legs settle "
        "at different lengths and the hull stays level. On the right the same shape has fixed legs and ends up tipped onto three feet.",
        3.0, {"lander": lander_shape(True), "lander_rigid": lander_shape(False)}, bodies, checks)


# ----------------------------------------------------------------------------------------------
# Puffer: a soft ball whose spikes slide out when it is squashed
# ----------------------------------------------------------------------------------------------
PUFF_R = 0.04
SPIKE_TRAVEL = 0.04


def puffer_shape(spike_coord=1):
    # each spike is a capsule that lies hidden along a radius and slides outward
    spike = {"type": "transform", "offset": [0.016, 0.0, 0.0], "quat": quat_z_to([1.0, 0.0, 0.0]), "coord_offset": [[spike_coord, SPIKE_TRAVEL, 0.0, 0.0]],
             "child": {"type": "capsule", "r": 0.0065, "half_length": 0.016}}
    ring = {"type": "polar_repeat", "count": 8, "child": spike}
    tilted = []
    for tilt, phase in ((18.0, 22.5), (-18.0, 22.5)):  # shallow enough to stay clear of the floor and the press when squashed
        qy = [round(math.cos(math.radians(-tilt) / 2), 12), 0.0, round(math.sin(math.radians(-tilt) / 2), 12), 0.0]
        sp = {"type": "transform", "quat": qy, "child": spike}
        qz = [round(math.cos(math.radians(phase) / 2), 12), 0.0, 0.0, round(math.sin(math.radians(phase) / 2), 12)]
        tilted.append({"type": "transform", "quat": qz, "child": {"type": "polar_repeat", "count": 4, "child": sp}})
    return {"type": "union", "children": [{"shape": {"type": "sphere", "r": PUFF_R}}, ring] + tilted}


def puffer_body(name, pos, density=700.0, E=6000.0):
    return {
        "name": name, "motion": "dynamic", "shape": "puffer", "pos": r6(pos), "density": density, "mu": 0.6,
        "modes": [{"type": "exp_diag", "g": [-0.5, -0.5, 1.0]}] + linear_modes(1),
        "coords": [coord_range(-0.36, 0.3, 0.0, 0.5), coord_range(0.0, 1.0, 0.4, 0.04)],
        "material": {"E": E, "nu": 0.35},
    }


def puffer_couplings(name, full=0.38):  # deeper than the deepest squash a press can reach, so the coupling never asks for more than the stop
    return [{"type": "coord_coupling", "unilateral": True, "bias": 0.0,
             "terms": [{"body": name, "coord": 1, "weight": 1.0}, {"body": name, "coord": 0, "weight": round(1.0 / full, 6)}]}]


def scene_puffer_press():
    """A press squashes a puffer; its spikes slide out and topple a ring of pegs."""
    bodies = [
        {"name": "floor", "motion": "static", "shape": {"type": "box", "half": [0.2, 0.2, 0.02], "round": 0.002}, "pos": [0.0, 0.0, -0.02], "mu": 0.7},
        puffer_body("puffer", [0.0, 0.0, PUFF_R + 0.0005]),
        {"name": "press", "motion": "kinematic", "shape": {"type": "box", "half": [0.03, 0.03, 0.008], "round": 0.004},
         "pos": r6([0.0, 0.0, 2.0 * PUFF_R + 0.003 + 0.008]), "mu": 0.6,
         "kinematic": {"osc_pos": {"axis": [0.0, 0.0, 1.0], "amp": -0.024, "omega": PI, "phase": 0.0}}},
    ]
    names = []
    peg_h = 0.034
    ring_r = 0.066  # peg faces 20 mm clear of the resting ball, inside the reach of the extended spikes
    for i in range(8):
        th = 2.0 * PI * i / 8.0
        nm = "peg_%d" % i
        names.append(nm)
        half_th = 0.5 * th
        bodies.append({"name": nm, "motion": "dynamic", "shape": {"type": "box", "half": [0.006, 0.014, peg_h], "round": 0.002},
                       "pos": r6([ring_r * math.cos(th), ring_r * math.sin(th), peg_h + 0.0002]),
                       "quat": [round(math.cos(half_th), 12), 0.0, 0.0, round(math.sin(half_th), 12)], "density": 500.0, "mu": 0.5})
    checks = [
        value("press squashes the puffer (s.0 <= -0.25)", "puffer", "s.0", window=[0.2, 2.0], reduce="min", max=-0.25),
        value("spikes slide out past 65 % of their travel", "puffer", "s.1", window=[0.2, 2.0], reduce="max", min=0.65),
        value("spikes are back in after the press lifts (t = 1.6 s)", "puffer", "s.1", at=1.6, max=0.15),
        value("pegs stand until the press comes down (t = 0.1 s)", "peg_0", "tilt", at=0.1, max=0.02),
        {"label": "all 8 pegs are pushed over", "type": "displaced_count", "bodies": names, "at": 2.0, "min_displacement": 0.015, "min": 8},
        {"label": "material map stays invertible (det F >= 0.3)", "type": "min_detF", "min": 0.3},
        {"label": "deepest overlap", "type": "penetration", "frames": "every:3", "max": 0.0015},
    ]
    return scene(
        "puffer_press",
        "Puffer: a press squashes a soft ball, 16 spikes slide out of it and topple a ring of pegs",
        "s0 is a material squash; s1 is one shape coordinate that slides all 16 spike features outward (polar_repeat over a "
        "transform.coord_offset). A unilateral coord_coupling makes the spikes follow the squash.",
        2.0, {"puffer": puffer_shape()}, bodies, checks, puffer_couplings("puffer"))


# ----------------------------------------------------------------------------------------------
# Toy box: a tray of the toys above plus loose balls and blocks, to play with in the live demo
# ----------------------------------------------------------------------------------------------
def scene_toy_box():
    """Sandbox for the demo's grab tool. Scripted part: a weight lands on the squeeze toy, a ball on the puffer, the lander drops."""
    hx, hy, wall_h = 0.30, 0.22, 0.03
    # the table is much wider than the walled tray, so things flung over the walls land on something
    bodies = [{"name": "table", "motion": "static", "shape": {"type": "box", "half": [0.75, 0.6, 0.02], "round": 0.002}, "pos": [0.0, 0.0, -0.02], "mu": 0.7}]
    for nm, pos, half in (("wall_xp", [hx + 0.01, 0.0, wall_h], [0.01, hy + 0.02, wall_h]), ("wall_xm", [-hx - 0.01, 0.0, wall_h], [0.01, hy + 0.02, wall_h]),
                          ("wall_yp", [0.0, hy + 0.01, wall_h], [hx, 0.01, wall_h]), ("wall_ym", [0.0, -hy - 0.01, wall_h], [hx, 0.01, wall_h])):
        bodies.append({"name": nm, "motion": "static", "shape": {"type": "box", "half": half, "round": 0.002}, "pos": r6(pos), "mu": 0.6})

    # squeeze toy that pops when squashed from above or pinched from the sides
    toy_xy = [-0.15, 0.04]
    bodies.append(squeeze_toy_body("squeezy", [toy_xy[0], toy_xy[1], TOY_BASE_Z], [-0.5, -0.5, 1.0]))
    joints = squeeze_toy_couplings("squeezy", -1.0, both_signs=True)
    head_top = TOY_BASE_Z + HEAD_Z + 0.036
    # Offset the weight by 7 mm on each axis so it tips off after compressing the toy.
    bodies.append({"name": "weight", "motion": "dynamic", "shape": {"type": "box", "half": [0.034, 0.034, 0.018], "round": 0.005},
                   "pos": r6([toy_xy[0] + 0.007, toy_xy[1] + 0.007, head_top + 0.018 + 0.05]), "density": 5000.0, "mu": 0.6})

    bodies.append(puffer_body("puffer", [0.04, -0.09, PUFF_R + 0.0005]))
    joints += puffer_couplings("puffer")
    bodies.append({"name": "cannonball", "motion": "dynamic", "shape": {"type": "sphere", "r": 0.028}, "pos": r6([0.04, -0.09, 2.0 * PUFF_R + 0.028 + 0.04]), "density": 4000.0, "mu": 0.5})

    bodies.append(lander_body("lander", [0.16, 0.09, -LEG_FOOT_Z + LEG_FOOT_R + 0.03]))

    loose = [
        ("ball_a", {"type": "sphere", "r": 0.02}, [-0.02, 0.12, 0.0202], 700.0),
        ("ball_b", {"type": "sphere", "r": 0.024}, [-0.22, -0.12, 0.0242], 700.0),
        ("ball_c", {"type": "sphere", "r": 0.016}, [0.2, -0.14, 0.0162], 900.0),
        ("brick_a", {"type": "box", "half": [0.03, 0.018, 0.014], "round": 0.003}, [-0.09, -0.14, 0.0142], 800.0),
        ("brick_b", {"type": "box", "half": [0.022, 0.022, 0.022], "round": 0.004}, [0.24, 0.0, 0.0222], 800.0),
        ("ring", {"type": "torus", "R": 0.03, "r": 0.009}, [0.02, 0.05, 0.0092], 800.0),
    ]
    for nm, shp, pos, rho in loose:
        bodies.append({"name": nm, "motion": "dynamic", "shape": shp, "pos": r6(pos), "density": rho, "mu": 0.5})
    dyn = [b["name"] for b in bodies if b["motion"] == "dynamic"]
    checks = [
        value("weight squashes the squeeze toy (s.0 <= -0.18)", "squeezy", "s.0", window=[0.0, 1.5], reduce="min", max=-0.18),
        value("its eyes slide out under the weight (s.1 >= 0.45)", "squeezy", "s.1", window=[0.0, 1.5], reduce="max", min=0.45),
        value("its ears slide out too (s.2 >= 0.25)", "squeezy", "s.2", window=[0.0, 1.5], reduce="max", min=0.25),
        value("eyes and ears go back in once the weight has slid off (t = 3 s)", "squeezy", "s.2", at=3.0, max=0.05),
        value("puffer spikes come out when the cannonball lands (s.1 >= 0.2)", "puffer", "s.1", window=[0.0, 1.5], reduce="max", min=0.2),
        value("lander legs take up its landing (s.0 >= 0.25)", "lander", "s.0", window=[0.0, 1.0], reduce="max", min=0.25),
        {"label": "everything stays in the tray", "type": "contained", "bodies": dyn, "at": 3.0, "box": [[-hx - 0.005, -hy - 0.005, -0.005], [hx + 0.005, hy + 0.005, 0.4]]},
        {"label": "material maps stay invertible (det F >= 0.3)", "type": "min_detF", "min": 0.3},
        {"label": "deepest overlap", "type": "penetration", "frames": "every:3", "max": 0.0015},
    ]
    return scene(
        "toy_box",
        "Toy box: squeeze toy, puffer, sprung lander and loose pieces in a tray, for the demo's grab tool",
        "A sandbox for the live demo: drag any body to grab and fling it. On its own, a weight lands 10 mm off-centre on the squeeze toy "
        "(eyes and ears slide out, and go back in once it has slid off; a centred weight would sit on an unstable balance), a cannonball "
        "lands on the puffer (spikes slide out) and the lander drops on its sprung legs. The squeeze toy here pops when it "
        "is squashed from above or pinched from the sides (two unilateral couplings per feature).",
        3.0, {"squeeze_toy": squeeze_toy_shape(), "puffer": puffer_shape(), "lander": lander_shape(True)},
        bodies, checks, joints)


SCENES = {
    "squeeze_toy": scene_squeeze_toy,
    "sprung_lander": scene_sprung_lander,
    "puffer_press": scene_puffer_press,
    "toy_box": scene_toy_box,
}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    only = sys.argv[2:]
    for name, fn in SCENES.items():
        if only and name not in only:
            continue
        path = os.path.join(out_dir, name + ".json")
        with open(path, "w") as f:
            json.dump(fn(), f, indent=1)
            f.write("\n")
        print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
