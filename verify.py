#!/usr/bin/env python3
"""Independent verifier and geometry/physics reference for sdp-scenario-2 trajectories.

Usage:
  python3 verify.py validate scenarios/*.json
  python3 verify.py check scenarios/01_crossed_lenses.json results/01_crossed_lenses
  python3 verify.py suite scenarios results
  python3 verify.py hashes scenarios/*.json
  python3 verify.py selftest
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
import numpy as np


FORMAT_SCENARIO = "sdp-scenario-2"
FORMAT_TRAJ_JSON = "sdp-trajectory-1"
FORMAT_TRAJ_BIN = "sdp-trajectory-bin-1"

# Populated once scenarios/*.json are finalized; enforced by `check`, `score`, and `suite`
# so benchmark scenario files can never be modified to weaken checks.
SCENARIO_SHA256: dict[str, str] = {
    "01_crossed_lenses.json": "c511cfeebc25079194b721b91d7abb7544f3f33387512a8eebe5dab317cfbec4",
    "02_bowl_and_jacks.json": "55b41ad6b0f63a8d08fb00c381c9e43097ab85dd867ae6a15bca1da8ff141219",
    "03_gyroid_sorter.json": "dc36931330130b58e5a3cd371d346fbfaab0a992d9b3d3134c337dde8ac8371a",
    "04_vthread_nut_and_bolt.json": "f03b961bff02a7e590113a91c79d9c53d6cc4fd4ca3a30f36c10664334d7bef6",
    "05_mechanical_clock.json": "59ce938ece57b337e62df897cabd5797979e21861c9b4e5cd9e0324f2db78c63",
    "06_all_terrain_car.json": "4e91e2ba9c4837969a3b8baaaf3b0e5f380fac4b8b5c93192fe79104518584a0",
    "07_squishy_toy_stack.json": "29851af1a7995488b82c0ea0eafa730adcdded0c7ec7d1372bfaaced9465410b",
    "08_portable_hole_and_wave.json": "37f121f0abef1b079d88c87ae35be5dc03123fc94540b9a33e56771e70918a78",
    "09_conservation_oracles.json": "f36f1bb561175a525fec27d512af9de51afa1ba182a870c3a5701ff3ce17e881",
    "10_chains_squash_and_scale.json": "c739907c9158ffddd3f9d2daf54c83ee7e5ababe16ac21a5d43b352ae676a1f7",
    "11_deformable_zoo_pile.json": "53da335017792f4c573347eaa653adec0ea2bfbe532b66a42d839d1594fe3b63",
    "12_thin_plates_and_cards.json": "752910a56ad176d5c63b545ae85f795cafa72c3f8130437cd9a92a987e4f9cff",
    "13_gyroid_blocks_16k.json": "1016eb499e796e830385b139e75a110c9946e780d33ae2d38347fe7d45ec0fa2",
    "14_gyroid_stack_100k.json": "cb1fe38b62d55f609f17ce52356d3d84bd05b22a96e3ad0434818779b6558d08",
}


# ---------------------------------------------------------------------------
# Quaternion & rotation utilities ([w, x, y, z], active body-to-world)
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def axis_angle_quat(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-15 or abs(angle) < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0])
    a = a / n
    h = 0.5 * angle
    return np.array([math.cos(h), *(a * math.sin(h))])


def expmap(w: np.ndarray) -> np.ndarray:
    return quat_to_mat(axis_angle_quat(w, float(np.linalg.norm(w))))


def rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    tr = float(np.trace(Ra.T @ Rb))
    return math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


# ---------------------------------------------------------------------------
# Safe portable math evaluator for `expr` shapes
# ---------------------------------------------------------------------------

def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0)
    return np.minimum(a, b) - (h * h) / np.maximum(4.0 * k, 1e-30)


def _nary_min(*args):
    res = args[0]
    for a in args[1:]:
        res = np.minimum(res, a)
    return res


def _nary_max(*args):
    res = args[0]
    for a in args[1:]:
        res = np.maximum(res, a)
    return res


_EXPR_FUNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "atan2": np.arctan2,
    "sqrt": lambda u: np.sqrt(np.maximum(u, 0.0)),
    "abs": np.abs,
    "min": _nary_min,
    "max": _nary_max,
    "clamp": np.clip,
    "hypot": np.hypot,
    "sign": np.sign,
    "round": np.round,
    "floor": np.floor,
    "sq": lambda u: u * u,
    "smin": _smin,
}

_ALLOWED_AST = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Load,
)

_PARAM_NAMES = frozenset(("s0", "s1", "s2", "s3", "t"))


class CompiledExpr:
    """Validated portable scalar math expression with optional `let k = expr;` statements."""

    def __init__(self, source: str, extra_vars: dict[str, float] | None = None):
        self.source = source
        self.extra_vars = {k: float(v) for k, v in (extra_vars or {}).items()}
        parts = [stmt.strip() for stmt in source.split(";") if stmt.strip()]
        if not parts:
            raise ValueError("Empty expr string")
        self.lets: list[tuple[str, ast.AST]] = []
        self.free_names: set[str] = set()
        bound_names: set[str] = set(self.extra_vars.keys()) | {"x", "y", "z", "pi", "tau"}
        for stmt in parts[:-1]:
            if not stmt.startswith("let ") or "=" not in stmt:
                raise ValueError(f"Expected 'let name = expr' in {stmt!r}")
            lhs, rhs = stmt[4:].split("=", 1)
            name = lhs.strip()
            if not name.isidentifier() or name in _EXPR_FUNCS:
                raise ValueError(f"Invalid let binding name {name!r}")
            tree = ast.parse(rhs.strip(), mode="eval")
            self._validate(tree, bound_names)
            bound_names.add(name)
            self.lets.append((name, tree))
        ret = parts[-1]
        if ret.startswith("return "):
            ret = ret[7:].strip()
        self.final = ast.parse(ret, mode="eval")
        self._validate(self.final, bound_names)
        self.parametric = bool(self.free_names & _PARAM_NAMES)

    def _validate(self, tree: ast.AST, bound_names: set[str]):
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_AST):
                raise ValueError(f"Disallowed syntax {type(node).__name__} in expr: {self.source}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in _EXPR_FUNCS:
                    raise ValueError(f"Unknown function in expr: {ast.dump(node.func)}")
            elif isinstance(node, ast.Name) and node.id not in _EXPR_FUNCS and node.id not in bound_names:
                self.free_names.add(node.id)

    def eval(self, X: np.ndarray, s: np.ndarray | None, t: float) -> np.ndarray:
        env: dict[str, np.ndarray | float] = {
            "pi": math.pi,
            "tau": 2.0 * math.pi,
            "t": float(t),
            "s0": 0.0,
            "s1": 0.0,
            "s2": 0.0,
            "s3": 0.0,
            **self.extra_vars,
            "x": X[:, 0],
            "y": X[:, 1],
            "z": X[:, 2],
        }
        if s is not None:
            for k in range(len(s)):
                env[f"s{k}"] = float(s[k])
        for name, tree in self.lets:
            env[name] = self._eval_node(tree.body, env)
        out = self._eval_node(self.final.body, env)
        if np.ndim(out) == 0:
            return np.full(len(X), float(out))
        return np.asarray(out, dtype=float)

    def _eval_node(self, node: ast.AST, env: dict):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Undefined variable {node.id!r} in expr")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = self._eval_node(node.operand, env)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            l = self._eval_node(node.left, env)
            r = self._eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
        if isinstance(node, ast.Call):
            fn = _EXPR_FUNCS[node.func.id]
            args = [self._eval_node(a, env) for a in node.args]
            return fn(*args)
        raise ValueError(f"Unhandled AST node {node}")


# ---------------------------------------------------------------------------
# Composable Signed Distance Shapes
# ---------------------------------------------------------------------------

class Shape:
    lipschitz: float = 1.0
    parametric: bool = False
    _ext_cache: float | None = None

    def sdf(self, X: np.ndarray, s: np.ndarray | None = None, t: float = 0.0) -> np.ndarray:
        raise NotImplementedError

    def grad(self, X: np.ndarray, s: np.ndarray | None = None, t: float = 0.0, eps: float = 1e-6) -> np.ndarray:
        g = np.empty_like(X, dtype=float)
        for i in range(3):
            d = np.zeros(3)
            d[i] = eps
            g[:, i] = (self.sdf(X + d, s, t) - self.sdf(X - d, s, t)) / (2.0 * eps)
        return g

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def min_extent(self) -> float:
        if self._ext_cache is None:
            lo, hi = self.bbox()
            self._ext_cache = float(np.min(hi - lo))
        return self._ext_cache


class SphereShape(Shape):
    def __init__(self, r: float):
        self.r = float(r)
        if self.r <= 0:
            raise ValueError("sphere radius must be positive")

    def sdf(self, X, s=None, t=0.0):
        return np.linalg.norm(X, axis=-1) - self.r

    def bbox(self):
        b = np.full(3, self.r)
        return -b, b


class BoxShape(Shape):
    def __init__(self, half, round_: float = 0.0):
        self.h = np.asarray(half, dtype=float)
        self.rr = float(round_)
        if self.h.shape != (3,) or np.any(self.h <= 0) or self.rr < 0 or self.rr > np.min(self.h) + 1e-12:
            raise ValueError(f"Invalid box half={half}, round={round_}")
        self.core = self.h - self.rr

    def sdf(self, X, s=None, t=0.0):
        q = np.abs(X) - self.core
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0) - self.rr

    def bbox(self):
        return -self.h.copy(), self.h.copy()


class CapsuleShape(Shape):
    def __init__(self, r: float, half_length: float):
        self.r = float(r)
        self.a = float(half_length)
        if self.r <= 0 or self.a < 0:
            raise ValueError("Invalid capsule dimensions")

    def sdf(self, X, s=None, t=0.0):
        p = X.copy()
        p[:, 2] -= np.clip(X[:, 2], -self.a, self.a)
        return np.linalg.norm(p, axis=-1) - self.r

    def bbox(self):
        b = np.array([self.r, self.r, self.r + self.a])
        return -b, b


class TorusShape(Shape):
    def __init__(self, R: float, r: float):
        self.R = float(R)
        self.r = float(r)
        if self.R <= 0 or self.r <= 0:
            raise ValueError("Invalid torus radii")

    def sdf(self, X, s=None, t=0.0):
        q0 = np.hypot(X[:, 0], X[:, 1]) - self.R
        return np.hypot(q0, X[:, 2]) - self.r

    def bbox(self):
        b = np.array([self.R + self.r, self.R + self.r, self.r])
        return -b, b


class TransformShape(Shape):
    def __init__(self, child: Shape, offset=None, quat=None, scale: float = 1.0, coord_offset=None):
        self.child = child
        self.offset = np.asarray(offset if offset is not None else [0, 0, 0], dtype=float)
        self.R = quat_to_mat(np.asarray(quat if quat is not None else [1, 0, 0, 0], dtype=float))
        self.scale = float(scale)
        if self.scale <= 0:
            raise ValueError("transform scale must be positive")
        self.coord_offset = [(int(k), np.asarray(d, dtype=float)) for k, *d in (coord_offset or [])]
        self.parametric = child.parametric or bool(self.coord_offset)
        self.lipschitz = child.lipschitz

    def sdf(self, X, s=None, t=0.0):
        off = self.offset
        if self.coord_offset and s is not None:
            off = off + sum(float(s[k]) * d for k, d in self.coord_offset if k < len(s))
        local = ((X - off) @ self.R) / self.scale
        return self.scale * self.child.sdf(local, s, t)

    def bbox(self):
        lo, hi = self.child.bbox()
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        w = (corners * self.scale) @ self.R.T + self.offset
        pad = sum(np.abs(d) for _, d in self.coord_offset) if self.coord_offset else 0.0
        return w.min(axis=0) - pad, w.max(axis=0) + pad


class BooleanShape(Shape):
    def __init__(self, kind: str, children: list[Shape], round_: float = 0.0, k: float = 0.0):
        self.kind = kind
        self.children = children
        self.rr = float(round_)
        self.k = float(k)
        self.parametric = any(c.parametric for c in children)
        self.lipschitz = max(c.lipschitz for c in children)

    def sdf(self, X, s=None, t=0.0):
        vals = [c.sdf(X, s, t) for c in self.children]
        if self.kind == "union":
            res = np.min(vals, axis=0)
        elif self.kind == "smooth_union":
            res = vals[0]
            for v in vals[1:]:
                res = _smin(res, v, self.k)
        elif self.kind == "intersect":
            res = np.max(vals, axis=0)
        elif self.kind == "difference":
            res = np.maximum(vals[0], -vals[1])
        else:
            raise ValueError(self.kind)
        return res - self.rr

    def bbox(self):
        if self.kind == "difference":
            lo, hi = self.children[0].bbox()
            return lo - self.rr, hi + self.rr
        if self.kind == "intersect":
            los, his = zip(*(c.bbox() for c in self.children))
            return np.max(los, axis=0) - self.rr, np.min(his, axis=0) + self.rr
        los, his = zip(*(c.bbox() for c in self.children))
        return np.min(los, axis=0) - self.rr - self.k, np.max(his, axis=0) + self.rr + self.k


class ShellShape(Shape):
    def __init__(self, child: Shape, thickness: float, round_: float = 0.0):
        self.child = child
        self.w = float(thickness)
        self.rr = float(round_)
        if self.w <= 0:
            raise ValueError("shell thickness must be positive")
        self.parametric = child.parametric
        self.lipschitz = child.lipschitz

    def sdf(self, X, s=None, t=0.0):
        return np.abs(self.child.sdf(X, s, t)) - self.w - self.rr

    def bbox(self):
        lo, hi = self.child.bbox()
        pad = self.w + self.rr
        return lo - pad, hi + pad


class ExtrudeShape(Shape):
    def __init__(self, child: Shape, half_height: float, round_: float = 0.0):
        self.child = child
        self.h = float(half_height)
        self.rr = float(round_)
        self.parametric = child.parametric
        self.lipschitz = child.lipschitz

    def sdf(self, X, s=None, t=0.0):
        p2 = np.column_stack([X[:, 0], X[:, 1], np.zeros(len(X))])
        d2 = self.child.sdf(p2, s, t)
        dz = np.abs(X[:, 2]) - self.h
        return np.hypot(np.maximum(d2, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(d2, dz), 0.0) - self.rr

    def bbox(self):
        lo, hi = self.child.bbox()
        return np.array([lo[0], lo[1], -self.h]) - self.rr, np.array([hi[0], hi[1], self.h]) + self.rr


class RevolveShape(Shape):
    def __init__(self, child: Shape, R: float, round_: float = 0.0):
        self.child = child
        self.R = float(R)
        self.rr = float(round_)
        self.parametric = child.parametric
        self.lipschitz = child.lipschitz

    def sdf(self, X, s=None, t=0.0):
        q = np.column_stack([np.hypot(X[:, 0], X[:, 1]) - self.R, X[:, 2], np.zeros(len(X))])
        return self.child.sdf(q, s, t) - self.rr

    def bbox(self):
        lo, hi = self.child.bbox()
        rmax = self.R + max(abs(lo[0]), abs(hi[0])) + self.rr
        return np.array([-rmax, -rmax, lo[1] - self.rr]), np.array([rmax, rmax, hi[1] + self.rr])


class PolarRepeatShape(Shape):
    def __init__(self, count: int, child: Shape):
        self.count = int(count)
        if self.count < 1:
            raise ValueError("polar_repeat count must be >= 1")
        self.child = child
        self.pitch = 2.0 * math.pi / self.count
        self.parametric = child.parametric
        self.lipschitz = child.lipschitz

    def sdf(self, X, s=None, t=0.0):
        ang = np.arctan2(X[:, 1], X[:, 0])
        sector = np.round(ang / self.pitch) * self.pitch
        cs, sn = np.cos(sector), np.sin(sector)
        u = X[:, 0] * cs + X[:, 1] * sn
        v = -X[:, 0] * sn + X[:, 1] * cs
        return self.child.sdf(np.column_stack([u, v, X[:, 2]]), s, t)

    def bbox(self):
        lo, hi = self.child.bbox()
        rmax = math.hypot(max(abs(lo[0]), abs(hi[0])), max(abs(lo[1]), abs(hi[1])))
        return np.array([-rmax, -rmax, lo[2]]), np.array([rmax, rmax, hi[2]])


class ExprShape(Shape):
    def __init__(self, expr: str, bounds, lipschitz: float = 1.0, vars_: dict | None = None):
        self.compiled = CompiledExpr(expr, vars_)
        self.b = np.asarray(bounds, dtype=float)
        if self.b.shape != (3,) or np.any(self.b <= 0):
            raise ValueError(f"Invalid expr bounds {bounds}")
        self.lipschitz = float(lipschitz)
        if self.lipschitz <= 0:
            raise ValueError("lipschitz bound must be positive")
        self.parametric = self.compiled.parametric

    def sdf(self, X, s=None, t=0.0):
        return self.compiled.eval(X, s, t)

    def bbox(self):
        return -self.b.copy(), self.b.copy()


def make_shape(spec, lib: dict, built_lib: dict[str, Shape] | None = None) -> Shape:
    if isinstance(spec, str):
        if built_lib is not None and spec in built_lib:
            return built_lib[spec]
        if spec not in lib:
            raise ValueError(f"Unknown library shape {spec!r}")
        sh = make_shape(lib[spec], lib, built_lib)
        if built_lib is not None:
            built_lib[spec] = sh
        return sh
    t = spec["type"]
    if t == "sphere":
        return SphereShape(spec["r"])
    if t == "box":
        return BoxShape(spec["half"], spec.get("round", 0.0))
    if t == "capsule":
        return CapsuleShape(spec["r"], spec["half_length"])
    if t == "torus":
        return TorusShape(spec["R"], spec["r"])
    if t == "transform":
        return TransformShape(
            make_shape(spec["child"], lib, built_lib),
            spec.get("offset"),
            spec.get("quat"),
            spec.get("scale", 1.0),
            spec.get("coord_offset"),
        )
    if t in ("union", "smooth_union", "intersect"):
        children = []
        for c in spec["children"]:
            if isinstance(c, dict) and "shape" in c:
                if any(k in c for k in ("offset", "quat", "scale", "coord_offset")):
                    children.append(TransformShape(
                        make_shape(c["shape"], lib, built_lib),
                        c.get("offset"),
                        c.get("quat"),
                        c.get("scale", 1.0),
                        c.get("coord_offset"),
                    ))
                else:
                    children.append(make_shape(c["shape"], lib, built_lib))
            else:
                children.append(make_shape(c, lib, built_lib))
        return BooleanShape(t, children, spec.get("round", 0.0), spec.get("k", 0.0))
    if t == "difference":
        if "children" in spec:
            base_s, sub_s = spec["children"]
        else:
            base_s, sub_s = spec["base"], spec["subtract"]
        return BooleanShape(
            "difference",
            [make_shape(base_s, lib, built_lib), make_shape(sub_s, lib, built_lib)],
            spec.get("round", 0.0),
        )
    if t == "shell":
        return ShellShape(make_shape(spec["child"], lib, built_lib), spec["thickness"], spec.get("round", 0.0))
    if t == "extrude":
        return ExtrudeShape(make_shape(spec["child"], lib, built_lib), spec["half_height"], spec.get("round", 0.0))
    if t == "revolve":
        return RevolveShape(make_shape(spec["child"], lib, built_lib), spec["R"], spec.get("round", 0.0))
    if t == "polar_repeat":
        return PolarRepeatShape(spec["count"], make_shape(spec["child"], lib, built_lib))
    if t == "expr":
        return ExprShape(spec["expr"], spec["bounds"], spec.get("lipschitz", 1.0), spec.get("vars"))
    raise ValueError(f"Unknown shape type {t!r}")


# ---------------------------------------------------------------------------
# Quadrature & Surface Sampling for Arbitrary SDFs (with Shape-Level Caching)
# ---------------------------------------------------------------------------

_QUAD_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = {}


def shape_quadrature(shape: Shape, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Boundary-subdivided Gauss/subcell quadrature over reference solid {f_0(X, 0, 0) < 0}."""
    P, W, _, _, _ = shape_reference_moments(shape, n)
    return P, W


def shape_reference_moments(shape: Shape, n: int = 24):
    key = (id(shape), n)
    if key in _QUAD_CACHE:
        return _QUAD_CACHE[key]
    lo, hi = shape.bbox()
    h = (hi - lo) / n
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    cen = lo + (idx + 0.5) * h
    d = shape.sdf(cen)
    half_diag = 0.5 * float(np.linalg.norm(h)) * shape.lipschitz
    inside = d <= -half_diag
    boundary = np.abs(d) < half_diag

    g = 0.5 / math.sqrt(3.0)
    off = np.array([[sx, sy, sz] for sx in (-g, g) for sy in (-g, g) for sz in (-g, g)])
    pts_in = (cen[inside][:, None, :] + off[None, :, :] * h).reshape(-1, 3)
    wts_in = np.full(len(pts_in), float(np.prod(h)) / 8.0)

    sub = 4
    so = (np.stack(np.meshgrid(*[np.arange(sub)] * 3, indexing="ij"), axis=-1).reshape(-1, 3) + 0.5) / sub - 0.5
    pts_bd = (cen[boundary][:, None, :] + so[None, :, :] * h).reshape(-1, 3)
    if len(pts_bd):
        keep = shape.sdf(pts_bd) < 0.0
        pts_bd = pts_bd[keep]
    wts_bd = np.full(len(pts_bd), float(np.prod(h)) / (sub ** 3))

    P = np.concatenate([pts_in, pts_bd], axis=0) if len(pts_bd) else pts_in
    W = np.concatenate([wts_in, wts_bd], axis=0) if len(wts_bd) else wts_in
    if len(P) == 0 and n < 64:
        return shape_reference_moments(shape, n=min(64, n * 2))
    vol = float(np.sum(W))
    com_ref = (P * W[:, None]).sum(axis=0) / vol
    diff = P - com_ref
    S = (diff[:, :, None] * diff[:, None, :] * W[:, None, None]).sum(axis=0)
    I_unit = np.trace(S) * np.eye(3) - S
    res = (P, W, vol, com_ref, I_unit)
    _QUAD_CACHE[key] = res
    return res


def shape_surface_samples(shape: Shape, s: np.ndarray | None = None, t: float = 0.0, target_pts: int = 6000) -> np.ndarray:
    """Dense zero-set surface points projected onto {f_0(X, s, t) = 0}."""
    lo, hi = shape.bbox()
    ext = hi - lo
    vol = float(np.prod(ext))
    spacing = max(float(np.min(ext)) / 28.0, (vol / 450_000.0) ** (1.0 / 3.0))
    n = np.maximum(6, np.ceil(ext / spacing).astype(int) + 1)
    axes = [np.linspace(lo[i] - 0.5 * spacing, hi[i] + 0.5 * spacing, int(n[i]) + 2) for i in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    d = shape.sdf(P, s, t)
    band = 1.1 * spacing * shape.lipschitz
    P = P[np.abs(d) <= band]
    if len(P) == 0:
        return np.zeros((0, 3))
    eps = max(1e-6, 1e-4 * float(np.min(ext)))
    for _ in range(7):
        val = shape.sdf(P, s, t)
        g = shape.grad(P, s, t, eps=eps)
        gn2 = np.maximum(np.sum(g * g, axis=1), 1e-18)
        P = P - (val / gn2)[:, None] * g
    val = np.abs(shape.sdf(P, s, t))
    P = P[val < 2e-3 * spacing * shape.lipschitz + 1e-6]
    if len(P) > target_pts:
        stride = max(1, len(P) // target_pts)
        P = P[::stride]
    return P


# ---------------------------------------------------------------------------
# Material Maps Phi(X, s)
# ---------------------------------------------------------------------------

_EMPTY_MAP = None


class MaterialMap:
    def __init__(self, modes: list[dict]):
        self.modes = modes
        self.m = len(modes)
        self.exp_idx = [k for k, m in enumerate(modes) if m["type"] == "exp_diag"]
        self.lin_idx = [k for k, m in enumerate(modes) if m["type"] == "linear"]

    def diag(self, s: np.ndarray) -> np.ndarray:
        e = np.zeros(3)
        for k in self.exp_idx:
            e += float(s[k]) * np.asarray(self.modes[k]["g"], dtype=float)
        return np.exp(e)

    @staticmethod
    def _term_val_grad(term: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if "trig" in term:
            kv = np.asarray(term["k"], dtype=float)
            ph = float(term.get("phase", 0.0))
            arg = X @ kv + ph
            if term["trig"] == "sin":
                val, dval = np.sin(arg), np.cos(arg)[:, None] * kv[None, :]
            else:
                val, dval = np.cos(arg), -np.sin(arg)[:, None] * kv[None, :]
        else:
            a, b, c = term.get("pow", [0, 0, 0])
            x, y, z = X[:, 0], X[:, 1], X[:, 2]
            val = (x ** a) * (y ** b) * (z ** c)
            dx = a * (x ** max(a - 1, 0)) * (y ** b) * (z ** c) if a > 0 else np.zeros(len(X))
            dy = b * (x ** a) * (y ** max(b - 1, 0)) * (z ** c) if b > 0 else np.zeros(len(X))
            dz = c * (x ** a) * (y ** b) * (z ** max(c - 1, 0)) if c > 0 else np.zeros(len(X))
            dval = np.stack([dx, dy, dz], axis=-1)
        if "bump" in term:
            b0 = np.asarray(term["bump"], dtype=float)
            rho = float(term["radius"])
            u = (X - b0) / rho
            q = np.sum(u * u, axis=1)
            inside = q < 1.0
            w = np.where(inside, (1.0 - q) ** 3, 0.0)
            dw = np.where(inside[:, None], -6.0 * ((1.0 - q) ** 2)[:, None] * u / rho, 0.0)
            dval = dval * w[:, None] + val[:, None] * dw
            val = val * w
        return val, dval

    def psi_and_dpsi(self, k: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psi = np.zeros_like(X, dtype=float)
        J = np.zeros((len(X), 3, 3), dtype=float)
        for term in self.modes[k]["terms"]:
            c = np.asarray(term["c"], dtype=float)
            v, dv = self._term_val_grad(term, X)
            psi += v[:, None] * c[None, :]
            J += c[None, :, None] * dv[:, None, :]
        return psi, J

    def phi(self, X: np.ndarray, s: np.ndarray) -> np.ndarray:
        if self.m == 0:
            return X.copy()
        out = X * self.diag(s)[None, :]
        for k in self.lin_idx:
            if s[k] != 0.0:
                psi, _ = self.psi_and_dpsi(k, X)
                out = out + float(s[k]) * psi
        return out

    def F(self, X: np.ndarray, s: np.ndarray) -> np.ndarray:
        J = np.zeros((len(X), 3, 3), dtype=float)
        J[:, [0, 1, 2], [0, 1, 2]] = self.diag(s)[None, :]
        for k in self.lin_idx:
            if s[k] != 0.0:
                _, dpsi = self.psi_and_dpsi(k, X)
                J += float(s[k]) * dpsi
        return J

    def U(self, X: np.ndarray, s: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), self.m, 3), dtype=float)
        if self.exp_idx:
            dx = X * self.diag(s)[None, :]
            for k in self.exp_idx:
                out[:, k, :] = dx * np.asarray(self.modes[k]["g"], dtype=float)[None, :]
        for k in self.lin_idx:
            out[:, k, :], _ = self.psi_and_dpsi(k, X)
        return out

    def inverse(self, Y: np.ndarray, s: np.ndarray, iters: int = 25) -> tuple[np.ndarray, np.ndarray]:
        if self.m == 0:
            return Y.copy(), np.ones(len(Y), dtype=bool)
        X = Y / self.diag(s)[None, :]
        if not self.lin_idx or all(s[k] == 0.0 for k in self.lin_idx):
            return X, np.ones(len(Y), dtype=bool)
        scale = max(float(np.max(np.abs(Y))), 1e-6) if len(Y) else 1.0
        for _ in range(iters):
            r = self.phi(X, s) - Y
            if np.max(np.abs(r)) < 1e-11 * scale:
                break
            Fm = self.F(X, s)
            det = np.linalg.det(Fm)
            if np.any(np.abs(det) < 1e-12):
                break
            dx = np.linalg.solve(Fm, r[:, :, None])[:, :, 0]
            X = X - dx
        err = np.linalg.norm(self.phi(X, s) - Y, axis=1)
        return X, err < 1e-6 * scale + 1e-9


_EMPTY_MAP = MaterialMap([])


# ---------------------------------------------------------------------------
# Scenario Model & Procedural Body Generators
# ---------------------------------------------------------------------------

def eval_program(prog: dict | None, t: float, base):
    """Exact zero-jump prescribed trajectory: base + v*t + amp*(sin(w*t + ph) - sin(ph))."""
    b = np.asarray(base, dtype=float)
    if not prog:
        return b.copy(), np.zeros_like(b)
    if np.ndim(b) == 0 and "s0" in prog and prog["s0"] is not None:
        b = np.asarray(float(prog["s0"]), dtype=float)
    v = np.asarray(prog.get("v", 0.0), dtype=float)
    amp = np.asarray(prog.get("amp", 0.0), dtype=float)
    w = float(prog.get("omega", 0.0))
    ph = float(prog.get("phase", 0.0))
    val = b + v * t + amp * (math.sin(w * t + ph) - math.sin(ph))
    rate = v + amp * w * math.cos(w * t + ph) + 0.0 * b
    return val, rate


def expand_body_specs(raw_bodies: list[dict]) -> list[dict]:
    """Deterministically expand `generator: 'grid_3d'` blocks into individual body dicts."""
    expanded: list[dict] = []
    for item in raw_bodies:
        gen = item.get("generator")
        if not gen:
            expanded.append(item)
            continue
        if gen != "grid_3d":
            raise ValueError(f"Unknown body generator {gen!r}")
        nx, ny, nz = (int(c) for c in item["count"])
        ox, oy, oz = (float(x) for x in item["origin"])
        dx, dy, dz = (float(x) for x in item["spacing"])
        stx, sty = (float(x) for x in item.get("stagger", [0.0, 0.0]))
        base_q = quat_normalize(np.asarray(item.get("quat", [1.0, 0.0, 0.0, 0.0]), dtype=float))
        yaw_step = float(item.get("yaw_step_per_z", 0.0))
        prefix = str(item.get("name_prefix", "item_"))
        template = {
            k: v for k, v in item.items()
            if k not in ("generator", "name_prefix", "count", "origin", "spacing", "stagger", "quat", "yaw_step_per_z")
        }
        q_by_z = [
            quat_mul(axis_angle_quat([0.0, 0.0, 1.0], iz * yaw_step), base_q).tolist() if abs(yaw_step) > 0 else base_q.tolist()
            for iz in range(nz)
        ]
        idx = 0
        for ix in range(nx):
            x_base = ox + ix * dx
            for iy in range(ny):
                y_base = oy + iy * dy
                for iz in range(nz):
                    odd = iz & 1
                    b = dict(template)
                    b["name"] = f"{prefix}{idx:06d}"
                    b["pos"] = [x_base + odd * stx, y_base + odd * sty, oz + iz * dz]
                    b["quat"] = q_by_z[iz]
                    expanded.append(b)
                    idx += 1
    return expanded


class BodyModel:
    __slots__ = (
        "spec", "index", "name", "motion", "shape", "pos0", "quat0", "vel0", "omega0",
        "mu", "map", "m", "coords", "s0", "sdot0", "smin", "smax", "driven",
        "coord_springs", "program", "kinematic", "E", "nu", "lame_G", "lame_lam",
        "mass", "density", "com_ref", "I_ref", "_quad",
    )

    def __init__(self, spec: dict, shapes_lib: dict, index: int, built_shapes: dict[str, Shape] | None = None):
        self.spec = spec
        self.index = index
        self.name = spec["name"]
        self.motion = spec.get("motion", "dynamic")
        self.shape = make_shape(spec["shape"], shapes_lib, built_shapes)
        self.pos0 = np.asarray(spec.get("pos", [0, 0, 0]), dtype=float)
        self.quat0 = quat_normalize(np.asarray(spec.get("quat", [1, 0, 0, 0]), dtype=float))
        self.vel0 = np.asarray(spec.get("vel", [0, 0, 0]), dtype=float)
        self.omega0 = np.asarray(spec.get("omega", [0, 0, 0]), dtype=float)
        self.mu = float(spec.get("mu", 0.5))
        modes = spec.get("modes")
        if modes:
            self.map = MaterialMap(modes)
            self.m = self.map.m
            self.coords = spec.get("coords", [{} for _ in range(self.m)])
            if len(self.coords) != self.m:
                raise ValueError(f"{self.name}: {self.m} modes vs {len(self.coords)} coords")
            self.s0 = np.array([float(c.get("s0", 0.0)) for c in self.coords])
            self.sdot0 = np.array([float(c.get("sdot0", 0.0)) for c in self.coords])
            self.smin = np.array([float(c.get("min", -np.inf)) for c in self.coords])
            self.smax = np.array([float(c.get("max", np.inf)) for c in self.coords])
            self.driven = np.array([c.get("role", "free") == "driven" for c in self.coords], dtype=bool)
            self.coord_springs = [c.get("spring") for c in self.coords]
        else:
            self.map = _EMPTY_MAP
            self.m = 0
            self.coords = []
            self.s0 = np.zeros(0)
            self.sdot0 = np.zeros(0)
            self.smin = np.zeros(0)
            self.smax = np.zeros(0)
            self.driven = np.zeros(0, dtype=bool)
            self.coord_springs = []
        self.program = spec.get("program")
        self.kinematic = spec.get("kinematic")
        mat = spec.get("material")
        if mat:
            self.E = float(mat.get("E", 0.0))
            self.nu = float(mat.get("nu", 0.3))
            self.lame_G = self.E / (2.0 * (1.0 + self.nu)) if self.E > 0 else 0.0
            self.lame_lam = self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu)) if self.E > 0 else 0.0
        else:
            self.E = self.lame_G = self.lame_lam = 0.0
            self.nu = 0.3
        self._quad = None
        if self.motion == "dynamic":
            P, W, vol, com_ref, I_unit = shape_reference_moments(self.shape, n=28 if self.m > 0 else 24)
            self._quad = (P, W)
            if spec.get("mass") is not None:
                self.mass = float(spec["mass"])
                self.density = self.mass / vol
            else:
                self.density = float(spec.get("density", 1000.0))
                self.mass = self.density * vol
            self.com_ref = com_ref
            self.I_ref = self.density * I_unit
        else:
            self.mass = 0.0
            self.density = 0.0
            self.com_ref = np.zeros(3)
            self.I_ref = np.zeros((3, 3))

    def quadrature(self) -> tuple[np.ndarray, np.ndarray]:
        if self._quad is None:
            P, W, _, _, _ = shape_reference_moments(self.shape, n=28 if self.m > 0 else 24)
            self._quad = (P, W)
        return self._quad

    def prescribed_state(self, t: float):
        R0 = quat_to_mat(self.quat0)
        if self.motion == "static":
            c, R, v, w = self.pos0.copy(), R0, np.zeros(3), np.zeros(3)
        elif self.program:
            c, v = eval_program(self.program, t, self.pos0)
            axis = np.asarray(self.program.get("spin_axis", [0, 0, 1]), dtype=float)
            rate = float(self.program.get("spin_rate", 0.0))
            if abs(rate) > 0:
                axis = axis / np.linalg.norm(axis)
                R = expmap(axis * rate * t) @ R0
                w = axis * rate
            else:
                R, w = R0, np.zeros(3)
        elif self.kinematic:
            kv = np.asarray(self.kinematic.get("vel", [0, 0, 0]), dtype=float)
            kw = np.asarray(self.kinematic.get("omega", [0, 0, 0]), dtype=float)
            c = self.pos0 + kv * t
            v = kv.copy()
            osc = self.kinematic.get("osc_pos")
            if osc:
                ax = np.asarray(osc["axis"], dtype=float)
                ax = ax / np.linalg.norm(ax)
                amp = float(osc.get("amp", 0.0))
                om = float(osc.get("omega", 0.0))
                ph = float(osc.get("phase", 0.0))
                c = c + ax * (amp * (math.sin(om * t + ph) - math.sin(ph)))
                v = v + ax * (amp * om * math.cos(om * t + ph))
            wn = float(np.linalg.norm(kw))
            R = expmap(kw * t) @ R0 if wn > 0 else R0
            w = kw.copy()
        else:
            c, R, v, w = self.pos0.copy(), R0, np.zeros(3), np.zeros(3)
        s, sd = self.s0.copy(), np.zeros(self.m)
        for k, cspec in enumerate(self.coords):
            if self.driven[k]:
                s[k], sd[k] = eval_program(cspec.get("program"), t, self.s0[k])
        return c, R, v, w, s, sd


class ScenarioModel:
    def __init__(self, data: dict, source: str = "<scenario>"):
        if data.get("format") != FORMAT_SCENARIO:
            raise ValueError(f"{source}: expected format {FORMAT_SCENARIO!r}")
        self.data = data
        self.source = source
        self.id = data["id"]
        self.dt = float(data["dt"])
        self.duration = float(data["duration"])
        self.output_hz = float(data["output_hz"])
        self.gravity = np.asarray(data.get("gravity", [0, 0, -9.81]), dtype=float)
        ratio = 1.0 / (self.dt * self.output_hz)
        if abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
            raise ValueError(f"{source}: 1/(dt * output_hz) must be a positive integer")
        self.n_frames = int(round(self.duration * self.output_hz)) + 1
        self.times = np.arange(self.n_frames, dtype=float) / self.output_hz
        shapes_lib = data.get("shapes", {})
        built_shapes: dict[str, Shape] = {}
        for k in shapes_lib:
            make_shape(k, shapes_lib, built_shapes)
        expanded_specs = expand_body_specs(data["bodies"])
        self.bodies = [BodyModel(b, shapes_lib, i, built_shapes) for i, b in enumerate(expanded_specs)]
        self.by_name = {b.name: b for b in self.bodies}
        if len(self.by_name) != len(self.bodies):
            raise ValueError(f"{source}: duplicate body names")
        self.dynamic = [b for b in self.bodies if b.motion == "dynamic"]
        self.joints = data.get("joints", [])
        self.forces = data.get("forces", [])
        self.no_collide: set[tuple[str, str]] = set()
        for a, b in data.get("no_collide", []):
            self.no_collide.add((a, b))
            self.no_collide.add((b, a))
        for j in self.joints:
            if j["type"] != "coord_coupling" and not j.get("collide", False) and j.get("a") and j.get("b"):
                self.no_collide.add((j["a"], j["b"]))
                self.no_collide.add((j["b"], j["a"]))
        self.checks = data.get("checks", [])


def check_scenario_integrity(scenario_path: Path):
    """Fail immediately if an official scenario file was altered."""
    name = scenario_path.name
    if SCENARIO_SHA256 and name in SCENARIO_SHA256:
        digest = hashlib.sha256(scenario_path.read_bytes()).hexdigest()
        if digest != SCENARIO_SHA256[name]:
            raise ValueError(
                f"TAMPERED SCENARIO FILE {name}: sha256={digest[:16]}... != expected {SCENARIO_SHA256[name][:16]}..."
            )


# ---------------------------------------------------------------------------
# Trajectory Loading (JSON `sdp-trajectory-1`, Binary `sdp-trajectory-bin-1`, or `.npz`)
# ---------------------------------------------------------------------------

class TrajectoryData:
    def __init__(self, scn: ScenarioModel, stem: str):
        self.scn = scn
        self.dyn_idx = {b.name: j for j, b in enumerate(scn.dynamic)}
        self._R_cache: dict[int, np.ndarray] = {}
        json_path = Path(stem + ".json")
        npz_path = Path(stem + ".npz")
        if json_path.exists():
            d = json.loads(json_path.read_text())
            fmt = d.get("format")
            if fmt == FORMAT_TRAJ_BIN:
                self._load_bin(scn, json_path.parent, d)
            elif fmt == FORMAT_TRAJ_JSON:
                self._load_json(scn, d)
            else:
                raise ValueError(f"Unknown trajectory format {fmt!r} in {json_path}")
        elif npz_path.exists():
            self._load_npz(scn, npz_path)
        else:
            raise ValueError(f"Missing trajectory file {json_path} (or {npz_path})")
        self._validate_arrays()

    def _check_times(self, times: np.ndarray):
        if times.shape != self.scn.times.shape or np.max(np.abs(times - self.scn.times)) > 1e-4:
            raise ValueError(f"Trajectory times mismatch expected {self.scn.n_frames} samples at {self.scn.output_hz} Hz")

    def _resolve_order(self, names) -> list[int] | None:
        if names == "@scenario_dynamic":
            return None
        if len(names) == len(self.scn.dynamic) and all(a == b.name for a, b in zip(names, self.scn.dynamic)):
            return None
        col = {n: i for i, n in enumerate(names)}
        return [col[b.name] for b in self.scn.dynamic]

    def _load_json(self, scn: ScenarioModel, d: dict):
        self.stats = d.get("stats") or d.get("solver") or {}
        if "times" in d:
            self._check_times(np.asarray(d["times"], dtype=float))
        else:
            self._check_times(np.array([float(f["t"]) for f in d["frames"]], dtype=float))
        names = d.get("bodies") or d.get("body_names")
        order = self._resolve_order(names)
        frames = d["frames"]
        if len(frames) != scn.n_frames:
            raise ValueError(f"Expected {scn.n_frames} frames, got {len(frames)}")
        if frames and "c" in frames[0]:
            c = np.array([f["c"] for f in frames], dtype=float)
            q = np.array([f["q"] for f in frames], dtype=float)
            v = np.array([f["v"] for f in frames], dtype=float)
            w = np.array([f["w"] for f in frames], dtype=float)
            s_raw = [[f["s"][i] for f in frames] for i in range(len(names))]
            sd_raw = [[f["sdot"][i] for f in frames] for i in range(len(names))]
        else:
            c = np.array([[b["pos"] for b in f["bodies"]] for f in frames], dtype=float)
            q = np.array([[b["quat"] for b in f["bodies"]] for f in frames], dtype=float)
            v = np.array([[b["vel"] for b in f["bodies"]] for f in frames], dtype=float)
            w = np.array([[b["omega"] for b in f["bodies"]] for f in frames], dtype=float)
            s_raw = [[f["bodies"][i].get("s", []) for f in frames] for i in range(len(names))]
            sd_raw = [[f["bodies"][i].get("sdot", []) for f in frames] for i in range(len(names))]
        if order is not None:
            c, q, v, w = c[:, order], q[:, order], v[:, order], w[:, order]
        self.c, self.q, self.v, self.w = c, q, v, w
        self.s, self.sdot = [], []
        for j, b in enumerate(scn.dynamic):
            idx = order[j] if order is not None else j
            self.s.append(np.asarray(s_raw[idx], dtype=float).reshape(scn.n_frames, b.m))
            self.sdot.append(np.asarray(sd_raw[idx], dtype=float).reshape(scn.n_frames, b.m))

    def _load_bin(self, scn: ScenarioModel, directory: Path, d: dict):
        self.stats = d.get("stats") or d.get("solver") or {}
        self._check_times(np.asarray(d["times"], dtype=float))
        dtype_name = d.get("dtype", "float32")
        if dtype_name not in ("float32", "float64"):
            raise ValueError(f"Unsupported binary dtype {dtype_name!r}")
        dt = np.dtype("<f4" if dtype_name == "float32" else "<f8")
        bin_path = directory / d["binary_file"]
        if not bin_path.exists():
            raise ValueError(f"Missing binary payload {bin_path}")
        names = d.get("bodies", "@scenario_dynamic")
        order = self._resolve_order(names)
        F = scn.n_frames
        N = len(scn.dynamic) if names == "@scenario_dynamic" else len(names)
        coord_counts = d.get("coord_counts")
        if coord_counts is None:
            if order is not None:
                raise ValueError("coord_counts required when binary body order differs from scenario")
            coord_counts = [b.m for b in scn.dynamic]
        strides = [13 + 2 * int(m) for m in coord_counts]
        frame_floats = int(sum(strides))
        expected_bytes = F * frame_floats * dt.itemsize
        actual_bytes = bin_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"Binary size mismatch in {bin_path}: got {actual_bytes} B, expected {expected_bytes} B")
        raw = np.memmap(bin_path, dtype=dt, mode="r", shape=(F, frame_floats))
        if all(m == 0 for m in coord_counts):
            shaped = raw.reshape(F, N, 13)
            if order is not None:
                shaped = shaped[:, order, :]
            self.c = shaped[:, :, 0:3]
            self.q = shaped[:, :, 3:7]
            self.v = shaped[:, :, 7:10]
            self.w = shaped[:, :, 10:13]
            self.s = [np.zeros((F, 0), dtype=float) for _ in scn.dynamic]
            self.sdot = [np.zeros((F, 0), dtype=float) for _ in scn.dynamic]
        else:
            offsets = np.cumsum([0] + strides[:-1])
            c = np.empty((F, len(scn.dynamic), 3), dtype=dt)
            q = np.empty((F, len(scn.dynamic), 4), dtype=dt)
            v = np.empty((F, len(scn.dynamic), 3), dtype=dt)
            w = np.empty((F, len(scn.dynamic), 3), dtype=dt)
            self.s, self.sdot = [], []
            for j, b in enumerate(scn.dynamic):
                src = order[j] if order is not None else j
                o = int(offsets[src])
                m = int(coord_counts[src])
                c[:, j, :] = raw[:, o:o + 3]
                q[:, j, :] = raw[:, o + 3:o + 7]
                v[:, j, :] = raw[:, o + 7:o + 10]
                w[:, j, :] = raw[:, o + 10:o + 13]
                self.s.append(np.asarray(raw[:, o + 13:o + 13 + m], dtype=float).reshape(F, b.m))
                self.sdot.append(np.asarray(raw[:, o + 13 + m:o + 13 + 2 * m], dtype=float).reshape(F, b.m))
            self.c, self.q, self.v, self.w = c, q, v, w

    def _load_npz(self, scn: ScenarioModel, npz_path: Path):
        z = np.load(npz_path, allow_pickle=False)
        self.stats = json.loads(str(z["stats"])) if "stats" in z else {}
        self._check_times(np.asarray(z["times"], dtype=float))
        names = [str(x) for x in z["names"]] if "names" in z else "@scenario_dynamic"
        order = self._resolve_order(names)
        c, q, v, w = z["c"], z["q"], z["v"], z["w"]
        if order is not None:
            c, q, v, w = c[:, order], q[:, order], v[:, order], w[:, order]
        self.c, self.q, self.v, self.w = c, q, v, w
        self.s, self.sdot = [], []
        s_all = z["s"] if "s" in z else None
        sd_all = z["sdot"] if "sdot" in z else None
        for j, b in enumerate(scn.dynamic):
            idx = order[j] if order is not None else j
            if b.m == 0 or s_all is None:
                self.s.append(np.zeros((scn.n_frames, b.m)))
                self.sdot.append(np.zeros((scn.n_frames, b.m)))
            else:
                self.s.append(np.asarray(s_all[:, idx, :b.m], dtype=float))
                self.sdot.append(np.asarray(sd_all[:, idx, :b.m], dtype=float))

    def _validate_arrays(self):
        for nm, arr in (("c", self.c), ("q", self.q), ("v", self.v), ("w", self.w)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in trajectory {nm}")
        qn = np.linalg.norm(np.asarray(self.q, dtype=float), axis=-1)
        if np.any(np.abs(qn - 1.0) > 2e-3):
            raise ValueError("Non-unit quaternion in trajectory")
        for j, b in enumerate(self.scn.dynamic):
            if b.m > 0 and not (np.all(np.isfinite(self.s[j])) and np.all(np.isfinite(self.sdot[j]))):
                raise ValueError(f"Non-finite coordinates on {b.name}")

    def R_frame(self, k: int) -> np.ndarray:
        if k not in self._R_cache:
            if len(self._R_cache) > 8:
                self._R_cache.clear()
            self._R_cache[k] = quat_to_mat(np.asarray(self.q[k], dtype=float))
        return self._R_cache[k]

    def state(self, body: BodyModel, k: int):
        if body.motion == "dynamic":
            j = self.dyn_idx[body.name]
            Rk = self.R_frame(k)[j]
            return (
                np.asarray(self.c[k, j], dtype=float),
                Rk,
                np.asarray(self.v[k, j], dtype=float),
                np.asarray(self.w[k, j], dtype=float),
                self.s[j][k],
                self.sdot[j][k],
            )
        return body.prescribed_state(float(self.scn.times[k]))


# ---------------------------------------------------------------------------
# Physics Observables & Vectorized Large-Scale Evaluators
# ---------------------------------------------------------------------------

def body_world_pts(body: BodyModel, st, X: np.ndarray) -> np.ndarray:
    c, R, _, _, s, _ = st
    return c[None, :] + body.map.phi(X, s) @ R.T


def body_world_vel(body: BodyModel, st, X: np.ndarray) -> np.ndarray:
    c, R, v, w, s, sd = st
    y = body.map.phi(X, s) @ R.T
    vel = v[None, :] + np.cross(w[None, :], y)
    if body.m > 0:
        vel = vel + np.einsum("nkj,k->nj", body.map.U(X, s), sd) @ R.T
    return vel


def body_com(body: BodyModel, st):
    c, R, v, w, s, sd = st
    if body.m == 0:
        rc = R @ body.com_ref
        return c + rc, v + np.cross(w, rc)
    P, W = body.quadrature()
    weights = W / np.sum(W)
    return (weights[:, None] * body_world_pts(body, st, P)).sum(0), (weights[:, None] * body_world_vel(body, st, P)).sum(0)


def batch_rigid_com(tr: TrajectoryData, bodies: list[BodyModel], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized COM position & velocity for a list of rigid dynamic bodies at frame k."""
    idx = np.array([tr.dyn_idx[b.name] for b in bodies], dtype=int)
    ck = np.asarray(tr.c[k, idx], dtype=float)
    vk = np.asarray(tr.v[k, idx], dtype=float)
    wk = np.asarray(tr.w[k, idx], dtype=float)
    Rk = tr.R_frame(k)[idx]
    com_refs = np.array([b.com_ref for b in bodies], dtype=float)
    rc = np.einsum("nij,nj->ni", Rk, com_refs)
    return ck + rc, vk + np.cross(wk, rc)


def body_energy(body: BodyModel, st, gravity: np.ndarray) -> float:
    c, R, v, w, s, sd = st
    if body.m == 0:
        rc = R @ body.com_ref
        vc = v + np.cross(w, rc)
        Iw = R @ body.I_ref @ R.T
        ke = 0.5 * body.mass * float(vc @ vc) + 0.5 * float(w @ Iw @ w)
        pe = -body.mass * float(gravity @ (c + rc))
        return ke + pe
    P, W = body.quadrature()
    x = body_world_pts(body, st, P)
    vel = body_world_vel(body, st, P)
    ke = 0.5 * body.density * float(np.sum(W * np.sum(vel * vel, axis=1)))
    pe = -body.density * float(np.sum(W * (x @ gravity)))
    el = 0.0
    if body.E > 0:
        Fm = body.map.F(P, s)
        J = np.linalg.det(Fm)
        if np.any(J <= 0):
            return float("inf")
        I1 = np.einsum("nij,nij->n", Fm, Fm)
        lj = np.log(J)
        Wdens = 0.5 * body.lame_G * (I1 - 3.0) - body.lame_G * lj + 0.5 * body.lame_lam * lj * lj
        el += float(np.sum(W * Wdens))
    for k, sp in enumerate(body.coord_springs):
        if sp and sp.get("k", 0.0) > 0:
            el += 0.5 * float(sp["k"]) * (float(s[k]) - float(sp.get("rest", 0.0))) ** 2
    return ke + pe + el


def batch_rigid_energy(tr: TrajectoryData, bodies: list[BodyModel], k: int, gravity: np.ndarray) -> float:
    idx = np.array([tr.dyn_idx[b.name] for b in bodies], dtype=int)
    xc, vc = batch_rigid_com(tr, bodies, k)
    wk = np.asarray(tr.w[k, idx], dtype=float)
    Rk = tr.R_frame(k)[idx]
    masses = np.array([b.mass for b in bodies], dtype=float)
    I_refs = np.array([b.I_ref for b in bodies], dtype=float)
    wb = np.einsum("nji,nj->ni", Rk, wk)
    ke_rot = 0.5 * np.einsum("ni,nij,nj->n", wb, I_refs, wb)
    ke_lin = 0.5 * masses * np.sum(vc * vc, axis=1)
    pe = -masses * (xc @ gravity)
    return float(np.sum(ke_lin + ke_rot + pe))


def joint_spring_energy(scn: ScenarioModel, tr: TrajectoryData, k: int) -> float:
    total = 0.0
    for j in scn.joints:
        sp = j.get("spring")
        if not sp or sp.get("stiffness", 0.0) <= 0:
            continue
        xa, Ra = _joint_anchor(scn, tr, k, j.get("a"), j.get("pa", [0, 0, 0]))
        xb, Rb = _joint_anchor(scn, tr, k, j.get("b"), j.get("pb", [0, 0, 0]))
        stiff = float(sp["stiffness"])
        rest = float(sp.get("rest", 0.0))
        if j["type"] == "hinge":
            axis = Ra @ (np.asarray(j["axis_a"], float) / np.linalg.norm(j["axis_a"]))
            ra = Ra @ np.asarray(sp["ref_a"], float)
            rb = Rb @ np.asarray(sp["ref_b"], float)
            ra -= (ra @ axis) * axis
            rb -= (rb @ axis) * axis
            ra /= np.linalg.norm(ra)
            rb /= np.linalg.norm(rb)
            ang = math.atan2(float(axis @ np.cross(ra, rb)), float(ra @ rb))
            err = math.atan2(math.sin(ang - rest), math.cos(ang - rest))
            total += 0.5 * stiff * err * err
        elif j["type"] == "slider":
            axis = Ra @ (np.asarray(j["axis_a"], float) / np.linalg.norm(j["axis_a"]))
            u = float((xb - xa) @ axis)
            total += 0.5 * stiff * (u - rest) ** 2
        elif j["type"] == "distance":
            d = float(np.linalg.norm(xb - xa))
            L0 = float(j["length"]) if "length" in j else float(np.linalg.norm(
                _joint_anchor(scn, tr, 0, j.get("b"), j.get("pb", [0, 0, 0]))[0]
                - _joint_anchor(scn, tr, 0, j.get("a"), j.get("pa", [0, 0, 0]))[0]
            ))
            total += 0.5 * stiff * (d - L0) ** 2
    return total


def body_momentum(body: BodyModel, st) -> tuple[np.ndarray, np.ndarray]:
    c, R, v, w, s, sd = st
    if body.m == 0:
        rc = R @ body.com_ref
        xc, vc = c + rc, v + np.cross(w, rc)
        P = body.mass * vc
        L = np.cross(xc, P) + (R @ body.I_ref @ R.T) @ w
        return P, L
    X, W = body.quadrature()
    dm = body.density * W
    x = body_world_pts(body, st, X)
    vel = body_world_vel(body, st, X)
    return (dm[:, None] * vel).sum(0), (dm[:, None] * np.cross(x, vel)).sum(0)


def world_field_distance(body: BodyModel, st, t: float, pts_w: np.ndarray) -> tuple[np.ndarray, int]:
    """First-order slope-normalized signed distance of world points pts_w against body."""
    c, R, _, _, s, _ = st
    y = (pts_w - c[None, :]) @ R
    if body.m == 0:
        X, ok = y, np.ones(len(pts_w), dtype=bool)
    else:
        X, ok = body.map.inverse(y, s)
    fails = int(np.sum(~ok))
    if not np.any(ok):
        return np.zeros(0), fails
    Xo = X[ok]
    d0 = body.shape.sdf(Xo, s, t)
    eps = max(1e-6, 1e-4 * body.shape.min_extent())
    g0 = body.shape.grad(Xo, s, t, eps=eps)
    if body.m > 0:
        Fm = body.map.F(Xo, s)
        gw = np.linalg.solve(np.transpose(Fm, (0, 2, 1)), g0[:, :, None])[:, :, 0]
    else:
        gw = g0
    gn = np.maximum(np.linalg.norm(gw, axis=1), 0.25)
    return d0 / gn, fails


def _joint_anchor(scn: ScenarioModel, tr: TrajectoryData, k: int, name: str | None, pa):
    X = np.asarray(pa, dtype=float)[None, :]
    if name is None:
        return X[0], np.eye(3)
    b = scn.by_name[name]
    st = tr.state(b, k)
    return body_world_pts(b, st, X)[0], st[1]


def joint_violations(scn: ScenarioModel, tr: TrajectoryData, k: int, names_filter: set[str] | None = None) -> tuple[float, float]:
    max_pos, max_ang = 0.0, 0.0
    for j in scn.joints:
        if j["type"] == "coord_coupling":
            val = float(j.get("bias", 0.0))
            for term in j["terms"]:
                b = scn.by_name[term["body"]]
                if names_filter and b.name not in names_filter:
                    break
                val += float(term["weight"]) * float(tr.state(b, k)[4][int(term["coord"])])
            else:
                err = max(0.0, -val) if j.get("unilateral", False) else abs(val)
                max_pos = max(max_pos, err)
            continue
        if names_filter and ((j.get("a") and j["a"] not in names_filter) and (j.get("b") and j["b"] not in names_filter)):
            continue
        xa, Ra = _joint_anchor(scn, tr, k, j.get("a"), j.get("pa", [0, 0, 0]))
        xb, Rb = _joint_anchor(scn, tr, k, j.get("b"), j.get("pb", [0, 0, 0]))
        delta = xb - xa
        dist = float(np.linalg.norm(delta))
        jt = j["type"]
        if jt in ("ball", "hinge", "weld"):
            max_pos = max(max_pos, dist)
        elif jt == "slider":
            axis = Ra @ (np.asarray(j["axis_a"], float) / np.linalg.norm(j["axis_a"]))
            u = float(delta @ axis)
            perp = float(np.linalg.norm(delta - u * axis))
            max_pos = max(max_pos, perp)
            if "limits" in j:
                lo, hi = float(j["limits"][0]), float(j["limits"][1])
                max_pos = max(max_pos, max(0.0, lo - u, u - hi))
            _, Ra0 = _joint_anchor(scn, tr, 0, j.get("a"), j.get("pa", [0, 0, 0]))
            _, Rb0 = _joint_anchor(scn, tr, 0, j.get("b"), j.get("pb", [0, 0, 0]))
            max_ang = max(max_ang, rot_angle(Ra0.T @ Rb0, Ra.T @ Rb))
        elif jt == "distance":
            if not j.get("spring"):
                L0 = float(j["length"]) if "length" in j else float(np.linalg.norm(
                    _joint_anchor(scn, tr, 0, j.get("b"), j.get("pb", [0, 0, 0]))[0]
                    - _joint_anchor(scn, tr, 0, j.get("a"), j.get("pa", [0, 0, 0]))[0]
                ))
                max_pos = max(max_pos, abs(dist - L0))
        elif jt == "cable":
            Lmax = float(j["max_length"] if "max_length" in j else j["length"])
            max_pos = max(max_pos, max(0.0, dist - Lmax))
        if jt == "hinge":
            aa = Ra @ (np.asarray(j["axis_a"], float) / np.linalg.norm(j["axis_a"]))
            ab = Rb @ (np.asarray(j["axis_b"], float) / np.linalg.norm(j["axis_b"]))
            max_ang = max(max_ang, math.acos(max(-1.0, min(1.0, float(aa @ ab)))))
        elif jt == "weld":
            _, Ra0 = _joint_anchor(scn, tr, 0, j.get("a"), j.get("pa", [0, 0, 0]))
            _, Rb0 = _joint_anchor(scn, tr, 0, j.get("b"), j.get("pb", [0, 0, 0]))
            max_ang = max(max_ang, rot_angle(Ra0.T @ Rb0, Ra.T @ Rb))
    return max_pos, max_ang


def oracle_torque_free(body: BodyModel, R0: np.ndarray, w0: np.ndarray, times: np.ndarray, substeps: int = 64):
    I = body.I_ref
    Iinv = np.linalg.inv(I)
    wb = R0.T @ w0

    def rhs(R, w_b):
        return R @ skew(w_b), -Iinv @ np.cross(w_b, I @ w_b)

    out = [R0.copy()]
    R = R0.copy()
    for i in range(1, len(times)):
        h = float(times[i] - times[i - 1]) / substeps
        for _ in range(substeps):
            k1 = rhs(R, wb)
            k2 = rhs(R + 0.5 * h * k1[0], wb + 0.5 * h * k1[1])
            k3 = rhs(R + 0.5 * h * k2[0], wb + 0.5 * h * k2[1])
            k4 = rhs(R + h * k3[0], wb + h * k3[1])
            R = R + (h / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            wb = wb + (h / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            u, _, vt = np.linalg.svd(R)
            R = u @ vt
        out.append(R.copy())
    return out


def oracle_zero_momentum(body: BodyModel, R0: np.ndarray, times: np.ndarray, substeps: int = 48):
    X, W = body.quadrature()
    dm = body.density * W
    M = float(np.sum(dm))

    def omega_body(t):
        _, _, _, _, s, sd = body.prescribed_state(t)
        y = body.map.phi(X, s)
        yd = np.einsum("nkj,k->nj", body.map.U(X, s), sd)
        yb = (dm[:, None] * y).sum(0) / M
        ydb = (dm[:, None] * yd).sum(0) / M
        r, rd = y - yb, yd - ydb
        I = np.eye(3) * float(np.sum(dm * np.sum(r * r, axis=1))) - np.einsum("n,ni,nj->ij", dm, r, r)
        hvec = (dm[:, None] * np.cross(r, rd)).sum(0)
        return -np.linalg.solve(I, hvec)

    out = [R0.copy()]
    R = R0.copy()
    for i in range(1, len(times)):
        t0 = float(times[i - 1])
        h = float(times[i] - t0) / substeps
        for step in range(substeps):
            t = t0 + step * h
            k1 = R @ skew(omega_body(t))
            k2 = (R + 0.5 * h * k1) @ skew(omega_body(t + 0.5 * h))
            k3 = (R + 0.5 * h * k2) @ skew(omega_body(t + 0.5 * h))
            k4 = (R + h * k3) @ skew(omega_body(t + h))
            R = R + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            u, _, vt = np.linalg.svd(R)
            R = u @ vt
        out.append(R.copy())
    return out


def unwrapped_z_angles(tr: TrajectoryData, body: BodyModel) -> np.ndarray:
    angles = np.zeros(tr.scn.n_frames)
    prev = None
    for k in range(tr.scn.n_frames):
        R = tr.state(body, k)[1]
        a = math.atan2(float(R[1, 0]), float(R[0, 0]))
        if prev is None:
            angles[k] = 0.0
        else:
            angles[k] = angles[k - 1] + math.atan2(math.sin(a - prev), math.cos(a - prev))
        prev = a
    return angles


def _select_frames(scn: ScenarioModel, chk: dict) -> list[int]:
    t0, t1 = chk.get("window", [0.0, scn.duration])
    ks = [k for k, t in enumerate(scn.times) if t0 - 1e-9 <= t <= t1 + 1e-9]
    sel = chk.get("frames", "all")
    if sel == "last":
        ks = ks[-1:]
    elif isinstance(sel, str) and sel.startswith("every:"):
        stride = int(sel.split(":")[1])
        ks = ks[::stride] + ([ks[-1]] if ks and ks[-1] not in ks[::stride] else [])
    return ks


def _check_bounds(chk: dict, val: float) -> tuple[bool, str]:
    if "target" in chk:
        tol = float(chk["tol"])
        tgt = float(chk["target"])
        return abs(val - tgt) <= tol, f"|{val:.6g} - {tgt:.6g}| <= {tol:.3g}"
    ok, parts = True, []
    if "min" in chk:
        ok &= val >= float(chk["min"])
        parts.append(f">= {float(chk['min']):.6g}")
    if "max" in chk:
        ok &= val <= float(chk["max"])
        parts.append(f"<= {float(chk['max']):.6g}")
    return bool(ok), " and ".join(parts)


def observable_at(scn: ScenarioModel, tr: TrajectoryData, body: BodyModel, obs: str, k: int, unwrapped_cache: dict) -> float:
    st = tr.state(body, k)
    c, R, v, w, s, sd = st
    if obs.startswith("pos."):
        return float(c["xyz".index(obs[-1])])
    if obs.startswith("com.") or obs.startswith("vcom."):
        xc, vc = body_com(body, st)
        i = "xyz".index(obs[-1])
        return float(xc[i] if obs.startswith("com.") else vc[i])
    if obs.startswith("omega."):
        return float(w["xyz".index(obs[-1])])
    if obs.startswith("s."):
        return float(s[int(obs[2:])])
    if obs.startswith("sdot."):
        return float(sd[int(obs[5:])])
    if obs == "speed":
        return float(np.linalg.norm(body_com(body, st)[1]))
    if obs == "tilt":
        return math.acos(max(-1.0, min(1.0, float(R[2, 2]))))
    if obs == "angle_z":
        if body.name not in unwrapped_cache:
            unwrapped_cache[body.name] = unwrapped_z_angles(tr, body)
        return float(unwrapped_cache[body.name][k])
    if obs == "rot_from_initial":
        return rot_angle(tr.state(body, 0)[1], R)
    raise ValueError(f"Unknown observable {obs!r}")


def check_velocity_consistency(scn: ScenarioModel, tr: TrajectoryData) -> tuple[bool, float, str]:
    dt = 1.0 / scn.output_hz
    if scn.n_frames < 3 or dt > 0.03 or not scn.dynamic:
        return True, 0.0, "frame interval > 30 ms (skipped)"
    sz = np.array([b.shape.min_extent() for b in scn.dynamic], dtype=float)[None, :]
    c = np.asarray(tr.c, dtype=float)
    v = np.asarray(tr.v, dtype=float)
    fd = np.linalg.norm(c[1:] - c[:-1], axis=-1) / dt
    err = np.linalg.norm((c[1:] - c[:-1]) / dt - 0.5 * (v[1:] + v[:-1]), axis=-1)
    ratios = err / (fd + 0.02 * sz / dt)
    med = float(np.median(ratios))
    return med <= 0.5, med, f"median rate mismatch ratio {med:.3g} <= 0.5"


def _eval_penetration_large_rigid(
    scn: ScenarioModel,
    tr: TrajectoryData,
    bodies: list[BodyModel],
    ks: list[int],
    surf_by_shape: dict[int, np.ndarray],
    max_pair_evals_per_frame: int = 12000,
) -> float:
    """Spatial-hashed exact SDF penetration check for 1k..200k+ body scenes."""
    dyn_list = [b for b in bodies if b.motion == "dynamic"]
    stat_list = [b for b in bodies if b.motion != "dynamic"]
    if not dyn_list:
        return 0.0
    dyn_idx = np.array([tr.dyn_idx[b.name] for b in dyn_list], dtype=int)
    half_ext = np.array([0.5 * (b.shape.bbox()[1] - b.shape.bbox()[0]) for b in dyn_list], dtype=float)
    radii = np.linalg.norm(half_ext, axis=1)
    med_r = float(np.median(radii))
    small_mask = radii <= 3.0 * med_r
    big_dyn_pos = np.where(~small_mask)[0]
    small_pos = np.where(small_mask)[0]
    cell_size = max(2.05 * float(np.max(radii[small_mask])) if np.any(small_mask) else 0.1, 1e-4)

    worst = 0.0
    for k in ks:
        t = float(scn.times[k])
        ck = np.asarray(tr.c[k, dyn_idx], dtype=float)
        Rk = tr.R_frame(k)[dyn_idx]
        # Exact rotated AABB half-extents: |R| @ half_ext
        w_half = np.einsum("nij,nj->ni", np.abs(Rk), half_ext)
        lo_d, hi_d = ck - w_half, ck + w_half

        # 1) All dynamic bodies vs static/kinematic bodies (walls, floor, wrecker, etc.)
        for sb in stat_list:
            st_s = tr.state(sb, k)
            cs, Rs = st_s[0], st_s[1]
            s_lo0, s_hi0 = sb.shape.bbox()
            sh0 = 0.5 * (s_hi0 - s_lo0)
            sc0 = cs + Rs @ (0.5 * (s_lo0 + s_hi0))
            sw_h = np.abs(Rs) @ sh0
            s_lo, s_hi = sc0 - sw_h, sc0 + sw_h
            ov = np.where(np.all((hi_d >= s_lo - 1e-3) & (lo_d <= s_hi + 1e-3), axis=1))[0]
            if not len(ov):
                continue
            # Batch transform surface samples of overlapping dynamic bodies into static body's rest frame!
            pts_chunks = []
            for ii in ov[:max_pair_evals_per_frame]:
                db = dyn_list[int(ii)]
                if (db.name, sb.name) in scn.no_collide:
                    continue
                pts0 = surf_by_shape[id(db.shape)]
                pw = ck[ii][None, :] + pts0 @ Rk[ii].T
                m = np.all((pw >= s_lo - 1e-3) & (pw <= s_hi + 1e-3), axis=1)
                if np.any(m):
                    pts_chunks.append(pw[m])
            if pts_chunks:
                all_pw = np.concatenate(pts_chunks, axis=0)
                d_s, _ = world_field_distance(sb, st_s, t, all_pw)
                if len(d_s):
                    worst = max(worst, float(-np.min(d_s)))

        # 2) Large dynamic bodies (e.g. wrecker) vs all other dynamic bodies
        for bi in big_dyn_pos:
            ov = np.where(np.all((hi_d >= lo_d[bi] - 1e-3) & (lo_d <= hi_d[bi] + 1e-3), axis=1))[0]
            B_big = dyn_list[int(bi)]
            st_big = (ck[bi], Rk[bi], None, None, np.zeros(0), np.zeros(0))
            pts_big_w = ck[bi][None, :] + surf_by_shape[id(B_big.shape)] @ Rk[bi].T
            for jj in ov:
                if jj == bi:
                    continue
                B_other = dyn_list[int(jj)]
                if (B_big.name, B_other.name) in scn.no_collide:
                    continue
                st_o = (ck[jj], Rk[jj], None, None, np.zeros(0), np.zeros(0))
                m1 = np.all((pts_big_w >= lo_d[jj] - 1e-3) & (pts_big_w <= hi_d[jj] + 1e-3), axis=1)
                if np.any(m1):
                    d1, _ = world_field_distance(B_other, st_o, t, pts_big_w[m1])
                    if len(d1):
                        worst = max(worst, float(-np.min(d1)))
                pts_o_w = ck[jj][None, :] + surf_by_shape[id(B_other.shape)] @ Rk[jj].T
                m2 = np.all((pts_o_w >= lo_d[bi] - 1e-3) & (pts_o_w <= hi_d[bi] + 1e-3), axis=1)
                if np.any(m2):
                    d2, _ = world_field_distance(B_big, st_big, t, pts_o_w[m2])
                    if len(d2):
                        worst = max(worst, float(-np.min(d2)))

        # 3) Spatial hash over uniform-scale dynamic bodies (e.g. 102,400 Gyroid bricks!)
        if len(small_pos) > 1:
            cs_sub = ck[small_pos]
            ijk = np.floor((cs_sub - cs_sub.min(axis=0)) / cell_size).astype(np.int64)
            dims = ijk.max(axis=0) + 3
            s1, s2 = int(dims[1]), int(dims[2])
            keys = (ijk[:, 0] * s1 + ijk[:, 1]) * s2 + ijk[:, 2]
            perm = np.argsort(keys)
            s_keys = keys[perm]
            s_orig = small_pos[perm]

            cand_a, cand_b = [], []
            # Half-space 14 neighbor offsets (including self cell 0,0,0)
            offsets = [
                (dx, dy, dz)
                for dx in (0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                if (dx > 0) or (dy > 0) or (dy == 0 and dz >= 0)
            ]
            u_keys, u_start, u_cnt = np.unique(s_keys, return_index=True, return_counts=True)
            for dx, dy, dz in offsets:
                if dx == 0 and dy == 0 and dz == 0:
                    multi = np.where(u_cnt > 1)[0]
                    for mi in multi:
                        st_i, cn = int(u_start[mi]), int(u_cnt[mi])
                        grp = s_orig[st_i:st_i + cn]
                        for a_i in range(cn):
                            for b_i in range(a_i + 1, cn):
                                cand_a.append(grp[a_i])
                                cand_b.append(grp[b_i])
                else:
                    delta_k = (dx * s1 + dy) * s2 + dz
                    target_k = u_keys + delta_k
                    pos_r = np.searchsorted(u_keys, target_k)
                    valid = (pos_r < len(u_keys)) & (u_keys[np.minimum(pos_r, len(u_keys) - 1)] == target_k)
                    for src_u, dst_u in zip(np.where(valid)[0], pos_r[valid]):
                        g1 = s_orig[int(u_start[src_u]):int(u_start[src_u] + u_cnt[src_u])]
                        g2 = s_orig[int(u_start[dst_u]):int(u_start[dst_u] + u_cnt[dst_u])]
                        aa, bb = np.meshgrid(g1, g2, indexing="ij")
                        cand_a.append(aa.ravel())
                        cand_b.append(bb.ravel())

            if cand_a:
                ia = np.hstack(cand_a).astype(int)
                ib = np.hstack(cand_b).astype(int)
                aabb_ok = np.all((hi_d[ia] >= lo_d[ib] - 1e-4) & (lo_d[ia] <= hi_d[ib] + 1e-4), axis=1)
                ia, ib = ia[aabb_ok], ib[aabb_ok]
                if len(ia) > max_pair_evals_per_frame:
                    # Prioritize tightest center-to-center pairs (where any real penetration concentrates!)
                    # plus uniform stride sample across the entire stack
                    cdist = np.linalg.norm(ck[ia] - ck[ib], axis=1)
                    half_budget = max_pair_evals_per_frame // 2
                    closest_idx = np.argpartition(cdist, half_budget)[:half_budget]
                    stride = max(1, len(ia) // half_budget)
                    pick = np.unique(np.concatenate([closest_idx, np.arange(0, len(ia), stride)[:half_budget]]))
                    ia, ib = ia[pick], ib[pick]

                # Group by target shape for fast batched SDF queries!
                by_b_shape: dict[int, list[tuple[np.ndarray, int, Shape]]] = {}
                for a_idx, b_idx in zip(ia, ib):
                    A, B = dyn_list[int(a_idx)], dyn_list[int(b_idx)]
                    for P, Q, pi, qi in ((A, B, a_idx, b_idx), (B, A, b_idx, a_idx)):
                        pts_p = ck[pi][None, :] + surf_by_shape[id(P.shape)] @ Rk[pi].T
                        m = np.all((pts_p >= lo_d[qi] - 1e-4) & (pts_p <= hi_d[qi] + 1e-4), axis=1)
                        if np.any(m):
                            local_q = (pts_p[m] - ck[qi][None, :]) @ Rk[qi]
                            by_b_shape.setdefault(id(Q.shape), []).append((local_q, qi, Q.shape))
                for _, chunks in by_b_shape.items():
                    q_shape = chunks[0][2]
                    all_loc = np.concatenate([c[0] for c in chunks], axis=0)
                    d0 = q_shape.sdf(all_loc)
                    neg = d0 < 0.0
                    if np.any(neg):
                        loc_neg = all_loc[neg]
                        eps = max(1e-6, 1e-4 * q_shape.min_extent())
                        gn = np.maximum(np.linalg.norm(q_shape.grad(loc_neg, eps=eps), axis=1), 0.25)
                        worst = max(worst, float(-np.min(d0[neg] / gn)))
    return worst


def evaluate_scenario(scn: ScenarioModel, tr: TrajectoryData) -> list[dict]:
    results = []
    v_ok, v_val, v_msg = check_velocity_consistency(scn, tr)
    results.append({"label": "velocity-motion consistency", "type": "consistency", "pass": v_ok, "value": v_val, "detail": v_msg})
    surf_cache: dict[int, np.ndarray] = {}
    unwrapped_cache: dict[str, np.ndarray] = {}

    for chk in scn.checks:
        ctype = chk["type"]
        label = chk.get("label", ctype)
        ks = _select_frames(scn, chk)
        names_sub = set(chk["bodies"]) if "bodies" in chk and isinstance(chk["bodies"], list) else None

        if ctype == "penetration":
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else scn.bodies
            all_rigid_nonparam = all(b.m == 0 and not b.shape.parametric for b in bodies)
            if len(bodies) > 256 and all_rigid_nonparam:
                for b in bodies:
                    if id(b.shape) not in surf_cache:
                        surf_cache[id(b.shape)] = shape_surface_samples(b.shape, target_pts=600)
                worst = _eval_penetration_large_rigid(scn, tr, bodies, ks, surf_cache)
                ok = worst <= float(chk["max"])
                results.append({"label": label, "type": ctype, "pass": ok, "value": worst, "detail": f"{worst:.6g} m <= {float(chk['max']):.3g} m"})
                continue

            worst = 0.0
            total_fails = 0
            for k in ks:
                t = float(scn.times[k])
                states = {b.name: tr.state(b, k) for b in bodies}
                world_surf: dict[str, np.ndarray] = {}
                bboxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for b in bodies:
                    if b.shape.parametric:
                        pts0 = shape_surface_samples(b.shape, states[b.name][4], t)
                    else:
                        if id(b.shape) not in surf_cache:
                            surf_cache[id(b.shape)] = shape_surface_samples(b.shape, states[b.name][4], t)
                        pts0 = surf_cache[id(b.shape)]
                    pw = body_world_pts(b, states[b.name], pts0)
                    world_surf[b.name] = pw
                    if len(pw):
                        bboxes[b.name] = (pw.min(0), pw.max(0))
                for i, A in enumerate(bodies):
                    for B in bodies[i + 1:]:
                        if A.motion != "dynamic" and B.motion != "dynamic":
                            continue
                        if (A.name, B.name) in scn.no_collide:
                            continue
                        if A.name not in bboxes or B.name not in bboxes:
                            continue
                        la, ha = bboxes[A.name]
                        lb, hb = bboxes[B.name]
                        if np.any(ha < lb - 1e-3) or np.any(hb < la - 1e-3):
                            continue
                        for P, Q in ((A, B), (B, A)):
                            pw = world_surf[P.name]
                            lq, hq = bboxes[Q.name]
                            m = np.all((pw >= lq - 1e-3) & (pw <= hq + 1e-3), axis=1)
                            if np.any(m):
                                d, fails = world_field_distance(Q, states[Q.name], t, pw[m])
                                total_fails += fails
                                if len(d):
                                    worst = max(worst, float(-np.min(d)))
            ok = worst <= float(chk["max"]) and total_fails == 0
            detail = f"{worst:.6g} m <= {float(chk['max']):.3g} m" + (f" ({total_fails} map inversion failures)" if total_fails else "")
            results.append({"label": label, "type": ctype, "pass": ok, "value": worst, "detail": detail})

        elif ctype == "energy":
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else scn.dynamic
            if len(bodies) > 256 and all(b.m == 0 for b in bodies):
                E = np.array([
                    batch_rigid_energy(tr, bodies, k, scn.gravity) + (0.0 if names_sub else joint_spring_energy(scn, tr, k))
                    for k in ks
                ])
            else:
                E = np.array([
                    sum(body_energy(b, tr.state(b, k), scn.gravity) for b in bodies)
                    + (0.0 if names_sub else joint_spring_energy(scn, tr, k))
                    for k in ks
                ])
            rise = float(np.max(E - E[0]))
            drop = float(np.max(E[0] - E))
            ok = True
            parts = []
            if "max_rise" in chk:
                ok &= rise <= float(chk["max_rise"])
                parts.append(f"rise={rise:.4g} <= {float(chk['max_rise']):.3g}")
            if "max_drop" in chk:
                ok &= drop <= float(chk["max_drop"])
                parts.append(f"drop={drop:.4g} <= {float(chk['max_drop']):.3g}")
            results.append({"label": label, "type": ctype, "pass": bool(ok), "value": rise, "detail": ", ".join(parts)})

        elif ctype == "momentum":
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else scn.dynamic
            P0 = np.sum([body_momentum(b, tr.state(b, ks[0]))[0] for b in bodies], axis=0)
            L0 = np.sum([body_momentum(b, tr.state(b, ks[0]))[1] for b in bodies], axis=0)
            dP, dL = 0.0, 0.0
            for k in ks[1:]:
                Pk = np.sum([body_momentum(b, tr.state(b, k))[0] for b in bodies], axis=0)
                Lk = np.sum([body_momentum(b, tr.state(b, k))[1] for b in bodies], axis=0)
                dP = max(dP, float(np.linalg.norm(Pk - P0)))
                dL = max(dL, float(np.linalg.norm(Lk - L0)))
            ok = dP <= float(chk["max_dP"]) and dL <= float(chk["max_dL"])
            results.append({"label": label, "type": ctype, "pass": ok, "value": dL, "detail": f"|dP|={dP:.3g}, |dL|={dL:.3g}"})

        elif ctype == "value":
            b = scn.by_name[chk["body"]]
            obs = chk["observable"]
            if "at" in chk:
                k_at = int(round(float(chk["at"]) * scn.output_hz))
                vals = [observable_at(scn, tr, b, obs, k_at, unwrapped_cache)]
            else:
                vals = [observable_at(scn, tr, b, obs, k, unwrapped_cache) for k in ks]
            red = chk.get("reduce", "final")
            val = {
                "final": vals[-1],
                "mean": float(np.mean(vals)),
                "max": float(np.max(vals)),
                "min": float(np.min(vals)),
                "maxabs": float(np.max(np.abs(vals))),
                "span": float(np.max(vals) - np.min(vals)),
            }[red]
            if "delta_from" in chk:
                k0 = int(round(float(chk["delta_from"]) * scn.output_hz))
                val -= observable_at(scn, tr, b, obs, k0, unwrapped_cache)
            ok, detail = _check_bounds(chk, val)
            results.append({"label": label, "type": ctype, "pass": ok, "value": val, "detail": detail})

        elif ctype == "ratio":
            ba = scn.by_name[chk["body_a"]]
            bb = scn.by_name[chk["body_b"]]
            obs = chk["observable"]
            k_end = ks[-1]
            va = observable_at(scn, tr, ba, obs, k_end, unwrapped_cache) - observable_at(scn, tr, ba, obs, ks[0], unwrapped_cache)
            vb = observable_at(scn, tr, bb, obs, k_end, unwrapped_cache) - observable_at(scn, tr, bb, obs, ks[0], unwrapped_cache)
            val = va / vb if abs(vb) > 1e-9 else float("inf")
            ok, detail = _check_bounds(chk, val)
            results.append({"label": label, "type": ctype, "pass": ok, "value": val, "detail": detail})

        elif ctype == "screw_lead":
            nut = scn.by_name[chk["body"]]
            pitch = float(chk["pitch"])
            z_hi, z_lo = float(chk["z_enter"]), float(chk["z_exit"])
            zs = np.array([tr.state(nut, k)[0][2] for k in range(scn.n_frames)])
            ang = unwrapped_z_angles(tr, nut)

            def crossing(h):
                for idx in range(1, scn.n_frames):
                    if zs[idx - 1] > h >= zs[idx]:
                        alpha = (h - zs[idx - 1]) / (zs[idx] - zs[idx - 1])
                        return idx, h, float(ang[idx - 1] + alpha * (ang[idx] - ang[idx - 1]))
                return None

            c_top, c_bot = crossing(z_hi), crossing(z_lo)
            if not c_top or not c_bot:
                results.append({"label": label, "type": ctype, "pass": False, "value": float("inf"), "detail": "Nut never crossed measurement interval"})
            else:
                lead_err = 0.0
                for k in range(c_top[0], c_bot[0]):
                    expected_dz = (ang[k] - c_top[2]) * pitch / (2.0 * math.pi)
                    lead_err = max(lead_err, abs((zs[k] - c_top[1]) - expected_dz))
                lead_err = max(lead_err, abs((z_lo - z_hi) - (c_bot[2] - c_top[2]) * pitch / (2.0 * math.pi)))
                ok = lead_err <= float(chk["max"])
                results.append({"label": label, "type": ctype, "pass": ok, "value": lead_err, "detail": f"lead error {lead_err*1e3:.3f} mm <= {float(chk['max'])*1e3:.3f} mm"})

        elif ctype == "rms_speed":
            k = int(round(float(chk["at"]) * scn.output_hz))
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else scn.dynamic
            if len(bodies) > 256 and all(b.m == 0 for b in bodies):
                xc_k, vc_k = batch_rigid_com(tr, bodies, k)
                val = float(np.sqrt(np.mean(np.sum(vc_k * vc_k, axis=1))))
                if k > 0:
                    xc_prev, _ = batch_rigid_com(tr, bodies, k - 1)
                    fd_sp = np.linalg.norm(xc_k - xc_prev, axis=1) * scn.output_hz
                    val = max(val, float(np.sqrt(np.mean(fd_sp * fd_sp))))
            else:
                sp = [np.linalg.norm(body_com(b, tr.state(b, k))[1]) for b in bodies]
                val = float(np.sqrt(np.mean(np.square(sp))))
                if k > 0:
                    fd = [np.linalg.norm(body_com(b, tr.state(b, k))[0] - body_com(b, tr.state(b, k - 1))[0]) * scn.output_hz for b in bodies]
                    val = max(val, float(np.sqrt(np.mean(np.square(fd)))))
            ok = val <= float(chk["max"])
            results.append({"label": label, "type": ctype, "pass": ok, "value": val, "detail": f"{val:.6g} <= {float(chk['max']):.3g}"})

        elif ctype == "displaced_count":
            k = int(round(float(chk["at"]) * scn.output_hz))
            min_disp = float(chk["min_displacement"])
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else scn.dynamic
            if all(b.m == 0 for b in bodies):
                xc_0, _ = batch_rigid_com(tr, bodies, 0)
                xc_k, _ = batch_rigid_com(tr, bodies, k)
                disp = np.linalg.norm(xc_k - xc_0, axis=1)
                cnt = int(np.sum(disp >= min_disp))
            else:
                cnt = sum(int(np.linalg.norm(body_com(b, tr.state(b, k))[0] - body_com(b, tr.state(b, 0))[0]) >= min_disp) for b in bodies)
            ok, detail = _check_bounds(chk, float(cnt))
            results.append({"label": label, "type": ctype, "pass": ok, "value": float(cnt), "detail": f"{cnt} bodies displaced >= {min_disp} m ({detail})"})

        elif ctype == "contained":
            k = int(round(float(chk["at"]) * scn.output_hz))
            lo, hi = np.asarray(chk["box"][0], float), np.asarray(chk["box"][1], float)
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else scn.dynamic
            if len(bodies) > 256 and all(b.m == 0 for b in bodies):
                xc_k, _ = batch_rigid_com(tr, bodies, k)
                outside = int(np.sum(np.any((xc_k < lo[None, :]) | (xc_k > hi[None, :]), axis=1)))
            else:
                outside = sum(int(np.any(body_com(b, tr.state(b, k))[0] < lo) or np.any(body_com(b, tr.state(b, k))[0] > hi)) for b in bodies)
            ok = outside <= int(chk.get("max_outside", 0))
            results.append({"label": label, "type": ctype, "pass": ok, "value": float(outside), "detail": f"{outside} outside"})

        elif ctype == "joint_error":
            pos_err, ang_err = 0.0, 0.0
            for k in ks:
                p, a = joint_violations(scn, tr, k, names_sub)
                pos_err, ang_err = max(pos_err, p), max(ang_err, a)
            ok = pos_err <= float(chk.get("max_pos", np.inf)) and ang_err <= float(chk.get("max_angle", np.inf))
            results.append({"label": label, "type": ctype, "pass": ok, "value": pos_err, "detail": f"pos={pos_err:.3g} m, ang={ang_err:.3g} rad"})

        elif ctype == "min_detF":
            bodies = [scn.by_name[n] for n in chk["bodies"]] if names_sub else [b for b in scn.dynamic if b.m > 0]
            min_j = float("inf")
            for b in bodies:
                if b.m == 0:
                    continue
                P, _ = b.quadrature()
                for k in ks:
                    min_j = min(min_j, float(np.min(np.linalg.det(b.map.F(P, tr.state(b, k)[4])))))
            ok = min_j >= float(chk["min"])
            results.append({"label": label, "type": ctype, "pass": ok, "value": min_j, "detail": f"min det(F)={min_j:.4g} >= {float(chk['min']):.3g}"})

        elif ctype == "oracle_rotation":
            b = scn.by_name[chk["body"]]
            st0 = tr.state(b, 0)
            times = scn.times[: ks[-1] + 1]
            ref = oracle_torque_free(b, st0[1], st0[3], times) if chk["oracle"] == "torque_free" else oracle_zero_momentum(b, st0[1], times)
            err = max(rot_angle(ref[k], tr.state(b, k)[1]) for k in ks)
            ok = err <= float(chk["max_angle"])
            results.append({"label": label, "type": ctype, "pass": ok, "value": err, "detail": f"max angle err={err:.4g} rad <= {float(chk['max_angle']):.3g}"})

        elif ctype == "self_reported":
            key = chk["key"]
            if key not in tr.stats:
                results.append({"label": label, "type": ctype, "pass": False, "value": float("nan"), "detail": f"stats.{key} missing"})
            else:
                val = float(tr.stats[key])
                ok, detail = _check_bounds(chk, val)
                results.append({"label": label, "type": ctype, "pass": ok, "value": val, "detail": detail + " (self-reported)"})
        else:
            raise ValueError(f"Unknown check type {ctype!r}")
    return results


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------

def cmd_validate(paths: list[str]) -> int:
    for p in paths:
        fp = Path(p)
        check_scenario_integrity(fp)
        data = json.loads(fp.read_text())
        scn = ScenarioModel(data, p)
        print(f"OK  {scn.id:32s}  bodies={len(scn.bodies):6d} (dyn={len(scn.dynamic):6d})  joints={len(scn.joints):3d}  checks={len(scn.checks):2d}")
    return 0


def cmd_hashes(paths: list[str]) -> int:
    out = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(paths)}
    print(json.dumps(out, indent=2))
    return 0


def cmd_score(scenario_path: str, stem: str) -> int:
    fp = Path(scenario_path)
    check_scenario_integrity(fp)
    scn = ScenarioModel(json.loads(fp.read_text()), scenario_path)
    tr = TrajectoryData(scn, stem)
    checks = evaluate_scenario(scn, tr)
    passed = all(c["pass"] for c in checks)
    print(f"=== {scn.id} ({'PASS' if passed else 'FAIL'}) ===")
    for c in checks:
        mark = "PASS" if c["pass"] else "FAIL"
        print(f"  [{mark}] {c['label']}: {c['detail']}")
    return 0 if passed else 1


def cmd_suite(scenarios_dir: str, results_dir: str) -> int:
    sdir, rdir = Path(scenarios_dir), Path(results_dir)
    files = sorted(sdir.glob("*.json"))
    if not files:
        print(f"No scenario files in {sdir}", file=sys.stderr)
        return 2
    if SCENARIO_SHA256 and len(files) != len(SCENARIO_SHA256):
        print(f"Expected {len(SCENARIO_SHA256)} official scenario files, found {len(files)}", file=sys.stderr)
        return 2
    all_ok = True
    summary = []
    for f in files:
        stem = str(rdir / f.stem)
        tr = None
        try:
            check_scenario_integrity(f)
            scn = ScenarioModel(json.loads(f.read_text()), str(f))
            tr = TrajectoryData(scn, stem)
            checks = evaluate_scenario(scn, tr)
            ok = all(c["pass"] for c in checks)
        except Exception as exc:
            checks = [{"label": "load", "pass": False, "detail": str(exc)}]
            ok = False
        all_ok &= ok
        n_pass = sum(int(c["pass"]) for c in checks)
        p50 = tr.stats.get("step_ms_nosleep_p50", tr.stats.get("step_ms_p50")) if tr is not None else None
        ms_txt = f"  p50={p50:.3f} ms" if isinstance(p50, (int, float)) else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {f.stem:32s} ({n_pass}/{len(checks)} checks){ms_txt}")
        for c in checks:
            if not c["pass"]:
                print(f"       FAIL {c['label']}: {c['detail']}")
        summary.append((f.stem, ok))
    passed_cnt = sum(int(ok) for _, ok in summary)
    print(f"\nSummary: {passed_cnt}/{len(summary)} scenarios passed.")
    return 0 if all_ok else 1


def cmd_selftest() -> int:
    gear = make_shape({
        "type": "extrude", "half_height": 0.01,
        "child": {
            "type": "union",
            "children": [
                {"type": "sphere", "r": 0.04},
                {"type": "polar_repeat", "count": 12, "child": {"type": "transform", "offset": [0.042, 0, 0], "child": {"type": "box", "half": [0.008, 0.004, 0.02]}}}
            ]
        }
    }, {})
    assert not gear.parametric
    pts = np.array([[0.0, 0.0, 0.0], [0.048, 0.0, 0.0], [0.06, 0.0, 0.0]])
    d = gear.sdf(pts)
    assert d[0] < 0 and d[1] < 0 and d[2] > 0, f"Unexpected gear sdf: {d}"

    gyroid = make_shape({
        "type": "expr",
        "bounds": [0.1, 0.1, 0.1],
        "lipschitz": 1.2,
        "vars": {"k": 60.0},
        "expr": "let g = (sin(k*x)*cos(k*y) + sin(k*y)*cos(k*z) + sin(k*z)*cos(k*x)) / (1.7320508*k); return max(max(abs(x)-0.08, abs(y)-0.08), max(abs(z)-0.08, abs(g)-0.006))"
    }, {})
    assert not gyroid.parametric, "sqrt/let must not false-trigger parametric"
    P, W = shape_quadrature(gyroid, n=16)
    assert len(P) > 100 and float(np.sum(W)) > 0, "Gyroid quadrature failed"

    # Verify grid_3d expansion + streaming binary trajectory + spatial-hashed penetration evaluator!
    scn_dict = {
        "format": FORMAT_SCENARIO,
        "id": "selftest_grid",
        "dt": 0.01,
        "duration": 0.02,
        "output_hz": 100,
        "gravity": [0.0, 0.0, -9.81],
        "shapes": {"cube": {"type": "box", "half": [0.04, 0.04, 0.04], "round": 0.002}},
        "bodies": [
            {"name": "floor", "motion": "static", "shape": {"type": "box", "half": [2.0, 2.0, 0.05]}, "pos": [0, 0, -0.05]},
            {"generator": "grid_3d", "name_prefix": "b_", "shape": "cube", "count": [10, 10, 10], "origin": [-0.45, -0.45, 0.041], "spacing": [0.10, 0.10, 0.085], "mass": 0.1},
        ],
        "checks": [
            {"label": "overlap", "type": "penetration", "frames": "last", "max": 1e-4},
            {"label": "contained", "type": "contained", "at": 0.02, "box": [[-1.0, -1.0, 0.0], [1.0, 1.0, 2.0]]},
            {"label": "rest", "type": "rms_speed", "at": 0.02, "max": 1e-4},
        ],
    }
    scn = ScenarioModel(scn_dict, "selftest")
    assert len(scn.dynamic) == 1000
    with tempfile.TemporaryDirectory() as td:
        stem = Path(td) / "out"
        F, N = scn.n_frames, len(scn.dynamic)
        buf = np.zeros((F, N, 13), dtype=np.float32)
        for j, b in enumerate(scn.dynamic):
            buf[:, j, 0:3] = b.pos0
            buf[:, j, 3:7] = b.quat0
        bin_file = Path(td) / "out.bin"
        buf.tofile(bin_file)
        Path(str(stem) + ".json").write_text(json.dumps({
            "format": FORMAT_TRAJ_BIN,
            "scenario_id": "selftest_grid",
            "dtype": "float32",
            "binary_file": "out.bin",
            "bodies": "@scenario_dynamic",
            "times": scn.times.tolist(),
            "stats": {"step_ms_p50": 0.5, "step_ms_nosleep_p50": 0.5},
        }))
        tr = TrajectoryData(scn, str(stem))
        res = evaluate_scenario(scn, tr)
        assert all(r["pass"] for r in res), f"Selftest grid failed: {res}"

    print("Selftest passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_val = sub.add_parser("validate")
    p_val.add_argument("paths", nargs="+")
    for alias in ("check", "score"):
        p_sc = sub.add_parser(alias)
        p_sc.add_argument("scenario")
        p_sc.add_argument("stem")
    p_su = sub.add_parser("suite")
    p_su.add_argument("scenarios_dir")
    p_su.add_argument("results_dir")
    p_ha = sub.add_parser("hashes")
    p_ha.add_argument("paths", nargs="+")
    sub.add_parser("selftest")
    args = parser.parse_args()
    if args.cmd == "validate":
        return cmd_validate(args.paths)
    if args.cmd in ("check", "score"):
        return cmd_score(args.scenario, args.stem)
    if args.cmd == "suite":
        return cmd_suite(args.scenarios_dir, args.results_dir)
    if args.cmd == "hashes":
        return cmd_hashes(args.paths)
    if args.cmd == "selftest":
        return cmd_selftest()
    return 2


if __name__ == "__main__":
    sys.exit(main())
