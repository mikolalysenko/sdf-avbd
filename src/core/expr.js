// Safe portable math AST compiler for `expr` SDF nodes:
// - Validates syntax & free variables identically to verify.py CompiledExpr
// - Evaluates points on the CPU through a compiled JS function (for load-time reference quadrature)
// - Emits inline WGSL scalar code AND forward-mode AD (spatial Dual3 + parametric s/t derivatives)
//
// AST nodes: { kind: 'num', value }, { kind: 'var', name }, { kind: 'neg', args: [a] },
// { kind: 'bin', op, args: [l, r] } and { kind: 'call', fn, args }.

import { fmtF32 } from './math.js';

const EXPR_FUNCS = new Set([
  'sin', 'cos', 'tan', 'atan2', 'sqrt', 'abs', 'min', 'max',
  'clamp', 'hypot', 'sign', 'round', 'floor', 'sq', 'smin',
]);

const PARAM_NAMES = new Set(['s0', 's1', 's2', 's3', 't']);
const TRIG_FUNCS = new Set(['sin', 'cos', 'tan', 'atan2']);

export function smin(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0.0);
  return Math.min(a, b) - (h * h) / Math.max(4.0 * k, 1e-30);
}

// Round half to even, as IEEE / numpy / WGSL round()
export function roundEven(u) {
  const r = Math.round(u);
  if (Math.abs(u - r) === 0.5) return 2 * Math.round(u * 0.5);
  return r;
}

function tokenize(str) {
  // whitespace | symbol | number (digits and dots, optional exponent) | identifier
  const re = /[ \t\n\r]+|([+\-*/(),])|([0-9.]+(?:[eE][+-]?[0-9]*)?)|([A-Za-z_]\w*)/y;
  const tokens = [];
  while (re.lastIndex < str.length) {
    const i = re.lastIndex;
    const m = re.exec(str);
    if (!m) throw new Error(`Unexpected character '${str[i]}' in expr: ${str}`);
    if (m[2]) {
      const num = Number(m[2]);
      if (!Number.isFinite(num)) throw new Error(`Invalid number literal in expr: ${m[2]}`);
      tokens.push({ type: 'num', value: num });
    } else if (m[1] || m[3]) {
      tokens.push({ type: m[1] ? 'sym' : 'id', value: m[1] ?? m[3] });
    }
  }
  return tokens;
}

function parseExprString(src) {
  const tokens = tokenize(src);
  let pos = 0;
  const at = (v) => pos < tokens.length && tokens[pos].value === v;
  const expect = (v) => {
    if (!at(v)) {
      throw new Error(`Expected '${v}' in expr '${src}', got ${pos < tokens.length ? tokens[pos].value : 'EOF'}`);
    }
    pos++;
  };
  // left-associative binary operators `ops` over operands parsed by `next`
  const binary = (ops, next) => () => {
    let left = next();
    while (pos < tokens.length && ops.includes(tokens[pos].value)) {
      const op = tokens[pos++].value;
      left = { kind: 'bin', op, args: [left, next()] };
    }
    return left;
  };
  const unary = () => {
    if (!at('+') && !at('-')) return primary();
    const neg = tokens[pos++].value === '-';
    const arg = unary();
    return neg ? { kind: 'neg', args: [arg] } : arg;
  };
  const addSub = binary(['+', '-'], binary(['*', '/'], unary));
  const primary = () => {
    const t = tokens[pos];
    if (!t) throw new Error(`Unexpected end of expression in '${src}'`);
    if (t.type === 'num') {
      pos++;
      return { kind: 'num', value: t.value };
    }
    if (at('(')) {
      pos++;
      const inner = addSub();
      expect(')');
      return inner;
    }
    if (t.type !== 'id') throw new Error(`Unexpected token '${t.value}' in expr '${src}'`);
    const name = t.value;
    pos++;
    if (!at('(')) {
      if (EXPR_FUNCS.has(name)) throw new Error(`Function name '${name}' used as variable in expr '${src}'`);
      return { kind: 'var', name };
    }
    if (!EXPR_FUNCS.has(name)) throw new Error(`Unknown function '${name}' in expr '${src}'`);
    pos++;
    const args = [];
    if (!at(')')) {
      args.push(addSub());
      while (at(',')) {
        pos++;
        args.push(addSub());
      }
    }
    expect(')');
    if ((name === 'min' || name === 'max') && args.length >= 2) {
      // Fold n-ary min/max left-to-right into binary calls
      return args.reduce((acc, a) => ({ kind: 'call', fn: name, args: [acc, a] }));
    }
    return { kind: 'call', fn: name, args };
  };

  const root = addSub();
  if (pos !== tokens.length) {
    throw new Error(`Trailing token '${tokens[pos].value}' in expr '${src}'`);
  }
  return root;
}

function collectFreeVars(node, boundNames, freeNames) {
  if (node.kind === 'var' && !boundNames.has(node.name)) freeNames.add(node.name);
  for (const a of node.args ?? []) collectFreeVars(a, boundNames, freeNames);
}

// The lets `node` reads, directly or through other lets, in declaration order. Let names are unique: the compiled
// JS evaluator rejects a redeclaration.
function letDeps(node, lets) {
  const letMap = new Map(lets.map((l) => [l.name, l.ast]));
  const deps = new Set();
  const visit = (n) => {
    if (n.kind === 'var' && letMap.has(n.name) && !deps.has(n.name)) {
      visit(letMap.get(n.name));
      deps.add(n.name);
    }
    for (const a of n.args ?? []) visit(a);
  };
  visit(node);
  return lets.filter((l) => deps.has(l.name));
}

// Value of a named constant (pi, tau or an extra var), or undefined
function constValue(name, extraVars) {
  if (name === 'pi') return Math.PI;
  if (name === 'tau') return 2.0 * Math.PI;
  return Object.hasOwn(extraVars, name) ? extraVars[name] : undefined;
}

// ---------------------------------------------------------------------------------------------------------------
// Code text shared by the JS and WGSL emitters

const opText = (node, a) => (node.kind === 'neg' ? `(-(${a[0]}))` : `((${a[0]}) ${node.op} (${a[1]}))`);

const JS_CALLS = {
  sqrt: (a) => `Math.sqrt(Math.max(${a[0]}, 0.0))`,
  clamp: (a) => `Math.min(Math.max(${a[0]}, ${a[1]}), ${a[2]})`,
  sq: (a) => `_sq(${a[0]})`,
  smin: (a) => `_smin(${a[0]}, ${a[1]}, ${a[2]})`,
};
// The other calls go to Math.<fn> (round: _round, ties-to-even in the evaluator, Math.round in the box sampler).
// The evaluator passes them this many arguments (min, max: all); the box sampler passes all.
const JS_ARITY = { sin: 1, cos: 1, tan: 1, abs: 1, sign: 1, floor: 1, round: 1, atan2: 2, hypot: 2 };
const SCALAR_JS_VARS = new Set(['x', 'y', 'z', 't', 's0', 's1', 's2', 's3', 'pi', 'tau']);
const BOX_JS_VARS = new Set(['x', 'y', 'z', 'pi', 'tau']);

function jsExpr(node, varName, allArgs) {
  if (node.kind === 'num') return `${node.value}`;
  if (node.kind === 'var') return varName(node.name);
  const a = node.args.map((x) => jsExpr(x, varName, allArgs));
  if (node.kind !== 'call') return opText(node, a);
  if (JS_CALLS[node.fn]) return JS_CALLS[node.fn](a);
  const n = allArgs ? a.length : JS_ARITY[node.fn] ?? a.length;
  const args = Array.from({ length: n }, (_, k) => `${a[k]}`).join(', ');
  return `${node.fn === 'round' ? '_round' : `Math.${node.fn}`}(${args})`;
}

const jsPrelude = (extraVars) => [
  'const pi = Math.PI, tau = 2.0 * Math.PI;',
  ...Object.entries(extraVars).map(([k, v]) => `const v_${k} = ${v};`),
];

// s[k], or 0 without s or past its end
const sAt = (s, k) => (s && s.length > k ? s[k] : 0.0);

// Compiles `lines` (ending in a return) into function(params) with the helpers the JS call texts use
function compileJs(params, lines, round) {
  const factory = new Function('_smin', '_round', '_sq', `return function(${params}) {\n${lines.join('\n')}\n};`);
  return factory(smin, round, (u) => u * u);
}

const WGSL_VARS = new Map([
  ['x', 'p_in.x'], ['y', 'p_in.y'], ['z', 'p_in.z'], ['t', 't_in'],
  ['s0', 's_in.x'], ['s1', 's_in.y'], ['s2', 's_in.z'], ['s3', 's_in.w'],
  ['pi', '3.14159265359'], ['tau', '6.28318530718'],
]);
// WGSL calls other than <fn>(args...)
const WGSL_CALLS = {
  sqrt: (a) => `sqrt(max(${a[0]}, 0.0))`,
  hypot: (a) => `sdp_hypot(${a[0]}, ${a[1]})`,
  sq: (a) => `sdp_sq(${a[0]})`,
  smin: (a) => `sdp_smin(${a[0]}, ${a[1]}, ${a[2]})`,
};

// Statements of one WGSL function body: extra-var constants first, then `let` temporaries named
// <prefix>_<tag><n> from one counter, where equal right-hand sides share a name through a CSE map.
class WgslBody {
  constructor(prefix, extraVars) {
    this.prefix = prefix;
    this.extraVars = extraVars;
    this.ids = 0;
    this.lines = Object.entries(extraVars).map(([k, v]) => `  let ${prefix}_c_${k}: f32 = ${fmtF32(v)};`);
  }

  tmp(tag) {
    return `${this.prefix}_${tag}${this.ids++}`;
  }

  bind(expr, cse, indent, tag, type) {
    if (!cse.has(expr)) {
      const name = this.tmp(tag);
      this.lines.push(`${indent}let ${name}: ${type} = ${expr};`);
      cse.set(expr, name);
    }
    return cse.get(expr);
  }

  // f32 emitter; lets read as <prefix>_<letTag>_<name>
  scalar(indent, cse, letTag = 'l', tag = 't') {
    const emit = (node) => {
      if (node.kind === 'num') return fmtF32(node.value);
      if (node.kind === 'var') {
        if (WGSL_VARS.has(node.name)) return WGSL_VARS.get(node.name);
        const c = Object.hasOwn(this.extraVars, node.name) ? 'c' : letTag;
        return `${this.prefix}_${c}_${node.name}`;
      }
      const a = node.args.map(emit);
      if (node.kind !== 'call') return this.bind(opText(node, a), cse, indent, tag, 'f32');
      const expr = WGSL_CALLS[node.fn]?.(a) ?? `${node.fn}(${a.join(', ')})`;
      return this.bind(expr, cse, indent, tag, 'f32');
    };
    return emit;
  }
}

// Dual3 text of a binary op with one scalar side: [dual op scalar, scalar op dual]
const D3_MIXED = {
  '+': [(d, s) => `Dual3(${d}.v + ${s}, ${d}.g)`, (s, d) => `Dual3(${s} + ${d}.v, ${d}.g)`],
  '-': [(d, s) => `Dual3(${d}.v - ${s}, ${d}.g)`, (s, d) => `Dual3(${s} - ${d}.v, -${d}.g)`],
  '*': [(d, s) => `Dual3(${d}.v * ${s}, ${d}.g * ${s})`, (s, d) => `Dual3(${s} * ${d}.v, ${s} * ${d}.g)`],
  '/': [(d, s) => `d3_div_s(${d}, ${s})`, (s, d) => `d3_div(d3_const(${s}), ${d})`],
};
const D3_BIN = { '+': 'add', '-': 'sub', '*': 'mul', '/': 'div' };
const D3_AXES = new Map([
  ['x', 'Dual3(p_in.x, vec3<f32>(1.0, 0.0, 0.0))'],
  ['y', 'Dual3(p_in.y, vec3<f32>(0.0, 1.0, 0.0))'],
  ['z', 'Dual3(p_in.z, vec3<f32>(0.0, 0.0, 1.0))'],
]);

// ---------------------------------------------------------------------------------------------------------------
// Interval arithmetic

const UNBOUNDED = [-Infinity, Infinity];
const ZERO_IV = [0.0, 0.0];
const UNIT_IV = [-1.0, 1.0];

// [lo, hi] with a NaN end (inf - inf) widened to unbounded
const nanToInf = (lo, hi) => [Number.isNaN(lo) ? -Infinity : lo, Number.isNaN(hi) ? Infinity : hi];
const ivAdd = (a, b) => nanToInf(a[0] + b[0], a[1] + b[1]);
const ivSub = (a, b) => nanToInf(a[0] - b[1], a[1] - b[0]);

function ivMul(a, b) {
  if (a[0] === 0 && a[1] === 0) return [0, 0];
  if (b[0] === 0 && b[1] === 0) return [0, 0];
  const p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]];
  if (p.some(Number.isNaN)) return [-Infinity, Infinity];
  return [Math.min(...p), Math.max(...p)];
}

function ivDiv(a, b) {
  if ((b[0] > 0 && Number.isFinite(b[0])) || (b[1] < 0 && Number.isFinite(b[1]))) {
    return ivMul(a, [1.0 / b[1], 1.0 / b[0]]);
  }
  return [-Infinity, Infinity];
}

function ivAbs(a) {
  if (a[0] >= 0) return [a[0], a[1]];
  if (a[1] <= 0) return [-a[1], -a[0]];
  return [0, Math.max(-a[0], a[1])];
}

function ivSq(a) {
  const ab = ivAbs(a);
  return [ab[0] * ab[0], ab[1] * ab[1]];
}

const ivNeg = (a) => [-a[1], -a[0]];
const ivHull = (a, b) => [Math.min(a[0], b[0]), Math.max(a[1], b[1])];
// floor or round of an interval; an infinite (or NaN) end stays unbounded
const ivStep = (a, f) => [Number.isFinite(a[0]) ? f(a[0]) : -Infinity, Number.isFinite(a[1]) ? f(a[1]) : Infinity];
const IV_BIN = { '+': ivAdd, '-': ivSub, '*': ivMul, '/': ivDiv };

// Value interval of a call from its argument intervals; tan and missing entries are unbounded
const IV_CALLS = {
  sin: () => UNIT_IV,
  cos: () => UNIT_IV,
  sign: () => UNIT_IV,
  atan2: () => [-Math.PI, Math.PI],
  abs: (a) => ivAbs(a[0]),
  sq: (a) => ivSq(a[0]),
  sqrt: (a) => [Math.sqrt(Math.max(a[0][0], 0.0)), Math.sqrt(Math.max(a[0][1], 0.0))],
  hypot: (a) => {
    const ax = ivAbs(a[0]);
    const ay = ivAbs(a[1]);
    return [Math.hypot(ax[0], ay[0]), Math.hypot(ax[1], ay[1])];
  },
  min: (a) => [Math.min(a[0][0], a[1][0]), Math.min(a[0][1], a[1][1])],
  max: (a) => [Math.max(a[0][0], a[1][0]), Math.max(a[0][1], a[1][1])],
  clamp: (a) => [Math.min(Math.max(a[0][0], a[1][0]), a[2][0]), Math.min(Math.max(a[0][1], a[1][0]), a[2][1])],
  smin: (a) => {
    if (!(a[2][1] >= 0 && Number.isFinite(a[2][1]))) return UNBOUNDED;
    return [Math.min(a[0][0], a[1][0]) - 0.25 * a[2][1], Math.min(a[0][1], a[1][1])];
  },
  floor: (a) => ivStep(a[0], Math.floor),
  round: (a) => ivStep(a[0], Math.round),
};

// Memoized evaluator of `valueOf` over AST nodes
function memoized(valueOf) {
  const memo = new Map();
  return (node) => {
    if (!memo.has(node)) memo.set(node, valueOf(node));
    return memo.get(node);
  };
}

function computeStaticBounds(lets, extraVars) {
  const letBounds = new Map();
  const evalIv = memoized((node) => {
    if (node.kind === 'num') return [node.value, node.value];
    if (node.kind === 'var') {
      const c = constValue(node.name, extraVars);
      return c !== undefined ? [c, c] : letBounds.get(node.name) ?? UNBOUNDED;
    }
    const a = node.args.map(evalIv);
    if (node.kind === 'neg') return ivNeg(a[0]);
    if (node.kind === 'bin') return IV_BIN[node.op](a[0], a[1]);
    return IV_CALLS[node.fn]?.(a) ?? UNBOUNDED;
  });
  for (const { name, ast } of lets) {
    letBounds.set(name, evalIv(ast));
  }
  return evalIv;
}

// Interval forward-mode AD over a box: { v: value interval, g: [d/dx, d/dy, d/dz] intervals }
const constAd = (c) => ({ v: [c, c], g: [ZERO_IV, ZERO_IV, ZERO_IV] });
const UNBOUNDED_AD = { v: UNBOUNDED, g: [UNBOUNDED, UNBOUNDED, UNBOUNDED] };
// f(u) with value interval v and derivative interval df
const chainAd = (v, df, u) => ({ v, g: u.g.map((g) => ivMul(df, g)) });
const hullAd = (v, a, b) => ({ v, g: a.g.map((g, k) => ivHull(g, b.g[k])) });
const AD_BIN = {
  '+': (l, r) => ({ v: ivAdd(l.v, r.v), g: l.g.map((g, k) => ivAdd(g, r.g[k])) }),
  '-': (l, r) => ({ v: ivSub(l.v, r.v), g: l.g.map((g, k) => ivSub(g, r.g[k])) }),
  '*': (l, r) => ({ v: ivMul(l.v, r.v), g: l.g.map((g, k) => ivAdd(ivMul(g, r.v), ivMul(l.v, r.g[k]))) }),
  '/': (l, r) => {
    const den2 = ivSq(r.v);
    return { v: ivDiv(l.v, r.v), g: l.g.map((g, k) => ivDiv(ivSub(ivMul(g, r.v), ivMul(l.v, r.g[k])), den2)) };
  },
};
const AD_CALLS = {
  sin: (a) => chainAd(UNIT_IV, UNIT_IV, a[0]),
  cos: (a) => chainAd(UNIT_IV, UNIT_IV, a[0]),
  abs: (a) => {
    const df = a[0].v[0] >= 0 ? [1.0, 1.0] : a[0].v[1] <= 0 ? [-1.0, -1.0] : UNIT_IV;
    return chainAd(ivAbs(a[0].v), df, a[0]);
  },
  sq: (a) => chainAd(ivSq(a[0].v), ivMul([2.0, 2.0], a[0].v), a[0]),
  sqrt: (a) => {
    if (!(a[0].v[0] > 1e-12)) return UNBOUNDED_AD;
    const lo = Math.sqrt(a[0].v[0]);
    const hi = Math.sqrt(a[0].v[1]);
    return chainAd([lo, hi], [0.5 / hi, 0.5 / lo], a[0]);
  },
  hypot: (a) => {
    const ax = ivAbs(a[0].v);
    const ay = ivAbs(a[1].v);
    const g = a[0].g.map((g0, k) => ivAdd(ivMul(UNIT_IV, g0), ivMul(UNIT_IV, a[1].g[k])));
    return { v: [Math.hypot(ax[0], ay[0]), Math.hypot(ax[1], ay[1])], g };
  },
  min: (a) => hullAd([Math.min(a[0].v[0], a[1].v[0]), Math.min(a[0].v[1], a[1].v[1])], a[0], a[1]),
  max: (a) => hullAd([Math.max(a[0].v[0], a[1].v[0]), Math.max(a[0].v[1], a[1].v[1])], a[0], a[1]),
  clamp: (a) => ({
    v: [Math.max(a[0].v[0], a[1].v[0]), Math.min(a[0].v[1], a[2].v[1])],
    g: a[0].g.map((g, k) => ivHull(ZERO_IV, ivHull(g, ivHull(a[1].g[k], a[2].g[k])))),
  }),
  smin: (a) => {
    const k = a[2];
    if (!(k.v[1] >= 0 && Number.isFinite(k.v[1]) && k.g.every((g) => g[0] === 0 && g[1] === 0))) return UNBOUNDED_AD;
    return hullAd([Math.min(a[0].v[0], a[1].v[0]) - 0.25 * k.v[1], Math.min(a[0].v[1], a[1].v[1])], a[0], a[1]);
  },
};

function computeBoxLipschitzUpperBound(termNode, lets, extraVars, boxR) {
  const [Rx, Ry, Rz] = boxR;
  const deps = letDeps(termNode, lets);
  const letAd = new Map();
  const evalAd = memoized((node) => {
    if (node.kind === 'num') return constAd(node.value);
    if (node.kind === 'var') {
      const axis = ['x', 'y', 'z'].indexOf(node.name);
      if (axis >= 0) {
        return { v: [-boxR[axis], boxR[axis]], g: [0, 1, 2].map((k) => (k === axis ? [1.0, 1.0] : ZERO_IV)) };
      }
      const c = constValue(node.name, extraVars);
      return c !== undefined ? constAd(c) : letAd.get(node.name) ?? UNBOUNDED_AD;
    }
    const a = node.args.map(evalAd);
    if (node.kind === 'neg') return { v: ivNeg(a[0].v), g: a[0].g.map(ivNeg) };
    if (node.kind === 'bin') return AD_BIN[node.op](a[0], a[1]);
    return AD_CALLS[node.fn]?.(a) ?? UNBOUNDED_AD;
  });
  for (const { name, ast } of deps) {
    letAd.set(name, evalAd(ast));
  }
  const [Lx, Ly, Lz] = evalAd(termNode).g.map((g) => Math.max(Math.abs(g[0]), Math.abs(g[1])));
  if (!Number.isFinite(Lx + Ly + Lz)) return Infinity;

  // Compile fast scalar JS evaluator for termNode to certify supremum over [-Rx, Rx] x [-Ry, Ry] x [-Rz, Rz]
  const varName = (nm) => (BOX_JS_VARS.has(nm) ? nm : Object.hasOwn(extraVars, nm) ? `v_${nm}` : `l_${nm}`);
  const jsLines = jsPrelude(extraVars);
  for (const { name, ast } of deps) {
    jsLines.push(`const l_${name} = ${jsExpr(ast, varName, true)};`);
  }
  jsLines.push(`return ${jsExpr(termNode, varName, true)};`);
  const fn = compileJs('x, y, z', jsLines, Math.round);

  // Cells hold (x, y, z, f) at their centres; f + err bounds f over the cell. Each refinement splits the cells that
  // may beat the best sample by the tolerance into 8; writes past the end of a level's array are dropped.
  const M0 = 48;
  let hx = Rx / M0;
  let hy = Ry / M0;
  let hz = Rz / M0;
  let err = Lx * hx + Ly * hy + Lz * hz;
  let maxSample = -Infinity;
  const sample = (out, i, x, y, z) => {
    const v = fn(x, y, z);
    out[4 * i] = x;
    out[4 * i + 1] = y;
    out[4 * i + 2] = z;
    out[4 * i + 3] = v;
    if (v > maxSample) maxSample = v;
  };
  let nAct = M0 * M0 * M0;
  let cells = new Float64Array(4 * nAct);
  let idx = 0;
  for (let iz = 0; iz < M0; iz++) {
    for (let iy = 0; iy < M0; iy++) {
      for (let ix = 0; ix < M0; ix++) {
        sample(cells, idx++, -Rx + (2 * ix + 1) * hx, -Ry + (2 * iy + 1) * hy, -Rz + (2 * iz + 1) * hz);
      }
    }
  }

  let maxPrunedUb = -Infinity;
  let totalEvals = nAct;
  for (let lv = 0; lv < 2; lv++) {
    const cutUb = maxSample + (lv === 0 ? 0.52 : 0.55) * err;
    let keepCnt = 0;
    for (let i = 0; i < nAct; i++) {
      if (cells[4 * i + 3] + err > cutUb) keepCnt++;
    }
    if (keepCnt === 0 || totalEvals + keepCnt * 8 > 500000) break;
    const nhx = 0.5 * hx;
    const nhy = 0.5 * hy;
    const nhz = 0.5 * hz;
    const next = new Float64Array(4 * 8 * keepCnt);
    let out = 0;
    for (let i = 0; i < nAct; i++) {
      const ub = cells[4 * i + 3] + err;
      if (ub <= cutUb) {
        if (ub > maxPrunedUb) maxPrunedUb = ub;
        continue;
      }
      for (let dz = -1; dz <= 1; dz += 2) {
        for (let dy = -1; dy <= 1; dy += 2) {
          for (let dx = -1; dx <= 1; dx += 2) {
            sample(next, out++, cells[4 * i] + dx * nhx, cells[4 * i + 1] + dy * nhy, cells[4 * i + 2] + dz * nhz);
          }
        }
      }
    }
    totalEvals += keepCnt * 8;
    [hx, hy, hz] = [nhx, nhy, nhz];
    err = Lx * hx + Ly * hy + Lz * hz;
    nAct = out;
    cells = next;
  }

  let maxActiveUb = -Infinity;
  for (let i = 0; i < nAct; i++) {
    const ub = cells[4 * i + 3] + err;
    if (ub > maxActiveUb) maxActiveUb = ub;
  }
  const certHi = Math.max(maxPrunedUb, maxActiveUb);
  return Number.isFinite(certHi) ? certHi + 1e-5 * (1.0 + Math.abs(certHi)) : Infinity;
}

export class CompiledExpr {
  constructor(source, extraVars = null, bounds = null) {
    this.source = source;
    this.bounds = Array.isArray(bounds) && bounds.length === 3 ? bounds.map(Number) : null;
    this._boxTermCache = new Map();
    this.extraVars = {};
    for (const [k, v] of Object.entries(extraVars ?? {})) {
      this.extraVars[k] = Number(v);
    }
    const parts = source.split(';').map((s) => s.trim()).filter((s) => s.length > 0);
    if (parts.length === 0) throw new Error('Empty expr string');

    this.lets = [];
    this.freeNames = new Set();
    const boundNames = new Set([...Object.keys(this.extraVars), 'x', 'y', 'z', 'pi', 'tau']);
    for (const stmt of parts.slice(0, -1)) {
      const eqIdx = stmt.indexOf('=');
      if (!stmt.startsWith('let ') || eqIdx < 0) {
        throw new Error(`Expected 'let name = expr' in '${stmt}'`);
      }
      const name = stmt.slice(4, eqIdx).trim();
      if (!/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(name) || EXPR_FUNCS.has(name)) {
        throw new Error(`Invalid let binding name '${name}'`);
      }
      const ast = parseExprString(stmt.slice(eqIdx + 1).trim());
      collectFreeVars(ast, boundNames, this.freeNames);
      boundNames.add(name);
      this.lets.push({ name, ast });
    }

    const ret = parts[parts.length - 1];
    this.finalAst = parseExprString(ret.startsWith('return ') ? ret.slice(7).trim() : ret);
    collectFreeVars(this.finalAst, boundNames, this.freeNames);
    this.parametric = [...this.freeNames].some((nm) => PARAM_NAMES.has(nm));

    // Fast compiled JS scalar evaluator for CPU reference quadrature
    const varName = (nm) => (SCALAR_JS_VARS.has(nm) ? nm : `v_${nm}`);
    const lines = jsPrelude(this.extraVars);
    for (const { name, ast } of this.lets) {
      lines.push(`const v_${name} = ${jsExpr(ast, varName, false)};`);
    }
    lines.push(`return ${jsExpr(this.finalAst, varName, false)};`);
    this._scalarFn = compileJs('x, y, z, s0, s1, s2, s3, t', lines, roundEven);
  }

  // (no helper calls: this is the per-point hot path of expr shapes at load)
  evalPoint(x, y, z, s = null, t = 0.0) {
    const s0 = s && s.length > 0 ? s[0] : 0.0;
    const s1 = s && s.length > 1 ? s[1] : 0.0;
    const s2 = s && s.length > 2 ? s[2] : 0.0;
    const s3 = s && s.length > 3 ? s[3] : 0.0;
    return this._scalarFn(x, y, z, s0, s1, s2, s3, t);
  }

  // N points packed in Float64Array X (length 3 * N) into out (length N): the fast path of ExprShape.sdfBatch, which
  // load-time quadrature calls heavily
  evalBatch(X, N, s = null, t = 0.0, out = null) {
    const res = out ?? new Float64Array(N);
    const s0 = sAt(s, 0), s1 = sAt(s, 1), s2 = sAt(s, 2), s3 = sAt(s, 3);
    const fn = this._scalarFn;
    for (let i = 0; i < N; i++) res[i] = fn(X[3 * i], X[3 * i + 1], X[3 * i + 2], s0, s1, s2, s3, t);
    return res;
  }

  /**
   * Emit WGSL statements computing the scalar f32 value of this expression (with flat DAG CSE
   * and bit-exact algebraic upper-bound short-circuiting on max(A, B) when B <= hi_B).
   * Inputs in scope: p_in: vec3<f32>, s_in: vec4<f32>, t_in: f32.
   */
  emitWgslScalar(varPrefix) {
    return this._emitWgslScalarImpl(varPrefix, false);
  }

  /**
   * Emit WGSL statements computing a certified lower bound <= exact scalar f32 value whenever
   * the result is >= f_cut_in, and the exact scalar f32 value whenever the result < f_cut_in.
   * Exploits max(A, B) >= A AND exact static upper bounds B <= hi_B to short-circuit trig lattices.
   * Inputs in scope: p_in: vec3<f32>, s_in: vec4<f32>, t_in: f32, f_cut_in: f32.
   */
  emitWgslScalarLb(varPrefix) {
    return this._emitWgslScalarImpl(varPrefix, true);
  }

  _emitWgslScalarFlat(varPrefix) {
    const body = new WgslBody(varPrefix, this.extraVars);
    const emit = body.scalar('  ', new Map());
    for (const { name, ast } of this.lets) {
      const val = emit(ast);
      body.lines.push(`  let ${varPrefix}_l_${name}: f32 = ${val};`);
    }
    const expr = emit(this.finalAst);
    return { lines: body.lines, expr };
  }

  _emitWgslScalarImpl(varPrefix, useCutIn) {
    const letMap = new Map(this.lets.map((l) => [l.name, l.ast]));
    const getCost = memoized((node) => {
      if (node.kind === 'num') return 0;
      if (node.kind === 'var') return letMap.has(node.name) ? getCost(letMap.get(node.name)) : 0;
      const own = node.kind !== 'call' ? 1 : TRIG_FUNCS.has(node.fn) ? 12 : 2;
      return node.args.reduce((s, x) => s + getCost(x), own);
    });

    // operands of the top-level max chain, looking through lets
    const maxTerms = [];
    const flattenMax = (node) => {
      const inner = node.kind === 'var' && letMap.has(node.name) ? letMap.get(node.name) : node;
      if (inner.kind === 'call' && inner.fn === 'max' && inner.args.length === 2) inner.args.forEach(flattenMax);
      else maxTerms.push(node);
    };
    flattenMax(this.finalAst);
    const n = maxTerms.length;

    if (n < 2) {
      return this._emitWgslScalarFlat(varPrefix);
    }
    maxTerms.sort((a, b) => getCost(a) - getCost(b));
    if (getCost(maxTerms[n - 1]) < 8) {
      return this._emitWgslScalarFlat(varPrefix);
    }

    // suffixHi[i] (suffixHiBox[i]): certified upper bound of the terms after i everywhere (inside the box)
    const evalIv = computeStaticBounds(this.lets, this.extraVars);
    const boxR = !this.parametric && this.bounds ? this.bounds.map((b) => 1.15 * b) : null;
    const suffixHi = [];
    const suffixHiBox = [];
    let runHi = -Infinity;
    let runHiBox = -Infinity;
    for (let i = n - 1; i >= 0; i--) {
      suffixHi[i] = runHi;
      suffixHiBox[i] = runHiBox;
      const bnd = evalIv(maxTerms[i]);
      const hiPad = Number.isFinite(bnd[1]) ? bnd[1] + 1e-5 * (1.0 + Math.abs(bnd[1])) : Infinity;
      let hiBox = hiPad;
      if (boxR && getCost(maxTerms[i]) >= 8) {
        const certBox = this._getBoxTermBound(maxTerms[i], boxR);
        if (certBox < hiBox) hiBox = certBox;
      }
      runHi = Math.max(runHi, hiPad);
      runHiBox = Math.max(runHiBox, hiBox);
    }

    const hasUsefulBound = (_, i) => i + 1 < n && getCost(maxTerms[i + 1]) >= 8 &&
      (Number.isFinite(suffixHi[i]) || Number.isFinite(suffixHiBox[i]));
    if (!useCutIn && !suffixHi.some(hasUsefulBound)) {
      return this._emitWgslScalarFlat(varPrefix);
    }

    const body = new WgslBody(varPrefix, this.extraVars);
    const { lines } = body;
    let inBoxVar = null;
    if (boxR && suffixHiBox.some((hb, i) => hb < suffixHi[i] && i + 1 < n)) {
      inBoxVar = `${varPrefix}_in_box`;
      lines.push(`  let ${inBoxVar}: bool = all(abs(p_in) <= vec3<f32>(${boxR.map(fmtF32).join(', ')}));`);
    }
    const fmtUpperExpr = (i) => {
      const hs = suffixHi[i];
      const hb = suffixHiBox[i];
      if (inBoxVar && Number.isFinite(hb) && hb < hs) {
        const outExpr = Number.isFinite(hs) ? fmtF32(hs) : '1e30';
        return `select(${outExpr}, ${fmtF32(hb)}, ${inBoxVar})`;
      }
      return Number.isFinite(hs) ? fmtF32(hs) : null;
    };

    // Emits the lets a term still needs, then the term; top-level lets stay in scope for later terms
    const emittedLets = new Set();
    const emitBlockTerm = (termNode, indent, cse) => {
      const emit = body.scalar(indent, cse);
      for (const { name, ast } of letDeps(termNode, this.lets).filter((l) => !emittedLets.has(l.name))) {
        const val = emit(ast);
        lines.push(`${indent}let ${varPrefix}_l_${name}: f32 = ${val};`);
        if (indent === '  ') emittedLets.add(name);
      }
      return emit(termNode);
    };

    const topCse = new Map();
    if (useCutIn) {
      let curMax = null;
      for (let i = 0; i < n; i++) {
        const v = emitBlockTerm(maxTerms[i], '  ', topCse);
        if (curMax === null) {
          curMax = v;
        } else {
          const mName = body.tmp('m');
          lines.push(`  let ${mName}: f32 = max(${curMax}, ${v});`);
          curMax = mName;
        }
        if (i + 1 < n && getCost(maxTerms[i + 1]) >= 8) {
          const hiExpr = fmtUpperExpr(i);
          const thrExpr = hiExpr ? `min(f_cut_in, ${hiExpr})` : 'f_cut_in';
          lines.push(`  if (${curMax} >= ${thrExpr}) { return ${curMax}; }`);
        }
      }
      return { lines, expr: curMax };
    }

    // Exact structured-if path (no early return, safe inside any WGSL function or renderer!)
    const accName = `${varPrefix}_acc`;
    const v0 = emitBlockTerm(maxTerms[0], '  ', topCse);
    lines.push(`  var ${accName}: f32 = ${v0};`);
    for (let i = 1; i < n; i++) {
      const prevHiExpr = fmtUpperExpr(i - 1);
      if (prevHiExpr && getCost(maxTerms[i]) >= 8) {
        lines.push(`  if (${accName} < ${prevHiExpr}) {`);
        const vi = emitBlockTerm(maxTerms[i], '    ', new Map(topCse));
        lines.push(`    ${accName} = max(${accName}, ${vi});`, '  }');
      } else {
        const vi = emitBlockTerm(maxTerms[i], '  ', topCse);
        lines.push(`  ${accName} = max(${accName}, ${vi});`);
      }
    }
    return { lines, expr: accName };
  }

  _getBoxTermBound(termNode, boxR) {
    if (!this._boxTermCache.has(termNode)) {
      this._boxTermCache.set(termNode, computeBoxLipschitzUpperBound(termNode, this.lets, this.extraVars, boxR));
    }
    return this._boxTermCache.get(termNode);
  }

  /**
   * Emit WGSL forward-mode AD statements computing Dual3(val, grad_xyz) with scalar-constant
   * specialization, sin/cos pairing and DAG CSE.
   * Inputs in scope: p_in: vec3<f32>, s_in: vec4<f32>, t_in: f32.
   */
  emitWgslDual3(varPrefix) {
    const body = new WgslBody(varPrefix, this.extraVars);
    const letIsSpatial = new Map();
    const isSpatial = (node) => {
      if (node.kind === 'var') return D3_AXES.has(node.name) || letIsSpatial.get(node.name) === true;
      return (node.args ?? []).some(isSpatial);
    };
    for (const { name, ast } of this.lets) {
      letIsSpatial.set(name, isSpatial(ast));
    }

    const emitS = body.scalar('  ', new Map(), 'ls', 'ts');
    const cseD = new Map();
    const trigCache = new Map();
    const emitD = (node) => {
      if (!isSpatial(node)) {
        return `d3_const(${emitS(node)})`;
      }
      if (node.kind === 'var') {
        return D3_AXES.get(node.name) ?? `${varPrefix}_ld_${node.name}`;
      }
      let exprStr;
      if (node.kind === 'neg') {
        exprStr = `d3_neg(${emitD(node.args[0])})`;
      } else if (node.kind === 'bin') {
        const sp = node.args.map(isSpatial);
        const [l, r] = node.args.map((a, k) => (sp[k] ? emitD(a) : emitS(a)));
        exprStr = sp[0] && sp[1] ? `d3_${D3_BIN[node.op]}(${l}, ${r})` : D3_MIXED[node.op][sp[0] ? 0 : 1](l, r);
      } else if ((node.fn === 'sin' || node.fn === 'cos') && node.args.length === 1) {
        const u = emitD(node.args[0]);
        if (!trigCache.has(u)) {
          const sN = body.tmp('ts');
          const cN = body.tmp('ts');
          body.lines.push(`  let ${sN}: f32 = sin(${u}.v);`, `  let ${cN}: f32 = cos(${u}.v);`);
          trigCache.set(u, { sN, cN });
        }
        const { sN, cN } = trigCache.get(u);
        exprStr = node.fn === 'sin' ? `Dual3(${sN}, ${cN} * ${u}.g)` : `Dual3(${cN}, -${sN} * ${u}.g)`;
      } else if ((node.fn === 'max' || node.fn === 'min') && !isSpatial(node.args[1])) {
        exprStr = `d3_${node.fn}_s(${emitD(node.args[0])}, ${emitS(node.args[1])})`;
      } else {
        exprStr = `d3_${node.fn}(${node.args.map(emitD).join(', ')})`;
      }
      return body.bind(exprStr, cseD, '  ', 'td', 'Dual3');
    };

    for (const { name, ast } of this.lets) {
      if (letIsSpatial.get(name)) {
        const val = emitD(ast);
        body.lines.push(`  let ${varPrefix}_ld_${name}: Dual3 = ${val};`);
      } else {
        const val = emitS(ast);
        body.lines.push(`  let ${varPrefix}_ls_${name}: f32 = ${val};`);
      }
    }
    const expr = emitD(this.finalAst);
    return { lines: body.lines, expr };
  }
}

export const WGSL_DUAL3_HELPERS = /* wgsl */ `
struct Dual3 {
  v: f32,
  g: vec3<f32>,
};

fn void_unused_lb(_x: f32) {}

fn sdp_sq(u: f32) -> f32 {
  return u * u;
}

fn sdp_hypot(a: f32, b: f32) -> f32 {
  return sqrt(a * a + b * b);
}

fn d3_div_s(a: Dual3, s: f32) -> Dual3 {
  let inv = 1.0 / s;
  return Dual3(a.v * inv, a.g * inv);
}

fn d3_max_s(a: Dual3, s: f32) -> Dual3 {
  return Dual3(max(a.v, s), select(vec3<f32>(0.0), a.g, a.v >= s));
}

fn d3_min_s(a: Dual3, s: f32) -> Dual3 {
  return Dual3(min(a.v, s), select(vec3<f32>(0.0), a.g, a.v <= s));
}

fn sdp_smin(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0);
  return min(a, b) - (h * h) / max(4.0 * k, 1e-30);
}

fn d3_const(c: f32) -> Dual3 {
  return Dual3(c, vec3<f32>(0.0));
}

fn d3_neg(a: Dual3) -> Dual3 {
  return Dual3(-a.v, -a.g);
}

fn d3_add(a: Dual3, b: Dual3) -> Dual3 {
  return Dual3(a.v + b.v, a.g + b.g);
}

fn d3_sub(a: Dual3, b: Dual3) -> Dual3 {
  return Dual3(a.v - b.v, a.g - b.g);
}

fn d3_mul(a: Dual3, b: Dual3) -> Dual3 {
  return Dual3(a.v * b.v, a.v * b.g + b.v * a.g);
}

fn d3_div(a: Dual3, b: Dual3) -> Dual3 {
  let inv = 1.0 / b.v;
  let q = a.v * inv;
  return Dual3(q, (a.g - q * b.g) * inv);
}

fn d3_tan(a: Dual3) -> Dual3 {
  let c = cos(a.v);
  return Dual3(tan(a.v), a.g / max(c * c, 1e-12));
}

fn d3_atan2(y: Dual3, x: Dual3) -> Dual3 {
  let r2 = max(x.v * x.v + y.v * y.v, 1e-20);
  return Dual3(atan2(y.v, x.v), (x.v * y.g - y.v * x.g) / r2);
}

fn d3_sqrt(a: Dual3) -> Dual3 {
  let u = max(a.v, 0.0);
  let r = sqrt(u);
  let g = select(vec3<f32>(0.0), 0.5 * a.g / max(r, 1e-12), a.v > 0.0);
  return Dual3(r, g);
}

fn d3_abs(a: Dual3) -> Dual3 {
  return Dual3(abs(a.v), select(-a.g, a.g, a.v >= 0.0));
}

fn d3_min(a: Dual3, b: Dual3) -> Dual3 {
  return Dual3(min(a.v, b.v), select(b.g, a.g, a.v <= b.v));
}

fn d3_max(a: Dual3, b: Dual3) -> Dual3 {
  return Dual3(max(a.v, b.v), select(b.g, a.g, a.v >= b.v));
}

fn d3_clamp(v: Dual3, lo: Dual3, hi: Dual3) -> Dual3 {
  return d3_min(d3_max(v, lo), hi);
}

fn d3_hypot(a: Dual3, b: Dual3) -> Dual3 {
  let r = sdp_hypot(a.v, b.v);
  let g = select(vec3<f32>(0.0), (a.v * a.g + b.v * b.g) / max(r, 1e-12), r > 1e-12);
  return Dual3(r, g);
}

fn d3_sign(a: Dual3) -> Dual3 {
  return Dual3(sign(a.v), vec3<f32>(0.0));
}

fn d3_round(a: Dual3) -> Dual3 {
  return Dual3(round(a.v), vec3<f32>(0.0));
}

fn d3_floor(a: Dual3) -> Dual3 {
  return Dual3(floor(a.v), vec3<f32>(0.0));
}

fn d3_sq(a: Dual3) -> Dual3 {
  return Dual3(a.v * a.v, 2.0 * a.v * a.g);
}

fn d3_smin(a: Dual3, b: Dual3, k: Dual3) -> Dual3 {
  let kv = max(k.v, 1e-20);
  let h = max(kv - abs(a.v - b.v), 0.0);
  let val = min(a.v, b.v) - (h * h) / (4.0 * kv);
  let w = clamp(0.5 + 0.5 * (b.v - a.v) / kv, 0.0, 1.0);
  let g = w * a.g + (1.0 - w) * b.g - w * (1.0 - w) * k.g;
  return Dual3(val, g);
}
`;
