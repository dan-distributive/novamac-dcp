/**
 * @file    ir-run.js
 *          Runs translator IR (tools/ir_dump.py: a normalised jaxpr as JSON plus a weight blob) on jax-js.
 *          An interpreter rather than a code generator: under jax.jit, jax-js traces the interpreter
 *          and compiles the result, so the "generated code" is jax-js's own fused kernels. Each JAX
 *          primitive is one rule in RULES; XLA-style gather/scatter become jax-js's fully indexed form.
 *          jax-js has move semantics, so every variable is read with .ref except on its last use.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';

const fs = require('fs');
const path = require('path');

function loadIR(dir, name)
{
  const ir = JSON.parse(fs.readFileSync(path.join(dir, name + '.json'), 'utf8'));
  const buf = fs.readFileSync(path.join(dir, name + '.bin'));
  const blob = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return { ir, blob };
}

const TYPED = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array, bool: Uint8Array, float16: Uint16Array };

function blobArray(jax, blob, rec)
{
  const T = TYPED[rec.dtype];
  if (!T)
    throw new Error(`blob dtype ${rec.dtype} not supported`);
  const view = new T(blob, rec.offset, rec.nbytes / T.BYTES_PER_ELEMENT);
  const data = rec.dtype === 'bool' ? Array.from(view, (v) => v !== 0) : view.slice();
  return jax.numpy.array(data, { dtype: rec.dtype === 'float16' ? 'float16' : rec.dtype }).reshape(rec.shape);
}

const range = (n) => Array.from({ length: n }, (_, i) => i);
const prod = (a) => a.reduce((x, y) => x * y, 1);

function makeRules(jax)
{
  const np = jax.numpy, lax = jax.lax, core = jax.core;
  const un = (f) => ([x]) => [f(x)];
  const bin = (f) => ([x, y]) => [f(x, y)];
  const isBool = (x) => x.dtype === 'bool';
  const isFloat = (x) => x.dtype.startsWith('float');

  function iotaAlong(n, axis, rank)
  {
    const shape = range(rank).map((i) => (i === axis ? n : 1));
    return np.arange(n, undefined, undefined, { dtype: 'int32' }).reshape(shape);
  }

  /** XLA gather, as one fully indexed jax-js gather over every operand dimension. */
  function gatherXla(operand, indices, p)
  {
    const dn = p.dimension_numbers, S = p.slice_sizes, O = operand.shape, n = O.length;
    if (dn.operand_batching_dims.length)
      throw new Error('gather: batching dims not supported');
    const Bs = indices.shape.slice(0, -1), b = Bs.length, rank = b + n;
    const full = [...Bs, ...S];
    const idx = [];
    let valid = null;
    for (let d = 0; d < n; d++)
    {
      let ix = iotaAlong(S[d], b + d, rank);
      const k = dn.start_index_map.indexOf(d);
      if (k >= 0)
      {
        let start = core.reshape(core.shrink(indices.ref,
          [...Bs.map((s) => [0, s]), [k, k + 1]]), [...Bs, ...range(n).map(() => 1)]);
        start = core.cast(start, 'int32');
        if (p.mode === 'FILL_OR_DROP')
        {
          const ok = np.logicalAnd(np.greaterEqual(start.ref, 0), np.lessEqual(start.ref, O[d] - S[d]));
          valid = valid ? np.logicalAnd(valid, ok) : ok;
        }
        start = np.clip(start, 0, O[d] - S[d]);
        ix = np.add(start, ix);
      }
      idx.push(np.broadcastTo(ix, full));
    }
    indices.dispose?.();
    let g = core.gather(operand, idx, range(n), 0);
    if (valid)
      g = np.where(np.broadcastTo(valid, full), g, np.zeros(full, { dtype: g.dtype }));
    // drop collapsed dims, then put slice dims at offset_dims and batch dims elsewhere
    const kept = range(n).filter((d) => !dn.collapsed_slice_dims.includes(d));
    g = core.reshape(g, [...Bs, ...kept.map((d) => S[d])]);
    const outRank = b + kept.length;
    const perm = new Array(outRank);
    dn.offset_dims.forEach((pos, j) => { perm[pos] = b + j; });
    let bi = 0;
    for (let i = 0; i < outRank; i++)
      if (perm[i] === undefined)
        perm[i] = bi++;
    return perm.every((v, i) => v === i) ? g : core.transpose(g, perm);
  }

  /** XLA scatter (update or add), as a fully indexed jax-js scatter combined with the operand. */
  function scatterXla(operand, indices, updates, p, op)
  {
    const dn = p.dimension_numbers, O = operand.shape, n = O.length, U = updates.shape, r = U.length;
    if (dn.operand_batching_dims.length)
      throw new Error('scatter: batching dims not supported');
    const scatterAxes = range(r).filter((i) => !dn.update_window_dims.includes(i));
    const Bs = indices.shape.slice(0, -1);
    const windowOf = []; // operand dim -> updates axis, or -1 when inserted
    let w = 0;
    for (let d = 0; d < n; d++)
      windowOf.push(dn.inserted_window_dims.includes(d) ? -1 : dn.update_window_dims[w++]);
    const idx = [];
    let valid = null;
    for (let d = 0; d < n; d++)
    {
      const ax = windowOf[d];
      let ix = ax >= 0 ? iotaAlong(U[ax], ax, r) : np.zeros(range(r).map(() => 1), { dtype: 'int32' });
      const k = dn.scatter_dims_to_operand_dims.indexOf(d);
      if (k >= 0)
      {
        let start = core.reshape(core.shrink(indices.ref, [...Bs.map((s) => [0, s]), [k, k + 1]]), Bs);
        start = core.cast(start, 'int32');
        // Bs axes go to the updates' scatter axes, in order
        const shape = range(r).map(() => 1);
        scatterAxes.forEach((a, j) => { shape[a] = Bs[j]; });
        start = core.reshape(start, shape);
        const win = ax >= 0 ? U[ax] : 1;
        if (p.mode === 'FILL_OR_DROP' || p.mode === 'CLIP')
        {
          const ok = np.logicalAnd(np.greaterEqual(start.ref, 0), np.lessEqual(start.ref, O[d] - win));
          valid = valid ? np.logicalAnd(valid, ok) : ok;
        }
        start = np.clip(start, 0, O[d] - win);
        ix = np.add(start, ix);
      }
      idx.push(np.broadcastTo(ix, U));
    }
    indices.dispose?.();
    let upd = updates;
    if (valid)
      upd = np.where(np.broadcastTo(valid.ref, U), upd, np.zeros(U, { dtype: upd.dtype }));
    const unique = Boolean(p.unique_indices);
    if (op === 'add')
    {
      const s = core.scatter(upd, idx, { op: 'add', shape: O, axis: range(n), outDim: 0, uniqueIndices: unique });
      valid?.dispose?.();
      return np.add(operand, s);
    }
    const s = core.scatter(upd, idx.map((a) => a.ref), { op: 'update', shape: O, axis: range(n), outDim: 0, uniqueIndices: unique });
    let ones = np.ones(U, { dtype: 'float32' });
    if (valid)
      ones = np.where(np.broadcastTo(valid, U), ones, np.zeros(U, { dtype: 'float32' }));
    const mask = core.scatter(ones, idx, { op: 'update', shape: O, axis: range(n), outDim: 0, uniqueIndices: unique });
    return np.where(np.greater(mask, 0), s, operand);
  }

  function pad(x, v, cfg)
  {
    // interior (dilation) first, by interleaving zeros along each axis
    cfg.forEach(([, , interior], ax) =>
    {
      if (!interior)
        return;
      const s = x.shape, n = s[ax];
      const z = np.zeros([...s.slice(0, ax + 1), interior, ...s.slice(ax + 1)], { dtype: x.dtype });
      const xe = core.reshape(x, [...s.slice(0, ax + 1), 1, ...s.slice(ax + 1)]);
      const cat = np.concatenate([xe, z], ax + 1);
      const flat = core.reshape(cat, [...s.slice(0, ax), n * (interior + 1), ...s.slice(ax + 1)]);
      x = core.shrink(flat, flat.shape.map((d, i) => (i === ax ? [0, n * (interior + 1) - interior] : [0, d])));
    });
    // negative edges are crops
    if (cfg.some(([lo, hi]) => lo < 0 || hi < 0))
      x = core.shrink(x, x.shape.map((d, i) => [Math.max(0, -cfg[i][0]), d - Math.max(0, -cfg[i][1])]));
    const width = cfg.map(([lo, hi]) => [Math.max(0, lo), Math.max(0, hi)]);
    if (width.every(([lo, hi]) => !lo && !hi))
    {
      v.dispose?.();
      return x;
    }
    // pad with zero, then lift the border to v:  pad(x - v, 0) + v
    const vs = core.reshape(v, []);
    return np.add(core.pad(np.subtract(x, vs.ref), width), vs);
  }

  function slice(x, start, limit, strides)
  {
    x = core.shrink(x, start.map((s, i) => [s, limit[i]]));
    if (!strides || strides.every((s) => s === 1))
      return x;
    strides.forEach((st, ax) =>
    {
      if (st === 1)
        return;
      const s = x.shape, n = s[ax], m = Math.ceil(n / st), padded = m * st;
      if (padded !== n)
        x = core.pad(x, s.map((_, i) => (i === ax ? [0, padded - n] : [0, 0])));
      x = core.reshape(x, [...s.slice(0, ax), m, st, ...s.slice(ax + 1)]);
      x = core.shrink(x, x.shape.map((d, i) => (i === ax + 1 ? [0, 1] : [0, d])));
      x = core.reshape(x, [...s.slice(0, ax), m, ...s.slice(ax + 1)]);
    });
    return x;
  }

  function broadcastInDim(x, shape, dims)
  {
    const inter = range(shape.length).map(() => 1);
    dims.forEach((d, i) => { inter[d] = x.shape[i]; });
    return np.broadcastTo(core.reshape(x, inter), shape);
  }

  function intPow(x, y)
  {
    if (y === 0)
      return np.onesLike(x);
    const neg = y < 0;
    y = Math.abs(y);
    let acc = null, base = x;
    while (y > 0)
    {
      if (y & 1)
        acc = acc ? np.multiply(acc, base.ref) : base.ref;
      y >>= 1;
      if (y)
        base = np.multiply(base.ref, base);
    }
    base.dispose?.();
    return neg ? np.reciprocal(acc) : acc;
  }

  function conv(lhs, rhs, p)
  {
    if (p.batch_group_count !== 1)
      throw new Error('conv: batch_group_count != 1');
    const dn = p.dimension_numbers;
    const ident = (a) => a.every((v, i) => v === i);
    if (!ident(dn.lhs_spec))
      lhs = core.transpose(lhs, dn.lhs_spec);
    if (!ident(dn.rhs_spec))
      rhs = core.transpose(rhs, dn.rhs_spec);
    let out = lax.convGeneralDilated(lhs, rhs, p.window_strides, p.padding,
      { lhsDilation: p.lhs_dilation, rhsDilation: p.rhs_dilation, featureGroupCount: p.feature_group_count });
    if (!ident(dn.out_spec))
    {
      const inv = new Array(dn.out_spec.length);
      dn.out_spec.forEach((d, i) => { inv[d] = i; });
      out = core.transpose(out, inv);
    }
    return out;
  }

  const logical = (fb, fi) => ([x, y]) => [isBool(x) ? fb(x, y) : fi(x, y)];

  return {
    add: bin(np.add), add_any: bin(np.add), sub: bin(np.subtract), mul: bin(np.multiply),
    div: ([x, y]) => [isFloat(x) ? np.divide(x, y) : core.cast(np.trunc(np.divide(core.cast(x, 'float32'), core.cast(y, 'float32'))), x.dtype)],
    rem: bin(np.fmod), neg: un(np.negative), max: bin(np.maximum), min: bin(np.minimum),
    abs: un(np.abs), sign: un(np.sign), floor: un(np.floor), ceil: un(np.ceil), round: un(np.round),
    exp: un(np.exp), log: un(np.log), log1p: un(np.log1p), expm1: un(np.expm1), exp2: un(np.exp2),
    sin: un(np.sin), cos: un(np.cos), tan: un(np.tan), tanh: un(np.tanh), atan2: bin(np.arctan2),
    sqrt: un(np.sqrt), rsqrt: un((x) => np.reciprocal(np.sqrt(x))), cbrt: un(np.cbrt),
    logistic: un(jax.nn.sigmoid), erf: un(lax.erf), erfc: un(lax.erfc), square: un((x) => np.multiply(x.ref, x)),
    integer_pow: ([x], p) => [intPow(x, p.y)], pow: bin(np.power), is_finite: un(np.isfinite),
    eq: bin(np.equal), ne: bin(np.notEqual), lt: bin(np.less), le: bin(np.lessEqual),
    gt: bin(np.greater), ge: bin(np.greaterEqual),
    and: logical(np.logicalAnd, np.bitwiseAnd), or: logical(np.logicalOr, np.bitwiseOr),
    xor: logical(np.logicalXor, np.bitwiseXor), not: un((x) => (isBool(x) ? np.logicalNot(x) : np.invert(x))),
    select_n: ([pred, ...cases]) =>
    {
      if (cases.length === 1)
        return [cases[0]];
      if (cases.length === 2)
        return [np.where(isBool(pred) ? pred : np.notEqual(pred, 0), cases[1], cases[0])];
      let out = cases[cases.length - 1];
      for (let i = cases.length - 2; i >= 0; i--)
        out = np.where(np.equal(pred.ref, i), cases[i], out);
      pred.dispose?.();
      return [out];
    },
    convert_element_type: ([x], p) => [x.dtype === p.new_dtype ? x : core.cast(x, p.new_dtype)],
    bitcast_convert_type: ([x], p) => [core.bitcast(x, p.new_dtype)],
    stop_gradient: un((x) => x), copy: un((x) => x), copy_p: un((x) => x), optimization_barrier: (xs) => xs,
    broadcast_in_dim: ([x], p) => [broadcastInDim(x, p.shape, p.broadcast_dimensions)],
    reshape: ([x], p) => [core.reshape(x, p.new_sizes)],
    squeeze: ([x], p, outs) => [core.reshape(x, outs[0].shape)],
    expand_dims: ([x], p, outs) => [core.reshape(x, outs[0].shape)],
    transpose: ([x], p) => [core.transpose(x, p.permutation)],
    rev: ([x], p) => [core.flip(x, p.dimensions)],
    pad: ([x, v], p) => [pad(x, v, p.padding_config)],
    slice: ([x], p) => [slice(x, p.start_indices, p.limit_indices, p.strides)],
    concatenate: (xs, p) => [np.concatenate(xs, p.dimension)],
    split: ([x], p) => core.split(x, p.axis, p.sizes),
    reduce_sum: ([x], p) => [core.reduce(x, 'Add', p.axes)],
    reduce_max: ([x], p) => [core.reduce(x, 'Max', p.axes)],
    reduce_min: ([x], p) => [core.reduce(x, 'Min', p.axes)],
    reduce_prod: ([x], p) => [core.reduce(x, 'Mul', p.axes)],
    reduce_and: ([x], p) => [core.cast(core.reduce(core.cast(x, 'int32'), 'Min', p.axes), 'bool')],
    reduce_or: ([x], p) => [core.cast(core.reduce(core.cast(x, 'int32'), 'Max', p.axes), 'bool')],
    argmax: ([x], p) => [core.cast(np.argmax(x, p.axes[0]), p.index_dtype)],
    argmin: ([x], p) => [core.cast(np.argmin(x, p.axes[0]), p.index_dtype)],
    dot_general: ([x, y], p) =>
    {
      const [[lc, rc], [lb, rb]] = p.dimension_numbers;
      return [lax.dot(x, y, { lhsContractingDims: lc, rhsContractingDims: rc, lhsBatchDims: lb, rhsBatchDims: rb })];
    },
    conv_general_dilated: ([x, y], p) => [conv(x, y, p)],
    iota: (_, p) => [core.cast(np.broadcastTo(iotaAlong(p.shape[p.dimension], p.dimension, p.shape.length), p.shape), p.dtype)],
    gather: ([x, i], p) => [gatherXla(x, i, p)],
    scatter: ([x, i, u], p) => [scatterXla(x, i, u, p, 'update')],
    'scatter-add': ([x, i, u], p) => [scatterXla(x, i, u, p, 'add')],
    dynamic_slice: ([x, ...starts], p) =>
    {
      const n = x.shape.length;
      const idx = range(n).map((d) => np.add(np.clip(core.cast(starts[d], 'int32'), 0, x.shape[d] - p.slice_sizes[d]),
        iotaAlong(p.slice_sizes[d], d, n)));
      return [core.gather(x, idx.map((a) => np.broadcastTo(a, p.slice_sizes)), range(n), 0)];
    },
    dynamic_update_slice: ([x, u, ...starts]) =>
    {
      const n = x.shape.length;
      const idx = range(n).map((d) => np.broadcastTo(np.add(np.clip(core.cast(starts[d], 'int32'), 0, x.shape[d] - u.shape[d]),
        iotaAlong(u.shape[d], d, n)), u.shape));
      const s = core.scatter(u, idx.map((a) => a.ref), { op: 'update', shape: x.shape, axis: range(n), outDim: 0, uniqueIndices: true });
      const m = core.scatter(np.ones(u.shape, { dtype: 'float32' }), idx, { op: 'update', shape: x.shape, axis: range(n), outDim: 0, uniqueIndices: true });
      return [np.where(np.greater(m, 0), s, x)];
    },
  };
}

/** Use counts so each variable is moved on its last read and .ref'd before. */
function useCounts(body)
{
  const counts = new Map();
  const bump = (a) => { if (typeof a === 'string') counts.set(a, (counts.get(a) || 0) + 1); };
  for (const e of body.eqns)
    e.in.forEach(bump);
  body.outvars.forEach(bump);
  return counts;
}

function makeInterpreter(jax)
{
  const RULES = makeRules(jax);
  const np = jax.numpy;

  const NONFINITE = { nan: NaN, inf: Infinity, '-inf': -Infinity };
  const finite = (v) => (Array.isArray(v) ? v.map(finite) : (typeof v === 'string' ? NONFINITE[v] : v));

  function literal(a)
  {
    return np.array(finite(a.lit), { dtype: a.dtype }).reshape(a.shape);
  }

  function run(body, inputs, consts)
  {
    const env = new Map();
    const left = useCounts(body);
    const read = (a) =>
    {
      if (typeof a !== 'string')
        return literal(a);
      const v = env.get(a);
      if (v === undefined)
        throw new Error(`unbound ${a}`);
      const n = left.get(a) - 1;
      left.set(a, n);
      if (n > 0)
        return v.ref;
      env.delete(a);
      return v;
    };
    body.invars.forEach((v, i) => env.set(v.id, inputs[i]));
    body.consts.forEach((c, i) => env.set(c.id, consts[i]));
    for (const v of [...body.invars, ...body.consts])
      if (!left.get(v.id))
      {
        env.get(v.id).dispose?.();
        env.delete(v.id);
      }
    for (const e of body.eqns)
    {
      const rule = RULES[e.prim];
      if (!rule)
        throw new Error(`no rule for primitive ${e.prim}`);
      const ins = e.in.map(read);
      const outs = rule(ins, e.params, e.out);
      if (outs.length !== e.out.length)
        throw new Error(`${e.prim}: ${outs.length} outputs, expected ${e.out.length}`);
      e.out.forEach((o, i) =>
      {
        if (left.get(o.id))
          env.set(o.id, outs[i]);
        else
          outs[i].dispose?.();
      });
    }
    return body.outvars.map(read);
  }
  return { run, RULES };
}

/**
 * Builds fn(...runtimeInputs) -> outputs for an IR kernel: weights and constants loaded once from the
 * blob onto the default device, jitted unless opts.jit === false.
 */
function compile(jax, ir, blob, opts = {})
{
  const { run } = makeInterpreter(jax);
  const weights = ir.weights.map((w) => blobArray(jax, blob, w));
  const consts = ir.consts.map((c) => blobArray(jax, blob, c));
  const inner = (ws, cs, xs) => run(ir, [...ws, ...xs], cs);
  const jitted = opts.jit === false ? inner : jax.jit(inner);
  return {
    weights, consts,
    call: (...xs) => jitted(weights.map((w) => w.ref), consts.map((c) => c.ref), xs),
    nRuntime: ir.invars.length - ir.n_weights,
  };
}

module.exports = { loadIR, compile, makeInterpreter, blobArray };
