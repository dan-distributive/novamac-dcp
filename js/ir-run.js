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

const ENV = (typeof process !== 'undefined' && process.env) || {};


const TYPED = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array, bool: Uint8Array, float16: Uint16Array };

function blobArray(jax, blob, rec)
{
  const T = TYPED[rec.dtype];
  if (!T)
    throw new Error(`blob dtype ${rec.dtype} not supported`);
  const view = new T(blob, rec.offset, rec.nbytes / T.BYTES_PER_ELEMENT);
  const data = rec.dtype === 'bool' ? Array.from(view, (v) => v !== 0) : view.slice();
  return jax.core.reshape(jax.numpy.array(data, { dtype: rec.dtype }), rec.shape);
}

/** A blob constant, loaded onto the device once per (blob, offset, dtype, shape) and shared: packed
 *  kernels (tools/pack.py) point every copy of a weight at one offset. Callers get .ref, never the
 *  cached array itself. */
const sharedConsts = new WeakMap();
function sharedConst(jax, blobs, rec)
{
  // a pack gives { shared, obj }: "obj" constants are the object's data (tools/pack.py)
  const blob = blobs instanceof ArrayBuffer ? blobs : (rec.obj ? blobs.obj : blobs.shared);
  if (!sharedConsts.has(blob))
    sharedConsts.set(blob, new Map());
  const m = sharedConsts.get(blob);
  const key = `${rec.offset}:${rec.dtype}:${rec.shape.join('x')}`;
  if (!m.has(key))
    m.set(key, blobArray(jax, blob, rec));
  return m.get(key).ref;
}

const range = (n) => Array.from({ length: n }, (_, i) => i);
const prod = (a) => a.reduce((x, y) => x * y, 1);

const BARRIER = ENV.ROUTINE_BARRIER === '1';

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
    return core.reshape(np.arange(n, undefined, undefined, { dtype: 'int32' }), shape);
  }

  /** Component k of the last axis of an index array, as sum(indices * onehot_k): exact for integers, and it
   *  avoids slicing the index vector, which jax-js 0.1.28's jit miscomputes in some programs
   *  (notes/JAXJS-BUGS.md, bug 2). Returns shape indices.shape[:-1]. */
  function indexComponent(indices, k)
  {
    const K = indices.shape[indices.shape.length - 1];
    if (ENV.INDEX_VIA_SLICE === '1')
      return core.reshape(core.shrink(indices, indices.shape.map((d, i) => (i === indices.shape.length - 1 ? [k, k + 1] : [0, d]))), indices.shape.slice(0, -1));
    const oh = np.array(Array.from({ length: K }, (_, i) => (i === k ? 1 : 0)), { dtype: indices.dtype === 'uint32' ? 'uint32' : 'int32' });
    return core.reduce(np.multiply(indices, oh), 'Add', [indices.shape.length - 1]);
  }

  /** Scatter updates as an elementwise result, never a view: jax-js 0.1.28's eager scatter reads an
   *  offset-0 slice view from the wrong offset (JAXJS-BUGS.md, bug 3). Fused away under jit. */
  function fresh(u)
  {
    return u.dtype === 'bool' ? np.logicalAnd(u, true) : np.add(u, 0);
  }

  /** XLA gather, as one fully indexed jax-js gather over every operand dimension. */
  function gatherXla(operand, indices, p)
  {
    const dn = p.dimension_numbers, S = p.slice_sizes, O = operand.shape, n = O.length;
    const Bs = indices.shape.slice(0, -1), b = Bs.length, rank = b + n;
    const obd = dn.operand_batching_dims, sbd = dn.start_indices_batching_dims;
    const full = [...Bs, ...S];
    const idx = [];
    let valid = null;
    for (let d = 0; d < n; d++)
    {
      const jb = obd.indexOf(d);
      if (jb >= 0)
      {
        // operand batch dim: walks with the matching batch dim of the indices
        idx.push(np.broadcastTo(iotaAlong(Bs[sbd[jb]], sbd[jb], rank), full));
        continue;
      }
      let ix = iotaAlong(S[d], b + d, rank);
      const k = dn.start_index_map.indexOf(d);
      if (k >= 0)
      {
        let start = core.reshape(indexComponent(indices.ref, k), [...Bs, ...range(n).map(() => 1)]);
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
    // ROUTINE_BARRIER: feed routines a fresh elementwise result, never a view (jax-js view bugs, see notes)
    let g = core.gather(BARRIER ? np.multiply(operand, 1) : operand, idx, range(n), 0);
    if (BARRIER)
      g = np.multiply(g, 1);
    if (valid)
      g = np.where(np.broadcastTo(valid, full), g, np.zeros(full, { dtype: g.dtype }));
    // drop collapsed dims, then put slice dims at offset_dims and batch dims elsewhere
    const kept = range(n).filter((d) => !dn.collapsed_slice_dims.includes(d) && !obd.includes(d));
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
    const obd = dn.operand_batching_dims, sbd = dn.scatter_indices_batching_dims;
    const scatterAxes = range(r).filter((i) => !dn.update_window_dims.includes(i));
    const Bs = indices.shape.slice(0, -1);
    const windowOf = []; // operand dim -> updates axis, or -1 when inserted
    let w = 0;
    for (let d = 0; d < n; d++)
      windowOf.push(dn.inserted_window_dims.includes(d) || obd.includes(d) ? -1 : dn.update_window_dims[w++]);
    const idx = [];
    let valid = null;
    for (let d = 0; d < n; d++)
    {
      const jb = obd.indexOf(d);
      if (jb >= 0)
      {
        // operand batch dim: walks with the updates' scatter axis of the matching index batch dim
        const ax = scatterAxes[sbd[jb]];
        idx.push(np.broadcastTo(iotaAlong(U[ax], ax, r), U));
        continue;
      }
      const ax = windowOf[d];
      let ix = ax >= 0 ? iotaAlong(U[ax], ax, r) : np.zeros(range(r).map(() => 1), { dtype: 'int32' });
      const k = dn.scatter_dims_to_operand_dims.indexOf(d);
      if (k >= 0)
      {
        let start = indexComponent(indices.ref, k);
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
    let upd = fresh(updates);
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

  /** core.pad with zeros, masked by an explicit iota range test. Under jit, jax-js 0.1.28 drops the pad's
   *  validity mask when x is a broadcast constant, so the constant leaks into the padding
   *  (JAXJS-BUGS.md, bug 2; repro-lpl.js). The mask is a no-op when that bug is absent. */
  function padZero(x, width)
  {
    const padded = core.pad(x, width);
    const rank = width.length, out = padded.shape;
    let mask = null;
    width.forEach(([lo, hi], ax) =>
    {
      if (!lo && !hi)
        return;
      const io = iotaAlong(out[ax], ax, rank);
      const ok = np.logicalAnd(np.greaterEqual(io.ref, lo), np.less(io, out[ax] - hi));
      mask = mask ? np.logicalAnd(mask, ok) : ok;
    });
    if (!mask)
      return padded;
    return np.where(np.broadcastTo(mask, out), padded, np.zeros(out, { dtype: padded.dtype }));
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
    return np.add(padZero(np.subtract(x, vs.ref), width), vs);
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
        x = padZero(x, s.map((_, i) => (i === ax ? [0, padded - n] : [0, 0])));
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
    integer_pow: ([x], p) => [intPow(x, p.y)], pow: bin(np.power),
    // float32 is_finite from the bits (exponent not all ones): WebKit compiles WGSL with fast math, which may fold
    // isinf/isnan-style checks to constants, so novamac's `bound = inf` no-op fold turned every coordinate to NaN
    // on Safari. Same boolean everywhere else. Off: globalThis.__novamacFiniteBits = false
    is_finite: ([x]) => [x.dtype === 'float32' && globalThis.__novamacFiniteBits !== false
      ? np.notEqual(np.bitwiseAnd(core.bitcast(x, 'int32'), 0x7f800000), 0x7f800000) : np.isfinite(x)],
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
    stop_gradient: un((x) => x), copy: un((x) => x), copy_p: un((x) => x),
    // XLA keeps the expression on either side of an optimization_barrier apart; on WebGPU the fused kernel's
    // relaxed math would fold TwoSum's (a + b) - a (novamac.ddsum), so float32 values go through an integer xor
    // with a zeros buffer, which no shader compiler can see through (notes/PARITY.md, "FFT"). Identity elsewhere.
    optimization_barrier: (xs) => xs.map((x) =>
    {
      const dev = typeof x.device === 'string' ? x.device : jax.defaultDevice();
      if (dev !== 'webgpu' || x.dtype !== 'float32' || globalThis.__novamacBarrier === false)
        return x;
      const n = x.shape.length ? x.shape[x.shape.length - 1] : 1;
      const z = np.zeros(x.shape.length ? [n] : [], { dtype: 'int32' });
      return core.bitcast(np.bitwiseXor(core.bitcast(x, 'int32'), z), 'float32');
    }),
    broadcast_in_dim: ([x], p) => [broadcastInDim(x, p.shape, p.broadcast_dimensions)],
    reshape: ([x], p) => [core.reshape(x, p.new_sizes)],
    squeeze: ([x], p, outs) => [core.reshape(x, outs[0].shape)],
    expand_dims: ([x], p, outs) => [core.reshape(x, outs[0].shape)],
    transpose: ([x], p) => [core.transpose(x, p.permutation)],
    rev: ([x], p) => [core.flip(x, p.dimensions)],
    pad: ([x, v], p) => [pad(x, v, p.padding_config)],
    slice: ([x], p) => [slice(x, p.start_indices, p.limit_indices, p.strides)],
    // pad-and-add with explicit masks (padZero) instead of np.concatenate, which pads internally and so
    // hits JAXJS-BUGS.md bug 2 when a part is a constant
    concatenate: (xs, p) =>
    {
      if (xs.length === 1)
        return [xs[0]];
      const ax = p.dimension, total = xs.reduce((a, x) => a + x.shape[ax], 0);
      const isB = xs[0].dtype === 'bool';
      let at = 0, acc = null;
      for (const x of xs)
      {
        const w = x.shape.map((_, i) => (i === ax ? [at, total - at - x.shape[ax]] : [0, 0]));
        at += x.shape[ax];
        const part = padZero(isB ? core.cast(x, 'int32') : x, w);
        acc = acc ? np.add(acc, part) : part;
      }
      return [isB ? core.cast(acc, 'bool') : acc];
    },
    // per-part slices, not core.split: a routine (scatter) fed split(x)[0] after the other parts are
    // disposed reads another part's data in jax-js 0.1.28 (repro-view.js)
    split: ([x], p) =>
    {
      let at = 0;
      const outs = p.sizes.map((sz) =>
      {
        const part = core.shrink(x.ref, x.shape.map((d, i) => (i === p.axis ? [at, at + sz] : [0, d])));
        at += sz;
        return part;
      });
      x.dispose?.();
      return outs;
    },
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
      const s = core.scatter(fresh(u), idx.map((a) => a.ref), { op: 'update', shape: x.shape, axis: range(n), outDim: 0, uniqueIndices: true });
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

/** A complex64 value: jax-js has no complex dtype, so the interpreter carries (re, im) float32 pairs. */
class Pair
{
  constructor(re, im) { this.re = re; this.im = im; }
  get ref() { return new Pair(this.re.ref, this.im.ref); }
  dispose() { this.re.dispose?.(); this.im.dispose?.(); }
  get shape() { return this.re.shape; }
  get dtype() { return 'complex64'; }
}

/** XLA's float32 erf_inv (Giles 2010), both branches evaluated and selected. */
function erfInv(jax, x)
{
  const np = jax.numpy;
  const w0 = np.negative(np.log(np.multiply(np.subtract(1, x.ref), np.add(1, x.ref))));
  const poly = (w, cs) =>
  {
    let acc = np.add(np.zerosLike(w.ref), cs[0]);
    for (const c of cs.slice(1))
      acc = np.add(np.multiply(acc, w.ref), c);
    return acc;
  };
  const small = np.subtract(w0.ref, 2.5);
  const pS = poly(small, [2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
    -0.00125372503, -0.00417768164, 0.246640727, 1.50140941]);
  small.dispose?.();
  const big = np.subtract(np.sqrt(w0.ref), 3);
  const pB = poly(big, [-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773,
    -0.0076224613, 0.00943887047, 1.00167406, 2.83297682]);
  big.dispose?.();
  const p = np.where(np.less(w0, 5), pS, pB);
  const r = np.multiply(p, x.ref);
  return np.where(np.equal(np.abs(x.ref), 1), np.multiply(x, Infinity), r);
}

/** Threefry-2x32 on uint32 arrays, the rounds of jax/_src/random/threefry2x32.py. */
function threefry2x32(jax, k1, k2, x1, x2)
{
  const np = jax.numpy;
  const u = (v) => np.array(v >>> 0, { dtype: 'uint32' });
  const rotl = (v, d) => np.bitwiseOr(np.leftShift(v.ref, u(d)), np.rightShift(v, u(32 - d)));
  const R = [[13, 15, 26, 6], [17, 29, 16, 24]];
  const ks = [k1, k2, np.bitwiseXor(np.bitwiseXor(k1.ref, k2.ref), u(0x1BD11BDA))];
  let a = np.add(x1, ks[0].ref), b = np.add(x2, ks[1].ref);
  const rounds = (rot) =>
  {
    for (const r of rot)
    {
      a = np.add(a, b.ref);
      b = np.bitwiseXor(a.ref, rotl(b, r));
    }
  };
  const inject = (i, j, c) =>
  {
    a = np.add(a, ks[i].ref);
    b = np.add(np.add(b, ks[j].ref), u(c));
  };
  rounds(R[0]); inject(1, 2, 1);
  rounds(R[1]); inject(2, 0, 2);
  rounds(R[0]); inject(0, 1, 3);
  rounds(R[1]); inject(1, 2, 4);
  rounds(R[0]); inject(2, 0, 5);
  ks.forEach((k) => k.dispose?.());
  return [a, b];
}

function makeInterpreter(jax, blob)
{
  const RULES = makeRules(jax);
  // ~1 ULP transcendentals (accurate-math.js) in place of jax-js's own: opt-in while being validated
  // sandboxes have no environment: the DCP work function sets globalThis.__novamacAccurateMath
  if (ENV.ACCURATE_MATH === '1' || globalThis.__novamacAccurateMath === true)
    require('./accurate-math').install(RULES, jax);
  const np = jax.numpy, core = jax.core, lax = jax.lax;

  const NONFINITE = { nan: NaN, inf: Infinity, '-inf': -Infinity };
  const finite = (v) => (Array.isArray(v) ? v.map(finite) : (typeof v === 'string' ? NONFINITE[v] : v));
  const part = (v, k) => (Array.isArray(v) ? v.map((x) => part(x, k)) : (v && typeof v === 'object' ? finite(v[k]) : (k === 're' ? finite(v) : 0)));

  function literal(a)
  {
    if (a.dtype.startsWith('complex'))
      return new Pair(core.reshape(np.array(part(a.lit, 're'), { dtype: 'float32' }), a.shape),
        core.reshape(np.array(part(a.lit, 'im'), { dtype: 'float32' }), a.shape));
    return core.reshape(np.array(finite(a.lit), { dtype: a.dtype }), a.shape);
  }

  // accurate-math may rewrite a body the way XLA's compiler would (FMA contraction, division by constants);
  // the rewritten body is cached per body object, so segments and nested calls see the same equations
  const prepCache = new WeakMap();
  function prep(body)
  {
    if (!RULES.__prepBody)
      return body;
    if (!prepCache.has(body))
    {
      const out = RULES.__prepBody(body);
      prepCache.set(body, out);
      prepCache.set(out, out);
    }
    return prepCache.get(body);
  }

  const constCache = new WeakMap();
  function bodyConsts(body)
  {
    if (!constCache.has(body))
      constCache.set(body, body.consts.map((c) => sharedConst(jax, blob, c)));
    return constCache.get(body).map((c) => c.ref);
  }
  const sub = (p) => p.__jaxpr__;

  // rules that need the interpreter itself
  RULES.jit = (ins, p) => run(sub(p.jaxpr), ins, bodyConsts(sub(p.jaxpr)));
  RULES.pjit = RULES.jit;
  RULES.scan = (ins, p) =>
  {
    const body = sub(p.jaxpr);
    // jax <= 0.11: num_consts / num_carry; jax 0.12: ft_in = (consts, carry, xs) leaf counts
    const nc = p.num_consts ?? p.ft_in.__ft__[0], nk = p.num_carry ?? p.ft_in.__ft__[1];
    const cs = ins.slice(0, nc);
    let carry = ins.slice(nc, nc + nk);
    const xs = ins.slice(nc + nk);
    const ys = [];
    for (let i = 0; i < p.length; i++)
    {
      const t = p.reverse ? p.length - 1 - i : i;
      const xt = xs.map((x) => core.reshape(core.shrink(x.ref, x.shape.map((d, ax) => (ax === 0 ? [t, t + 1] : [0, d]))), x.shape.slice(1)));
      const out = run(body, [...cs.map((c) => c.ref), ...carry, ...xt], bodyConsts(body));
      carry = out.slice(0, nk);
      ys.push(out.slice(nk));
    }
    cs.forEach((c) => c.dispose?.());
    xs.forEach((x) => x.dispose?.());
    if (p.reverse)
      ys.reverse();
    const nY = body.outvars.length - nk;
    const stacked = [];
    for (let j = 0; j < nY; j++)
      stacked.push(np.stack(ys.map((y) => y[j]), 0));
    return [...carry, ...stacked];
  };
  RULES.cond = ([index, ...ops], p) =>
  {
    const branches = p.branches.map(sub);
    const outs = branches.map((b) => run(b, ops.map((o) => o.ref), bodyConsts(b)));
    ops.forEach((o) => o.dispose?.());
    if (outs.length === 1)
    {
      index.dispose?.();
      return outs[0];
    }
    const res = outs[0].map((_, j) => RULES.select_n([index.ref, ...outs.map((o) => o[j])], {})[0]);
    index.dispose?.();
    return res;
  };
  RULES.stack = (xs, p) => [np.stack(xs, p.axis)];
  RULES.unstack = ([x], p) =>
  {
    const ax = p.axis, n = x.shape[ax];
    const parts = RULES.split([x], { axis: ax, sizes: Array(n).fill(1) });
    return parts.map((y) => core.reshape(y, y.shape.filter((_, i) => i !== ax)));
  };
  RULES.lt_to = ([x, y]) => [np.less(x, y)];
  RULES.shift_right_logical = ([x, y]) => [np.rightShift(x, y)];
  RULES.shift_left = ([x, y]) => [np.leftShift(x, y)];
  RULES.erf_inv = ([x]) => [erfInv(jax, x)];
  RULES.threefry2x32 = ([k1, k2, x1, x2]) => threefry2x32(jax, k1, k2, x1, x2);
  RULES.iota_2x32_shape = (_, p) =>
  {
    const n = p.shape.reduce((a, b) => a * b, 1);
    if (n >= 2 ** 32)
      throw new Error('iota_2x32_shape: more than 2^32 elements');
    const lo = core.reshape(np.arange(n, undefined, undefined, { dtype: 'uint32' }), p.shape);
    return [np.zeros(p.shape, { dtype: 'uint32' }), lo];
  };
  RULES.lu = ([x]) => lax.linalg.lu(x);
  RULES.triangular_solve = ([a, b], p) => [lax.linalg.triangularSolve(a, b,
    { leftSide: p.left_side, lower: p.lower, transposeA: p.transpose_a, unitDiagonal: p.unit_diagonal })];
  RULES.cholesky = ([x]) => [lax.linalg.cholesky(x)];

  // complex64 values as Pair: structural ops act on each half, arithmetic is spelled out
  const STRUCT = new Set(['broadcast_in_dim', 'reshape', 'transpose', 'slice', 'squeeze', 'expand_dims', 'rev', 'copy', 'copy_p']);
  const re = (v) => (v instanceof Pair ? v.re : v);
  const im = (v) => (v instanceof Pair ? v.im : np.zerosLike(v.ref));
  function complexRule(prim, ins, p, outs)
  {
    if (STRUCT.has(prim))
      return [new Pair(RULES[prim]([ins[0].re], p, outs)[0], RULES[prim]([ins[0].im], p, outs)[0])];
    switch (prim)
    {
      case 'pad': {
        const [x, v] = ins;
        return [new Pair(RULES.pad([re(x), re(v.ref ?? v)], p)[0], RULES.pad([im(x), im(v)], p)[0])];
      }
      case 'dynamic_update_slice': {
        const [x, u, ...st] = ins;
        const r = RULES.dynamic_update_slice([re(x), re(u), ...st.map((s) => s.ref)], p)[0];
        return [new Pair(r, RULES.dynamic_update_slice([im(x), im(u), ...st], p)[0])];
      }
      case 'concatenate':
        return [new Pair(np.concatenate(ins.map((x) => re(x)), p.dimension), np.concatenate(ins.map((x) => im(x)), p.dimension))];
      case 'select_n': {
        const [pred, ...cs] = ins;
        return [new Pair(RULES.select_n([pred.ref, ...cs.map((c) => re(c))], p)[0], RULES.select_n([pred, ...cs.map((c) => im(c))], p)[0])];
      }
      case 'add': case 'add_any':
        return [new Pair(np.add(re(ins[0]), re(ins[1])), np.add(im(ins[0]), im(ins[1])))];
      case 'sub':
        return [new Pair(np.subtract(re(ins[0]), re(ins[1])), np.subtract(im(ins[0]), im(ins[1])))];
      case 'neg':
        return [new Pair(np.negative(ins[0].re), np.negative(ins[0].im))];
      case 'conj':
        return [new Pair(ins[0].re, np.negative(ins[0].im))];
      case 'real':
        ins[0].im.dispose?.();
        return [ins[0].re];
      case 'imag':
        ins[0].re.dispose?.();
        return [ins[0].im];
      case 'mul': {
        const [x, y] = ins;
        if (!(x instanceof Pair) || !(y instanceof Pair))
        {
          const [c, r] = x instanceof Pair ? [x, y] : [y, x];
          return [new Pair(np.multiply(c.re, r.ref), np.multiply(c.im, r))];
        }
        const fused = RULES.__cmul?.(x, y);        // accurate-math: XLA's FMA order, on wasm
        if (fused)
          return [new Pair(fused.re, fused.im)];
        return [new Pair(np.subtract(np.multiply(x.re.ref, y.re.ref), np.multiply(x.im.ref, y.im.ref)),
          np.add(np.multiply(x.re, y.im), np.multiply(x.im, y.re)))];
      }
      case 'div': {
        const [x, y] = ins;
        if (!(y instanceof Pair))
          return [new Pair(np.divide(re(x), y.ref), np.divide(im(x), y))];
        const den = np.add(np.multiply(y.re.ref, y.re.ref), np.multiply(y.im.ref, y.im.ref));
        const a = re(x), b = im(x);
        return [new Pair(np.divide(np.add(np.multiply(a.ref, y.re.ref), np.multiply(b.ref, y.im.ref)), den.ref),
          np.divide(np.subtract(np.multiply(b, y.re), np.multiply(a, y.im)), den))];
      }
      case 'convert_element_type':
        return [ins[0]];
      default:
        throw new Error(`complex64 value reaches ${prim}`);
    }
  }
  RULES.complex = ([x, y]) => [new Pair(x, y)];
  RULES.fft = ([x], p) =>
  {
    const n = p.fft_lengths.length, nd = (x instanceof Pair ? x.re : x).shape.length;
    const axes = Array.from({ length: n }, (_, i) => nd - n + i);
    const t = String(p.fft_type);
    if (t === '2' || t === 'RFFT')
    {
      const o = np.fft.rfftn(x, axes);
      return [new Pair(o.real, o.imag)];
    }
    if (t === '3' || t === 'IRFFT')
    {
      if (x.re.shape[nd - 1] !== p.fft_lengths[n - 1] / 2 + 1)
        throw new Error('irfft: odd last fft length not supported');
      return [np.fft.irfftn({ real: x.re, imag: x.im }, axes)];
    }
    const f = t === '0' || t === 'FFT' ? np.fft.fftn : np.fft.ifftn;
    const o = f({ real: x.re, imag: x.im }, axes);
    return [new Pair(o.real, o.imag)];
  };
  // with accurate math: rfft2 / irfft2 as XLA's DUCC computes them (ducc-fft.js; off: __novamacDucc = false)
  if (ENV.ACCURATE_MATH === '1' || globalThis.__novamacAccurateMath === true)
    require('./ducc-fft').install(RULES, jax);

  let onEqn = null;   // bisect hook: (eqn, outputs) after each top-level equation
  function run(body, inputs, consts, top = false)
  {
    body = prep(body);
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
      const ins = e.in.map(read);
      let outs;
      if (e.prim !== 'fft' && e.prim !== 'complex' && ins.some((x) => x instanceof Pair))
        outs = complexRule(e.prim, ins, e.params, e.out);
      else
      {
        const rule = RULES[e.prim];
        if (!rule)
          throw new Error(`no rule for primitive ${e.prim}`);
        outs = rule(ins, e.params, e.out);
      }
      if (outs.length !== e.out.length)
        throw new Error(`${e.prim}: ${outs.length} outputs, expected ${e.out.length}`);
      if (top && onEqn)
        onEqn(e, outs);
      // diagnostics, off by default: per equation, a device-side count of non-finite float32 outputs computed
      // from the bits (immune to fast-math folding); the caller reads the counts after the call
      const chk = globalThis.__novamacEqnCheck;
      if (Array.isArray(chk) && chk.length < 40000)
        outs.forEach((o, i) =>
        {
          if (o && !(o instanceof Pair) && o.dtype === 'float32')
            chk.push({ prim: e.prim, out: i, shape: o.shape, ins: e.in.map((a) => (typeof a === 'string' ? a : 'lit')),
              id: e.out[i] && e.out[i].id,
              bad: np.sum(np.equal(np.bitwiseAnd(core.bitcast(o.ref, 'int32'), 0x7f800000), 0x7f800000)) });
        });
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
  /**
   * Runs a top-level body as a sequence of separately jitted segments: maximal runs of equations become
   * one jitted function each, and every top-level scan becomes a host loop over its jitted body. The
   * program jax-js compiles is then one scan step instead of all of them unrolled (the chunk runner:
   * ~25k traced ops instead of ~195k). Same values as run(); slower per call by the host loop dispatch.
   */
  const segCache = new WeakMap();
  function segmentsOf(body)
  {
    body = prep(body);
    if (segCache.has(body))
      return segCache.get(body);
    const segs = [];
    let cur = null;
    for (const e of body.eqns)
    {
      if (e.prim === 'scan')
      {
        cur = null;
        segs.push({ scan: e, ins: e.in, outs: e.out.map((o) => o.id) });
      }
      else
      {
        if (!cur)
          segs.push(cur = { eqns: [] });
        cur.eqns.push(e);
      }
    }
    // each jit segment's inputs (vars read, not defined in it) and outputs (vars read after it)
    const usedAfter = (i) =>
    {
      const u = new Set();
      for (const sg of segs.slice(i + 1))
        for (const a of sg.scan ? sg.ins : sg.eqns.flatMap((e) => e.in))
          if (typeof a === 'string')
            u.add(a);
      body.outvars.forEach((a) => typeof a === 'string' && u.add(a));
      return u;
    };
    segs.forEach((sg, i) =>
    {
      if (sg.scan)
        return;
      const defined = new Set(sg.eqns.flatMap((e) => e.out.map((o) => o.id)));
      const ins = [];
      for (const e of sg.eqns)
        for (const a of e.in)
          if (typeof a === 'string' && !defined.has(a) && !ins.includes(a))
            ins.push(a);
      const after = usedAfter(i);
      const outs = [...defined].filter((id) => after.has(id));
      sg.ins = ins;
      sg.outs = outs;
      const sub = { invars: ins.map((id) => ({ id })), consts: [], eqns: sg.eqns, outvars: outs };
      // __novamacNoJit: each primitive as its own kernel (debugging a device that miscompiles fused kernels)
      sg.fn = globalThis.__novamacNoJit === true ? (...xs) => run(sub, xs, []) : jax.jit((...xs) => run(sub, xs, []));
    });
    segCache.set(body, segs);
    return segs;
  }

  const stepCache = new WeakMap();
  function hostScan(ins, p)
  {
    const body = sub(p.jaxpr);
    if (!stepCache.has(body))
      stepCache.set(body, jax.jit((cs, xs) => run(body, xs, cs)));
    const step = stepCache.get(body);
    const nc = p.num_consts ?? p.ft_in.__ft__[0], nk = p.num_carry ?? p.ft_in.__ft__[1];
    const cs = ins.slice(0, nc);
    let carry = ins.slice(nc, nc + nk);
    const xs = ins.slice(nc + nk);
    const ys = [];
    for (let i = 0; i < p.length; i++)
    {
      const t = p.reverse ? p.length - 1 - i : i;
      const xt = xs.map((x) => core.reshape(core.shrink(x.ref, x.shape.map((d, ax) => (ax === 0 ? [t, t + 1] : [0, d]))), x.shape.slice(1)));
      const out = step(bodyConsts(body), [...cs.map((c) => c.ref), ...carry, ...xt]);
      carry = out.slice(0, nk);
      ys.push(out.slice(nk));
    }
    cs.forEach((c) => c.dispose?.());
    xs.forEach((x) => x.dispose?.());
    if (p.reverse)
      ys.reverse();
    const nY = body.outvars.length - nk;
    const stacked = [];
    for (let j = 0; j < nY; j++)
      stacked.push(np.stack(ys.map((y) => y[j]), 0));
    return [...carry, ...stacked];
  }

  function runSegmented(body, inputs, consts)
  {
    const segs = segmentsOf(body);
    const env = new Map();
    const left = new Map();
    const bump = (a) => { if (typeof a === 'string') left.set(a, (left.get(a) || 0) + 1); };
    segs.forEach((sg) => sg.ins.forEach(bump));
    body.outvars.forEach(bump);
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
    for (const sg of segs)
    {
      const xs = sg.ins.map(read);
      const outs = sg.scan ? hostScan(xs, sg.scan.params) : sg.fn(...xs);
      // diagnostics, off by default: keep every segment's outputs for the caller to hash
      if (Array.isArray(globalThis.__novamacSegCapture))
        globalThis.__novamacSegCapture.push(outs.flatMap((o) => (o instanceof Pair ? [o.re.ref, o.im.ref] : [o.ref])));
      sg.outs.forEach((id, i) =>
      {
        if (left.get(id))
          env.set(id, outs[i]);
        else
          outs[i].dispose?.();
      });
    }
    return body.outvars.map(read);
  }

  /** Loads the constants of every nested body now. Loaded lazily inside a jit trace they would be that
   *  trace's tracers, and the shared cache would hand them to the next kernel traced (a pack shares one
   *  blob across kernels): "Different traces at same level". */
  function preload(body)
  {
    for (const e of body.eqns)
      for (const v of Object.values(e.params))
        for (const x of Array.isArray(v) ? v : [v])
          if (x && typeof x === 'object' && x.__jaxpr__)
          {
            bodyConsts(x.__jaxpr__).forEach((c) => c.dispose?.());
            preload(x.__jaxpr__);
          }
  }

  return { run, runSegmented, RULES, bodyConsts, preload, setHook: (f) => { onEqn = f; } };
}

/**
 * Builds fn(...runtimeInputs) -> outputs for an IR kernel: weights and constants loaded once from the
 * blob onto the default device, jitted unless opts.jit === false.
 */
function compile(jax, ir, blob, opts = {})
{
  const { run, runSegmented, preload } = makeInterpreter(jax, blob);
  preload(ir);
  const weights = ir.weights.map((w) => blobArray(jax, blob, w));
  const consts = ir.consts.map((c) => sharedConst(jax, blob, c));
  const segment = opts.segment ?? ENV.IR_SEGMENT === '1';
  const inner = (ws, cs, xs) => (segment ? runSegmented : run)(ir, [...ws, ...xs], cs);
  const jitted = opts.jit === false || segment || globalThis.__novamacNoJit === true ? inner : jax.jit(inner);
  return {
    weights, consts,
    call: (...xs) => jitted(weights.map((w) => w.ref), consts.map((c) => c.ref), xs),
    nRuntime: ir.invars.length - ir.n_weights,
  };
}

module.exports = { compile, makeInterpreter, blobArray, sharedConst, Pair };
