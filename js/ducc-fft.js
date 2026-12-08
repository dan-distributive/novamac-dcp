/**
 * @file    ducc-fft.js
 *          XLA CPU's float32 FFT, rebuilt from jax-js ops so the port matches it bit for bit. jaxlib runs
 *          FFTs through DUCC0 (pinned at aa46a4c2); this file follows that code pass by pass: the same
 *          factorizations, radix passes, operation order and twiddles (UnityRoots, computed in double and
 *          rounded to float). Each pass is vectorized over its loop indices and over the transform lines.
 *          DUCC runs lines in SIMD groups of VLEN without FMA contraction; lines left over at the end of a
 *          thread's share take the scalar path, which clang compiles with a*b+c contracted to an FMA, so
 *          those lines are computed with fma (float64-emulated, exact on wasm; mul+add on WebGPU).
 *          Covers rfft2 / irfft2 (fft_type 2 and 3 over the last two axes) for lengths whose factors are
 *          2, 3, 4, 5, 8 or an odd prime below 110 handled with ido 1 (novamac: 24, 40, 136).
 *          Verified against jax 0.12.1 on Apple silicon, 8 cores: notes/PARITY.md, "FFT".
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';

/** twiddles as DUCC's UnityRoots<float>: octant-symmetric double cos/sin, two tables, product in double */
function unityRoots(n)
{
  const ang = 0.25 * Math.PI / n;
  const calc = (x) =>
  {
    x <<= 3;
    const c = (t) => Math.cos(t * ang), s = (t) => Math.sin(t * ang);
    if (x < 4 * n)
    {
      if (x < 2 * n)
        return x < n ? [c(x), s(x)] : [s(2 * n - x), c(2 * n - x)];
      x -= 2 * n;
      return x < n ? [-s(x), c(x)] : [-c(2 * n - x), s(2 * n - x)];
    }
    x = 8 * n - x;
    if (x < 2 * n)
      return x < n ? [c(x), -s(x)] : [s(2 * n - x), -c(2 * n - x)];
    x -= 2 * n;
    return x < n ? [-s(x), -c(x)] : [-c(2 * n - x), -s(2 * n - x)];
  };
  const nval = (n + 2) >> 1;
  let shift = 1;
  while ((1 << shift) * (1 << shift) < nval)
    shift++;
  const mask = (1 << shift) - 1;
  const v1 = [[1, 0]], v2 = [[1, 0]];
  for (let i = 1; i <= mask; i++)
    v1.push(calc(i));
  for (let i = 1; i < Math.floor((nval + mask) / (mask + 1)); i++)
    v2.push(calc(i * (mask + 1)));
  return (idx) =>
  {
    let neg = false;
    if (2 * idx > n)
    {
      idx = n - idx;
      neg = true;
    }
    const a = v1[idx & mask], b = v2[idx >> shift];
    const re = Math.fround(a[0] * b[0] - a[1] * b[1]), im = Math.fround(a[0] * b[1] + a[1] * b[0]);
    return [re, neg ? -im : im];
  };
}

function rfactors(n)
{
  const fs = [];
  while (n % 4 === 0) { fs.push(4); n /= 4; }
  if (n % 2 === 0) { n /= 2; fs.push(2); [fs[0], fs[fs.length - 1]] = [fs[fs.length - 1], fs[0]]; }
  for (let d = 3; d * d <= n; d += 2)
    while (n % d === 0) { fs.push(d); n /= d; }
  if (n > 1) fs.push(n);
  return fs;
}
function cfactors(n)
{
  const fs = [];
  while (n % 8 === 0) { fs.push(8); n /= 8; }
  while (n % 4 === 0) { fs.push(4); n /= 4; }
  if (n % 2 === 0) { n /= 2; fs.push(2); [fs[0], fs[fs.length - 1]] = [fs[fs.length - 1], fs[0]]; }
  for (let d = 3; d * d <= n; d += 2)
    while (n % d === 0) { fs.push(d); n /= d; }
  if (n > 1) fs.push(n);
  return fs;
}

const F = Math.fround;
const HSQT2 = F(0.707106781186547524400844362104849), SQRT2 = F(1.414213562373095048801688724209698);
const TAUI = F(0.8660254037844386467637231707529362);
const T5 = [F(0.3090169943749474241022934171828191), F(0.9510565162951535721164393333793821),
  F(-0.8090169943749474241022934171828191), F(0.5877852522924731291687059546390728)];

/** Which of nlines lines DUCC sends down the scalar path: in each thread's share, the last (share % vlen),
 *  less a half-width SIMD group where that width exists (x86: 4 of 8; NEON has no 2-lane float group).
 *  thread_count: one thread below 32768 elements of the iterated input, else min(lines, nthreads). */
function scalarLines(nlines, size, vlen, nthreads, half = false)
{
  const nsh = (nthreads === 1 || size < 32768) ? 1 : Math.max(1, Math.min(nlines, nthreads));
  const sel = new Uint8Array(nlines);
  const base = Math.floor(nlines / nsh), extra = nlines % nsh;
  for (let t = 0; t < nsh; t++)
  {
    const lo = t * base + Math.min(t, extra), hi = lo + base + (t < extra ? 1 : 0), r = ((hi - lo) % vlen) % (half ? vlen / 2 : vlen);
    sel.fill(1, hi - r, hi);
  }
  return sel;
}

function makeDucc(jax, opts)
{
  const np = jax.numpy, core = jax.core;

  /** one transform's arithmetic context: every op takes its inputs by reference and the pool frees all */
  function Ctx(contract, wide)
  {
    const pool = [];
    const keep = (x) => { pool.push(x); return x; };
    const k = {};
    k.keep = keep;
    k.c = (v) => keep(np.array(F(v), { dtype: 'float32' }));
    k.tab = (vals, shape) => keep(np.array(Float32Array.from(vals), { dtype: 'float32' }).reshape(shape));
    k.idx = (vals) => keep(np.array(Int32Array.from(vals), { dtype: 'int32' }));
    // WebGPU: Metal contracts a*b + c into an FMA inside fused (jit) kernels. A literal 1 does not stop it
    // and jax-js moves a multiply by a ones buffer past constant factors, so the product's bits go through
    // an integer xor with a zeros buffer, which neither compiler can see through (notes/PARITY.md, "FFT").
    const zeros = new Map();
    const opaque = (p) =>
    {
      if (wide || !p.shape.length)
        return p;
      const n = p.shape[p.shape.length - 1];
      if (!zeros.has(n))
        zeros.set(n, keep(np.zeros([n], { dtype: 'int32' })));
      return keep(core.bitcast(np.bitwiseXor(core.bitcast(p.ref, 'int32'), zeros.get(n).ref), 'float32'));
    };
    // it also reassociates three-term sums (c + p1) + p2, so sums go through the same barrier
    k.mul = (a, b) => opaque(keep(np.multiply(a.ref, b.ref)));
    k.add = (a, b) => opaque(keep(np.add(a.ref, b.ref)));
    k.sub = (a, b) => opaque(keep(np.subtract(a.ref, b.ref)));
    k.neg = (a) => keep(np.negative(a.ref));
    k.cmul = (s, a) => k.mul(k.c(s), a);
    /** a*b + c as one C expression: contracted on the scalar path */
    k.fma = (a, b, c) =>
    {
      if (!contract)
        return k.add(k.mul(a, b), c);
      if (!wide)
      {
        // no float64 on WebGPU: Dekker's exact product and Knuth's exact sum, then one rounding of the
        // error terms (correctly rounded except near-ties of that last step); every op is behind the barrier
        const split = (x) => { const t = k.mul(k.c(4097), x), hi = k.sub(t, k.sub(t, x)); return [hi, k.sub(x, hi)]; };
        const full = (x) => (x.shape.length ? x : keep(np.broadcastTo(x.ref, c.shape)));   // constants: split on the device
        a = full(a); b = full(b);
        const p = k.mul(a, b), [ah, al] = split(a), [bh, bl] = split(b);
        const e = k.add(k.add(k.add(k.sub(k.mul(ah, bh), p), k.mul(ah, bl)), k.mul(al, bh)), k.mul(al, bl));
        const s = k.add(p, c), bb = k.sub(s, p), t = k.add(k.sub(p, k.sub(s, bb)), k.sub(c, bb));
        return k.add(s, k.add(t, e));
      }
      const f64 = (v) => core.cast(v.ref, 'float64');
      return keep(core.cast(np.add(np.multiply(f64(a), f64(b)), f64(c)), 'float32'));
    };
    k.take = (x, ids, axis) => keep(np.take(x.ref, k.idx(ids).ref, axis));
    k.reshape = (x, shape) => keep(np.reshape(x.ref, shape));
    k.transpose = (x, perm) => keep(np.transpose(x.ref, perm));
    k.cat = (xs, axis) => keep(np.concatenate(xs.map((x) => x.ref), axis));
    k.stack = (xs, axis) => keep(np.stack(xs.map((x) => x.ref), axis));
    k.dispose = () => { for (const x of pool) x.dispose?.(); pool.length = 0; };
    k.out = (x) => x;
    // complex values {r, i}
    k.cadd = (a, b) => ({ r: k.add(a.r, b.r), i: k.add(a.i, b.i) });
    k.csub = (a, b) => ({ r: k.sub(a.r, b.r), i: k.sub(a.i, b.i) });
    k.rot90 = (fwd, a) => (fwd ? { r: a.i, i: k.neg(a.r) } : { r: k.neg(a.i), i: a.r });
    k.rot45 = (fwd, a) => (fwd ? { r: k.cmul(HSQT2, k.add(a.r, a.i)), i: k.cmul(HSQT2, k.sub(a.i, a.r)) }
      : { r: k.cmul(HSQT2, k.sub(a.r, a.i)), i: k.cmul(HSQT2, k.add(a.i, a.r)) });
    k.rot135 = (fwd, a) => (fwd ? { r: k.cmul(HSQT2, k.sub(a.i, a.r)), i: k.cmul(HSQT2, k.sub(k.neg(a.r), a.i)) }
      : { r: k.cmul(HSQT2, k.sub(k.neg(a.r), a.i)), i: k.cmul(HSQT2, k.sub(a.r, a.i)) });
    /** special_mul: fwd multiplies by conj(w) */
    k.smul = (fwd, v, w) => (fwd
      ? { r: k.fma(v.r, w.r, k.mul(v.i, w.i)), i: k.fma(v.i, w.r, k.neg(k.mul(v.r, w.i))) }
      : { r: k.fma(v.r, w.r, k.neg(k.mul(v.i, w.i))), i: k.fma(v.r, w.i, k.mul(v.i, w.r)) });
    /** MULPM(a, b, c, d, e, f): a = c*e + d*f, b = c*f - d*e */
    k.mulpm = (c, d, e, f) => [k.fma(c, e, k.mul(d, f)), k.fma(c, f, k.neg(k.mul(d, e)))];
    return k;
  }

  /** x86: jaxlib builds DUCC with fp-contract=fast, so LLVM fuses an fmul into the fadd/fsub that is its only
   *  use, trying the left operand first, in every line (measured on the T4: notes/PARITY.md, "FFT on x86").
   *  The lazy context records each pass as a graph and applies that rule when the pass's outputs are read.
   *  Twiddle multiplies are SLP-vectorized: the products with the twiddle's real part are the fused ones. */
  function LazyCtx(wide)
  {
    const e = Ctx(true, wide);
    const node = (op, a, b, c) => ({ op, a, b, c, lazy: true });
    const leaf = (t) => node('leaf', t);
    const gen = (fn, ...args) => node('gen', fn, args);
    const k = { keep: e.keep, lazyMode: true };
    k.c = (v) => leaf(e.c(v));
    k.tab = (vals, shape) => leaf(e.tab(vals, shape));
    const L = (x) => (x && x.lazy ? x : leaf(x));
    k.add = (a, b) => node('add', L(a), L(b));
    k.sub = (a, b) => node('sub', L(a), L(b));
    k.mul = (a, b) => node('mul', L(a), L(b));
    k.neg = (a) => node('neg', L(a));
    k.cmul = (s, a) => k.mul(k.c(s), a);
    k.fma = (a, b, c) => k.add(k.mul(a, b), c);
    k.F = (a, b, c) => node('F', L(a), L(b), L(c));
    k.take = (x, ids, axis) => gen((t) => e.take(t, ids, axis), L(x));
    k.reshape = (x, shape) => gen((t) => e.reshape(t, shape), L(x));
    k.transpose = (x, perm) => gen((t) => e.transpose(t, perm), L(x));
    k.cat = (xs, axis) => gen((...ts) => e.cat(ts, axis), ...xs.map(L));
    k.stack = (xs, axis) => gen((...ts) => e.stack(ts, axis), ...xs.map(L));
    k.cadd = (a, b) => ({ r: k.add(a.r, b.r), i: k.add(a.i, b.i) });
    k.csub = (a, b) => ({ r: k.sub(a.r, b.r), i: k.sub(a.i, b.i) });
    k.rot90 = (fwd, a) => (fwd ? { r: a.i, i: k.neg(a.r) } : { r: k.neg(a.i), i: a.r });
    k.rot45 = (fwd, a) => (fwd ? { r: k.cmul(HSQT2, k.add(a.r, a.i)), i: k.cmul(HSQT2, k.sub(a.i, a.r)) }
      : { r: k.cmul(HSQT2, k.sub(a.r, a.i)), i: k.cmul(HSQT2, k.add(a.i, a.r)) });
    k.rot135 = (fwd, a) => (fwd ? { r: k.cmul(HSQT2, k.sub(a.i, a.r)), i: k.cmul(HSQT2, k.sub(k.neg(a.r), a.i)) }
      : { r: k.cmul(HSQT2, k.sub(k.neg(a.r), a.i)), i: k.cmul(HSQT2, k.sub(a.r, a.i)) });
    k.smul = (fwd, v, w) => (fwd
      ? { r: k.F(v.r, w.r, k.mul(v.i, w.i)), i: k.F(v.i, w.r, k.neg(k.mul(v.r, w.i))) }
      : { r: k.F(v.r, w.r, k.neg(k.mul(v.i, w.i))), i: k.F(v.i, w.r, k.mul(v.r, w.i)) });
    k.mulpm = (c, d, e2, f) => [k.fma(c, e2, k.mul(d, f)), k.sub(k.mul(c, f), k.mul(d, e2))];
    /** evaluate roots (sharing one use count) to tensors */
    k.eval = (roots) =>
    {
      const uses = new Map(), seen = new Set(), stack = [];
      const kids = (n) => (n.op === 'leaf' ? [] : n.op === 'gen' ? n.b : [n.a, n.b, n.c].filter(Boolean));
      for (const r of roots) { uses.set(r, (uses.get(r) || 0) + 1); stack.push(r); }
      while (stack.length)
      {
        const n = stack.pop();
        if (seen.has(n)) continue;
        seen.add(n);
        for (const c of kids(n)) { uses.set(c, (uses.get(c) || 0) + 1); stack.push(c); }
      }
      const memo = new Map();
      const fus = (n) => n.op === 'mul' && uses.get(n) === 1;
      const fma = (a, b, c) => e.fma(a, b, c);
      const ev = (n) =>
      {
        if (memo.has(n)) return memo.get(n);
        let r;
        const { op, a, b } = n;
        if (op === 'leaf') r = a;
        else if (op === 'gen') r = a(...b.map(ev));
        else if (op === 'mul') r = e.mul(ev(a), ev(b));
        else if (op === 'neg') r = e.neg(ev(a));
        else if (op === 'F') r = fma(ev(a), ev(b), ev(n.c));
        else if (op === 'add')
        {
          if (fus(a)) r = fma(ev(a.a), ev(a.b), ev(b));
          else if (fus(b)) r = fma(ev(b.a), ev(b.b), ev(a));
          else if (a.op === 'neg' && uses.get(a) === 1 && fus(a.a)) r = fma(e.neg(ev(a.a.a)), ev(a.a.b), ev(b));
          else if (b.op === 'neg' && uses.get(b) === 1 && fus(b.a)) r = fma(e.neg(ev(b.a.a)), ev(b.a.b), ev(a));
          else r = e.add(ev(a), ev(b));
        }
        else if (op === 'sub')
        {
          if (fus(a)) r = fma(ev(a.a), ev(a.b), e.neg(ev(b)));
          else if (fus(b)) r = fma(e.neg(ev(b.a)), ev(b.b), ev(a));
          else if (a.op === 'neg' && uses.get(a) === 1 && fus(a.a)) r = fma(e.neg(ev(a.a.a)), ev(a.a.b), e.neg(ev(b)));
          else r = e.sub(ev(a), ev(b));
        }
        memo.set(n, r);
        return r;
      };
      return roots.map(ev);
    };
    k.out = (x) => (x && x.lazy ? k.eval([x])[0] : x);
    k.dispose = e.dispose;
    return k;
  }

  const range = (a, b, s = 1) => { const o = []; for (let i = a; s > 0 ? i < b : i > b; i += s) o.push(i); return o; };
  const cmap = (B, fn) => ({ r: fn(B.r), i: fn(B.i) });

  // ---------- complex passes: CC [l1, ip, ido, L] -> CH [ip, l1, ido, L] ----------
  function cpass(k, ip, fwd, l1, ido, R, B)
  {
    const N = ip * l1 * ido;
    const v = cmap(B, (x) => k.reshape(x, [l1, ip, ido, -1]));
    const CC = (b) => cmap(v, (x) => k.reshape(k.take(x, [b], 1), [l1, ido, -1]));
    const W = (x) => ({ r: k.tab(range(1, ido).map((i) => R(N, (x + 1) * l1 * i)[0]), [1, ido - 1, 1]),
      i: k.tab(range(1, ido).map((i) => R(N, (x + 1) * l1 * i)[1]), [1, ido - 1, 1]) });
    // apply twiddle WA(x, i) to i > 0 only
    const tw = (a, x) =>
    {
      if (ido === 1)
        return a;
      const head = cmap(a, (t) => k.take(t, [0], 1)), tail = cmap(a, (t) => k.take(t, range(1, ido), 1));
      const m = k.smul(fwd, tail, W(x));
      return { r: k.cat([head.r, m.r], 1), i: k.cat([head.i, m.i], 1) };
    };
    const out = new Array(ip);
    if (ip === 3)
    {
      const tw1r = F(-0.5), tw1i = F((fwd ? -1 : 1) * TAUI);
      const t0 = CC(0), t1 = k.cadd(CC(1), CC(2)), t2 = k.csub(CC(1), CC(2));
      out[0] = k.cadd(t0, t1);
      const ca = k.cadd(t0, { r: k.mul(t1.r, k.c(tw1r)), i: k.mul(t1.i, k.c(tw1r)) });
      const cb = { r: k.mul(k.neg(t2.i), k.c(tw1i)), i: k.mul(t2.r, k.c(tw1i)) };
      out[1] = tw(k.cadd(ca, cb), 0);
      out[2] = tw(k.csub(ca, cb), 1);
    }
    else if (ip === 5)
    {
      const sg = fwd ? -1 : 1;
      const tw1r = T5[0], tw2r = T5[2], tw1i = F(sg * T5[1]), tw2i = F(sg * T5[3]);
      const t0 = CC(0), t1 = k.cadd(CC(1), CC(4)), t4 = k.csub(CC(1), CC(4));
      const t2 = k.cadd(CC(2), CC(3)), t3 = k.csub(CC(2), CC(3));
      out[0] = { r: k.add(k.add(t0.r, t1.r), t2.r), i: k.add(k.add(t0.i, t1.i), t2.i) };
      for (const [u1, u2, twar, twbr, twai, twbi, plus] of [[1, 4, tw1r, tw2r, tw1i, tw2i, true], [2, 3, tw2r, tw1r, tw2i, tw1i, false]])
      {
        const C = k.c;
        const ca = { r: k.fma(C(twbr), t2.r, k.fma(C(twar), t1.r, t0.r)), i: k.fma(C(twbr), t2.i, k.fma(C(twar), t1.i, t0.i)) };
        const pr = k.mul(C(twbi), t3.r), pi = k.mul(C(twbi), t3.i);
        const cb = { i: k.fma(C(twai), t4.r, plus ? pr : k.neg(pr)), r: k.neg(k.fma(C(twai), t4.i, plus ? pi : k.neg(pi))) };
        out[u1] = tw(k.cadd(ca, cb), u1 - 1);
        out[u2] = tw(k.csub(ca, cb), u2 - 1);
      }
    }
    else if (ip === 8)
    {
      let a1 = k.cadd(CC(1), CC(5)), a5 = k.csub(CC(1), CC(5));
      let a3 = k.cadd(CC(3), CC(7)), a7 = k.csub(CC(3), CC(7));
      [a1, a3] = [k.cadd(a1, a3), k.csub(a1, a3)];
      a3 = k.rot90(fwd, a3);
      a7 = k.rot90(fwd, a7);
      [a5, a7] = [k.cadd(a5, a7), k.csub(a5, a7)];
      a5 = k.rot45(fwd, a5);
      a7 = k.rot135(fwd, a7);
      let a0 = k.cadd(CC(0), CC(4)), a4 = k.csub(CC(0), CC(4));
      let a2 = k.cadd(CC(2), CC(6)), a6 = k.csub(CC(2), CC(6));
      [a0, a2] = [k.cadd(a0, a2), k.csub(a0, a2)];
      out[0] = k.cadd(a0, a1);
      out[4] = tw(k.csub(a0, a1), 3);
      out[2] = tw(k.cadd(a2, a3), 1);
      out[6] = tw(k.csub(a2, a3), 5);
      a6 = k.rot90(fwd, a6);
      [a4, a6] = [k.cadd(a4, a6), k.csub(a4, a6)];
      out[1] = tw(k.cadd(a4, a5), 0);
      out[5] = tw(k.csub(a4, a5), 4);
      out[3] = tw(k.cadd(a6, a7), 2);
      out[7] = tw(k.csub(a6, a7), 6);
    }
    else
      return cpassg(k, ip, fwd, l1, ido, R, CC);
    return { r: k.reshape(k.stack(out.map((o) => o.r), 0), [N, -1]), i: k.reshape(k.stack(out.map((o) => o.i), 0), [N, -1]) };
  }

  /** cfftpg, ido 1 */
  function cpassg(k, ip, fwd, l1, ido, R, CC)
  {
    if (ido !== 1 || ip >= 110 || ip < 5 || ip % 2 === 0)
      return null;
    const N = ip * l1 * ido, ipph = (ip + 1) >> 1, C = k.c;
    const cs = range(0, ip).map((i) => R(N, ido * l1 * i)).map((z) => (fwd ? [z[0], -z[1]] : z));
    const ch = new Array(ip);
    ch[0] = CC(0);
    for (let j = 1; j < ipph; j++)
    {
      ch[j] = k.cadd(CC(j), CC(ip - j));
      ch[ip - j] = k.csub(CC(j), CC(ip - j));
    }
    const cx = new Array(ip);
    let t = ch[0];
    for (let j = 1; j < ipph; j++)
      t = k.cadd(t, ch[j]);
    cx[0] = t;
    for (let l = 1; l < ipph; l++)
    {
      const lc = ip - l, wal = cs[l], wal2 = cs[2 * l];
      let A = { r: k.fma(C(wal2[0]), ch[2].r, k.fma(C(wal[0]), ch[1].r, ch[0].r)),
        i: k.fma(C(wal2[0]), ch[2].i, k.fma(C(wal[0]), ch[1].i, ch[0].i)) };
      let Bc = { r: k.fma(C(-wal[1]), ch[ip - 1].i, k.neg(k.mul(C(wal2[1]), ch[ip - 2].i))),
        i: k.fma(C(wal[1]), ch[ip - 1].r, k.mul(C(wal2[1]), ch[ip - 2].r)) };
      let iwal = 2 * l, j = 3, jc = ip - 3;
      for (; j < ipph - 1; j += 2, jc -= 2)
      {
        iwal += l; if (iwal > ip) iwal -= ip;
        const x1 = cs[iwal];
        iwal += l; if (iwal > ip) iwal -= ip;
        const x2 = cs[iwal];
        A = { r: k.add(A.r, k.fma(ch[j].r, C(x1[0]), k.mul(ch[j + 1].r, C(x2[0])))),
          i: k.add(A.i, k.fma(ch[j].i, C(x1[0]), k.mul(ch[j + 1].i, C(x2[0])))) };
        Bc = { r: k.sub(Bc.r, k.fma(ch[jc].i, C(x1[1]), k.mul(ch[jc - 1].i, C(x2[1])))),
          i: k.add(Bc.i, k.fma(ch[jc].r, C(x1[1]), k.mul(ch[jc - 1].r, C(x2[1])))) };
      }
      for (; j < ipph; j++, jc--)
      {
        iwal += l; if (iwal > ip) iwal -= ip;
        const x1 = cs[iwal];
        A = { r: k.fma(ch[j].r, C(x1[0]), A.r), i: k.fma(ch[j].i, C(x1[0]), A.i) };
        Bc = { r: k.fma(k.neg(ch[jc].i), C(x1[1]), Bc.r), i: k.fma(ch[jc].r, C(x1[1]), Bc.i) };
      }
      cx[l] = A;
      cx[lc] = Bc;
    }
    for (let j = 1; j < ipph; j++)
    {
      const a = cx[j], b = cx[ip - j];
      cx[j] = k.cadd(a, b);
      cx[ip - j] = k.csub(a, b);
    }
    // cc layout a + ido*(b + l1*c), c = slot
    return { r: k.reshape(k.stack(cx.map((o) => o.r), 0), [N, -1]), i: k.reshape(k.stack(cx.map((o) => o.i), 0), [N, -1]) };
  }

  // ---------- real passes ----------
  // fwd: CC(a,k,c) [ip, l1, ido, L] -> CH(a,b,k) [l1, ip, ido, L]; bwd: CC(a,b,k) [l1, ip, ido, L] -> CH(a,k,c) [ip, l1, ido, L]
  function rpass(k, ip, fwd, l1, ido, R, B)
  {
    const N = ip * l1 * ido, C = k.c;
    const v = k.reshape(B, fwd ? [ip, l1, ido, -1] : [l1, ip, ido, -1]);
    const slot = (s) => k.reshape(k.take(v, [s], fwd ? 0 : 1), [l1, ido, -1]);
    const S = range(0, ip).map(slot);
    const at = (x, ids) => k.take(x, ids, 1);
    const I = range(2, ido, 2);                       // inner i (even), pairs (i-1, i), mirror ic = ido - i
    const Im = I.map((i) => i - 1), Ic = I.map((i) => ido - i), Icm = I.map((i) => ido - i - 1);
    const WA = (x) => [k.tab(I.map((i) => R(N, (x + 1) * l1 * (i >> 1))[0]), [1, I.length, 1]),
      k.tab(I.map((i) => R(N, (x + 1) * l1 * (i >> 1))[1]), [1, I.length, 1])];
    // output slot assembly: list of [tensor [l1, n, L], positions]
    const outs = range(0, ip).map(() => []);
    const put = (b, x, pos) => outs[b].push([x, pos]);
    const assemble = () =>
    {
      const cols = outs.map((ps) =>
      {
        const pos = ps.flatMap((p) => p[1]);
        if (pos.length !== ido || new Set(pos).size !== ido)
          throw new Error(`ducc-fft: bad assembly ${ip}/${l1}/${ido}`);
        const inv = new Array(ido);
        pos.forEach((p, j) => { inv[p] = j; });
        const cat = ps.length === 1 ? ps[0][0] : k.cat(ps.map((p) => p[0]), 1);
        return pos.every((p, j) => p === j) ? cat : k.take(cat, inv, 1);
      });
      return k.reshape(k.stack(cols, fwd ? 1 : 0), [N, -1]);
    };
    const inner = I.length > 0;
    if (ip === 2)
    {
      if (fwd)
      {
        const [c0, c1] = S;
        put(0, k.add(at(c0, [0]), at(c1, [0])), [0]);
        put(1, k.sub(at(c0, [0]), at(c1, [0])), [ido - 1]);
        if (ido % 2 === 0 && ido > 1)
        {
          put(1, k.neg(at(c1, [ido - 1])), [0]);
          put(0, at(c0, [ido - 1]), [ido - 1]);
        }
        if (inner)
        {
          const [wr, wi] = WA(0);
          const [tr2, ti2] = k.mulpm(wr, wi, at(c1, Im), at(c1, I));
          const a0 = at(c0, Im), b0 = at(c0, I);
          put(0, k.add(a0, tr2), Im); put(1, k.sub(a0, tr2), Icm);
          put(0, k.add(ti2, b0), I); put(1, k.sub(ti2, b0), Ic);
        }
      }
      else
      {
        const [c0, c1] = S;                           // CC(a, b, k): slot b
        put(0, k.add(at(c0, [0]), at(c1, [ido - 1])), [0]);
        put(1, k.sub(at(c0, [0]), at(c1, [ido - 1])), [0]);
        if (ido % 2 === 0 && ido > 1)
        {
          put(0, k.mul(C(2), at(c0, [ido - 1])), [ido - 1]);
          put(1, k.mul(C(-2), at(c1, [0])), [ido - 1]);
        }
        if (inner)
        {
          const [wr, wi] = WA(0);
          put(0, k.add(at(c0, Im), at(c1, Icm)), Im);
          const tr2 = k.sub(at(c0, Im), at(c1, Icm));
          const ti2 = k.add(at(c0, I), at(c1, Ic));
          put(0, k.sub(at(c0, I), at(c1, Ic)), I);
          const [a, b] = k.mulpm(wr, wi, ti2, tr2);
          put(1, a, I); put(1, b, Im);
        }
      }
      return assemble();
    }
    if (ip === 3)
    {
      const taur = C(-0.5), taui = C(TAUI);
      if (fwd)
      {
        const [c0, c1, c2] = S.map((s) => [at(s, [0]), s]);
        const cr2 = k.add(c1[0], c2[0]);
        put(0, k.add(c0[0], cr2), [0]);
        put(2, k.mul(taui, k.sub(c2[0], c1[0])), [0]);
        put(1, k.fma(taur, cr2, c0[0]), [ido - 1]);
        if (inner)
        {
          const s0 = S[0], [w0r, w0i] = WA(0), [w1r, w1i] = WA(1);
          let [dr2, di2] = k.mulpm(w0r, w0i, at(S[1], Im), at(S[1], I));
          let [dr3, di3] = k.mulpm(w1r, w1i, at(S[2], Im), at(S[2], I));
          [dr2, di2, dr3, di3] = [k.add(dr2, dr3), k.add(di2, di3), k.sub(di2, di3), k.sub(dr3, dr2)];
          const a0 = at(s0, Im), b0 = at(s0, I);
          put(0, k.add(a0, dr2), Im); put(0, k.add(b0, di2), I);
          const tr2 = k.fma(taur, dr2, a0), ti2 = k.fma(taur, di2, b0);
          const tr3 = k.mul(taui, dr3), ti3 = k.mul(taui, di3);
          put(2, k.add(tr2, tr3), Im); put(1, k.sub(tr2, tr3), Icm);
          put(2, k.add(ti3, ti2), I); put(1, k.sub(ti3, ti2), Ic);
        }
      }
      else
      {
        const [s0, s1, s2] = S;
        const tr2 = k.mul(C(2), at(s1, [ido - 1]));
        const cr2 = k.fma(taur, tr2, at(s0, [0]));
        put(0, k.add(at(s0, [0]), tr2), [0]);
        const ci3 = k.mul(C(F(2 * TAUI)), at(s2, [0]));
        put(2, k.add(cr2, ci3), [0]); put(1, k.sub(cr2, ci3), [0]);
        if (inner)
        {
          const tr = k.add(at(s2, Im), at(s1, Icm)), ti = k.sub(at(s2, I), at(s1, Ic));
          const cr = k.fma(taur, tr, at(s0, Im)), ci = k.fma(taur, ti, at(s0, I));
          put(0, k.add(at(s0, Im), tr), Im); put(0, k.add(at(s0, I), ti), I);
          const cr3 = k.mul(taui, k.sub(at(s2, Im), at(s1, Icm))), ci3b = k.mul(taui, k.add(at(s2, I), at(s1, Ic)));
          const dr3 = k.add(cr, ci3b), dr2 = k.sub(cr, ci3b), di2 = k.add(ci, cr3), di3 = k.sub(ci, cr3);
          const [w0r, w0i] = WA(0), [w1r, w1i] = WA(1);
          let [a, b] = k.mulpm(w0r, w0i, di2, dr2); put(1, a, I); put(1, b, Im);
          [a, b] = k.mulpm(w1r, w1i, di3, dr3); put(2, a, I); put(2, b, Im);
        }
      }
      return assemble();
    }
    if (ip === 4)
    {
      const H = C(HSQT2), NH = C(-HSQT2);
      if (fwd)
      {
        const z = S.map((s) => at(s, [0]));
        const tr1 = k.add(z[3], z[1]); put(2, k.sub(z[3], z[1]), [0]);
        const tr2 = k.add(z[0], z[2]); put(1, k.sub(z[0], z[2]), [ido - 1]);
        put(0, k.add(tr2, tr1), [0]); put(3, k.sub(tr2, tr1), [ido - 1]);
        if (ido % 2 === 0 && ido > 1)
        {
          const e = S.map((s) => at(s, [ido - 1]));
          const ti1 = k.mul(NH, k.add(e[1], e[3])), tr1b = k.mul(H, k.sub(e[1], e[3]));
          put(0, k.add(e[0], tr1b), [ido - 1]); put(2, k.sub(e[0], tr1b), [ido - 1]);
          put(3, k.add(ti1, e[2]), [0]); put(1, k.sub(ti1, e[2]), [0]);
        }
        if (inner)
        {
          const m = [1, 2, 3].map((x) => { const [wr, wi] = WA(x - 1); return k.mulpm(wr, wi, at(S[x], Im), at(S[x], I)); });
          const [[cr2, ci2], [cr3, ci3], [cr4, ci4]] = m;
          const tr1 = k.add(cr4, cr2), tr4 = k.sub(cr4, cr2), ti1 = k.add(ci2, ci4), ti4 = k.sub(ci2, ci4);
          const a0 = at(S[0], Im), b0 = at(S[0], I);
          const tr2 = k.add(a0, cr3), tr3 = k.sub(a0, cr3), ti2 = k.add(b0, ci3), ti3 = k.sub(b0, ci3);
          put(0, k.add(tr2, tr1), Im); put(3, k.sub(tr2, tr1), Icm);
          put(0, k.add(ti1, ti2), I); put(3, k.sub(ti1, ti2), Ic);
          put(2, k.add(tr3, ti4), Im); put(1, k.sub(tr3, ti4), Icm);
          put(2, k.add(tr4, ti3), I); put(1, k.sub(tr4, ti3), Ic);
        }
      }
      else
      {
        const s = S;
        const tr2 = k.add(at(s[0], [0]), at(s[3], [ido - 1])), tr1 = k.sub(at(s[0], [0]), at(s[3], [ido - 1]));
        const tr3 = k.mul(C(2), at(s[1], [ido - 1])), tr4 = k.mul(C(2), at(s[2], [0]));
        put(0, k.add(tr2, tr3), [0]); put(2, k.sub(tr2, tr3), [0]);
        put(3, k.add(tr1, tr4), [0]); put(1, k.sub(tr1, tr4), [0]);
        if (ido % 2 === 0 && ido > 1)
        {
          const ti1 = k.add(at(s[3], [0]), at(s[1], [0])), ti2 = k.sub(at(s[3], [0]), at(s[1], [0]));
          const t2 = k.add(at(s[0], [ido - 1]), at(s[2], [ido - 1])), t1 = k.sub(at(s[0], [ido - 1]), at(s[2], [ido - 1]));
          put(0, k.add(t2, t2), [ido - 1]); put(1, k.mul(C(SQRT2), k.sub(t1, ti1)), [ido - 1]);
          put(2, k.add(ti2, ti2), [ido - 1]); put(3, k.mul(C(-SQRT2), k.add(t1, ti1)), [ido - 1]);
        }
        if (inner)
        {
          const tr2b = k.add(at(s[0], Im), at(s[3], Icm)), tr1b = k.sub(at(s[0], Im), at(s[3], Icm));
          const ti1 = k.add(at(s[0], I), at(s[3], Ic)), ti2 = k.sub(at(s[0], I), at(s[3], Ic));
          const tr4b = k.add(at(s[2], I), at(s[1], Ic)), ti3 = k.sub(at(s[2], I), at(s[1], Ic));
          const tr3b = k.add(at(s[2], Im), at(s[1], Icm)), ti4 = k.sub(at(s[2], Im), at(s[1], Icm));
          put(0, k.add(tr2b, tr3b), Im); const cr3 = k.sub(tr2b, tr3b);
          put(0, k.add(ti2, ti3), I); const ci3 = k.sub(ti2, ti3);
          const cr4 = k.add(tr1b, tr4b), cr2 = k.sub(tr1b, tr4b), ci2 = k.add(ti1, ti4), ci4 = k.sub(ti1, ti4);
          [[ci2, cr2], [ci3, cr3], [ci4, cr4]].forEach(([ci, cr], x) =>
          {
            const [wr, wi] = WA(x);
            const [a, b] = k.mulpm(wr, wi, ci, cr);
            put(x + 1, a, I); put(x + 1, b, Im);
          });
        }
      }
      return assemble();
    }
    if (ip === 5)
    {
      const [tr11, ti11, tr12, ti12] = T5.map((t) => C(t));
      const F2 = (c, a, x, b, y) => k.fma(b, y, k.fma(a, x, c));
      if (fwd)
      {
        const z = S.map((s) => at(s, [0]));
        const cr2 = k.add(z[4], z[1]), ci5 = k.sub(z[4], z[1]), cr3 = k.add(z[3], z[2]), ci4 = k.sub(z[3], z[2]);
        put(0, k.add(k.add(z[0], cr2), cr3), [0]);
        put(1, F2(z[0], tr11, cr2, tr12, cr3), [ido - 1]);
        put(2, k.fma(ti11, ci5, k.mul(ti12, ci4)), [0]);
        put(3, F2(z[0], tr12, cr2, tr11, cr3), [ido - 1]);
        put(4, k.fma(ti12, ci5, k.neg(k.mul(ti11, ci4))), [0]);
        if (inner)
        {
          const d = [0, 1, 2, 3].map((x) => { const [wr, wi] = WA(x); return k.mulpm(wr, wi, at(S[x + 1], Im), at(S[x + 1], I)); });
          let [[dr2, di2], [dr3, di3], [dr4, di4], [dr5, di5]] = d;
          [dr2, di2, dr5, di5] = [k.add(dr2, dr5), k.add(di2, di5), k.sub(di2, di5), k.sub(dr5, dr2)];
          [dr3, di3, dr4, di4] = [k.add(dr3, dr4), k.add(di3, di4), k.sub(di3, di4), k.sub(dr4, dr3)];
          const a0 = at(S[0], Im), b0 = at(S[0], I);
          put(0, k.add(k.add(a0, dr2), dr3), Im); put(0, k.add(k.add(b0, di2), di3), I);
          const tr2 = F2(a0, tr11, dr2, tr12, dr3), ti2 = F2(b0, tr11, di2, tr12, di3);
          const tr3 = F2(a0, tr12, dr2, tr11, dr3), ti3 = F2(b0, tr12, di2, tr11, di3);
          const tr5 = k.fma(ti11, dr5, k.mul(ti12, dr4)), ti5 = k.fma(ti11, di5, k.mul(ti12, di4));
          const tr4 = k.fma(ti12, dr5, k.neg(k.mul(ti11, dr4))), ti4 = k.fma(ti12, di5, k.neg(k.mul(ti11, di4)));
          put(2, k.add(tr2, tr5), Im); put(1, k.sub(tr2, tr5), Icm);
          put(2, k.add(ti5, ti2), I); put(1, k.sub(ti5, ti2), Ic);
          put(4, k.add(tr3, tr4), Im); put(3, k.sub(tr3, tr4), Icm);
          put(4, k.add(ti4, ti3), I); put(3, k.sub(ti4, ti3), Ic);
        }
      }
      else
      {
        const s = S;
        const ti5 = k.add(at(s[2], [0]), at(s[2], [0])), ti4 = k.add(at(s[4], [0]), at(s[4], [0]));
        const tr2 = k.add(at(s[1], [ido - 1]), at(s[1], [ido - 1])), tr3 = k.add(at(s[3], [ido - 1]), at(s[3], [ido - 1]));
        const z0 = at(s[0], [0]);
        put(0, k.add(k.add(z0, tr2), tr3), [0]);
        const cr2 = F2(z0, tr11, tr2, tr12, tr3), cr3 = F2(z0, tr12, tr2, tr11, tr3);
        const [ci5, ci4] = k.mulpm(ti5, ti4, ti11, ti12);
        put(4, k.add(cr2, ci5), [0]); put(1, k.sub(cr2, ci5), [0]);
        put(3, k.add(cr3, ci4), [0]); put(2, k.sub(cr3, ci4), [0]);
        if (inner)
        {
          const tr2b = k.add(at(s[2], Im), at(s[1], Icm)), tr5 = k.sub(at(s[2], Im), at(s[1], Icm));
          const ti5b = k.add(at(s[2], I), at(s[1], Ic)), ti2 = k.sub(at(s[2], I), at(s[1], Ic));
          const tr3b = k.add(at(s[4], Im), at(s[3], Icm)), tr4 = k.sub(at(s[4], Im), at(s[3], Icm));
          const ti4b = k.add(at(s[4], I), at(s[3], Ic)), ti3 = k.sub(at(s[4], I), at(s[3], Ic));
          const a0 = at(s[0], Im), b0 = at(s[0], I);
          put(0, k.add(k.add(a0, tr2b), tr3b), Im); put(0, k.add(k.add(b0, ti2), ti3), I);
          const cr2b = F2(a0, tr11, tr2b, tr12, tr3b), ci2 = F2(b0, tr11, ti2, tr12, ti3);
          const cr3b = F2(a0, tr12, tr2b, tr11, tr3b), ci3 = F2(b0, tr12, ti2, tr11, ti3);
          const [cr5, cr4] = k.mulpm(tr5, tr4, ti11, ti12), [ci5b, ci4b] = k.mulpm(ti5b, ti4b, ti11, ti12);
          const dr4 = k.add(cr3b, ci4b), dr3 = k.sub(cr3b, ci4b), di3 = k.add(ci3, cr4), di4 = k.sub(ci3, cr4);
          const dr5 = k.add(cr2b, ci5b), dr2 = k.sub(cr2b, ci5b), di2 = k.add(ci2, cr5), di5 = k.sub(ci2, cr5);
          [[di2, dr2], [di3, dr3], [di4, dr4], [di5, dr5]].forEach(([di, dr], x) =>
          {
            const [wr, wi] = WA(x);
            const [a, b] = k.mulpm(wr, wi, di, dr);
            put(x + 1, a, I); put(x + 1, b, Im);
          });
        }
      }
      return assemble();
    }
    return rpassg(k, ip, fwd, l1, ido, R, S);
  }

  /** rfftpg, ido 1: slots S[j] are [l1, 1, L] */
  function rpassg(k, ip, fwd, l1, ido, R, S)
  {
    if (ido !== 1 || ip >= 135)
      return null;
    const N = ip * l1 * ido, ipph = (ip + 1) >> 1, C = k.c;
    const cs = [F(1), F(0)];
    for (let i = 2, ic = 2 * ip - 2; i <= ic; i += 2, ic -= 2)
    {
      const v = R(N, (i >> 1) * (N / ip));
      cs[i] = v[0]; cs[i + 1] = v[1]; cs[ic] = v[0]; cs[ic + 1] = -v[1];
    }
    const accum = (src, wrapGe) =>
    {
      const dst = new Array(ip);
      for (let l = 1; l < ipph; l++)
      {
        const lc = ip - l;
        let A = k.fma(C(cs[4 * l]), src[2], k.fma(C(cs[2 * l]), src[1], src[0]));
        let Bc = k.fma(C(cs[2 * l + 1]), src[ip - 1], k.mul(C(cs[4 * l + 1]), src[ip - 2]));
        let iang = 2 * l, j = 3, jc = ip - 3;
        const nxt = () => { iang += l; if (wrapGe ? iang >= ip : iang > ip) iang -= ip; return [cs[2 * iang], cs[2 * iang + 1]]; };
        for (; j < ipph - 3; j += 4, jc -= 4)
        {
          const a = [nxt(), nxt(), nxt(), nxt()];
          A = k.add(A, k.fma(C(a[3][0]), src[j + 3], k.fma(C(a[2][0]), src[j + 2], k.fma(C(a[0][0]), src[j], k.mul(C(a[1][0]), src[j + 1])))));
          Bc = k.add(Bc, k.fma(C(a[3][1]), src[jc - 3], k.fma(C(a[2][1]), src[jc - 2], k.fma(C(a[0][1]), src[jc], k.mul(C(a[1][1]), src[jc - 1])))));
        }
        for (; j < ipph - 1; j += 2, jc -= 2)
        {
          const a = [nxt(), nxt()];
          A = k.add(A, k.fma(C(a[0][0]), src[j], k.mul(C(a[1][0]), src[j + 1])));
          Bc = k.add(Bc, k.fma(C(a[0][1]), src[jc], k.mul(C(a[1][1]), src[jc - 1])));
        }
        for (; j < ipph; j++, jc--)
        {
          const a = nxt();
          A = k.fma(C(a[0]), src[j], A);
          Bc = k.fma(C(a[1]), src[jc], Bc);
        }
        dst[l] = A;
        dst[lc] = Bc;
      }
      return dst;
    };
    if (fwd)
    {
      const c = S.slice();
      for (let j = 1; j < ipph; j++)
      {
        const a = c[ip - j], b = c[j];
        c[ip - j] = k.sub(a, b);
        c[j] = k.add(a, b);
      }
      const ch = accum(c, true);
      let s0 = c[0];
      for (let j = 1; j < ipph; j++)
        s0 = k.add(s0, c[j]);
      ch[0] = s0;
      const out = new Array(ip);                      // CC(0, b, k): b = 0, 2j-1, 2j
      out[0] = ch[0];
      for (let j = 1; j < ipph; j++)
      {
        out[2 * j - 1] = ch[j];
        out[2 * j] = ch[ip - j];
      }
      return k.reshape(k.stack(out, 1), [N, -1]);
    }
    const ch = new Array(ip);
    ch[0] = S[0];
    for (let j = 1; j < ipph; j++)
    {
      ch[j] = k.mul(C(2), S[2 * j - 1]);
      ch[ip - j] = k.mul(C(2), S[2 * j]);
    }
    const c2 = accum(ch, false);
    let s0 = ch[0];
    for (let j = 1; j < ipph; j++)
      s0 = k.add(s0, ch[j]);
    const out = new Array(ip);
    out[0] = s0;
    for (let j = 1; j < ipph; j++)
    {
      out[ip - j] = k.add(c2[j], c2[ip - j]);
      out[j] = k.sub(c2[j], c2[ip - j]);
    }
    return k.reshape(k.stack(out, 0), [N, -1]);
  }

  // ---------- 1-D transforms over [N, L] ----------
  const rootsCache = new Map();
  const R = (n, idx) =>
  {
    let r = rootsCache.get(n);
    if (!r) rootsCache.set(n, (r = unityRoots(n)));
    return r(idx);
  };
  function rfftExec(k, B, fwd)
  {
    const n = B.shape[0], fs = rfactors(n), passes = [];
    let l1 = 1;
    for (const p of fs) { passes.push([p, l1, n / (p * l1)]); l1 *= p; }
    if (fwd) passes.reverse();
    for (const [p, a, b] of passes)
    {
      B = rpass(k, p, fwd, a, b, (_, i) => R(n, i), B);
      if (!B) return null;
      if (k.lazyMode) B = k.out(B);
    }
    return B;
  }
  function cfftExec(k, B, fwd)
  {
    const n = B.r.shape[0], fs = cfactors(n);
    let l1 = 1;
    for (const p of fs)
    {
      B = cpass(k, p, fwd, l1, n / (p * l1), (_, i) => R(n, i), B);
      if (!B) return null;
      if (k.lazyMode) { const [r, i] = k.eval([B.r, B.i]); B = { r, i }; }
      l1 *= p;
    }
    return B;
  }

  /** run fn over the lines (last axis) of the [.., L] inputs, scalar-path lines with contraction */
  function byLines(ins, nlines, size, wide, fn)
  {
    const sel = scalarLines(nlines, size, opts.vlen(), opts.nthreads(), opts.vlen() > 4);
    const vec = [], sca = [];
    sel.forEach((s, j) => (s ? sca : vec).push(j));
    const run = (ids, contract, k) =>
    {
      const part = ids.length === nlines ? ins : ins.map((x) => k.take(x, ids, x.shape.length - 1));
      return fn(k, part);
    };
    const k = opts.fuse() ? LazyCtx(wide) : Ctx(false, wide), kc = Ctx(true, wide);
    let outs;
    if (opts.fuse())
      outs = run(range(0, nlines), false, k);       // x86: every line fused alike (remainder lines: see PARITY.md)
    else if (!sca.length)
      outs = run(vec, false, k);
    else if (!vec.length)
      outs = run(sca, true, kc);
    else
    {
      const a = run(vec, false, k), b = run(sca, true, kc);
      if (!a || !b)
        outs = null;
      else
      {
        const inv = new Array(nlines);
        vec.concat(sca).forEach((j, p) => { inv[j] = p; });
        outs = a.map((x, i) => k.take(k.cat([x, b[i]], x.shape.length - 1), inv, x.shape.length - 1));
      }
    }
    const res = outs && outs.map((x) => x.ref);
    k.dispose();
    kc.dispose();
    return res;
  }

  /** rfft2 over the last two axes of a float32 array: { re, im } of shape [..., H, W/2+1], or null */
  function rfft2(x)
  {
    const shp = x.shape, H = shp[shp.length - 2], W = shp[shp.length - 1], nh = (W >> 1) + 1;
    const lead = shp.slice(0, -2).reduce((a, b) => a * b, 1), rows = lead * H, wide = opts.wide(x);
    // r2c along W
    const k0 = Ctx(false, wide);
    const X = k0.transpose(k0.reshape(x, [rows, W]), [1, 0]);
    const r = byLines([X], rows, lead * H * W, wide, (k, [B]) => { const o = rfftExec(k, B, true); return o && [o]; });
    k0.dispose();
    if (!r) return null;
    const k1 = Ctx(false, wide), res = k1.keep(r[0]);
    const zero = k1.keep(np.zeros([1, rows], { dtype: 'float32' }));   // +0, as DUCC's Set(r)
    const reIdx = [0], imIdx = [];
    for (let i = 1; i < W - 1; i += 2) { reIdx.push(i); imIdx.push(i + 1); }
    let re = k1.take(res, W % 2 === 0 ? reIdx.concat([W - 1]) : reIdx, 0);
    let im = k1.cat([zero, k1.take(res, imIdx, 0)].concat(W % 2 === 0 ? [zero] : []), 0);
    // [nh, lead*H] -> [H, lead*nh]
    const toH = (t) => k1.reshape(k1.transpose(k1.reshape(t, [nh, lead, H]), [2, 1, 0]), [H, lead * nh]);
    re = toH(re); im = toH(im);
    const c = byLines([re, im], lead * nh, lead * H * nh, wide, (k, [a, b]) => { const o = cfftExec(k, { r: a, i: b }, true); return o && [o.r, o.i]; });
    if (!c) { k1.dispose(); return null; }
    const back = (t) => np.reshape(np.transpose(np.reshape(t, [H, lead, nh]), [1, 0, 2]), shp.slice(0, -1).concat([nh]));
    const out = { re: back(c[0]), im: back(c[1]) };
    k1.dispose();
    return out;
  }

  /** irfft2 over the last two axes: complex { re, im } [..., H, nh] -> float32 [..., H, W], or null */
  function irfft2(z, W)
  {
    const shp = z.re.shape, H = shp[shp.length - 2], nh = shp[shp.length - 1];
    if (nh !== (W >> 1) + 1) return null;
    const lead = shp.slice(0, -2).reduce((a, b) => a * b, 1), rows = lead * H, wide = opts.wide(z.re);
    const k0 = Ctx(false, wide);
    const toH = (t) => k0.reshape(k0.transpose(k0.reshape(t, [lead, H, nh]), [1, 0, 2]), [H, lead * nh]);
    const c = byLines([toH(z.re), toH(z.im)], lead * nh, lead * H * nh, wide, (k, [a, b]) => { const o = cfftExec(k, { r: a, i: b }, false); return o && [o.r, o.i]; });
    k0.dispose();
    if (!c) return null;
    const k1 = Ctx(false, wide);
    const toW = (t) => k1.reshape(k1.transpose(k1.reshape(k1.keep(t), [H, lead, nh]), [2, 1, 0]), [nh, rows]);
    const re = toW(c[0]), im = toW(c[1]);
    const both = k1.cat([re, im], 0);                 // re rows 0..nh-1, im rows nh..2nh-1
    const ids = [0];
    let i = 1, ii = 1;
    for (; i < W - 1; i += 2, ii++) ids.push(ii, nh + ii);
    if (i < W) ids.push(ii);
    const d = k1.take(both, ids, 0);
    const r = byLines([d], rows, lead * H * nh, wide, (k, [B]) => { const o = rfftExec(k, B, false); return o && [k.out(k.mul(o, k.c(1 / (H * W))))]; });
    if (!r) { k1.dispose(); return null; }
    const out = np.reshape(np.transpose(np.reshape(r[0], [W, lead, H]), [1, 2, 0]), shp.slice(0, -1).concat([W]));
    k1.dispose();
    return out;
  }

  return { rfft2, irfft2, Ctx, rfftExec, cfftExec };
}

/** install: RULES.fft computes fft_type 2/3 over two axes as DUCC does; other cases use jax-js's own.
 *  globalThis.__novamacDucc = false turns it off; on WebGPU it runs only with __novamacDucc = true. XLA_CPU
 *  (or globalThis.__novamacXlaCpu) arm: VLEN 4, measured; x86: VLEN 8, LLVM contraction measured on the T4
 *  (remainder lines not modelled). DUCC_THREADS (or
 *  globalThis.__novamacDuccThreads): the core count of the machine that ran XLA, which only matters above
 *  32768 elements (128 px); default 8 on arm (the M-series recordings), 4 on x86 (the g4dn.xlarge ones). */
function install(RULES, jax)
{
  const fft0 = RULES.fft;
  const env = (typeof process !== 'undefined' && process.env) || {};
  const cpu = () => globalThis.__novamacXlaCpu || env.XLA_CPU || 'x86';
  const ducc = makeDucc(jax, {
    vlen: () => (cpu() === 'arm' ? 4 : 8),
    nthreads: () => Number(globalThis.__novamacDuccThreads || env.DUCC_THREADS || (cpu() === 'arm' ? 8 : 4)),
    wide: (v) => (typeof v.device === 'string' ? v.device : jax.defaultDevice()) !== 'webgpu',
    fuse: () => cpu() !== 'arm',
  });
  RULES.fft = (ins, p) =>
  {
    const x0 = ins[0], dev = x0 && (x0.re || x0).device;
    // WebGPU only on request (globalThis.__novamacDucc = true): at 128 px on the T4 it changed nothing at
    // print precision (296250.6 / 252637.5 vs 252637.6 off; Python 296251.3 / 252638.0) for 2.3x the time
    // and 2.2x the memory (7.7 vs 3.4 GB), from the barriers and FMA emulation
    const gpu = (typeof dev === 'string' ? dev : jax.defaultDevice()) === 'webgpu';
    if (globalThis.__novamacDucc !== false && (!gpu || globalThis.__novamacDucc === true) &&
      p.fft_lengths.length === 2)
    {
      const t = String(p.fft_type), x = ins[0];
      let o = null;
      if ((t === '2' || t === 'RFFT') && x.dtype === 'float32')
      {
        const r = ducc.rfft2(x);
        if (r)
        {
          x.dispose?.();
          o = RULES.complex([r.re, r.im]);
        }
      }
      else if ((t === '3' || t === 'IRFFT') && x.re)
      {
        const r = ducc.irfft2(x, p.fft_lengths[1]);
        if (r)
        {
          x.dispose?.();
          o = [r];
        }
      }
      if (o)
        return o;
    }
    return fft0(ins, p);
  };
}

module.exports = { install, makeDucc, unityRoots, scalarLines };
