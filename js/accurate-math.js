/**
 * @file    accurate-math.js
 *          Float32 transcendentals for ir-run.js, about 1 ULP like XLA's, built from basic jax-js ops so
 *          they behave the same on wasm and WebGPU. jax-js's own exp/log/sin/cos are 30 to 5,000 ULP off
 *          on parts of the range (notes/op-sweep-*.txt): the dominant per-op parity defect. Algorithms
 *          are Cephes single precision (Moshier): Cody-Waite range reduction with split constants, then
 *          minimax polynomials; exponents built from bits, so scaling by 2^k is exact.
 *          install(RULES, jax) replaces the rules for exp, log, log1p, expm1, logistic, tanh, sin, cos,
 *          erf_inv (XLA's formulation), atan2 and pow.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';

// pi/4 as 12-bit integer chunks m * 2^e (60 bits, from 51 decimal digits of pi/4)
const PIO4_CHUNKS = [[3217, -12], [-36, -24], [-5597, -36], [-3734, -48], [-5084, -60]];

function makeMath(jax)
{
  const np = jax.numpy, core = jax.core;
  // a jit tracer has no device: fall back to the default device, where the traced kernel will run
  const isGpu = (v) => (typeof v.device === 'string' ? v.device : jax.defaultDevice()) === 'webgpu';
  // every op consumes its inputs (jax-js move semantics): r(x) hands out an extra reference
  const r = (x) => x.ref;
  const c = (v) => np.array(Math.fround(v), { dtype: 'float32' });
  const add = (a, b) => np.add(a, b), sub = (a, b) => np.subtract(a, b), mul = (a, b) => np.multiply(a, b);
  const horner = (x, coefs) =>
  {
    // ((c0 * x + c1) * x + c2) ... ; consumes x
    let acc = c(coefs[0]);
    for (let i = 1; i < coefs.length; i++)
      acc = add(mul(acc, r(x)), c(coefs[i]));
    x.dispose?.();
    return acc;
  };
  /** 2^k for integer-valued float32 k in [-126, 127], exact: the bits (k + 127) << 23 */
  const pow2 = (k) => core.bitcast(np.bitwiseLeftShift(np.add(core.cast(k, 'int32'), np.array(127, { dtype: 'int32' })),
    np.array(23, { dtype: 'int32' })), 'float32');

  /** XLA CPU runs with denormals flushed (FTZ and DAZ: x * x -> 0, log(1e-40) -> -inf, measured on jax 0.12.1):
   *  ftz zeroes subnormal results (keeping the sign), applied where the port's ops produce or read them.
   *  Off with globalThis.__novamacFtz = false. */
  const FLT_MIN = 1.1754943508222875e-38;
  const ftzOn = () => globalThis.__novamacFtz !== false;
  const ftz = (v) => (ftzOn() ? np.where(np.less(np.abs(r(v)), c(FLT_MIN)), mul(r(v), c(0)), v) : v);
  /** float64 pow on wasm (XLA-exact); off with globalThis.__novamacPow64 = false */
  const process64 = () => globalThis.__novamacPow64 !== false;

  const f64c = (v) => core.cast(v, 'float64');
  const fma64 = (a, b, z) => core.cast(add(mul(f64c(a), f64c(b)), f64c(z)), 'float32');
  // exp with x86 XLA's contraction: wasm only (float64 FMA), and only when the reference is x86
  const fmaExp = (x) => !isGpu(x) && globalThis.__novamacExpFma !== false &&
    (globalThis.__novamacXlaCpu || (typeof process !== 'undefined' && process.env && process.env.XLA_CPU) || 'x86') === 'x86';
  /** Cephes expf: |rel err| < 1.2 ULP over [-87.3, 88.7]; inf above, 0 (via subnormal scaling) below */
  function exp(x)
  {
    const xc = np.clip(r(x), -103.5, 88.75);
    const k = np.round(mul(r(xc), c(1.44269504088896341)));
    const P = [1.9875691500E-4, 1.3981999507E-3, 8.3334519073E-3, 4.1665795894E-2, 1.6666665459E-1, 5.0000001201E-1];
    let p;
    if (fmaExp(x))
    {
      // x86 XLA contracts this polynomial (fp-contract=fast): 99.99% of jnp.exp on a Xeon 8259CL vs 98.95% plain
      const nk = np.negative(r(k));
      const z = fma64(r(nk), c(-2.12194440e-4), fma64(nk, c(0.693359375), xc));
      let h = c(P[0]);
      for (let i = 1; i < P.length; i++)
        h = fma64(h, r(z), c(P[i]));
      p = add(fma64(h, mul(r(z), r(z)), z), c(1));
    }
    else
    {
      const z = sub(sub(xc, mul(r(k), c(0.693359375))), mul(r(k), c(-2.12194440e-4)));
      const zz = mul(r(z), r(z));
      p = add(add(mul(horner(r(z), P), zz), z), c(1));
    }
    // scale by 2^k in two exact steps so k down to -150 reaches the subnormals
    const k1 = np.floor(mul(r(k), c(0.5)));
    const y = mul(mul(p, pow2(r(k1))), pow2(sub(k, k1)));
    const big = np.greater(r(x), c(88.72283935546875));
    const res = np.where(big, c(Infinity), y);
    return ftz(np.where(np.isnan(r(x)), x, res));
  }

  /** Cephes logf: |rel err| < 1 ULP; subnormals pre-scaled; 0 -> -inf, negative -> NaN, inf -> inf */
  function log(x)
  {
    x = ftz(x);
    const tiny = np.less(r(x), c(1.17549435e-38));
    const xs = np.where(r(tiny), mul(r(x), c(16777216)), r(x));        // 2^24
    const bits = core.bitcast(xs, 'int32');
    const e0 = sub(core.cast(np.bitwiseAnd(np.bitwiseRightShift(r(bits), np.array(23, { dtype: 'int32' })),
      np.array(255, { dtype: 'int32' })), 'float32'), np.where(r(tiny), c(126 + 24), c(126)));
    tiny.dispose?.();
    const m0 = core.bitcast(np.bitwiseOr(np.bitwiseAnd(bits, np.array(0x007fffff, { dtype: 'int32' })),
      np.array(0x3f000000, { dtype: 'int32' })), 'float32');            // [0.5, 1)
    const low = np.less(r(m0), c(0.707106781186547524));
    const e = np.where(r(low), sub(r(e0), c(1)), e0);
    const m = np.where(low, sub(add(r(m0), r(m0)), c(1)), sub(m0, c(1)));
    const z = mul(r(m), r(m));
    let y = mul(mul(horner(r(m), [7.0376836292E-2, -1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1, 1.4249322787E-1,
      -1.6668057665E-1, 2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1]), r(m)), r(z));
    y = add(y, mul(r(e), c(-2.12194440e-4)));
    y = sub(y, mul(z, c(0.5)));
    const res = add(add(m, y), mul(e, c(0.693359375)));
    const out = np.where(np.equal(r(x), c(0)), c(-Infinity),
      np.where(np.less(r(x), c(0)), c(NaN), np.where(np.equal(r(x), c(Infinity)), c(Infinity), res)));
    return np.where(np.isnan(r(x)), x, out);
  }

  /** Kahan's expm1 from an accurate exp and log: u = e^x; (u - 1) * x / log(u), x where u == 1 */
  function expm1(x)
  {
    const u = exp(r(x));
    const um1 = sub(r(u), c(1));
    const v = mul(r(um1), np.divide(r(x), log(r(u))));
    const res = np.where(np.equal(r(u), c(1)), r(x), np.where(np.equal(r(u), c(Infinity)), r(u), v));
    const out = np.where(np.equal(u, c(0)), c(-1), np.where(np.isnan(r(um1)), um1, res));
    x.dispose?.();
    return out;
  }

  /** 1 / (1 + e^-x), with the accurate exp */
  const logistic = (x) => ftz(np.divide(c(1), add(c(1), exp(np.negative(x)))));

  /** Cephes tanhf: polynomial below 0.625, 1 - 2 / (e^2|x| + 1) above */
  function tanh(x)
  {
    const a = np.abs(r(x));
    const z = mul(r(x), r(x));
    const small = add(mul(mul(horner(r(z), [-5.70498872745E-3, 2.06390887954E-2, -5.37397155531E-2, 1.33314422036E-1,
      -3.33332819422E-1]), z), r(x)), r(x));
    const big = sub(c(1), np.divide(c(2), add(exp(mul(r(a), c(2))), c(1))));
    const signed = np.where(np.less(r(x), c(0)), np.negative(r(big)), big);
    const res = np.where(np.less(a, c(0.625)), small, signed);
    return np.where(np.isnan(r(x)), x, res);
  }

  /** Cephes sinf/cosf reduction: octant j of |x| * 4/pi, z = |x| - j * pi/4 in five exact parts.
   *  z within 1 ULP for |x| < ~4e5 (j < 2^19), on wasm and under WebGPU jit alike. */
  function reduce(x)
  {
    const a = np.abs(x);
    let j = np.floor(mul(r(a), c(1.27323954473516)));
    // odd octants round up to the next even one (Cephes), so z is in [-pi/4, pi/4]
    j = add(r(j), core.cast(np.bitwiseAnd(core.cast(j, 'int32'), np.array(1, { dtype: 'int32' })), 'float32'));
    // each term is float(j * m) * 2^e, exact for j < 2^19: with float products j * C the Metal compiler
    // distributes j over the chain and subtracts j * fround(pi/4), off by ~1e-5 near multiples of pi/2
    const ji = core.cast(j, 'int32');
    let z = a;
    for (const [m, e] of PIO4_CHUNKS)
      z = sub(z, mul(core.cast(np.multiply(r(ji), np.array(m, { dtype: 'int32' })), 'float32'), c(2 ** e)));
    const oct = np.bitwiseAnd(ji, np.array(7, { dtype: 'int32' }));
    return { z, oct };
  }
  const sinPoly = (z, zz) => add(mul(mul(horner(r(zz), [-1.9515295891E-4, 8.3321608736E-3, -1.6666654611E-1]), zz), r(z)), z);

  function cosPolyF(zz)
  {
    const p = horner(r(zz), [2.443315711809948E-005, -1.388731625493765E-003, 4.166664568298827E-002]);
    return add(sub(mul(mul(p, r(zz)), r(zz)), mul(zz, c(0.5))), c(1));
  }

  const i32 = (v) => np.array(v, { dtype: 'int32' });
  function sincos(x, isCos)
  {
    const { z, oct } = reduce(r(x));
    const hi = np.greater(r(oct), i32(3));
    const j = np.where(r(hi), np.subtract(r(oct), i32(4)), oct);
    // sin: negative for x < 0 xor octants 4-7; cos: octants 4-7 xor (j > 1)
    const neg = isCos ? np.logicalXor(hi, np.greater(r(j), i32(1))) : np.logicalXor(hi, np.less(r(x), c(0)));
    const useCos = np.logicalOr(np.equal(r(j), i32(1)), np.equal(j, i32(2)));
    const zz = mul(r(z), r(z));
    const sv = sinPoly(r(z), r(zz)), cv = cosPolyF(zz);
    z.dispose?.();
    const v = isCos ? np.where(useCos, sv, cv) : np.where(useCos, cv, sv);
    const res = np.where(neg, np.negative(r(v)), v);
    return np.where(np.isnan(r(x)), x, res);
  }

  /** log(1 + y) by Goldberg's correction: u = 1 + y; y where u == 1, else log(u) * y / (u - 1) */
  function log1p(y)
  {
    const u = add(r(y), c(1));
    const um1 = sub(r(u), c(1));
    const v = mul(log(r(u)), np.divide(r(y), r(um1)));
    const res = np.where(np.equal(um1, c(0)), r(y), np.where(np.equal(r(u), c(Infinity)), r(u), v));
    return np.where(np.isnan(r(y)), y, np.where(np.equal(u, c(0)), c(-Infinity), res));
  }

  /** XLA's ErfInv32 (Giles): w = -log1p(-x^2), two polynomials split at w = 5 */
  function erfInv(x)
  {
    const w = np.negative(log1p(np.negative(mul(r(x), r(x)))));
    const pS = horner(sub(r(w), c(2.5)), [2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
      -0.00125372503, -0.00417768164, 0.246640727, 1.50140941]);
    const pB = horner(sub(np.sqrt(r(w)), c(3)), [-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844,
      0.00573950773, -0.0076224613, 0.00943887047, 1.00167406, 2.83297682]);
    const res = mul(np.where(np.less(w, c(5)), pS, pB), r(x));
    return np.where(np.equal(np.abs(r(x)), c(1)), mul(x, c(Infinity)), res);
  }

  /** Cephes atanf on t, then the quadrant of (y, x) */
  function atanCore(t)
  {
    const a = np.abs(r(t));
    const hiR = np.greater(r(a), c(2.414213562373095)), midR = np.greater(r(a), c(0.4142135623730950));
    const xr = np.where(r(hiR), np.divide(c(-1), r(a)), np.where(r(midR), np.divide(sub(r(a), c(1)), add(r(a), c(1))), r(a)));
    a.dispose?.();
    const base = np.where(hiR, c(Math.PI / 2), np.where(midR, c(Math.PI / 4), c(0)));
    const z = mul(r(xr), r(xr));
    const v = add(base, add(mul(mul(horner(r(z), [8.05374449538e-2, -1.38776856032E-1, 1.99777106478E-1,
      -3.33329491539E-1]), z), r(xr)), xr));
    return np.where(np.less(t, c(0)), np.negative(r(v)), v);
  }
  function atan2(y, x)
  {
    const z = atanCore(np.divide(r(y), r(x)));
    const xNeg = np.less(r(x), c(0)), yNeg = np.logicalOr(np.less(r(y), c(0)), np.signbit(r(y)));
    const shifted = np.where(xNeg, np.where(r(yNeg), sub(r(z), c(Math.PI)), add(r(z), c(Math.PI))), r(z));
    z.dispose?.();
    // x == 0: +-pi/2 by the sign of y (y == 0 too: atan2(+-0, +0) = +-0 is kept by the division path's NaN guard)
    const xZero = np.equal(r(x), c(0));
    const atZero = np.where(np.equal(r(y), c(0)), np.where(np.signbit(r(x)), np.where(r(yNeg), c(-Math.PI), c(Math.PI)), r(y)),
      np.where(r(yNeg), c(-Math.PI / 2), c(Math.PI / 2)));
    yNeg.dispose?.();
    const res = np.where(xZero, atZero, shifted);
    return np.where(np.logicalOr(np.isnan(x), np.isnan(y)), c(NaN), res);
  }

  /** x = m * 2^e with m in [sqrt(1/2), sqrt(2)), e an integer-valued float (x > 0, subnormals included) */
  function frexpSym(x)
  {
    const tiny = np.less(r(x), c(1.17549435e-38));
    const xs = np.where(r(tiny), mul(r(x), c(16777216)), x);
    const bits = core.bitcast(xs, 'int32');
    const e0 = sub(core.cast(np.bitwiseAnd(np.bitwiseRightShift(r(bits), i32(23)), i32(255)), 'float32'),
      np.where(tiny, c(126 + 24), c(126)));
    const m0 = core.bitcast(np.bitwiseOr(np.bitwiseAnd(bits, i32(0x007fffff)), i32(0x3f000000)), 'float32');  // [0.5, 1)
    const low = np.less(r(m0), c(0.707106781186547524));
    return { m: np.where(r(low), add(r(m0), r(m0)), m0), e: np.where(low, sub(r(e0), c(1)), e0) };
  }
  /** keeps the sign, the exponent and the top 11 stored mantissa bits (12 significant): by integer masking,
   *  which no float reassociation can undo */
  const high12 = (y) => core.bitcast(np.bitwiseAnd(core.bitcast(y, 'int32'), i32(0xfffff000 | 0)), 'float32');

  /** x^y, ~1-2 ULP: 2^(y * log2 x) with y * e kept exact in two parts (y split into 12-bit halves, e < 2^9),
   *  so only y * log2(m), |log2 m| <= 0.5, carries rounding. Negative x: integer y only (sign by parity). */
  function pow(x, y)
  {
    x = ftz(x);
    if (!isGpu(x) && process64())
      return ftz(powSpecials(x, y, pow64(np.abs(r(x)), r(y))));
    const ax = np.abs(r(x));
    const { m, e } = frexpSym(r(ax));
    const l2m = mul(log(m), c(1.4426950408889634));
    // y * e split as ai + af + b, ai an integer, in integer arithmetic (a GPU compiler may reassociate any
    // float sum through a large value; it cannot touch ints): yh = Y * 2^k, Y a 12-bit integer
    const ybits = core.bitcast(r(y), 'int32');
    const E = np.bitwiseAnd(np.bitwiseRightShift(r(ybits), i32(23)), i32(255));
    const M = np.bitwiseRightShift(np.bitwiseOr(np.bitwiseAnd(r(ybits), i32(0x7ff000)), i32(0x800000)), i32(12));
    const Y = np.where(np.less(ybits, i32(0)), np.negative(r(M)), M);
    const normal = np.greater(r(E), i32(0));
    const Yn = np.where(r(normal), Y, i32(0));
    const k = np.subtract(E, i32(127 + 11));                       // yh = Yn * 2^k
    const yh = mul(core.cast(r(Yn), 'float32'), pow2(np.clip(core.cast(r(k), 'float32'), -126, 127)));
    const yl = sub(r(y), yh);                                       // exact, |yl| < 2^-11 |y|
    const ei = core.cast(r(e), 'int32');
    const P = np.multiply(Yn, ei);                                  // |P| < 2^12 * 2^8: exact
    const sh = np.clip(np.negative(r(k)), 0, 30);                   // a = P * 2^k; k >= 0: a is an integer
    // floor(P / 2^sh) by integer floor division: jax-js's WGSL rejects variable-amount shifts on i32
    const D = core.cast(pow2(core.cast(sh, 'float32')), 'int32');
    const aiInt = np.floorDivide(r(P), r(D));
    const rem = np.subtract(r(P), np.multiply(r(aiInt), D));
    const scale = pow2(np.clip(core.cast(r(k), 'float32'), -126, 0));
    const kPos = np.greaterEqual(r(k), i32(0));
    // k < -30 (|yh| < 2^-18): the shift is clipped; a is then tiny and af = a - ai is exact enough in float
    const deep = np.less(r(k), i32(-30));
    const ai = np.where(r(kPos), mul(core.cast(r(P), 'float32'), pow2(np.clip(core.cast(k, 'float32'), 0, 127))), core.cast(aiInt, 'float32'));
    const aDeep = sub(mul(core.cast(r(P), 'float32'), r(scale)), core.cast(np.floorDivide(r(P), i32(1 << 30)), 'float32'));
    const af = np.where(kPos, c(0), np.where(deep, aDeep, mul(core.cast(rem, 'float32'), scale)));
    P.dispose?.();
    const b = mul(r(yl), e);                                        // |b| small
    const s = add(add(af, b), mul(r(y), l2m));
    yl.dispose?.();
    const ns = np.round(r(s));
    const f = sub(s, r(ns));
    const n = add(ai, ns);
    const n1 = np.floor(mul(r(n), c(0.5)));                      // 2^n in two exact steps
    // Cephes exp2f polynomial on f in [-0.5, 0.5]: 2^f = 1 + f * P(f); not exp(f * ln2), whose
    // (f * ln2) * log2(e) a GPU compiler may fold
    const e2 = add(mul(horner(r(f), [1.535336188319500E-004, 1.339887440266574E-003, 9.618437357674640E-003,
      5.550332471162809E-002, 2.402264791363012E-001, 6.931472028550421E-001]), f), c(1));
    const p = mul(mul(e2, pow2(np.clip(r(n1), -126, 127))),
      pow2(np.clip(sub(r(n), n1), -126, 127)));
    const big = np.greater(r(n), c(255)), small = np.less(n, c(-300));
    ax.dispose?.();
    return ftz(powSpecials(x, y, np.where(big, c(Infinity), np.where(small, c(0), p))));
  }

  /** IEEE pow specials and the sign for negative x, around res = |x|^y computed for finite positive x */
  function powSpecials(x, y, res)
  {
    const ax = np.abs(r(x));
    const yInt = np.equal(np.floor(r(y)), r(y));
    const yOdd = np.logicalAnd(r(yInt), np.equal(np.subtract(r(y), mul(np.floor(mul(r(y), c(0.5))), c(2))), c(1)));
    const xNeg = np.less(r(x), c(0));
    res = np.where(r(xNeg), np.where(yInt, np.where(r(yOdd), np.negative(r(res)), r(res)), c(NaN)), res);
    const xZero = np.equal(r(ax), c(0));
    const zeroRes = np.where(np.less(r(y), c(0)), np.where(r(yOdd), np.where(np.signbit(r(x)), c(-Infinity), c(Infinity)), c(Infinity)),
      np.where(yOdd, mul(r(x), c(1)), c(0)));
    res = np.where(xZero, zeroRes, res);
    const xInf = np.equal(r(ax), c(Infinity));
    res = np.where(xInf, np.where(np.less(r(y), c(0)), c(0), c(Infinity)), res);   // sign of -inf^odd: rare, not used
    res = np.where(np.isnan(r(x)), r(x), np.where(np.isnan(r(y)), r(y), res));
    xNeg.dispose?.();
    ax.dispose?.();
    return np.where(np.logicalOr(np.equal(y, c(0)), np.equal(x, c(1))), c(1), res);
  }

  /** x^y correctly rounded (bar rare ties), as libm powf under XLA: wasm only, in float64. x = m * 2^e
   *  exactly (frexpSym), log(m) by the atanh series (|s| < 0.172, 10 terms: 2^-55), t = y * log2 x, then
   *  2^t = 2^n * e^(f ln2) by Taylor (14 terms) and one final rounding to float32. Positive x only: the
   *  caller applies the IEEE specials and the sign. */
  function pow64(ax, y)
  {
    const f64 = 'float64';
    const d = (v) => np.array(v, { dtype: f64 });
    const { m, e } = frexpSym(ax);
    const md = core.cast(m, f64);
    const s = np.divide(sub(r(md), d(1)), add(md, d(1)));
    const s2 = mul(r(s), r(s));
    let acc = d(1 / 19);
    for (let k = 17; k >= 1; k -= 2)
      acc = add(mul(acc, r(s2)), d(1 / k));
    s2.dispose?.();
    const lnm = mul(mul(acc, s), d(2));
    const L = add(core.cast(e, f64), mul(lnm, d(Math.LOG2E)));
    const t = np.clip(mul(core.cast(y, f64), L), -400, 400);
    const n = np.round(r(t));
    const g = mul(sub(t, r(n)), d(Math.LN2));
    let p = d(1 / 87178291200);                                       // 1/14!
    let fact = 87178291200;
    for (let k = 14; k >= 1; k--)
    {
      fact /= k;
      p = add(mul(p, r(g)), d(1 / fact));
    }
    g.dispose?.();
    // 2^n exactly, in two float32 powers of two (n clipped: beyond, the float32 result is 0 or inf anyway)
    const nf = np.clip(core.cast(n, 'float32'), -160, 130);
    const n1 = np.floor(mul(r(nf), c(0.5)));
    const scale = mul(core.cast(pow2(sub(nf, r(n1))), f64), core.cast(pow2(n1), f64));
    return core.cast(mul(p, scale), 'float32');
  }

  /** Correctly rounded a / b, as XLA divides (jax-js computes a * (1/b): off by 1 ULP on ~25% of inputs).
   *  idiv truncates the true quotient, which is exact once a is scaled by 2^k so |a/b| * 2^k >= 2^23 (every
   *  float there is an integer); k comes from the exponent of a * (1/b). Where a * 2^k or the quotient
   *  leaves the normal range, and for zero, infinite or NaN operands, a * (1/b) stays. Wasm only: on WebGPU
   *  (Metal) WGSL '/' is itself a reciprocal multiply. Kept small: jax-js inlines it into every consumer. */
  function div(a, b)
  {
    const q0 = np.multiply(r(a), core.reciprocal(r(b)));
    if (!core.idiv || isGpu(q0))
    {
      a.dispose?.();
      b.dispose?.();
      return q0;
    }
    const e = np.bitwiseAnd(np.bitwiseRightShift(core.bitcast(r(q0), 'int32'), i32(23)), i32(255));
    // k = 151 - biased exponent, as two halves so each 2^k half is a normal float
    const k = np.clip(np.subtract(i32(151), r(e)), -100, 100);
    const k1 = np.floorDivide(r(k), i32(2)), k2 = np.subtract(k, r(k1));
    const p2 = (n) => core.bitcast(np.bitwiseLeftShift(np.add(n, i32(127)), i32(23)), 'float32');
    const as = np.multiply(np.multiply(a, p2(r(k1))), p2(r(k2)));
    const t = core.idiv(r(as), b);
    const q = np.multiply(np.multiply(t, p2(np.negative(k1))), p2(np.negative(k2)));
    const ok = np.logicalAnd(np.logicalAnd(np.greaterEqual(r(e), i32(27)), np.lessEqual(e, i32(227))),
      np.logicalAnd(np.isfinite(r(as)), np.greaterEqual(np.abs(as), c(1.1754943508222875e-38))));
    return np.where(ok, q, q0);
  }

  return {
    exp, log, expm1, logistic, tanh, log1p, erfInv, atan2, pow, div,
    sin: (x) => sincos(x, false),
    cos: (x) => sincos(x, true),
  };
}

/** Replaces the transcendental rules of an ir-run.js rule table. */
function install(RULES, jax)
{
  const m = makeMath(jax);
  for (const k of ['exp', 'log', 'expm1', 'logistic', 'tanh', 'sin', 'cos', 'log1p'])
    RULES[k] = ([x]) => [m[k](x)];
  RULES.erf_inv = ([x]) => [m.erfInv(x)];
  RULES.atan2 = ([y, x]) => [m.atan2(y, x)];
  RULES.pow = ([x, y]) => [m.pow(x, y)];
  // which CPU's XLA the port matches: the FMA contractions and SIMD orders differ. x86 (the T4 reference runs)
  // unless XLA_CPU=arm or globalThis.__novamacXlaCpu = 'arm' (recordings made on Apple silicon)
  const xlaCpu = () => globalThis.__novamacXlaCpu ||
    (typeof process !== 'undefined' && process.env && process.env.XLA_CPU) || 'x86';
  const on64 = (v) => (typeof v.device === 'string' ? v.device : jax.defaultDevice()) !== 'webgpu';
  // x86 XLA hands a whole-array float sum of 4096..32768 elements to YNNPACK (sum_k1_fp32_avx512, read from
  // jaxlib 0.12.1): 16 lanes; each 256-element step adds 4 groups of 4 vectors, each group in order; 64-element
  // steps for the rest, then a zero-padded tail; a Kahan update of the running sum every 1024 elements; at the
  // end a halving tree over the lanes. 100% of jnp.sum on a Xeon 8259CL from 4096 to 32768 (notes/PARITY.md).
  // wasm only: WebGPU's relaxed math folds the Kahan step.
  const ynnSum = (x) =>
  {
    const np = jax.numpy, core = jax.core, n = x.shape[0];
    const big = Math.floor(n / 256), rest = n - 256 * big, full = Math.floor(rest / 64), nsm = Math.ceil(rest / 64);
    const cut = (a, lim) => core.shrink(a.ref, a.shape.map((d, j) => (lim[j] === undefined ? [0, d] : lim[j])));
    // [k, 4, 16] -> ((v0 + v1) + v2) + v3, [k, 16]
    const group = (a) =>
    {
      const v = [0, 1, 2, 3].map((q) => core.reshape(cut(a, [undefined, [q, q + 1]]), [a.shape[0], 16]));
      a.dispose?.();
      return np.add(np.add(np.add(v[0], v[1]), v[2]), v[3]);
    };
    const chunks = [];                       // [value [16], elements/4]
    if (big)
    {
      const X = core.reshape(core.shrink(x.ref, [[0, 256 * big]]), [big, 4, 64]);
      const g = [0, 1, 2, 3].map((j) => group(core.reshape(cut(X, [undefined, [j, j + 1]]), [big, 4, 16])));
      X.dispose?.();
      const B = np.add(np.add(np.add(g[0], g[1]), g[2]), g[3]);
      for (let i = 0; i < big; i++)
        chunks.push([core.reshape(cut(B, [[i, i + 1]]), [16]), 64]);
      B.dispose?.();
    }
    if (nsm)
    {
      let R = core.shrink(x.ref, [[256 * big, n]]);
      if (nsm * 64 > rest)
        R = np.concatenate([R, np.zeros([nsm * 64 - rest], { dtype: 'float32' })]);
      const T = group(core.reshape(R, [nsm, 4, 16]));
      for (let i = 0; i < nsm; i++)
        chunks.push([core.reshape(cut(T, [[i, i + 1]]), [16]), i < full ? 16 : 0]);
      T.dispose?.();
    }
    x.dispose?.();
    let s = np.zeros([16], { dtype: 'float32' }), c = np.zeros([16], { dtype: 'float32' }), blk = null, cnt = 0;
    const kahan = () =>
    {
      const y = np.subtract(blk, c), t = np.add(s.ref, y.ref);
      c = np.subtract(np.subtract(t.ref, s), y);
      s = t;
      blk = null;
    };
    for (const [v, k] of chunks)
    {
      blk = blk === null ? v : np.add(blk, v);
      cnt += k;
      if (k && cnt % 256 === 0)
        kahan();
    }
    let v = blk === null ? np.negative(c) : np.subtract(blk, c);
    v = np.add(s, v);
    for (let w = 8; w >= 1; w /= 2)
      v = np.add(core.shrink(v.ref, [[0, w]]), core.shrink(v, [[w, 2 * w]]));
    return core.reshape(v, []);
  };
  // XLA CPU's float sum order (measured on make_log_parts_lambda): a single trailing axis whose length is a
  // multiple of 8 is summed in 8 strided lanes, then the lanes by a halving tree; other sums are sequential,
  // which is jax-js's own order on wasm. Matches XLA bit for bit on wasm in every traced case.
  const sum0 = RULES.reduce_sum;
  RULES.reduce_sum = ([x], p) =>
  {
    const nd = x.ndim, n = x.shape[nd - 1];
    if (nd === 1 && p.axes.length === 1 && n >= 4096 && n <= 32768 && x.dtype === 'float32' && xlaCpu() === 'x86' &&
      on64(x) && globalThis.__novamacSumOrder !== false)
      return [ynnSum(x)];
    if (x.dtype !== 'float32' || p.axes.length !== 1 || p.axes[0] !== nd - 1 || n % 8 !== 0 || n < 16 ||
      globalThis.__novamacSumOrder === false)
      return sum0([x], p);
    const core = jax.core, np = jax.numpy;
    let acc = core.reduce(core.reshape(x, [...x.shape.slice(0, -1), n / 8, 8]), 'Add', [nd - 1]);
    const half = (a, lo, hi) => core.shrink(a, a.shape.map((d, i) => (i === nd - 1 ? [lo, hi] : [0, d])));
    for (let w = 4; w >= 1; w /= 2)
      acc = np.add(half(acc.ref, 0, w), half(acc, w, 2 * w));
    return [core.reshape(acc, x.shape.slice(0, -1))];
  };
  // XLA CPU fuses multiply-adds (FMA). Emulated on wasm in float64: x * y is exact there (48 bits), so
  // fma(x, y, z) = float32(x * y + z) up to a rare double rounding. WebGPU has no float64: plain ops stay.
  const core = jax.core, np = jax.numpy;
  const f64 = (v) => core.cast(v, 'float64');
  const fma = (x, y, z) => core.cast(np.add(np.multiply(f64(x), f64(y)), f64(z)), 'float32');
  // complex multiply, (a + bi)(c + di), as LLVM contracts it for the CPU that ran the reference (100% of
  // XLA's on the make_log_parts_lambda fft products, both): arm re = fma(-b, d, ac); x86 re = fma(a, c, -bd);
  // both im = fma(a, d, bc)
  RULES.__cmul = (x, y) =>
  {
    if (!on64(x.re) || globalThis.__novamacCmul === false)
      return null;
    const [a, b, cc, d] = [x.re, x.im, y.re, y.im];
    const re = xlaCpu() === 'arm' ? fma(np.negative(b.ref), d.ref, np.multiply(a.ref, cc.ref)) :
      fma(a.ref, cc.ref, np.negative(np.multiply(b.ref, d.ref)));
    return { re, im: fma(a, d, np.multiply(b, cc)) };
  };
  // conv with one input and one output feature, as XLA CPU computes it on Apple silicon (NEON; arm only): the window's
  // taps in row-major order go round-robin into 4 FMA lanes, the lanes are added pairwise ((0 + 1) + (2 + 3)),
  // then the leftover taps are FMA'd in order. Bit-exact on the 3 novamac convs (3x3, stride 2); other
  // shapes keep jax-js's own order. x86 XLA matched no sequential, lane or tree order (notes/PARITY.md).
  const conv0 = RULES.conv_general_dilated;
  RULES.conv_general_dilated = ([x, w], p) =>
  {
    const ident = (a) => a.every((v, i) => v === i);
    const dn = p.dimension_numbers;
    const plain = x.ndim === 4 && w.ndim === 4 && x.shape[1] === 1 && w.shape[0] === 1 && w.shape[1] === 1 &&
      p.feature_group_count === 1 && (p.batch_group_count ?? 1) === 1 && x.dtype === 'float32' &&
      p.padding.every(([lo, hi]) => lo === 0 && hi === 0) && p.lhs_dilation.every((v) => v === 1) &&
      p.rhs_dilation.every((v) => v === 1) && ident(dn.lhs_spec) && ident(dn.rhs_spec) && ident(dn.out_spec);
    if (!plain || !on64(x) || xlaCpu() !== 'arm' || globalThis.__novamacConvOrder === false)
      return conv0([x, w], p);
    const [N, , H, W] = x.shape, [, , KH, KW] = w.shape, [sh, sw] = p.window_strides;
    const Ho = Math.floor((H - KH) / sh) + 1, Wo = Math.floor((W - KW) / sw) + 1;
    const tap = (kh, kw) => core.reshape(RULES.slice([x.ref], { start_indices: [0, 0, kh, kw],
      limit_indices: [N, 1, kh + sh * (Ho - 1) + 1, kw + sw * (Wo - 1) + 1], strides: [1, 1, sh, sw] })[0], [N, 1, Ho, Wo]);
    const wt = (kh, kw) => core.reshape(core.shrink(w.ref, [[0, 1], [0, 1], [kh, kh + 1], [kw, kw + 1]]), [1, 1, 1, 1]);
    const taps = [];
    for (let kh = 0; kh < KH; kh++)
      for (let kw = 0; kw < KW; kw++)
        taps.push([kh, kw]);
    const nv = taps.length - (taps.length % 4);
    const lanes = [null, null, null, null];
    taps.slice(0, nv).forEach(([kh, kw], k) =>
    {
      const l = k % 4;
      lanes[l] = lanes[l] === null ? np.multiply(tap(kh, kw), wt(kh, kw)) : fma(tap(kh, kw), wt(kh, kw), lanes[l]);
    });
    let acc = nv ? np.add(np.add(lanes[0], lanes[1]), np.add(lanes[2], lanes[3])) : null;
    for (const [kh, kw] of taps.slice(nv))
      acc = acc === null ? np.multiply(tap(kh, kw), wt(kh, kw)) : fma(tap(kh, kw), wt(kh, kw), acc);
    x.dispose?.();
    w.dispose?.();
    return [acc];
  };
  // ---- body rewrites: what XLA's compiler does to a jaxpr before any float op runs (see notes/PARITY.md) ----
  // 1. Division (XLA's algebraic simplifier, measured on jax 0.12.1 CPU, 100% each): A / C with C a compile-time
  //    constant -> A * fround(1/C); (A / B) / C -> A / (B * C); A / (B / C) -> (A * C) / B; A / sqrt(B) ->
  //    A * rsqrt(B) = A * fround(1 / sqrt(B)); A / pow(B, C) -> A * pow(B, -C). Other divisions stay correctly
  //    rounded. Constants: literals, embedded consts (scalars or <= 1024 bytes: jax_embedded_constants_max_bytes;
  //    larger ones are hoisted to runtime arguments) and anything computed from constants alone (folded).
  // 2. Multiply-add contraction (LLVM, fp-contract on, in every fused loop): add(mul(x, y), z) -> fma(x, y, z),
  //    the first operand's product when both are products; arm: sub(z, mul(x, y)) -> fma(-x, y, z), sub(mul, z)
  //    stays; x86 (measured on the T4: a*b+c, c+a*b, a*b-c, c-a*b all 100% FMA): sub(mul(x, y), z) ->
  //    fma(x, y, -z), sub(z, mul) -> fma(-x, y, z), and only when the product has no other user.
  //    Off with globalThis.__novamacContract = false / __novamacDivRewrite = false.
  const prepOn = (k) => globalThis[k] !== false;
  RULES.__prepBody = (body) =>
  {
    if (!prepOn('__novamacContract') && !prepOn('__novamacDivRewrite'))
      return body;
    let n = 0;
    const fresh = (like) => ({ id: `${like.id}_r${n++}`, shape: like.shape, dtype: like.dtype });
    const def = new Map();
    const konst = new Set();
    const isK = (a) => typeof a !== 'string' || konst.has(a);
    for (const c of body.consts)
      if (!c.shape || c.shape.length === 0 || c.shape.reduce((x, y) => x * y, 1) * 4 <= 1024)
        konst.add(c.id);
    const eqns = [];
    const push = (e) =>
    {
      eqns.push(e);
      e.out.forEach((o) => def.set(o.id, e));
      if (e.in.every(isK) && !/^(rng|random|scan|while|cond|custom)/.test(e.prim))
        e.out.forEach((o) => konst.add(o.id));
    };
    const f32 = (o) => o && o.dtype === 'float32';
    function divide(A, D, out)
    {
      const dd = typeof D === 'string' ? def.get(D) : null;
      const da = typeof A === 'string' ? def.get(A) : null;
      if (isK(D))
      {
        const r = fresh(out);
        push({ prim: 'recip32', in: [D], out: [r], params: {} });
        return push({ prim: 'mul', in: [A, r.id], out: [out], params: {} });
      }
      if (da && da.prim === 'div' && f32(da.out[0]))
      {
        const m = fresh(out);
        push({ prim: 'mul', in: [da.in[1], D], out: [m], params: {} });
        return divide(da.in[0], m.id, out);
      }
      if (dd && dd.prim === 'div' && f32(dd.out[0]))
      {
        const m = fresh(out);
        push({ prim: 'mul', in: [A, dd.in[1]], out: [m], params: {} });
        return divide(m.id, dd.in[0], out);
      }
      if (dd && dd.prim === 'sqrt')
      {
        const r = fresh(out);
        push({ prim: 'recip32', in: [D], out: [r], params: {} });
        return push({ prim: 'mul', in: [A, r.id], out: [out], params: {} });
      }
      if (dd && dd.prim === 'pow' && f32(dd.out[0]))
      {
        const nc = fresh(out), pw = fresh(out);
        nc.shape = null;
        push({ prim: 'neg', in: [dd.in[1]], out: [{ ...nc, shape: undefined }], params: {} });
        push({ prim: 'pow', in: [dd.in[0], nc.id], out: [pw], params: {} });
        return push({ prim: 'mul', in: [A, pw.id], out: [out], params: {} });
      }
      return push({ prim: 'div', in: [A, D], out: [out], params: {} });
    }
    const x86 = xlaCpu() !== 'arm';
    // x86 LLVM fuses a product only into its single user (measured: (p + c) * p stays plain 100%); arm
    // contracts reused products too
    const uses = new Map();
    for (const e of body.eqns)
      for (const a of e.in)
        if (typeof a === 'string')
          uses.set(a, (uses.get(a) || 0) + 1);
    for (const o of body.outvars)
      if (typeof o === 'string')
        uses.set(o, (uses.get(o) || 0) + 1);
    const mulOf = (v) =>
    {
      const e = typeof v === 'string' ? def.get(v) : null;
      if (!e || !f32(e.out[0]) || (x86 && uses.get(v) !== 1 && globalThis.__novamacSingleUse !== false))
        return null;
      if (e.prim === 'mul')
        return { x: e.in[0], y: e.in[1], neg: false };
      if (e.prim === 'integer_pow' && e.params.y === 2)
        return { x: e.in[0], y: e.in[0], neg: false };
      if (e.prim === 'neg')
      {
        const m = mulOf(e.in[0]);
        return m && { ...m, neg: !m.neg };
      }
      return null;
    };
    for (const e of body.eqns)
    {
      const out = e.out[0];
      if (prepOn('__novamacDivRewrite') && e.prim === 'div' && f32(out))
      {
        divide(e.in[0], e.in[1], out);
        continue;
      }
      if (prepOn('__novamacContract') && (e.prim === 'add' || e.prim === 'sub') && f32(out))
      {
        const [u, v] = e.in;
        const mu = mulOf(u), mv = mulOf(v);
        let f = null;
        if (e.prim === 'add')
          f = mu ? { m: mu, z: v, nz: false } : (mv ? { m: mv, z: u, nz: false } : null);
        else if (x86)
          f = mu ? { m: mu, z: v, nz: true } : (mv ? { m: { ...mv, neg: !mv.neg }, z: u, nz: false } : null);
        else
          f = mv ? { m: { ...mv, neg: !mv.neg }, z: u, nz: false } : null;
        if (f)
        {
          push({ prim: 'fma32', in: [f.m.x, f.m.y, f.z], out: e.out, params: { nx: f.m.neg, nz: f.nz } });
          continue;
        }
      }
      push(e);
    }
    return { ...body, eqns };
  };
  RULES.fma32 = ([x, y, z], p) =>
  {
    if (p.nx)
      x = np.negative(x);
    if (p.nz)
      z = np.negative(z);
    if (!on64(x))
      return [np.add(np.multiply(x, y), z)];
    return [fma(x, y, z)];
  };
  // fround(1 / x), correctly rounded (float64 divide, one rounding); plain 1 / x where there is no float64
  RULES.recip32 = ([x]) => [on64(x) ? core.cast(np.divide(np.array(1, { dtype: 'float64' }), f64(x)), 'float32') :
    np.divide(np.array(1, { dtype: 'float32' }), x)];

  // XLA divides correctly rounded; jax-js computes a * (1/b). On wasm: one float64 divide, one rounding to
  // float32, which is correctly rounded for float32 operands (53 >= 2 * 24 + 2), with XLA's FTZ/DAZ on both
  // sides. Off with globalThis.__novamacDiv64 = false. EXACT_DIV=1 keeps the older idiv route (opt-in).
  const div0 = RULES.div;
  const FLT_MIN = 1.1754943508222875e-38;
  const ftz32 = (v) => (globalThis.__novamacFtz === false ? v :
    np.where(np.less(np.abs(v.ref), np.array(FLT_MIN, { dtype: 'float32' })), np.multiply(v.ref, np.array(0, { dtype: 'float32' })), v));
  RULES.div = ([x, y], p) =>
  {
    if (x.dtype !== 'float32' || y.dtype !== 'float32')
      return div0([x, y], p);
    if (typeof process !== 'undefined' && process.env && process.env.EXACT_DIV === '1')
      return [m.div(x, y)];
    if (!on64(x) || globalThis.__novamacDiv64 === false)
      return div0([x, y], p);
    return [ftz32(core.cast(np.divide(f64(ftz32(x)), f64(ftz32(y))), 'float32'))];
  };
  return m;
}

module.exports = { install, makeMath };
