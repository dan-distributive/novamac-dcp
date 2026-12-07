/**
 * @file    accurate-math.js
 *          Float32 transcendentals for ir-run.js, about 1 ULP like XLA's, built from basic jax-js ops so
 *          they behave the same on wasm and WebGPU. jax-js's own exp/log/sin/cos are 30 to 5,000 ULP off
 *          on parts of the range (notes/op-sweep-*.txt): the dominant per-op parity defect. Algorithms
 *          are Cephes single precision (Moshier): Cody-Waite range reduction with split constants, then
 *          minimax polynomials; exponents built from bits, so scaling by 2^k is exact.
 *          install(RULES, jax) replaces the rules for exp, log, log1p, expm1, logistic, tanh, sin, cos,
 *          erf_inv (XLA's formulation) and atan2.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';

const C2_PIO4 = Math.fround(Math.PI / 4 - 0.785400390625);

function makeMath(jax)
{
  const np = jax.numpy, core = jax.core;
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

  /** Cephes expf: |rel err| < 1.2 ULP over [-87.3, 88.7]; inf above, 0 (via subnormal scaling) below */
  function exp(x)
  {
    const xc = np.clip(r(x), -103.5, 88.75);
    const k = np.round(mul(r(xc), c(1.44269504088896341)));
    const z = sub(sub(xc, mul(r(k), c(0.693359375))), mul(r(k), c(-2.12194440e-4)));
    const zz = mul(r(z), r(z));
    const p = add(add(mul(horner(r(z), [1.9875691500E-4, 1.3981999507E-3, 8.3334519073E-3, 4.1665795894E-2,
      1.6666665459E-1, 5.0000001201E-1]), zz), z), c(1));
    // scale by 2^k in two exact steps so k down to -150 reaches the subnormals
    const k1 = np.floor(mul(r(k), c(0.5)));
    const y = mul(mul(p, pow2(r(k1))), pow2(sub(k, k1)));
    const big = np.greater(r(x), c(88.72283935546875));
    const res = np.where(big, c(Infinity), y);
    return np.where(np.isnan(r(x)), x, res);
  }

  /** Cephes logf: |rel err| < 1 ULP; subnormals pre-scaled; 0 -> -inf, negative -> NaN, inf -> inf */
  function log(x)
  {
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
  const logistic = (x) => np.divide(c(1), add(c(1), exp(np.negative(x))));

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

  /** Cephes sinf/cosf reduction: octant j of |x| * 4/pi, z = |x| - j * pi/4 in three exact parts.
   *  Accurate to ~1 ULP for |x| up to ~3000 (the novamac angles are small). */
  function reduce(x)
  {
    const a = np.abs(x);
    let j = np.floor(mul(r(a), c(1.27323954473516)));
    // odd octants round up to the next even one (Cephes), so z is in [-pi/4, pi/4]
    j = add(r(j), core.cast(np.bitwiseAnd(core.cast(j, 'int32'), np.array(1, { dtype: 'int32' })), 'float32'));
    // two-term Cody-Waite: Dawn's WGSL compile reassociates a three-term subtraction chain (folds j*C3 into
    // j*C1, an ulp of the high part) but keeps two; C1 has 12 bits so j*C1 is exact for j < 4096
    const z = sub(sub(a, mul(r(j), c(0.785400390625))), mul(r(j), c(C2_PIO4)));
    const oct = np.bitwiseAnd(core.cast(j, 'int32'), np.array(7, { dtype: 'int32' }));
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

  return {
    exp, log, expm1, logistic, tanh, log1p, erfInv, atan2,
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
  return m;
}

module.exports = { install, makeMath };
