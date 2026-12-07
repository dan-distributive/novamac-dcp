/**
 * @file    repro-wgsl-contract.js
 *          Dawn's Metal backend compiles jitted (fused) WGSL with `#pragma METAL fp math_mode(relaxed)`: a*b + c
 *          becomes an FMA, (a+b) - a becomes b, three-term sums are reassociated. Each case is compared with
 *          the IEEE float32 result of the same op sequence; eager kernels (one op each) are exact.
 *          A literal 1 does not keep a product apart; a ones buffer does here, but not once jax-js moves a
 *          constant factor past it (K*x*ones -> (x*ones)*K, seen in the radix-5 pass). An integer xor with a
 *          zeros buffer holds in both (ducc-fft.js uses it). Usage: node repro-wgsl-contract.js
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const dawn = require(process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node');
const gpu = dawn.create([]);
Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true });
Object.assign(globalThis, dawn.globals || {});
const { jax } = require('./jax-js-dcp');
const np = jax.numpy, core = jax.core;
(async () => {
  await jax.init(); jax.defaultDevice('webgpu');
  const n = 1 << 16, F = Math.fround;
  const r = () => Float32Array.from({ length: n }, () => F((Math.random() - 0.5) * 4));
  const A = r(), B = r(), C = r(), D = r();
  const mk = (v) => np.array(v, { dtype: 'float32' });
  const blk = (p) => np.multiply(p, np.ones([n], { dtype: 'float32' }));
  const K = F(0.70710678);
  const cases = {
    'a*b+c': [(a, b, c, d) => np.add(np.multiply(a, b), c), (i) => F(F(A[i] * B[i]) + C[i])],
    'xor0(a*b)+c': [(a, b, c, d) => np.add(core.bitcast(np.bitwiseXor(core.bitcast(np.multiply(a, b), 'int32'), np.zeros([n], { dtype: 'int32' })), 'float32'), c), (i) => F(F(A[i] * B[i]) + C[i])],
    'blk(a*b)+c': [(a, b, c, d) => np.add(blk(np.multiply(a, b)), c), (i) => F(F(A[i] * B[i]) + C[i])],
    '(a+b)+c': [(a, b, c, d) => np.add(np.add(a, b), c), (i) => F(F(A[i] + B[i]) + C[i])],
    '(a+b)-a': [(a, b, c, d) => np.subtract(np.add(a.ref, b), a), (i) => F(F(A[i] + B[i]) - A[i])],
    'K*(a+b)': [(a, b, c, d) => np.multiply(np.array(K, { dtype: 'float32' }), np.add(a, b)), (i) => F(K * F(A[i] + B[i]))],
    'blk(K*(a+b))+c': [(a, b, c, d) => np.add(blk(np.multiply(np.array(K, { dtype: 'float32' }), np.add(a, b))), c), (i) => F(F(K * F(A[i] + B[i])) + C[i])],
    'blk(a*b)-blk(c*d)': [(a, b, c, d) => np.subtract(blk(np.multiply(a, b)), blk(np.multiply(c, d))), (i) => F(F(A[i] * B[i]) - F(C[i] * D[i]))],
    'neg(blk(a*b))+c': [(a, b, c, d) => np.add(np.negative(blk(np.multiply(a, b))), c), (i) => F(-F(A[i] * B[i]) + C[i])],
    '(a+b)+(c+d) - (a+b)': [(a, b, c, d) => { const s = np.add(a.ref, b.ref); return np.subtract(np.add(s.ref, np.add(c, d)), s); }, (i) => F(F(F(A[i] + B[i]) + F(C[i] + D[i])) - F(A[i] + B[i]))],
  };
  for (const [nm, [fn, ref]] of Object.entries(cases)) {
    const o = await jax.jit(fn)(mk(A), mk(B), mk(C), mk(D)).data();
    let p = 0;
    for (let i = 0; i < n; i++) p += Object.is(o[i], ref(i));
    console.log(nm.padEnd(22), (p / n).toFixed(4));
  }
  process.exit(0);
})();
