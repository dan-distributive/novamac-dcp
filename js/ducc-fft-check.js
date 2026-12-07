/**
 * @file    ducc-fft-check.js
 *          Bit comparison of ducc-fft.js (under jax.jit, as the kernels run) with XLA's rfft2 / irfft2 test
 *          vectors from tools/fft_vectors.py, on wasm or WebGPU.
 *          Usage: XLA_CPU=arm DUCC_THREADS=<the vector machine's cores> node ducc-fft-check.js <vector dir> [wasm|webgpu]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';

(async () =>
{
  const [dir, device = 'wasm'] = process.argv.slice(2);
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  }
  const { jax } = require('./jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const np = jax.numpy;
  const RULES = { fft: () => { throw new Error('ducc-fft declined a case (fallback)'); }, complex: ([a, b]) => [{ re: a, im: b }] };
  require('./ducc-fft').install(RULES, jax);
  const meta = JSON.parse(fs.readFileSync(path.join(dir, 'vec.json')));
  const f32 = (name) =>
  {
    const b = fs.readFileSync(path.join(dir, name));
    return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  };
  const exact = (a, b) =>
  {
    const x = new Uint32Array(Float32Array.from(a).buffer), y = new Uint32Array(b.buffer);
    let m = 0;
    for (let i = 0; i < x.length; i++)
      m += x[i] === y[i];
    return `${(100 * m / x.length).toFixed(2)}%`;
  };
  console.log(`ducc-fft vs XLA (vectors from a ${meta.cpu_count}-core machine), ${device}, jit: bit-identical share`);
  for (const { N, L, base } of meta.cases)
  {
    const nh = N / 2 + 1;
    const fwd = jax.jit((x) => { const [o] = RULES.fft([x], { fft_type: 2, fft_lengths: [N, N] }); return [o.re, o.im]; });
    const inv = jax.jit((re, im) => RULES.fft([{ re, im, dispose() { re.dispose(); im.dispose(); } }], { fft_type: 3, fft_lengths: [N, N] })[0]);
    const [a, b] = fwd(np.array(f32(`${base}_X.bin`), { dtype: 'float32' }).reshape([L, N, N]));
    const o = inv(np.array(f32(`${base}_Zr.bin`), { dtype: 'float32' }).reshape([L, N, nh]),
      np.array(f32(`${base}_Zi.bin`), { dtype: 'float32' }).reshape([L, N, nh]));
    console.log(`  ${N}x${N} batch ${String(L).padStart(2)}: rfft2 re ${exact(await a.data(), f32(`${base}_Fr.bin`))}`
      + ` im ${exact(await b.data(), f32(`${base}_Fi.bin`))}, irfft2 ${exact(await o.data(), f32(`${base}_I.bin`))}`);
  }
  process.exit(0);
})().catch((e) => { console.error(e); process.exit(1); });
