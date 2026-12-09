/**
 * @file    fft-gpu-accuracy.js
 *          jax-js FFT on WebGPU against a float64 DFT: max error in float32 eps of the output scale, and time per
 *          batched call under jit, for the FFT sizes novamac uses. Usage: node fft-gpu-accuracy.js <jax-js bundle>
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-09
 */
const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
(async () => {
  const dawn = require(DAWN); Object.assign(globalThis, dawn.globals || {});
  Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  const { jax } = require(process.argv[2]); await jax.init(); jax.defaultDevice('webgpu');
  const np = jax.numpy, B = 16, EPS = 2 ** -23;
  let seed = 9; const rnd = () => ((seed = Math.imul(seed, 1103515245) + 12345 >>> 0) / 2 ** 32 - 0.5);
  for (const n of [24, 40, 69, 136, 256]) {
    const x = Float32Array.from({ length: B * n }, rnd);
    const f = jax.jit((a) => { const r = np.fft.fft({ real: a, imag: np.zeros(a.shape, { dtype: 'float32' }) }); return [r.real, r.imag]; });
    const run = async () => { const [r, i] = f(np.array(x).reshape([B, n])); return [await r.data(), await i.data()]; };
    const [XR, XI] = await run();
    // float64 reference DFT
    let worst = 0;
    for (let b = 0; b < B; b++) {
      let scale = 0; const ref = [];
      for (let k = 0; k < n; k++) {
        let sr = 0, si = 0;
        for (let t = 0; t < n; t++) { const a = -2 * Math.PI * k * t / n; sr += x[b * n + t] * Math.cos(a); si += x[b * n + t] * Math.sin(a); }
        ref.push([sr, si]); scale = Math.max(scale, Math.hypot(sr, si));
      }
      for (let k = 0; k < n; k++) {
        worst = Math.max(worst, Math.abs(XR[b * n + k] - ref[k][0]) / scale / EPS, Math.abs(XI[b * n + k] - ref[k][1]) / scale / EPS);
      }
    }
    const t0 = performance.now(); for (let i = 0; i < 50; i++) await run();
    console.log(`n=${String(n).padStart(4)}: max error ${worst.toFixed(1).padStart(7)} eps of output scale, ${((performance.now() - t0) / 50).toFixed(2)} ms per call (${B} batches, incl. upload/readback)`);
  }
})().catch((e) => { console.error(e); process.exit(1); });
