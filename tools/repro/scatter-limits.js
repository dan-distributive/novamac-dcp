/**
 * @file    scatter-limits.js
 *          Regression test for jax-js-dcp scatter-det on WebGPU: every novamac scatter shape, including a float
 *          scatter-add with 4 index arrays, compiles with no WebGPU error and matches wasm, with the device's
 *          storage-buffer limit clamped to LIMIT (default: the adapter's). At 8 or more, scatter-det is used and
 *          must be bit-identical to wasm; below its 7-buffer need, the atomic fallback is used (close, not exact).
 *          Usage: [LIMIT=8] [MAXBUF=6] node scatter-limits.js <jax-js bundle>   (MAXBUF: __jaxScatterMaxBuffers)
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-08
 */
const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
(async () => {
  const dawn = require(DAWN); Object.assign(globalThis, dawn.globals || {});
  const gpu = dawn.create([]), LIMIT = Number(process.env.LIMIT) || null;
  if (process.env.MAXBUF) globalThis.__jaxScatterMaxBuffers = Number(process.env.MAXBUF);
  const reqAdapter = gpu.requestAdapter.bind(gpu);
  gpu.requestAdapter = async (o) => {
    const a = await reqAdapter(o);
    const reqDevice = a.requestDevice.bind(a);
    a.requestDevice = async (d = {}) => (globalThis.__testDevice = await reqDevice(LIMIT ? { ...d, requiredLimits: { ...(d.requiredLimits || {}), maxStorageBuffersPerShaderStage: LIMIT } } : d));
    return a;
  };
  Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true });
  let errors = 0;
  const err0 = console.error; console.error = (...a) => { errors++; err0(...a); };
  const { jax } = require(process.argv[2]); await jax.init();
  const np = jax.numpy, core = jax.core;
  const shapes = [[[2, 8, 576], [2, 16, 16]], [[2, 67], [2, 323]], [[2, 8, 1156], [2, 8, 9, 9]], [[8, 1156], [8, 9, 9]],
    [[8, 576], [16, 16]], [[11], [323]], [[2, 11], [2, 8]], [[11], [8]], [[2, 8, 4356], [2, 8, 9, 9]], [[3000], [2, 3, 2, 3, 2, 3]]];   // last: 6 index arrays (9 buffers: fallback at limit 8)
  let seed = 5, bad = 0; const rnd = () => ((seed = Math.imul(seed, 1103515245) + 12345 >>> 0) / 2 ** 32);
  for (const [U, O] of shapes) {
    const N = U.reduce((a, b) => a * b, 1);
    const up = Float32Array.from({ length: N }, () => rnd() - 0.5);
    const ix = O.map((d) => Int32Array.from({ length: N }, () => Math.floor(rnd() * d)));
    const run = async (dev) => { jax.defaultDevice(dev); const mk = (a, t) => core.reshape(np.array(a, { dtype: t }), U);
      return core.scatter(mk(up, 'float32'), ix.map((a) => mk(a, 'int32')), { op: 'add', shape: O, axis: O.map((_, i) => i), outDim: 0, uniqueIndices: false }).data(); };
    const w = await run('wasm');
    let g; try { g = await run('webgpu'); } catch (e) { console.log(`${JSON.stringify(U)} -> ${JSON.stringify(O)} THREW ${e.message.slice(0, 120)}`); bad++; continue; }
    await new Promise((r) => setTimeout(r, 200));
    let same = 0, maxAbs = 0, scale = 0;
    for (let i = 0; i < w.length; i++) { if (w[i] === g[i]) same++; maxAbs = Math.max(maxAbs, Math.abs(g[i] - w[i])); scale = Math.max(scale, Math.abs(w[i])); }
    const maxRel = maxAbs / Math.max(scale, 1e-30);   // relative to the output's scale (an unordered float sum)
    const det = O.length + 4 <= Math.min(globalThis.__testDevice.limits.maxStorageBuffersPerShaderStage, globalThis.__jaxScatterMaxBuffers ?? Infinity);   // scatter-det fits: updates + indices + output + 2 scratch
    const ok = det ? same === w.length : maxRel < 1e-4;
    if (!ok) bad++;
    console.log(`${JSON.stringify(U)} -> ${JSON.stringify(O)}: ${(100 * same / w.length).toFixed(1)}% identical, max err / scale ${maxRel.toExponential(1)} (${det ? 'scatter-det' : 'atomic fallback'}) ${ok ? 'ok' : 'FAIL'}`);
  }
  console.log(`limit ${LIMIT || 'adapter'} (device ${globalThis.__testDevice.limits.maxStorageBuffersPerShaderStage}): ${bad} failed, ${errors} WebGPU errors`);
  process.exit(bad || errors ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });
