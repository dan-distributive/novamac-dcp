// Deterministic scatter-add check: WebGPU vs wasm (sequential order) and run-to-run, novamac's shape
// (295936 updates -> 2x128x128, many collisions). Usage: node scatter-test.js <bundle> [reps]
const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
(async () => {
  const dawn = require(DAWN); Object.assign(globalThis, dawn.globals || {});
  Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  const { jax } = require(process.argv[2]); await jax.init();
  const np = jax.numpy, core = jax.core, R = Number(process.argv[3] || 10);
  const U = [2, 8, 136, 136], N = 2 * 8 * 136 * 136;
  let seed = 7; const rnd = () => ((seed = Math.imul(seed, 1103515245) + 12345 >>> 0) / 2 ** 32);
  const up = Float32Array.from({ length: N }, () => (rnd() - 0.5) * 2 ** Math.floor(rnd() * 12));
  const i0 = Int32Array.from({ length: N }, (_, g) => Math.floor(g / (N / 2)));
  const i1 = Int32Array.from({ length: N }, () => Math.floor(rnd() * 132) - 2);   // some out of range
  const i2 = Int32Array.from({ length: N }, () => Math.floor(rnd() * 132) - 2);
  const run = async (dev, jit) => {
    jax.defaultDevice(dev);
    const f = (u, a, b, c) => core.scatter(u, [a, b, c], { op: 'add', shape: [2, 128, 128], axis: [0, 1, 2], outDim: 0, uniqueIndices: false });
    const g = jit ? jax.jit(f) : f;
    const mk = (d, t) => core.reshape(np.array(d, { dtype: t }), U);
    return g(mk(up, 'float32'), mk(i0, 'int32'), mk(i1, 'int32'), mk(i2, 'int32')).data();
  };
  const ref = await run('wasm', false);
  const hash = (v) => { const u = new Uint8Array(v.buffer, v.byteOffset, v.byteLength); let h = 0x811c9dc5; for (const b of u) h = Math.imul(h ^ b, 0x01000193); return (h >>> 0).toString(16); };
  for (const jit of [false, true]) {
    const seen = new Map(); let same = 0, t0 = Date.now();
    for (let r = 0; r < R; r++) {
      const v = await run('webgpu', jit); const h = hash(v); seen.set(h, (seen.get(h) || 0) + 1);
      if (r === 0) for (let i = 0; i < v.length; i++) if (v[i] === ref[i]) same++;
    }
    console.log(`webgpu ${jit ? 'jit ' : 'eager'}: ${seen.size} distinct of ${R}; vs wasm ${(100 * same / ref.length).toFixed(2)}% identical; ${((Date.now() - t0) / R).toFixed(1)} ms/run`);
  }
})().catch((e) => { console.error(e); process.exit(1); });
