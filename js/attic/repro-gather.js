'use strict';
// minimal: x[b, i, j] gathered at per-batch (i, j) pairs, eager vs jit
const bundle = process.argv[2] || './jax-js-dcp.js';
(async () => {
  const { jax } = require(bundle);
  await jax.init(); jax.defaultDevice(process.argv[3] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const B = 8, H = 16, N = 256;
  const xv = Float32Array.from({ length: B * H * H }, (_, i) => Math.sin(i));
  const iv = Int32Array.from({ length: B * N * 2 }, (_, i) => (i * 7 + 3) % H);
  const f = (x, idx) => {
    const b = np.broadcastTo(np.arange(B, undefined, undefined, { dtype: 'int32' }).reshape([B, 1]), [B, N]);
    const i0 = core.reshape(core.shrink(idx.ref, [[0, B], [0, N], [0, 1]]), [B, N]);
    const i1 = core.reshape(core.shrink(idx, [[0, B], [0, N], [1, 2]]), [B, N]);
    return core.gather(x, [b, i0, i1], [0, 1, 2], 0);
  };
  const mk = () => [np.array(xv).reshape([B, H, H]), np.array(iv, { dtype: 'int32' }).reshape([B, N, 2])];
  const e = await f(...mk()).data();
  const j = await jax.jit(f)(...mk()).data();
  let bad = 0; for (let k = 0; k < e.length; k++) bad += Math.abs(e[k] - j[k]) > 1e-6;
  // ground truth in plain JS
  let badTruth = 0;
  for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) {
    const t = xv[b * H * H + iv[(b * N + n) * 2] * H + iv[(b * N + n) * 2 + 1]];
    badTruth += Math.abs(e[b * N + n] - t) > 1e-6;
  }
  console.log(bundle.split('/').pop(), 'eager-vs-truth bad', badTruth, '| jit-vs-eager bad', bad, 'of', e.length);
})();
