'use strict';
// jax-js jit miscompile, minimal: gather -> gather where the second gather's index arrays carry trailing size-1 dims.
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(process.argv[2] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const B = 8, A = 24, H = 16, N = 256, OFF = 4, TRAIL = Number(process.argv[3] ?? 3);
  const xv = Float32Array.from({ length: B * A * A }, (_, i) => Math.sin(i * 0.37));
  const iv = Int32Array.from({ length: B * N * 2 }, (_, i) => (i * 7 + 3) % H);
  const io = (n, ax, r) => np.arange(n, undefined, undefined, { dtype: 'int32' }).reshape(Array.from({ length: r }, (_, i) => (i === ax ? n : 1)));
  const f = (x, idx) => {
    const full = [B, H, H];
    const win = core.gather(x, [np.broadcastTo(io(B, 0, 3), full), np.broadcastTo(np.add(io(H, 1, 3), OFF), full),
      np.broadcastTo(np.add(io(H, 2, 3), OFF), full)], [0, 1, 2], 0);          // x[:, 4:20, 4:20]
    const ones = Array(TRAIL).fill(1);
    const shp = [B, N, ...ones];
    const b = np.broadcastTo(np.arange(B, undefined, undefined, { dtype: 'int32' }).reshape([B, 1, ...ones]), shp);
    const i0 = core.reshape(core.shrink(idx.ref, [[0, B], [0, N], [0, 1]]), shp);
    const i1 = core.reshape(core.shrink(idx, [[0, B], [0, N], [1, 2]]), shp);
    return core.reshape(core.gather(win, [b, i0, i1], [0, 1, 2], 0), [B, N]);
  };
  const mk = () => [np.array(xv).reshape([B, A, A]), np.array(iv, { dtype: 'int32' }).reshape([B, N, 2])];
  const e = await f(...mk()).data();
  const j = await jax.jit(f)(...mk()).data();
  let be = 0, bj = 0;
  for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) {
    const t = xv[b * A * A + (OFF + iv[(b * N + n) * 2]) * A + OFF + iv[(b * N + n) * 2 + 1]];
    be += Math.abs(e[b * N + n] - t) > 1e-6; bj += Math.abs(j[b * N + n] - t) > 1e-6;
  }
  console.log(`trailing size-1 dims ${TRAIL}: eager wrong ${be} | jit wrong ${bj} of ${B * N}`);
})();
