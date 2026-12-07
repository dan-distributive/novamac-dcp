'use strict';
// gather of a gather: inner start indices are compile-time constants; eager vs jit vs plain-JS truth
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(process.argv[2] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const B = 8, H = 16, A = 24, N = 256, OFF0 = 4, OFF1 = 2;
  const xv = Float32Array.from({ length: B * A * A }, (_, i) => Math.sin(i * 0.37));
  const iv = Int32Array.from({ length: B * N * 2 }, (_, i) => (i * 7 + 3) % H);
  const io = (n, ax, r) => np.arange(n, undefined, undefined, { dtype: 'int32' }).reshape(Array.from({ length: r }, (_, i) => (i === ax ? n : 1)));
  const f = (x, idx) => {
    const off = np.array([OFF0, OFF1], { dtype: 'int32' });            // constant inside the trace
    const o0 = core.reshape(core.shrink(off.ref, [[0, 1]]), [1, 1, 1]);
    const o1 = core.reshape(core.shrink(off, [[1, 2]]), [1, 1, 1]);
    const full = [B, H, H];
    const g1 = core.gather(x, [np.broadcastTo(io(B, 0, 3), full), np.broadcastTo(np.add(o0, io(H, 1, 3)), full),
      np.broadcastTo(np.add(o1, io(H, 2, 3)), full)], [0, 1, 2], 0);        // x[:, 4:20, 2:18]
    const b = np.broadcastTo(io(B, 0, 2), [B, N]);
    const i0 = core.reshape(core.shrink(idx.ref, [[0, B], [0, N], [0, 1]]), [B, N]);
    const i1 = core.reshape(core.shrink(idx, [[0, B], [0, N], [1, 2]]), [B, N]);
    return core.gather(g1, [b, i0, i1], [0, 1, 2], 0);
  };
  const mk = () => [np.array(xv).reshape([B, A, A]), np.array(iv, { dtype: 'int32' }).reshape([B, N, 2])];
  const e = await f(...mk()).data();
  const j = await jax.jit(f)(...mk()).data();
  let be = 0, bj = 0;
  for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) {
    const t = xv[b * A * A + (OFF0 + iv[(b * N + n) * 2]) * A + OFF1 + iv[(b * N + n) * 2 + 1]];
    be += Math.abs(e[b * N + n] - t) > 1e-6; bj += Math.abs(j[b * N + n] - t) > 1e-6;
  }
  console.log((process.env.JAXJS_BUNDLE || 'patched').split('/').pop(), process.argv[2] || 'cpu', 'eager wrong', be, '| jit wrong', bj, 'of', B * N);
})();
