'use strict';
// jax-js jit bug repro (pure jax-js, no novamac): window = gather(x, start = concat(const, runtime)), then a
// batched point gather from the window. eager is right; jit is wrong.
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(process.argv[2] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const B = 8, A = 24, H = 16, N = 256, C0 = 4;
  const RUNTIME_OFF = Number(process.argv[3] ?? 4);
  const xv = Float32Array.from({ length: B * A * A }, (_, i) => Math.sin(i * 0.37));
  const iv = Int32Array.from({ length: B * N * 2 }, (_, i) => (i * 7 + 3) % H);
  const io = (n, ax, r) => np.arange(n, undefined, undefined, { dtype: 'int32' }).reshape(Array.from({ length: r }, (_, i) => (i === ax ? n : 1)));
  const f = (x, off1, idx) => {
    const off = np.concatenate([np.array([C0], { dtype: 'int32' }), off1], 0);
    const s0 = np.clip(core.reshape(core.shrink(off.ref, [[0, 1]]), [1, 1, 1]), 0, A - H);
    const s1 = np.clip(core.reshape(core.shrink(off, [[1, 2]]), [1, 1, 1]), 0, A - H);
    const full = [B, H, H];
    const win = core.gather(x, [np.broadcastTo(io(B, 0, 3), full), np.broadcastTo(np.add(s0, io(H, 1, 3)), full),
      np.broadcastTo(np.add(s1, io(H, 2, 3)), full)], [0, 1, 2], 0);
    const b = np.broadcastTo(io(B, 0, 2), [B, N]);
    const i0 = core.reshape(core.shrink(idx.ref, [[0, B], [0, N], [0, 1]]), [B, N]);
    const i1 = core.reshape(core.shrink(idx, [[0, B], [0, N], [1, 2]]), [B, N]);
    return core.gather(win, [b, i0, i1], [0, 1, 2], 0);
  };
  const mk = () => [np.array(xv).reshape([B, A, A]), np.array([RUNTIME_OFF], { dtype: 'int32' }), np.array(iv, { dtype: 'int32' }).reshape([B, N, 2])];
  const e = await f(...mk()).data();
  const j = await jax.jit(f)(...mk()).data();
  let be = 0, bj = 0;
  for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) {
    const t = xv[b * A * A + (C0 + iv[(b * N + n) * 2]) * A + RUNTIME_OFF + iv[(b * N + n) * 2 + 1]];
    be += Math.abs(e[b * N + n] - t) > 1e-6; bj += Math.abs(j[b * N + n] - t) > 1e-6;
  }
  console.log((process.env.JAXJS_BUNDLE || 'patched').split('/').pop(), process.argv[2] || 'cpu', 'eager wrong', be, '| jit wrong', bj, 'of', B * N);
})();
