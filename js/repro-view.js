'use strict';
// does a routine (scatter / gather) honour a view's offset? split(x)[1] fed straight into scatter/gather.
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(process.argv[2] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const n = 16;
  const xv = Float32Array.from({ length: 3 * n * n }, (_, i) => i);
  const io = (m, ax) => np.broadcastTo(np.arange(m, undefined, undefined, { dtype: 'int32' }).reshape(ax === 0 ? [m, 1] : [1, m]), [n, n]);
  const pick = (which) => {
    const parts = core.split(np.array(xv).reshape([3, n, n]), 0, [1, 1, 1]);
    const u = core.reshape(parts[which], [n, n]);
    parts.forEach((p, i) => { if (i !== which) p.dispose(); });
    return u;
  };
  for (const which of [0, 1, 2]) {
    const s = await core.scatter(pick(which), [io(n, 0), io(n, 1)], { op: 'add', shape: [n, n], axis: [0, 1], outDim: 0, uniqueIndices: true }).data();
    const g = await core.gather(pick(which), [io(n, 0), io(n, 1)], [0, 1], 0).data();
    const want = which * n * n;
    console.log(`split part ${which}: scatter first ${s[0]} gather first ${g[0]} want ${want}`);
  }
})();
