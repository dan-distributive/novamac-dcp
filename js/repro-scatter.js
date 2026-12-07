'use strict';
// jax-js: core.scatter reads the wrong data when its updates are a view. Which views, and what forces a copy?
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(process.argv[2] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const n = 16;
  const xv = Float32Array.from({ length: 3 * n * n }, (_, i) => i);
  const io = (m, ax) => np.broadcastTo(np.arange(m, undefined, undefined, { dtype: 'int32' }).reshape(ax === 0 ? [m, 1] : [1, m]), [n, n]);
  const X = () => np.array(xv).reshape([3, n, n]);
  const variants = {
    'split[0]': () => core.reshape(core.split(X(), 0, [1, 1, 1])[0], [n, n]),
    'shrink[0]': () => core.reshape(core.shrink(X(), [[0, 1], [0, n], [0, n]]), [n, n]),
    'shrink[1]': () => core.reshape(core.shrink(X(), [[1, 2], [0, n], [0, n]]), [n, n]),
    'shrink[1]*1': () => np.multiply(core.reshape(core.shrink(X(), [[1, 2], [0, n], [0, n]]), [n, n]), 1),
    'shrink[1]+0': () => np.add(core.reshape(core.shrink(X(), [[1, 2], [0, n], [0, n]]), [n, n]), 0),
    'shrink[0]*1': () => np.multiply(core.reshape(core.shrink(X(), [[0, 1], [0, n], [0, n]]), [n, n]), 1),
    'shrink[0]+0': () => np.add(core.reshape(core.shrink(X(), [[0, 1], [0, n], [0, n]]), [n, n]), 0),
    'transpose': () => core.transpose(core.reshape(core.shrink(X(), [[1, 2], [0, n], [0, n]]), [n, n]), [1, 0]),
  };
  const want = { 'shrink[0]*1': 0, 'shrink[0]+0': 0, 'split[0]': 0, 'shrink[0]': 0, 'shrink[1]': 256, 'shrink[1]*1': 256, 'shrink[1]+0': 256, transpose: 256 };
  for (const [k, mk] of Object.entries(variants)) {
    const s = await core.scatter(mk(), [io(n, 0), io(n, 1)], { op: 'add', shape: [n, n], axis: [0, 1], outDim: 0, uniqueIndices: true }).data();
    const sj = await jax.jit(() => core.scatter(mk(), [io(n, 0), io(n, 1)], { op: 'add', shape: [n, n], axis: [0, 1], outDim: 0, uniqueIndices: true }))().data();
    console.log(k.padEnd(12), 'eager', s[0], 'jit', sj[0], 'want', want[k], s[0] === want[k] && sj[0] === want[k] ? 'ok' : 'WRONG');
  }
})();
