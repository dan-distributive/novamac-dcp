'use strict';
// jax-js jit: concatenate([constant, runtime]) then slice the parts back out
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(process.argv[2] || 'cpu');
  const np = jax.numpy, core = jax.core;
  const tests = {
    'slice parts, return both': (r) => {
      const c = np.concatenate([np.array([7], { dtype: 'int32' }), r], 0);
      return np.concatenate([core.shrink(c.ref, [[0, 1]]), core.shrink(c, [[1, 2]])], 0);
    },
    'part 1 + arange(3)': (r) => {
      const c = np.concatenate([np.array([7], { dtype: 'int32' }), r], 0);
      return np.add(core.reshape(core.shrink(c, [[1, 2]]), [1]), np.arange(3, undefined, undefined, { dtype: 'int32' }));
    },
    'part 0 + arange(3)': (r) => {
      const c = np.concatenate([np.array([7], { dtype: 'int32' }), r], 0);
      return np.add(core.reshape(core.shrink(c, [[0, 1]]), [1]), np.arange(3, undefined, undefined, { dtype: 'int32' }));
    },
    'gather with part 0 as start': (r) => {
      const c = np.concatenate([np.array([2], { dtype: 'int32' }), r], 0);
      const x = np.arange(10, undefined, undefined, { dtype: 'float32' });
      const idx = np.add(core.reshape(core.shrink(c, [[0, 1]]), [1]), np.arange(3, undefined, undefined, { dtype: 'int32' }));
      return core.gather(x, [idx], [0], 0);
    },
  };
  for (const [k, f] of Object.entries(tests)) {
    const mk = () => [np.array([5], { dtype: 'int32' })];
    const e = Array.from(await f(...mk()).data()), j = Array.from(await jax.jit(f)(...mk()).data());
    console.log(k.padEnd(28), 'eager', JSON.stringify(e), 'jit', JSON.stringify(j), JSON.stringify(e) === JSON.stringify(j) ? 'ok' : 'DIFFER');
  }
})();
