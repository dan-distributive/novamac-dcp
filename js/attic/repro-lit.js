'use strict';
(async () => {
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice('cpu');
  const np = jax.numpy, core = jax.core;
  const f = (x) => {
    const lit = np.array(4, { dtype: 'int32' }).reshape([]);
    const b = np.broadcastTo(core.reshape(lit, [1]), [1]);
    return [b, np.add(x, core.cast(b.ref ? b.ref : b, 'float32'))];
  };
  const run = async (g) => { const r = g(np.array([1, 2, 3])); return [Array.from(await r[0].data()), r[0].dtype, Array.from(await r[1].data())]; };
  console.log('eager', JSON.stringify(await run(f)));
  console.log('jit  ', JSON.stringify(await run(jax.jit(f))));
  const g = () => np.array(4, { dtype: 'int32' });
  console.log('jit const', JSON.stringify([Array.from(await jax.jit(g)().data())]));
  const h = (x) => np.add(x, np.array(7, { dtype: 'int32' }));
  console.log('jit add int lit', Array.from(await jax.jit(h)(np.array([1, 2], { dtype: 'int32' })).data()));
})();
