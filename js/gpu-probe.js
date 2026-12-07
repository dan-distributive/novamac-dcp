'use strict';
const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
const dawn = require(DAWN);
const gpu = dawn.create([]);
Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true });
Object.assign(globalThis, dawn.globals || {});
(async () => {
  const adapter = await gpu.requestAdapter();
  console.log('adapter', adapter && (adapter.info ? adapter.info.description || adapter.info.vendor : 'ok'));
  const { jax } = require('/Users/dandesjardins/DCP/dcp-packages/jax-js-dcp/jax-js-dcp.js');
  console.log(Object.keys(jax).slice(0, 60).join(' '));
  console.log('init', await jax.init()); jax.defaultDevice('webgpu'); console.log('device', jax.defaultDevice());
  const { numpy: np } = jax;
  const a = np.array([1, 2, 3, 4]).reshape([2, 2]);
  console.log(await np.matmul(a.ref, a).data());
})().catch((e) => { console.error(e); process.exit(1); });
