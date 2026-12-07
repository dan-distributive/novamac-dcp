/**
 * @file    repro-wgsl-reassoc.js
 *          Repro: under jit on WebGPU (Dawn), a three-term subtraction chain ((a - j*C1) - j*C2) - j*C3 is
 *          reassociated (result differs from the sequential float32 value); two terms and eager are exact.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
const dawn=require(DAWN); Object.assign(globalThis,dawn.globals||{}); Object.defineProperty(globalThis.navigator,'gpu',{value:dawn.create([]),configurable:true});
(async()=>{ const {jax}=require('./jax-js-dcp.js'); await jax.init();
const np=jax.numpy, c=v=>np.array(Math.fround(v),{dtype:'float32'});
const x=99.69999694824219, j=128, C1=0.78515625, C2=2.4187564849853515625e-4, C3=3.77489497744594108e-8;
const f32=Math.fround;
const want = { one: f32(x - j*C1), two: f32(f32(x-j*C1) - f32(j*C2)), three: f32(f32(f32(x-j*C1) - f32(j*C2)) - f32(j*C3)) };
const V = {
  one: (a,jj)=>np.subtract(a, np.multiply(jj,c(C1))),
  two: (a,jj)=>np.subtract(np.subtract(a, np.multiply(jj.ref,c(C1))), np.multiply(jj,c(C2))),
  three: (a,jj)=>np.subtract(np.subtract(np.subtract(a, np.multiply(jj.ref,c(C1))), np.multiply(jj.ref,c(C2))), np.multiply(jj,c(C3))),
};
for (const dev of ['wasm','webgpu']) { jax.defaultDevice(dev);
 for (const [n,f] of Object.entries(V)) for (const mode of ['eager','jit']) {
  const g = mode==='jit' ? jax.jit(f) : f;
  const z=(await g(np.array([x],{dtype:'float32'}), np.array([j],{dtype:'float32'})).data())[0];
  console.log(dev, n.padEnd(6), mode.padEnd(6), z, z===want[n] ? 'exact' : 'DIFF want '+want[n]);
 }}})();
