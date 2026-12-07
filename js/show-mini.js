'use strict';
// eager vs jit on a reduced bundle, plus the jaxpr jax-js traces for it
const fs = require('fs');
const { makeInterpreter, blobArray } = require('./ir-run');
(async () => {
  const [file] = process.argv.slice(2);
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice('cpu');
  const mini = JSON.parse(fs.readFileSync(file + '.json'));
  const b = fs.readFileSync(file + '.bin'); const blob = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  const interp = makeInterpreter(jax, blob);
  const want = new Float32Array(blob, blob.byteLength - mini.want.shape.reduce((a, c) => a * c, 4), mini.want.shape.reduce((a, c) => a * c, 1));
  const mk = () => mini.invars.map((v) => blobArray(jax, blob, v));
  const f = (xs) => interp.run(mini, xs, []);
  for (const [mode, g] of [['eager', f], ['jit', jax.jit(f)]]) {
    const o = await g(mk())[0].data(); let bad = 0; for (let i = 0; i < want.length; i++) bad += Math.abs(o[i] - want[i]) > 1e-5;
    console.log(mode, 'wrong', bad, 'of', want.length);
  }
  if (process.argv.includes('--jaxpr')) console.log(String(jax.makeJaxpr(f)(mk()).jaxpr ?? jax.makeJaxpr(f)(mk())));
})();
