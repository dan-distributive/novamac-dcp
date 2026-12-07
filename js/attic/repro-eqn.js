'use strict';
// one IR equation, jitted on JAX's recorded inputs: does jit alone break it?
const fs = require('fs'); const path = require('path');
const { loadIR, makeInterpreter, blobArray } = require('./ir-run');
(async () => {
  const [dir, name, k] = process.argv.slice(2);
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice('cpu');
  const { ir, blob } = loadIR(dir, name);
  const man = JSON.parse(fs.readFileSync(path.join(dir, name + '.trace.json')));
  const buf = fs.readFileSync(path.join(dir, name + '.trace.bin'));
  const tb = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const rec = new Map(man.map((r) => [r.name, r]));
  const e = ir.eqns[Number(k)];
  const interp = makeInterpreter(jax, blob);
  const sub = { invars: e.in.filter((x) => typeof x === 'string').map((id) => ({ id })), consts: [], eqns: [e], outvars: e.out.map((o) => o.id) };
  const cmap = new Map(ir.consts.map((c) => [c.id, c]));
  const mk = () => sub.invars.map((v) => (cmap.has(v.id) ? blobArray(jax, blob, cmap.get(v.id)) : blobArray(jax, tb, rec.get(v.id))));
  const want = rec.get(e.out[0].id);
  const T = new Float32Array(tb, want.offset, want.nbytes / 4);
  for (const mode of ['eager', 'jit']) {
    const f = (xs) => interp.run(sub, xs, []);
    const out = await (mode === 'jit' ? jax.jit(f) : f)(mk())[0].data();
    let bad = 0; for (let j = 0; j < T.length; j++) bad += Math.abs(out[j] - T[j]) > 1e-5 * Math.max(1, Math.abs(T[j]));
    console.log(mode, 'bad', bad, 'of', T.length, 'got', Array.from(out.slice(0, 3)), 'want', Array.from(T.slice(0, 3)));
  }
})();
