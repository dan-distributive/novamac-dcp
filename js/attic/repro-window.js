'use strict';
// smallest window [j..k] that jax-js's jit gets wrong, everything produced before j fed from JAX's record
const fs = require('fs'); const path = require('path');
const { loadIR, makeInterpreter, blobArray } = require('./ir-run');
(async () => {
  const [dir, name, kArg] = process.argv.slice(2);
  const k = Number(kArg);
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice('cpu');
  const { ir, blob } = loadIR(dir, name);
  const ref = JSON.parse(fs.readFileSync(path.join(dir, name + '.ref.json')));
  const rb = fs.readFileSync(path.join(dir, name + '.ref.bin'));
  const refBlob = rb.buffer.slice(rb.byteOffset, rb.byteOffset + rb.byteLength);
  const man = JSON.parse(fs.readFileSync(path.join(dir, name + '.trace.json')));
  const buf = fs.readFileSync(path.join(dir, name + '.trace.bin'));
  const tb = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const rec = new Map(man.map((r) => [r.name, r]));
  ir.invars.forEach((v, i) => rec.set(v.id, { ...ref[i], src: 'ref' }));
  const interp = makeInterpreter(jax, blob);
  const val = (id) => { const r = rec.get(id); return blobArray(jax, r.src === 'ref' ? refBlob : tb, r); };
  async function bad(j) {
    const eqns = ir.eqns.slice(j, k + 1);
    const produced = new Set(eqns.flatMap((e) => e.out.map((o) => o.id)));
    const needed = [...new Set(eqns.flatMap((e) => e.in.filter((x) => typeof x === 'string' && !produced.has(x))))];
    const constIds = new Set(ir.consts.map((c) => c.id));
    const sub = { invars: needed.filter((x) => !constIds.has(x)).map((id) => ({ id })), consts: ir.consts.filter((c) => needed.includes(c.id)), eqns, outvars: ir.eqns[k].out.map((o) => o.id) };
    const want = rec.get(ir.eqns[k].out[0].id); const T = new Float32Array(tb, want.offset, want.nbytes / 4);
    const out = await jax.jit((xs, cs) => interp.run(sub, xs, cs))(sub.invars.map((v) => val(v.id)), sub.consts.map((c) => blobArray(jax, blob, c)))[0].data();
    let n = 0; for (let q = 0; q < T.length; q++) n += Math.abs(out[q] - T[q]) > 1e-5 * Math.max(1, Math.abs(T[q]));
    return n;
  }
  let lo = 0, hi = k;   // find largest j with bad(j) > 0
  if (!(await bad(0))) { console.log('whole prefix fine?'); return; }
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (await bad(mid)) lo = mid; else hi = mid - 1; }
  console.log('smallest failing window', lo, '..', k, 'bad', await bad(lo));
  for (let q = lo; q <= k; q++) { const e = ir.eqns[q]; console.log(q, e.prim, e.in.map((x) => (typeof x === 'string' ? x : 'lit:' + JSON.stringify(x.lit))).join(','), '->', e.out.map((o) => o.id + JSON.stringify(o.shape) + o.dtype).join(','), JSON.stringify(e.params).slice(0, 220)); }
})();
