/**
 * @file    jit-bisect.js
 *          Finds the first equation that jax-js's jit computes wrongly while the eager interpreter gets it
 *          right: jits the program cut after equation k (outputs = that equation's outputs) and compares
 *          with JAX's recorded values, binary searching on k.
 *          Usage: node jit-bisect.js <kernel dir> <name> [device]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { makeInterpreter, blobArray } = require('./ir-run');
const { loadIR } = require('./ir-load');

function readRef(file)
{
  const man = JSON.parse(fs.readFileSync(file + '.json', 'utf8'));
  const buf = fs.readFileSync(file + '.bin');
  const blob = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const TY = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array, bool: Uint8Array };
  const m = new Map();
  for (const r of man)
    m.set(r.name, { ...r, data: new TY[r.dtype](blob, r.offset, r.nbytes / TY[r.dtype].BYTES_PER_ELEMENT) });
  return { man, blob, m };
}

async function main()
{
  const [dir, name, device = 'cpu'] = process.argv.slice(2);
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const { ir, blob } = loadIR(dir, name);
  const ref = readRef(path.join(dir, name + '.ref'));
  const trace = readRef(path.join(dir, name + '.trace'));
  const interp = makeInterpreter(jax, blob);

  async function okAt(k)
  {
    const e = ir.eqns[k];
    const outs = e.out.filter((o) => trace.m.has(o.id));
    if (!outs.length)
      return true;
    const sub = { ...ir, eqns: ir.eqns.slice(0, k + 1), outvars: outs.map((o) => o.id) };
    const ins = ref.man.filter((r) => r.name.startsWith('in')).map((r) => blobArray(jax, ref.blob, r));
    const consts = ir.consts.map((c) => blobArray(jax, blob, c));
    const f = jax.jit((xs, cs) => interp.run(sub, xs, cs));
    const res = f(ins, consts);
    for (let i = 0; i < outs.length; i++)
    {
      const got = await res[i].data(), t = trace.m.get(outs[i].id).data;
      for (let j = 0; j < t.length; j++)
        if (!(Math.abs(Number(got[j]) - Number(t[j])) <= 1e-4 * Math.max(1, Math.abs(Number(t[j])))) && !(Number.isNaN(got[j]) && Number.isNaN(t[j])))
          return false;
    }
    return true;
  }

  let lo = 0, hi = ir.eqns.length - 1;
  if (await okAt(hi))
  {
    console.log('last equation correct under jit');
    return;
  }
  while (lo < hi)
  {
    const mid = (lo + hi) >> 1;
    if (await okAt(mid))
      lo = mid + 1;
    else
      hi = mid;
  }
  const e = ir.eqns[lo];
  const shapeOf = new Map();
  ir.invars.forEach((v) => shapeOf.set(v.id, v.shape));
  ir.eqns.forEach((q) => q.out.forEach((o) => shapeOf.set(o.id, o.shape)));
  console.log(JSON.stringify({ firstBadEqn: lo, prim: e.prim, in: e.in.map((x) => (typeof x === 'string' ? `${x}:${JSON.stringify(shapeOf.get(x))}` : `lit ${JSON.stringify(x.lit)}`)),
    out: e.out.map((o) => `${o.id}:${JSON.stringify(o.shape)}:${o.dtype}`), params: JSON.stringify(e.params).slice(0, 800) }, null, 1));
  console.log('previous:', ir.eqns.slice(Math.max(0, lo - 4), lo).map((q) => q.prim).join(' '));
}
main().catch((e) => { console.error(e); process.exit(1); });
