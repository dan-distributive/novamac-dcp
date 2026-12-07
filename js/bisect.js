/**
 * @file    bisect.js
 *          Finds the first equation where the jax-js interpreter departs from JAX: runs a kernel eagerly,
 *          compares each top-level equation's outputs with the values JAX recorded (<kernel>.trace.*,
 *          written by ir_dump.write_values), prints the first mismatches with the equation and its params.
 *          Usage: node bisect.js <kernel dir> <name> [device] [--tol 1e-4] [--show 3]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { makeInterpreter, blobArray, Pair } = require('./ir-run');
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
  const argv = process.argv.slice(2);
  const [dir, name] = argv;
  const device = argv[2] && !argv[2].startsWith('--') ? argv[2] : 'cpu';
  const tol = argv.includes('--tol') ? Number(argv[argv.indexOf('--tol') + 1]) : 1e-4;
  const show = argv.includes('--show') ? Number(argv[argv.indexOf('--show') + 1]) : 3;
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const { ir, blob } = loadIR(dir, name);
  const ref = readRef(path.join(dir, name + '.ref'));
  const trace = readRef(path.join(dir, name + '.trace'));
  const interp = makeInterpreter(jax, blob);
  const pending = [];
  interp.setHook((e, outs) =>
  {
    e.out.forEach((o, i) =>
    {
      const v = outs[i];
      // read now (dataSync): a later op must not get the chance to reuse the buffer before we look
      const snap = (a) => a.ref.dataSync().slice();
      if (v instanceof Pair)
      {
        pending.push({ e, id: o.id + '.re', got: snap(v.re) });
        pending.push({ e, id: o.id + '.im', got: snap(v.im) });
      }
      else
        pending.push({ e, id: o.id, got: snap(v) });
    });
  });
  const ins = ref.man.filter((r) => r.name.startsWith('in')).map((r) => blobArray(jax, ref.blob, r));
  const consts = ir.consts.map((c) => blobArray(jax, blob, c));
  interp.run(ir, ins, consts, true);
  let shown = 0, checked = 0;
  for (const p of pending)
  {
    const t = trace.m.get(p.id);
    const got = p.got;
    if (!t)
      continue;
    checked++;
    let maxAbs = 0, maxRef = 0, bad = 0;
    for (let j = 0; j < t.data.length; j++)
    {
      const a = Number(got[j]), b = Number(t.data[j]);
      if (Number.isNaN(a) && Number.isNaN(b))
        continue;
      const d = Math.abs(a - b);
      if (!(d <= tol * Math.max(1, Math.abs(b))))
        bad++;
      maxAbs = Math.max(maxAbs, d || 0);
      maxRef = Math.max(maxRef, Math.abs(b));
    }
    if (bad || got.length !== t.data.length)
    {
      console.log(JSON.stringify({ eqn: ir.eqns.indexOf(p.e), prim: p.e.prim, out: p.id, shape: t.shape, bad, of: t.data.length,
        maxAbs, maxRef, in: p.e.in.map((x) => (typeof x === 'string' ? x : `lit ${JSON.stringify(x.lit)}`)),
        params: JSON.stringify(p.e.params).slice(0, 600),
        sampleGot: Array.from(got.slice(0, 6)), sampleRef: Array.from(t.data.slice(0, 6)) }));
      if (++shown >= show)
        break;
    }
  }
  console.log(`checked ${checked} values; ${shown ? 'first mismatches above' : 'no mismatch'}`);
}
main().catch((e) => { console.error(e); process.exit(1); });
