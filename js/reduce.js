/**
 * @file    reduce.js
 *          Delta-debugs a jax-js jit miscompile down to the fewest in-jit equations: starting from the
 *          dependency cone of equation k, it greedily feeds each computed value from JAX's record instead,
 *          keeping the cut whenever the jitted result stays wrong. Prints the minimal program as JS-ready
 *          shapes/params, ready to become an upstream bug report.
 *          Usage: node reduce.js <kernel dir> <name> <k> [device]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs'); const path = require('path');
const { makeInterpreter, blobArray } = require('./ir-run');
const { loadIR } = require('./ir-load');
(async () => {
  const [dir, name, kArg, device = 'cpu'] = process.argv.slice(2);
  const k = Number(kArg);
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init(); jax.defaultDevice(device);
  const { ir, blob } = loadIR(dir, name);
  const ref = JSON.parse(fs.readFileSync(path.join(dir, name + '.ref.json')));
  const rb = fs.readFileSync(path.join(dir, name + '.ref.bin'));
  const refBlob = rb.buffer.slice(rb.byteOffset, rb.byteOffset + rb.byteLength);
  const man = JSON.parse(fs.readFileSync(path.join(dir, name + '.trace.json')));
  const buf = fs.readFileSync(path.join(dir, name + '.trace.bin'));
  const tb = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const rec = new Map(man.map((r) => [r.name, { ...r, blob: tb }]));
  ir.invars.forEach((v, i) => rec.set(v.id, { ...ref[i], blob: refBlob }));
  ir.consts.forEach((c) => rec.set(c.id, { ...c, blob }));
  const interp = makeInterpreter(jax, blob);
  const prod = new Map(); ir.eqns.forEach((e, i) => e.out.forEach((o) => prod.set(o.id, i)));
  // cone of k
  let inJit = new Set();
  (function cone(i) { if (inJit.has(i)) return; inJit.add(i); for (const x of ir.eqns[i].in) if (typeof x === 'string' && prod.has(x)) cone(prod.get(x)); })(k);
  const target = ir.eqns[k].out[0].id;
  const want = rec.get(target); const T = new Float32Array(tb, want.offset, want.nbytes / 4);
  async function bad(set) {
    const idx = [...set].sort((a, b) => a - b);
    const eqns = idx.map((i) => ir.eqns[i]);
    const produced = new Set(eqns.flatMap((e) => e.out.map((o) => o.id)));
    const needed = [...new Set(eqns.flatMap((e) => e.in.filter((x) => typeof x === 'string' && !produced.has(x))))];
    if (needed.some((id) => !rec.has(id))) return -1;
    const sub = { invars: needed.map((id) => ({ id })), consts: [], eqns, outvars: [target] };
    try {
      const out = await jax.jit((xs) => interp.run(sub, xs, []))(needed.map((id) => blobArray(jax, rec.get(id).blob, rec.get(id))))[0].data();
      let n = 0; for (let q = 0; q < T.length; q++) n += Math.abs(out[q] - T[q]) > 1e-5 * Math.max(1, Math.abs(T[q]));
      return n;
    } catch (e) { return -1; }
  }
  console.log('cone size', inJit.size, 'bad', await bad(inJit));
  // drop equations whose outputs no longer feed the remaining set
  const prune = (set) => { let changed = true; while (changed) { changed = false; for (const i of [...set]) { if (i === k) continue; const outs = ir.eqns[i].out.map((o) => o.id); if (![...set].some((j) => ir.eqns[j].in.some((x) => outs.includes(x)))) { set.delete(i); changed = true; } } } return set; };
  for (const i of [...inJit].sort((a, b) => b - a)) {
    if (i === k || !inJit.has(i)) continue;
    const trial = prune(new Set([...inJit].filter((j) => j !== i)));
    if ((await bad(trial)) > 0) inJit = trial;
  }
  console.log('minimal in-jit equations:', inJit.size, 'bad', await bad(inJit));
  // save the minimal program + its fed inputs as a self-contained bundle (bug report / regression test)
  {
    const idx = [...inJit].sort((a, b) => a - b), eqns = idx.map((i) => ir.eqns[i]);
    const produced = new Set(eqns.flatMap((e) => e.out.map((o) => o.id)));
    const needed = [...new Set(eqns.flatMap((e) => e.in.filter((x) => typeof x === 'string' && !produced.has(x))))];
    const parts = []; let off = 0; const invars = [];
    for (const id of needed) { const r = rec.get(id); const bytes = Buffer.from(r.blob, r.offset, r.nbytes); invars.push({ id, shape: r.shape, dtype: r.dtype, offset: off, nbytes: r.nbytes }); parts.push(bytes); off += r.nbytes; const pad = (16 - (off % 16)) % 16; if (pad) { parts.push(Buffer.alloc(pad)); off += pad; } }
    const outDir = path.join(dir, 'reduced'); fs.mkdirSync(outDir, { recursive: true });
    const tw = rec.get(target);
    fs.writeFileSync(path.join(outDir, `${name}_${k}.json`), JSON.stringify({ invars, eqns, outvars: [target], consts: [], want: { shape: tw.shape, dtype: tw.dtype } }));
    parts.push(Buffer.from(tw.blob, tw.offset, tw.nbytes)); invars.want = off;
    fs.writeFileSync(path.join(outDir, `${name}_${k}.bin`), Buffer.concat(parts));
    console.log('saved', path.join(outDir, `${name}_${k}.{json,bin}`), 'want at byte', off);
  }
  const shapeOf = new Map(); ir.invars.forEach((v) => shapeOf.set(v.id, v.shape)); ir.eqns.forEach((q) => q.out.forEach((o) => shapeOf.set(o.id, o.shape + ':' + o.dtype)));
  for (const i of [...inJit].sort((a, b) => a - b)) { const e = ir.eqns[i]; console.log(i, e.prim, e.in.map((x) => (typeof x === 'string' ? `${x}[${shapeOf.get(x)}]${inJit.has(prod.get(x)) ? '' : '(fed)'}` : 'lit:' + JSON.stringify(x.lit))).join(' '), '->', e.out.map((o) => `${o.id}[${o.shape}:${o.dtype}]`).join(' '), JSON.stringify(e.params).slice(0, 400)); }
})();
