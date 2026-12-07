/**
 * @file    eqn-attr.js
 *          Per-equation error attribution (3KIDNAS: force identical inputs at every stage). For a kernel
 *          traced by tools/replay.py REPLAY_EQN, runs every top-level equation alone on jax-js with XLA's
 *          own inputs for it, and compares the result with XLA's output: the op's local error, not
 *          what it inherited. Aggregates by primitive and lists the worst equations.
 *          Usage: node eqn-attr.js <replay dir> <kernel> [cpu|wasm|webgpu] [--top 15]
 *          ACCURATE_MATH=1 uses accurate-math.js (as ir-run.js does).
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { loadArrays } = require('./replay-data');
const { loadIR } = require('./ir-load');
const { makeInterpreter, Pair } = require('./ir-run');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';

/** max error in float32 epsilons of the output's scale; ULPs where the output is exact elsewhere */
function scaledMax(got, want)
{
  let scale = 0, worst = 0;
  for (const w of want)
    if (Number.isFinite(Number(w)))
      scale = Math.max(scale, Math.abs(Number(w)));
  const unit = (scale || 1) * 2 ** -23;
  for (let i = 0; i < want.length; i++)
  {
    const a = Number(got[i]), b = Number(want[i]);
    if (Number.isNaN(a) && Number.isNaN(b))
      continue;
    const e = a === b ? 0 : (Number.isFinite(a) && Number.isFinite(b) ? Math.abs(a - b) / unit : Infinity);
    worst = Math.max(worst, e);
  }
  return worst;
}

(async () =>
{
  const argv = process.argv.slice(2);
  const [dir, name, device = 'wasm'] = argv.filter((a, i) => !a.startsWith('--') && argv[i - 1] !== '--top');
  const top = argv.includes('--top') ? Number(argv[argv.indexOf('--top') + 1]) : 15;
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  }
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const { ir, blob } = loadIR(path.join(dir, 'kernels'), name);
  const { run } = makeInterpreter(jax, blob);
  const A = loadArrays(path.join(dir, `eqn-${name}`));
  const py = JSON.parse(fs.readFileSync(path.join(dir, `eqn-${name}.eqns.json`)));
  if (py.length !== ir.eqns.length || py.some((p, i) => p.prim !== ir.eqns[i].prim))
    throw new Error(`${name}: the traced jaxpr and the dumped IR differ (${py.length} vs ${ir.eqns.length} equations)`);

  const toJax = (key, dtype) =>
  {
    if (A[`${key}_re`])
      return new Pair(toJax(`${key}_re`, 'float32'), toJax(`${key}_im`, 'float32'));
    const a = A[key];
    const data = dtype === 'bool' ? Array.from(a.data, (v) => v !== 0) : a.data;
    return jax.core.reshape(jax.numpy.array(data, { dtype: dtype === 'bool' ? 'bool' : a.dtype }), a.shape);
  };
  const host = async (x) => (x instanceof Pair ? { re: await x.re.data(), im: await x.im.data() } : { re: await x.data() });

  const byPrim = {}, rows = [];
  for (let i = Number(process.env.EQN_START || 0); i < ir.eqns.length; i++)
  {
    const e = ir.eqns[i];
    const vars = [...new Set(e.in.filter((a) => typeof a === 'string'))];
    const ins = vars.map((v) => toJax(`e${i}_in_${e.in.indexOf(v)}`, A[`e${i}_in_${e.in.indexOf(v)}`]?.dtype === 'uint8' ? 'bool' : null));
    const body = { invars: vars.map((id) => ({ id })), consts: [], eqns: [e], outvars: e.out.map((o) => o.id) };
    let outs;
    try
    {
      outs = run(body, ins, []);
    }
    catch (err)
    {
      rows.push({ i, prim: e.prim, err: err.message.slice(0, 80) });
      continue;
    }
    let worst = 0;
    for (let k = 0; k < outs.length; k++)
    {
      const g = await host(outs[k]);
      const key = `e${i}_out_${k}`;
      if (A[`${key}_re`])
        worst = Math.max(worst, scaledMax(g.re, A[`${key}_re`].data), scaledMax(g.im ?? [], A[`${key}_im`].data));
      else if (A[key])
        worst = Math.max(worst, scaledMax(g.re, A[key].data));
      if (process.env.DEBUG_EQN === String(i))
        console.log(`#${i} out${k} got`, Array.from(g.re.slice(0, 4)), 'want', Array.from((A[key] || A[`${key}_re`]).data.slice(0, 4)), 'len', g.re.length, (A[key] || A[`${key}_re`]).data.length);
    }
    const s = byPrim[e.prim] || (byPrim[e.prim] = { n: 0, nonzero: 0, max: 0, sum: 0 });
    s.n++;
    s.nonzero += worst > 0 ? 1 : 0;
    s.max = Math.max(s.max, worst);
    s.sum += worst;
    rows.push({ i, prim: e.prim, worst, shape: e.out[0]?.shape });
  }
  console.log(`${name} on ${device}${process.env.ACCURATE_MATH === '1' ? ' (accurate math)' : ''}: each equation alone, XLA's inputs forced; `
    + 'max error in float32 eps of the output scale');
  for (const [p, s] of Object.entries(byPrim).sort((a, b) => b[1].max - a[1].max))
    console.log(`  ${p.padEnd(22)} ${String(s.n).padStart(5)} eqns, ${String(s.nonzero).padStart(5)} not exact, max ${s.max.toFixed(1).padStart(9)}, mean ${(s.sum / s.n).toFixed(2)}`);
  console.log(`worst equations:`);
  for (const r of rows.filter((x) => x.worst !== undefined).sort((a, b) => b.worst - a.worst).slice(0, top))
    console.log(`  #${r.i} ${r.prim} ${JSON.stringify(r.shape)}: ${r.worst.toFixed(1)}`);
  const errs = rows.filter((x) => x.err);
  if (errs.length)
    console.log(`not run: ${errs.map((r) => `#${r.i} ${r.prim} (${r.err})`).join('; ')}`);
})().catch((e) =>
{
  console.error('eqn-attr FAILED:', e.stack);
  process.exit(2);
});
