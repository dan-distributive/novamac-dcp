/**
 * @file    op-sweep.js
 *          Op-level parity: runs tools/op_sweep.py's inputs through ir-run.js's own lowering rules on
 *          jax-js (jitted, as in the kernels) and reports, per op, float32 ULPs against XLA's float32
 *          results and both against the float64 truth (rounded to float32). An op whose jax-js error
 *          against the truth is well above XLA's is a parity bug to fix; equal errors that merely differ
 *          are the noise floor (notes/PARITY.md).
 *          Usage: [OPS=pow,exp] node op-sweep.js <sweep dir> [cpu|wasm|webgpu]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { loadArrays } = require('./replay-data');
const { makeInterpreter } = require('./ir-run');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
const i32 = new Int32Array(1), f32v = new Float32Array(i32.buffer);
const ord = (x) => { f32v[0] = x; const i = i32[0]; return i < 0 ? -(i & 0x7fffffff) : i; };
const ulp = (a, b) =>
{
  if (Number.isNaN(a) || Number.isNaN(b))
    return Number.isNaN(a) && Number.isNaN(b) ? 0 : Infinity;
  if (!Number.isFinite(a) || !Number.isFinite(b))
    return a === b ? 0 : Infinity;
  return Math.abs(ord(a) - ord(b));
};

function stats(d)
{
  const s = Float64Array.from(d).sort();
  const n = s.length;
  let exact = 0;
  for (const v of s)
    if (v === 0)
      exact++;
  return { exact: exact / n, p99: s[Math.floor(0.99 * (n - 1))], p999: s[Math.floor(0.999 * (n - 1))], max: s[n - 1] };
}

(async () =>
{
  const [dir, device = 'wasm'] = process.argv.slice(2);
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  }
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const { RULES } = makeInterpreter(jax, new ArrayBuffer(0));
  if (process.env.ACCURATE_MATH === '1')
    require('./accurate-math').install(RULES, jax);
  const A = loadArrays(path.join(dir, 'arrays'));
  const { ops } = JSON.parse(fs.readFileSync(path.join(dir, 'ops.json')));
  const report = {};
  console.log(`jax-js ${device} vs XLA float32, both vs float64 truth (float32 ULPs)`);
  const only = process.env.OPS ? process.env.OPS.split(',') : null;    // OPS=pow,exp: a subset
  for (const op of ops.filter((o) => !only || only.includes(o)))
  {
    const ins = Object.keys(A).filter((k) => k.startsWith(`${op}_in_`)).sort().map((k) => A[k]);
    const xla = A[`${op}_xla`].data, truth = A[`${op}_f64`].data;
    const f = jax.jit((...xs) => RULES[op](xs, {})[0]);
    const y = await f(...ins.map((x) => jax.numpy.array(x.data, { dtype: 'float32' }))).data();
    const vsXla = [], jsT = [], xlaT = [];
    for (let i = 0; i < y.length; i++)
    {
      const t = Math.fround(truth[i]);
      vsXla.push(ulp(y[i], xla[i]));
      jsT.push(ulp(y[i], t));
      xlaT.push(ulp(xla[i], t));
    }
    const [a, b, c] = [stats(vsXla), stats(jsT), stats(xlaT)];
    report[op] = { vs_xla: a, js_vs_truth: b, xla_vs_truth: c };
    const fm = (s) => `${(100 * s.exact).toFixed(1).padStart(5)}% exact, p99 ${s.p99}, p99.9 ${s.p999}, max ${s.max}`;
    console.log(`${op.padEnd(9)} vs XLA ${fm(a)}\n          js vs truth ${fm(b)}\n          XLA vs truth ${fm(c)}`);
  }
  fs.writeFileSync(path.join(dir, `op-sweep-${device}${process.env.ACCURATE_MATH === '1' ? '-accurate' : ''}${only ? '-' + only.join('-') : ''}.json`), JSON.stringify(report, null, 1));
})().catch((e) =>
{
  console.error('op-sweep FAILED:', e.stack);
  process.exit(2);
});
