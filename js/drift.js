/**
 * @file    drift.js
 *          Numerical drift between the jax-js port and the recorded Python run, in float32 ULPs, after the
 *          3KIDNAS parity method (force identical inputs to separate "does the math agree" from "did the
 *          trajectories part", then find the first divergence):
 *            forced  every recorded kernel call is run on the device with Python's exact inputs; per
 *                    kernel and output: share bit-identical, median / p99 / max ULP, and flipped
 *                    discrete values (bools, ints, accept flags). No accumulation: the noise floor.
 *            shadow  the JS loop runs free on the device; each call's inputs and outputs are compared
 *                    with Python's call at the same position: where drift starts and how it grows,
 *                    and the first call whose discrete outputs differ (a decision flip).
 *          Usage: node drift.js <replay dir> forced|shadow [cpu|wasm|webgpu] [--segment] [--json out]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { loadArrays, resolve } = require('./replay-data');
const { loadIR } = require('./ir-load');
const { makeProvider } = require('./kernel-provider');
const { runSample } = require('./setup-tail');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';

const i32 = new Int32Array(1), f32v = new Float32Array(i32.buffer);
/** float32 as an ordered integer: adjacent floats differ by 1, +0 and -0 are both 0 */
function ord(x)
{
  f32v[0] = x;
  const i = i32[0];
  return i < 0 ? -(i & 0x7fffffff) : i;
}

/** ULP distances between two arrays (as float32); NaN vs NaN is 0, NaN vs number is Infinity. */
function ulps(got, want)
{
  const n = Math.min(got.length, want.length), d = new Float64Array(n);
  for (let i = 0; i < n; i++)
  {
    const a = Number(got[i]), b = Number(want[i]);
    if (Number.isNaN(a) || Number.isNaN(b))
      d[i] = Number.isNaN(a) && Number.isNaN(b) ? 0 : Infinity;
    else if (!Number.isFinite(a) || !Number.isFinite(b))
      d[i] = a === b ? 0 : Infinity;
    else
      d[i] = Math.abs(ord(a) - ord(b));
  }
  return d;
}

/** errors in float32 epsilons of the output's own scale (max |want|): near-zero values (log alpha
 *  around 0, cancelling hvp sums) make raw ULPs huge for tiny absolute errors */
function scaled(got, want)
{
  let scale = 0;
  for (const w of want)
    if (Number.isFinite(Number(w)))
      scale = Math.max(scale, Math.abs(Number(w)));
  const unit = (scale || 1) * 2 ** -23;
  return Float64Array.from({ length: Math.min(got.length, want.length) }, (_, i) =>
  {
    const a = Number(got[i]), b = Number(want[i]);
    if (!Number.isFinite(a) || !Number.isFinite(b))
      return a === b || (Number.isNaN(a) && Number.isNaN(b)) ? 0 : Infinity;
    return Math.abs(a - b) / unit;
  });
}

function summary(d)
{
  const s = Float64Array.from(d).sort();
  const n = s.length;
  if (!n)
    return { n: 0 };
  let exact = 0;
  for (const v of s)
    if (v === 0)
      exact++;
  return { n, exact: exact / n, median: s[(n - 1) >> 1], p99: s[Math.min(n - 1, Math.floor(0.99 * n))], max: s[n - 1] };
}

const discrete = (dtype) => dtype && !dtype.startsWith('float');

async function main()
{
  const argv = process.argv.slice(2);
  const [dir, mode, device = 'wasm'] = argv.filter((a, i) => !a.startsWith('--') && argv[i - 1] !== '--json');
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  }
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const rec = JSON.parse(fs.readFileSync(path.join(dir, 'replay.json')));
  const arrays = loadArrays(path.join(dir, 'arrays'));
  const binding = JSON.parse(fs.readFileSync(path.join(dir, 'binding.json')));
  const kernelOf = (name) => loadIR(path.join(dir, 'kernels'), name);
  const segment = argv.includes('--segment');
  const report = { dir, mode, device, segment, calls: [] };
  const rec_ = (seq, i, io) => arrays[`c${seq}_${io}_${i}`];

  if (mode === 'forced')
  {
    // DRIFT_KERNELS=a,b keeps the run to those kernels (memory: every compiled kernel stays resident)
    const only = process.env.DRIFT_KERNELS ? process.env.DRIFT_KERNELS.split(',') : null;
    const names = only || [...new Set(Object.values(binding).map((b) => b.kernel))];
    const source = { binding: Object.fromEntries(names.map((n) => [JSON.stringify(n), { kernel: n, outKeys: [] }])), kernel: kernelOf };
    const K = makeProvider(jax, source, { segment });
    const perKernel = {};
    // DRIFT_ALL=1: from the first recorded call, not the loop start (setup kernels such as the log parts)
    for (const c of rec.calls.slice(process.env.DRIFT_ALL === '1' ? 0 : rec.loop_start.seq))
    {
      if (!names.includes(c.kernel))
        continue;
      const ins = Array.from({ length: c.n_in }, (_, i) => rec_(c.seq, i, 'in'));
      const outs = await K.call(c.kernel, ins);
      const keys = [...c.out_tree.matchAll(/'([^']+)':/g)].map((m) => m[1]);
      const pk = perKernel[c.kernel] || (perKernel[c.kernel] = { calls: 0, outs: {} });
      pk.calls++;
      outs.forEach((o, i) =>
      {
        const want = rec_(c.seq, i, 'out');
        const label = i === 0 || keys.length === 0 ? `out${i}` : (keys[i - 1] || `out${i}`);
        const slot = pk.outs[label] || (pk.outs[label] = { d: [], e: [], js64: [], py64: [], flips: 0, n: 0, dtype: want.dtype });
        const truth = rec_(c.seq, i, 'ref');
        const d = ulps(o.data, want.data);
        if (discrete(want.dtype))
        {
          slot.flips += d.filter((v) => v !== 0).length;
          slot.n += d.length;
        }
        else
        {
          for (const v of d)
            slot.d.push(v);
          for (const v of scaled(o.data, want.data))
            slot.e.push(v);
          if (truth)
          {
            // both float32 results against the float64 truth, in epsilons of the output's scale
            for (const v of scaled(o.data, truth.data))
              slot.js64.push(v);
            for (const v of scaled(want.data, truth.data))
              slot.py64.push(v);
          }
        }
      });
    }
    console.log(`\nforced inputs on ${device}: every recorded call from the loop start, float32 ULPs vs Python`);
    for (const [k, pk] of Object.entries(perKernel))
    {
      console.log(`${k} (${pk.calls} calls)`);
      for (const [label, s] of Object.entries(pk.outs))
      {
        const e = summary(s.e);
        const line = discrete(s.dtype) ? `discrete: ${s.flips}/${s.n} differ`
          : (({ n, exact, median, p99, max }) => `${String(n).padStart(6)} values ${(100 * exact).toFixed(1).padStart(5)}% exact | ULP median ${median} p99 ${p99} max ${max}`
            + ` | scaled eps median ${e.median.toFixed(2)} p99 ${e.p99.toFixed(1)} max ${e.max.toFixed(1)}`
            + (s.js64.length ? (([j, q]) => ` | vs f64: js p99 ${j.p99.toFixed(1)} max ${j.max.toFixed(1)}, jax p99 ${q.p99.toFixed(1)} max ${q.max.toFixed(1)}`)(
              [summary(s.js64), summary(s.py64)]) : ''))(summary(s.d));
        console.log(`  ${label.padEnd(22)} ${line}`);
        report.calls.push({ kernel: k, output: label, ...(discrete(s.dtype) ? { flips: s.flips, n: s.n }
          : { ulp: summary(s.d), scaled: e, ...(s.js64.length ? { js_vs_f64: summary(s.js64), jax_vs_f64: summary(s.py64) } : {}) }) });
      }
    }
  }
  else if (mode === 'shadow')
  {
    const ls = rec.loop_start;
    const S = resolve(ls.state, arrays), cfg = resolve(ls.settings, arrays);
    const live = makeProvider(jax, { binding, kernel: kernelOf }, { segment });
    let seq = ls.seq, firstIn = null, firstFlip = null;
    const K = {
      outKeys: live.outKeys,
      async skip(logical, count) { seq += count; },
      async call(logical, ins)
      {
        const c = rec.calls[seq];
        const inD = ins.map((x, i) => summary(ulps(x.data, rec_(c.seq, i, 'in').data)));
        const outs = await live.call(logical, ins);
        const keys = live.outKeys(logical);
        const outD = outs.map((o, i) =>
        {
          const want = rec_(c.seq, i, 'out');
          const d = ulps(o.data, want.data);
          const label = i === 0 ? 'out0' : (keys[i - 1] || `out${i}`);
          return discrete(want.dtype) ? { label, flips: d.filter((v) => v !== 0).length } : { label, ...summary(d) };
        });
        const maxIn = Math.max(0, ...inD.map((s) => s.max ?? 0));
        const maxOut = Math.max(0, ...outD.map((s) => s.max ?? 0));
        const flips = outD.filter((s) => s.flips).map((s) => `${s.label} ${s.flips}`);
        if (firstIn === null && maxIn > 0)
          firstIn = seq;
        if (firstFlip === null && flips.length)
          firstFlip = seq;
        console.log(`call ${String(seq).padStart(3)} ${JSON.stringify(logical).padEnd(36)} in max ${String(maxIn).padStart(9)} ULP`
          + ` | out max ${String(maxOut).padStart(9)} ULP${flips.length ? ` | FLIPS ${flips.join(', ')}` : ''}`);
        report.calls.push({ seq, logical, inputs: inD, outputs: outD });
        // DRIFT_DUMP=77,78: the raw JS and Python values of every non-state output at those calls (decision margins)
        if ((process.env.DRIFT_DUMP || '').split(',').includes(String(seq)))
          outs.forEach((o, i) =>
          {
            const label = i === 0 ? 'out0' : (keys[i - 1] || `out${i}`);
            if (i > 0)
              console.log(`  dump ${seq} ${label}\n    js ${Array.from(o.data).join(' ')}\n    py ${Array.from(rec_(c.seq, i, 'out').data).join(' ')}`);
          });
        seq++;
        return outs;
      },
    };
    await runSample(ls.at || 'loop', S, cfg, K, () => {});
    console.log(`\nshadow run on ${device}: first input drift at call ${firstIn ?? 'none'}, first discrete flip at call ${firstFlip ?? 'none'}`);
    report.first_input_drift = firstIn;
    report.first_flip = firstFlip;
  }
  else
    throw new Error(`mode ${mode}: forced or shadow`);
  const out = argv.includes('--json') ? argv[argv.indexOf('--json') + 1] : path.join(dir, `drift-${mode}-${device}.json`);
  fs.writeFileSync(out, JSON.stringify(report));
}

main().catch((e) =>
{
  console.error('drift FAILED:', e.stack);
  process.exit(2);
});
