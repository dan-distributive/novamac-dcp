/**
 * @file    replay.js
 *          Replay harness for the JS chunk loop: runs chunk-loop.js from the state tools/replay.py
 *          captured, with a kernel provider that returns the recorded outputs of the Python run. Passes
 *          when the JS loop makes the same kernel calls, in the same order, with the same inputs.
 *          Kernel numerics are not involved (parity.js checks those); this checks the orchestration.
 *          Writes <dir>/binding.json: which recorded kernel each logical call (runner rkey, hvp block...)
 *          is, and the dict keys of its outputs, for the live provider.
 *          Usage: node replay.js <replay dir> [--tol 1e-5]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { runSample } = require('./setup-tail');

const { loadArrays, resolve } = require('./replay-data');

function compare(got, want)
{
  const g = got.data, w = want.data;
  const shapeOk = JSON.stringify(got.shape) === JSON.stringify(want.shape) || (g.length === w.length && g.length === 1);
  if (!shapeOk || g.length !== w.length)
    return { shape: `${JSON.stringify(got.shape)} vs ${JSON.stringify(want.shape)}`, worst: Infinity };
  let worst = 0, at = -1;
  for (let i = 0; i < g.length; i++)
  {
    const a = Number(g[i]), b = Number(w[i]);
    if (Number.isNaN(a) && Number.isNaN(b))
      continue;
    // inf vs finite (or the other sign) is a mismatch: |a - b| / |b| would be NaN and pass the tolerance
    const e = a === b ? 0 : (Number.isFinite(a) && Number.isFinite(b) ? Math.abs(a - b) / Math.max(1e-6, Math.abs(b)) : Infinity);
    if (e > worst)
    {
      worst = e;
      at = i;
    }
  }
  return { worst, at, got: at >= 0 ? Number(g[at]) : null, want: at >= 0 ? Number(w[at]) : null };
}

(async () =>
{
  const dir = process.argv[2];
  const ti = process.argv.indexOf('--tol');
  const tol = ti > 0 ? Number(process.argv[ti + 1]) : 1e-5;
  const rec = JSON.parse(fs.readFileSync(path.join(dir, 'replay.json')));
  const arrays = loadArrays(path.join(dir, 'arrays'));
  const ls = rec.loop_start;
  const S = resolve(ls.state, arrays);
  const cfg = resolve(ls.settings, arrays);

  let seq = ls.seq, failures = 0;
  const binding = {};
  const K = {
    async call(logical, ins)
    {
      const lk = JSON.stringify(logical);
      const c = rec.calls[seq];
      if (!c)
        throw new Error(`call ${seq} ${lk}: the Python run made no more calls`);
      if (binding[lk] && binding[lk].key !== c.key)
        throw new Error(`call ${seq} ${lk}: Python called ${c.kernel}, earlier ${lk} was ${binding[lk].kernel}`);
      const owner = Object.entries(binding).find(([l, b]) => b.key === c.key && l !== lk);
      if (owner)
        throw new Error(`call ${seq} ${lk}: Python called ${c.kernel}, which is bound to ${owner[0]}`);
      binding[lk] = binding[lk] || { kernel: c.kernel, key: c.key, outKeys: [...c.out_tree.matchAll(/'([^']+)':/g)].map((m) => m[1]) };
      if (ins.length !== c.n_in)
        throw new Error(`call ${seq} ${lk}: ${ins.length} inputs, Python passed ${c.n_in}`);
      const bad = [];
      ins.forEach((x, i) =>
      {
        const r = compare(x, arrays[`c${seq}_in_${i}`]);
        if (r.shape || r.worst > tol)
          bad.push(`in${i} ${r.shape || `rel ${r.worst.toExponential(1)} at ${r.at}: ${r.got} vs ${r.want}`}`);
      });
      console.log(`  call ${String(seq).padStart(3)} ${lk.padEnd(42)} ${c.kernel.padEnd(36)} ${bad.length ? 'MISMATCH ' + bad.join('; ') : 'ok'}`);
      failures += bad.length ? 1 : 0;
      const outs = Array.from({ length: c.n_out }, (_, i) => arrays[`c${seq}_out_${i}`]);
      seq++;
      return outs.map((o) => ({ data: o.data.slice(), shape: o.shape }));
    },
    /** count recorded calls the port deliberately does not make (diagnostics): same kernel each time */
    async skip(logical, count)
    {
      const lk = JSON.stringify(logical);
      for (let i = 0; i < count; i++)
      {
        const c = rec.calls[seq];
        if (!c)
          throw new Error(`skip ${lk}: the Python run made no more calls`);
        binding[lk] = binding[lk] || { kernel: c.kernel, key: c.key, outKeys: [], skipped: true };
        if (binding[lk].key !== c.key)
          throw new Error(`skip ${lk} at call ${seq}: Python called ${c.kernel}, expected ${binding[lk].kernel}`);
        console.log(`  call ${String(seq).padStart(3)} ${lk.padEnd(42)} ${c.kernel.padEnd(36)} skipped (diagnostic)`);
        seq++;
      }
    },
    outKeys: (logical) => binding[JSON.stringify(logical)].outKeys,
  };
  await runSample(ls.at, S, cfg, K, (m) => console.log('[loop] ' + m));
  const missing = rec.calls.length - seq;
  fs.writeFileSync(path.join(dir, 'binding.json'), JSON.stringify(binding, null, 1));
  console.log(`\nreplay: ${seq - ls.seq} calls matched in order, ${failures} with input mismatches, ${missing} recorded calls never made`);
  process.exit(failures || missing ? 1 : 0);
})().catch((e) =>
{
  console.error('replay FAILED:', e.stack);
  process.exit(2);
});
