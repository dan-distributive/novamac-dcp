/**
 * @file    live.js
 *          Runs novamac's chunk loop (chunk-loop.js) end to end on jax-js, every kernel the IR the
 *          Python run dumped. Input is a replay dir (tools/replay.py + js/replay.js, which writes
 *          binding.json) or a pack (tools/pack.py). Prints the loop's log, per-kernel time, and the
 *          final log densities next to Python's (replay dir only).
 *          Usage: node live.js <replay or pack dir> [cpu|wasm|webgpu] [--segment] [--object n]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { loadIR } = require('./ir-load');
const { loadArrays, resolve } = require('./replay-data');
const { openPack } = require('./pack-load');
const { makeProvider } = require('./kernel-provider');
const { runSample } = require('./setup-tail');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';

(async () =>
{
  const argv = process.argv.slice(2);
  const [dir, device = 'wasm'] = argv.filter((a, i) => !a.startsWith('--') && argv[i - 1] !== '--object');
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  }
  const { jax } = require(process.env.JAXJS_BUNDLE || './jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);

  let source, S, cfg, at, rec = null, arrays = null;
  const f = (n) => fs.readFileSync(path.join(dir, n));
  if (fs.existsSync(path.join(dir, 'kernels.json')))
  {
    const obj = `objects/${argv.includes('--object') ? argv[argv.indexOf('--object') + 1] : '0'}`;
    const pack = openPack({ kernelsJson: f('kernels.json').toString(), weights: f('weights.bin'),
      stateJson: f(`${obj}/state.json`).toString(), stateBin: f(`${obj}/state.bin`), objectBin: f(`${obj}/object.bin`) });
    source = pack;
    S = pack.state;
    cfg = pack.settings;
    at = pack.at;
    pack.stateSource = JSON.parse(f(`${obj}/state.json`)).source;
  }
  else
  {
    rec = JSON.parse(f('replay.json'));
    arrays = loadArrays(path.join(dir, 'arrays'));
    S = resolve(rec.loop_start.state, arrays);
    cfg = resolve(rec.loop_start.settings, arrays);
    at = rec.loop_start.at || 'loop';
    source = { binding: JSON.parse(f('binding.json')), kernel: (name) => loadIR(path.join(dir, 'kernels'), name) };
  }
  const K = makeProvider(jax, source, { segment: argv.includes('--segment') });

  const t0 = performance.now();
  const trace = await runSample(at, S, cfg, K, (m) => console.log('[loop] ' + m));
  const wall = (performance.now() - t0) / 1000;
  console.log(`\nchunk loop on jax-js/${device}${argv.includes('--segment') ? ' (segmented)' : ''}: ${wall.toFixed(1)} s`);
  for (const [k, t] of Object.entries(K.timing).sort((a, b) => b[1].ms - a[1].ms))
    console.log(`  ${k.padEnd(40)} ${String(t.calls).padStart(3)} calls  ${(t.ms / 1000).toFixed(1).padStart(7)} s  (first ${(t.first / 1000).toFixed(1)} s)`);
  const js = trace.chunk_logdensity[trace.chunk_logdensity.length - 1];
  let py = '';
  // the Python reference: the recorded run (a pack's object names its source recording, if still there)
  let refRec = rec, refArrays = arrays;
  if (!rec && source.stateSource && fs.existsSync(path.join(source.stateSource, 'replay.json')))
  {
    refRec = JSON.parse(fs.readFileSync(path.join(source.stateSource, 'replay.json')));
    refArrays = loadArrays(path.join(source.stateSource, 'arrays'));
  }
  const last = refRec && refRec.calls.filter((c) => c.kernel.startsWith('make_score_fn')).pop();
  if (last)
    py = `  python ${Array.from(refArrays[`c${last.seq}_out_1`].data, (v) => v.toFixed(1)).join(' ')}`;
  console.log(`final log density per chain: js ${js.map((v) => v.toFixed(1)).join(' ')}${py}`);
  // final positions against the last score call's position input (same shape), per chain: max |js - py| in units
  // of that chain's position spread, so a trajectory that parted shows as O(1) and float noise as ~1e-6
  let posCmp = null;
  const fp = trace.final_positions;
  if (last && fp)
  {
    const got = fp.data instanceof Function ? await fp.data() : (fp.data || fp);
    const shape = fp.shape || [S.C, got.length / S.C];
    const want = Array.from({ length: last.n_in }, (_, i) => refArrays[`c${last.seq}_in_${i}`])
      .find((a) => a && a.shape && a.shape.join() === shape.join());
    if (want)
    {
      const n = shape[1];
      posCmp = Array.from({ length: shape[0] }, (_, c) =>
      {
        let lo = Infinity, hi = -Infinity, d = 0;
        for (let j = 0; j < n; j++)
        {
          const w = want.data[c * n + j];
          lo = Math.min(lo, w);
          hi = Math.max(hi, w);
          d = Math.max(d, Math.abs(got[c * n + j] - w));
        }
        return d / Math.max(hi - lo, 1e-30);
      });
      console.log(`final positions vs python, max |diff| / spread per chain: ${posCmp.map((v) => v.toExponential(1)).join(' ')}`);
    }
  }
  fs.writeFileSync(path.join(dir, `live-${device}.json`), JSON.stringify({
    device, wall, timing: K.timing, chunk_logdensity: trace.chunk_logdensity, step_size: trace.step_size,
    probe_ratio: trace.probe_ratio, renoise_accept: trace.renoise_accept, positions_vs_python: posCmp,
  }, null, 1));
})().catch((e) =>
{
  console.error('live FAILED:', e.stack);
  process.exit(2);
});
