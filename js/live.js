/**
 * @file    live.js
 *          Runs novamac's chunk loop (chunk-loop.js) end to end on jax-js: every kernel is the IR the
 *          Python run dumped, compiled by ir-run.js, on the chosen device. Starts from the state replay.py
 *          captured and uses binding.json (written by replay.js) to know which kernel each call is.
 *          Prints the loop's log, per-kernel time, and the final log densities next to Python's.
 *          Usage: node live.js <replay dir> [cpu|wasm|webgpu]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { loadIR, compile } = require('./ir-run');
const { loadArrays, resolve } = require('./replay-data');
const { runChunkLoop } = require('./chunk-loop');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';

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
  const np = jax.numpy;

  const rec = JSON.parse(fs.readFileSync(path.join(dir, 'replay.json')));
  const binding = JSON.parse(fs.readFileSync(path.join(dir, 'binding.json')));
  const arrays = loadArrays(path.join(dir, 'arrays'));
  const S = resolve(rec.loop_start.state, arrays);
  const cfg = resolve(rec.loop_start.settings, arrays);

  const compiled = {};
  const timing = {};
  const kernel = (name) =>
  {
    if (!compiled[name])
    {
      const { ir, blob } = loadIR(path.join(dir, 'kernels'), name);
      compiled[name] = { ir, k: compile(jax, ir, blob) };
    }
    return compiled[name];
  };
  const K = {
    async call(logical, ins)
    {
      const b = binding[JSON.stringify(logical)];
      if (!b)
        throw new Error(`no kernel bound to ${JSON.stringify(logical)} (the replay run never made this call)`);
      const { ir, k } = kernel(b.kernel);
      const t0 = performance.now();
      const xs = ins.map((x, i) =>
      {
        const v = ir.invars[i];
        if (x.data.length !== v.shape.reduce((a, d) => a * d, 1))
          throw new Error(`${b.kernel} in${i}: ${x.data.length} values for shape ${JSON.stringify(v.shape)}`);
        const T = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array }[v.dtype];
        const data = v.dtype === 'bool' ? Array.from(x.data, (e) => e !== 0) : T.from(x.data);
        return jax.core.reshape(np.array(data, { dtype: v.dtype }), v.shape);
      });
      const res = k.call(...xs);
      const outs = [];
      for (let i = 0; i < res.length; i++)
      {
        const shape = res[i].shape;
        outs.push({ data: await res[i].data(), shape });
      }
      const ms = performance.now() - t0;
      const t = timing[b.kernel] || (timing[b.kernel] = { calls: 0, ms: 0, first: ms });
      t.calls++;
      t.ms += ms;
      return outs;
    },
    outKeys: (logical) => binding[JSON.stringify(logical)].outKeys,
  };

  const t0 = performance.now();
  const trace = await runChunkLoop(S, cfg, K, (m) => console.log('[loop] ' + m));
  const wall = (performance.now() - t0) / 1000;
  console.log(`\nchunk loop on jax-js/${device}: ${wall.toFixed(1)} s`);
  for (const [k, t] of Object.entries(timing).sort((a, b) => b[1].ms - a[1].ms))
    console.log(`  ${k.padEnd(40)} ${String(t.calls).padStart(3)} calls  ${(t.ms / 1000).toFixed(1).padStart(7)} s  (first ${(t.first / 1000).toFixed(1)} s)`);
  const last = rec.calls.filter((c) => c.kernel.startsWith('make_score_fn')).pop();
  const py = arrays[`c${last.seq}_out_1`];
  const js = trace.chunk_logdensity[trace.chunk_logdensity.length - 1];
  console.log(`final log density per chain: js ${js.map((v) => v.toFixed(1)).join(' ')}  python ${Array.from(py.data, (v) => v.toFixed(1)).join(' ')}`);
  fs.writeFileSync(path.join(dir, `live-${device}.json`), JSON.stringify({
    device, wall, timing, chunk_logdensity: trace.chunk_logdensity, step_size: trace.step_size,
    probe_ratio: trace.probe_ratio, renoise_accept: trace.renoise_accept,
  }, null, 1));
})().catch((e) =>
{
  console.error('live FAILED:', e.stack);
  process.exit(2);
});
