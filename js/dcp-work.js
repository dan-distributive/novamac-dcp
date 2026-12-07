/**
 * @file    dcp-work.js
 *          DCP work function: one slice samples one object (supernova) with novamac's chunk loop on jax-js,
 *          on WebGPU when the worker has it, wasm otherwise. The kernels and their shared weights (a pack
 *          from tools/pack.py) are fetched from arg.base; the object's loop-start state and data constants
 *          from datum.state. With a pack captured at the step-size search
 *          (REPLAY_AT=search), the search and the rest of setup run here too.
 *          Modules come from job.requires: ./jax-js-dcp, ./ir-run, ./chunk-loop, ./host-prng,
 *          ./kernel-provider, ./pack-load, ./setup-tail.
 *          Returns the posterior states saved by the loop, the trace the products need, and timing.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
async function novamacWork(datum, arg)
{
  const t0 = Date.now();
  let done = 0;
  progress(0);
  // the first chunk includes compiling every kernel (tens of seconds): keep the scheduler informed
  const keepAlive = setInterval(() => progress(done), 15000);
  try
  {
    const { jax } = require('./jax-js-dcp');
    const { openPack } = require('./pack-load');
    const { makeProvider } = require('./kernel-provider');
    const { runSample } = require('./setup-tail');

    // XLA-matching math (the parity mode) unless the job turns it off
    globalThis.__novamacAccurateMath = arg.accurate !== false;
    await jax.init();
    const device = arg.device || (globalThis.navigator && navigator.gpu ? 'webgpu' : 'wasm');
    jax.defaultDevice(device);

    const get = async (url, kind) =>
    {
      const res = await fetch(url);
      if (!res.ok)
        throw new Error(`fetch ${url}: HTTP ${res.status}`);
      return kind === 'text' ? res.text() : res.arrayBuffer();
    };
    const [kernelsJson, weights, stateJson, stateBin, objectBin] = await Promise.all([
      get(`${arg.base}/kernels.json`, 'text'), get(`${arg.base}/weights.bin`),
      get(`${datum.state}/state.json`, 'text'), get(`${datum.state}/state.bin`), get(`${datum.state}/object.bin`),
    ]);
    const tLoad = Date.now();
    const pack = openPack({ kernelsJson, weights, stateJson, stateBin, objectBin });
    const K = makeProvider(jax, pack, { segment: Boolean(arg.segment) });
    const nChunks = pack.state.chunk_bounds.length;
    let chunk = 0;
    const log = [];
    const trace = await runSample(pack.at, pack.state, pack.settings, K, (m) =>
    {
      log.push(m);
      if (m.startsWith('step '))
      {
        chunk++;
        done = Math.min(1, 0.05 + 0.95 * chunk / nChunks);  // setup chunks can push the count past nChunks
        progress(done);
      }
    });
    const b64 = (f32) =>
    {
      const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
      let s = '';
      for (let i = 0; i < u8.length; i += 0x8000)
        s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
      return btoa(s);
    };
    return {
      id: datum.id,
      device,
      seconds: { load: (tLoad - t0) / 1000, sample: (Date.now() - tLoad) / 1000 },
      timing: K.timing,
      saved_step: trace.saved_step,
      saved_t: trace.saved_t,
      saved_positions: trace.saved_positions.map(b64),
      scene_hat: trace.scene_hat.map((h) => ({ shape: h.shape, data: b64(Float32Array.from(h.data)) })),
      chunk_logdensity: trace.chunk_logdensity,
      chunk_loglik: trace.chunk_loglik,
      step_size: trace.step_size,
      step_size_nuis: trace.step_size_nuis,
      scores: trace.scores,
      probe_ratio: trace.probe_ratio,
      block_release_step: trace.block_release_step,
      renoise_accept: trace.renoise_accept,
      gibbs_accept: trace.gibbs_accept,
      log,
    };
  }
  finally
  {
    clearInterval(keepAlive);
  }
}

if (typeof module !== 'undefined')
  module.exports = novamacWork;
