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
  // Browser sandboxes hide AbortController (defined but undefined), while dcp-client's fetch polyfill tests
  // `'AbortController' in self` and then calls `new AbortController()`; install a minimal one until that is fixed.
  // The sandbox stores what is assigned to a hidden global, so the polyfill then sees this class.
  if (typeof AbortController !== 'function')
    self.AbortController = class AbortController
    {
      constructor()
      {
        const listeners = [];
        this.signal = { aborted: false, reason: undefined, onabort: null,
          addEventListener: (type, fn) => { if (type === 'abort') listeners.push(fn); },
          removeEventListener: (type, fn) => { const i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); },
          throwIfAborted() { if (this.aborted) throw this.reason; } };
        this.abort = (reason) =>
        {
          if (this.signal.aborted)
            return;
          this.signal.aborted = true;
          this.signal.reason = reason;
          for (const fn of [...listeners, this.signal.onabort].filter(Boolean))
            fn({ type: 'abort' });
        };
      }
    };
  const t0 = Date.now();
  let done = 0;
  progress(0);
  // the first chunk includes compiling every kernel (tens of seconds): keep the scheduler informed
  const keepAlive = setInterval(() => progress(done), 15000);
  let stage = 'loading modules';
  const gpuInfo = { errors: [] };
  let nonFiniteReport = [];
  const sizes = {};
  try
  {
    // From a browser the modules come as one published package (arg.package, see make-package.js);
    // from Node, job.requires bundles them as separate local modules.
    const lib = arg.package ? require(arg.package) : null;
    const load = (name) => (lib ? lib.load(name) : require(name));
    const { jax } = load('./jax-js-dcp');
    const { openPack } = load('./pack-load');
    const { makeProvider } = load('./kernel-provider');
    const { runSample } = load('./setup-tail');

    // Record the GPU's validation errors and key limits, so a slice that fails on an unfamiliar WebGPU stack
    // (Safari/WebKit, iOS) says why. Passive: listeners only, nothing changes the computation.
    if (globalThis.GPUAdapter && GPUAdapter.prototype.requestDevice && !GPUAdapter.prototype.__novamacWrapped)
    {
      const requestDevice = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function (desc)
      {
        const device = await requestDevice.call(this, desc);
        const L = device.limits;
        gpuInfo.limits = { buffer: L.maxBufferSize, binding: L.maxStorageBufferBindingSize,
          storagePerStage: L.maxStorageBuffersPerShaderStage, workgroup: L.maxComputeInvocationsPerWorkgroup,
          uniformAlign: L.minUniformBufferOffsetAlignment, uniformBinding: L.maxUniformBufferBindingSize };
        device.addEventListener('uncapturederror', (e) =>
        {
          if (gpuInfo.errors.length < 5)
            gpuInfo.errors.push(String((e.error && e.error.message) || e.error || e).slice(0, 300));
        });
        device.lost.then((info) => { gpuInfo.lost = `${info.reason}: ${info.message}`.slice(0, 200); });
        return device;
      };
      GPUAdapter.prototype.__novamacWrapped = true;
      // a mapped range shorter than asked (seen as an out-of-bounds TypedArray.set in jax-js's combineUniforms on iOS)
      if (globalThis.GPUBuffer && GPUBuffer.prototype.getMappedRange && !GPUBuffer.prototype.__novamacWrapped)
      {
        const gmr = GPUBuffer.prototype.getMappedRange;
        GPUBuffer.prototype.getMappedRange = function (offset, size)
        {
          const r = gmr.apply(this, arguments);
          const want = size === undefined ? this.size - (offset || 0) : size;
          if (r && r.byteLength !== want && (gpuInfo.shortMaps = gpuInfo.shortMaps || []).length < 5)
            gpuInfo.shortMaps.push({ bufferSize: this.size, offset: offset || 0, size: size === undefined ? null : size, got: r.byteLength, usage: this.usage });
          return r;
        };
        GPUBuffer.prototype.__novamacWrapped = true;
      }
    }
    // Optional jax-js / novamac switches from the job (e.g. {__jaxRowReduce: false}) to bisect a device's failure;
    // only these two prefixes are accepted, and the defaults stand when the job sends none.
    for (const [k, v] of Object.entries(arg.switches || {}))
      if (/^__(jax|novamac)[A-Za-z0-9]+$/.test(k))
        globalThis[k] = v;
    // XLA-matching math (the parity mode) unless the job turns it off
    globalThis.__novamacAccurateMath = arg.accurate !== false;
    await jax.init();
    const device = arg.device || (globalThis.navigator && navigator.gpu ? 'webgpu' : 'wasm');
    jax.defaultDevice(device);

    // Downloads are checked against the server's Content-Length: browser sandboxes route fetch through a
    // polyfill, and a short or re-encoded body otherwise surfaces later as an out-of-bounds typed-array view.
    const get = async (url, kind) =>
    {
      // Binaries come in 1 MiB ranges: in Safari's DCP sandbox a large binary body arrives with everything after
      // its first MiB corrupted (size intact), so no single response may exceed that (roadmap constraints doc).
      if (kind !== 'text' && arg.rangedFetch !== false)
      {
        const PART = 1048576;
        const parts = [];
        let total = 0;
        for (let start = 0; ; start += PART)
        {
          const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + PART - 1}` } });
          if (r.status === 416 && start > 0)  // the file is an exact multiple of PART: done
            break;
          if (r.status === 200)  // the server ignored Range: use the whole body
          {
            if (start !== 0)
              throw new Error(`fetch ${url}: range ${start} answered with the whole file`);
            const whole = await r.arrayBuffer();
            sizes[url.slice(url.lastIndexOf('/') + 1)] = `${whole.byteLength} (no ranges)`;
            return whole;
          }
          if (r.status !== 206)
            throw new Error(`fetch ${url}: HTTP ${r.status} for range ${start}`);
          const part = new Uint8Array(await r.arrayBuffer());
          if (part.length > PART)
            throw new Error(`fetch ${url}: range ${start} gave ${part.length} bytes, more than asked`);
          parts.push(part);
          total += part.length;
          if (part.length < PART)
            break;
        }
        const out = new Uint8Array(total);
        parts.reduce((at, p) => (out.set(p, at), at + p.length), 0);
        const body = out.buffer;
        const name = url.slice(url.lastIndexOf('/') + 1);
        sizes[name] = `${total} in ${parts.length} ranges`;
        if (arg.findNonFinite)
        {
          let h = 0x811c9dc5;
          for (let i = 0; i < out.length; i++)
            h = Math.imul(h ^ out[i], 16777619);
          sizes[name] += ` fnv ${(h >>> 0).toString(16)}`;
        }
        return body;
      }
      const res = await fetch(url);
      if (!res.ok)
        throw new Error(`fetch ${url}: HTTP ${res.status}`);
      const header = (h) => (res.headers && res.headers.get ? res.headers.get(h) : null);
      // a compressed response's Content-Length is the compressed size: no check then
      const expected = header('content-encoding') ? null : Number(header('content-length')) || null;
      const body = kind === 'text' ? await res.text() : await res.arrayBuffer();
      const got = kind === 'text' ? new TextEncoder().encode(body).length : body.byteLength;
      const name = url.slice(url.lastIndexOf('/') + 1);
      sizes[name] = expected === null ? got : `${got}/${expected}`;
      if (arg.findNonFinite)
      {
        // FNV-1a over the bytes, to compare with the file on the server (is the download intact?)
        const u8 = kind === 'text' ? new TextEncoder().encode(body) : new Uint8Array(body);
        let h = 0x811c9dc5;
        for (let i = 0; i < u8.length; i++)
          h = Math.imul(h ^ u8[i], 16777619);
        sizes[name] += ` fnv ${(h >>> 0).toString(16)}`;
        // for large binaries, which 1 MiB blocks differ: the first ones, as block:fnv (compared on the host)
        if (kind !== 'text' && u8.length > 8 * 1048576)
        {
          const blocks = [];
          for (let b = 0; b * 1048576 < u8.length && blocks.length < 40; b++)
          {
            let hb = 0x811c9dc5;
            const end = Math.min(u8.length, (b + 1) * 1048576);
            for (let i = b * 1048576; i < end; i++)
              hb = Math.imul(hb ^ u8[i], 16777619);
            blocks.push((hb >>> 0).toString(16));
          }
          sizes[name + ':blocks'] = blocks.join(',');
        }
      }
      if (expected !== null && got !== expected)
        throw new Error(`fetch ${name}: got ${got} bytes, the server sent ${expected} (download altered in this sandbox)`);
      return body;
    };
    const [kernelsJson, weights, stateJson, stateBin, objectBin] = await Promise.all([
      get(`${arg.base}/kernels.json`, 'text'), get(`${arg.base}/weights.bin`),
      get(`${datum.state}/state.json`, 'text'), get(`${datum.state}/state.bin`), get(`${datum.state}/object.bin`),
    ]);
    stage = 'unpacking';
    const tLoad = Date.now();
    let pack;
    try
    {
      pack = openPack({ kernelsJson, weights, stateJson, stateBin, objectBin });
    }
    catch (e)
    {
      throw new Error(`unpacking failed (${e.message}); downloaded bytes ${JSON.stringify(sizes)}`);
    }
    // Sampler overrides: host-side settings the JS loop reads (step-size adaptation, save cadence), and the
    // sampler's random stream, replaced by jax.random.key(seed) at the step-size search. The schedule,
    // chain count and leapfrog steps are compiled into the kernels and cannot change here.
    if (arg.settings)
      Object.assign(pack.settings, arg.settings);
    const seed = Number.isInteger(datum.seed) ? datum.seed : arg.seed;
    if (Number.isInteger(seed))
      pack.state.rng = { data: Uint32Array.of(0, seed >>> 0), shape: [2] };
    stage = 'compiling and sampling';
    const K = makeProvider(jax, pack, { segment: Boolean(arg.segment) });
    // Debug switch (arg.findNonFinite): report the first kernel calls whose outputs hold NaN or infinity,
    // to locate a device whose WebGPU computes wrongly (e.g. Safari/WebKit). Host-side checks only.
    const nonFinite = [];
    nonFiniteReport = nonFinite;
    if (arg.findNonFinite)
    {
      const call = K.call.bind(K);
      const bad = (d) =>
      {
        let n = 0;
        if (d && typeof d.length === 'number' && !(d instanceof Int32Array) && !(d instanceof Uint32Array) && !(d instanceof Uint8Array))
          for (let i = 0; i < d.length; i++)
            if (typeof d[i] === 'number' && !Number.isFinite(d[i]))
              n++;
        return n;
      };
      let calls = 0;
      K.call = async (logical, ins) =>
      {
        // arg.findNonFiniteEqn: on the first call, count non-finite outputs per equation (no-jit mode)
        const eqnMode = arg.findNonFiniteEqn && calls === 0;
        if (eqnMode)
        {
          globalThis.__novamacNoJit = true;
          globalThis.__novamacEqnCheck = [];
        }
        const outs = await call(logical, ins);
        if (eqnMode)
        {
          const chk = globalThis.__novamacEqnCheck;
          globalThis.__novamacEqnCheck = null;
          const flagged = new Set(), firsts = [];
          for (const c of chk)
          {
            const nbad = (await c.bad.data())[0];
            if (nbad > 0)
            {
              const fresh = !c.ins.some((a) => flagged.has(a));
              if (c.id)
                flagged.add(c.id);
              if (firsts.length < 12 && (fresh || firsts.length < 3))
                firsts.push({ eqn: chk.indexOf(c), prim: c.prim, shape: c.shape, nonFinite: nbad, fresh, ins: c.ins.slice(0, 4) });
            }
          }
          nonFinite.push({ eqnsChecked: chk.length, firstNonFinite: firsts });
        }
        const n = calls++;
        if (nonFinite.length < 4)
        {
          const outBad = outs.map((o) => bad(o.data));
          // how many outputs came back entirely zero, and a peek at the first values (read-back check)
          const zeros = outs.map((o) => (o.data && o.data.length && Array.prototype.every.call(o.data, (v) => v === 0) ? 1 : 0));
          if (outBad.some((c) => c > 0))
            nonFinite.push({ call: n, logical, inputsBad: ins.map((x) => bad(x.data)), outputsBad: outBad, allZero: zeros,
              peek: outs.slice(0, 6).map((o) => Array.from(o.data.slice ? o.data.slice(0, 3) : [])),
              shapes: outs.map((o) => o.shape) });
        }
        return outs;
      };
    }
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
    stage = 'encoding results';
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
      seed: Number.isInteger(seed) ? seed : null,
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
  catch (e)
  {
    // say where it failed: one line of slice error is all the launcher sees
    const where = String((e && e.stack) || '').split('\n').slice(0, 4).map((l) => l.trim()).join(' | ');
    const gpu = gpuInfo.limits || gpuInfo.errors.length || gpuInfo.lost ? ` gpu ${JSON.stringify(gpuInfo)}` : '';
    const nf = (nonFiniteReport.length ? ` nonFinite ${JSON.stringify(nonFiniteReport.slice(0, 1))}` : '') + (arg.findNonFinite ? ` files ${JSON.stringify(sizes)}` : '');
    throw new Error(`${stage}: ${(e && e.message) || e} [${where}]${gpu}${nf}`);
  }
  finally
  {
    clearInterval(keepAlive);
  }
}

if (typeof module !== 'undefined')
  module.exports = novamacWork;
