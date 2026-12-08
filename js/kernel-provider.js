/**
 * @file    kernel-provider.js
 *          The live kernel provider for chunk-loop.js: maps a logical call (runner rkey, hvp block...) to
 *          its IR kernel via the binding, compiles it once with ir-run.js, converts host arrays in and
 *          out, and keeps per-kernel timing. Used by live.js in Node and by the DCP work function.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const { compile } = require('./ir-run');

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/** FNV-1a over an array's bytes: compares runs call by call (globalThis.__novamacCallLog) */
function hash(data)
{
  const u8 = new Uint8Array(data.buffer || Float32Array.from(data).buffer, data.byteOffset || 0, data.byteLength ?? data.length * 4);
  let h = 0x811c9dc5;
  for (let i = 0; i < u8.length; i++)
    h = Math.imul(h ^ u8[i], 0x01000193);
  return (h >>> 0).toString(16).padStart(8, '0');
}

/** source: { binding, kernel(name) -> { ir, blob } }; opts.segment: ir-run's segmented mode. */
function makeProvider(jax, source, opts = {})
{
  const np = jax.numpy;
  const compiled = {};
  const timing = {};
  const T = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array };
  const kernel = (name) =>
  {
    if (!compiled[name])
    {
      const { ir, blob } = source.kernel(name);
      compiled[name] = { ir, k: compile(jax, ir, blob, { segment: opts.segment }) };
    }
    return compiled[name];
  };
  return {
    timing,
    async call(logical, ins)
    {
      const b = source.binding[JSON.stringify(logical)];
      if (!b)
        throw new Error(`no kernel bound to ${JSON.stringify(logical)} (the recorded run never made this call)`);
      const { ir, k } = kernel(b.kernel);
      const t0 = now();
      const xs = ins.map((x, i) =>
      {
        const v = ir.invars[i];
        if (x.data.length !== v.shape.reduce((a, d) => a * d, 1))
          throw new Error(`${b.kernel} in${i}: ${x.data.length} values for shape ${JSON.stringify(v.shape)}`);
        const data = v.dtype === 'bool' ? Array.from(x.data, (e) => e !== 0) : T[v.dtype].from(x.data);
        return jax.core.reshape(np.array(data, { dtype: v.dtype }), v.shape);
      });
      const res = k.call(...xs);
      const outs = [];
      for (const r of res)
      {
        const shape = r.shape;
        outs.push({ data: await r.data(), shape });
      }
      const ms = now() - t0;
      // diagnostics, off by default: a hash of every call's inputs and outputs, and one call's inputs kept
      const log = globalThis.__novamacCallLog;
      if (Array.isArray(log))
      {
        const n = log.length;
        log.push({ n, kernel: b.kernel, logical, ins: ins.map((x) => hash(x.data)), outs: outs.map((o) => hash(o.data)) });
        // __novamacCallRepeat = [n, k]: run call n k more times on the same inputs and log each output hash set
        const rep = globalThis.__novamacCallRepeat;
        if (Array.isArray(rep) && rep[0] === n)
        {
          const hs = [outs.map((o) => hash(o.data)).join(' ')], segs = [];
          for (let r = 0; r < rep[1]; r++)
          {
            const again = [];
            globalThis.__novamacSegCapture = [];
            for (const x of k.call(...ins.map((x, i) => jax.core.reshape(np.array(
              ir.invars[i].dtype === 'bool' ? Array.from(x.data, (e) => e !== 0) : T[ir.invars[i].dtype].from(x.data),
              { dtype: ir.invars[i].dtype }), ir.invars[i].shape))))
              again.push(hash(await x.data()));
            hs.push(again.join(' '));
            const cap = globalThis.__novamacSegCapture;
            globalThis.__novamacSegCapture = null;
            const sh = [];
            for (const seg of cap)
            {
              const parts = [];
              for (const a of seg)
                parts.push(hash(await a.data()));
              sh.push(parts.join(','));
            }
            segs.push(sh);
          }
          globalThis.__novamacRepeated = hs;
          globalThis.__novamacRepeatedSegs = segs;
        }
        const want = globalThis.__novamacCallDump;
        if (want === n || (Array.isArray(want) && want.includes(n)))
          (globalThis.__novamacDumped || (globalThis.__novamacDumped = [])).push(
            { n, kernel: b.kernel, logical, ins: ins.map((x) => ({ data: Array.from(x.data) })) });
      }
      const t = timing[b.kernel] || (timing[b.kernel] = { calls: 0, ms: 0, first: ms });
      t.calls++;
      t.ms += ms;
      return outs;
    },
    skip: async () => {},   // diagnostics the Python run made and the port leaves out (chunk-loop.js)
    outKeys: (logical) => source.binding[JSON.stringify(logical)].outKeys,
  };
}

module.exports = { makeProvider };
