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
