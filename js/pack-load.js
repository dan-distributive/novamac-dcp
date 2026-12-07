/**
 * @file    pack-load.js
 *          Opens a pack written by tools/pack.py from buffers (files in Node, fetched or job.requires'd
 *          bytes in a DCP worker): kernels sharing one weights blob, the logical-call binding, and the
 *          loop-start state and settings resolved to JS values.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';

const TYPED = { float32: Float32Array, float64: Float64Array, int32: Int32Array, uint32: Uint32Array, uint8: Uint8Array };
const toAB = (b) => (b instanceof ArrayBuffer ? b : b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));

/** Captured JSON -> JS values: arrays from the blob, "inf"/"nan" strings back to numbers. */
function resolve(v, arrays)
{
  if (v === 'inf')
    return Infinity;
  if (v === '-inf')
    return -Infinity;
  if (v === 'nan')
    return NaN;
  if (Array.isArray(v))
    return v.map((x) => resolve(x, arrays));
  if (v && typeof v === 'object')
  {
    if (typeof v.__array__ === 'string')
      return arrays[v.__array__];
    const o = {};
    for (const [k, x] of Object.entries(v))
      o[k] = resolve(x, arrays);
    return o;
  }
  return v;
}

/** One job's kernels and one object: kernelsJson, stateJson: text or object; weights, stateBin, objectBin:
 *  ArrayBuffer or Buffer (objectBin: the object's data constants, tools/pack.py). */
function openPack({ kernelsJson, weights, stateJson, stateBin, objectBin })
{
  const k = typeof kernelsJson === 'string' ? JSON.parse(kernelsJson) : kernelsJson;
  const st = typeof stateJson === 'string' ? JSON.parse(stateJson) : stateJson;
  const blob = { shared: toAB(weights), obj: toAB(objectBin) }, sb = toAB(stateBin);
  const arrays = {};
  for (const m of st.arrays)
  {
    const T = TYPED[m.dtype];
    arrays[m.name] = { data: new T(sb, m.offset, m.nbytes / T.BYTES_PER_ELEMENT), shape: m.shape, dtype: m.dtype };
  }
  return {
    binding: k.binding,
    kernel: (name) => ({ ir: k.kernels[name], blob }),
    at: st.loop_start.at || 'loop',
    state: resolve(st.loop_start.state, arrays),
    settings: resolve(st.loop_start.settings, arrays),
  };
}

module.exports = { openPack, resolve };
