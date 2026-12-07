/**
 * @file    replay-data.js
 *          Reads what tools/replay.py writes: the arrays blob (float64 kept) and the captured loop-start
 *          state, resolved to JS values.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');

const TYPED = { float32: Float32Array, float64: Float64Array, int32: Int32Array, uint32: Uint32Array, uint8: Uint8Array };

function loadArrays(base)
{
  const man = JSON.parse(fs.readFileSync(base + '.json'));
  const b = fs.readFileSync(base + '.bin');
  const buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  const out = {};
  for (const m of man)
  {
    const T = TYPED[m.dtype];
    if (!T)
      throw new Error(`${m.name}: dtype ${m.dtype}`);
    out[m.name] = { data: new T(buf, m.offset, m.nbytes / T.BYTES_PER_ELEMENT), shape: m.shape, dtype: m.dtype };
  }
  return out;
}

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

module.exports = { loadArrays, resolve };
