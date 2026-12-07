/**
 * @file    host-prng.js
 *          JAX's threefry PRNG on the host, in plain JS: raw uint32[2] keys, jax_threefry_partitionable
 *          semantics (the default since jax 0.5). split() and uniform() match jax.random bit for bit, so
 *          the JS chunk loop draws the same keys as Python and replays line up.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';

const rotl = (v, d) => ((v << d) | (v >>> (32 - d))) >>> 0;

/** Threefry-2x32, 20 rounds: (key, counter) -> two uint32 words. */
function threefry2x32(k1, k2, x1, x2)
{
  const ks = [k1 >>> 0, k2 >>> 0, (k1 ^ k2 ^ 0x1BD11BDA) >>> 0];
  const R = [[13, 15, 26, 6], [17, 29, 16, 24]];
  let a = (x1 + ks[0]) >>> 0, b = (x2 + ks[1]) >>> 0;
  for (let i = 0; i < 5; i++)
  {
    for (const r of R[i % 2])
    {
      a = (a + b) >>> 0;
      b = (rotl(b, r) ^ a) >>> 0;
    }
    a = (a + ks[(i + 1) % 3]) >>> 0;
    b = (b + ks[(i + 2) % 3] + i + 1) >>> 0;
  }
  return [a, b];
}

/** jax.random.split(key, n) -> n keys, each [hi, lo]. */
function split(key, n = 2)
{
  return Array.from({ length: n }, (_, i) => threefry2x32(key[0], key[1], 0, i));
}

/** jax.random.bits(key, (n,)) for 32-bit words. */
function bits(key, n)
{
  return Array.from({ length: n }, (_, i) =>
  {
    const [a, b] = threefry2x32(key[0], key[1], 0, i);
    return (a ^ b) >>> 0;
  });
}

/** jax.random.uniform(key, (n,)) as float32 values in [0, 1). */
function uniform(key, n)
{
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  return bits(key, n).map((w) =>
  {
    u[0] = (w >>> 9) | 0x3F800000;
    return Math.fround(f[0] - 1);
  });
}

module.exports = { threefry2x32, split, bits, uniform };

if (require.main === module)
{
  const want = {
    split2: [[1797259609, 2579123966], [928981903, 3453687069]],
    split3: [[629071667, 2343584484], [629003988, 1317161160], [4128513521, 2345921600]],
    bits: [2932776407, 1811914268],
    uniform: [0.68284010887146, 0.421869158744812],
  };
  const got = { split2: split([0, 0]), split3: split([1, 2], 3), bits: bits([1, 2], 2), uniform: uniform([1, 2], 2) };
  for (const k of Object.keys(want))
    console.log(k.padEnd(8), JSON.stringify(got[k]) === JSON.stringify(want[k]) ? 'ok' : `WRONG ${JSON.stringify(got[k])}`);
}
