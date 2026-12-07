/**
 * @file    parity.js
 *          Runs one IR kernel on jax-js (cpu, wasm or webgpu) on the inputs JAX saw, and compares with JAX's
 *          float32 outputs and its float64 reference: max abs / max rel error per output, timing.
 *          Usage: node parity.js <kernel dir> <name> [device] [--nojit] [--reps N]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { loadIR, compile, blobArray } = require('./ir-run');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';

function readNpyF64(file)
{
  const b = fs.readFileSync(file);
  const hlen = b.readUInt16LE(8);
  const start = 10 + hlen;
  return new Float64Array(b.buffer.slice(b.byteOffset + start, b.byteOffset + b.byteLength));
}

async function main()
{
  const argv = process.argv.slice(2);
  const [dir, name] = argv;
  const device = argv[2] && !argv[2].startsWith('--') ? argv[2] : 'webgpu';
  const reps = argv.includes('--reps') ? Number(argv[argv.indexOf('--reps') + 1]) : 3;
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    const gpu = dawn.create([]);
    Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true });
  }
  const { jax } = require('./jax-js-dcp.js');
  await jax.init();
  jax.defaultDevice(device);
  const { ir, blob } = loadIR(dir, name);
  const refMan = JSON.parse(fs.readFileSync(path.join(dir, name + '.ref.json'), 'utf8'));
  const refBuf = fs.readFileSync(path.join(dir, name + '.ref.bin'));
  const refBlob = refBuf.buffer.slice(refBuf.byteOffset, refBuf.byteOffset + refBuf.byteLength);
  const recs = refMan.map((r) => ({ ...r, nbytes: r.shape.reduce((a, b) => a * b, 1) * 4 }));
  const ins = recs.filter((r) => !r.name.startsWith('out'));
  const outs = recs.filter((r) => r.name.startsWith('out'));
  const ref64 = readNpyF64(path.join(dir, name + '.ref64.npy'));

  let t0 = performance.now();
  const k = compile(jax, ir, blob, { jit: !argv.includes('--nojit') });
  const tLoad = performance.now() - t0;
  const times = [];
  let got;
  for (let r = 0; r < reps; r++)
  {
    const xs = ins.map((rec) => blobArray(jax, refBlob, rec));
    t0 = performance.now();
    const res = k.call(...xs);
    got = [];
    for (const a of res)
      got.push(await a.data());
    times.push(performance.now() - t0);
  }
  let off64 = 0;
  const report = [];
  outs.forEach((rec, i) =>
  {
    const f32 = new Float32Array(refBlob, rec.offset, rec.nbytes / 4);
    const n = f32.length, g = got[i];
    let maxAbs32 = 0, maxAbs64 = 0, maxRef = 0, refAbs32 = 0;
    for (let j = 0; j < n; j++)
    {
      const r64 = ref64[off64 + j];
      maxAbs32 = Math.max(maxAbs32, Math.abs(g[j] - f32[j]));
      maxAbs64 = Math.max(maxAbs64, Math.abs(g[j] - r64));
      refAbs32 = Math.max(refAbs32, Math.abs(f32[j] - r64));
      maxRef = Math.max(maxRef, Math.abs(r64));
    }
    off64 += n;
    report.push({ out: rec.name, shape: rec.shape, maxRef: +maxRef.toPrecision(4),
      jsVsJax32: +(maxAbs32 / maxRef).toExponential(2), jsVsF64: +(maxAbs64 / maxRef).toExponential(2),
      jax32VsF64: +(refAbs32 / maxRef).toExponential(2) });
  });
  console.log(JSON.stringify({ kernel: name, device, eqns: ir.eqns.length, loadMs: Math.round(tLoad),
    callMs: times.map((t) => Math.round(t)), report }, null, 1));
}
main().catch((e) => { console.error(e); process.exit(1); });
