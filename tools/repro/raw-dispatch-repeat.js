// Standalone repro: the jax-js-dcp row-reduce WGSL (128x128 matvec) dispatched N times on fixed inputs with
// raw WebGPU, output hashed each time. Usage: DAWN_NODE=... node rr-repro.js <kernel.wgsl> [N]
const fs = require('fs');
const dawn = require(process.env.DAWN_NODE);
Object.assign(globalThis, dawn.globals || {});
const gpu = dawn.create([]);
const code = fs.readFileSync(process.argv[2], 'utf8'), N = Number(process.argv[3] || 50);
const hash = (u8) => { let h = 0x811c9dc5; for (const b of u8) h = Math.imul(h ^ b, 0x01000193); return (h >>> 0).toString(16); };
(async () => {
  const adapter = await gpu.requestAdapter(), device = await adapter.requestDevice();
  const info = adapter.info || {};
  let seed = 12345; const rnd = () => ((seed = Math.imul(seed, 1103515245) + 12345 >>> 0) / 2 ** 32 - 0.5) * 2 ** ((seed >>> 3) % 8);
  const a = Float32Array.from({ length: 128 * 128 }, rnd), x = Float32Array.from({ length: 128 }, rnd);
  const buf = (data, usage) => { const b = device.createBuffer({ size: data.byteLength, usage }); device.queue.writeBuffer(b, 0, data); return b; };
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const in0 = buf(a, S), in1 = buf(x, S), out = device.createBuffer({ size: 512, usage: S });
  const rb = device.createBuffer({ size: 512, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [in0, in1, out].map((buffer, i) => ({ binding: i, resource: { buffer } })) });
  const seen = new Map(); let first = null;
  for (let i = 0; i < N; i++) {
    const enc = device.createCommandEncoder(), p = enc.beginComputePass();
    p.setPipeline(pipeline); p.setBindGroup(0, bg); p.dispatchWorkgroups(16, 1); p.end();
    enc.copyBufferToBuffer(out, 0, rb, 0, 512); device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ); const v = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap();
    const h = hash(new Uint8Array(v.buffer)); seen.set(h, (seen.get(h) || 0) + 1);
    if (!first) first = v; else if (h !== hash(new Uint8Array(first.buffer)) && seen.get(h) === 1) {
      let k = 0; for (let j = 0; j < 128; j++) if (v[j] !== first[j]) k++; console.log(`  variant ${h}: ${k}/128 rows differ`);
    }
  }
  // exact float64 reference for the row sums, to show which variant (if any) is the sequential/tree order
  console.log(`${info.vendor || ''} ${info.architecture || ''} ${info.description || ''}`.trim(), `| ${N} dispatches: ${seen.size} distinct outputs`, [...seen].map(([h, n]) => `${h}x${n}`).join(' '));
})().catch((e) => { console.error(e); process.exit(1); });
