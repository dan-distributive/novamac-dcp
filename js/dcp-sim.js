/**
 * @file    dcp-sim.js
 *          Runs dcp-work.js the way a DCP worker would, without a scheduler: the work function is rebuilt
 *          from its source text (as compute.for ships it) with only sandbox-style globals (require of the
 *          job.requires modules, progress, fetch, navigator.gpu; no process, no module), and the pack is
 *          served over HTTP from a local data server. Catches Node-only dependencies before a real job.
 *          Usage: node dcp-sim.js <pack dir> [webgpu|wasm] [--segment] [--object n]
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const http = require('http');
const path = require('path');

const DAWN = process.env.DAWN_NODE || '/Users/dandesjardins/DCP/dcp-mac-worker/build-arm64/DCP Worker.app/Contents/Resources/dawn.node';
const MODULES = ['./jax-js-dcp', './ir-run', './chunk-loop', './host-prng', './kernel-provider', './pack-load', './setup-tail', './accurate-math'];

(async () =>
{
  const argv = process.argv.slice(2);
  const [dir, device = 'webgpu'] = argv.filter((a, i) => !a.startsWith('--') && argv[i - 1] !== '--object');
  if (device === 'webgpu')
  {
    const dawn = require(DAWN);
    Object.assign(globalThis, dawn.globals || {});
    Object.defineProperty(globalThis.navigator, 'gpu', { value: dawn.create([]), configurable: true });
  }
  const server = http.createServer((req, res) =>
  {
    const root = path.resolve(dir);
    const file = path.resolve(root, '.' + path.posix.normalize(decodeURIComponent(req.url.split('?')[0])));
    if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile())
    {
      res.writeHead(404);
      res.end();
      return;
    }
    res.writeHead(200, { 'content-type': 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;

  // job.requires modules are evaluated without process (as in a sandbox), each once
  const loaded = new Map();
  const sandboxRequire = (name) =>
  {
    if (!MODULES.includes(name))
      throw new Error(`require('${name}'): not in job.requires`);
    if (!loaded.has(name))
    {
      const mod = { exports: {} };
      loaded.set(name, mod);
      const src = fs.readFileSync(path.join(__dirname, name + '.js'), 'utf8');
      new Function('require', 'module', 'exports', 'process', src)(sandboxRequire, mod, mod.exports, undefined);
    }
    return loaded.get(name).exports;
  };
  const updates = [];
  const progress = (f) => { updates.push([Date.now(), f]); };
  const source = fs.readFileSync(path.join(__dirname, 'dcp-work.js'), 'utf8');
  const fnText = source.slice(source.indexOf('async function novamacWork'), source.indexOf('\nif (typeof module'));
  const work = new Function('require', 'progress', 'process', 'module', 'exports', `return (${fnText});`)(
    sandboxRequire, progress, undefined, undefined, undefined);

  const t0 = Date.now();
  const obj = argv.includes('--object') ? argv[argv.indexOf('--object') + 1] : '0';
  const result = await work({ id: `sim-object-${obj}`, state: `${base}/objects/${obj}` }, { base, device, segment: argv.includes('--segment') });
  const wall = (Date.now() - t0) / 1000;
  server.close();
  const gaps = updates.slice(1).map(([t], i) => (t - updates[i][0]) / 1000);
  const json = JSON.stringify(result);
  console.log(result.log.filter((l) => l.startsWith('step ')).slice(-2).join('\n'));
  console.log(`\nwork function on ${result.device}: ${wall.toFixed(1)} s (load ${result.seconds.load.toFixed(1)} s); `
    + `${updates.length} progress calls, longest gap ${Math.max(0, ...gaps).toFixed(1)} s; result ${(json.length / 1e6).toFixed(2)} MB`);
  console.log('final log density', result.chunk_logdensity[result.chunk_logdensity.length - 1].map((v) => v.toFixed(1)).join(' '));
  fs.writeFileSync(path.join(dir, `sim-result-${result.device}.json`), json);
})().catch((e) =>
{
  console.error('sim FAILED:', e.stack);
  process.exit(2);
});
