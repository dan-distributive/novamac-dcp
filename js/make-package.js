#!/usr/bin/env node
/**
 * @file    make-package.js
 *          Builds the DCP package `novamac-dcp`: the sampler's modules (pack-load, kernel-provider, ir-run,
 *          accurate-math, ducc-fft, setup-tail, chunk-loop, host-prng) in one module.declare() file with a small
 *          loader, so a job deployed from a browser (which cannot bundle local files) can run dcp-work.js:
 *          job.requires(['jax-js/jax-js.js', 'novamac-dcp/novamac.js']) and arg.package = 'novamac.js'.
 *          './jax-js-dcp' resolves to the published jax-js package, which is the same patched bundle.
 *          Exports only load(name), not module.exports = ... (that breaks inside module.declare on workers).
 *          Usage: node make-package.js <version> [out dir]    (then publish <out dir>/package.dcp with Node 22)
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');

const version = process.argv[2];
if (!/^\d+\.\d+\.\d+$/.test(version || ''))
  throw new Error('usage: node make-package.js <x.y.z> [out dir]');
const out = path.resolve(process.argv[3] || path.join(__dirname, '..', 'package', 'publish-' + version));
const MODULES = ['pack-load', 'kernel-provider', 'ir-run', 'accurate-math', 'ducc-fft', 'setup-tail', 'chunk-loop', 'host-prng'];

const defs = MODULES.map((m) =>
{
  const src = fs.readFileSync(path.join(__dirname, m + '.js'), 'utf8');
  for (const r of src.matchAll(/require\('([^']+)'\)/g))
    if (!MODULES.includes(r[1].replace('./', '')))
      throw new Error(`${m}.js requires ${r[1]}, which the package does not contain`);
  return `  ${JSON.stringify('./' + m)}: function (require, module, exports) {\n${src}\n  },`;
}).join('\n');

const body = `// novamac.js: novamac-dcp ${version}, the novamac sampler on jax-js for DCP work functions (MIT).
// Source: https://github.com/dan-distributive/novamac-dcp (js/make-package.js). Needs the jax-js package.
module.declare([], function (require, exports, module) {
var outerRequire = require;
var defs = {
${defs}
};
var cache = {};
function load(name) {
  if (name === './jax-js-dcp')
    return outerRequire('jax-js.js');
  if (cache[name])
    return cache[name].exports;
  if (!defs[name])
    throw new Error('novamac-dcp: no module ' + name);
  var m = { exports: {} };
  cache[name] = m;
  defs[name](load, m, m.exports);
  return m.exports;
}
exports.load = load;
exports.version = ${JSON.stringify(version)};
});
`;
fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, 'novamac.js'), body);
fs.writeFileSync(path.join(out, 'package.dcp'),
  JSON.stringify({ name: 'novamac-dcp', version, files: { 'novamac.js': 'novamac.js' } }, null, 4) + '\n');
console.log('wrote', out, (body.length / 1e3).toFixed(0), 'KB,', MODULES.length, 'modules');
