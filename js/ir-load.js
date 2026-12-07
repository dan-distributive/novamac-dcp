/**
 * @file    ir-load.js
 *          Node-only: reads one dumped kernel (<name>.json + <name>.bin) for ir-run.js. Kept out of
 *          ir-run.js so that file bundles into a DCP sandbox (no fs there; kernels come from pack-load.js).
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');

function loadIR(dir, name)
{
  const ir = JSON.parse(fs.readFileSync(path.join(dir, name + '.json'), 'utf8'));
  const buf = fs.readFileSync(path.join(dir, name + '.bin'));
  const blob = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return { ir, blob };
}

module.exports = { loadIR };
