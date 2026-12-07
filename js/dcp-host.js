/**
 * @file    dcp-host.js
 *          Launches novamac on DCP: one slice per object, each sampled by dcp-work.js in a worker sandbox.
 *          Workers fetch the pack (kernels + weights) and each object's state from a data server they can
 *          reach (--server); the scheduler sees only the work function, URLs and results.
 *          Environment (as dcp-sovereign-ai): DCP_GROUP=<attachKey>:<attachSecret>; DCP_API_KEY owns the job
 *          (Dan: the keychain item dcp-job-api-key); ~/.dcp/default.keystore pays.
 *          Usage: node dcp-host.js --server http://<host>:<port> --objects <id,id,...> [--out dir] [--segment]
 *          The server must serve <server>/pack/{kernels.json,weights.bin} and <server>/<id>/{state.json,state.bin}.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const fs = require('fs');
const path = require('path');

const option = (name, dflt) =>
{
  const i = process.argv.indexOf('--' + name);
  return i >= 0 ? process.argv[i + 1] : dflt;
};

(async () =>
{
  const server = option('server');
  const ids = (option('objects') || '').split(',').filter(Boolean);
  const out = option('out', 'dcp-results');
  const [attachKey, attachSecret] = (process.env.DCP_GROUP || '').split(':');
  if (!server || !ids.length || !attachKey || !attachSecret)
    throw new Error('need --server, --objects and DCP_GROUP=<attachKey>:<attachSecret>');
  await require('dcp-client').init();
  if (process.env.DCP_API_KEY)
    await require('dcp/identity').set(process.env.DCP_API_KEY);
  const compute = require('dcp/compute');

  const base = server.replace(/\/$/, '');
  const data = ids.map((id) => ({ id, state: `${base}/${id}` }));
  const arg = { base: `${base}/pack`, segment: process.argv.includes('--segment') };
  const job = compute.for(data, String(require('./dcp-work')), [arg]);
  job.computeGroups = [{ attachKey, attachSecret }];
  job.public.name = `novamac PoC: ${ids.length} object(s)`;
  job.requires(['./jax-js-dcp', './ir-run', './chunk-loop', './host-prng', './kernel-provider', './pack-load', './setup-tail', './accurate-math']);
  job.requirements.environment = { webgpu: true };
  fs.mkdirSync(out, { recursive: true });
  job.on('accepted', () => console.log('job', job.id));
  job.on('status', (s) => console.log('status', JSON.stringify(s)));
  job.on('error', (e) => console.log('[slice error]', e.message));
  job.on('console', (e) => console.log('[worker]', e.message));
  job.on('result', (ev) =>
  {
    const r = ev.result;
    fs.writeFileSync(path.join(out, `${r.id}.json`), JSON.stringify(r));
    if (!r || !r.seconds)
      return console.log('result without timing:', JSON.stringify(r).slice(0, 300));
    console.log(`result ${r.id}: ${r.device}, load ${r.seconds.load.toFixed(1)} s, sample ${r.seconds.sample.toFixed(1)} s`);
  });
  const results = await job.exec();
  console.log(`done: ${Array.from(results).length} results in ${out}/`);
  process.exit(0);
})().catch((e) =>
{
  console.error(e);
  process.exit(1);
});
