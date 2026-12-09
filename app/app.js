/**
 * @file    app.js
 *          novamac launcher: catalogue browser, sampler configuration, DCP deployment (or a dry run with
 *          simulated results, ?simulate), and result decoding: posterior fluxes and positions read from the
 *          saved positions with the pack's layout.json, compared with the catalogue's injected truth.
 *          Everything that comes back from workers is untrusted: it reaches the page through textContent,
 *          attributes and canvas pixels only.
 * @author  Dan Desjardins, with Claude Code
 * @date    December 2026
 */
'use strict';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const SIMULATE = query.has('simulate');
const ON_PEOPLE = location.hostname === 'people.distributive.network';
const DATA = new URL(query.get('data') || (ON_PEOPLE ? '../novamac-data/'
  : 'https://people.distributive.network/dandesjardins/novamac-data/'), location.href).href;
const PACKAGES = ['jax-js/jax-js.js', 'novamac-dcp/novamac.js'];
// Seconds per slice on a T4 after the kernels are compiled, and the first slice's extra compile time
const SLICE_SECONDS = { 32: 40, 128: 110 };
const COMPILE_SECONDS = { 32: 25, 128: 60 };
const TILE = 48, GAP = 2;
const PRIMARY_OVERRIDES = ['target_acceptance', 'initial_step_size', 'hold_step_factor'];
const OVERRIDE_LABELS = {
  target_acceptance: ['Target acceptance', 'The acceptance rate each chain\'s step size is steered toward.'],
  acceptance_tol: ['Tolerance', 'No change while acceptance is within this of the target.'],
  initial_step_size: ['Initial step size', 'Where the doubling/halving search starts.'],
  initial_step_clip: ['Search clip factor', 'Each chain\'s searched step is kept within this factor of the median.'],
  hold_step_factor: ['Hold step factor', 'Step-size scale applied when the hold (posterior sampling) starts.'],
  step_up: ['Step up', 'Growth factor when acceptance is too high.'],
  step_down: ['Step down', 'Shrink factor when acceptance is too low.'],
  step_up_warmup: ['Step up (warmup)', 'Growth factor during warmup.'],
  step_down_warmup: ['Step down (warmup)', 'Shrink factor during warmup.'],
};

const state = {
  catalogue: null, layouts: {}, size: 32, selected: new Set(), results: new Map(), job: null, running: false,
  active: null, previews: {},
};

// ---------------------------------------------------------------------------
// small DOM and number helpers
// ---------------------------------------------------------------------------
function el(tag, attrs, children)
{
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {}))
  {
    if (k === 'text')
      e.textContent = v;
    else if (k === 'class')
      e.className = v;
    else if (k.startsWith('on'))
      e.addEventListener(k.slice(2), v);
    else
      e.setAttribute(k, v);
  }
  for (const c of [].concat(children || []))
    e.append(c);
  return e;
}
const SVG_NS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs, text)
{
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {}))
    e.setAttribute(k, v);
  if (text !== undefined)
    e.textContent = text;
  return e;
}
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');
const mag = (f) => 27.5 - 2.5 * Math.log10(f);
function quantile(sorted, q)
{
  if (!sorted.length)
    return NaN;
  const p = (sorted.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
}
function b64ToF32(s)
{
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++)
    u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}
function gauss()
{
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function log(msg, cls)
{
  const line = el('div', { text: `${new Date().toLocaleTimeString()}  ${msg}` });
  if (cls)
    line.className = cls;
  $('log').append(line);
  $('log').scrollTop = $('log').scrollHeight;
}

// ---------------------------------------------------------------------------
// hero sky
// ---------------------------------------------------------------------------
function drawSky()
{
  const c = $('sky'), r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  c.width = r.width * dpr;
  c.height = r.height * dpr;
  const g = c.getContext('2d');
  let seed = 1987;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 260; i++)
  {
    const x = rnd() * c.width, y = rnd() * c.height, b = rnd();
    g.fillStyle = `rgba(${200 + 55 * rnd()},${210 + 45 * rnd()},255,${0.15 + 0.6 * b * b})`;
    g.fillRect(x, y, dpr * (b > 0.97 ? 2 : 1), dpr * (b > 0.97 ? 2 : 1));
  }
  const sx = c.width * 0.86, sy = c.height * 0.38, R = 70 * dpr;
  const grd = g.createRadialGradient(sx, sy, 0, sx, sy, R);
  grd.addColorStop(0, 'rgba(255,255,255,0.95)');
  grd.addColorStop(0.08, 'rgba(255,230,190,0.6)');
  grd.addColorStop(0.4, 'rgba(255,120,60,0.12)');
  grd.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grd;
  g.fillRect(sx - R, sy - R, 2 * R, 2 * R);
  g.strokeStyle = 'rgba(220,235,255,0.35)';
  g.lineWidth = dpr;
  for (const a of [0.14, 1.19, 2.24])
  {
    g.beginPath();
    g.moveTo(sx - Math.cos(a) * R * 0.8, sy - Math.sin(a) * R * 0.8);
    g.lineTo(sx + Math.cos(a) * R * 0.8, sy + Math.sin(a) * R * 0.8);
    g.stroke();
  }
}

// ---------------------------------------------------------------------------
// catalogue
// ---------------------------------------------------------------------------
async function getJson(url)
{
  const res = await fetch(url);
  if (!res.ok)
    throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}
async function layout(size)
{
  if (!state.layouts[size])
    state.layouts[size] = await getJson(`${DATA}pack-${size}/layout.json`);
  return state.layouts[size];
}
function visibleObjects()
{
  const cat = state.catalogue;
  if (!cat)
    return [];
  const phase = $('phaseFilter').value;
  const magMax = parseFloat($('magMax').value);
  const snrMin = parseFloat($('snrMin').value) || 0;
  const list = cat.objects.filter((o) => available(o) && (!phase || o.sn.phase === phase)
    && (!Number.isFinite(magMax) || o.sn.peak_mag <= magMax) && o.derived.peak_snr >= snrMin);
  const key = { index: (o) => o.index, mag: (o) => o.sn.peak_mag, snr: (o) => -o.derived.peak_snr,
    sep: (o) => o.sn.separation_arcsec }[$('sortBy').value];
  return list.sort((a, b) => key(a) - key(b));
}
// a size may have fewer objects than the catalogue (catalogue.json counts: the first n)
function available(o, size = state.size)
{
  const n = (state.catalogue.counts || {})[size];
  return n === undefined || o.index < n;
}
function renderSizes()
{
  const seg = $('sizeSeg');
  seg.replaceChildren();
  for (const s of state.catalogue.sizes)
  {
    const b = el('button', { type: 'button', 'aria-pressed': String(s === state.size),
      text: `${s} px · ~${SLICE_SECONDS[s] || '?'} s`,
      onclick: async () =>
      {
        state.size = s;
        for (const i of [...state.selected])
          if (!available(state.catalogue.objects[i]))
            state.selected.delete(i);
        renderSizes();
        renderGrid();
        await renderSchedule();
        updateEstimate();
      } });
    seg.append(b);
  }
}
function renderGrid()
{
  const grid = $('grid');
  grid.replaceChildren();
  const list = visibleObjects();
  for (const o of list)
  {
    const labels = el('div', { class: 'film-labels' });
    const nT = state.catalogue.n_template;
    for (let k = 0; k < nT + state.catalogue.n_sn; k++)
      labels.append(el('span', { class: k >= nT ? 'sn-ep' : '', text: k >= nT ? `SN${k - nT + 1}` : `T${k + 1}` }));
    labels.append(el('span', { class: 'diff', text: 'Δ' }));
    const card = el('div', { class: 'sn' + (state.selected.has(o.index) ? ' selected' : ''), role: 'checkbox', tabindex: '0',
      'aria-checked': String(state.selected.has(o.index)) }, [
      el('div', { class: 'top' }, [el('span', { class: 'name', text: o.name }),
        el('span', { class: 'note', text: `m = ${fmt(o.sn.peak_mag, 2)}` }), el('span', { class: 'tick', text: '✓' })]),
      el('img', { class: 'film', src: `${DATA}previews/${state.size}/${o.index}.png`, alt: `${o.name}: 8 epochs and the difference image`,
        loading: 'lazy' }),
      labels,
      el('div', { class: 'chips' }, [
        el('span', { class: `chip phase-${o.sn.phase}`, text: o.sn.phase }),
        el('span', { class: 'chip', text: `S/N ${fmt(o.derived.peak_snr, 0)}` }),
        el('span', { class: 'chip', text: `${fmt(o.sn.separation_arcsec, 2)}″ from host` }),
        el('span', { class: 'chip', text: `seeing ${fmt(o.derived.fwhm_arcsec, 2)}″` }),
        el('span', { class: 'chip', text: `σ ${fmt(o.noise, 2)}` }),
      ]),
    ]);
    const toggle = () =>
    {
      if (state.selected.has(o.index))
        state.selected.delete(o.index);
      else
        state.selected.add(o.index);
      card.classList.toggle('selected');
      card.setAttribute('aria-checked', String(state.selected.has(o.index)));
      updateSelection();
    };
    card.addEventListener('click', toggle);
    card.addEventListener('keydown', (ev) => { if (ev.key === ' ' || ev.key === 'Enter') { ev.preventDefault(); toggle(); } });
    grid.append(card);
  }
  $('catalogueSummary').textContent = `${list.length} of ${state.catalogue.objects.length} shown`;
  updateSelection();
}
function updateSelection()
{
  $('selCount').textContent = `${state.selected.size} selected`;
  updateEstimate();
}

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------
async function renderSchedule()
{
  const L = await layout(state.size);
  const s = L.schedule;
  const box = $('schedule');
  box.replaceChildren();
  const rows = [['chains', L.chains], ['steps', `${s.total_steps} in ${s.chunks} chunks of ${s.chunk_steps}`],
    ['warmup', `${s.warmup_steps} steps`], ['anneal', `${s.anneal_steps} steps from t = ${fmt(s.t_start, 2)}`],
    ['hold', `${s.hold_steps} steps from step ${s.hold_start}`], ['draws', `saved every ${s.save_every} from step ${s.draws_from}`],
    ['parameters', `${L.dim} (${L.n_scene} scene pixels)`]];
  for (const [k, v] of rows)
    box.append(el('div', {}, [el('b', { text: k.padEnd(11, ' ') }), document.createTextNode(String(v))]));
  const f = $('overrideFields');
  if (!f.childElementCount)
  {
    const more = el('details', {}, [el('summary', { text: 'More adaptation settings' })]);
    for (const [k, v] of Object.entries(L.defaults))
    {
      const [label, help] = OVERRIDE_LABELS[k] || [k, ''];
      const field = el('div', { class: 'field' }, [el('span', { text: label }),
        el('input', { type: 'number', id: 'ov-' + k, step: 'any', value: String(v), 'data-default': String(v) }),
        el('small', { text: help })]);
      (PRIMARY_OVERRIDES.includes(k) ? f : more).append(field);
    }
    if (more.childElementCount > 1)
      f.append(more);
  }
}
function overrides()
{
  const out = {};
  for (const input of $('overrideFields').querySelectorAll('input'))
  {
    const v = parseFloat(input.value);
    if (Number.isFinite(v) && v !== parseFloat(input.dataset.default))
      out[input.id.slice(3)] = v;
  }
  return out;
}
function replicates()
{
  return Math.min(16, Math.max(1, parseInt($('replicates').value, 10) || 1));
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------
function cgRow(key = '', secret = '')
{
  const row = el('div', { class: 'cg-row' }, [
    el('input', { type: 'text', placeholder: 'attachKey', value: key, autocomplete: 'off' }),
    el('input', { type: 'password', placeholder: 'attachSecret', value: secret, autocomplete: 'off' }),
    el('button', { type: 'button', class: 'link', text: 'remove', onclick: () => { row.remove(); saveGroups(); } }),
  ]);
  row.addEventListener('change', saveGroups);
  $('cgRows').append(row);
}
function computeGroups()
{
  const groups = [...$('cgRows').children].map((r) => ({ attachKey: r.children[0].value.trim(), attachSecret: r.children[1].value.trim() }))
    .filter((g) => g.attachKey);
  if (!groups.length)
    return [{ attachKey: 'global' }];
  return groups.map((g) => (g.attachSecret ? g : { attachKey: g.attachKey }));
}
// The last-entered API key and compute groups (keys and secrets) persist in this browser's localStorage, at Dan's
// request; "forget saved credentials" clears them
function saveGroups()
{
  localStorage.setItem('novamac:groups', JSON.stringify([...$('cgRows').children]
    .map((r) => ({ key: r.children[0].value.trim(), secret: r.children[1].value.trim() }))));
}
function saveApiKey()
{
  localStorage.setItem('novamac:apiKey', $('apiKey').value.trim());
}
function forgetCredentials()
{
  localStorage.removeItem('novamac:groups');
  localStorage.removeItem('novamac:apiKey');
  $('apiKey').value = '';
  $('cgRows').replaceChildren();
  cgRow();
  log('saved API key and compute groups forgotten');
}
function updateEstimate()
{
  const n = state.selected.size * replicates();
  $('deployBtn').disabled = !n || state.running || !state.catalogue;
  if (!n)
  {
    $('estimate').textContent = 'Select supernovae to see the estimate.';
    return;
  }
  const per = SLICE_SECONDS[state.size] || 60;
  const gpuMin = (n * per + COMPILE_SECONDS[state.size]) / 60;
  const e = $('estimate');
  e.replaceChildren(document.createTextNode(`${n} slice${n > 1 ? 's' : ''} (${state.selected.size} supernova${state.selected.size > 1 ? 'e' : ''} × ${replicates()} seed${replicates() > 1 ? 's' : ''}) at ${state.size} px: about `),
    el('b', { text: `${fmt(gpuMin, 1)} GPU-minutes` }),
    document.createTextNode(` on T4-class GPUs, ~${per} s per slice plus one compile per worker. Draws per supernova: ${replicates() * 2 * 2}.`));
}

let identityReady = null;
const dcpReady = SIMULATE ? Promise.resolve() : new Promise((resolve, reject) =>
{
  if (typeof dcp !== 'undefined')
    return resolve();
  window.addEventListener('dcpclientready', () => resolve(), { once: true });
  setTimeout(() => (typeof dcp === 'undefined' ? reject(new Error('dcp-client did not load')) : resolve()), 30000);
});
dcpReady.catch(() => {});
function ensureIdentity()
{
  if (!identityReady)
  {
    identityReady = (async () =>
    {
      await dcpReady;
      const key = $('apiKey').value.trim();
      if (key)
        await dcp.identity.set(key);
      await dcp.wallet.add(await dcp.wallet.get());
    })().catch((e) => { identityReady = null; throw e; });
  }
  return identityReady;
}

function slices()
{
  const base = `${DATA}pack-${state.size}`;
  const seed0 = parseInt($('seed').value, 10) || 0;
  const out = [];
  for (const i of [...state.selected].sort((a, b) => a - b))
    for (let k = 0; k < replicates(); k++)
      out.push({ id: String(i), state: `${base}/objects/${i}`, seed: seed0 + k });
  return out;
}

const RealBackend = {
  async deploy(data, arg, h)
  {
    await ensureIdentity();
    const job = dcp.compute.for(data, novamacWork, [arg]);
    job.requires(PACKAGES);
    job.computeGroups = computeGroups();
    job.requirements.environment = { webgpu: true };
    job.public = { name: '\u{1F31F} Supernova sampler',
      description: 'Light curves and host galaxies of supernovae, with novamac on WebGPU (CanDIAPL)',
      link: 'https://people.distributive.network/dandesjardins/jax-to-javascript/' };
    job.on('accepted', () => h.accepted(job.id));
    job.on('status', (s) => h.status(s));
    job.on('result', (ev) => h.result(ev.result, ev.sliceNumber));
    job.on('error', (ev) => h.error(ev));
    job.on('console', (ev) => h.console(ev));
    job.on('nofunds', () => h.log('no funds: top up the account or lower the offer', 'err'));
    const offer = parseFloat($('offer').value);
    return { cancel: () => job.cancel(), done: job.exec(Number.isFinite(offer) && offer >= 0 ? offer : 1) };
  },
};

// Dry run: the same events with results built from the truth, through the same decoding path
const SimBackend = {
  async deploy(data, arg, h)
  {
    const L = await layout(state.size);
    const timers = [];
    let cancelled = false, left = data.length;
    const speed = parseFloat(query.get('simSpeed') || '0.05');
    let resolveDone;
    const done = new Promise((r) => { resolveDone = r; });
    setTimeout(() => h.accepted('sim-' + Math.random().toString(36).slice(2, 10)), 300);
    data.forEach((d, n) =>
    {
      const t = (COMPILE_SECONDS[state.size] + (n % 4) * SLICE_SECONDS[state.size] + Math.random() * 10) * 1000 * speed;
      timers.push(setTimeout(() => h.started(n + 1), t * 0.3));
      timers.push(setTimeout(() =>
      {
        if (cancelled)
          return;
        h.result(fakeResult(d, arg, L), n + 1);
        if (--left === 0)
          resolveDone();
      }, t));
    });
    return { cancel: () => { cancelled = true; timers.forEach(clearTimeout); resolveDone(); }, done };
  },
};
function fakeResult(d, arg, L)
{
  const o = state.catalogue.objects[Number(d.id)];
  const C = L.chains, D = L.dim, s = L.schedule;
  const flux = fluxIndex(L), ctr = L.blocks.find((b) => b.name === 'ps_center').idx;
  const steps = [];
  for (let k = 0; k <= s.total_steps; k += s.save_every)
    steps.push(k);
  const snrScale = 1 / Math.max(3, o.derived.peak_snr);
  const positions = steps.map((step) =>
  {
    const x = new Float32Array(C * D);
    const settle = step >= s.draws_from ? 1 : 0.4 + 0.6 * step / s.draws_from;
    for (let c = 0; c < C; c++)
    {
      flux.forEach((f, e) =>
      {
        const truth = o.sn.flux[e];
        x[c * D + f.idx] = Math.log(Math.max(1, truth * (1 + (gauss() * snrScale * 1.2) / settle)));
      });
      x[c * D + ctr[0]] = o.sn.offset_arcsec[0] + gauss() * 0.4 * snrScale / settle;
      x[c * D + ctr[1]] = o.sn.offset_arcsec[1] + gauss() * 0.4 * snrScale / settle;
    }
    return x;
  });
  const b64 = (f32) =>
  {
    const u8 = new Uint8Array(f32.buffer);
    let str = '';
    for (let i = 0; i < u8.length; i += 0x8000)
      str += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(str);
  };
  const size = L.size, h = o.host, scene = new Float32Array(C * size * size);
  const pa = h.pa_deg * Math.PI / 180;
  for (let c = 0; c < C; c++)
    for (let r = 0; r < size; r++)
      for (let q = 0; q < size; q++)
      {
        const xx = (q - (size - 1) / 2) * 0.2628, yy = (r - (size - 1) / 2) * 0.2628;
        const u = xx * Math.cos(pa) + yy * Math.sin(pa), v = (-xx * Math.sin(pa) + yy * Math.cos(pa)) / h.axis_ratio;
        scene[c * size * size + r * size + q] = Math.log(h.amplitude * Math.exp(-Math.hypot(u, v) / h.scale_arcsec) + 1 + Math.abs(gauss()) * 0.5);
      }
  const chunkLog = Array.from({ length: s.chunks }, (_, k) => Array.from({ length: C },
    () => -1e5 * Math.exp(-k / 2) + 3e5 * (k / s.chunks) ** 2 + gauss() * 500));
  return {
    id: d.id, seed: d.seed, device: 'webgpu (simulated)', seconds: { load: 6 + Math.random(), sample: SLICE_SECONDS[state.size] * (0.9 + 0.2 * Math.random()) },
    saved_step: steps, saved_t: steps.map((k) => Math.max(0, s.t_start * (1 - k / (s.hold_start || 1)))),
    saved_positions: positions.map(b64), scene_hat: [{ shape: [C, size, size], data: b64(scene) }],
    chunk_logdensity: chunkLog, step_size: [], log: ['simulated'],
  };
}

async function deploy()
{
  const data = slices();
  if (!data.length)
    return;
  const L = await layout(state.size);
  const arg = { base: `${DATA}pack-${state.size}`, package: 'novamac.js', segment: true,
    accurate: $('numerics').value === 'accurate', settings: overrides() };
  state.running = true;
  state.results.clear();
  renderResults();
  $('deployBtn').disabled = true;
  $('cancelBtn').disabled = false;
  const map = $('sliceMap');
  map.replaceChildren(...data.map((d) => el('span', { title: `${state.catalogue.objects[Number(d.id)].name}, seed ${d.seed}` })));
  let done = 0;
  const setBar = () => { $('barFill').style.width = `${(100 * done / data.length).toFixed(1)}%`; };
  setBar();
  const ov = Object.keys(arg.settings);
  log(`deploying ${data.length} slice(s) at ${state.size} px${ov.length ? `, overrides: ${ov.join(', ')}` : ''}${SIMULATE ? ' (dry run)' : ''}`);
  const backend = SIMULATE ? SimBackend : RealBackend;
  try
  {
    const h = {
      accepted: (id) => log(`job accepted: ${id}`, 'ok'),
      status: (s) => { if (s && Number.isFinite(s.distributed)) log(`status: ${s.distributed} distributed, ${s.computed || 0} computed`); },
      started: (n) => { const c = map.children[n - 1]; if (c && !c.className) c.className = 'run'; },
      result: (r, n) =>
      {
        const c = map.children[n - 1];
        if (c)
          c.className = 'done';
        done++;
        setBar();
        addResult(r, L);
        const secs = r && r.seconds ? `${fmt(r.seconds.sample, 0)} s on ${String(r.device)}` : '';
        log(`result: ${state.catalogue.objects[Number(r && r.id)] ? state.catalogue.objects[Number(r.id)].name : '?'} seed ${r && r.seed} ${secs}`, 'ok');
      },
      error: (ev) => log(`slice error: ${ev && ev.message ? String(ev.message).slice(0, 300) : 'unknown'}`, 'err'),
      console: (ev) => log(`[worker] ${ev && ev.message ? String(ev.message).slice(0, 300) : ''}`),
      log,
    };
    state.job = await backend.deploy(data, arg, h);
    await state.job.done;
    log(`finished: ${done} of ${data.length} slices`, 'ok');
  }
  catch (e)
  {
    log(`deploy failed: ${e && e.message ? e.message : e}`, 'err');
  }
  finally
  {
    state.running = false;
    state.job = null;
    $('cancelBtn').disabled = true;
    updateEstimate();
  }
}

// ---------------------------------------------------------------------------
// results
// ---------------------------------------------------------------------------
function fluxIndex(L)
{
  const out = [];
  L.lin.group.forEach((g, k) => { if (g === 1) out.push({ image: L.lin.image[k], idx: L.lin.idx[k], log: L.lin.is_log[k] === 1 }); });
  return out.sort((a, b) => a.image - b.image);
}
function addResult(r, L)
{
  if (!r || typeof r !== 'object' || !Array.isArray(r.saved_positions))
    return log('a result came back without saved positions', 'err');
  const id = String(r.id);
  const o = state.catalogue.objects[Number(id)];
  if (!o)
    return log('a result for an unknown object came back', 'err');
  const D = L.dim, C = L.chains;
  const flux = fluxIndex(L), ctr = L.blocks.find((b) => b.name === 'ps_center').idx;
  const draws = [], start = [];
  r.saved_positions.forEach((b, k) =>
  {
    const x = b64ToF32(String(b));
    if (x.length !== C * D)
      return;
    for (let c = 0; c < C; c++)
    {
      const p = { flux: flux.map((f) => (f.log ? Math.exp(x[c * D + f.idx]) : x[c * D + f.idx])),
        pos: [x[c * D + ctr[0]], x[c * D + ctr[1]]], chain: c };
      if (Number(r.saved_step[k]) >= L.schedule.draws_from)
        draws.push(p);
      else if (k === 0)
        start.push(p);
    }
  });
  const entry = state.results.get(id) || { id, object: o, runs: [], draws: [], start: [] };
  entry.runs.push({ seed: r.seed, device: String(r.device || ''), seconds: r.seconds || {}, chunk_logdensity: r.chunk_logdensity || [],
    scene_hat: r.scene_hat && r.scene_hat.length ? r.scene_hat[r.scene_hat.length - 1] : null, raw: r });
  entry.draws.push(...draws);
  entry.start.push(...start);
  state.results.set(id, entry);
  summarize(entry);
  renderResults();
}
function summarize(entry)
{
  const o = entry.object;
  entry.epochs = o.sn.flux.map((truth, e) =>
  {
    const v = entry.draws.map((d) => d.flux[e]).filter(Number.isFinite).sort((a, b) => a - b);
    const q16 = quantile(v, 0.16), q50 = quantile(v, 0.5), q84 = quantile(v, 0.84);
    const sigma = (q84 - q16) / 2;
    return { truth, q16, q50, q84, sigma, pull: sigma > 0 ? (q50 - truth) / sigma : NaN, mjd: o.derived.mjd[o.derived.sn_epochs[e]] };
  });
  const px = entry.draws.map((d) => d.pos[0]).sort((a, b) => a - b), py = entry.draws.map((d) => d.pos[1]).sort((a, b) => a - b);
  entry.pos = [quantile(px, 0.5), quantile(py, 0.5)];
  entry.posErr = Math.hypot(entry.pos[0] - o.sn.offset_arcsec[0], entry.pos[1] - o.sn.offset_arcsec[1]);
}
function renderResults()
{
  const has = state.results.size > 0;
  $('resultsEmpty').hidden = has;
  $('resultsBody').hidden = !has;
  $('dlJson').disabled = !has;
  $('dlCsv').disabled = !has;
  if (!has)
    return;
  const entries = [...state.results.values()].sort((a, b) => a.object.index - b.object.index);
  recoveryChart(entries);
  pullChart(entries);
  const t = $('resTable');
  t.replaceChildren(el('tr', {}, ['supernova', 'seeds', 'draws', 'peak: injected', 'recovered ± σ', 'mean pull', 'position error', 'sample time']
    .map((h) => el('th', { text: h }))));
  for (const e of entries)
  {
    const k = e.epochs.reduce((b, x, i, a) => (x.truth > a[b].truth ? i : b), 0);
    const pulls = e.epochs.map((x) => x.pull).filter(Number.isFinite);
    const mean = pulls.reduce((a, b) => a + b, 0) / (pulls.length || 1);
    const secs = e.runs.map((r) => Number(r.seconds.sample)).filter(Number.isFinite);
    const tr = el('tr', { class: state.active === e.id ? 'active' : '', onclick: () => { state.active = e.id; renderResults(); } }, [
      el('td', { text: e.object.name }), el('td', { text: String(e.runs.length) }), el('td', { text: String(e.draws.length) }),
      el('td', { text: fmt(e.epochs[k].truth, 1) }), el('td', { text: `${fmt(e.epochs[k].q50, 1)} ± ${fmt(e.epochs[k].sigma, 1)}` }),
      el('td', { text: fmt(mean, 2) }), el('td', { text: `${fmt(e.posErr, 3)}″` }),
      el('td', { text: secs.length ? `${fmt(secs.reduce((a, b) => a + b, 0) / secs.length, 0)} s` : '–' }),
    ]);
    t.append(tr);
  }
  if (!state.active || !state.results.has(state.active))
    state.active = entries[0].id;
  renderDetail(state.results.get(state.active));
}

// --- charts ---
function axes(svg, W, H, m, xd, yd, opts = {})
{
  svg.replaceChildren();
  const lx = opts.logx, ly = opts.logy;
  const tx = (v) => (lx ? Math.log10(v) : v), ty = (v) => (ly ? Math.log10(v) : v);
  const X = (v) => m.l + (tx(v) - tx(xd[0])) / (tx(xd[1]) - tx(xd[0])) * (W - m.l - m.r);
  const Y = (v) => H - m.b - (ty(v) - ty(yd[0])) / (ty(yd[1]) - ty(yd[0])) * (H - m.t - m.b);
  const ticks = (d, log) =>
  {
    if (log)
    {
      const out = [];
      for (let p = Math.floor(Math.log10(d[0])); p <= Math.ceil(Math.log10(d[1])); p++)
        for (const k of [1, 2, 5])
          if (k * 10 ** p >= d[0] && k * 10 ** p <= d[1]) out.push(k * 10 ** p);
      return out;
    }
    const step = 10 ** Math.floor(Math.log10((d[1] - d[0]) / 4 || 1));
    const n = (d[1] - d[0]) / step;
    const s = n > 10 ? step * 5 : n > 5 ? step * 2 : step;
    const out = [];
    for (let v = Math.ceil(d[0] / s) * s; v <= d[1] + 1e-9; v += s) out.push(+v.toPrecision(12));
    return out;
  };
  svg.append(sv('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'none', stroke: '#232a42' }));
  for (const v of ticks(xd, lx))
  {
    svg.append(sv('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, stroke: '#1b2136' }));
    svg.append(sv('text', { x: X(v), y: H - m.b + 13, 'text-anchor': 'middle' }, opts.xfmt ? opts.xfmt(v) : String(v)));
  }
  for (const v of ticks(yd, ly))
  {
    svg.append(sv('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: '#1b2136' }));
    svg.append(sv('text', { x: m.l - 5, y: Y(v) + 3, 'text-anchor': 'end' }, opts.yfmt ? opts.yfmt(v) : String(v)));
  }
  if (opts.xlabel)
    svg.append(sv('text', { x: (W + m.l - m.r) / 2, y: H - 4, 'text-anchor': 'middle' }, opts.xlabel));
  if (opts.ylabel)
    svg.append(sv('text', { x: 12, y: (H - m.b + m.t) / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})` }, opts.ylabel));
  return { X, Y };
}
const EPOCH_COLORS = ['#9fd0ff', '#e9b04a', '#ff7a9c'];
const short = (v) => (v >= 1000 ? `${v / 1000}k` : String(v));
function recoveryChart(entries)
{
  const pts = entries.flatMap((e) => e.epochs.map((x, k) => ({ ...x, k })).filter((x) => Number.isFinite(x.q50)));
  const all = pts.flatMap((p) => [p.truth, p.q16, p.q84]).filter((v) => v > 0);
  const lo = Math.max(1, Math.min(...all) * 0.7), hi = Math.max(...all) * 1.4;
  const svg = $('recoveryChart');
  const { X, Y } = axes(svg, 520, 300, { l: 46, r: 12, t: 10, b: 36 }, [lo, hi], [lo, hi],
    { logx: true, logy: true, xlabel: 'injected flux (data units)', ylabel: 'recovered', xfmt: short, yfmt: short });
  svg.append(sv('line', { x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi), stroke: '#5b6584', 'stroke-dasharray': '4 4' }));
  for (const p of pts)
  {
    svg.append(sv('line', { x1: X(p.truth), x2: X(p.truth), y1: Y(Math.max(lo, p.q16)), y2: Y(p.q84), stroke: EPOCH_COLORS[p.k], 'stroke-width': 1.5, opacity: 0.8 }));
    svg.append(sv('circle', { cx: X(p.truth), cy: Y(p.q50), r: 3.2, fill: EPOCH_COLORS[p.k] }));
  }
  ['SN epoch 1', 'SN epoch 2', 'SN epoch 3'].forEach((t, k) =>
  {
    svg.append(sv('circle', { cx: 60, cy: 22 + k * 14, r: 3.5, fill: EPOCH_COLORS[k] }));
    svg.append(sv('text', { x: 68, y: 25 + k * 14 }, t));
  });
}
function pullChart(entries)
{
  const pulls = entries.flatMap((e) => e.epochs.map((x) => x.pull)).filter(Number.isFinite);
  const svg = $('pullChart');
  const bins = 16, lo = -4, hi = 4, w = (hi - lo) / bins;
  const counts = new Array(bins).fill(0);
  for (const p of pulls)
    counts[Math.min(bins - 1, Math.max(0, Math.floor((p - lo) / w)))]++;
  const ymax = Math.max(1, ...counts, pulls.length * w * 0.4);
  const { X, Y } = axes(svg, 380, 300, { l: 34, r: 10, t: 10, b: 36 }, [lo, hi], [0, ymax * 1.1], { xlabel: 'pull' });
  counts.forEach((c, k) => svg.append(sv('rect', { x: X(lo + k * w) + 1, y: Y(c), width: X(lo + w) - X(lo) - 2, height: Y(0) - Y(c), fill: '#3a4a7a' })));
  let d = '';
  for (let x = lo; x <= hi; x += 0.1)
    d += `${d ? 'L' : 'M'}${X(x).toFixed(1)},${Y(pulls.length * w * Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI)).toFixed(1)}`;
  svg.append(sv('path', { d, fill: 'none', stroke: '#e9b04a', 'stroke-width': 1.5 }));
  const mean = pulls.reduce((a, b) => a + b, 0) / (pulls.length || 1);
  const sd = Math.sqrt(pulls.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, pulls.length - 1));
  $('pullNote').textContent = `${pulls.length} epochs: mean ${fmt(mean, 2)}, spread ${fmt(sd, 2)} (a calibrated posterior gives 0 and 1; gold: unit normal).`;
}
function renderDetail(e)
{
  $('detail').hidden = !e;
  if (!e)
    return;
  const o = e.object;
  $('lcTitle').textContent = `Light curve: ${o.name} (${e.draws.length} draws, ${e.runs.length} seed${e.runs.length > 1 ? 's' : ''})`;
  // light curve
  const mjd = o.derived.mjd;
  const fl = e.epochs.flatMap((x) => [x.truth, x.q84]).filter(Number.isFinite);
  const svg = $('lcChart');
  const { X, Y } = axes(svg, 360, 240, { l: 44, r: 10, t: 10, b: 34 }, [mjd[0] - 2, mjd[mjd.length - 1] + 2], [0, Math.max(...fl) * 1.2],
    { xlabel: 'MJD − 56000', ylabel: 'flux', xfmt: (v) => String(v - 56000), yfmt: short });
  o.derived.mjd.slice(0, state.catalogue.n_template).forEach((m) => svg.append(sv('circle', { cx: X(m), cy: Y(0), r: 2.5, fill: '#5b6584' })));
  let band = '', med = '';
  e.epochs.forEach((x, k) => { med += `${k ? 'L' : 'M'}${X(x.mjd)},${Y(x.q50)}`; });
  const up = e.epochs.map((x) => `${X(x.mjd)},${Y(x.q84)}`), dn = e.epochs.map((x) => `${X(x.mjd)},${Y(x.q16)}`).reverse();
  band = `M${up.join('L')}L${dn.join('L')}Z`;
  svg.append(sv('path', { d: band, fill: 'rgba(159,208,255,0.18)' }));
  svg.append(sv('path', { d: med, fill: 'none', stroke: '#9fd0ff', 'stroke-width': 1.5 }));
  for (const x of e.epochs)
  {
    svg.append(sv('circle', { cx: X(x.mjd), cy: Y(x.q50), r: 3, fill: '#9fd0ff' }));
    svg.append(sv('path', { d: `M${X(x.mjd) - 5},${Y(x.truth)}h10M${X(x.mjd)},${Y(x.truth) - 5}v10`, stroke: '#e9b04a', 'stroke-width': 2 }));
  }
  svg.append(sv('text', { x: 52, y: 22 }, 'blue: posterior median, 68% band · gold +: injected · grey: templates'));
  // trace
  const tsvg = $('traceChart');
  const series = [];
  e.runs.forEach((r, ri) =>
  {
    const cl = Array.isArray(r.chunk_logdensity) ? r.chunk_logdensity : [];
    const C = Math.max(0, ...cl.map((c) => (Array.isArray(c) ? c.length : 0)));
    for (let c = 0; c < C; c++)
      series.push(cl.map((v) => (Array.isArray(v) ? Number(v[c]) : NaN)));
  });
  const vals = series.flat().filter(Number.isFinite);
  if (vals.length)
  {
    const n = Math.max(...series.map((s) => s.length));
    const a = axes(tsvg, 360, 240, { l: 52, r: 10, t: 10, b: 34 }, [0, Math.max(1, n - 1)], [Math.min(...vals), Math.max(...vals)],
      { xlabel: 'chunk', yfmt: short });
    series.forEach((s, k) =>
    {
      let d = '';
      s.forEach((v, i) => { if (Number.isFinite(v)) d += `${d ? 'L' : 'M'}${a.X(i)},${a.Y(v)}`; });
      tsvg.append(sv('path', { d, fill: 'none', stroke: ['#9fd0ff', '#ff7a9c', '#e9b04a', '#4fe0ac'][k % 4], 'stroke-width': 1.3, opacity: 0.85 }));
    });
  }
  else
    tsvg.replaceChildren();
  // positions
  const psvg = $('posChart');
  const xs = e.draws.map((d) => d.pos[0]).concat(o.sn.offset_arcsec[0]), ys = e.draws.map((d) => d.pos[1]).concat(o.sn.offset_arcsec[1]);
  const span = Math.max(0.05, ...xs.map((v) => Math.abs(v - o.sn.offset_arcsec[0])), ...ys.map((v) => Math.abs(v - o.sn.offset_arcsec[1]))) * 1.3;
  const p = axes(psvg, 360, 240, { l: 44, r: 10, t: 10, b: 34 }, [o.sn.offset_arcsec[0] - span, o.sn.offset_arcsec[0] + span],
    [o.sn.offset_arcsec[1] - span, o.sn.offset_arcsec[1] + span], { xlabel: 'Δx (arcsec)', yfmt: (v) => v.toFixed(2), xfmt: (v) => v.toFixed(2) });
  for (const d of e.draws)
    psvg.append(sv('circle', { cx: p.X(d.pos[0]), cy: p.Y(d.pos[1]), r: 2.5, fill: '#9fd0ff', opacity: 0.7 }));
  const tx = p.X(o.sn.offset_arcsec[0]), ty = p.Y(o.sn.offset_arcsec[1]);
  psvg.append(sv('path', { d: `M${tx - 7},${ty}h14M${tx},${ty - 7}v14`, stroke: '#e9b04a', 'stroke-width': 2 }));
  // images
  drawPreviewTile($('imgData'), o, 0);
  const last = e.runs[e.runs.length - 1];
  drawScene($('imgScene'), last && last.scene_hat);
  // run info
  const info = $('runInfo');
  info.replaceChildren();
  for (const r of e.runs)
    info.append(el('div', { text: `seed ${r.seed}: ${r.device}, load ${fmt(Number(r.seconds.load), 1)} s, sample ${fmt(Number(r.seconds.sample), 1)} s` }));
  info.append(el('div', { text: `truth: peak m = ${fmt(o.sn.peak_mag, 2)}, ${o.sn.phase}, offset (${fmt(o.sn.offset_arcsec[0], 2)}, ${fmt(o.sn.offset_arcsec[1], 2)})″` }));
  info.append(el('div', { text: `recovered offset (${fmt(e.pos[0], 3)}, ${fmt(e.pos[1], 3)})″, error ${fmt(e.posErr, 3)}″` }));
}
function drawPreviewTile(canvas, o, tile)
{
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () =>
  {
    canvas.width = TILE;
    canvas.height = TILE;
    canvas.getContext('2d').drawImage(img, tile * (TILE + GAP), 0, TILE, TILE, 0, 0, TILE, TILE);
  };
  img.src = `${DATA}previews/${state.size}/${o.index}.png`;
}
function drawScene(canvas, sh)
{
  const g = canvas.getContext('2d');
  if (!sh || !Array.isArray(sh.shape))
  {
    canvas.width = 1;
    canvas.height = 1;
    return;
  }
  const a = b64ToF32(String(sh.data));
  const n = Math.round(Math.sqrt(a.length / Math.max(1, Number(sh.shape[0]) || 1)));
  if (!n)
    return;
  const v = Array.from(a.subarray(0, n * n));
  const s = v.slice().sort((x, y) => x - y);
  const lo = quantile(s, 0.02), hi = quantile(s, 0.998);
  canvas.width = n;
  canvas.height = n;
  const im = g.createImageData(n, n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++)
    {
      const t = Math.max(0, Math.min(1, (v[(n - 1 - r) * n + c] - lo) / ((hi - lo) || 1)));
      const k = 4 * (r * n + c), val = Math.round(255 * Math.asinh(t * 10) / Math.asinh(10));
      im.data[k] = val; im.data[k + 1] = val; im.data[k + 2] = val; im.data[k + 3] = 255;
    }
  g.putImageData(im, 0, 0);
}

function download(name, text, type)
{
  const a = el('a', { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  document.body.append(a);
  a.click();
  a.remove();
}
function downloadJson()
{
  const out = [...state.results.values()].map((e) => ({ object: e.object, epochs: e.epochs, position: e.pos, runs: e.runs.map((r) => r.raw) }));
  download(`novamac-results-${Date.now()}.json`, JSON.stringify({ size: state.size, data: DATA, results: out }), 'application/json');
}
function downloadCsv()
{
  const rows = ['object,epoch,mjd,injected_flux,median,q16,q84,pull,draws'];
  for (const e of state.results.values())
    e.epochs.forEach((x, k) => rows.push([e.object.name, k + 1, x.mjd, x.truth, x.q50, x.q16, x.q84, x.pull, e.draws.length]
      .map((v) => (typeof v === 'number' ? +v.toPrecision(7) : v)).join(',')));
  download(`novamac-fluxes-${Date.now()}.csv`, rows.join('\n') + '\n', 'text/csv');
}

// ---------------------------------------------------------------------------
// start
// ---------------------------------------------------------------------------
async function start()
{
  drawSky();
  window.addEventListener('resize', drawSky);
  $('modePill').hidden = !SIMULATE;
  if (SIMULATE)
    $('deployBtn').textContent = 'Deploy (dry run)';
  for (const id of ['phaseFilter', 'magMax', 'snrMin', 'sortBy'])
    $(id).addEventListener('input', renderGrid);
  $('selAll').addEventListener('click', () => { for (const o of visibleObjects()) state.selected.add(o.index); renderGrid(); });
  $('selNone').addEventListener('click', () => { state.selected.clear(); renderGrid(); });
  $('replicates').addEventListener('input', updateEstimate);
  $('addCg').addEventListener('click', () => cgRow());
  $('deployBtn').addEventListener('click', deploy);
  $('cancelBtn').addEventListener('click', () => { if (state.job) { state.job.cancel(); log('cancel requested', 'err'); } });
  $('dlJson').addEventListener('click', downloadJson);
  $('dlCsv').addEventListener('click', downloadCsv);
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem('novamac:groups') || '[]'); }
  catch (e) { saved = []; }
  // entries are {key, secret}; older saves held keys only (strings)
  (saved.length ? saved : ['']).forEach((g) => (typeof g === 'string' ? cgRow(g) : cgRow(g.key || '', g.secret || '')));
  $('apiKey').value = localStorage.getItem('novamac:apiKey') || '';
  $('apiKey').addEventListener('change', saveApiKey);
  $('forgetCreds').addEventListener('click', forgetCredentials);
  try
  {
    state.catalogue = await getJson(`${DATA}catalogue.json`);
    state.size = state.catalogue.sizes.includes(32) ? 32 : state.catalogue.sizes[0];
    $('catalogueNote').textContent = state.catalogue.note;
    renderSizes();
    renderGrid();
    await renderSchedule();
    updateEstimate();
  }
  catch (e)
  {
    $('catalogueSummary').textContent = `Could not load the catalogue: ${e.message}`;
  }
}
start();
