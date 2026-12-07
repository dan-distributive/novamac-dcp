/**
 * @file    setup-tail.js
 *          The end of novamac's Novamac.sample() setup, from the initial step-size search to the chunk
 *          loop (upstream inference.py "initial step size search" .. "Chunk loop", sampler.py
 *          find_initial_step_size), ported to JS. The search is the costliest part of setup (one compiled
 *          1-step runner, called up to 30 times), so it runs on the worker with the loop; the client only
 *          prepares the state up to it (tools/replay.py with REPLAY_AT=search).
 *          Mutates S the way sample() mutates its locals: S.rng, S.step_size, S.step_size_nuis, and sets
 *          S.save_initial so runChunkLoop saves the starting state first, as sample() does.
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const prng = require('./host-prng');

const H = (data, shape) => ({ data, shape });

/** np.median */
function median(xs)
{
  const s = Float64Array.from(xs).sort();
  const n = s.length;
  return 0.5 * (s[(n - 1) >> 1] + s[n >> 1]);
}

/** sampler.find_initial_step_size: double (halve) per chain while one HMC step is accepted above (below) 0.5. */
async function findInitialStepSize(K, rkey, rngIn, positions, invMass0Dev, t, jjDev, tRelease, sceneMaskDev,
  initial, tuneNuis, maxRounds = 30)
{
  const C = positions.shape[0];
  const keys = tuneNuis ? ['accept_prob', 'accept_prob_nuis'] : ['accept_prob'];
  const step = {}, direction = {}, done = {};
  for (const k of keys)
  {
    step[k] = new Array(C).fill(initial);
    direction[k] = new Array(C).fill(0);
    done[k] = new Array(C).fill(false);
  }
  const nuis = () => step.accept_prob_nuis || step.accept_prob;
  const ts = H(Float32Array.of(t), [1]);
  let rng = rngIn, firstTrace = null;
  for (let round = 0; round < maxRounds; round++)
  {
    const [next, key] = prng.split(rng);
    rng = next;
    const outs = await K.call(['runner', rkey], [
      H(Uint32Array.from(prng.split(key, C).flat()), [C, 2]), positions, H(Float32Array.from(step.accept_prob), [C]),
      H(Float32Array.from(nuis()), [C]), invMass0Dev, ts, ts, jjDev, tRelease, sceneMaskDev,
    ]);
    const ctrace = {};
    K.outKeys(['runner', rkey]).forEach((k, i) => { ctrace[k] = outs[1 + i]; });
    if (firstTrace === null)
      firstTrace = ctrace;
    for (const k of keys)
    {
      const n = ctrace[k].data.length / C;
      for (let c = 0; c < C; c++)
      {
        const acc = ctrace[k].data[c * n];
        const nd = acc > 0.5 ? 1 : -1;
        done[k][c] = done[k][c] || (direction[k][c] !== 0 && nd !== direction[k][c]);
        if (!done[k][c])
        {
          direction[k][c] = nd;
          step[k][c] *= nd > 0 ? 2 : 0.5;
        }
      }
    }
    if (keys.every((k) => done[k].every(Boolean)))
      break;
  }
  return { rng, stepSize: step.accept_prob, stepSizeNuis: nuis(), firstTrace };
}

/** The setup from the step-size search to the chunk loop. */
async function runSetupTail(S, cfg, K, log = console.log)
{
  const C = S.C;
  const f32 = (a) => H(Float32Array.from(a.data), a.shape);
  const rkey = [1, S.lik_on, S.nuis_on, false, false];
  const r = await findInitialStepSize(K, rkey, Array.from(S.rng.data), f32(S.positions), f32(S.inv_mass0_dev),
    S.t_start, f32(S.jj_dev), f32(S.t_release), f32(S.scene_mask_dev), cfg.initial_step_size, S.nuis_on);

  // the start's log density, from the search's first trial step (see sample())
  const at0 = (k) => { const a = r.firstTrace[k]; const n = a.data.length / C; return Array.from({ length: C }, (_, c) => a.data[c * n]); };
  log(`chain 0 after the first trial step at t=${Number(S.t_start).toPrecision(3)}: `
    + `log likelihood ${at0('loglik')[0].toPrecision(6)}, log prior ${at0('logprior')[0].toPrecision(6)}`);
  const logp = at0('logdensity'), logAlpha = at0('log_alpha');
  const bad = logp.map((v, c) => (!Number.isFinite(v) || logAlpha[c] === Infinity ? c : -1)).filter((c) => c >= 0);
  if (bad.length)
    throw new Error(`${cfg.name}: non-finite log density at the starting point of chains ${JSON.stringify(bad)}`);

  // clip each chain's search result to a factor initial_step_clip of the median (one chain's fluke)
  const clip = (arr) =>
  {
    const med = median(arr);
    return arr.map((v) => Math.min(Math.max(v, med / cfg.initial_step_clip), med * cfg.initial_step_clip));
  };
  let stepSize = r.stepSize, stepSizeNuis = r.stepSizeNuis;
  if (C > 1)
  {
    stepSize = clip(stepSize);
    // without the nuisance search sample()'s two step-size arrays are one object, clipped once
    stepSizeNuis = S.nuis_on ? clip(stepSizeNuis) : stepSize;
  }
  log(`initial step sizes [${stepSize.map((v) => v.toPrecision(3)).join(' ')}]`
    + (S.nuis_on ? `, non-scene [${stepSizeNuis.map((v) => v.toPrecision(3)).join(' ')}]` : ''));

  S.rng = H(Uint32Array.from(r.rng), S.rng.shape);
  S.step_size = H(Float64Array.from(stepSize), [C]);
  S.step_size_nuis = H(Float64Array.from(stepSizeNuis), [C]);
  S.save_initial = true;
  return r.firstTrace;
}

/** sample() from wherever the state was captured ("search" or "loop") to the end. */
async function runSample(at, S, cfg, K, log = console.log)
{
  if (at === 'search')
    await runSetupTail(S, cfg, K, log);
  return require('./chunk-loop').runChunkLoop(S, cfg, K, log);
}

module.exports = { runSetupTail, findInitialStepSize, runSample };
