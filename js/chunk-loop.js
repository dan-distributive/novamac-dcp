/**
 * @file    chunk-loop.js
 *          The chunk loop of novamac's Novamac.sample() (upstream inference.py, "Chunk loop" to the end of
 *          sample()), ported to JS line for line. Setup stays in Python; this starts from the state
 *          sample() holds at the loop's first line (tools/replay.py captures it). Every jitted call goes
 *          through a kernel provider K, so the same loop runs against recorded outputs (replay.js) or
 *          against the IR kernels on jax-js (live).
 *
 *          Host arrays are { data: TypedArray, shape: number[] }. Host math is float64 like numpy's;
 *          kernel inputs are cast to float32, as jit does with x64 off.
 *
 *          Replay-checked against Python (tools/workload_novamac.py profiles): fast, prod (plateaus,
 *          predictor-only ramps), switch (likelihood on mid-run), restart (lagging chains copied), table
 *          (measured Tweedie variance). One upstream diagnostic is skipped on purpose (K.skip).
 * @author  Dan Desjardins, with Claude
 * @date    2026-12-07
 */
'use strict';
const prng = require('./host-prng');

const H = (data, shape) => ({ data, shape });
const f32 = (a) => H(Float32Array.from(a.data ?? a), a.shape ?? [a.length]);
const scalar = (v) => H(Float32Array.of(v), []);
const median = (xs) =>
{
  const s = Float64Array.from(xs).sort();
  const n = s.length;
  return n ? 0.5 * (s[(n - 1) >> 1] + s[n >> 1]) : NaN;
};
const meanRows = (a, C) =>
{
  // np.mean(axis=1) of a float32 (C, n) array -> per-chain float32 means
  const n = a.data.length / C;
  return Array.from({ length: C }, (_, c) =>
  {
    let s = 0;
    for (let i = 0; i < n; i++)
      s += a.data[c * n + i];
    return Math.fround(s / n);
  });
};
const nanmeanRows = (a, C) =>
{
  const n = a.data.length / C;
  return Array.from({ length: C }, (_, c) =>
  {
    let s = 0, k = 0;
    for (let i = 0; i < n; i++)
      if (!Number.isNaN(a.data[c * n + i]))
      {
        s += a.data[c * n + i];
        k++;
      }
    return k ? Math.fround(s / k) : NaN;
  });
};
const fmt = (xs) => (xs == null ? "None" : `[${Array.from(xs).map((v) => (Number.isFinite(v) ? Number(v).toPrecision(3) : String(v))).join(' ')}]`);

/** hmc.adapt_step_size */
function adaptStepSize(step, acc, target, tol, down, up)
{
  return step.map((s, i) => (acc[i] < target - tol ? s * down : (acc[i] > target + tol ? s * up : s)));
}

/** hmc.settled_step_size: per chain, the median of the windows' step sizes that reached the target. */
function settledStepSize(steps, accs, current, target, tol)
{
  return current.map((cur, c) =>
  {
    const good = steps.map((s, w) => [s[c], accs[w][c]]).filter(([, a]) => a >= target - tol).map(([s]) => s);
    return good.length ? median(good) : cur;
  });
}

/** sampler.lagging_chains */
function laggingChains(loglik, lag, gap, persist)
{
  const top = Math.max(...loglik);
  const next = loglik.map((l, c) => (top - l > gap ? lag[c] + 1 : 0));
  const lagging = next.map((n) => n >= persist);
  return [lagging, next.map((n, c) => (lagging[c] ? 0 : n))];
}

/** sampler.accept_copy */
function acceptCopy(logpSource, logpChain, u)
{
  let la = logpSource - logpChain;
  if (!Number.isFinite(la))
    la = Number.isFinite(logpSource) ? Infinity : -Infinity;
  return [Math.log(u) < la, la];
}

/**
 * Runs the chunk loop. S: the captured state (mutated as sample() mutates its locals); cfg: the sampler's
 * settings; K: { call(logical, inputs) -> Promise<outputs>, outKeys(logical) -> dict keys of a dict
 * output }. Returns the trace (the parts the products need).
 */
async function runChunkLoop(S, cfg, K, log = console.log)
{
  const C = S.C, dim = S.positions.shape[1];
  const ts = S.ts.data, tsPrev = S.ts_prev.data;
  const { sigma_min: smin, sigma_max: smax } = S.sde;
  const sigmaFn = (t) => smin * (smax / smin) ** t;
  const logVarFn = S.log_var_fn === null ? null : (t) =>
  {
    // hmc.make_log_variance_fn(sde, data_std if tweedie, variance_table)
    if (S.variance_table !== null)
    {
      // exp(interp(log sigma, log sigmas, log v)) in float32, held constant beyond the ends (jnp.interp)
      const f = Math.fround;
      const xs = Array.from(S.variance_table[0].data, (v) => f(Math.log(v)));
      const ys = Array.from(S.variance_table[1].data, (v) => f(Math.log(v)));
      const x = f(Math.log(f(sigmaFn(t))));
      let y;
      if (x <= xs[0])
        y = ys[0];
      else if (x >= xs[xs.length - 1])
        y = ys[ys.length - 1];
      else
      {
        let i = 1;
        while (xs[i] < x)
          i++;
        y = f(ys[i - 1] + f(f(f(x - xs[i - 1]) / f(xs[i] - xs[i - 1])) * f(ys[i] - ys[i - 1])));
      }
      return f(Math.exp(y));
    }
    const s2 = sigmaFn(t) ** 2;
    if (!S.tweedie)
      return s2;
    return (s2 * S.data_std ** 2) / (s2 + S.data_std ** 2);
  };
  const likelihoodOn = (step, t) =>
  {
    if (!cfg.likelihood)
      return false;
    if (cfg.likelihood_t === null)
      return true;
    if (cfg.likelihood_t === 'anneal')
      return step >= cfg.warmup_steps;
    return t <= Number(cfg.likelihood_t);
  };
  const phaseOf = (step) => (step <= cfg.warmup_steps ? 'warmup' : (step <= cfg.warmup_steps + cfg.anneal_total ? 'anneal' : 'hold'));

  let rng = Array.from(S.rng.data);
  const nextKey = () =>
  {
    const [a, b] = prng.split(rng);
    rng = a;
    return b;
  };
  const chainKeys = (key) => H(Uint32Array.from(prng.split(key, C).flat()), [C, 2]);

  let positions = f32(S.positions);
  let stepSize = Array.from(S.step_size.data), stepSizeNuis = Array.from(S.step_size_nuis.data);
  let invMass0 = Float64Array.from(S.inv_mass0.data), invMass0Dev = f32(S.inv_mass0_dev);
  let jjDev = f32(S.jj_dev);
  const tRelease = Float64Array.from(S.t_release.data);
  const sceneMask = S.scene_mask.data, sceneMaskDev = f32(S.scene_mask_dev);
  let likOn = S.lik_on, nuisOn = S.nuis_on;
  let rewarmUntil = S.rewarm_until, rewarmNuisUntil = S.rewarm_nuis_until;
  let lagChunks = Array.from(S.lag_chunks.data);
  const settle = [];
  const blocks = S.blocks;
  const refreshDue = [...S.refresh_due];
  let curvNow = Float64Array.from(S.curv_now.data), jjNow = Float64Array.from(S.jj_now.data);
  const sceneIdx = S.scene_idx.data, sceneDevIdx = S.scene_dev_idx.data;
  const hasGibbs = S.gibbs_fn !== null, hasRenoise = Object.keys(S.renoise_fns || {}).length > 0;
  const hasNuisPrior = S.log_prior_nuisance !== null;
  const { total, draws_from: drawsFrom, hold_start: holdStart } = S;
  const row = (a, c) => H(a.data.slice(c * dim, (c + 1) * dim), [dim]);

  const trace = {
    steps: {}, scores: [], chunk_logdensity: [], chunk_loglik: [], step_size: [], step_size_nuis: [],
    saved_step: [], saved_t: [], saved_positions: [], scene_hat: [], probe_block: [], probe_step: [], probe_ratio: [],
    block_release_step: {}, block_release_t: {}, mass_refresh_step: [], gibbs_accept: {}, renoise_step: [],
    renoise_accept: [], renoise_log_alpha: [], renoise_parts: [], restart: [], likelihood_on_step: null,
  };
  const tweedie = async (t) => (await K.call('tweedie', [positions, scalar(t)]))[0];
  const saveState = async (step, t) =>
  {
    trace.saved_step.push(step);
    trace.saved_t.push(t);
    trace.saved_positions.push(Float32Array.from(positions.data));
    trace.scene_hat.push(await tweedie(t));
  };
  if (S.save_initial)
    await saveState(0, ts[0]);   // the starting state (setup-tail.js ran sample()'s setup end)

  for (let ci = 0; ci < S.chunk_bounds.length; ci++)
  {
    const [s0, s1] = S.chunk_bounds[ci];
    const n = s1 - s0;
    const onNow = likelihoodOn(s0, ts[s0]);
    if (onNow && !likOn)
    {
      trace.likelihood_on_step = s0;
      stepSize = stepSize.map((s) => s * cfg.likelihood_step_factor);
      rewarmUntil = ci + cfg.rewarm_chunks;
      log(`likelihood on at step ${s0} (t=${ts[s0].toFixed(3)}); step size x${cfg.likelihood_step_factor}`);
      // sample() also logs each chain's log likelihood here (target.denoise, eager, then one log_lik
      // kernel call per chain): a diagnostic that changes nothing, so the port declares and skips it
      await K.skip(['log_lik', 'switch'], C);
    }
    likOn = onNow;
    if (s0 === cfg.warmup_steps + cfg.anneal_total && cfg.hold_steps > 0)
    {
      stepSize = stepSize.map((s) => s * cfg.hold_step_factor);
      stepSizeNuis = stepSizeNuis.map((s) => s * cfg.hold_step_factor);
      log(`hold starts: step size x${cfg.hold_step_factor} -> ${fmt(stepSize)}`);
    }

    // Block releases
    const tChunk = ts[s1 - 1];
    for (let bi = 0; bi < blocks.length; bi++)
    {
      const b = blocks[bi];
      if (b.released_chunk !== null || tChunk > b.t_earliest || !likOn)
        continue;
      const forced = tChunk <= b.t_latest;
      const due = b.last_probe_chunk === null || ci - b.last_probe_chunk >= cfg.release_probe_every;
      if (!(forced || due))
        continue;
      const perChain = [];
      for (let c = 0; c < C; c++)
      {
        const parts = [];
        for (const g of b.groups)
        {
          const probe = new Float32Array(dim);
          g.data.forEach((i) => { probe[i] = 1; });
          const out = (await K.call(['hvp', b.name], [row(positions, c), scalar(ts[s0]), jjDev, H(probe, [dim])]))[0];
          parts.push(...Array.from(g.data, (i) => out.data[i]));
        }
        perChain.push(parts);
      }
      const curvature = perChain[0].map((_, i) => Math.fround(perChain.reduce((a, p) => Math.fround(a + p[i]), 0) / C));
      b.last_probe_chunk = ci;
      const refVar = Array.from(b.idx.data, (i) => S.reference_var.data[i]);
      const v = curvature.map((k, i) => (k > 0 ? 1 / Math.max(k, 1e-30) : refVar[i]));
      const constrained = curvature.map((k) => k > 0);
      const ratio = constrained.some(Boolean) ? median(v.filter((_, i) => constrained[i])) / median(refVar) : Infinity;
      trace.probe_block.push(bi);
      trace.probe_step.push(s0);
      trace.probe_ratio.push(ratio);
      if (forced || ratio < cfg.release_mass_ratio)
      {
        b.released_chunk = ci;
        trace.block_release_step[bi] = s0;
        trace.block_release_t[bi] = ts[s0];
        b.idx.data.forEach((i) => { if (!S.flat.data[i]) tRelease[i] = ts[s0]; });
        if (hasNuisPrior)
        {
          rewarmNuisUntil = ci + cfg.rewarm_chunks;
          nuisOn = true;
          stepSizeNuis = stepSizeNuis.map((s) => s * cfg.release_step_factor);
        }
        else
          stepSize = stepSize.map((s) => s * cfg.release_step_factor);
        log(`released ${b.name} at step ${s0} (t=${ts[s0].toFixed(3)}, ratio ${ratio.toPrecision(3)})`);
      }
      else
        log(`probed ${b.name} at step ${s0} (t=${ts[s0].toFixed(3)}), stays frozen (ratio ${ratio.toPrecision(3)})`);
    }

    // Mass matrix / Jacobian refresh
    let due = false;
    while (refreshDue.length && s0 >= refreshDue[0])
    {
      refreshDue.shift();
      due = true;
    }
    if (due && S.jac !== null && s0 < drawsFrom)
    {
      const t = ts[s0];
      let I;
      if (S.tweedie)
        I = Float32Array.from((await tweedie(t)).data);
      else
        I = Float32Array.from({ length: C * sceneDevIdx.length }, (_, k) => Math.exp(positions.data[Math.floor(k / sceneDevIdx.length) * dim + sceneDevIdx[k % sceneDevIdx.length]]));
      if (logVarFn)
      {
        const f = Math.fround(Math.exp(-0.5 * logVarFn(t)));
        I = I.map((x) => Math.fround(x * f));
      }
      const P = I.length / C;
      const Isq = Float64Array.from({ length: P }, (_, p) => median(Array.from({ length: C }, (__, c) => I[c * P + p] ** 2)));
      const scale2 = S.scale0 ** 2;
      const curvNew = Isq.map((x, p) => scale2 * x * S.jac.G.data[p]);
      const jjOut = (await K.call('jj', [H(Float32Array.from(Isq), S.jac.scene_shape)]))[0];
      const jjNew = Float64Array.from(jjOut.data, (x) => scale2 * x);
      if (![...curvNew, ...jjNew].every(Number.isFinite))
        log(`WARNING: non-finite Jacobian terms at step ${s0}; the previous mass matrix and Jacobian diagonal are kept`);
      else
      {
        invMass0 = Float64Array.from(invMass0);
        sceneIdx.forEach((i, k) => { invMass0[i] = 1 / (Math.max(curvNew[k], 0) + S.precision.data[i]); });
        invMass0Dev = f32(H(invMass0, [invMass0.length]));
        jjDev = f32(H(jjNew, [jjNew.length]));
        trace.mass_refresh_step.push(s0);
        trace.inv_mass0 = Float32Array.from(invMass0);
        trace.jj_diag = Float32Array.from(jjNew);
        log(`mass matrix and Jacobian diagonal refreshed at step ${s0}: diag(JJ^T) median ${median(jjNow).toPrecision(3)} -> ${median(jjNew).toPrecision(3)}`);
        curvNow = curvNew;
        jjNow = jjNew;
      }
    }

    // The chunk
    const predOnly = Boolean(S.pred_chunks.data[ci]);
    let constT = !predOnly;
    for (let s = s0; s < s1 && constT; s++)
      constT = tsPrev[s] === ts[s];
    const rkey = [n, likOn, nuisOn, predOnly, constT];
    const key = nextKey();
    const t0 = Date.now();
    const outs = await K.call(['runner', rkey], [
      chainKeys(key), positions, f32(stepSize), f32(stepSizeNuis), invMass0Dev,
      f32(ts.slice(s0, s1)), f32(tsPrev.slice(s0, s1)), jjDev, f32(tRelease), sceneMaskDev,
    ]);
    const elapsed = (Date.now() - t0) / 1000;
    positions = outs[0];
    const ctrace = {};
    K.outKeys(['runner', rkey]).forEach((k, i) => { ctrace[k] = outs[1 + i]; });
    for (const [k, v] of Object.entries(ctrace))
    {
      const tr = trace.steps[k] || (trace.steps[k] = new Array(total).fill(null));
      for (let s = 0; s < n; s++)
        tr[s0 + s] = Array.from({ length: C }, (_, c) => v.data[c * n + s]);
    }

    // Exact refresh of the released sky levels and point source fluxes
    let gibbsAcc = null;
    if (hasGibbs && likOn && !predOnly)
    {
      const active = Float32Array.from(S.lin.idx.data, (i) => (tChunk <= tRelease[i] ? 1 : 0));
      if (active.some((a) => a))
      {
        const g = await K.call('gibbs', [chainKeys(nextKey()), positions, scalar(tChunk), jjDev, H(active, [active.length])]);
        positions = g[0];
        gibbsAcc = Array.from(g[1].data);
        trace.gibbs_accept[ci] = gibbsAcc;
      }
    }

    // Re-noise proposal
    if (hasRenoise && s1 % cfg.renoise_every === 0 && s1 < holdStart && tChunk > 0 && !predOnly)
    {
      const r = await K.call(['renoise', likOn], [chainKeys(nextKey()), positions, scalar(tChunk), jjDev]);
      positions = r[0];
      trace.renoise_step.push(s1);
      trace.renoise_accept.push(Array.from(r[1].data));
      trace.renoise_log_alpha.push(Array.from(r[2].data));
      trace.renoise_parts.push(Array.from(r[4].data));
      log(`re-noise proposal at step ${s1} (t=${tChunk.toFixed(3)}): accepted ${fmt(r[1].data)}`);
    }

    // Diagnostics at the end of the chunk
    let scores, logpEnd, llEnd;
    if (predOnly)
    {
      scores = null;
      logpEnd = new Array(C).fill(NaN);
      llEnd = new Array(C).fill(NaN);
    }
    else
    {
      const s2 = sigmaFn(tChunk) ** 2;
      const invMassAt = Float32Array.from(invMass0, (m, i) => m + cfg.mass_sigma_fraction * s2 * sceneMask[i]);
      const sc = await K.call(['score', likOn], [positions, scalar(tChunk), jjDev, H(invMassAt, [invMassAt.length])]);
      scores = Array.from(sc[0].data);
      logpEnd = Array.from(sc[1].data);
      llEnd = Array.from({ length: C }, (_, c) => ctrace.loglik.data[c * n + n - 1]);
    }
    trace.scores[ci] = scores;
    trace.chunk_logdensity[ci] = logpEnd;
    trace.chunk_loglik[ci] = llEnd;
    trace.step_size[ci] = [...stepSize];

    // Step size adaptation
    const acceptance = meanRows(ctrace.accept_prob, C);
    const acceptanceNuis = nuisOn && !predOnly ? nanmeanRows(ctrace.accept_prob_nuis, C) : null;
    const used = [[...stepSize], [...stepSizeNuis]];
    const adapting = s1 < drawsFrom;
    if (adapting && !predOnly)
    {
      const warming = s1 <= cfg.warmup_steps || ci < rewarmUntil;
      stepSize = adaptStepSize(stepSize, acceptance, cfg.target_acceptance, cfg.acceptance_tol,
        warming ? cfg.step_down_warmup : cfg.step_down, warming ? cfg.step_up_warmup : cfg.step_up);
      if (nuisOn)
      {
        const w = s1 <= cfg.warmup_steps || ci < rewarmNuisUntil;
        stepSizeNuis = adaptStepSize(stepSizeNuis, acceptanceNuis, cfg.target_acceptance, cfg.acceptance_tol,
          w ? cfg.step_down_warmup : cfg.step_down, w ? cfg.step_up_warmup : cfg.step_up);
      }
    }
    trace.step_size_nuis[ci] = nuisOn ? [...stepSizeNuis] : null;
    if (holdStart < s1 && s1 <= drawsFrom && !predOnly)
      settle.push([used[0], acceptance, used[1], acceptanceNuis]);
    if (s1 === drawsFrom)
    {
      const recent = cfg.hold_settle_chunks ? settle.slice(-cfg.hold_settle_chunks) : [];
      if (recent.length)
      {
        stepSize = settledStepSize(recent.map((r) => r[0]), recent.map((r) => r[1]), stepSize, cfg.target_acceptance, cfg.acceptance_tol);
        if (nuisOn)
          stepSizeNuis = settledStepSize(recent.map((r) => r[2]), recent.map((r) => r[3]), stepSizeNuis, cfg.target_acceptance, cfg.acceptance_tol);
      }
      log(`step sizes frozen at step ${s1}: ${fmt(stepSize)}`);
    }

    // Lagging chains proposed the top chain's state
    if (cfg.restart_lagging_chains && C > 1 && adapting && likOn && !predOnly && tChunk <= cfg.restart_from_t)
    {
      let lagging;
      [lagging, lagChunks] = laggingChains(llEnd, lagChunks, cfg.restart_loglik_gap, cfg.restart_chunks);
      if (lagging.some(Boolean))
      {
        const best = llEnd.indexOf(Math.max(...llEnd));
        const u = prng.uniform(nextKey(), C);
        const taken = new Array(C).fill(false);
        lagging.forEach((lag, c) =>
        {
          if (!lag)
            return;
          const [acc, la] = acceptCopy(logpEnd[best], logpEnd[c], u[c]);
          taken[c] = acc;
          trace.restart.push({ step: s1, chain: c, source: best, accepted: acc, log_alpha: la });
        });
        if (taken.some(Boolean))
        {
          const src = row(positions, best).data;
          taken.forEach((tk, c) => { if (tk) positions.data.set(src, c * dim); });
          stepSize = stepSize.map((s, c) => (taken[c] ? stepSize[best] : s));
          stepSizeNuis = stepSizeNuis.map((s, c) => (taken[c] ? stepSizeNuis[best] : s));
          logpEnd = logpEnd.map((l, c) => (taken[c] ? logpEnd[best] : l));
          trace.chunk_logdensity[ci] = logpEnd;
        }
      }
    }
    else
      lagChunks = lagChunks.map(() => 0);

    if (s1 % cfg.save_every === 0 || s1 === total)
      await saveState(s1, ts[s1 - 1]);

    const lastCol = (a) => Array.from({ length: C }, (_, c) => a.data[c * n + n - 1]);
    log(`step ${s1}/${total} t=${tChunk.toFixed(3)} [${phaseOf(s1)}] ${elapsed.toFixed(1)} s | acc ${fmt(acceptance)} | eps ${fmt(stepSize)}`
      + ` | logp ${fmt(lastCol(ctrace[predOnly ? 'logprior' : 'logdensity']))}`
      + (nuisOn ? ` | nuis acc ${fmt(acceptanceNuis)} eps ${fmt(stepSizeNuis)}` : '')
      + (gibbsAcc ? ` | gibbs acc ${fmt(gibbsAcc)}` : ''));
  }
  trace.final_positions = positions;
  return trace;
}

module.exports = { runChunkLoop, adaptStepSize, settledStepSize, laggingChains, acceptCopy };
