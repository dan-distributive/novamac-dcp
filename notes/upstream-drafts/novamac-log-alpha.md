# HMC acceptance: form log alpha from double-float energy totals

**Project:** novamac. Draft proposal, not sent; a suggestion with a patch, not a bug report.

## The issue

The HMC and re-noise moves accept on `log_alpha = (lp1 - ke1) - (lp0 - ke0)`, a difference of totals near
2e5 summed in float32. At 2e5 the float32 spacing is 1/64 nat, and the order of the ~8k additions in each
total adds a few tenths of a nat on top. Any implementation that adds the same terms in another order (a
different CPU, XLA version, core count, a GPU) gets a log alpha that differs by up to ~0.3 nat, and on long
runs some accept/reject decisions flip. The prior offset already in hmc.py (`prior_energy_offset`) shrinks
the totals for the same reason; this goes the rest of the way.

## The change

Keep each total as an unevaluated float32 pair `hi + lo`, summed with TwoSum (Knuth), and difference the
pairs: `((hi1 - hi0) + (lo1 - lo0)) - ((khi1 - khi0) + (klo1 - klo0))`. `hi1 - hi0` is exact when the
totals are close (Sterbenz), so nothing cancels. Everything stays float32, so it runs the same on CPU, GPU
and backends without float64.

- `novamac/ddsum.py` (new): `two_sum`, `dd_sum` (pairwise TwoSum tree), `dd_add`. TwoSum's error term is
  zero in exact arithmetic, so it sits behind `lax.optimization_barrier` to keep any compiler with
  reassociation from folding it. The gradient of `hi` is the plain sum's; `lo` carries none.
- `log_likelihood_pair`, `log_prior_pair` and the host prior's `log_prob_pair` (from the network's energy
  maps; `_net.py` untouched) give the totals as pairs; the scalar methods are unchanged.
- `hmc.py`: the scene corrector, the nuisance sub-step, the cached-prior carry and `make_renoise_fn` form
  log alpha from pair differences; kinetic energy is summed the same way. The Gibbs refresh's ratio is a
  sum of small per-coordinate terms and is left alone.
- Behind `NOVAMAC_DD_ENERGY=1` in the prototype; the default path is unchanged.

Patch against 8794c49: `novamac-dd-energy.patch` (5 files, +219 / -23 plus `ddsum.py`).

## Evidence

32 px, seeds 1-6 (12 chains), one T4 VM, the sampler run in JAX on CPU and replayed in a browser port
(jax-js) that adds the same terms in other orders:

| | decisions matching JAX, WebGPU | decisions matching JAX, wasm |
|---|---|---|
| current hmc.py | 12/12 | 5/12 |
| double-float totals | 12/12 | 11/12 |

- JAX's own chains are unchanged: all 12 end at the same log density as the current sampler.
- Cost in JAX: about +8% wall time per run (238-246 s vs 203-233 s). No measurable cost in the port.
- What remains (one chain): differences in individual terms and in the leapfrog gradients, which this
  change does not address. It removes the part that comes from how the totals are added up.

## Questions

- Would you take this as default, or behind a flag?
- Is there a reason to keep the plain sums in the re-noise move?
