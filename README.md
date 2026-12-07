# novamac-dcp

novamac (Connor Stone's JAX supernova HMC sampler) running on DCP through jax-js: the JAX kernels are
dumped as jaxpr, normalised to a JSON IR and interpreted on jax-js (wasm or WebGPU); the sampler's
orchestration is ported to JS and checked against the Python run by replay.

Status (2026-12-07): the full 128 px run works end to end on a T4's WebGPU, final log densities equal to
Python's to print precision, 1 min 29 s against 54.8 min for JAX on the CPU. Per-seed parity at 32 px
holds for every seed tried.

- `tools/`: Python side. `replay.py` records a run (kernels, every call's inputs and outputs),
  `normalize.py` turns jaxprs into the IR, `pack.py` builds what a DCP job ships, `ref64.py` a float64
  reference, `seeds.sh` the per-seed parity sweep.
- `js/`: `ir-run.js` (IR interpreter), `chunk-loop.js` + `setup-tail.js` (the ported sampler),
  `replay.js` (orchestration check), `live.js` (free run), `drift.js` / `eqn-attr.js` / `op-sweep.js`
  (parity tools), `accurate-math.js` (XLA-like float32 math), `dcp-*.js` (DCP job), and
  `jax-js-dcp.js`, the jax-js bundle with DCP patches (built in dcp-packages/jax-js-dcp, published as the
  DCP package jax-js).
- `notes/`: `PLAN.md` (status, plan), `PARITY.md` (method and ledger), `JAXJS-BUGS.md`,
  `CASE-STUDY.md` (the onboarding write-up).

Not in the repo: novamac itself (`upstream/`, cloned separately), the Python venv, and the recordings
under `kernels/` (hundreds of MB; regenerate with `tools/replay.py`).
