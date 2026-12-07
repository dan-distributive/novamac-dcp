# novamac-dcp

[novamac](https://github.com/ConnorStoneAstro/novamac), a JAX supernova sampler (a diffusion-model prior and
Hamiltonian Monte Carlo, for LSST), moved to JavaScript and WebGPU with [jax-js](https://jax-js.com/) and run on
[DCP](https://dcp.dev/), one supernova per slice. The JAX kernels are not rewritten by hand: each compiled function is
traced as a jaxpr, normalised to a JSON IR and interpreted on jax-js; the sampler's loop is ported to JavaScript and
checked against the Python run by replay.

Write-up: [From JAX to JavaScript: a supernova sampler on DCP](https://people.distributive.network/dandesjardins/jax-to-javascript/).

## Results (7 December 2026)

- **Parity.** One supernova at 128 px, end to end on a DCP worker: final log densities 296251.0 / 252638.1 against
  JAX's 296251.3 / 252638.0. Six more at 32 px: every chain equal to 0.1, final positions within 1.2e-5 of each
  chain's spread. The ported loop replays Python's run call for call (64/64). Method and ledger: `notes/PARITY.md`.
- **Performance.** One supernova at 128 px on an AWS g4dn T4, end to end with compiling: JAX (CUDA) 6.1 min, jax-js
  on WebGPU inside a DCP sandbox 2.0 min (1.0 min on a worker that already compiled the kernels).
- **Memory.** GPU memory per run 8.9 GB with jax-js 0.1.36, 1.3 GB with 0.1.37 (constants shared between compiled
  functions).
- **On DCP.** Job `QYRT8FMknZTv1WZUHQP7fW`: four supernovae on two T4 workers in 4 min 19 s (`results/`).
- **Onboarding.** About 11 hours from the first look at the submission to that job, with Claude Code
  (`notes/CASE-STUDY.md`).

## Layout

- `tools/`: Python side. `dep_trace.py` and `coverage.py` (what the workload uses, and how it maps onto jax-js),
  `normalize.py` and `ir_dump.py` (jaxpr to IR), `replay.py` (records a run: every kernel call's inputs and outputs),
  `pack.py` (what a DCP job ships: deduplicated weights plus a small state per supernova), `ref64.py` (float64
  reference), `time_sample.py` (plain JAX timing), `seeds.sh` (per-seed parity sweep).
- `js/`: `ir-run.js` (the IR interpreter), `chunk-loop.js` and `setup-tail.js` (the ported sampler), `replay.js`
  (orchestration check), `live.js` (free run), `drift.js`, `eqn-attr.js`, `op-sweep.js` (parity tools),
  `accurate-math.js` (XLA-matching transcendentals and summation order), `dcp-work.js`, `dcp-host.js`, `dcp-sim.js`
  (the DCP work function, launcher and rehearsal), and `jax-js-dcp.js`, the jax-js bundle with DCP patches (source:
  [jax-js-dcp](https://github.com/dan-distributive/jax-js-dcp))
  (published on DCP as the package `jax-js`).
- `notes/`: `PLAN.md`, `PARITY.md`, `JAXJS-BUGS.md`, `CASE-STUDY.md`.
- `deck/`, `blog/`: generators for the case-study deck and the blog post.

Not in the repository: novamac itself (clone it into `upstream/`), the Python venv, and the recordings under
`kernels/` (hundreds of MB; regenerate with `tools/replay.py`).

## Running it

```sh
# Python side (Python 3.12, jax 0.12.1, novamac installed from upstream/)
cd tools
REPLAY_AT=search NOVAMAC_SIZE=128 NOVAMAC_PROD_NET=1 python replay.py workload_novamac.py ../kernels/rec
python pack.py ../kernels/pack ../kernels/rec

# jax-js side (Node 22+; WebGPU through dawn.node, or wasm)
cd ../js
node replay.js ../kernels/rec                                   # the ported loop against the recording
ACCURATE_MATH=1 node live.js ../kernels/pack webgpu --segment   # the whole run on jax-js
node dcp-sim.js ../kernels/pack webgpu --segment                # the work function as a sandbox runs it

# DCP: serve kernels/pack/ as <server>/pack and each objects/<n>/ as <server>/<n>
DCP_GROUP=<attachKey>:<attachSecret> node dcp-host.js --server http://<data server> --objects 0,1,2,3 --segment
```

## Licence

MIT (see `LICENSE`). `js/chunk-loop.js` and `js/setup-tail.js` port parts of novamac, also MIT, by Connor Stone.
