# Case study log: onboarding a CanDIAPL use case onto DCP with Claude

Running log for the blog. Each entry: what was asked, what Claude did, what it found, how long.
Times are EST.

## 0. Intake (2026-11-22 to 2026-11-27)

- Dan asked Claude (Claude Code) to build a use-case inventory for CanDIAPL: a page on his people
  site and a small submissions API on the office Pi. Built in one session on 2026-11-22.
- 2026-11-27: Connor Stone (UofT) filed "High dimensional inference for LSST supernova light
  curves": Python + JAX + AstroPhot on GPU, ~1 GPU-hour per supernova, ~100,000 supernovae, prototype
  at github.com/ConnorStoneAstro/novamac.

## 1. Triage (2026-12-07, ~00:30)

- Dan: "people filled out some use cases! ... one looks like it uses jax. i wonder with our new jax
  js we can do stuff here!"
- Claude read the submissions through the public API (the Pi was off the office network, so SSH
  failed and it switched routes), cloned the repo, grepped which JAX features it uses, and listed
  jax-js's exported functions.
- Verdict in one reply: good fit (independent objects, MB-sized inputs, chunked sampler). Gaps: no
  loops in jax-js, the equinox/caskade/AstroPhot stack, and unknown throughput.
- One miss caught later: triage said "port the score network"; the measurements below show the
  kernels never need porting by hand.

## 2. Dependency taxonomy (2026-12-07, 00:45 to 01:30)

- Dan: start the PoC; first the dependency tree; use emscripten where possible, handwrite as little
  as possible, build tools that automate enablement; treat the onboarding itself as a case study.
- Claude set up `~/DCP/novamac-dcp` (uv venv, Python 3.12), installed novamac, ran its 78 tests (all
  pass, 7 min).
- Instead of reading 9.8k lines, Claude wrote a tracer (`tools/dep_trace.py`) that runs the
  workload under cProfile, records which native libraries load, and wraps `jax.jit` to capture
  every kernel's jaxpr. First run found 13 primitives; that was wrong. jax 0.12 had moved
  `jax.core.ClosedJaxpr`, so nested jaxprs were silently skipped. With duck-typing it found 81.
  (First entry in the gotcha list.)
- `tools/coverage.py` maps each primitive onto jax-js: 41 direct, 27 compose, 4 inline, 3 control
  flow, 5 complex (jax-js has no complex dtype), 1 missing.
- Finding that shaped the plan: >90 % of the time is in 13 jitted kernels whose traces already
  contain the derivatives, so they can be machine-translated. The native code that emscripten
  could compile (numpy, scipy, astropy, h5py) is off the hot path and Pyodide already ships it.
- In parallel, three Claude subagents researched gotchas online: JAX export, Pyodide/emscripten,
  WebGPU numerics.

## 3. Research and plan revision (2026-12-07, 01:30 to 02:15)

- Three subagents, each briefed on one layer, ran ~3 minutes each in parallel (about 30 web
  sources each, plus local reads of jax 0.12.1 and jax-js source; one ran a 20-line probe in the
  venv to test claims instead of quoting docs).
- What overturned plan v1:
  - Pyodide: no precedent for a fake `jax`; equinox needs real pytrees and transforms. The "run
    orchestration unchanged" idea died; the orchestration gets ported with a replay harness.
  - JAX export: `lower_jaxpr2` lowers jax 0.12's hijax wrappers; exporting for an unknown platform
    gives LAPACK-free StableHLO. IREE's WebGPU driver came back in May 2026, which gives emscripten
    a real role (Track B).
  - WebGPU: WGSL allows reassociation and flush-to-zero, so the Metropolis test cannot be trusted
    to f32 sums; it moves to host f64.
- Claude then built the normaliser the research suggested and ran it: 81 -> 75 primitives, zero
  wrappers left. Two bugs on the way (the same moved-`ClosedJaxpr` gotcha, inside jax's own
  `_src.core` this time; wrappers surviving inside `scan` bodies until the pass recursed).
- Plan v2 written with a v1 -> v2 table so the blog can show what research changed.

## Gotchas found (running list)

1. `jax.core.ClosedJaxpr` / `jax.core.Jaxpr` are gone from the public `jax.core` in jax 0.12: walk
   jaxprs by duck-typing, or via `jax.extend.core`. Jaxpr internals are not a stable API.
2. jax-js has no complex dtype; its FFT takes (real, imag) pairs.
3. `call_hi_primitive` (jax 0.12 "hijax") wraps custom_jvp/vjp, scan and remat; lower with
   `jax._src.interpreters.partial_eval.lower_jaxpr2` before anything else.
4. Exporting StableHLO for CPU turns lu/cholesky/triangular_solve into LAPACK custom_calls; export
   for an unknown platform name (`platforms=['webgpu']`) to get generic HLO.
5. WGSL may reassociate, fuse and flush subnormals; Kahan summation can be optimised away; NaN/inf
   may be assumed absent. Keep accept/reject math in f64 on the host.
6. WebGPU scatter-add is a CAS loop on u32 atomics, unfused and nondeterministic.
7. jax-js normal sampling (Box-Muller) differs from JAX (erf_inv): translate JAX's own ops.
8. Pyodide 314 dropped classic workers; `run_sync` needs JSPI; loader fetches by URL.
9. Equinox checkpoints store no tree structure: dump a leaf manifest from Python.
