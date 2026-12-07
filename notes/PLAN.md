# novamac on DCP: proof-of-concept plan

## Status (2026-12-07, evening)

- M5 done: full 128 px run end to end on the T4 (jax-js WebGPU, accurate math, segmented), from the pack
  to the final state: final log density js [296251.0, 252638.0] vs Python [296251.3, 252638.0]; 1:29 wall
  (loop 79.8 s, of which ~39 s first-call compiles), peak RSS 4.0 GB; Python JAX CPU on the same host 54.8
  min. 128 px replay check: 64 calls matched in order, 0 input mismatches (notes/replay-128p-check.txt).
- jit-compile fast path (patches jit-reindex-identity, jit-broadcast-same-shape): loop 120.0 -> 79.8 s,
  RSS 4.5 -> 4.0 GB, identical results (notes/live-128p-t4-webgpu-v1.txt vs -fastjit.txt).

## Status (2026-12-07, 05:00)

- M1-M3 done: 18/18 kernels pass parity on WebGPU (notes/parity-16-webgpu.txt).
- M4 done at 16 px: chunk loop (js/chunk-loop.js) and setup from the step-size search on
  (js/setup-tail.js) replay-checked on every branch (fast, prod, switch, restart, table); the loop
  runs on jax-js wasm and WebGPU with Python's final log densities, two objects from one pack.
- Client prepare is cheap: setup to the search in Python, then pack.py --object (recipes for all 12
  per-object data constants, bit-exact).
- 128 px: chunk runner 11 s steady on WebGPU (segmented) vs 143-305 s JAX CPU; full run pending.
- Next: M5 full 128 px run on the T4 (never the 8 GB laptop); M6 real DCP job (ask Dan first);
  statistical posterior parity over objects and seeds.

## v2 (2026-12-07, after research + first normalisation run)

Goal unchanged: one novamac posterior run on synthetic cutouts, executing on a DCP worker via
jax-js, matching Python within stated tolerances, minimal handwriting, every step a reusable tool.

### What changed from v1, and why

| v1 | v2 | evidence |
|---|---|---|
| Run L2 orchestration unchanged under Pyodide with a fake `jax` | Dropped. Port `sample()` to JS with Claude, gated by a replay harness | equinox/caskade need real pytrees, jit and grad; no precedent for a jax stub (research-pyodide.md) |
| Translate jaxpr or StableHLO, undecided | jaxpr, pinned jax 0.12.1, normalised to our own JSON IR; StableHLO exported for an unknown platform as a second reference | jaxpr keeps lu/fft/sort/cholesky as single ops jax-js has; CPU StableHLO turns them into LAPACK calls (research-jax-export.md) |
| Translator inlines wrappers itself | `normalize.py` (done): `lower_jaxpr2` + re-binding interpreter. 81 -> 75 primitives, zero wrappers left | trace-16px-norm.json |
| Emscripten for native deps | Emscripten's real job is Track B: IREE's runtime in wasm driving its WebGPU HAL (re-added May 2026). Pyodide only as a fallback for scipy-only pieces | wcslib/HDF5 are not on the hot path and already ship in Pyodide wheels |
| f32 everywhere | Hamiltonian, energy deltas and Metropolis test in f64 on the host; GPU reduces per-pixel deltas, not totals | f32 ULP at log p ~3e4 is ~0.002; a naive 16k sum is off by ~0.2 to 30 (research-webgpu.md) |
| Parity = max rel error | Tiered: per op/layer rtol 1e-5 vs JAX f64 CPU; score net 1e-4; delta log p abs < 0.1; then posterior statistics (acceptance, R-hat, moments) on NVIDIA, Metal, Intel | bitwise cross-vendor equality is impossible on WebGPU |

### Layer routes (v2)

| layer | route | handwritten |
|---|---|---|
| L0 data prep, plots | researcher's machine | none |
| L1 setup + calibrations | researcher's machine; exports a versioned bundle (state, weights as .npy + leaf manifest, kernel IR) | the exporter (generic) |
| L2 per-chunk orchestration | JS port of `sample()`'s loop, written by Claude, verified by replay | ~the loop, minus setup |
| L3 kernels | `jaxpr2js`: normalised IR -> jax-js; `scan`/`cond` as host JS around jitted bodies | per-primitive rules only |
| Output | plain arrays per slice; HDF5 chain files assembled on the researcher's side with h5py | none |

### Tools (generic; novamac is just the first customer)

1. `dep_trace.py` (done): runtime taxonomy; `DEP_TRACE_NORMALIZE=1` also reports normalised primitives.
2. `coverage.py` (done): primitive -> jax-js map. 75 primitives: 40 direct, 27 compose, 2 host,
   5 complex pairs, 1 missing (`erf_inv`: emit XLA's f32 polynomial).
3. `normalize.py` (done): hijax lowering, inlining, `platform_index` folding, recursion into
   `scan`/`cond`/`while` bodies.
4. `ir_dump.py`: normalised jaxpr -> JSON IR + weights manifest. Pins jax version in the file.
5. `jaxpr2js`: JSON IR -> jax-js. Passes: complex -> (re, im); `scan` -> JS loop over a jitted body;
   `cond` -> `where` or host branch; scatter-add patterns (transposes of gather/pad/slice/FIR) ->
   pad/conv/convTranspose; `uniqueIndices` where provable; triangular_solve flag remap;
   i32 `shift_right_logical` via u32; typed PRNG keys as raw uint32[2]; threefry partitionable.
6. `parity.py`: one kernel, same inputs, JAX f64 CPU vs jax-js (Node + Dawn, and CPU backend),
   tiered tolerances above.
7. `replay.py`: records every kernel call of a Python run (JitSpy already sees them) as a decision
   log; the JS orchestrator replays against recorded kernel outputs and must issue the same calls.
   Tests the L2 port independent of L3 numerics.
8. DCP packaging: bundle + kernels + orchestrator into one job; slice = one object.

### Milestones (v2)

- M1 (running): 128 px, production-sized net (6.89 M params, assumed config) kernel inventory and
  time split. Ask Connor for the real checkpoint config.
- M2: `ir_dump` + `jaxpr2js` on `equinox._jit._energy` (the U-Net); parity tier 1-2 on Node+Dawn
  and on the Mac's Metal.
- M3: all 13 kernels; scan as host loop; Metropolis on host f64.
- M4: L2 port + replay harness green; full synthetic run on jax-js in Node; posterior statistics
  match Python.
- M5: local DCP worker on WebGPU; time per chunk vs Python CPU and Connor's A100 number.
- M6: DCP job on our group, one object per slice; checkpoint/resume across slices if needed.
- Track B (one day, parallel to M2): IREE. `jax.export(platforms=['webgpu'])` the energy kernel,
  compile with IREE's WebGPU target, run the emscripten-built runtime in Node+Dawn. If it works in
  the sandbox, it replaces `jaxpr2js` for L3 and becomes the emscripten story.

### Top risks (v2)

1. Delta log p precision on f32 GPUs: designed around (host f64, delta sums), must be measured.
2. ~1,200 unfused scatter-adds per trace (CAS loops) dominating time: pattern rewrite.
3. Host-loop dispatch latency for `scan` over leapfrog steps.
4. TDR (2 s on Windows) and device loss on iGPUs: keep dispatches short, handle `device.lost`.
5. Vendor miscompiles (our Metal matmul race precedent): every new WGSL path checked on Metal.
6. Slice length: ~1 A100-hour per object, several on a T4; chains interact, so one object is the
   unit and may need resume across slices (novamac already saves chain states).
7. jax version bumps break the jaxpr route: pinned, with StableHLO as the stable fallback.

## v1 (2026-12-07, before the online research)

Goal: one novamac posterior run, on Connor Stone's synthetic cutouts, executing on a DCP worker via
jax-js, matching the Python run's numbers to float32 round-off, with as little handwritten code as
possible and every step done by a tool we can reuse for the next onboarding.

### Principle: trace, don't port

Each layer goes to the cheapest route that runs it unchanged:

| layer | route | handwritten |
|---|---|---|
| L0 data prep, plots | stays on the researcher's machine | none |
| L1 setup | researcher's machine first (ship the state it produces); Pyodide later | none |
| L2 orchestration | Pyodide (emscripten-built CPython + numpy/scipy/astropy/h5py), unchanged novamac code, `jax` shim | the shim |
| L3 kernels | `jaxpr2js`: translate traced jaxprs to jax-js modules | per-primitive rules only |

### Tools to build (each generic, none novamac-specific)

1. `dep_trace.py` (done): runtime taxonomy of any JAX workload.
2. `coverage.py` (done): JAX primitive -> jax-js status map. Grows once per primitive.
3. `jaxpr2js`: jaxpr -> JS module calling jax-js. Passes: inline (`jit`, `custom_*`), resolve
   `platform_index`, complex -> pairs, `scan`/`cond` -> JS control flow, constants (weights) ->
   one binary blob. Emits one function per kernel plus a manifest of input/output shapes.
4. `parity.py`: runs a kernel in JAX and its translation in jax-js (Node + Dawn) on the same
   inputs, reports max abs/rel error per output. Gate for every kernel.
5. `jaxshim` (Pyodide package): `import jax` succeeds; `jax.jit(f)` looks up f's translated
   kernel by name and calls it through the JS bridge; eager `jnp` maps to numpy.
6. DCP packaging: kernels + weights + Pyodide lockfile into one job; work function = one object.

### Milestones

- M1: kernel inventory at 128 px with production settings (shapes, call counts, time split).
- M2: `jaxpr2js` translates the U-Net energy kernel (`equinox._jit._energy`); parity <= 1e-5 rel.
- M3: all 13 kernels translated; parity on each.
- M4: L2 runs under Pyodide in Node with the shim, kernels on jax-js CPU, full synthetic run;
  log density trace matches Python.
- M5: same on WebGPU in a local DCP worker; timing per chunk vs Python CPU and vs his GPU number.
- M6: a real DCP job on our group, one object per slice.

### Open questions for the research

- jaxpr vs StableHLO as the translation source.
- Pyodide: astropy/h5py offline, memory, sync Python calling async WebGPU.
- WebGPU: float32 sums in the Metropolis test, scatter-add without float atomics, device limits.
- Slice length: 1 GPU-hour per object on an A100; chains interact (restarts copy between chains),
  so one object is the unit; may need checkpoint/resume across slices.
