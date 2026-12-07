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

## 4. Build: IR, interpreter, parity (2026-12-07, 02:15 to 02:55)

- Dan: "yes execute the plan and only stop if you genuinely get stuck".
- Claude wrote the IR dumper (`ir_dump.py`, normalised jaxpr as our own JSON plus one weights blob)
  and a jax-js interpreter (`js/ir-run.js`, one rule per primitive). The U-Net energy and its
  gradient matched JAX on Metal/WebGPU first time at 128 px (relative error 6e-6, 255 ms a call).
- `dep_trace.py` got a dump mode: every jitted kernel the real workload calls is written as IR with
  its real inputs, outputs and (optionally) every intermediate value. 18 kernels at 16 px.
- First parity sweep: 3 pass, 10 wrong. Claude built tools rather than reading kernels by hand:
  `bisect.js` (first wrong equation, eager), `jit-bisect.js` (first wrong equation under jit),
  `reduce.js` (delta-debugs to the fewest equations that still fail), `record.js` (turns that into a
  standalone jax-js script). Two jax-js bugs came out (see JAXJS-BUGS.md), each with a 15 to 47 line
  repro and a one-function workaround in the interpreter.
- The dead end worth telling: hand-written small repros did not reproduce bug 2, and four plausible
  workarounds failed. What cracked it was asking the data: for each wrong jit output, search the input
  for that value. The column index was always `constant + runtime`, which named the pad.
- 128 px trace with the assumed production U-Net (50 min, JAX CPU): `chunk_runner` (the HMC leapfrog
  scan) is 95% of the time, 16 calls at ~178 s each. That one kernel decides the DCP economics.

## 5. The orchestration port, verified by replay (2026-12-07, 02:55 to 03:12)

- Plan v2 said to port `sample()`'s chunk loop (~330 lines of host numpy around 7 kinds of kernel
  call) to JS and verify it by replay, rather than run Python in the worker.
- `tools/replay.py` records a Python run without touching upstream code: it wraps `jax.jit` to log
  every kernel call (inputs, outputs, order) and uses `sys.settrace` to grab `sample()`'s locals and
  the sampler's settings at the loop's first line. Two quick re-records found what the capture
  missed: arrays nested in objects, and settings that are class defaults rather than instance values.
- Claude wrote `host-prng.js` (JAX's threefry `split`/`uniform` in plain JS) and checked it against
  JAX before using it: bit-exact first time. That is what lets the JS loop draw the same keys.
- `chunk-loop.js` is a line-by-line port that calls kernels through a provider. `replay.js` feeds it
  the recorded outputs and checks each call: kernel identity, order and every input. Result on the
  first run: 57/57 calls in Python's order, all inputs within 1e-5 (one value differs by 1 ulp:
  XLA's f32 `exp` vs JS `Math.exp`). The replay also writes the binding of logical calls to kernels.
- `live.js` then runs the same loop on the IR kernels: on wasm and on WebGPU the run tracks Python
  to the final log density (32195.8 / 34268.3 in both). A WebGPU-only NaN turned out to be a shader
  that never compiled: jax-js printed the float 2^63 as an integer literal. One-line patch in our
  jax-js fork.
- What this shows for the blog: the costly part of an onboarding is not writing the port, it is
  knowing the port is right. Replay turns "looks right" into a pass/fail per call.

## 6. Getting it into a DCP slice (2026-12-07, 03:12 to 03:25)

- Packaging found two kinds of waste the per-kernel dumps hid. Constants repeat 17x (the U-Net's
  weights in every kernel and every nested scan body): `tools/pack.py` dedupes them into one blob and
  `ir-run.js` uploads each offset once. Five of the kernels are byte-identical (one jitted hvp
  function called per parameter block): the pack keeps one. Result at 16 px: 0.2 MB weights and an
  11.5 MB IR file that gzips to 0.79 MB.
- `dcp-work.js` is the slice: fetch the pack and one object's state by URL, run the chunk loop,
  return the saved posterior states and the trace. It follows the pattern of our earlier
  sovereign-AI jobs (local `job.requires` modules, our own jax-js bundle, `webgpu` requirement).
- Before spending anything on a real job, `dcp-sim.js` runs the work function the way a worker does:
  rebuilt from its source text, with only sandbox globals and the data over HTTP. It caught the
  Node-only bits (`fs`, `process.env`) that would have failed on a worker. On WebGPU it reproduces
  Python's final log density. It also showed that jit tracing blocks the event loop for up to 27 s,
  so progress reports during the first chunk are close to the scheduler's limit.

## 7. Moving the client/worker line, and a crash (2026-12-07, 03:25 to 05:00)

- The first 128 px run on the 8 GB laptop froze the whole Mac (forced restart, no panic log): undeduped
  replay kernels (~400 MB of constants) plus a 16 GB Node heap cap. Rule since then: heavy runs go to
  the T4 or the office Mac, never the development laptop, and every heavy run gets a memory guard.
- Setup timings at 128 px decided where the line goes: everything up to the initial step-size search
  takes ~15 s, the search itself (a compiled 1-step runner, up to 30 calls) 269 s. So the search and
  the rest of setup moved to the worker (`js/setup-tail.js`), and the client stops at the search.
- Each object's data constants (baked into the kernels when JAX traces them) turned out to be plain
  functions of that captured state: arrays as they are, one image transposed, a log. `pack.py` finds
  the recipe for each and checks it bit for bit on every object, so a new object costs one setup run
  (`replay.py` with `REPLAY_AT=search REPLAY_STOP=1`, 28 s at 16 px) and `pack.py --object`, with no
  full recorded run. Checked: the object bytes equal those from a full recording.
- Replay caught a bug in the replay tool itself: captured state arrays were references that the rest
  of the run mutated, and an inf-vs-finite comparison (NaN error) passed silently. Both fixed; every
  recording redone.
- Packing then exposed a jax-js interpreter bug of ours: nested scan-body constants were loaded
  lazily inside the jit trace, so the shared cache held the first kernel's tracers and the second
  runner failed with "Different traces at same level". They now load at compile time. A cheaply
  prepared object (seed 2) then reproduces Python's final log densities exactly on wasm.

## 8. Parity, the 3KIDNAS way (2026-12-07, 05:00 to 16:00)

- Method carried over from the 3KIDNAS Fortran port (notes/PARITY.md): a ledger where every claim has a
  repro, errors in float32 ULPs and in epsilons of the output's scale, Python's inputs forced into every
  kernel call, a float64 reference (a promoting jaxpr interpreter) to say who is wrong, and per-equation
  attribution: each equation of a kernel run alone with XLA's own inputs.
- Op sweeps (1M inputs per op) showed jax-js transcendentals far from XLA: log 4590 ULP at p99 on wasm,
  sin/cos ~700, pow 409. A Cephes-based replacement built from basic jax-js ops brought every op to 1-3 ULP
  on both devices; exp is 98% bit-identical to XLA.
- Metal (via Dawn) reassociates float arithmetic inside jitted WGSL: a Cody-Waite chain folds back into
  j * fround(pi/4), and a pow's large exponent part loses its low bits. Fixes that survive any
  reassociation: integer arithmetic for the exact parts (pi/4 as 12-bit integer chunks, the pow exponent
  split in int32). Metal's division is a reciprocal multiply, so exact division is wasm-only.
- Per-equation attribution found a bug in our own jax-js patch: the "fast-hash" patch hashed 1e38, FLT_MAX
  and 0 alike, and the kernel caches trust the hash, so a constant FLT_MAX could come back as 0
  (fixed, jax-js@0.1.35).
- XLA CPU's float sum order, read off its outputs: a trailing axis of length 8k is summed in 8 strided
  lanes and a halving tree, other sums sequentially. Doing the same makes every sum bit-exact on wasm.
- XLA CPU also flushes subnormals and fuses multiply-adds, in a CPU-dependent order (complex products,
  conv taps in 4 FMA lanes on Apple silicon). Emulated on wasm with float64 (a float32 product is exact
  in float64): pow, conv and complex products become exact; pow 76.7% -> 99.4% bit-identical over 1M
  inputs.
- Where it stands: in the log-likelihood kernel every equation but the fft (1.8-2.2 eps) and division
  (0.8 eps) is bit-exact with XLA on wasm; on Intel also one conv and one long sum (XLA's x86 order not
  found). Final log densities match Python's to print precision at 16, 32 and 128 px, except one 32 px
  wasm chain that parts at a near-tie Metropolis decision (accept probability 0.95 vs 1).

## 9. Performance and memory, without moving the numbers (2026-12-07)

- Every change below is checked bit-identical on the real kernels before it is kept.
- Compile: jax-js rewrote the whole fused expression tree once per equation while fusing (quadratic);
  skipping the no-op rewrites took the 128 px loop on a T4 from 120 to 80 s and peak RSS from 4.5 to
  4.0 GB (jax-js@0.1.36).
- The async kernel cache stored a result only after compiling, so concurrent requests each compiled the
  same kernel: 11,280 wasm compiles for 744 kernels. And the single-threaded path instantiated the wasm
  module on every dispatch (48,885 instances). Fixing both: 14% faster at 16 px.
- wasm FFT and scatter recomputed twiddles and coordinates per element: tables and an odometer, 5-9%.
- Result at 128 px, T4: Python/JAX on the CPU 54.3 min; jax-js on the T4's GPU 1 min 29 s end to end.
- Memory at 16 px is mostly transient JS heap during compile (~500 MB for one large kernel, 26 MB live
  after); the wasm heap itself is 147 MB with no fragmentation. Dropping each fused expression after its
  last use: chunk runner peak RSS 845 -> 548 MB.
- GPU memory at 128 px was 8.9 GB: constants made inside traced code (`np.zeros(shape)`, iota) were realized
  into a full buffer per jit and kept by its cache, 2,118 buffers holding 40 distinct values. Sharing one
  read-only buffer per identical constant (jax-js@0.1.37): 1.27 GB, same speed, final state byte-identical
  on wasm; the 32 px wasm run also went from 29 to 16 min. Toward 8 GB laptops (unified memory).

## 10. The first real DCP job (2026-12-07, afternoon)

- Two AWS g4dn T4 workers joined our own compute group (dcp-worker 8.0.1, one sandbox each); the first worker also served the
  pack and the supernovae's states on its private IP. Three more supernovae were prepared from setup-only captures
  (~110 s of Python each). Launched from the office Mac.
- First launch failed in seconds: `accurate-math.js` read `process.env`, which a sandbox lacks. The rehearsal
  (`dcp-sim.js`) had hidden `process` from the work function only; it now evaluates every module without it. The work
  function also never turned on the parity maths in a sandbox (no environment): now on by default.
- Job QYRT8FMknZTv1WZUHQP7fW: 4 supernovae at 128 px, 4 min 19 s from the first slice to the last result; fresh sandboxes
  117 s a slice, warm 62 s; object 0 296251.0 / 252638.1 against JAX's 296251.3 / 252638.0.
- Baselines on the same machine with `tools/time_sample.py` (no recording hooks): JAX on CUDA 366 s end to end.
- Deck: deck/make_deck.py (style of the 3KIDNAS "Twelve days" deck); blog: blog/build.py.

## 11. Parity round 2: the FFT, bit for bit (2026-12-07, evening)

JAX's CPU FFT is DUCC0. Transliterating its passes into float32 Python matched XLA on most outputs but
not all, and the misses pointed at DUCC's scheduling, not its math: lines run four at a time in NEON
vectors, and the leftover lines at the end of each thread's share take a scalar path that clang compiles
with fused multiply-adds. Modelled that way (including the split over 8 cores above 32768 elements), the
emulation matched XLA on every output, and js/ducc-fft.js now does the same with jax-js ops: bit-identical
on wasm and on the Mac's WebGPU, at the speed of jax-js's own FFT under jit. Two side findings: XLA's FFT
gives different bits on machines with different core counts, and Dawn compiles WGSL for Metal in relaxed
math mode, so every product and sum in the GPU FFT goes through an integer barrier. Division and FMA
contraction were matched to XLA's compiled code the same way. Upstream drafts are in notes/upstream-drafts/;
the x86 and T4 halves wait for a VM.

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
10. jax 0.12 `scan` has no `num_consts`/`num_carry`: it carries `ft_in`/`ft_out` flat trees, either
    `FTTuple` or `FTPyTree`; `.unpack()` gives the (consts, carry, xs) groups for both.
11. jax-js uses move semantics: every op consumes its inputs unless given `.ref`. An interpreter needs
    use counts and moves each value on its last read.
12. jax-js arrays are lazy even outside jit, so read values with `dataSync()` at the moment they are
    produced when bisecting.
13. Node 26 makes `globalThis.navigator` read-only: install dawn.node's GPU with `defineProperty`.
14. jax-js 0.1.28: eager scatter of an offset-0 slice view reads the wrong data; under jit, padding a
    broadcast constant can drop the pad mask (JAXJS-BUGS.md). Both have interpreter workarounds.
15. Capturing an object's settings with `vars(obj)` misses class-level defaults and properties; use
    `dir(obj)` and keep the non-callables.
16. jax 0.12 `jax.random.split` defaults to `jax_threefry_partitionable`: key i is
    threefry(key, (0, i)), and 32-bit bits are the XOR of the two output words.
17. jax-js WGSL codegen prints float constants with `toString()`, so 2^63 becomes an integer literal
    and the shader fails to compile; the failure shows up only as NaN outputs.
18. Per-kernel dumps repeat shared weights in every kernel and nested body (17x here); dedupe by
    content before shipping, and load each constant once on the device.
19. Synchronous jit tracing in jax-js blocks the event loop, so a `setInterval` progress keep-alive
    cannot fire during compile.
20. Capturing numpy state by reference records its end-of-run values when the code mutates in place
    later: copy at capture time.
21. A relative-error check `|a - b| / |b|` is NaN for inf vs finite, and NaN fails every `>` test, so
    the mismatch passes: treat non-finite differences as failures explicitly.
22. Kernel constants that differ per object are usually simple functions of the object's state; find
    and verify the mapping once, then prepare new objects without tracing kernels.
23. jax-js: never create cached device arrays lazily inside a jit trace (even a `reshape` of a host
    constant becomes a tracer); load everything a kernel needs before tracing it.
24. Per-op parity sweeps miss input classes: cos was 1 ULP on random inputs and 31 ULP at float32(pi/2),
    which the kernels feed it. Test the inputs the kernels actually see.
25. GPU shader compilers reassociate float math: any trick that relies on evaluation order (Cody-Waite,
    Dekker splits, Kahan) needs its exact parts in integer arithmetic.
26. A hash used as a cache key must hash every value exactly: `Number.isInteger(1e38)` is true, and an
    integer hash that keeps 64 bits maps it to 0.
27. An async memo that stores the value after `await` compiles everything twice (or 15x) under
    concurrency: store the promise.
28. jax-js computes `a / b` as `a * (1/b)`: 1 ULP off a quarter of the time, NaN for 0 / subnormal.
29. A constant array built inside a jitted function becomes a jaxpr constant that jax-js materializes at full
    size and keeps for the life of the jit cache: one zeros buffer per jitted function, not one in total.
    Fixed in jax-js@0.1.37 by sharing identical constants.
30. WebGPU runs are not run-to-run deterministic (final log density varies in the last printed digit): use
    wasm for byte-identity checks between library versions. Across machines it is larger: a fresh T4 VM
    (another driver and Dawn build) moved the 128 px result by 0.4 (2e-6 relative) with identical code.
31. A sandbox has no `process`: guard every `process.env` read in modules a job requires, and rehearse with
    `process` hidden from those modules, not only from the work function.
32. Inside `jit`, jax-js tracers have no `device`: a `x.device === 'webgpu'` guard is false while tracing,
    so fall back to `jax.defaultDevice()` or a wasm-only float64 path leaks onto WebGPU.
33. XLA CPU's fused multiply-add order differs between arm and x86: a bit-exact port is exact for one
    CPU. Record the reference on the CPU you compare against.
34. Bit-exact kernels still part trajectories at near-tie accept/reject decisions once float32 state drift
    builds up (energies near 2e5 are quantised to 1/64): compare posteriors, not trajectories.
