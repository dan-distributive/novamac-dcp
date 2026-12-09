# Numerical parity plan (novamac on jax-js vs JAX/XLA)

Dan, 2026-12-07: numerical parity is critical; perf and memory tuning come after it. Method taken
from the 3KIDNAS Fortran-to-JS parity work (~/DCP/3KIDNAS: JS_FORTRAN_PARITY_BISECTION_LEDGER.md,
JS_FORTRAN_PARITY_SESSION_2026-09-15.md / -09-28.md, BOOTSTRAP_RESAMPLE_DIVERGENCE.md), which got
to 134/134 realizations bit-identical.

## Rules carried over from 3KIDNAS

1. Ledger discipline: nothing is "ruled out" without an executed repro; nothing is a "root cause"
   until a minimal repro shows the same divergence pattern. Wrong evidence is struck, not deleted.
2. Compare bit patterns (float32 ULPs), never printed decimals.
3. Force identical inputs, including hidden state, to separate "does the math agree" from "did the
   trajectories part". Here the RNG keys are explicit kernel inputs and the host PRNG is exact
   integer threefry, so there is no hidden RNG state to force (unlike 3KIDNAS's idum).
4. Bisect back to the first divergence, not to where the symptom shows: a call-1 error took 98
   evaluations to surface in 3KIDNAS.
5. Discrete decisions amplify ULPs (3KIDNAS: particle counts, Nelder-Mead near-ties). Here: HMC
   accept/reject, Gibbs accept, re-noise accept, block releases, step-size adaptation thresholds.
   Measure the margin at every flip.
6. Do not declare "chaotic, irreducible" early: 3KIDNAS's first such conclusion was wrong.
7. Test one object and seed alone before mixing sources of randomness.
8. Do not trust comments or "should fuse / should not fuse" claims: check the generated code.

## Where bit-exactness can and cannot hold

XLA CPU and jax-js are different compilers, unlike 3KIDNAS where both sides ran the same libm
(fdlibm) and the same FFTW codelets. Expected per-op differences:
- transcendentals (exp, log, tanh, logistic, erf, sin/cos, pow): XLA CPU uses its own polynomial
  approximations; jax-js uses its own on wasm and WGSL built-ins on WebGPU (vendor-specific);
- fused multiply-add: XLA CPU (LLVM) may contract; wasm has no FMA; WGSL compilers may fuse;
- reduction order (sums, dot products, convolutions): XLA vectorises and tiles, jax-js has its own
  order, WebGPU workgroup trees differ again;
- subnormals: WebGPU may flush to zero.

So the bar is layered:
- per kernel, forced inputs: a measured ULP noise floor per output (median / p99 / max), no
  discrete flips; any outlier is a bug until a repro says otherwise;
- orchestration: exact (already: replay passes every branch, host math f64 like numpy);
- short runs: same decisions, final log densities equal to print precision (already at 16 px);
- long runs, where float32 differences eventually flip an accept decision: the posterior, not the
  trajectory. Distributions over seeds and objects must agree (as 3KIDNAS's UPDATE 13 concluded for
  bootstraps): per-parameter means within their Monte Carlo errors, chain diagnostics alike.
- A "parity numerics" mode, if a kernel's floor is too high: on wasm, transcendentals ported to
  match XLA's approximations bit for bit (as fdlibm was ported for 3KIDNAS); production keeps the
  fast built-ins. Not possible for WGSL built-ins on the GPU.

## Tools

- js/replay.js: orchestration, recorded outputs fed back (done, every branch).
- js/drift.js forced: every recorded call on the device with Python's inputs, ULPs per output.
- js/drift.js shadow: free run, each call compared with Python's at the same position: first input
  drift, growth, first discrete flip.
- To build: op-level sweeps (jax.jit(jnp.exp) etc. vs jax-js on the same 1e7 float32 inputs, per
  device) to attribute a kernel's floor to ops; decision-margin report at each flip; multi-seed
  posterior comparison (on the T4, never the laptop).

## Ledger

(entries: date, claim, repro, result)
- 2026-12-07. Claim: per kernel, with Python's inputs forced, jax-js wasm makes no discrete decision
  differently. Repro: `node js/drift.js kernels/replay-16-search forced wasm`. Result: confirmed, 0 flips
  on every call (notes/drift-16-forced-wasm.txt). Positions 92-99% bit-exact; sums over pixels (log
  likelihood) 35-45 eps of scale; log alpha (a difference of two large energies) is where the noise
  concentrates.
- 2026-12-07. Claim: jax-js transcendentals are the dominant per-op defect. Repro: `python
  tools/op_sweep.py kernels/op-sweep`, `node js/op-sweep.js kernels/op-sweep wasm|webgpu`, 1M inputs per
  op. Result: confirmed. vs float64 truth, p99 (XLA in brackets): wasm log 4590 (1), sin/cos ~700 (0),
  pow 409 (0), erf_inv 48 (1), exp 47 (1), atan2 22 (1), logistic 9 (1); WebGPU (Apple M2) exp 45,
  log 28, sin/cos ~800, pow 53, tanh outliers to 260k ULP near 0, even sqrt 2 ULP. sqrt/rsqrt on wasm
  are bit-identical to XLA.
- 2026-12-07. Fix: js/accurate-math.js (Cephes single precision, ACCURATE_MATH=1). Result after: exp
  98.4% bit-identical to XLA (XLA evidently uses the same algorithm) and <= 1 ULP of truth; logistic
  99.5% bit-identical; log, sin, cos, atan2, tanh <= 1 ULP at p99; expm1 2; erf_inv 3 (was 48). Same
  on WebGPU once sin/cos used a two-term reduction (below). pow not yet fixed.
- 2026-12-07. Claim: Dawn's WGSL compile reassociates a three-term subtraction chain inside a jitted
  (fused) kernel. Repro: `node js/repro-wgsl-reassoc.js`, x = 99.7, j = 128: `((a - j*C1) - j*C2) - j*C3`
  differs from the exact sequential result on WebGPU under jit only (wasm, and eager WebGPU, exact);
  two-term chains are kept. Runtime constants and a bitcast round trip do not prevent it. Result:
  confirmed; sin/cos reduction changed to two terms (12-bit C1).
- 2026-12-07. Accurate math inside the kernels (forced inputs, wasm): log prior p99 107 -> 8 eps,
  5.7 -> 1.9; log likelihood 41 -> 33 eps only, so the likelihood's floor has another main source:
  being attributed per equation (js/eqn-attr.js, REPLAY_EQN).
- 2026-12-07. Claim: eqn-attr's zero result for equation 905 (`broadcast_in_dim` of FLT_MAX) is a
  harness artefact. Repro: `broadcastTo(0)` then `broadcastTo(3.4e38)` in one process. Result: struck,
  it is a real jax-js-dcp bug (JAXJS-BUGS.md bug 5): the DCP fast-hash patch hashes 0, +/-FLT_MAX and
  2^75 alike and the simplify/program caches trust the hash. Impact on the novamac kernels, forced inputs,
  wasm, accurate math, original vs fixed bundle (`DRIFT_KERNELS=<k> node js/drift.js ... forced wasm`, one
  process per kernel): output identical for 12 of 13 kernels; make_chunk_runner_single_chain_2 not
  measured (runs out of memory at a 2.5 GB heap on the laptop, either bundle). So the bug did not touch
  these recordings, but it can, depending on which kernel compiles first: fix it before trusting runs.
  Fixed: jax-js@0.1.35 and js/jax-js-dcp.js (2026-12-07).
- 2026-12-07. Claim: the integer-split pow (the WebGPU-safe rewrite) cut the log likelihood floor.
  Repro: `ACCURATE_MATH=1 DRIFT_KERNELS=make_chunk_runner_single_chain node js/drift.js kernels/replay-16-search
  forced wasm` with the committed accurate-math.js (6f8db36) vs the current one. Result: confirmed, loglik
  p99 32.6 -> 9.9 eps of scale, log alpha p99 3031 -> 520, positions max 12.9 -> 4.3. Same 9.9 with the
  original and the fixed jax-js bundle, so not bug 5.
- 2026-12-07. Claim: cos's 31 eps in make_log_parts_lambda (#441, #648) is a reduction error. Repro: the
  inputs are float32(pi/2), where cos is -4.37e-8; the two-term Cody-Waite carries 36 bits of pi/4.
  Result: confirmed. Under WebGPU jit Metal also folds j*C1 + j*C2 + j*C3 into j*fround(pi/4) (z off by
  ~8e-6 at x = 292), so no float split survives there. Fix: five 12-bit integer chunks, each term
  float(j*m)*2^e exact (no common float factor to distribute): reduced argument within 1 ULP for x up to
  k*pi/2, k <= 200 (+-3 ULP neighbours), identical on wasm and WebGPU; cos equations now exact.
- 2026-12-07. Claim: jax-js division is not correctly rounded. Repro: 2^18 random float32 pairs, jax-js
  `np.divide` vs Math.fround(a/b). Result: confirmed, jax-js computes a*(1/b): 26% off by 1 ULP on wasm,
  0/subnormal = NaN; XLA's div equations are correctly rounded. Exact division on wasm (scaled `idiv`,
  which truncates a true quotient; needs `idiv` in jax.core, added to core-exports) makes every div
  equation exact, but changes loglik 9.9 -> 10.9 eps and raises the chunk runner's peak RSS 0.85 -> 1.33 GB
  (a frexp-based version that also fixes extreme exponents ran out of memory at 2.5 GB: jax-js inlines
  each elementwise expression into every consumer). Kept opt-in (EXACT_DIV=1). WebGPU: Metal's WGSL '/' is
  itself a reciprocal multiply, so no WGSL-level fix; Dawn's Metal math mode would have to change.
- 2026-12-07. Claim: end to end at 128 px the port reproduces Python's run. Repro: T4, `node live.js
  kernels/pack-128s webgpu --segment` (ACCURATE_MATH=1) after `node replay.js kernels/replay-128p-search`.
  Result: replay 64/64 calls in order, 0 input mismatches; free run final log density [296251.0, 252638.0]
  vs Python [296251.3, 252638.0] (1e-6 relative), same accept/re-noise decisions in the printed log.
- 2026-12-07. Claim: XLA CPU sums a single trailing axis of length 8k in 8 strided lanes plus a halving tree,
  other sums sequentially. Repro: Math.fround emulation of candidate orders on every reduce_sum in
  make_log_parts_lambda (2048 -> 1: only 8-lane-tree and 32-blocks match; 2 x [8,81] -> 8: only sequential).
  Result: confirmed for these; rule in accurate-math.js makes all three bit-exact on wasm; chunk runner loglik
  vs XLA p99 9.9 -> 7.5 eps, vs f64 17.4 -> 13.7 (XLA 10.4). Other shapes (multi-axis, non-trailing) untested.
- 2026-12-07. Against float64 truth (replay-16-ref64): positions, log prior, score at XLA's own error; the
  renoise log alpha and parts (differences of large energies) 5-10x XLA's, from the same sums.
- Note: jax-js wasm reductions use relaxed-SIMD `relaxed_madd` (fused or not depending on the CPU), so dot
  products can differ between workers: matters for cross-worker determinism, not yet measured.
- 2026-12-07. Claim: parity holds per seed, not just for the recorded one. Repro: T4, `SIZE=32 bash
  tools/seeds.sh 1 2 3 4 5 6` (data seed and sampler seed both = s; Python recording, replay, live WebGPU).
  Result: 6/6 seeds, 12/12 chains: replay 64/64 calls each; final log density equal to 0.1 (|diff| <= 0.1 on
  ~2.2e5); final positions within 2e-6 to 1.2e-5 of each chain's spread (notes/seeds-32.txt). jax-js ~37 s
  per run vs Python 190 s.
- Remaining local error in make_log_parts_lambda (wasm, forced, per equation): fft 2.2 eps, reduce_sum 1.9
  (summation order), conv 0.9, complex mul 0.7, pow 0.3, exp 0.2; every other equation bit-exact.
- Open: XLA flushes subnormal results to zero (its exp has huge "errors" vs truth exactly there); the
  port does not. Matters only if subnormals reach a decision.
- 2026-12-07. Claim: jax-js@0.1.37 (jit-const-share plus the compile/dispatch patches) changes no result.
  Repro: T4, seed 1 at 32 px, `JAXJS_BUNDLE=<bundle> node live.js kernels/eq-32 wasm --segment` with 0.1.36 and
  the new bundle. Result: confirmed, every result field of live-wasm.json identical (only timings differ).
- ~~Open (2026-12-07): in that wasm run chain 2 parts from Python (final log density 217849.4 vs 218518.4,
  positions 4.8e-3 of spread) while chain 1 matches (1.9e-6); same with 0.1.36, and the same seed matched
  both chains on WebGPU. Likely a flipped accept decision on the wasm float path: bisect with drift.js shadow.~~
  Closed below (a near-tie accept decision, not a bug).
- 2026-12-07. Claim: XLA CPU's pow is libm's (correctly rounded bar rare cases), not a float32 polynomial.
  Repro: `ACCURATE_MATH=1 OPS=pow node js/op-sweep.js kernels/op-sweep wasm`. Result: confirmed; XLA is 99.4%
  correctly rounded, max 1 ULP. Fix: pow in float64 on wasm (jax-js supports float64 there; frexp exact,
  log by the atanh series, exp2 by Taylor, one final rounding): 99.4% bit-identical to XLA (was 76.7%),
  max 1 ULP (was 4), 100% correctly rounded. WebGPU has no float64 and keeps the float32 version (79.6%).
  make_log_parts_lambda per equation: pow 0.3 -> 0.0 eps. Off: `globalThis.__novamacPow64 = false`.
- 2026-12-07. Claim: XLA CPU runs with denormals flushed, in and out. Repro (jax 0.12.1, laptop):
  jit(x * x) at 1e-20 -> 0; jit(y * 2), y = 1e-40 -> 0; log(1e-40) -> -inf; pow(2, -140) -> 0; op-sweep exp:
  all 1,973 subnormal truths are 0 in XLA. Result: confirmed. Fix: `ftz` on the outputs of exp, logistic and
  pow and the inputs of log and pow (accurate-math.js): exp vs XLA max 8,388,326 -> 1 ULP. Elementwise
  arithmetic elsewhere still keeps subnormals (flushing after every op would cost every kernel); matters only
  where a product underflows and then reaches a decision. Off: `globalThis.__novamacFtz = false`.
- 2026-12-07. Claim: XLA fuses the complex multiply into FMAs. Repro: Math.fround emulation of six
  candidate formulas on equation #507 of make_log_parts_lambda (the fft product, [8,24,13]). Result: confirmed,
  re = fma(-b, d, ac), im = fma(a, d, bc) match 100% of both parts (plain formulas 80%). Fix: emulated on wasm
  in float64 (a float32 product is exact there): #507 0.7 -> 0.0 eps.
- 2026-12-07. Claim: XLA's 3x3 stride-2 conv sums its 9 taps in a fixed SIMD order. Repro: emulation of
  sequential, reversed, column-major, lane (2/3/4/8) and tree orders, with and without FMA, on equations
  #495, #702, #859. Result: confirmed only for: row-major taps round-robin into 4 FMA lanes, lanes added
  (0 + 1) + (2 + 3), then the 9th tap FMA'd: 100% on all three (every sequential order 62-87%). This is the
  NEON (4-wide) layout on Apple silicon; x86 (the T4) may differ, checked below. Fix: that order in
  accurate-math.js for 1-in/1-out-feature unpadded convs on wasm: conv 0.9 -> 0.0 eps.
- 2026-12-07. After the four fixes, make_log_parts_lambda on wasm (`ACCURATE_MATH=1 node js/eqn-attr.js
  kernels/replay-16-ref64 make_log_parts_lambda wasm`, notes/eqn-attr-logparts-wasm-2.txt): every equation
  bit-exact with XLA except fft (2.2 eps, 3 equations), div (0.8, opt-in EXACT_DIV) and one exp (0.2).
  Chunk runner, forced inputs (12 values per output, so the shares move by one value at a time): loglik p99
  7.5 -> 7.0 eps, accept_prob_nuis bit-exact 83 -> 92%. 16 px live wasm: final positions vs Python 3.8e-6 /
  4.5e-6 -> 2.4e-6 / 1.9e-6 of each chain's spread, same decisions, wall 68.6 -> 76.1 s (laptop).
- 2026-12-07. Claim: the float64 path is wasm only. Repro: `ACCURATE_MATH=1 OPS=pow node js/op-sweep.js
  kernels/op-sweep webgpu`. Result: struck at first: inside jax.jit the arguments are tracers with no
  `.device`, so the `x.device !== 'webgpu'` test passed and WebGPU got a float64 kernel ("Unsupported dtype
  for WebGPU: float64"). The same test guarded the opt-in exact division. Fix: a tracer without a device
  uses jax.defaultDevice(); WebGPU pow back to 79.6%, 16 px live WebGPU run unchanged (positions 3.1e-6 /
  1.4e-6).
- 2026-12-07. Claim: wasm reductions can round differently on different CPUs. Source: jax-js emits
  f32x4.relaxed_madd for sums of products when the engine has relaxed SIMD; the spec lets it fuse or not.
  Fix (jax-js-dcp patch wasm-exact-madd, default on): plain mul then add, IEEE on every CPU. Cost: 16 px
  live wasm 75.4 -> 76.1 s (noise). Results change at the last bit (positions 2.36e-6 -> 2.44e-6 chain 1).
  Opt back in: `globalThis.__jaxRelaxedMadd = true`.
- 2026-12-07. Claim: chain 2's parting at 32 px seed 1 on wasm is one accept decision flipped by float32
  noise. Repro: T4, re-recorded (`REPLAY_AT=search NOVAMAC_PROFILE=fast NOVAMAC_SIZE=32 NOVAMAC_SEED=1
  NOVAMAC_SAMPLE_SEED=1 python replay.py workload_novamac.py ../kernels/eq-32`; replay 64/64); old code
  (5143763) and new code both give 217849.4 vs 218518.4; `DRIFT_DUMP=77 node js/drift.js kernels/eq-32 shadow
  wasm --segment`. Result: confirmed. No discrete output flips; inputs drift from call 25 (max 16k ULP of the
  state by call 76, log density 0.34 apart). At runner call 77, chain 2's last two HMC steps: jax-js log alpha
  -0.047 and -0.078 (accept prob 0.954, 0.925), Python +0.266 and +0.141 (accept 1). The uniform draw was above
  0.954, so jax-js rejected where Python accepted (log density stays 217847.8; Python moves to 218207.3, 218516.8).
  log alpha is a difference of two energies near 2.2e5 in float32, whose ULP is 1/64 nat, so drift of that size
  moves it by 0.3. Expected MCMC behaviour on a long float32 run, not a defect. On WebGPU the same seed matches
  both chains (seeds sweep below). The bar for long runs stays the posterior, not the trajectory.
- 2026-12-07. Claim: the arm-measured orders hold on x86 (T4, Xeon 8259CL, jax 0.12.1). Repro: per-equation
  attribution on the 32 px recording (`ACCURATE_MATH=1 node js/eqn-attr.js kernels/eq-32 make_log_parts_lambda
  wasm`, notes/par/eqn-attr-32-x86.txt) and emulation of candidate orders. Result: partly struck. pow (0.3 ->
  0.0 eps) and the FTZ hold. Complex multiply contracts differently: x86 re = fma(a, c, -bd), arm re =
  fma(-b, d, ac), im = fma(a, d, bc) on both (100% each): now selected by XLA_CPU (x86 default, arm for
  recordings made on Apple silicon). Conv: no sequential order (all 9! tap orders, best 80%), lane or tree
  order matches x86, so x86 keeps jax-js's order (0.9 eps). The 8-lane sum rule leaves one x86 sum (#1084,
  8192 -> 1) at 0.7 eps (5.5 without the rule); 60 random jnp.sum trials match no candidate exactly (best 78%),
  so the x86 order is still unknown. Remaining on x86: fft 1.8, conv 0.9, div 0.8 (opt-in exact), one sum
  0.7, one exp 0.4 eps; everything else bit-exact.
- 2026-12-07. Claim: the parity pass (pow, FTZ, FMA emulation, exact madd, jax-js@0.1.38) changes no
  published WebGPU result. Repro: T4, `SIZE=32 bash tools/seeds.sh 1 2 3 4 5 6` (notes/par/seeds-32-after.txt).
  Result: confirmed. All 12 final log densities equal the published seeds table to print precision, positions
  vs Python 2.1e-6 to 1.2e-5 of the spread, 33-56 s per seed on WebGPU vs 180-201 s JAX CPU. The FMA and
  float64 rules are wasm-only, so WebGPU output is unchanged by design.
- 2026-12-07. Claim: 128 px on WebGPU still gives js 296251.0 / 252638.0 (Python 296251.3 / 252638.0).
  Repro: new T4 VM (driver 580.196.07, Dawn webgpu 0.6.2), pack rebuilt from kernels/replay-128p (byte-identical
  with the committed pack.py), `node js/live.js kernels/pack-128p webgpu --segment` (notes/par/live-128p-*.log).
  Result: partly struck. This VM gives 296250.6 / 252637.6 (2e-6 relative to Python), 1:38 wall, 3.4 GB RSS,
  repeatable run to run, the same with FTZ off, with the pre-pass code (83d7c3d) and with the M5 code (9886b4a):
  the shift comes from the GPU platform of the new VM, not from the parity pass. The two runs already differ at
  step 8 (accept probability 3.18e-22 vs 2.25e-22). WebGPU numerics depend on driver and Dawn build: compare
  posteriors across machines, byte identity only on one machine.

### Parity round 2 (2026-12-07): division, contraction, FFT

Checkpoint: done = items 1 (div) and 5 (FFT) on wasm and Apple WebGPU; upstream drafts in notes/upstream-drafts/.
No VM: the g4dn.xlarge launch was denied by the permission classifier, so items 2-4 (x86 sum, exp, conv),
the x86 FFT mode, WebGPU on the T4, seeds.sh and the 128 px rerun are not done and wait for Dan's go-ahead.

- 2026-12-07. Claim: per-op float32 division is exact on wasm via one float64 divide. Repro: `XLA_CPU=arm
  ACCURATE_MATH=1 node js/eqn-attr.js kernels/replay-16-ref64 make_log_parts_lambda wasm`. Result: confirmed,
  54/54 div equations exact against eager XLA (was 19 not exact, 0.8 eps). Default on wasm (`__novamacDiv64`).
- 2026-12-07. Claim: inside fused kernels XLA CPU does not divide exactly. Repro: optimized HLO dump of the
  chunk runner (`XLA_FLAGS=--xla_dump_to`, 290 divides) plus per-case tests on arm. Result: confirmed, 100%
  of cases: x / constant (literal, folded, or embedded constant <= 1024 bytes) -> x * float32(1/c); larger
  constants are hoisted to arguments and divide exactly; (A/B)/C -> A/(B*C); A/(B/C) -> (A*C)/B;
  A/pow(B,C) -> A*pow(B,-C); A/sqrt(B) -> A*(1/sqrt B). x/exp(y) and x/broadcast(runtime) stay exact.
- 2026-12-07. Claim: LLVM contracts a*b+c inside XLA's arm fusions. Repro: objdump of the fusion .o files
  (fmadd, fmla.4s) and emulation. Result: confirmed: a*b+c and c+a*b -> fma (also when ab has other users),
  c - a*b -> fma(-a, b, c), a*b - c not contracted, a*b + c*d -> fma(a, b, cd), a*b - c*d -> fma(-c, d, ab).
  Fix: ir-run prep pass `RULES.__prepBody` rewrites the jaxpr the same way (off: `__novamacDivRewrite`,
  `__novamacContract` = false). Forced drift, 13 kernels (notes in scratch, cmpdrift): with the rewrites the
  chunk runner log alpha p99 1780 -> 534 eps, hvp_diag_3 p99 2.6 -> 0.8, hvp_diag_1 exact 8 -> 19%; a few
  outputs move the other way within noise (chunk_runner_2 logdensity p99 3.9 -> 6.5). Kept on by default.
- 2026-12-07. Claim: XLA CPU's FFT is DUCC0 (pinned aa46a4c2), not pocketfft-in-numpy, and can be
  reproduced exactly. Repro: tools/ducc_fft_emu.py (float32 transliteration of the passes, twiddles from
  UnityRoots in double) vs `jnp.fft.rfft2`/`irfft2`. Result: confirmed, 100% bit-identical at 24, 40 and 136
  points, batches 1 to 61, once two DUCC details are modelled: lines run in SIMD groups of 4 (NEON) without
  contraction, and the lines left over at the end of each thread's share run the scalar path, which clang
  compiles with a*b+c contracted to FMA; above 32768 elements the lines are split over the core count (8).
- 2026-12-07. Claim: XLA's own FFT output depends on the machine. Repro: `XLA_CPU=arm DUCC_THREADS=4 node
  js/ducc-fft-check.js <vectors>` against vectors from this 8-core Mac. Result: confirmed: 136x136x8 differs
  on 0.7% (rfft2) / 7.6% (irfft2) of outputs with 4 shares, up to 31% with vlen 8. 16 and 32 px at batch 8
  are not affected (no remainder lines, one thread). Upstream case: notes/upstream-drafts/ducc-fft-contraction.md.
- 2026-12-07. Fix: js/ducc-fft.js, DUCC's passes (rfftp2/3/4/5/generic, cfftp3/5/8/generic) vectorized over
  loop indices and lines with jax-js ops, installed with accurate math. Repro: `python tools/fft_vectors.py
  <dir>; XLA_CPU=arm DUCC_THREADS=8 node js/ducc-fft-check.js <dir> wasm|webgpu`. Result: 100% bit-identical
  under jit on wasm and on Apple WebGPU (jax-js np.fft: 18-22% on wasm, 3-12% on WebGPU). eqn-attr fft
  2.2 eps -> 0.0. Speed under jit: 136x136x8 rfft2 11.6 ms vs 15.8 ms (wasm), 5.3 vs 2.2 ms (WebGPU);
  24 and 40 points within 1 ms of jax-js. Off: `globalThis.__novamacDucc = false`.
- 2026-12-07. Claim: Dawn's Metal backend breaks IEEE order in fused kernels. Repro: `node
  js/repro-wgsl-contract.js`; MSL dump (`enable-dawn-features=dump_shaders`) shows `#pragma METAL fp
  math_mode(relaxed)`. Result: confirmed: a*b+c is an FMA (72.8% plain), (a+b)-a folds to b, three-term sums
  reassociate; eager kernels exact. A literal 1 does not separate a product, and jax-js moves constant
  factors past a ones buffer; an integer xor with a zeros buffer holds. ducc-fft.js routes every WebGPU
  product and sum through it, and emulates the scalar-path FMA with Dekker/Knuth error-free transforms.
  Untested on the T4 (Vulkan). Upstream case: notes/upstream-drafts/dawn-metal-math-mode.md.
- 2026-12-07. Kernel level after FFT, division and contraction (forced drift, wasm, arm refs): per-op the
  log parts lambda is now bit-exact except 6 divs (0.6 eps, the reciprocal rewrite applied to eager refs)
  and one exp (0.2); whole kernels still sit at a few eps (loglik p99 3.9-7.5) because XLA's fusions
  (kLoop plus 274 YNNPACK custom fusions in the chunk runner) order sums differently: next target.
- 2026-12-07. End to end, 16 px, laptop wasm, arm refs (`XLA_CPU=arm ACCURATE_MATH=1 node js/live.js
  kernels/replay-16-ref64 wasm`): final log densities 32195.8 / 34268.3 equal Python's with and without the
  DUCC FFT; positions vs Python 2.3e-6 / 2.2e-6 of the spread with it, 2.0e-6 / 2.1e-6 without (noise level,
  same decisions). 92.9 s wall, 3.65 GB peak. Published WebGPU and 128 px numbers are not re-measured (no
  VM); the FFT rule now also runs on WebGPU, so they may move in the last digit and need the T4 rerun.
- Checkpoint 2026-12-07 23:09 UTC: Dan approved one T4. VM i-02b7cc7d634a8e45c (g4dn.xlarge, ca-central-1), SG
  sg-0883d32bbe946893f (SSH from office-gw only). Terminate both when done; budget ~4 h.
- 2026-12-07. Claim: the x86 FFT follows the arm model plus LLVM contraction. Repro: on the T4, `XLA_CPU=x86
  DUCC_THREADS=4 node js/ducc-fft-check.js <x86 vectors> wasm|webgpu`. Result: partly confirmed. jaxlib
  builds DUCC with fp-contract=fast: an fmul feeding only one fadd/fsub fuses into it, left operand first;
  twiddle multiplies are SLP-vectorized with the products of the twiddle's real part fused (fwd re =
  fma(vr, wr, vi*wi), bwd re = fma(vr, wr, -(vi*wi))). ducc-fft.js LazyCtx records each pass and applies
  that rule. 100% at 24x24x8 and 40x40x8 (the novamac shapes), 99.9-99.97% at batches 23 and 61; 136x136
  96-99% (rfft2) / 78-96% (irfft2): the SSE remainder lines are not modelled (no tested mode matched).
  WebGPU (T4 Vulkan) gives the same figures as wasm. eqn-attr fft on x86 1.8 -> 0.0 eps.
- 2026-12-07. Claim: Vulkan (T4, Dawn webgpu 0.6.2) contracts and folds like Metal. Repro: `node
  js/repro-wgsl-contract.js` on the T4. Result: confirmed: a*b+c 73.1% plain, (a+b)-a 65.3%, 3-term
  (a+b)+(c+d)-(a+b) 75.0%; the xor-zeros barrier gives 100% on every pattern, as on Metal.
- 2026-12-07. Claim (item 2): x86 sum #1084 (8192 -> 1) has an order. Repro: optimized HLO dump
  (`XLA_FLAGS=--xla_dump_to`) shows `__ynn_fusion`: XLA hands it to YNNPACK; disassembly of
  `ynn::sum_k1_fp32_avx512` in libjax_common.so. Result: confirmed. 16 lanes; per 256 elements 4 groups of 4
  vectors, each summed in order, then the groups in order; 64-element steps for the rest, zero-padded tail;
  a Kahan update of the running sum every 1024 elements; a halving tree over the lanes. Emulation: 100% of
  jnp.sum for 4096 <= n <= 32768 on the T4 (outside: other paths; shorter sums keep the 8-lane rule).
  accurate-math.js `ynnSum`, x86 + wasm only (WebGPU folds the Kahan step). eqn-attr sum 0.7 -> 0.0.
- 2026-12-07. Claim (item 3): x86 exp differs by contraction. Repro: Cephes exp in numpy, plain vs FMA
  (x86 fp-contract=fast: z = fma(-k, C2, fma(-k, C1, x)), Horner by fma, p = fma(h, z*z, z) + 1) vs jnp.exp
  on 21,024 inputs. Result: confirmed: 99.99% with FMA vs 98.95% plain. Rule in accurate-math.js exp, x86 +
  wasm only (`__novamacExpFma`). eqn-attr exp 0.4 -> 0.0.
- 2026-12-07. Claim (item 4): x86 conv has a fixed tap order. Repro: HLO shows a plain `convolution`
  (XLA's Eigen conv thunk); 10 candidate orders (sequential plain/FMA, reversed, column-major, 4/8-lane,
  even/odd accumulators) on 8x1x66x66, and one patch alone vs the same patch inside an image. Result:
  struck: best 52%, and a patch alone gives a different value than in an image in 23 of 35 positions: the
  order depends on where the output sits in Eigen's GEMM blocking. Left at 0.9 eps (3 eqns), time-boxed.
- 2026-12-07. Note: the 2 remaining x86 div residuals (#558, #569, x / literal 65, 0.5 eps) are the
  per-equation harness: its reference is eager XLA, which divides exactly; in the fused kernel XLA
  multiplies by float32(1/65), which is what the rule does. Per op, x86 log parts lambda is now bit-exact
  except conv.
- 2026-12-07. Fix: jax-js-dcp.js `jit` spread a long pending list into `splice(0, 0, ...prevPending)`; the
  x86 FFT port's extra eager ops (float64 FMA) overflowed the stack at 32 px on wasm ("Maximum call stack
  size exceeded"). Now a loop. 16 px x86-mode wasm runs (32195.8 / 34268.3, = Python). Needs the same
  change in the jax-js-dcp source before the next jax-js package.
- 2026-12-07. Package check (coordinator request), T4 WebGPU, live people data, `node pkg-live.js . <base>
  <size> <object> 3` with navigator.gpu from dawn.node. Published novamac-dcp 0.1.0 + jax-js 0.1.38:
  32 px object 7 [98747.3046875, 91698.6640625] 126.0 s 2.54 GB; 128 px object 2 [698377.3125,
  628473.875] 143.7 s 3.33 GB. Scratch package from HEAD (make-package.js, 8 modules, ducc-fft on by
  default) with the same jax-js: 32 px [98747.3203125, 91698.65625] 128.0 s 3.69 GB; 128 px [698377.1875,
  628473.8125] 305.2 s 7.88 GB (seeds.sh running on the same VM: times inflated, memory not). The next
  package moves WebGPU results in the low digits and, on WebGPU, costs ~2.4x memory at 128 px (x86 lazy
  FFT with Dekker FMAs and barriers).

VM cost tally (round 2; g4dn.xlarge on-demand ca-central-1 ~US$0.58/h, EBS negligible):
- i-02b7cc7d634a8e45c g4dn.xlarge (T4), SG sg-0883d32bbe946893f, up 2026-12-07 23:08 UTC, terminated with its
  SG 2026-12-08 ~12:00 UTC (confirmed by describe calls): ~12.9 h, ~US$7.50. Idle 01:03-01:15 and again for
  several hours during a second rate-limit stop before termination.
- 2026-12-08. Claim: WebGPU at 128 px is repeatable run to run on one machine (entry above). Repro: T4,
  published novamac-dcp 0.1.0, `pkg-live.js . <people base> 128 2 3`, jax-js 0.1.38 and 0.1.39 alternated,
  4 runs (seeds.sh sharing the VM for the first two). Result: struck for this path: chain 1 698377.3125 every
  time, chain 2 628473.875 / 628473.8125 / 628559.3125 / 628559.3125. Same values from both jax-js versions,
  so not the splice fix; the source of the nondeterminism (GPU scheduling, atomics, async readback order) is
  next on the WebGPU list. jax-js 0.1.39 published 2026-12-08 (Dan's OK) after this check.
- 2026-12-08. Claim: this round changes no published WebGPU seed result. Repro: T4, `SIZE=32 DEVS="webgpu
  wasm" bash tools/seeds.sh 1 2 3 4 5 6` at a745b79's code (notes/par/seeds-32-round2.txt). Result:
  confirmed for WebGPU: all 12 chains equal Python (seed 4 chain 2 js 218942.7 vs 218942.6 printed;
  positions 1.8e-6 to 1.2e-5 of spread, as published). Python on this VM printed seed 2 chain 2 228615.4
  where the published table has 228615.3: the XLA reference itself moved by a last digit between VMs.
  wasm (x86 rules): 7 of 12 chains diverge (seeds 1, 2, 4, 5, 6; positions up to 4.8e-3 of spread),
  440-500 s per seed, 6.0-6.7 GB RSS. Seed 1 is the known call-77 flip; the rest are new information
  (wasm seeds were never run at 32 px before). Next: forced per-kernel drift, wasm vs WebGPU.
- 2026-12-08. Claim: x86 XLA contracts like arm. Repro: tools/x86/contract.py and contract2.py on the T4
  (jit vs numpy plain / FMA, 65536 values each). Result: partly struck: a*b+c, c+a*b, a*b-c, c-a*b are 100%
  FMA (left product first when both are products), but a product with any other user stays plain (100%):
  (p+c)*p, (p+c)-(p+e), and (p+c, p) as two outputs. arm contracts reused products too. Fix: the
  `__prepBody` contraction requires a single-use product on x86 (`__novamacSingleUse = false` reverts).
  Forced drift, x86 recording (kernels/eq-32), wasm: chunk runner loglik median 4 -> 3 ULP (call set 1:
  scaled median 1.70 -> 1.09), score fn and hvp unchanged within noise. WebGPU on the same recording: 1 ULP
  median. One chunk-runner call flips an accept inside its chunk on wasm, not on WebGPU (accept_prob
  p99 869108 eps). Remaining wasm gap is XLA's fused-kernel order (next target).
- 2026-12-08. Claim: the DUCC FFT improves 128 px on WebGPU. Repro: T4, pack-128p rebuilt in the per-object
  layout from kernels/replay-128p (tools/pack.py), `node live.js ../kernels/pack-128p webgpu --segment`,
  DUCC on / off (`-r` preload setting `__novamacDucc = false`), twice each. Result: struck. On: 296250.6 /
  252637.5 and 296250.5 / 252637.5, 182 s, 5.6-7.7 GB. Off: 296250.6 / 252637.6 both runs (= the earlier
  VM), 78-80 s, 3.4-3.5 GB. Python 296251.3 / 252638.0. Fix: ducc-fft.js runs on WebGPU only with
  `__novamacDucc = true`; wasm keeps it. With it off, live.js at 128 px is repeatable on this VM; the
  pkg-live (dcp-work.js) path is not (entry above): the difference between the two paths is next.
- 2026-12-08. Claim: Metal and Vulkan turn an unbarriered a*b+c inside a jitted kernel into a true FMA.
  Repro: 2^18 random triples, jit(a*b+c) vs float64 reference, Mac (Metal) and T4 (Vulkan); barriered
  inputs, a negated addend, a broadcast constant, [m,1]*[1,n], a gather input. Result: confirmed, 100% in
  every case on both. Used for k.fma in ducc-fft.js under jit, it broke the scalar-line cases (136x136x3
  75% rfft2): something in the full graph (likely jit CSE sharing a product between two FMAs) rounds the
  product. Reverted; not needed now that DUCC is opt-in on WebGPU.
- 2026-12-08. Package check, scratch novamac-dcp from this commit (DUCC opt-in on WebGPU) + jax-js 0.1.39,
  T4 WebGPU, live data: 32 px object 7 [98747.3125, 91698.6640625] 77.9 s 2.53 GB (0.1.0: 98747.3046875,
  same chain 2); 128 px object 2 [698377.3125, 628559.375] 99.6 s 3.46 GB and [698377.3125, 628473.875]
  100.1 s 3.43 GB (0.1.0: the same two chain-2 values, 3.3 GB). Memory back to 0.1.0's level; ready to
  publish as far as this round goes. The 32 px chain-1 shift is this round's rules that also run on WebGPU
  (division, contraction order); the 32 px seeds with them match Python in 12 of 12 chains.
- 2026-12-08. Claim: the 128 px run-to-run variation on the launcher path comes from a jax-js runtime
  feature. Repro: T4, scratch package (6ea5d47) + jax-js 0.1.39, `pkg-live.js . <people> 128 2 3`, 3 runs
  each with `-r` preloads: baseline; `__jaxEagerJit/__jaxEagerPrepare = false`; `__jaxJitPlan/__jaxPlanShare
  = false`; `__jaxFastFree/FreeViews/PoolPrefer/BestFit = false`; `__jaxBatchSubmit = false`. Result: struck:
  every group still varies (baseline chain 1 698377.1875-.375, chain 2 628473.875 / 628559.375 /
  628926.25). New bug: with eager jit and eager prepare off, the final log density is NaN (null) on every
  run (270 s, 6.1 GB): the non-default jit path loses or corrupts data (notes/JAXJS-BUGS.md, open).
- 2026-12-08. Bisection of the 128 px run-to-run variation (dcp-work.js path, people pack-128 object 2,
  seed 3, T4 WebGPU). Tools (off by default): kernel-provider.js `__novamacCallLog` (hash of every call's
  inputs/outputs), `__novamacCallDump` (keep inputs of chosen calls), `__novamacCallRepeat = [n, k]` (rerun
  call n k times in the live run), ir-run.js `__novamacSegCapture` (per-segment outputs). Results:
  1. dcp-work.js with local modules varies too (not the package wrapper); live.js on the same pack without
     seed/settings overrides is repeatable (544420.0 / 576601.8, 3 runs).
  2. First divergence: call #2 (make_chunk_runner_single_chain, 1 step), inputs hash-identical, outputs differ.
  3. Replayed alone in a fresh process: 30/30 identical, also with calls 0-2 in sequence and with the
     buffer pool filled with random bits. In the live run, the same call on the same inputs: 4-5 distinct
     output sets of 7: GPU-side, context-dependent.
  4. Inside the call: segment 0 stable, segment 1 of 3 (the host scan; each step one jitted function) varies.
  5. Flags, in-run repeat of call 2: `__jaxRowReduce = false` -> 1 distinct of 7 (stable). Still varies:
     custom matmul off (TiledMatmul/MmVec/MmSplitK), bind-group cache off, fast replay off, const share off,
     jit plan/plan share off, fast free/free views/pool prefer/best fit off, batch submit off.
  So the DCP row-reduce kernel (jax-js-dcp/row-reduce.inc.js) is implicated. Its WGSL has no visible race
  (barriers in uniform control flow, each tree step touches disjoint slots). Next: capture one row-reduce
  dispatch's bound inputs in-run for a standalone repro.
- 2026-12-08. Root cause of the WebGPU run-to-run variation: upstream jax-js float32 scatter-add (atomic
  compare-and-swap add, scheduling-dependent sum order); bisected to dispatch #6943 of 14992 in call #2 with
  all buffers fresh (notes/JAXJS-BUGS.md Bug 7, minimal repro tools/repro/scatter-determinism.js). Row-reduce
  only changed the timing. Fix: jax-js-dcp patch `scatter-det` (updates summed per output in index order, as
  XLA CPU and wasm), published as jax-js 0.1.40 after the pkg-live check with novamac-dcp 0.1.1: 32 px 3/3
  identical 72.6-73.0 s 2.52-2.55 GB, 128 px 3/3 identical 105.9-108.2 s 3.39-3.49 GB (0.1.39 same VM:
  71.5 s 2.50 GB, 97-107 s 3.39-3.47 GB, both varying). Row-reduce stopgap dropped.
- 2026-12-08. Claim: with jax-js 0.1.40 the WebGPU seeds and 128 px still match Python. Repro: T4,
  `SIZE=32 DEVS=webgpu bash tools/seeds.sh 1 2 3 4 5 6` (notes/par/seeds-32-jaxjs0140.txt); `node live.js
  ../kernels/pack-128p webgpu --segment` twice. Result: confirmed: 12/12 chains equal Python's final log
  densities, positions 2.1e-6 to 1.2e-5 of the spread, 42-43 s per seed; 128 px 296250.7 / 252637.6 both
  runs (Python 296251.3 / 252638.0; was 296250.6 / 252637.6), 82-83 s, 3.37 GB.
- 2026-12-08. Claim: double-float energy totals make accept decisions match across platforms. Repro: local
  novamac branch dd-energy (notes/upstream-drafts/novamac-dd-energy.patch; novamac/ddsum.py TwoSum behind
  lax.optimization_barrier, which the port maps to the integer xor barrier on WebGPU), NOVAMAC_DD_ENERGY=1;
  g4dn.2xlarge T4 (8 vCPU, the reference machine for this comparison), `SIZE=32 DEVS="webgpu wasm"
  TAG=dd|base bash tools/seeds.sh 1 2 3 4 5 6` run side by side (notes/par/seeds-32-dd.txt, -base.txt).
  Result: partly confirmed. Decisions matching Python, 12 chains: WebGPU 12/12 both; wasm 5/12 -> 11/12
  (seed 3 chain 2 still flips). Python's chains with and without the change end at the same log density on
  all 12 (no posterior change on these seeds). Cost: Python 238-246 s vs 203-233 s per seed (~+8%, both
  runs sharing the VM); port unchanged (wasm 429-455 s either way, WebGPU 42-64 s). 16 px forced drift:
  log alpha js vs JAX 48 -> 42 ULP median, i.e. at the kernel level the per-term and leapfrog-gradient
  differences dominate; the sums' ~ulp(total) noise (0.016 nat at 2e5) is what the change removes, and
  that is what was flipping most chains. vs a float64 replay (REPLAY_REF64, which also integrates the
  trajectory in float64) the scene log alpha error is 1.7e-3 -> 1.4e-3 nat median: that reference is not
  the right yardstick for this change.
- VM: i-0def7b3bb3e035fbe g4dn.2xlarge, SG sg-0cf5d7f602f9131e5, up 2026-12-08 12:13 UTC, runs done ~14:00,
  idle during a rate-limit stop, terminated ~16:45 UTC with its SG (~4.5 h, ~US$3.70).
- 2026-12-08. jax-js 0.1.40's scatter-det bound 11 storage buffers for a float scatter with 4 index arrays
  (novamac [2,8,N] -> [2,8,9,9], 28 calls per run), past Apple's 10: invalid pipeline on Metal, novamac 16 px
  on Metal 32218.5 / 34304.0 vs Python 32195.8 / 34268.3. Found while building the GPU profiler. Fix (0.1.41):
  one scratch binding, a clear pass, atomic fallback above the device limit. Regression test
  tools/repro/scatter-limits.js (every novamac shape plus a 6-index case, at the device limit, at 8, and a
  forced budget of 6). Metal 16 px after: 32195.8 / 34268.2, no WebGPU errors; T4 pkg-live 3/3 at 32 and
  128 px. jax-js 0.1.41 published 2026-12-08 (coordinator, after these checks). Cost on an idle T4 at 128 px:
  120 s / 4.31 GB vs 0.1.40 103 s / 3.88 GB, identical results: to recover in 0.1.42.
- VM: i-0431ddb78856612a2 g4dn.xlarge (pinned reference type, 4 vCPU), SG sg-073e09731b51c0040, up 2026-12-08
  16:54 UTC for the WebGPU breakdown and the 0.1.41 checks, terminated with its SG by the coordinator.
- 2026-12-08/09. WebGPU error breakdown (approved). Repro: g4dn.xlarge T4 (pinned reference type, 4 vCPU),
  seed 1 recorded at 32 and 128 px with REPLAY_EQN=make_log_parts_lambda; eqn-attr on WebGPU; forced drift
  and live with one switch at a time (notes/par/breakdown/, run by /tmp/breakdown.sh). Results:
  1. Per op (XLA inputs forced), the WebGPU FFT is the outlier: 21.4 eps max at 32 px, 203.9 at 128 px
     (136 points); every other op <= 0.9 eps (conv, div, sqrt, mul, exp, pow).
  2. Chunk runner, forced drift at 128 px (loglik worst median / p99 ULP over call groups): base 4/73, DUCC
     FFT on 2/10, sum-order rule off 2/8, contraction off 4/73, division rewrite off 4/73; accurate math off
     wrecks the prior (24 ULP median vs 4). At 32 px the switches move little and inconsistently.
  3. End to end at 128 px (this recording's log density is ~4.4e6, float32 spacing 0.5 nat): base js
     4448980.0 / 4372651.0 vs Python 4448979.0 / 4372652.0, i.e. 2 ULP of the total; positions 2.3e-5 / 3.1e-4
     of the spread. DUCC on: identical finals at 192 s / 7.0 GB (base 65 s / 2.1 GB); contraction off:
     identical; accurate math off: 2.5 nat worse. 32 px: every variant equals Python at print precision.
  Verdict: the remaining 128 px "gap" is the float32 resolution of the totals, not error any switch removes.
  Worth fixing: the WebGPU FFT twiddles (GPU cos/sin under relaxed precision): done as jax-js-dcp
  fft-gpu-table (a float64-rounded table per size; Metal n=136 11.1 -> 1.9 eps, n=69 30.2 -> 3.0, no time
  cost; tools/repro/fft-gpu-accuracy.js), next jax-js version. Not worth it on WebGPU: DUCC (3x time, 3.3x
  memory, no visible gain), contraction and division rules (no measurable effect). Open: the arm-measured
  sum-order rule may hurt against an x86 reference on WebGPU (128 px drift improves with it off, 32 px does
  not); needs a repeat before changing.

## Overlapping convolution windows

The shared jax-js graph compiler computes a convolution input once when
overlapping windows would otherwise repeatedly evaluate its fused producer.
The default policy (`JAX_CONV_REUSE=short`) applies to reductions with at most
16 terms. In Node, set `JAX_CONV_REUSE=0` to disable it or
`JAX_CONV_REUSE=all` to include longer reductions.

A paired run on a Quadro T1000 compared disabled and default settings for the
128 px novamac sampler (two chains, 80 steps, segmented execution and accurate
math). The timings are CUDA-event GPU times from the PTX backend in
commit `4af1cb9`.

| GPU time | Disabled | Default | Change |
|---|---:|---:|---:|
| Total GPU busy time | 50.2 s | 48.0 s | −2.2 s (−4.4%) |
| Short reductions | 7.12 s | 4.26 s | −2.86 s (−40.2%) |
| Elementwise kernels | 15.24 s | 15.91 s | +0.67 s (+4.4%) |

Both settings produced identical final positions and log densities
(296251.1 and 252637.7). All 75 PTX operation checks passed on that revision.
The extra elementwise work computes the convolution input for reuse. The
patch also runs on WebGPU through the shared compiler.

To repeat the timing, check out `4af1cb9` in a separate worktree, build its
PTX addon and use the same `replay-t1000-128` recording. Warm the backend's
disk caches for each setting before collecting the profiled runs.

```sh
for mode in 0 short; do
  JAX_CONV_REUSE="$mode" ACCURATE_MATH=1 JAX_PTX_PROFILE=1 \
    node --max-old-space-size=16000 js/live.js kernels/replay-t1000-128 ptx --segment
done
```

### Local WebGPU measurements

The benchmark used object 0 from the local `pack-t1000-128` recording
(128 px, two chains, 80 steps) on a Quadro T1000 Max-Q with Dawn 0.6.2,
Vulkan, and NVIDIA driver 595.99.02.
The runs used PR commit `df29caa`, Node 24.23.0, segmented execution,
and `ACCURATE_MATH=1`. Each of four fresh processes ran the sampler twice
with the same initial state and a shared provider within that process.
Process order was reuse off, on, on, off (`JAX_CONV_REUSE=0` or `short`).
Timings cover `runSample` wall time.

| Sampler wall time | Reuse off, seconds | Reuse on, seconds | Mean change |
|---|---:|---:|---:|
| Fresh process | 135.0, 226.0 | 153.9, 130.2 | 180.5 → 142.1 s (-21.3%) |
| Warmed process | 128.4, 171.0 | 118.0, 159.5 | 149.7 → 138.8 s (-7.3%) |

The warmed run was 8.1% faster with reuse in the first pair and 6.7% faster
in the reversed-order pair. The fresh-process comparison reversed direction.
With two timings per mode and substantial run-to-run variation, the warmed
improvement is provisional and the fresh-process effect is inconclusive.
Final positions were byte-identical and the recorded log-density, step-size,
curvature-probe, and re-noise summaries matched across all eight runs.
- 2026-12-09. jax-js 0.1.42 published after an idle-T4 check (novamac-dcp 0.1.1 launcher): 128 px 3/3 identical,
  102-110 s / 3.9-4.2 GB (0.1.40 101-102 s / 3.6-3.8 GB, 0.1.41 105-106 s / 4.0 GB, same results); 32 px 3/3,
  65 s / 2.4-2.5 GB.
- 2026-12-09. jbemmel's PRs #1 and #2 (WebGPU conv window reuse; tiled convs, split reductions, unsigned
  indexing, unrolled FFT with float64-rounded twiddles). Repro: pinned T4 (g4dn.xlarge), both PRs applied to
  0.1.42, recordings seeds 1-6 at 32 px and seed 1 at 128 px with REPLAY_EQN (notes/par/jbemmel/, evalpr.sh).
  Result: confirmed on every check. FFT per op vs XLA 21.4 -> 3.0 eps (32 px), 203.9 -> 12.4 (128 px), other ops
  unchanged (<= 0.9); seeds 1-6 12/12 equal Python with and without; 128 px vs Python chain 2 4372651.0 ->
  4372652.0 (= Python), positions 3.1e-4 -> 9.2e-5 of the spread; launcher path 3/3 identical, 128 px 86-88 s /
  3.2-3.6 GB vs 102-110 s / 3.9-4.2 GB, 32 px 61-62 s vs 65 s. His FFT beat the twiddle table drafted in
  dcp-packages be97a4d (vs float64 DFT: n=69 1.8 vs 3.0 eps, 0.63 vs 0.79 ms), which was dropped. Each switch
  off alone stays within a print digit of Python; single-run timings moved with run order, so no per-switch
  attribution. Merged into main; ported unchanged to dcp-packages jbemmel.patches.json; published as jax-js
  0.1.43 after the same check on the exact file (md5 7316375f): 128 px 3/3 [698377.125, 628927] 86-88 s,
  32 px 3/3 [98747.3046875, 91698.671875] 61-62 s; scatter-limits ok at 16 and 8; FFT on the T4 1.0-1.9 eps.
- VM: i-0d187e024b8bc993b g4dn.xlarge, SG sg-0746f02c663e7059e, up 2026-12-09 00:49 UTC for the 0.1.42, PR and
  0.1.43 checks; terminated with its SG ~2026-12-09 21:55 UTC (confirmed), including time idle during a
  rate-limit stop.
