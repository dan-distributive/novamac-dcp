# Parity status: where we are (read this first)

Updated 2026-12-08. One page for Dan; the evidence and every repro are in PARITY.md (the ledger).
Reference: novamac in JAX/XLA on CPU (x86, the T4 VM's Xeon 8259CL, jax 0.12.1).

## Headline

- **WebGPU (what DCP jobs run):** same decisions and same final answer as Python. Seeds 1-6 at 32 px:
  12/12 chains equal Python's final log densities, positions within 2e-6 to 1.2e-5 of the posterior
  spread, ~42 s per seed vs Python's 180-200 s. 128 px: 296250.7 / 252637.6 vs Python 296251.3 /
  252638.0 (about 2e-6 relative). Not bit-identical (see "What's left").
- **Repeatable:** since jax-js 0.1.40 every run on the same machine gives identical bits, at 32 and
  128 px, through the live launcher too, at the previous speed and memory.
- **wasm (CPU fallback):** almost every single operation now matches XLA bit for bit on x86, but whole
  kernels drift a few ULP (XLA's fused-kernel order), and at 32 px 7 of 12 chains take a different
  path to the same posterior after a near-tie accept decision flips.

## What was fixed (in order found)

| Item | Before -> after | Where |
|---|---|---|
| pow | 76.7% -> 99.4% bit-identical (wasm, float64 path) | accurate-math.js |
| Subnormals | XLA flushes them; now we do too (exp max error 8.4M -> 1 ULP) | accurate-math.js |
| Complex multiply, conv (arm) | FMA order emulated: 0.7 / 0.9 eps -> 0 | accurate-math.js |
| FFT | DUCC (XLA's CPU FFT) reproduced bit for bit: 2.2 eps -> 0 (wasm; opt-in on WebGPU) | ducc-fft.js |
| Division | correctly rounded on wasm via float64 | accurate-math.js |
| x86 sum (8192 -> 1) | XLA's YNNPACK 16-lane Kahan order read from machine code: 0.7 -> 0 | accurate-math.js |
| x86 exp | Cephes polynomial with FMA: 0.4 -> 0 | accurate-math.js |
| x86 FMA rule | fuse a*b+-c only when the product has one use (as XLA x86 does) | accurate-math.js |
| Run-to-run variation (WebGPU) | float32 scatter-add used an atomic CAS loop, so addition order followed thread scheduling. Now deterministic, in XLA's sequential order, and faster at novamac's worst shape (155 vs 534 ms per 50) | jax-js 0.1.40 (scatter-det), upstream PR #274 |
| jit stack overflow on long eager queues | fixed | jax-js 0.1.39 |

Not a bug, classified: seed 1 chain 2 parting on wasm is one accept decision at a near-tie (log alpha
-0.05 vs +0.27): float32 energies near 2.2e5 only resolve steps of 1/64 nat.

## What's left on WebGPU (ranked by the T4 breakdown, 2026-12-09)

Measured op by op (XLA's inputs forced), kernel by kernel and end to end, one switch at a time
(PARITY.md, notes/par/breakdown/):
1. **FFT twiddles:** the one real outlier. jax-js computed each twiddle with GPU cos/sin under relaxed
   precision: 21 eps at 32 px, 204 eps at 128 px (other ops <= 0.9 eps). Fixed with a float64-rounded table
   per FFT size (n=136: 11.1 -> 1.9 eps, n=69: 30.2 -> 3.0, no time cost); ships in the next jax-js.
2. **The 128 px "gap" is float32 resolution:** totals near 4.4e6 have a spacing of 0.5 nat; js and Python
   differ by 2 of those, positions by 2e-5 to 3e-4 of the spread. No switch changes the final answer.
3. **Not worth it on WebGPU:** the exact DUCC FFT (3x time, 3.3x memory, same final answer), the contraction
   and division rules (no measurable effect). Accurate math stays on (off makes the prior 6x worse).
4. **Open:** our sum-order rule (measured on arm) may slightly hurt against the x86 reference on WebGPU at
   128 px; needs a repeat before changing.
5. The reference itself moves between machines (core count, SIMD width): the pinned reference machine for
   bit-level claims is a g4dn.xlarge (4 vCPU Xeon 8259CL, jax 0.12.1).

## In progress / next

1. **Energy difference (the decision-identical fix):** prototyped as double-float (TwoSum) energy totals
   in a local copy of novamac (likelihood, host prior, kinetic; HMC scene and nuisance steps and the
   re-noise move), behind NOVAMAC_DD_ENERGY=1. 32 px seeds 1-6, same VM: wasm decisions matching Python
   5/12 -> 11/12, WebGPU 12/12 either way; Python's own chains unchanged (all 12 final log densities equal
   the unmodified sampler's); Python ~+8% time, no measurable cost in the port. One wasm chain (seed 3,
   chain 2) still flips: the remaining noise is per-term and in the leapfrog gradients, not the sums.
   Proposal + patch for Connor: notes/upstream-drafts/novamac-log-alpha.md and novamac-dd-energy.patch.
   Filed 2026-12-08 as https://github.com/ConnorStoneAstro/novamac/issues/2 (Dan chose a GitHub issue).
2. **WebGPU error breakdown:** done (above). Next jax-js: the FFT twiddle table.
3. **TFLOPS measurement (approved):** WebGPU timestamp queries + FP32 op count from the generated
   shaders, as a LinkedIn commenter did (23.53e12 ops at 128 px, 0.275 TFLOPS on a Quadro T1000).

## Packages and upstream

- jax-js on DCP: 0.1.41 (scatter-det within Apple's 10-storage-buffer limit; 0.1.40 gave wrong results on
  Macs for one scatter shape). 0.1.42 (same, without 0.1.41's 16% time cost) is being checked. The launcher loads jax-js unpinned, so each new
  version is live immediately; every publish is preceded by a 3-run check with the live novamac package.
- novamac-dcp on DCP: 0.1.1 (live). 0.1.2 not published: e640f00 only adds off-by-default debug hooks.
- Upstream jax-js PRs: merged #263, #264, #268, #269, #271; open #266, #270, #274 (deterministic
  scatter-add, CI green); closed #265, #267.
- Upstream drafts, not filed: notes/upstream-drafts/ (DUCC fp-contract, Dawn Metal math mode, XLA
  divide-by-constant, jax-js division, novamac log alpha).

## Costs

Parity VMs are tallied in PARITY.md (g4dn.xlarge T4 ~US$0.58/h; terminated when idle).
