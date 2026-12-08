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

## What's left on WebGPU (unranked until measured)

1. GPU compiler relaxed maths: Metal and Vulkan fuse a*b+c and reorder sums (~70% plain). Fixable per
   op with an integer barrier (cost); real fix is a Dawn strict-math toggle (draft).
2. FFT: exact DUCC port is off on WebGPU by default (2x time and memory at 128 px, no visible gain).
3. exp/log/pow/sin/cos/tanh: WGSL built-ins, not XLA's formulas (pow 79.6% bit-identical).
4. Division: GPU '/' is a reciprocal multiply, not correctly rounded.
5. Summation order: GPU workgroup trees vs XLA's order (our sum rules apply on wasm only).
6. XLA fusion order and in-fusion FMA contraction.
7. The reference moves: XLA's FFT bits depend on core count and SIMD width; Python printed seed 2 as
   228615.4 on one VM and 228615.3 on another. Pin one reference machine for bit-level claims.

## In progress / next

1. **Energy difference (the decision-identical fix):** prototyped as double-float (TwoSum) energy totals
   in a local copy of novamac (likelihood, host prior, kinetic; HMC scene and nuisance steps and the
   re-noise move), behind NOVAMAC_DD_ENERGY=1. 32 px seeds 1-6, same VM: wasm decisions matching Python
   5/12 -> 11/12, WebGPU 12/12 either way; Python's own chains unchanged (all 12 final log densities equal
   the unmodified sampler's); Python ~+8% time, no measurable cost in the port. One wasm chain (seed 3,
   chain 2) still flips: the remaining noise is per-term and in the leapfrog gradients, not the sums.
   Proposal + patch for Connor: notes/upstream-drafts/novamac-log-alpha.md and novamac-dd-energy.patch.
   Filed 2026-12-08 as https://github.com/ConnorStoneAstro/novamac/issues/2 (Dan chose a GitHub issue).
2. **WebGPU error breakdown (approved):** per-operation attribution on the T4 to rank items 1-6, then
   fix the biggest first, each behind a switch with its speed and memory cost measured.
3. **TFLOPS measurement (approved):** WebGPU timestamp queries + FP32 op count from the generated
   shaders, as a LinkedIn commenter did (23.53e12 ops at 128 px, 0.275 TFLOPS on a Quadro T1000).

## Packages and upstream

- jax-js on DCP: 0.1.40 (deterministic scatter-add). The launcher loads jax-js unpinned, so each new
  version is live immediately; every publish is preceded by a 3-run check with the live novamac package.
- novamac-dcp on DCP: 0.1.1 (live). 0.1.2 not published: e640f00 only adds off-by-default debug hooks.
- Upstream jax-js PRs: merged #263, #264, #268, #269, #271; open #266, #270, #274 (deterministic
  scatter-add, CI green); closed #265, #267.
- Upstream drafts, not filed: notes/upstream-drafts/ (DUCC fp-contract, Dawn Metal math mode, XLA
  divide-by-constant, jax-js division, novamac log alpha).

## Costs

Parity VMs are tallied in PARITY.md (g4dn.xlarge T4 ~US$0.58/h; terminated when idle).
