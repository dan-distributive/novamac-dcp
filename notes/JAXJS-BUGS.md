# jax-js bugs found while porting novamac

jax-js 0.1.28 frontend (our jax-js-dcp fork, and the stock bundle with only the core-exports patch, behave
the same on cpu, wasm and webgpu). Each bug has a standalone repro in `js/` (no novamac code) and a
workaround in `js/ir-run.js`. Draft upstream reports: ask Dan before filing (upstream is public).

## Bug 1: eager scatter reads an offset-0 slice view from the wrong offset

`core.scatter(updates, ...)` in eager mode, when `updates` is `shrink(x, [[0,1],...])` of a larger
array (or `core.split(x)[0]`), reads another part of `x` (slice 2 of 3 in the repro). Slices at a
non-zero offset are read correctly. Jit is correct.

- Repro: `js/repro-scatter.js` (`shrink[0]` and `split[0]` WRONG in eager, every other variant ok).
- Workaround: `fresh()` in ir-run.js feeds scatter `add(u, 0)`, an elementwise result, never a view.
  Fused away under jit.
- Effect in novamac: `make_log_parts_lambda` eager went from 0.108 relative error to 1e-6.

## Bug 2: under jit, padding a broadcast constant drops the pad mask

In a jitted function, `core.pad(c, [[lo, hi]])` where `c` is a broadcast of a scalar constant
(`np.broadcastTo(reshape(np.array(16.25), [1]), [1])`) yields the constant everywhere, padding
included, in some programs. `np.concatenate` pads internally, so concatenating a constant with a
runtime value adds the constant to every element of the runtime part.

- Repro: `js/repro-lpl.js` (15 calls: eager 0 wrong, jit 8976 of 9248 wrong; the jit output equals
  `in0 + 16.25` in every row except the constant's own). Small hand-written cases do not reproduce
  it, so some other part of the program also matters (the trailing broadcast against a [8,1,1] input).
- Also behind `js/repro-auto.js` (47 calls): a gather window whose start vector is
  `concatenate([4, runtime])` uses `4 + runtime` as the column start.
- Not a workaround: `add(c, 0)` before the pad (constant-folded, still wrong).
- Workaround: `padZero()` in ir-run.js pads, then applies an explicit iota range mask with `where`.
  Used by the pad, concatenate and strided-slice rules.
- Effect in novamac: `build_jj`, `build_geometry`, `make_log_parts_lambda` under jit went from
  relative error ~1 to 1e-6 or better.

## Bug 3: WGSL codegen prints large float constants as integer literals

`constToWgsl` emits `"f32(" + value.toString() + ")"`. JS prints integer-valued floats below 1e21 without a
decimal point, so 2^63 (which jax emits for float-to-int range checks) becomes `f32(9223372036854776000)`,
an abstract-int that does not fit i64. The shader fails to compile and the kernel's outputs come back NaN;
there is no exception at the call site. Same for f16.

- Seen in: every novamac chunk runner on WebGPU (wasm and cpu unaffected).
- Fix (not a workaround): patch `wgsl-float-literal` in ~/DCP/dcp-packages/jax-js-dcp/patches.js appends
  ".0" when the printed number has no '.', 'e' or 'E'. The novamac bundle (js/jax-js-dcp.js) is built
  with it; the shared jax-js-dcp bundle and the published DCP package are not rebuilt yet.

## How these were found

`jit-bisect.js` finds the first top-level equation whose jitted value differs from the JAX trace;
`reduce.js` delta-debugs to the smallest set of equations that still fails; `record.js` replays that
through a proxy of jax-js and writes a standalone script. Locating the jit output's values in the input
(`repro-hyp.js`) showed the index was `const + runtime`, which pointed at the pad.

## Bug 4: WebGPU codegen emits variable-amount shifts with an i32 shift count

`np.bitwiseRightShift(x, s)` / `np.bitwiseLeftShift(x, s)` with `x` and `s` int32 arrays generates
`in0[gidx] >> in1[gidx]` in WGSL, which Tint rejects ("no matching overload for operator >> (i32, i32)":
the shift count must be u32), so the pipeline is invalid and the outputs are garbage. Constant shifts
are fine (literal). Workaround in js/accurate-math.js: integer floor division by 2^s built exactly from
a float power of two. Repro: any jitted or eager `bitwiseRightShift` of two int32 arrays on webgpu.
Upstream report needs Dan's OK.

## Bug 5: DCP fast-hash patch hashes large integer-valued floats like 0 (DCP patch, not upstream)

`FpHash.update` in the DCP bundle hashes a number as an integer when `Number.isInteger(x)`, keeping only
its low 64 bits (`x >>> 0`, `floor(x / 2^32) | 0`). Every float that is an integer multiple of 2^64,
including 1e38, 3e38 and FLT_MAX (3.4028235e38), therefore hashes exactly like 0 (-FLT_MAX too). The global simplify cache (`dcpSimplifyCache`), the wasm program cache and the
WebGPU shader cache are keyed on that hash alone, so once a kernel containing the constant 0 has been
built, a constant FLT_MAX in the same position comes back as 0, eager or jitted, wasm or WebGPU.

- Repro: eager wasm, `np.broadcastTo(0, [16,16])`, then `np.broadcastTo(3.4028234663852886e+38, [16,16])`
  returns zeros; so do `np.array([3.4e38])` and `jit(() => broadcastTo(3.4e38))`. In a fresh process,
  or after `broadcastTo(1, ...)` instead of 0, the values are right. 2^32 and 1e10 are fine (they hash
  differently from 0); 1e38 is not.
- Seen in: js/eqn-attr.js on make_log_parts_lambda, equation 905 (`broadcast_in_dim` of FLT_MAX), wrong
  only when equation 902 (`broadcast_in_dim` of 0) ran first in the same process.
- Cause: upstream jax-js PR #263 (Dan's) uses `Number.isSafeInteger`; the DCP `fast-hash` patch in
  ~/DCP/dcp-packages/jax-js-dcp/patches.js:507 kept `Number.isInteger`. Published DCP jax-js packages
  0.1.30 to 0.1.34 all carry it.
- Fix: `Number.isSafeInteger(x)` (one word), in patches.js; DCP package jax-js@0.1.35 published
  2026-12-07 with it, and js/jax-js-dcp.js rebuilt. Repro correct on wasm and WebGPU.

## Bug 6: jit stack overflow on a long pending-kernel list (DCP patch, not upstream)

- Symptom: `RangeError: Maximum call stack size exceeded` in `jit` (jax-js-dcp.js `pending.splice(0, 0,
  ...prevPending)`) on wasm, once a segment queues enough eager kernels before its jitted call.
- Seen in: `XLA_CPU=x86 ACCURATE_MATH=1 node js/live.js kernels/pack-16 wasm --segment` after step 16, and
  every seeds.sh wasm run at 32 px on the T4: the x86 FFT port emits ~4 eager ops per FMA (float64).
- Cause: spreading an array as call arguments is bounded by the stack; the DCP `jit` patch
  (~/DCP/dcp-packages/jax-js-dcp/patches.js) keeps upstream's spread (upstream src/frontend/array.ts:1208 has
  the same line).
- Fix: a push loop, in patches.js (committed in dcp-packages, not published) and js/jax-js-dcp.js.
  16 px x86-mode wasm then completes with Python's log densities. Published jax-js 0.1.38 still has it.

## Bug 7: float32 scatter-add on WebGPU is not deterministic (upstream)

- Symptom: the same sampler run gives different chains run to run on WebGPU (novamac 128 px, also 32 px);
  in a live run the same kernel call on identical inputs gives different outputs.
- Bisection (notes/PARITY.md): first divergent call, then every dispatch's output with fresh buffers:
  dispatch #6943 of 14992, the Scatter routine, varies first (6 distinct of 6).
- Cause: upstream `createScatter` adds float updates with `atomic_add_f32`, a compare-and-swap loop, so the
  order of the float additions depends on thread scheduling.
- Minimal repro: tools/repro/scatter-determinism.js (core.scatter, 295936 updates -> 2x128x128, 10 runs):
  jax-js 0.1.39 gives 10 distinct results of 10 on Metal and on the T4 (81-91% identical to wasm).
- Fix: DCP patch `scatter-det` (dcp-packages jax-js-dcp/scatter-det.inc.js): integer count, prefix sum,
  placement, then per output a sort by update index and a sum from 0 in that order. 1 distinct of 10 and
  100% identical to wasm's sequential result, on both. jit 2.7 -> 4.1 ms (Metal), 10.1 -> 8.8 ms (T4).
  Old path: `globalThis.__jaxScatterAtomic = true`. Upstream candidate (not filed).
