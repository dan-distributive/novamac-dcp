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
