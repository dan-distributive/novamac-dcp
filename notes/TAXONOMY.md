# novamac dependency taxonomy

Measured, not guessed: `tools/dep_trace.py` ran novamac's synthetic posterior run (the test suite's
FAST_SETTINGS, random 16x16 prior, 2 chains, 80 steps) under cProfile with every `jax.jit` wrapped to
capture its jaxpr. Raw output `notes/trace-16px.json`; primitive map `notes/coverage-16px.md`.
novamac @ 8794c49 (2026-12-03); jax 0.12.1, equinox 0.13.8, caskade 1.1.5, astrophot 0.18.0,
numpy 2.0.2, scipy 1.18.0, astropy 8.0.0, h5py 3.16.0. Baseline: 78/78 tests pass on an M-series Mac.

## The tree, by what each layer needs to run in a DCP sandbox

```
novamac (9.8k lines Python)
├── L0  Researcher's machine (never ships)
│   ├── data prep: survey cutouts, calibrations, units          (outside the package by design)
│   ├── plots.py, diagnostics.py  -> matplotlib, PIL, kiwisolver (native)
│   └── prior training (rubin_host_prior, separate repo)
│
├── L1  Setup, once per object, CPU, ~seconds          [Python + numpy/scipy/astropy + some jax]
│   ├── init_scene.py: drizzled stack of templates, border sky, aperture photometry (numpy)
│   ├── align.py: a fixed number of gradient steps per image (jax)
│   ├── psf.py: Moffat fit to PSF images via AstroPhot (jax + scipy)
│   ├── build_likelihood/prior/posterior: caskade model graph -> AstroPhot -> jax
│   └── calibrations: prior offset, Tweedie variance, inverse mass, Jacobian (jax)
│
├── L2  Orchestration, per chunk, CPU, ~3 % of time       [pure Python, ~1,000 lines in sample()]
│   ├── schedule, block releases, step-size adaptation, lagging-chain restarts (numpy)
│   ├── calls the L3 kernels; between them a few eager jnp ops
│   └── products.py: chain states and trace -> HDF5 (h5py, native)
│
└── L3  Kernels, >90 % of time                             [13 jax.jit functions]
    ├── single_chain (HMC chunk: scan over leapfrog steps)  20.5 s  16 calls
    ├── hvp_diag (block curvature, Hessian-vector diag)     20.7 s  20 calls
    ├── log_parts, linear_gibbs, renoise, score, gauss_newton, energy, ... (11 more, < 4 s each)
    └── inside them: NCSN++ U-Net (2.8M params, convs, GroupNorm, 1 attention block),
        AstroPhot Moffat PSF + FFT convolution, WCS warps, LU/triangular solves, threefry RNG
```

Times are this tiny synthetic run on CPU, compile included; at 128 px with 4,096+ anneal steps the
kernel share only grows.

## Where the time goes (sample phase, 66.6 s wall)

| package | self time |
|---|---|
| jax (dispatch, tracing, XLA execution) | 60.3 s |
| builtins + jaxlib | 2.9 s |
| caskade, novamac, numpy, h5py, astrophot (Python side) | 1.1 s |

## Native code loaded (emscripten candidates)

| package | .so files | on the hot path? | in Pyodide? |
|---|---|---|---|
| jaxlib (XLA) | 23 | yes: every kernel | no (research) |
| numpy | 12 | L1/L2 | yes |
| scipy | 86 | L1 (PSF fit) | yes |
| astropy, erfa | 13 | L1 (WCS, units) | yes |
| h5py | 25 | L2 output | yes |
| matplotlib, PIL, kiwisolver | 7 | L0 only | n/a |

## JAX primitives in L3 (81 distinct)

41 map to one jax-js primitive, 27 compose from a few, 4 are calls the translator inlines (`jit`,
`custom_jvp_call`, `custom_linear_solve`, `call_hi_primitive`), 3 are control flow it turns into JS
(`scan`, `cond`, `platform_index`), 5 are complex-number ops it lowers to (real, imag) pairs
(jax-js has no complex dtype), and 1 is missing (`erf_inv`). Full table: `coverage-16px.md`.

Hot spots by count: broadcast_in_dim 37k, mul 27k, reshape 19k, conv_general_dilated 2.5k,
scatter-add 1.6k, gather 1.5k, fft 276. Conv shapes at 16 px: 3x3 kernels on batch 16
(the U-Net) and 4x4 FIR kernels on batch 2.

## What this says about the port

1. Emscripten earns its keep in L1/L2 through Pyodide (numpy, scipy, astropy, h5py are already
   built), not in L3. XLA itself is not a realistic emscripten target.
2. L3 should not be hand-ported or emscripten'd: it is machine-translatable from the traced jaxprs,
   because the derivatives (grad, jvp, hvp) are already expanded in the trace.
3. L2 is the handwriting risk: 1,000 lines of control logic that calls L3. Either run it unchanged
   under Pyodide with a `jax` shim that hands jitted calls to jax-js, or port it.
