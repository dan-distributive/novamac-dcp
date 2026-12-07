# Research: JAX export routes (subagent, 2026-12-07; "tested" = probe in the 0.12.1 venv)

- jaxpr is internal/unversioned; jax.extend.core.{ClosedJaxpr,Jaxpr,JaxprEqn} exist in 0.12.1 (tested). random.split now emits `unstack`. Pin jax, consume only our own JSON IR. https://docs.jax.dev/en/latest/jax.extend.html
- jax.export = versioned StableHLO (6 months forward compat). serialize() needs `flatbuffers`; mlir_module() does not (tested). https://docs.jax.dev/en/latest/export/export.html
- CPU lowering turns lu/cholesky/triangular_solve into LAPACK FFI custom_calls (lapack_sgetrf_ffi etc.; linalg.py:944,1778,2904). fft stays stablehlo.fft (tested).
- export(jit(f), platforms=['webgpu']) (unknown platform) works: generic lowerings, zero custom_calls, lu expanded to an HLO while loop (tested). platform_dependent without default= fails there (conditionals.py:1283-1366).
- platform_index: int32 index into a switch; fold to the default/cpu branch.
- call_hi_primitive = "hijax" (hijax.py:145-427): backs custom_jvp/vjp traced, Scan3, CustomRoot, remat. jax._src.interpreters.partial_eval.lower_jaxpr2 (partial_eval.py:2367-2442) lowers it all to ordinary primitives: run it first.
- Inline: custom_jvp_call -> call_jaxpr; custom_vjp_call -> call_jaxpr; custom_linear_solve -> solve jaxpr on b; pjit -> params['jaxpr'] (pe.inline_jaxpr_into_trace). ~100-line re-binding interpreter under make_jaxpr.
- Threefry: jax_threefry_partitionable default True since 0.5.0 (config.py:1467); split = threefry2x32(key, iota_2x32). jax-js claims bitwise-identical threefry; its split matches the partitionable scheme below 2^32 elements (random.ts:79). Typed keys add random_wrap/unwrap/seed: identity/reshape. Don't use jax-js samplers (Box-Muller vs JAX erf_inv): translate the jaxpr's own erf_inv (emit XLA's f32 polynomial).
- jax-js: no scan/while/cond, no complex, no custom_vjp.
- jax2onnx 0.11: scan/cond/custom_jvp ok; random needs opset 26; linalg/fft unknown; ORT-web WebGPU Scan/Loop/DFT unverified. jax2tf->TF.js: dead.
- IREE WebGPU HAL re-added 2026-05-18 (iree-org/iree d9a3dd15), active through 2026-11-10; WGSL target; complex fft in e2e tests. Needs IREE runtime in wasm (emscripten) in the sandbox; use the unknown-platform export to avoid LAPACK calls. Worth a 1-day trial: would remove the translator.
- Equinox tree_serialise_leaves = sequential np.save records in tree-flatten order, no structure stored: dump a leaf manifest (path, shape, dtype) from Python, read .npy in JS.
