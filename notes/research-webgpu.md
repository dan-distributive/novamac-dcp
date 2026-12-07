# Research: WebGPU numerics (subagent, 2026-12-07)

- WGSL f32 accuracy (spec 15.7.4): +,-,* correctly rounded; / 2.5 ULP; exp 3+2|x| ULP; log 2^-21 abs on [0.5,2]; inverseSqrt 2 ULP; atan2 4096 ULP. Subnormals may flush; implementations may assume no inf/NaN (is_finite unreliable); reassociation and fusion allowed: Kahan/TwoSum not portable. strictMath is dev-only. No f64 on WebGPU in jax-js.
- Reduction order is device-tuned (jax-js requests adapter max limits; split-K moved a loss 5e-6 rel in our fork).
- Metropolis: log p ~3e4, f32 ULP ~0.002; naive 16k-pixel sum error ~0.2 typical, ~30 worst; tree ~0.03. Mitigate: reduce per-pixel deltas (new-old), read back partials and sum in JS f64, or run likelihood/energy/accept in wasm f64. Don't rely on Kahan in WGSL.
- scatter-add: CAS loop on atomic<u32> (routines.ts:315-331) unless uniqueIndices; scatter is routineNoJit (one unfused dispatch each); nondeterministic order. Pattern-match grad-of-gather/pad/slice/FIR scatters into pad/conv/convTranspose; set uniqueIndices when provable.
- No complex dtype; fft on {real, imag}; O(n^2) for large prime sizes.
- triangular_solve convention differs (upper, A @ X.T = B.T): remap flags. sort unstable (argsort stable). shift_right_logical on i32 needs bitcast to u32. atan2 composed via half-angle overflows x^2 above ~1e19.
- Limits: maxStorageBufferBindingSize 128 MiB default, 8 storage buffers/stage (jax-js caps fused inputs at 7), 65535 workgroups/dim. Windows TDR 2 s; jax-js has no device.lost handler. Keep dispatches < ~100 ms on iGPUs.
- Bitwise cross-vendor equality impossible; chains diverge. Validate per op/layer vs JAX f64 CPU (rtol ~1e-5), score-net ~1e-4 rel, delta log p abs << 0.1, then statistics (acceptance, R-hat, posterior moments). Test NVIDIA (Vulkan + D3D12), Metal, Intel. Metal miscompile precedent in our fork (SPEEDUPS.md:120-130). DCP result checks must be tolerance-based.
