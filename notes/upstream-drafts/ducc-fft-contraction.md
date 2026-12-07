# jax CPU FFT results depend on the machine's core count (DUCC scalar path is FMA-contracted)

**Project:** jax (jaxlib build of DUCC0) or DUCC0 itself. Draft, not filed.

`jnp.fft.rfft2` / `irfft2` on CPU give bit-different float32 results for the same input depending on the
number of CPU cores and the SIMD width, once the array has 32768 elements or more.

DUCC processes transform lines in SIMD groups (4 on NEON, presumably 8 on AVX). Lines left over at the
end of a thread's share go through the scalar code path. Clang's default `-ffp-contract=on` contracts
scalar expressions such as `a*b + c` (MULPM, `special_mul`, the radix-3/5/generic passes) into FMAs; the
SIMD path uses operator overloads and is not contracted. So which lines get FMAs depends on
`(lines per thread) % vlen`, and lines per thread depends on the core count.

Evidence (jax 0.12.1, Apple M-series, 8 cores): a float32 transliteration of DUCC (aa46a4c2) with
"vector lines plain, remainder lines contracted, 8 thread shares above 32768 elements" matches XLA bit for
bit on every tested case (24, 40, 136 points; batches 1 to 61). With the share count set to 4 instead of 8,
the same emulation differs from XLA on 0.7% (rfft2) and 7.6% (irfft2) of the 136x136x8 outputs; with
vlen 8 instead of 4, on up to 31%.

Ask: compile DUCC with `-ffp-contract=off` (or `#pragma clang fp contract(off)` in fft1d_impl.h), or
contract both paths the same way. Then FFT output is a function of the input only.
