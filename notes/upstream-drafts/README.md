# Upstream drafts (not filed)

Draft issue texts for changes that belong outside this repo. Nothing here has been filed; each needs
Dan's go-ahead first. Evidence and repros are in ../PARITY.md.

| File | Project | Ask |
|---|---|---|
| ducc-fft-contraction.md | jax (jaxlib build) / DUCC0 | build DUCC with FMA contraction off, so FFT output does not depend on core count |
| dawn-metal-math-mode.md | Dawn (Tint MSL writer) | a toggle for `math_mode(safe)` + `fp contract(off)` |
| xla-cpu-divide-reciprocal.md | XLA | document or gate the divide-by-constant reciprocal rewrite |
| jax-js-divide.md | jax-js | correctly rounded float32 division |
| novamac-log-alpha.md | novamac | form the HMC energy difference in float64 |
