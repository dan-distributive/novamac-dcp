# HMC acceptance: energy difference formed in float32 near 2.2e5

**Project:** novamac. Draft, not filed; a suggestion, not a bug report.

The HMC log acceptance ratio is the difference of two total energies of about 2.2e5, each computed in
float32, whose spacing there is 1/64 nat. Last-bit differences in the energies (different hardware, a
different FFT order, a different summation order) move log alpha by up to about 0.3 and flip accept
decisions on long runs: on a 32 px recording, one decision flipped at runner call 77 after inputs had
drifted by 16k ULP, with the JAX run accepting at +0.27 and ours rejecting at -0.05.

Suggestion: accumulate the energy (or directly the energy difference, term by term) in float64, or
subtract the large constant parts before summing. That makes the decision robust to float32 noise
without changing the model.
