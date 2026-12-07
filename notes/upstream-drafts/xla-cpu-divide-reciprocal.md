# XLA CPU rewrites x / c as x * (1/c) without fast-math

**Project:** XLA (AlgebraicSimplifier / CPU pipeline). Draft, not filed. Lower priority: a documentation
request more than a bug.

With default flags (no fast-math), jax 0.12.1 on CPU compiles a float32 division by a compile-time constant
(a literal, a folded constant, or an embedded constant up to `jax_embedded_constants_max_bytes`, 1024 bytes)
as a multiplication by `float32(1/c)`, which is not correctly rounded. Larger constants are passed as
arguments and divide exactly. Also: `(A/B)/C -> A/(B*C)`, `A/(B/C) -> (A*C)/B`, `A/pow(B,C) -> A*pow(B,-C)`,
`A/sqrt(B) -> A*rsqrt(B)`. Measured on the optimized HLO dump and against per-op references (100% of cases).

So the same jaxpr divides exactly or not depending on whether an operand was constant-folded, and on the
size of an embedded constant. Ask: document the rewrite, or put it behind a flag.
