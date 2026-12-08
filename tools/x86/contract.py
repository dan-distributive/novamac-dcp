"""Does x86 XLA contract a*b+c / a*b-c / c-a*b inside a fused loop? Compare jit against plain and FMA in numpy."""
import numpy as np, jax, jax.numpy as jnp
f = np.float32; d = np.float64
rng = np.random.default_rng(0); n = 1 << 16
a, b, c = [rng.standard_normal(n).astype(f) for _ in range(3)]
def fma(x, y, z): return (d(x) * d(y) + d(z)).astype(f)
cases = {
  "a*b+c": (lambda a, b, c: a * b + c, a * b + c, fma(a, b, c)),
  "c+a*b": (lambda a, b, c: c + a * b, c + a * b, fma(a, b, c)),
  "a*b-c": (lambda a, b, c: a * b - c, a * b - c, fma(a, b, -c)),
  "c-a*b": (lambda a, b, c: c - a * b, c - a * b, fma(-a, b, c)),
  "a*b+c*a": (lambda a, b, c: a * b + c * a, a * b + c * a, fma(a, b, c * a)),
}
for k, (fn, plain, fused) in cases.items():
    g = np.asarray(jax.jit(fn)(a, b, c))
    print(f"{k:8s} plain {np.mean(g == plain)*100:6.2f}%  fma {np.mean(g == fused)*100:6.2f}%")
