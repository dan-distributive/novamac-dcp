"""x86 XLA: is a*b contracted into a*b+c when the product has other users in the same fusion?"""
import numpy as np, jax, jax.numpy as jnp
f = np.float32; d = np.float64
rng = np.random.default_rng(0); n = 1 << 16
a, b, c, e = [rng.standard_normal(n).astype(f) for _ in range(4)]
def fma(x, y, z): return (d(x) * d(y) + d(z)).astype(f)
p = a * b
tests = {
  "p+c, p*e (reused, one output)": (lambda a, b, c, e: (a * b + c) * (a * b) , None),
  "p+c, p+e (two adds)": (lambda a, b, c, e: (a * b + c) + (a * b + e), None),
}
g = np.asarray(jax.jit(lambda a, b, c, e: (lambda p: (p + c) * p)(a * b))(a, b, c, e))
print("(p+c)*p   plain", np.mean(g == (p + c) * p), "fma", np.mean(g == fma(a, b, c) * p))
g = np.asarray(jax.jit(lambda a, b, c, e: (lambda p: (p + c) - (p + e))(a * b))(a, b, c, e))
print("(p+c)-(p+e) plain", np.mean(g == (p + c) - (p + e)), "fma both", np.mean(g == fma(a, b, c) - fma(a, b, e)))
g1, g2 = jax.jit(lambda a, b, c: (a * b + c, a * b))(a, b, c); g1 = np.asarray(g1)
print("(p+c, p) outputs plain", np.mean(g1 == p + c), "fma", np.mean(g1 == fma(a, b, c)))
