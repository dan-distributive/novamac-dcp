"""Cephes exp, plain vs x86-contracted (FMA), against jnp.exp on this CPU. Run on the x86 reference host."""
import numpy as np, jax, jax.numpy as jnp
f = np.float32; d = np.float64
def fma(a, b, c): return (d(a) * d(b) + d(c)).astype(f)
P = [1.9875691500E-4, 1.3981999507E-3, 8.3334519073E-3, 4.1665795894E-2, 1.6666665459E-1, 5.0000001201E-1]
def cexp(x, mode):
    x = x.astype(f); xc = np.clip(x, f(-103.5), f(88.75))
    k = np.round(xc * f(1.44269504088896341)).astype(f)
    C1, C2 = f(0.693359375), f(-2.12194440e-4)
    if mode == "plain": z = (xc - k * C1) - k * C2
    else: z = fma(-k, C2, fma(-k, C1, xc))
    zz = z * z; acc = np.full_like(z, f(P[0]))
    for c in P[1:]: acc = (acc * z + f(c)) if mode == "plain" else fma(acc, z, f(c))
    p = ((acc * zz + z) + f(1)) if mode == "plain" else (fma(acc, zz, z) + f(1))
    return (p * (f(2) ** k.astype(np.int32).astype(f))).astype(f)
rng = np.random.default_rng(0)
x = np.concatenate([np.load("/tmp/eq201.npz")["e201_in_0"].reshape(-1), (rng.random(20000) * 40 - 20).astype(f)])
want = np.asarray(jax.jit(jnp.exp)(x))
for m in ["plain", "fma"]: print(m, np.mean(cexp(x, m) == want))
