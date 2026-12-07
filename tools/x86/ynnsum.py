"""Emulation of YNNPACK sum_k1_fp32_avx512 (jaxlib 0.12.1), checked against jnp.sum on this CPU."""
import numpy as np, sys
f = np.float32

def ynn_sum(x):
    x = np.asarray(x, f); n = len(x); L = 16
    s = np.zeros(L, f); c = np.zeros(L, f); blk = np.zeros(L, f); cnt = 0; p = 0
    def comp():
        nonlocal s, c, blk
        y = blk - c; t = s + y; c2 = (t - s) - y
        c = np.where(np.isfinite(c2), c2, f(0)).astype(f); s = t; blk = np.zeros(L, f)
    def vec(i): return x[i:i + L]
    while n - p >= 256:
        g = []
        for j in range(4):
            a = f(0) + vec(p + 64 * j)
            for q in range(1, 4): a = a + vec(p + 64 * j + 16 * q)
            g.append(a)
        blk = blk + (((g[0] + g[1]) + g[2]) + g[3]); p += 256; cnt += 64
        if cnt % 256 == 0: comp()
    while n - p >= 64:
        a = f(0) + vec(p)
        for q in range(1, 4): a = a + vec(p + 16 * q)
        blk = blk + a; p += 64; cnt += 16
        if cnt % 256 == 0: comp()
    r = n - p
    if r:
        t = np.zeros(64, f); t[:r] = x[p:]
        a = t[0:16] + f(0)
        for q in range(1, 4): a = a + t[16 * q:16 * q + 16]
        blk = blk + a
    y = blk - c; v = (s + y) + f(0)
    v = v[:8] + v[8:]; v = v[:4] + v[4:]; v = v[:2] + v[2:]; return f(v[0] + v[1])

if __name__ == "__main__":
    import jax, jax.numpy as jnp
    rng = np.random.default_rng(0); ok = tot = 0; bad = []
    jsum = jax.jit(lambda a: jnp.sum(a))
    z = np.load("/tmp/eq1084.npz"); print("eq1084", ynn_sum(z["e1084_in_0"]) == z["e1084_out_0"][0])
    for n in [8192] * 20 + list(rng.integers(1, 5000, 60)):
        x = (rng.standard_normal(n) * rng.choice([1, 1e3]) + rng.choice([0, 50])).astype(f)
        a, b = ynn_sum(x), np.float32(jsum(x)); tot += 1; ok += a == b
        if a != b: bad.append(int(n))
    print(f"{ok}/{tot} exact; mismatched n: {bad[:20]}")
