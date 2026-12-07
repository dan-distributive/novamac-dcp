"""Candidate tap orders for XLA CPU's 3x3 stride-2 conv, against lax.conv on this CPU; also checks whether
one patch alone gives the same value as inside an image. Needs /tmp/eq*.npz from eqprobe-style dumps."""
import numpy as np, jax, itertools
from jax import lax
f = np.float32
def fma(a, b, c): return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(f)
conv = jax.jit(lambda a, k: lax.conv_general_dilated(a, k, (2, 2), "VALID", precision=lax.Precision.HIGHEST))
rng = np.random.default_rng(0)
def taps(a, H, s=2):
    N, _, Hi, Wi = a.shape; Ho = (Hi - 3) // s + 1
    return [a[:, 0, kh:kh + s * (Ho - 1) + 1:s, kw:kw + s * (Ho - 1) + 1:s] for kh in range(3) for kw in range(3)]
def models(T, w):
    P = [T[k] * w[k] for k in range(9)]
    out = {}
    acc = P[0]
    for k in range(1, 9): acc = fma(T[k], w[k], acc)
    out["seq fma"] = acc
    acc = P[0]
    for k in range(1, 9): acc = acc + P[k]
    out["seq plain"] = acc
    C = P[0]; D = P[1]
    for k in range(2, 8): (C := fma(T[k], w[k], C)) if k % 2 == 0 else None; D = fma(T[k], w[k], D) if k % 2 else D
    out["even/odd fma, +8 fma"] = fma(T[8], w[8], C + D)
    out["even/odd fma, +8 add"] = (C + D) + P[8]
    l = P[:8]; l = [l[i] + l[i + 4] for i in range(4)]; l = [l[i] + l[i + 2] for i in range(2)]; t = l[0] + l[1]
    out["8-tree, +8 fma"] = fma(T[8], w[8], t); out["8-tree, +8 add"] = t + P[8]
    l = [P[0], P[1], P[2], P[3]]
    for k in range(4, 8): l[k % 4] = fma(T[k], w[k], l[k % 4])
    t = (l[0] + l[1]) + (l[2] + l[3]); out["4 lanes pair, +8 fma"] = fma(T[8], w[8], t)
    t = (l[0] + l[2]) + (l[1] + l[3]); out["4 lanes stride, +8 fma"] = fma(T[8], w[8], t)
    # reversed sequential (Eigen packs k descending?) and column-major taps
    acc = P[8]
    for k in range(7, -1, -1): acc = fma(T[k], w[k], acc)
    out["rev seq fma"] = acc
    cm = [0, 3, 6, 1, 4, 7, 2, 5, 8]; acc = P[cm[0]]
    for k in cm[1:]: acc = fma(T[k], w[k], acc)
    out["colmajor seq fma"] = acc
    return out
score = {}
for t in range(6):
    a = rng.standard_normal((8, 1, 66, 66)).astype(f); k = rng.standard_normal((1, 1, 3, 3)).astype(f)
    want = np.asarray(conv(a, k))[:, 0]
    for name, got in models(taps(a, 66), k.reshape(9)).items():
        score.setdefault(name, []).append(np.mean(got == want))
for n, v in sorted(score.items(), key=lambda x: -np.mean(x[1])): print(f"{np.mean(v)*100:6.2f}%  {n}")
# position dependence: one patch alone vs inside an image
a = rng.standard_normal((1, 1, 66, 66)).astype(f); k = rng.standard_normal((1, 1, 3, 3)).astype(f)
big = np.asarray(conv(a, k))[0, 0]; diff = 0
for i in range(0, 32, 5):
    for j in range(0, 32, 7):
        one = np.asarray(conv(a[:, :, 2*i:2*i+3, 2*j:2*j+3], k))[0, 0, 0, 0]; diff += one != big[i, j]
print("single-patch vs in-image differences:", diff)
print("--- by flattened output index mod 16 / last block")
a = rng.standard_normal((8, 1, 66, 66)).astype(f); k = rng.standard_normal((1, 1, 3, 3)).astype(f)
want = np.asarray(conv(a, k))[:, 0].reshape(-1)
M = {n: (g.reshape(-1) == want) for n, g in models(taps(a, 66), k.reshape(9)).items()}
idx = np.arange(want.size)
for n in ["seq fma", "seq plain", "8-tree, +8 add", "4 lanes pair, +8 fma", "even/odd fma, +8 add"]:
    print(f"{n:24s}", " ".join(f"{M[n][idx % 16 == r].mean()*100:3.0f}" for r in range(16)))
anym = np.any(np.stack(list(M.values())), 0); print("any model", anym.mean())
print("first 64 any-match:", "".join("1" if v else "." for v in anym[:64]))
