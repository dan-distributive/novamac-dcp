"""
@file    fft_vectors.py
         Test vectors for js/ducc-fft-check.js: jnp.fft.rfft2 and irfft2 (XLA CPU, i.e. DUCC0) on random
         float32 batches at novamac's FFT sizes (24, 40, 136) and batch counts that exercise DUCC's SIMD
         remainder lines and its thread split (above 32768 elements). The result depends on the machine:
         CPU (arm vs x86) and core count (DUCC_THREADS in the check must match).
         Usage: python tools/fft_vectors.py <out dir>
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import json
import os
import sys

import jax.numpy as jnp
import numpy as np

CASES = [(24, 8), (24, 3), (24, 61), (40, 8), (40, 23), (136, 8), (136, 1), (136, 3)]


def main(out):
    os.makedirs(out, exist_ok=True)
    meta = []
    for n, lead in CASES:
        rng = np.random.default_rng(n * 100 + lead)
        x = rng.standard_normal((lead, n, n)).astype(np.float32)
        f = np.asarray(jnp.fft.rfft2(jnp.asarray(x)))
        z = (f * np.float32(0.7) + rng.standard_normal(f.shape).astype(np.float32)).astype(np.complex64)
        i = np.asarray(jnp.fft.irfft2(jnp.asarray(z), s=(n, n)))
        base = f"v_{n}_{lead}"
        for name, a in (("X", x), ("Fr", f.real), ("Fi", f.imag), ("Zr", z.real), ("Zi", z.imag), ("I", i)):
            np.ascontiguousarray(a, np.float32).tofile(os.path.join(out, f"{base}_{name}.bin"))
        meta.append({"N": n, "L": lead, "base": base})
    json.dump({"cpu_count": os.cpu_count(), "cases": meta}, open(os.path.join(out, "vec.json"), "w"))
    print(f"{out}: {len(meta)} cases, cpu_count {os.cpu_count()}")


if __name__ == "__main__":
    main(sys.argv[1])
