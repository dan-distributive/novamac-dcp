"""
@file    op_sweep.py
         Op-level parity sweep, after the 3KIDNAS fdlibm sweep: the elementwise transcendentals the
         novamac kernels use, on ~1M float32 inputs each over the ranges that matter, evaluated by XLA in
         float32 (what JAX's kernels compute) and in float64 (the truth). js/op-sweep.js runs the same
         inputs through ir-run.js's own lowering rules on jax-js and reports ULPs against both.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python op_sweep.py <out dir>
"""

import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

N = 1 << 20
rng = np.random.default_rng(0)


def spread(lo_exp, hi_exp, sign=False):
    """log-uniform magnitudes 10^lo..10^hi, optionally both signs"""
    x = 10.0 ** rng.uniform(lo_exp, hi_exp, N)
    if sign:
        x *= rng.choice([-1.0, 1.0], N)
    return x.astype(np.float32)


def uniform(lo, hi):
    return rng.uniform(lo, hi, N).astype(np.float32)


def mix(*parts):
    x = np.concatenate(parts)
    return x[rng.permutation(len(x))[:N]].astype(np.float32)


# op: (inputs, float32 XLA fn, float64 fn)
OPS = {
    "exp": ([mix(uniform(-20, 20), uniform(-88, 88))], lax.exp, np.exp),
    "log": ([mix(spread(-30, 30), uniform(0.5, 2))], lax.log, np.log),
    "logistic": ([mix(uniform(-20, 20), uniform(-3, 3))], lax.logistic, lambda x: 1 / (1 + np.exp(-x))),
    "rsqrt": ([mix(spread(-30, 30), uniform(0.5, 4))], lax.rsqrt, lambda x: 1 / np.sqrt(x)),
    "sqrt": ([mix(spread(-30, 30), uniform(0.5, 4))], lax.sqrt, np.sqrt),
    "expm1": ([mix(uniform(-1, 1), spread(-8, 0, True))], lax.expm1, np.expm1),
    "sin": ([mix(uniform(-7, 7), uniform(-100, 100))], lax.sin, np.sin),
    "cos": ([mix(uniform(-7, 7), uniform(-100, 100))], lax.cos, np.cos),
    "erf_inv": ([uniform(-0.999999, 0.999999)], lax.erf_inv, None),
    "atan2": ([spread(-10, 10, True), spread(-10, 10, True)], lax.atan2, np.arctan2),
    "pow": ([mix(spread(-6, 6), uniform(0.5, 2)), uniform(-4, 4)], lax.pow, np.power),
    "tanh": ([mix(uniform(-10, 10), uniform(-1, 1))], lax.tanh, np.tanh),
}


def main(out):
    os.makedirs(out, exist_ok=True)
    arrays = {}
    for name, (ins, f32fn, f64fn) in OPS.items():
        y32 = np.asarray(jax.jit(f32fn)(*[jnp.asarray(x) for x in ins]))
        x64 = [x.astype(np.float64) for x in ins]
        if f64fn is None:
            with jax.enable_x64(True):
                y64 = np.asarray(jax.jit(f32fn)(*[jnp.asarray(x) for x in x64]), dtype=np.float64)
        else:
            with np.errstate(all="ignore"):
                y64 = f64fn(*x64)
        for i, x in enumerate(ins):
            arrays[f"{name}_in_{i}"] = x
        arrays[f"{name}_xla"] = y32
        arrays[f"{name}_f64"] = y64
    blob, man = bytearray(), []
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        while len(blob) % 16:
            blob.append(0)
        man.append({"name": k, "offset": len(blob), "shape": list(a.shape), "dtype": str(a.dtype), "nbytes": a.nbytes})
        blob += a.tobytes()
    json.dump(man, open(os.path.join(out, "arrays.json"), "w"))
    open(os.path.join(out, "arrays.bin"), "wb").write(bytes(blob))
    json.dump({"ops": list(OPS), "n": N}, open(os.path.join(out, "ops.json"), "w"))
    print(f"{len(OPS)} ops x {N} inputs -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
