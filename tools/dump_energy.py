"""
@file    dump_energy.py
         Dumps the host prior's energy, and its value-and-gradient in x (what HMC calls), as
         translator IR, with reference inputs and outputs from JAX for the parity check.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python dump_energy.py <outdir> [--size 16] [--prod] [--batch 2] [--seed 0]
"""

import argparse
import json
import os
import sys
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CASKADE_BACKEND", "jax")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import novamac  # noqa: E402,F401
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from novamac.host_prior._prior import load_prior  # noqa: E402
from novamac.testing import make_random_prior  # noqa: E402

from ir_dump import dump  # noqa: E402
import workload_novamac  # noqa: E402


def write_ref(path, arrays):
    blob, man = bytearray(), []
    for name, a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float32 if np.asarray(a).dtype.kind == "f" else None))
        man.append({"name": name, "offset": len(blob), "shape": list(a.shape), "dtype": str(a.dtype)})
        blob += a.tobytes()
    open(path + ".json", "w").write(json.dumps(man))
    open(path + ".bin", "wb").write(bytes(blob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--prod", action="store_true")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    pdir = os.path.join(tempfile.mkdtemp(), "prior")
    (workload_novamac.make_prod_prior if a.prod else make_random_prior)(pdir, a.size)
    prior = load_prior(pdir)
    params, static = eqx.partition(prior.model, eqx.is_array)
    leaves, ptree = jax.tree_util.tree_flatten(params)

    def energy(leaves, x, sigma, off):
        model = eqx.combine(jax.tree_util.tree_unflatten(ptree, leaves), static)
        return jax.vmap(lambda xi, si: model(xi, si, off))(x, sigma)

    def energy_and_grad(leaves, x, sigma, off):
        e, g = jax.value_and_grad(lambda xx: energy(leaves, xx, sigma, off).sum())(x)
        return e, g

    rng = np.random.default_rng(a.seed)
    x = (rng.standard_normal((a.batch, 1, a.size, a.size)) * 0.5).astype(np.float32)
    sigma = np.linspace(0.05, 1.0, a.batch).astype(np.float32)
    off = np.float32(0.0)
    n_w = len(leaves)
    for name, fn in (("energy", energy), ("energy_grad", energy_and_grad)):
        stats = dump(lambda *args, fn=fn: fn(list(args[:n_w]), *args[n_w:]), (*leaves, x, sigma, off),
                     os.path.join(a.outdir, name), n_weights=n_w, name=name)
        out = fn(leaves, jnp.asarray(x), jnp.asarray(sigma), off)
        out = out if isinstance(out, tuple) else (out,)
        # f64 reference too: the tolerance tiers compare against it
        with jax.enable_x64(True):
            leaves64 = [jnp.asarray(np.asarray(l), dtype=jnp.float64) if np.asarray(l).dtype.kind == "f" else l for l in leaves]
            out64 = fn(leaves64, jnp.asarray(x, jnp.float64), jnp.asarray(sigma, jnp.float64), np.float64(0))
            out64 = out64 if isinstance(out64, tuple) else (out64,)
            out64 = [np.asarray(o, dtype=np.float64) for o in out64]
        write_ref(os.path.join(a.outdir, name + ".ref"),
                  [("x", x), ("sigma", sigma), ("off", np.asarray(off))]
                  + [(f"out{i}", np.asarray(o)) for i, o in enumerate(out)])
        np.save(os.path.join(a.outdir, name + ".ref64.npy"), np.concatenate([o.ravel() for o in out64]))
        n_params = sum(int(np.asarray(l).size) for l in leaves)
        print(f"{name}: {stats['eqns']} eqns, {len(stats['prims'])} prims, weights {n_params / 1e6:.2f} M, "
              f"blob {stats['blob_bytes'] / 1e6:.1f} MB; prims {sorted(stats['prims'])}")


if __name__ == "__main__":
    pass
    main()
