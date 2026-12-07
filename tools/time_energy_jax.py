"""Times the energy+grad kernel in JAX (CPU) for comparison with jax-js. Usage: python time_energy_jax.py --size 128 --prod"""
import os, sys, time, tempfile, argparse
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("CASKADE_BACKEND", "jax")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import novamac  # noqa
import equinox as eqx, jax, jax.numpy as jnp, numpy as np
from novamac.host_prior._prior import load_prior
from novamac.testing import make_random_prior
import workload_novamac
ap = argparse.ArgumentParser(); ap.add_argument("--size", type=int, default=128); ap.add_argument("--prod", action="store_true"); ap.add_argument("--batch", type=int, default=2)
a = ap.parse_args()
d = os.path.join(tempfile.mkdtemp(), "p"); (workload_novamac.make_prod_prior if a.prod else make_random_prior)(d, a.size)
m = load_prior(d).model
f = jax.jit(lambda m, x, s: jax.value_and_grad(lambda xx: jax.vmap(lambda xi, si: m(xi, si, 0.0))(xx, s).sum())(x))
x = jnp.asarray(np.random.default_rng(0).standard_normal((a.batch, 1, a.size, a.size)) * 0.5, jnp.float32); s = jnp.linspace(0.05, 1, a.batch)
t = time.perf_counter(); jax.block_until_ready(f(m, x, s)); print("first (compile)", round((time.perf_counter() - t) * 1e3), "ms")
ts = []
for _ in range(5):
    t = time.perf_counter(); jax.block_until_ready(f(m, x, s)); ts.append((time.perf_counter() - t) * 1e3)
print("steady ms", [round(v) for v in ts])
