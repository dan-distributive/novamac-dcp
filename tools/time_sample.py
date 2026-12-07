"""
@file    time_sample.py
         Times novamac's own run (fixtures, construct, sample) with no recording hooks, on whatever device JAX
         picks (CPU, or CUDA in a jax[cuda12] venv): the baseline the jax-js timings are compared with.
         Usage: NOVAMAC_SIZE=128 NOVAMAC_PROD_NET=1 NOVAMAC_PROFILE=fast python time_sample.py
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""
import time

import jax

import workload_novamac as w

print("jax", jax.__version__, "devices", jax.devices(), flush=True)
total = time.perf_counter()
for name, fn in w.phases():
    t = time.perf_counter()
    fn()
    jax.effects_barrier()
    print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
print(f"total: {time.perf_counter() - total:.1f} s", flush=True)
