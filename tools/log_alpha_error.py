"""
@file    log_alpha_error.py
         |log alpha (float32 run) - log alpha (float64 reference of the same call)| over every chunk-runner and
         renoise call of a recording made with REPLAY_REF64=1 (tools/replay.py): how far the Metropolis test's
         input is from its exact value. Usage: python log_alpha_error.py <recording dir> [...]
@author  Dan Desjardins, with Claude
@date    2026-12-08
"""
import json
import sys

import numpy as np


def load(d):
    man = json.load(open(f"{d}/arrays.json"))
    blob = open(f"{d}/arrays.bin", "rb").read()
    return {m["name"]: np.frombuffer(blob, m["dtype"], int(np.prod(m["shape"])) if m["shape"] else 1, m["offset"]).reshape(m["shape"])
            for m in man}


for d in sys.argv[1:]:
    A = load(d)
    calls = json.load(open(f"{d}/replay.json"))["calls"]
    rows = {"scene": [], "nuisance": [], "renoise": []}
    for c in calls:
        k, n = c["kernel"], c["seq"]
        picks = [("scene", 5), ("nuisance", 6)] if "chunk_runner" in k else [("renoise", 2)] if "renoise" in k else []
        for name, i in picks:
            o, r = A.get(f"c{n}_out_{i}"), A.get(f"c{n}_ref_{i}")
            if o is None or r is None:
                continue
            o, r = o.astype(np.float64).ravel(), r.astype(np.float64).ravel()
            ok = np.isfinite(o) & np.isfinite(r)
            rows[name].extend(np.abs(o[ok] - r[ok]).tolist())
    print(d)
    for name, e in rows.items():
        if e:
            e = np.array(e)
            print(f"  {name:9s} {len(e):5d} values  |err| median {np.median(e):.2e}  p99 {np.quantile(e, 0.99):.2e}  max {e.max():.2e} nat")
