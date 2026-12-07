"""
@file    pack.py
         Packs a recorded run for a DCP worker: the kernels the chunk loop calls (from binding.json) with
         their constants deduplicated into one shared weights blob, plus the loop-start state.
         Kernels dumped separately repeat the same constants (the U-Net's weights in every kernel and
         in every nested scan body): 17x at 16 px. In the pack every kernel's consts point into
         weights.bin, and ir-run.js loads each offset once.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python pack.py <replay dir> <out dir>
Writes: kernels.json (binding + IR per kernel), weights.bin, state.json + state.bin (replay-data format).
"""

import hashlib
import json
import os
import re
import sys


def _bodies(body):
    yield body
    for e in body["eqns"]:
        for v in e["params"].values():
            for s in v if isinstance(v, list) else [v]:
                if isinstance(s, dict) and "__jaxpr__" in s:
                    yield from _bodies(s["__jaxpr__"])


def main(src, out):
    os.makedirs(out, exist_ok=True)
    binding = json.load(open(os.path.join(src, "binding.json")))
    weights, index = bytearray(), {}
    kernels, n_in, bytes_in = {}, 0, 0
    for name in sorted({b["kernel"] for b in binding.values()}):
        ir = json.load(open(os.path.join(src, "kernels", name + ".json")))
        blob = open(os.path.join(src, "kernels", name + ".bin"), "rb").read()
        for body in _bodies(ir):
            for c in body["consts"]:
                data = blob[c["offset"]:c["offset"] + c["nbytes"]]
                h = hashlib.sha256(data + c["dtype"].encode()).hexdigest()
                if h not in index:
                    while len(weights) % 16:
                        weights.append(0)
                    index[h] = len(weights)
                    weights += data
                c["offset"] = index[h]
                n_in += 1
                bytes_in += c["nbytes"]
        if ir.get("weights"):
            raise ValueError(f"{name}: runtime weights inputs are not packed yet")
        kernels[name] = ir
    # identical kernels (one jitted function called per block, e.g. the hvp probes) are kept once
    canon, by_hash = {}, {}
    for name in sorted(kernels):
        body = {k: v for k, v in kernels[name].items() if k != "name"}
        h = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        canon[name] = by_hash.setdefault(h, name)
    for b in binding.values():
        b["kernel"] = canon[b["kernel"]]
    dropped = sorted(n for n in kernels if canon[n] != n)
    kernels = {n: ir for n, ir in kernels.items() if canon[n] == n}
    if dropped:
        print(f"identical kernels merged: {', '.join(dropped)}")
    with open(os.path.join(out, "kernels.json"), "w") as fh:
        json.dump({"format": "novamac-dcp-pack/1", "binding": binding, "kernels": kernels}, fh, separators=(",", ":"))
    with open(os.path.join(out, "weights.bin"), "wb") as fh:
        fh.write(bytes(weights))

    # loop-start state: the replay record minus the per-call arrays
    rec = json.load(open(os.path.join(src, "replay.json")))
    man = json.load(open(os.path.join(src, "arrays.json")))
    arrays = open(os.path.join(src, "arrays.bin"), "rb").read()
    keep, blob = [], bytearray()
    for m in man:
        if re.fullmatch(r"c\d+_(in|out)_\d+", m["name"]):
            continue
        while len(blob) % 16:
            blob.append(0)
        keep.append({**m, "offset": len(blob)})
        blob += arrays[m["offset"]:m["offset"] + m["nbytes"]]
    with open(os.path.join(out, "state.json"), "w") as fh:
        json.dump({"loop_start": rec["loop_start"], "arrays": keep}, fh, separators=(",", ":"))
    with open(os.path.join(out, "state.bin"), "wb") as fh:
        fh.write(bytes(blob))
    print(f"{len(kernels)} kernels, {n_in} consts ({bytes_in / 1e6:.1f} MB) -> {len(index)} unique ({len(weights) / 1e6:.1f} MB); "
          f"kernels.json {os.path.getsize(os.path.join(out, 'kernels.json')) / 1e6:.1f} MB, state {len(blob) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
