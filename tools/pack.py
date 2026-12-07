"""
@file    pack.py
         Packs recorded runs for DCP workers: the kernels the chunk loop calls (from binding.json), one set
         for the whole job, and a small bundle per object.
           - Kernels dumped separately repeat the same constants (the U-Net's weights in every kernel and
             every nested scan body, 17x at 16 px): every constant shared by all objects goes once into
             weights.bin.
           - The objects' data (images, weights, PSFs) are baked into the kernels as constants. The kernel
             structure is identical across objects; only those constants differ. They go into each
             object's object.bin, at the same offsets for every object; the IR marks them "obj": true.
           - Identical kernels (one jitted function called per block, e.g. the hvp probes) are kept once.
         With one run every constant counts as shared, so pack several objects to find the data constants.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python pack.py <out dir> <replay dir> [<replay dir> ...]
Writes: kernels.json (binding + IR per kernel), weights.bin, objects/<n>/{state.json, state.bin, object.bin}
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


def _structure(ir):
    """The IR with constant offsets blanked: equal across objects when only constant values differ."""
    s = json.dumps(ir, sort_keys=True)
    return re.sub(r'"offset": \d+', '"offset": 0', s)


def _align(buf):
    while len(buf) % 16:
        buf.append(0)


def main(out, srcs):
    os.makedirs(out, exist_ok=True)
    binding = json.load(open(os.path.join(srcs[0], "binding.json")))
    for src in srcs[1:]:
        b = json.load(open(os.path.join(src, "binding.json")))
        if {k: v["kernel"] for k, v in b.items()} != {k: v["kernel"] for k, v in binding.items()}:
            raise ValueError(f"{src}: the chunk loop made different calls than in {srcs[0]}; pack them separately")
    weights, shared = bytearray(), {}
    objects = [bytearray() for _ in srcs]
    slots = {}
    kernels, n_consts, n_obj = {}, 0, 0
    for name in sorted({b["kernel"] for b in binding.values()}):
        irs = [json.load(open(os.path.join(src, "kernels", name + ".json"))) for src in srcs]
        blobs = [open(os.path.join(src, "kernels", name + ".bin"), "rb").read() for src in srcs]
        ref = _structure(irs[0])
        for src, ir in zip(srcs[1:], irs[1:]):
            if _structure(ir) != ref:
                raise ValueError(f"{name}: kernel structure differs in {src}")
        for consts in zip(*[[c for body in _bodies(ir) for c in body["consts"]] for ir in irs]):
            datas = [blob[c["offset"]:c["offset"] + c["nbytes"]] for c, blob in zip(consts, blobs)]
            hashes = tuple(hashlib.sha256(d + consts[0]["dtype"].encode()).hexdigest() for d in datas)
            c = consts[0]
            n_consts += 1
            if len(set(hashes)) == 1:
                if hashes[0] not in shared:
                    _align(weights)
                    shared[hashes[0]] = len(weights)
                    weights += datas[0]
                c["offset"] = shared[hashes[0]]
            else:
                n_obj += 1
                if hashes not in slots:
                    for o, d in zip(objects, datas):
                        _align(o)
                    slots[hashes] = len(objects[0])
                    for o, d in zip(objects, datas):
                        o += d
                c["offset"] = slots[hashes]
                c["obj"] = True
        if irs[0].get("weights"):
            raise ValueError(f"{name}: runtime weights inputs are not packed yet")
        kernels[name] = irs[0]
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
        json.dump({"format": "novamac-dcp-pack/2", "binding": binding, "kernels": kernels}, fh, separators=(",", ":"))
    with open(os.path.join(out, "weights.bin"), "wb") as fh:
        fh.write(bytes(weights))

    # per object: loop-start state (the replay record minus the per-call arrays) and data constants
    for i, src in enumerate(srcs):
        odir = os.path.join(out, "objects", str(i))
        os.makedirs(odir, exist_ok=True)
        rec = json.load(open(os.path.join(src, "replay.json")))
        man = json.load(open(os.path.join(src, "arrays.json")))
        arrays = open(os.path.join(src, "arrays.bin"), "rb").read()
        keep, blob = [], bytearray()
        for m in man:
            if re.fullmatch(r"c\d+_(in|out)_\d+", m["name"]):
                continue
            _align(blob)
            keep.append({**m, "offset": len(blob)})
            blob += arrays[m["offset"]:m["offset"] + m["nbytes"]]
        with open(os.path.join(odir, "state.json"), "w") as fh:
            json.dump({"source": os.path.abspath(src), "loop_start": rec["loop_start"], "arrays": keep}, fh, separators=(",", ":"))
        with open(os.path.join(odir, "state.bin"), "wb") as fh:
            fh.write(bytes(blob))
        with open(os.path.join(odir, "object.bin"), "wb") as fh:
            fh.write(bytes(objects[i]))
    print(f"{len(kernels)} kernels, {n_consts} consts -> {len(shared)} shared ({len(weights) / 1e6:.2f} MB) + "
          f"{len(slots)} per object ({len(objects[0]) / 1e3:.0f} KB each, from {n_obj} uses); "
          f"kernels.json {os.path.getsize(os.path.join(out, 'kernels.json')) / 1e6:.1f} MB; {len(srcs)} object(s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
