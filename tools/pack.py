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
         Each data constant is also matched to the captured state it comes from (an array, one image of
         it, transposed, or its log), and the recipe goes into kernels.json, checked on every object:
         a new object then needs only its state (replay.py with REPLAY_AT=search REPLAY_STOP=1, setup up
         to the step-size search), not a full recorded run: pack.py --object.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python pack.py <out dir> <replay dir> [<replay dir> ...]
       python pack.py --object <pack dir> <n> <state capture dir>
Writes: kernels.json (binding + IR per kernel), weights.bin, objects/<n>/{state.json, state.bin, object.bin}
"""

import hashlib
import json
import os
import re
import sys

import numpy as np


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


def _state_arrays(src):
    """The captured state's arrays (not the per-call ones) of a replay dir: {name: ndarray}."""
    man = json.load(open(os.path.join(src, "arrays.json")))
    blob = open(os.path.join(src, "arrays.bin"), "rb").read()
    return {m["name"]: np.frombuffer(blob[m["offset"]:m["offset"] + m["nbytes"]], dtype=m["dtype"]).reshape(m["shape"])
            for m in man if not re.fullmatch(r"c\d+_(in|out|ref)_\d+", m["name"])}


def _apply(recipe, arrays):
    if "moffat_fwhm" in recipe:
        # novamac samples the PSF as psf.moffat_to_shape's fwhm, computed in float64 from the Moffat parameters
        n, Rd, q = (arrays[recipe["moffat_fwhm"] + k].astype(np.float64) for k in ("psf_n", "psf_Rd", "psf_q"))
        fwhm = 2.0 * Rd * np.sqrt(q) * np.sqrt(2.0 ** (1.0 / n) - 1.0)
        return np.ascontiguousarray(fwhm.astype(recipe["dtype"])).reshape(recipe["shape"])
    a = arrays[recipe["from"]]
    if "index" in recipe:
        a = a[recipe["index"]]
    if recipe.get("transpose"):
        a = a.T
    if recipe.get("log64"):  # a log the setup took in float64, before the cast
        a = np.log(a.astype(np.float64))
    a = a.astype(recipe["dtype"])
    if recipe.get("log"):
        a = np.log(a)
    return np.ascontiguousarray(a).reshape(recipe["shape"])


def _candidates(shape, dtype, arrays):
    n = int(np.prod(shape))
    for name, a in sorted(arrays.items()):
        if a.dtype.kind not in "fiu":
            continue
        base = {"from": name, "shape": shape, "dtype": dtype}
        if a.size == n:
            yield base
            yield {**base, "log": True}
            yield {**base, "log64": True}
            if a.ndim == 2:
                yield {**base, "transpose": True}
        if a.ndim >= 2 and a[0].size == n:
            for i in range(a.shape[0]):
                yield {**base, "index": i}
                if a.ndim == 3:
                    yield {**base, "index": i, "transpose": True}
    for name in sorted(arrays):
        if name.endswith("psf_Rd") and arrays[name].size == n:
            yield {"moffat_fwhm": name[:-len("psf_Rd")], "shape": shape, "dtype": dtype}


def _find_recipe(shape, dtype, datas, states):
    """The state array (and op) each object's constant comes from, bit-exact on every object; None if none."""
    with np.errstate(all="ignore"):
        for r in _candidates(shape, dtype, states[0]):
            try:
                if all(_apply(r, st).tobytes() == d for st, d in zip(states, datas)):
                    return r
            except (KeyError, IndexError, ValueError):
                continue
    return None


def _write_object(odir, src, obj_bytes):
    """objects/<n>: loop-start state (the replay record minus the per-call arrays) and data constants."""
    os.makedirs(odir, exist_ok=True)
    rec = json.load(open(os.path.join(src, "replay.json")))
    man = json.load(open(os.path.join(src, "arrays.json")))
    arrays = open(os.path.join(src, "arrays.bin"), "rb").read()
    keep, blob = [], bytearray()
    for m in man:
        if re.fullmatch(r"c\d+_(in|out|ref)_\d+", m["name"]):
            continue
        _align(blob)
        keep.append({**m, "offset": len(blob)})
        blob += arrays[m["offset"]:m["offset"] + m["nbytes"]]
    with open(os.path.join(odir, "state.json"), "w") as fh:
        json.dump({"source": os.path.abspath(src), "loop_start": rec["loop_start"], "arrays": keep}, fh, separators=(",", ":"))
    with open(os.path.join(odir, "state.bin"), "wb") as fh:
        fh.write(bytes(blob))
    with open(os.path.join(odir, "object.bin"), "wb") as fh:
        fh.write(bytes(obj_bytes))


def add_object(pack, n, src):
    """A new object for an existing pack, from its state alone (the recipes in kernels.json)."""
    k = json.load(open(os.path.join(pack, "kernels.json")))
    rec = json.load(open(os.path.join(src, "replay.json")))
    if rec["loop_start"].get("at") != k.get("captured_at"):
        raise ValueError(f"{src}: captured at {rec['loop_start'].get('at')}, the pack's objects at {k.get('captured_at')}")
    if any(r is None for r in k["object_recipes"]):
        raise ValueError(f"{pack}: some data constants have no recipe; the object needs a full recorded run")
    arrays = _state_arrays(src)
    obj = bytearray()
    for r in k["object_recipes"]:
        _align(obj)
        assert len(obj) == r["offset"]
        obj += _apply(r, arrays).tobytes()
    _write_object(os.path.join(pack, "objects", str(n)), src, obj)
    print(f"object {n}: {len(obj) / 1e3:.0f} KB of data constants from {len(k['object_recipes'])} recipes")


def main(out, srcs):
    os.makedirs(out, exist_ok=True)
    binding = json.load(open(os.path.join(srcs[0], "binding.json")))
    for src in srcs[1:]:
        b = json.load(open(os.path.join(src, "binding.json")))
        if {k: v["kernel"] for k, v in b.items()} != {k: v["kernel"] for k, v in binding.items()}:
            raise ValueError(f"{src}: the chunk loop made different calls than in {srcs[0]}; pack them separately")
    weights, shared = bytearray(), {}
    objects = [bytearray() for _ in srcs]
    slots, recipes = {}, []
    states = [_state_arrays(src) for src in srcs]
    ats = {json.load(open(os.path.join(src, "replay.json")))["loop_start"].get("at", "loop") for src in srcs}
    if len(ats) != 1:
        raise ValueError(f"the runs were captured at different points: {ats}")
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
                    r = _find_recipe(c["shape"], c["dtype"], datas, states)
                    recipes.append(r and {**r, "offset": slots[hashes]})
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
        json.dump({"format": "novamac-dcp-pack/3", "captured_at": ats.pop(), "object_recipes": recipes if len(srcs) > 1 else [],
                   "binding": binding, "kernels": kernels}, fh, separators=(",", ":"))
    with open(os.path.join(out, "weights.bin"), "wb") as fh:
        fh.write(bytes(weights))

    for i, src in enumerate(srcs):
        _write_object(os.path.join(out, "objects", str(i)), src, objects[i])
    known = sum(r is not None for r in recipes)
    print(f"data constants traced to the state: {known}/{len(recipes)}"
          + "".join(f"\n  @{r['offset']:>6} {r['shape']} <- {'log ' if r.get('log') or r.get('log64') else ''}"
                    f"{('moffat fwhm of ' + r['moffat_fwhm'] + '*') if 'moffat_fwhm' in r else r['from']}"
                    f"{'[%d]' % r['index'] if 'index' in r else ''}{'.T' if r.get('transpose') else ''}" for r in recipes if r))
    print(f"{len(kernels)} kernels, {n_consts} consts -> {len(shared)} shared ({len(weights) / 1e6:.2f} MB) + "
          f"{len(slots)} per object ({len(objects[0]) / 1e3:.0f} KB each, from {n_obj} uses); "
          f"kernels.json {os.path.getsize(os.path.join(out, 'kernels.json')) / 1e6:.1f} MB; {len(srcs)} object(s)")


if __name__ == "__main__":
    if sys.argv[1] == "--object":
        add_object(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main(sys.argv[1], sys.argv[2:])
