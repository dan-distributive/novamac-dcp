"""
@file    ir_dump.py
         Writes a JAX function as the translator's intermediate form: the normalised jaxpr as JSON
         (eqns, avals, params; nested jaxprs for scan/cond/while inline) plus one little-endian
         binary blob holding every constant and every "weight" input, with a manifest. The JSON is
         ours, not jax's: jaxpr internals change between versions, this file does not.
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import dataclasses
import enum
import json

import jax
import numpy as np

from normalize import normalize

FORMAT = "novamac-dcp-ir/1"


class _Writer:
    def __init__(self):
        self.blob = bytearray()
        self.ids = {}

    def var(self, v):
        if v not in self.ids:
            self.ids[v] = f"v{len(self.ids)}"
        return self.ids[v]

    def add_array(self, arr):
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        if arr.dtype == np.int64:
            arr = arr.astype(np.int32)
        while len(self.blob) % 16:
            self.blob.append(0)
        off = len(self.blob)
        self.blob += arr.tobytes()
        return {"offset": off, "shape": list(arr.shape), "dtype": str(arr.dtype), "nbytes": arr.nbytes}


def _aval(a):
    return {"shape": [int(d) for d in a.shape], "dtype": str(np.dtype(a.dtype)) if a.dtype != jax.dtypes.float0 else "float0"}


def _param(w, value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return _finite(value)
    if isinstance(value, (np.integer, np.floating, np.bool_, np.complexfloating)):
        return _finite(value.item())
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, np.dtype) or (isinstance(value, type) and issubclass(value, np.generic)):
        return str(np.dtype(value))
    if type(value).__name__.startswith("FT") and hasattr(value, "unpack"):
        # jax 0.12 flat trees (scan's ft_in / ft_out; FTTuple or FTPyTree): leaf count per top-level group
        return {"__ft__": [len(x) for x in value.unpack()]}
    if hasattr(value, "jaxpr") and hasattr(value, "consts"):
        return {"__jaxpr__": _jaxpr(w, value.jaxpr, value.consts)}
    if hasattr(value, "eqns"):
        return {"__jaxpr__": _jaxpr(w, value, [])}
    if isinstance(value, np.ndarray) or hasattr(value, "__array__") and hasattr(value, "shape"):
        return {"__array__": _finite(np.asarray(value).tolist()), "dtype": str(np.asarray(value).dtype)}
    if hasattr(value, "_asdict"):
        return {"__type__": type(value).__name__, **{k: _param(w, v) for k, v in value._asdict().items()}}
    if dataclasses.is_dataclass(value):
        return {"__type__": type(value).__name__,
                **{f.name: _param(w, getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, (list, tuple)):
        return [_param(w, v) for v in value]
    if isinstance(value, dict):
        return {str(k): _param(w, v) for k, v in value.items()}
    if callable(value):
        return {"__callable__": getattr(value, "__name__", type(value).__name__)}
    return {"__repr__": repr(value)[:200]}


def _finite(v):
    """JSON has no NaN/Infinity: non-finite floats travel as strings ("nan", "inf", "-inf")."""
    if isinstance(v, list):
        return [_finite(x) for x in v]
    if isinstance(v, complex):
        return {"re": _finite(v.real), "im": _finite(v.imag)}
    if isinstance(v, float) and not np.isfinite(v):
        return "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf")
    return v


def _atom(w, x):
    if type(x).__name__ == "Literal":
        val = np.asarray(x.val)
        return {"lit": _finite(val.tolist()), **_aval(x.aval)}
    return w.var(x)


def _jaxpr(w, jaxpr, consts):
    consts_out = []
    for v, c in zip(jaxpr.constvars, consts):
        consts_out.append({"id": w.var(v), **w.add_array(np.asarray(c))})
    eqns = []
    for e in jaxpr.eqns:
        eqns.append({
            "prim": e.primitive.name,
            "in": [_atom(w, x) for x in e.invars],
            "out": [{"id": w.var(v), **_aval(v.aval)} for v in e.outvars],
            "params": {k: _param(w, v) for k, v in e.params.items()},
        })
    return {
        "invars": [{"id": w.var(v), **_aval(v.aval)} for v in jaxpr.invars],
        "consts": consts_out,
        "eqns": eqns,
        "outvars": [_atom(w, x) for x in jaxpr.outvars],
    }


def dump_closed(closed, flat_inputs, path, n_weights=0, name="fn", values=False):
    """Like dump(), from a ClosedJaxpr already traced (jit(f).trace(...).jaxpr). With values=True also
    writes path.trace.{json,bin}: every top-level intermediate, keyed by IR id, for bisect.js."""
    closed = normalize(closed)
    stats = _write(closed, flat_inputs, path, n_weights, name)
    if values:
        write_values(closed, flat_inputs, path + ".trace")
    return stats


def write_values(closed, flat_inputs, path):
    """Evaluates the normalised jaxpr one top-level equation at a time and records every output."""
    w = _Writer()
    _jaxpr(w, closed.jaxpr, closed.consts)     # same traversal order -> same ids as the IR
    env = {}
    for v, c in zip(closed.jaxpr.constvars, closed.consts):
        env[v] = c
    for v, x in zip(closed.jaxpr.invars, flat_inputs):
        env[v] = x
    rec = []
    read = lambda a: a.val if type(a).__name__ == "Literal" else env[a]  # noqa: E731
    for i, e in enumerate(closed.jaxpr.eqns):
        outs = e.primitive.bind(*[read(a) for a in e.invars], **e.params)
        outs = outs if e.primitive.multiple_results else [outs]
        for v, o in zip(e.outvars, outs):
            env[v] = o
            a = np.asarray(o)
            if np.iscomplexobj(a):
                rec += [(f"{w.ids[v]}.re", a.real.astype(np.float32)), (f"{w.ids[v]}.im", a.imag.astype(np.float32))]
            elif a.dtype.kind in "fiub":
                rec.append((w.ids[v], a))
    write_ref(path, rec)


def _write(closed, flat, path, n_weights, name):
    w = _Writer()
    body = _jaxpr(w, closed.jaxpr, closed.consts)
    weights = [{"id": body["invars"][i]["id"], **w.add_array(np.asarray(flat[i]))} for i in range(n_weights)]
    ir = {"format": FORMAT, "jax": jax.__version__, "name": name,
          "n_weights": n_weights, "weights": weights, **body}
    with open(path + ".json", "w") as fh:
        json.dump(ir, fh, separators=(",", ":"), allow_nan=False)
    with open(path + ".bin", "wb") as fh:
        fh.write(bytes(w.blob))
    prims = {}
    for e in _iter_eqns(body):
        prims[e["prim"]] = prims.get(e["prim"], 0) + 1
    return {"eqns": sum(prims.values()), "prims": prims, "blob_bytes": len(w.blob)}


def dump(fn, args, path, n_weights=0, name=None):
    """Trace fn(*args), normalise, write path.json + path.bin. The first n_weights inputs (flattened)
    are stored in the blob as weights; the rest are runtime inputs."""
    flat, tree = jax.tree_util.tree_flatten(args)
    closed = jax.make_jaxpr(lambda *f: fn(*jax.tree_util.tree_unflatten(tree, f)))(*flat)
    closed = normalize(closed)
    w = _Writer()
    body = _jaxpr(w, closed.jaxpr, closed.consts)
    weights = [{"id": body["invars"][i]["id"], **w.add_array(np.asarray(flat[i]))} for i in range(n_weights)]
    ir = {"format": FORMAT, "jax": jax.__version__, "name": name or getattr(fn, "__name__", "fn"),
          "n_weights": n_weights, "weights": weights, **body}
    with open(path + ".json", "w") as fh:
        json.dump(ir, fh, separators=(",", ":"), allow_nan=False)
    with open(path + ".bin", "wb") as fh:
        fh.write(bytes(w.blob))
    prims = {}
    for e in _iter_eqns(body):
        prims[e["prim"]] = prims.get(e["prim"], 0) + 1
    return {"eqns": sum(prims.values()), "prims": prims, "blob_bytes": len(w.blob)}


def _iter_eqns(body):
    for e in body["eqns"]:
        yield e
        for v in e["params"].values():
            for sub in _sub_bodies(v):
                yield from _iter_eqns(sub)


def _sub_bodies(v):
    if isinstance(v, dict) and "__jaxpr__" in v:
        yield v["__jaxpr__"]
    elif isinstance(v, list):
        for x in v:
            yield from _sub_bodies(x)


def write_ref(path, arrays):
    """Reference arrays for parity.js: manifest (name, offset, shape, dtype, nbytes) + one blob."""
    blob, man = bytearray(), []
    for name, a in arrays:
        a = np.asarray(a)
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        if a.dtype == np.int64:
            a = a.astype(np.int32)
        a = np.ascontiguousarray(a)
        while len(blob) % 16:
            blob.append(0)
        man.append({"name": name, "offset": len(blob), "shape": list(a.shape), "dtype": str(a.dtype), "nbytes": a.nbytes})
        blob += a.tobytes()
    with open(path + ".json", "w") as fh:
        json.dump(man, fh)
    with open(path + ".bin", "wb") as fh:
        fh.write(bytes(blob))
