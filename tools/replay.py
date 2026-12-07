"""
@file    replay.py
         Records a Python run of a workload for the JS orchestrator's replay harness:
           - every concrete call of a jitted kernel, in order (kernel IR name, input and output arrays);
           - the locals of Novamac.sample() and the sampler's settings at the chunk loop's first line
           (REPLAY_AT=search: at the initial step-size search instead). REPLAY_STOP=1 stops sample() there:
           a new object's state for pack.py --object, for the cost of setup alone.
         The JS port of the chunk loop is correct when, fed the recorded kernel outputs, it issues the
         same calls with the same inputs (js/replay.js). Kernel IR is dumped as dep_trace.py does.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python replay.py <workload.py> <out dir>
"""

import importlib.util
import json
import os
import sys

OUT = os.path.abspath(sys.argv[2])
os.environ["DEP_TRACE_DUMP"] = os.path.join(OUT, "kernels")
os.environ.setdefault("DEP_TRACE_NORMALIZE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dep_trace  # noqa: E402  (patches jax.jit)
import jax  # noqa: E402
import numpy as np  # noqa: E402

# where the capture happens: the chunk loop's first line (JS runs the loop), or the initial step-size
# search (JS runs the search, the start checks and the first save too: js/setup-tail.js)
CAPTURE_AT = os.environ.get("REPLAY_AT", "loop")
STOP = os.environ.get("REPLAY_STOP") == "1"
# REPLAY_REF64=1: every recorded call is also evaluated in float64 (x64, same inputs, same random draws),
# saved as c<seq>_ref_<i>: the truth both the JAX float32 outputs and the port's are measured against
REF64 = os.environ.get("REPLAY_REF64") == "1"
# REPLAY_EQN=<kernel>[,<kernel>]: for the first concrete call of each, every top-level equation of its
# normalised jaxpr is evaluated eagerly and its inputs and outputs saved (eqn-<kernel>.{json,bin}), so
# js/eqn-attr.js can measure each op's own error with XLA's inputs forced in
EQN_KERNELS = [k for k in os.environ.get("REPLAY_EQN", "").split(",") if k]
_eqn_done = set()


class _Captured(Exception):
    """Raised from the tracer to end sample() at the capture point (REPLAY_STOP=1)."""
LOOP_FILE, LOOP_FUNC = "inference.py", "sample"
LOOP_TEXT = {"loop": "for ci, (s0, s1) in enumerate(chunk_bounds):",
             "search": 'with Timer("initial step size search (includes compile)", timings):'}[CAPTURE_AT]
calls = []          # [{seq, kernel, n_in, n_out}]
loop_start = {"seq": None}
_arrays = {}


def _save(prefix, leaves):
    for i, x in enumerate(leaves):
        a = np.asarray(x)
        if a.dtype == np.float64:
            a = a.astype(np.float32)     # what jit hands the kernel (x64 off)
        _arrays[f"{prefix}_{i}"] = a


def write_arrays(path, arrays):
    """Manifest + blob for js/replay.js. Unlike ir_dump.write_ref, float64 stays float64 (host state);
    int64 becomes int32 and bool uint8."""
    blob, man = bytearray(), []
    for name, a in arrays.items():
        a = np.asarray(a)
        if a.dtype == np.int64:
            a = a.astype(np.int32)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        a = np.ascontiguousarray(a)
        while len(blob) % 16:
            blob.append(0)
        man.append({"name": name, "offset": len(blob), "shape": list(a.shape), "dtype": str(a.dtype), "nbytes": a.nbytes})
        blob += a.tobytes()
    with open(path + ".json", "w") as fh:
        json.dump(man, fh)
    with open(path + ".bin", "wb") as fh:
        fh.write(bytes(blob))


_orig_call = dep_trace.JitSpy.__call__


def _ref64(spy, args, kw):
    from ref64 import ref64
    return ref64(spy._jitted, args, kw, key=spy._key)


def _eqn_trace(spy, name, args, kw):
    import jax.extend.core as jex
    from normalize import normalize
    closed = normalize(spy._jitted.trace(*args, **kw).jaxpr)
    jaxpr = closed.jaxpr
    env, arrays, eqns = {}, {}, []
    read = lambda v: v.val if isinstance(v, jex.Literal) else env[v]  # noqa: E731
    for v, c in zip(jaxpr.constvars, closed.consts):
        env[v] = c
    for v, a in zip(jaxpr.invars, jax.tree_util.tree_leaves((args, kw))):
        env[v] = a
    for i, e in enumerate(jaxpr.eqns):
        ins = [read(v) for v in e.invars]
        out = e.primitive.bind(*ins, **e.params)
        outs = out if e.primitive.multiple_results else [out]
        for tag, xs in (("in", ins), ("out", outs)):
            for k, x in enumerate(xs):
                a = np.asarray(x)
                if np.iscomplexobj(a):    # the port carries complex as (re, im) float32 pairs
                    arrays[f"e{i}_{tag}_{k}_re"], arrays[f"e{i}_{tag}_{k}_im"] = a.real.copy(), a.imag.copy()
                else:
                    arrays[f"e{i}_{tag}_{k}"] = a
        for v, o in zip(e.outvars, outs):
            if not isinstance(v, jex.DropVar):
                env[v] = o
        eqns.append({"i": i, "prim": e.primitive.name, "n_in": len(ins), "n_out": len(outs)})
    write_arrays(os.path.join(OUT, f"eqn-{name}"), arrays)
    with open(os.path.join(OUT, f"eqn-{name}.eqns.json"), "w") as fh:
        json.dump(eqns, fh)


def _logged_call(self, *args, **kw):
    out = _orig_call(self, *args, **kw)
    leaves = jax.tree_util.tree_leaves((args, kw))
    if not any(isinstance(x, jax.core.Tracer) for x in leaves):
        rec = dep_trace.KERNELS[self._key]
        name = rec.get("dump", {}).get("name") or self._key
        seq = len(calls)
        ins = [x for x in leaves if isinstance(x, (jax.Array, np.ndarray, np.generic, float, int, bool))]
        outs = jax.tree_util.tree_leaves(out)
        calls.append({"seq": seq, "kernel": name, "key": self._key, "n_in": len(ins), "n_out": len(outs),
                      "out_tree": str(jax.tree_util.tree_structure(out))})
        _save(f"c{seq}_in", ins)
        _save(f"c{seq}_out", outs)
        if name in EQN_KERNELS and name not in _eqn_done:
            _eqn_done.add(name)
            _eqn_trace(self, name, args, kw)
        if REF64:
            try:
                for i, a in enumerate(_ref64(self, args, kw)):
                    _arrays[f"c{seq}_ref_{i}"] = a
            except Exception as e:  # noqa: BLE001 -- a kernel that will not run in x64 just has no reference
                calls[-1]["ref_error"] = repr(e)[:200]
    return out


dep_trace.JitSpy.__call__ = _logged_call


def _jsonable(v, depth=0, path="x"):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v if not isinstance(v, float) or np.isfinite(v) else str(v)
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return _jsonable(v.item())
    if isinstance(v, (list, tuple)) and depth < 3 and all(isinstance(x, (bool, int, float, np.number, str, type(None))) for x in v):
        return [_jsonable(x) for x in v]
    if isinstance(v, (list, tuple)) and depth < 3:
        return [_jsonable(x, depth + 1, f"{path}.{i}") for i, x in enumerate(v)]
    if isinstance(v, dict) and depth < 3:
        return {str(k): _jsonable(x, depth + 1, f"{path}.{k}") for k, x in v.items()}
    if hasattr(v, "__dict__") and depth < 2 and type(v).__module__.startswith("novamac"):
        return {"__type__": type(v).__name__, **{k: _jsonable(x, depth + 1, f"{path}.{k}") for k, x in vars(v).items()
                                                 if not callable(x) and not k.startswith("_")}}
    if isinstance(v, (np.ndarray, jax.Array)) and np.asarray(v).dtype.kind in "fiub":
        _arrays[path] = np.array(v, copy=True)   # a snapshot: sample() mutates some in place later
        return {"__array__": path, "dtype": str(np.asarray(v).dtype), "shape": list(np.shape(v))}
    return {"__skip__": type(v).__name__}


def _capture(frame):
    loc = frame.f_locals
    state, settings = {}, {}
    for k, v in loc.items():
        if k == "self":
            continue
        if isinstance(v, (np.ndarray, jax.Array)) and np.asarray(v).dtype.kind in "fiub":
            _arrays[f"state_{k}"] = np.array(v, copy=True)
            state[k] = {"__array__": f"state_{k}", "dtype": str(np.asarray(v).dtype), "shape": list(np.shape(v))}
        else:
            state[k] = _jsonable(v, 0, f"state_{k}")
    me = loc["self"]
    props = {}
    for k in dir(me):   # instance values, class defaults and properties
        if k.startswith("_"):
            continue
        try:
            v = getattr(me, k)
        except Exception:  # noqa: BLE001 -- a property that cannot be read here is not a setting we need
            continue
        if not callable(v):
            props[k] = v
    for k, v in {**props, **vars(me)}.items():
        j = _jsonable(v, 0, f"self_{k}")
        if not (isinstance(j, dict) and ("__skip__" in j or "__array__" in j)):
            settings[k] = j
    loop_start["seq"] = len(calls)
    loop_start["at"] = CAPTURE_AT
    loop_start["state"] = state
    loop_start["settings"] = settings


def _tracer(frame, event, arg):
    if event == "call":
        if frame.f_code.co_name == LOOP_FUNC and frame.f_code.co_filename.endswith(LOOP_FILE) and loop_start["seq"] is None:
            return _line_tracer
        return None
    return None


_loop_line = None


def _line_tracer(frame, event, arg):
    global _loop_line
    if event == "line" and loop_start["seq"] is None:
        if _loop_line is None:
            import linecache
            src = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
            if src.strip() == LOOP_TEXT:
                _loop_line = frame.f_lineno
        if frame.f_lineno == _loop_line:
            _capture(frame)
            sys.settrace(None)
            frame.f_trace = None
            if STOP:
                raise _Captured()
            return None
    return _line_tracer


def main(workload_path):
    os.makedirs(os.environ["DEP_TRACE_DUMP"], exist_ok=True)
    spec = importlib.util.spec_from_file_location("workload", workload_path)
    workload = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workload)
    for phase, fn in workload.phases():
        if phase == "sample":
            sys.settrace(_tracer)
        try:
            fn()
        except _Captured:
            break
        finally:
            sys.settrace(None)
    write_arrays(os.path.join(OUT, "arrays"), _arrays)
    with open(os.path.join(OUT, "replay.json"), "w") as fh:
        json.dump({"format": "novamac-dcp-replay/1", "calls": calls, "loop_start": loop_start}, fh, indent=1, default=str)
    names = sorted({c["kernel"] for c in calls})
    print(f"{len(calls)} kernel calls ({len(names)} kernels), loop starts at call {loop_start['seq']}; "
          f"{len(_arrays)} arrays, {sum(a.nbytes for a in _arrays.values()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
