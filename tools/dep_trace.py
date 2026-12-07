"""
@file    dep_trace.py
         Runtime dependency taxonomy of a Python/JAX workload: which packages run, how much of
         the time each takes, which native extensions load, and which JAX primitives every
         jitted kernel needs. Generic: the workload is any module exposing run().
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python dep_trace.py <workload.py> <out.json>
"""

import cProfile
import collections
import importlib.util
import json
import os
import pstats
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

KERNELS = {}            # kernel key -> record
NORMALIZE = os.environ.get("DEP_TRACE_NORMALIZE") == "1"
DUMP_DIR = os.environ.get("DEP_TRACE_DUMP")   # write every kernel's IR + reference I/O here (first call)
if DUMP_DIR:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(DUMP_DIR, exist_ok=True)
    # raw uint32 keys: same bits as jax.random.key, but typed keys never cross kernel boundaries
    jax.random.key = jax.random.PRNGKey
if NORMALIZE:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from normalize import normalize  # noqa: E402
_real_jit = jax.jit
_KEY_USES = {}


def _sub_jaxprs(value):
    """Jaxprs nested in an equation parameter (pjit, scan, while, cond, custom_jvp/vjp...)."""
    # duck-typed: jax.core.ClosedJaxpr/Jaxpr moved to jax.extend.core in jax 0.12
    if hasattr(value, "jaxpr") and hasattr(value, "consts"):
        yield value.jaxpr
    elif hasattr(value, "eqns"):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _sub_jaxprs(v)


def walk(jaxpr, prims, shapes, depth=0):
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        prims[name] += 1
        if name in ("conv_general_dilated", "dot_general", "scan", "while", "cond", "fft",
                    "gather", "scatter-add", "scatter", "custom_jvp_call", "custom_vjp_call"):
            sig = tuple(str(getattr(v, "aval", v)) for v in eqn.invars[:2])
            shapes[name].add(sig)
        for v in eqn.params.values():
            for sub in _sub_jaxprs(v):
                walk(sub, prims, shapes, depth + 1)


def _key(fun):
    mod = getattr(fun, "__module__", None) or "?"
    name = getattr(fun, "__qualname__", None) or getattr(fun, "__name__", None) or repr(fun)[:60]
    return f"{mod}.{name}"


class JitSpy:
    """Stands in for jax.jit(fun, ...): forwards everything, records the jaxpr on each new trace."""

    def __init__(self, fun, *a, **k):
        self._fun = fun
        self._jitted = _real_jit(fun, *a, **k)
        key = _key(fun)
        n = _KEY_USES.get(key, 0)
        _KEY_USES[key] = n + 1
        self._key = key if n == 0 else f"{key}#{n}"   # several lambdas can share one qualname
        self._seen = set()

    def __call__(self, *args, **kw):
        rec = KERNELS.setdefault(self._key, {"calls": 0, "seconds": 0.0, "traces": 0,
                                             "prims": collections.Counter(), "shapes": collections.defaultdict(set)})
        rec["calls"] += 1
        sig = str(jax.tree_util.tree_map(lambda x: (getattr(x, "shape", None), str(getattr(x, "dtype", type(x).__name__))),
                                         (args, kw)))
        if sig not in self._seen:
            self._seen.add(sig)
            try:
                traced = self._jitted.trace(*args, **kw)
                walk(traced.jaxpr.jaxpr, rec["prims"], rec["shapes"])
                rec["traces"] += 1
                if NORMALIZE:
                    n = rec.setdefault("norm_prims", collections.Counter())
                    walk(normalize(traced.jaxpr).jaxpr, n, collections.defaultdict(set))
            except Exception as e:  # noqa: BLE001 -- record, never break the workload
                rec.setdefault("trace_errors", []).append(repr(e)[:200])
        t0 = time.perf_counter()
        out = self._jitted(*args, **kw)
        jax.block_until_ready(out)
        rec["seconds"] += time.perf_counter() - t0
        concrete = not any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves((args, kw)))
        if not concrete:
            rec["nested_calls"] = rec.get("nested_calls", 0) + 1   # inlined into a caller's trace
        if DUMP_DIR and concrete and not rec.get("dumped"):
            rec["dumped"] = True
            try:
                rec["dump"] = self._dump(args, kw, out)
            except Exception as e:  # noqa: BLE001
                import traceback
                rec["dump"] = {"error": repr(e)[:300], "where": traceback.format_exc().splitlines()[-12:]}
        return out

    def _dump(self, args, kw, out):
        """IR of the jaxpr jit itself traced (no re-trace: some kernels mutate model state while tracing)."""
        from ir_dump import dump_closed, write_ref
        import numpy as np
        closed = self._jitted.trace(*args, **kw).jaxpr
        leaves = [x for x in jax.tree_util.tree_leaves((args, kw))]
        n_in = len(closed.jaxpr.invars)
        if len(leaves) != n_in:
            leaves = [x for x in leaves if isinstance(x, (jax.Array, np.ndarray, np.generic, float, int, bool))]
        if len(leaves) != n_in:
            raise ValueError(f"{len(leaves)} argument leaves for {n_in} jaxpr inputs")
        name = "_".join(self._key.replace("<locals>.", "").replace("<lambda>", "lambda").replace("#", "_").split(".")[-2:])
        path = os.path.join(DUMP_DIR, name)
        stats = dump_closed(closed, leaves, path, n_weights=0, name=name,
                            values=os.environ.get("DEP_TRACE_VALUES") == "1")
        outs = jax.tree_util.tree_leaves(out)
        write_ref(path + ".ref", [(f"in{i}", np.asarray(x)) for i, x in enumerate(leaves)]
                  + [(f"out{i}", np.asarray(o)) for i, o in enumerate(outs)])
        return {"name": name, "eqns": stats["eqns"], "prims": len(stats["prims"]), "inputs": n_in, "outputs": len(outs)}

    def __getattr__(self, name):
        return getattr(self._jitted, name)

    def __get__(self, obj, objtype=None):  # methods decorated with jax.jit
        if obj is None:
            return self
        return lambda *a, **k: self(obj, *a, **k)


def spy_jit(fun=None, *a, **k):
    if fun is None:  # used as @jax.jit(static_argnums=...)
        return lambda f: JitSpy(f, *a, **k)
    return JitSpy(fun, *a, **k)


jax.jit = spy_jit


def package_of(filename):
    if not filename or filename.startswith("<") or filename == "~":
        return "builtins"
    if "site-packages/" in filename:
        return filename.split("site-packages/")[1].split("/")[0].split(".")[0]
    if "/src/novamac/" in filename:
        return "novamac"
    if "/lib/python3" in filename:
        return "stdlib"
    return os.path.basename(os.path.dirname(filename)) or "?"


def c_package(funcname):
    """Owning module of a C function as cProfile names it: {built-in method numpy.xyz}."""
    s = funcname.strip("{}")
    for token in s.replace("'", " ").split():
        if "." in token and not token.startswith("_"):
            return token.split(".")[0]
    return "builtins"


def main(workload_path, out_path):
    spec = importlib.util.spec_from_file_location("workload", workload_path)
    workload = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workload)

    phases = {}
    for phase, fn in workload.phases():
        prof = cProfile.Profile()
        t0 = time.perf_counter()
        prof.enable()
        fn()
        prof.disable()
        wall = time.perf_counter() - t0
        st = pstats.Stats(prof)
        by_pkg = collections.Counter()
        calls = collections.Counter()
        for (filename, _line, funcname), (cc, nc, tt, ct, callers) in st.stats.items():
            pkg = package_of(filename) if filename != "~" else c_package(funcname)
            by_pkg[pkg] += tt
            calls[pkg] += nc
        phases[phase] = {"wall": wall, "self_seconds": dict(by_pkg.most_common()), "calls": dict(calls.most_common())}

    natives = collections.defaultdict(list)
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None) or ""
        if f.endswith((".so", ".dylib", ".pyd")):
            natives[package_of(f)].append(name)
    pkgs = sorted({package_of(getattr(m, "__file__", "") or "") for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and "site-packages/" in m.__file__})

    out = {
        "phases": phases,
        "native_extensions": {k: sorted(v) for k, v in sorted(natives.items())},
        "site_packages_loaded": pkgs,
        "kernels": {k: {"calls": v["calls"], "seconds": round(v["seconds"], 3), "traces": v["traces"],
                        "prims": dict(v["prims"].most_common()),
                        **({"norm_prims": dict(v["norm_prims"].most_common())} if "norm_prims" in v else {}),
                        "shapes": {p: sorted(s)[:6] for p, s in v["shapes"].items()},
                        **({"trace_errors": v["trace_errors"]} if "trace_errors" in v else {}),
                        **({"dump": v["dump"]} if "dump" in v else {}),
                        **({"nested_calls": v["nested_calls"]} if "nested_calls" in v else {})}
                    for k, v in sorted(KERNELS.items(), key=lambda kv: -kv[1]["seconds"])},
    }
    all_prims = collections.Counter()
    for v in KERNELS.values():
        all_prims.update(v["prims"])
    out["all_primitives"] = dict(all_prims.most_common())
    if NORMALIZE:
        norm = collections.Counter()
        for v in KERNELS.values():
            norm.update(v.get("norm_prims", {}))
        out["normalized_primitives"] = dict(norm.most_common())
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"wrote {out_path}: {len(KERNELS)} jitted kernels, {len(all_prims)} distinct primitives")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
