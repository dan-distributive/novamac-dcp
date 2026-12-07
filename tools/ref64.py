"""
@file    ref64.py
         Float64 reference for a recorded float32 kernel call: the truth the JAX float32 outputs and the
         jax-js port's outputs are both measured against (notes/PARITY.md). Re-running the Python
         function under x64 is not enough: closed-over float32 constants (PSFs, network weights) meet
         float64 inputs and lax refuses the mix, and float64 random draws use other bits. So the call's
         normalised jaxpr is evaluated by a promoting interpreter, jitted under x64:
           - every float32 value (inputs, constants, literals, dtype parameters) becomes float64;
           - nested bodies (jit, scan, cond, while, custom_jvp/vjp) are interpreted the same way;
           - ops whose meaning is the float32 bit layout (bitcast_convert_type: the uniform-from-bits
             trick in jax.random) run in float32 and their result is upcast, so the random numbers are
             the float32 run's.
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import jax
import jax.extend.core as jex
import numpy as np
from jax import lax

from normalize import normalize

F32 = np.dtype(np.float32)
F64 = np.dtype(np.float64)
C64, C128 = np.dtype(np.complex64), np.dtype(np.complex128)
UP = {F32: F64, np.dtype(np.float16): F64, C64: C128}
# dep_trace replaces jax.jit to record kernels; the reference must not be recorded
try:
    import dep_trace
    _jit = dep_trace._real_jit
except (ImportError, AttributeError):
    _jit = jax.jit
BIT_EXACT = {"bitcast_convert_type", "reduce_precision"}


def _up(x):
    dt = getattr(x, "dtype", None)
    if dt is not None and np.dtype(dt) in UP:
        to = UP[np.dtype(dt)]
        return x.astype(to) if hasattr(x, "astype") else np.asarray(x, to)
    if isinstance(x, float):
        return np.float64(x)
    if isinstance(x, complex):
        return np.complex128(x)
    return x


def _down(x):
    dt = getattr(x, "dtype", None)
    down = {F64: F32, C128: C64}
    return x.astype(down[np.dtype(dt)]) if dt is not None and np.dtype(dt) in down else x


def _promote_param(v):
    try:
        if isinstance(v, np.dtype) or (isinstance(v, type) and issubclass(v, np.generic)):
            return UP.get(np.dtype(v), v)
    except TypeError:
        pass
    return v


def _counts(ft):
    return [len(x) for x in ft.unpack()]


def _closed(j):
    return (j.jaxpr, j.consts) if hasattr(j, "consts") else (j, [])


def peval(jaxpr, consts, args):
    env = {}

    def read(v):
        return _up(v.val) if isinstance(v, jex.Literal) else env[v]

    for v, c in zip(jaxpr.constvars, consts):
        env[v] = _up(c)
    for v, a in zip(jaxpr.invars, args):
        env[v] = _up(a)
    for e in jaxpr.eqns:
        outs = _apply(e, [read(v) for v in e.invars])
        for v, o in zip(e.outvars, outs):
            if not isinstance(v, jex.DropVar):
                env[v] = _up(o)
    return [read(v) for v in jaxpr.outvars]


def _apply(e, ins):
    name, p = e.primitive.name, e.params
    if name in ("pjit", "jit", "closed_call", "core_call", "remat", "checkpoint"):
        j, c = _closed(p["jaxpr"])
        return peval(j, c, ins)
    if name in ("custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr"):
        j, c = _closed(p.get("call_jaxpr") or p.get("fun_jaxpr"))
        return peval(j, c, ins)
    if name == "scan":
        j, c = _closed(p["jaxpr"])
        nc, nk = (p["num_consts"], p["num_carry"]) if "num_consts" in p else _counts(p["ft_in"])[:2]
        cs, init, xs = ins[:nc], ins[nc:nc + nk], ins[nc + nk:]

        def body(carry, x):
            out = peval(j, c, [*cs, *carry, *x])
            return list(out[:nk]), list(out[nk:])

        carry, ys = lax.scan(body, list(init), list(xs), length=p["length"], reverse=p["reverse"])
        return [*carry, *ys]
    if name == "cond":
        branches = [(lambda b: (lambda *ops: peval(*_closed(b), ops)))(b) for b in p["branches"]]
        return lax.switch(ins[0], branches, *ins[1:])
    if name == "while":
        cj, cc = _closed(p["cond_jaxpr"])
        bj, bc = _closed(p["body_jaxpr"])
        ncc, nbc = p["cond_nconsts"], p["body_nconsts"]
        ccs, bcs, init = ins[:ncc], ins[ncc:ncc + nbc], ins[ncc + nbc:]
        return lax.while_loop(lambda s: peval(cj, cc, [*ccs, *s])[0], lambda s: peval(bj, bc, [*bcs, *s]), list(init))
    if name not in BIT_EXACT:
        try:
            out = e.primitive.bind(*ins, **{k: _promote_param(v) for k, v in p.items()})
            return out if e.primitive.multiple_results else [out]
        except (TypeError, ValueError):
            pass
    out = e.primitive.bind(*[_down(x) for x in ins], **p)
    return [_up(o) for o in (out if e.primitive.multiple_results else [out])]


_cache = {}


def ref64(jitted, args, kw, key=None):
    """Float64 outputs (flat leaves) of jitted(*args, **kw), a float32 jax.jit function. key: a stable
    name for the function; the compiled reference is reused per (key, argument shapes and dtypes)."""
    leaves = jax.tree_util.tree_leaves((args, kw))
    sig = (key if key is not None else id(jitted),
           tuple((np.shape(x), str(np.asarray(x).dtype)) for x in leaves), str(jax.tree_util.tree_structure((args, kw))))
    if sig not in _cache:
        closed = normalize(jitted.trace(*args, **kw).jaxpr)
        with jax.enable_x64(True):
            _cache[sig] = _jit(lambda *xs: peval(closed.jaxpr, closed.consts, xs))
    with jax.enable_x64(True):
        outs = _cache[sig](*[_up(np.asarray(x)) for x in leaves])
        return [np.asarray(o, dtype=C128 if np.iscomplexobj(o) else F64) for o in outs]
