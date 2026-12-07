"""
@file    normalize.py
         Normalises a traced jaxpr into the subset the jax-js translator consumes: hijax
         (call_hi_primitive) lowered with jax's own lower_jaxpr2, then jit / custom_jvp /
         custom_vjp / custom_linear_solve calls inlined, platform_index folded, and dead code
         removed. Pinned to jax 0.12.1: jaxpr internals are not a stable API.
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import jax
import jax.extend.core
from jax._src import core
from jax._src.interpreters import partial_eval as pe

INLINE = {"jit", "pjit", "custom_jvp_call", "custom_vjp_call", "closed_call", "core_call"}
CONTROL = {"scan": ("jaxpr",), "cond": ("branches",), "while": ("cond_jaxpr", "body_jaxpr")}
PLATFORM = "cpu"   # which branch platform_index folds to: the generic one that jax-js mirrors


def _sub(params):
    for name in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if name in params:
            j = params[name]
            return (j.jaxpr, j.consts) if hasattr(j, "consts") else (j, ())
    raise KeyError(f"no sub-jaxpr in {sorted(params)}")


def _eval(jaxpr, consts, args):
    env = {}

    def read(v):
        return v.val if isinstance(v, core.Literal) else env[v]

    for v, c in zip(jaxpr.constvars, consts):
        env[v] = c
    for v, a in zip(jaxpr.invars, args):
        env[v] = a
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        invals = [read(v) for v in eqn.invars]
        if name in INLINE:
            sub, subconsts = _sub(eqn.params)
            outs = _eval(sub, subconsts, invals)
        elif name == "custom_linear_solve":
            # forward value only: the solve jaxpr applied to b (the trailing operands)
            # operands = matvec consts, vecmat consts, solve consts, transpose_solve consts, b
            solve = eqn.params["jaxprs"].solve
            lens = eqn.params["const_lengths"]
            start = lens.matvec + lens.vecmat
            solve_consts = invals[start:start + lens.solve]
            b = invals[sum(lens):]
            outs = _eval(solve.jaxpr, solve.consts, list(solve_consts) + list(b))
        elif name == "platform_index":
            platforms = eqn.params["platforms"]
            idx = next((i for i, ps in enumerate(platforms) if ps is None or PLATFORM in ps), len(platforms) - 1)
            outs = [jax.numpy.int32(idx)]
        elif name in CONTROL:
            params = dict(eqn.params)
            for key in CONTROL[name]:
                params[key] = (tuple(_normalize_closed(b) for b in params[key]) if isinstance(params[key], tuple)
                               else _normalize_closed(params[key]))
            outs = eqn.primitive.bind(*invals, **params)
            if not eqn.primitive.multiple_results:
                outs = [outs]
        else:
            outs = eqn.primitive.bind(*invals, **eqn.params)
            if not eqn.primitive.multiple_results:
                outs = [outs]
        for v, o in zip(eqn.outvars, outs):
            env[v] = o
    return [read(v) for v in jaxpr.outvars]


def _normalize_closed(closed):
    """Same in/out signature; consts stay closed over (scan/cond/while keep their operand counts)."""
    jaxpr, consts = closed.jaxpr, closed.consts
    avals = [v.aval for v in jaxpr.invars]
    return jax.make_jaxpr(lambda *a: _eval(jaxpr, consts, a))(*[jax.ShapeDtypeStruct(a.shape, a.dtype) for a in avals])


def normalize(closed):
    """ClosedJaxpr -> ClosedJaxpr in the translator's subset."""
    lo = pe.lower_jaxpr2(closed.jaxpr)
    return _normalize_closed(jax.extend.core.ClosedJaxpr(lo, closed.consts))
