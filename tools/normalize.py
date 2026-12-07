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
from jax._src.random import prng


class RawKey:
    """A typed PRNG key, carried as its uint32 base array while normalising."""

    def __init__(self, impl, base):
        self.impl, self.base = impl, base


def _random(eqn, invals):
    """Typed-key primitives -> JAX's own threefry implementation on raw uint32 keys."""
    name, p = eqn.primitive.name, eqn.params
    if name == "random_wrap":
        return [RawKey(p["impl"], invals[0])]
    if name == "random_unwrap":
        return [invals[0].base]
    if name == "random_seed":
        return [RawKey(p["impl"], prng.random_seed_impl_base(invals[0], impl=p["impl"]))]
    k = invals[0]
    nd = eqn.invars[0].aval.ndim
    if name == "random_split":
        return [RawKey(k.impl, prng.random_split_impl_base(k.impl, k.base, nd, shape=p["shape"]))]
    if name == "random_bits":
        out = prng.random_bits_impl_base(k.impl, k.base, nd, bit_width=p["bit_width"], shape=p["shape"],
                                         num_streams=p.get("num_streams", 1))
        return list(out) if isinstance(out, (list, tuple)) else [out]
    if name == "random_fold_in":
        return [RawKey(k.impl, prng.random_fold_in_impl_base(k.impl, k.base, invals[1], eqn.invars[0].aval.shape))]
    raise NotImplementedError(name)


def _key_structural(eqn, invals):
    """Shape ops on key arrays act on the base array, which has one extra trailing dim (the key words)."""
    name, p = eqn.primitive.name, dict(eqn.params)
    keys = [x for x in invals if isinstance(x, RawKey)]
    impl = keys[0].impl
    base = [x.base if isinstance(x, RawKey) else x for x in invals]
    kw = int(keys[0].base.shape[-1])
    if name == "reshape":
        p["new_sizes"] = tuple(p["new_sizes"]) + (kw,)
        p["dimensions"] = None
    elif name == "broadcast_in_dim":
        p["shape"] = tuple(p["shape"]) + (kw,)
        p["broadcast_dimensions"] = tuple(p["broadcast_dimensions"]) + (len(p["shape"]) - 1,)
    elif name == "slice":
        p["start_indices"] = tuple(p["start_indices"]) + (0,)
        p["limit_indices"] = tuple(p["limit_indices"]) + (kw,)
        if p.get("strides") is not None:
            p["strides"] = tuple(p["strides"]) + (1,)
    elif name not in ("unstack", "squeeze", "concatenate", "copy", "copy_p", "select_n"):
        raise NotImplementedError(f"typed PRNG key reaches {name}")
    if name == "select_n" and base[0].ndim:
        # predicate has the key array's shape: give it the trailing key-word dim too
        shape = tuple(base[1].shape)
        base[0] = jax.lax.broadcast_in_dim(base[0], shape, tuple(range(len(shape) - 1)))
    outs = eqn.primitive.bind(*base, **p)
    outs = outs if eqn.primitive.multiple_results else [outs]
    return [RawKey(impl, o) for o in outs]


RANDOM = {"random_wrap", "random_unwrap", "random_seed", "random_split", "random_bits", "random_fold_in"}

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
        if name in RANDOM:
            outs = _random(eqn, invals)
            for v, o in zip(eqn.outvars, outs):
                env[v] = o
            continue
        if name not in INLINE and any(isinstance(x, RawKey) for x in invals):
            outs = _key_structural(eqn, invals)
            for v, o in zip(eqn.outvars, outs):
                env[v] = o
            continue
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


def _has_inline(jaxpr):
    for e in jaxpr.eqns:
        if e.primitive.name in INLINE or e.primitive.name == "custom_linear_solve":
            return True
        for v in e.params.values():
            subs = v if isinstance(v, (list, tuple)) else [v]
            for x in subs:
                j = getattr(x, "jaxpr", x)
                if hasattr(j, "eqns") and _has_inline(j):
                    return True
    return False


def normalize(closed, max_passes=4):
    """ClosedJaxpr -> ClosedJaxpr in the translator's subset. Repeats while a pass leaves wrappers
    behind (JAX's own threefry functions are jitted, so lowering typed keys re-introduces jit)."""
    lo = pe.lower_jaxpr2(closed.jaxpr)
    out = _normalize_closed(jax.extend.core.ClosedJaxpr(lo, closed.consts))
    for _ in range(max_passes - 1):
        if not _has_inline(out.jaxpr):
            break
        out = _normalize_closed(out)
    return out
