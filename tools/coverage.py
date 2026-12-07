"""
@file    coverage.py
         Maps every JAX primitive found by dep_trace.py onto jax-js: direct (one jax-js primitive),
         compose (a few jax-js ops), inline (translator expands the sub-jaxpr), host (translator
         emits a JS loop or branch), pair (complex lowered to real/imag pairs) or missing. The map
         is the reusable asset: grow it once per primitive, every later onboarding gets it free.
@author  Dan Desjardins, with Claude
@date    2026-12-07

Usage: python coverage.py <trace.json> [out.md]
"""

import json
import sys

# status, jax-js target, note
MAP = {
    "add": ("direct", "add", ""), "add_any": ("direct", "add", ""), "mul": ("direct", "mul", ""),
    "neg": ("direct", "neg", ""), "max": ("direct", "max", ""), "min": ("direct", "min", ""),
    "sub": ("compose", "add+neg", ""), "div": ("compose", "mul+reciprocal", "float; idiv for ints"),
    "rem": ("direct", "mod", "check sign convention (C fmod vs Python %)"),
    "floor": ("direct", "floor", ""), "round": ("compose", "floor(x+0.5) w/ ties", "rounding mode param"),
    "sign": ("compose", "where/compare", ""), "abs": ("compose", "where(x<0,-x,x)", ""),
    "exp": ("direct", "exp", ""), "log": ("direct", "log", ""), "sin": ("direct", "sin", ""),
    "cos": ("direct", "cos", ""), "sqrt": ("direct", "sqrt", ""), "rsqrt": ("compose", "reciprocal(sqrt)", ""),
    "expm1": ("compose", "exp-1", "loses precision near 0"), "logistic": ("compose", "1/(1+exp(-x))", ""),
    "integer_pow": ("compose", "mul chain", ""), "square": ("compose", "mul", ""),
    "pow": ("compose", "exp(y*log x)", "negative bases"), "atan2": ("compose", "atan+where", ""),
    "erf_inv": ("missing", "", "needs a polynomial (Giles 2010), as XLA does"),
    "is_finite": ("compose", "compare", "unreliable on WebGPU (NaN/inf may be assumed absent)"),
    "lt_to": ("compose", "less + NaN ordering", "total-order compare (sort keys)"),
    "eq": ("direct", "equal", ""), "ne": ("direct", "not_equal", ""), "lt": ("direct", "less", ""),
    "le": ("direct", "less_equal", ""), "gt": ("compose", "less (swapped)", ""),
    "ge": ("compose", "less_equal (swapped)", ""),
    "and": ("compose", "bool mul / bit ops", ""), "or": ("compose", "bool max / bit ops", ""),
    "not": ("compose", "equal(x,false)", ""),
    "select_n": ("direct", "where", "n-way select: nested where"),
    "convert_element_type": ("direct", "cast", ""), "bitcast_convert_type": ("direct", "bitcast", ""),
    "shift_right_logical": ("direct", "bit_shift", ""), "copy": ("compose", "identity", ""),
    "stop_gradient": ("direct", "stop_gradient", ""),
    "broadcast_in_dim": ("direct", "broadcast", ""), "reshape": ("direct", "reshape", ""),
    "squeeze": ("compose", "reshape", ""), "transpose": ("direct", "transpose", ""),
    "rev": ("direct", "flip", ""), "pad": ("direct", "pad", "negative/interior padding?"),
    "slice": ("direct", "shrink", "strides?"), "concatenate": ("direct", "concatenate", ""),
    "split": ("direct", "split", ""), "stack": ("compose", "reshape+concatenate", ""),
    "unstack": ("compose", "split+reshape", ""), "iota": ("compose", "arange", ""),
    "dynamic_slice": ("compose", "gather", "runtime offsets"),
    "dynamic_update_slice": ("compose", "scatter / pad+where", "runtime offsets"),
    "gather": ("direct", "gather", "jax-js gather is numpy-style: general dimension_numbers need a lowering"),
    "scatter": ("direct", "scatter", "dimension_numbers as gather"),
    "scatter-add": ("direct", "scatter", "no float atomics in WGSL: check jax-js strategy"),
    "reduce_sum": ("direct", "reduce", ""), "reduce_max": ("direct", "reduce", ""),
    "reduce_min": ("direct", "reduce", ""), "reduce_and": ("compose", "reduce min on bool", ""),
    "dot_general": ("direct", "dot", "batch/contract dims via transpose+reshape"),
    "conv_general_dilated": ("direct", "conv", "dimension_numbers, feature_group_count, lhs_dilation"),
    "sort": ("direct", "sort", "multi-operand sort (argsort)"),
    "cholesky": ("direct", "cholesky", ""), "lu": ("direct", "lu", "pivots + permutation outputs"),
    "triangular_solve": ("direct", "triangular_solve", "left_side/transpose_a/unit_diagonal flags"),
    "fft": ("pair", "fft on (real, imag)", "jax-js has no complex dtype"),
    "complex": ("pair", "make pair", ""), "real": ("pair", "take .real", ""), "imag": ("pair", "take .imag", ""),
    "conj": ("pair", "neg .imag", ""),
    "random_bits": ("direct", "random_bits", "threefry bit-parity to verify"),
    "random_split": ("compose", "threefry on key", "key layout to verify"),
    "jit": ("inline", "translate sub-jaxpr", "pjit nesting"),
    "custom_jvp_call": ("inline", "call_jaxpr", "forward only: derivatives already traced"),
    "custom_vjp_call": ("inline", "call_jaxpr", ""),
    "custom_linear_solve": ("inline", "solve_jaxpr", ""),
    "call_hi_primitive": ("inline", "lower_jaxpr2", "jax 0.12 hijax; removed by normalize.py"),
    "platform_index": ("host", "constant (gpu or cpu branch)", "resolve at translation time"),
    "cond": ("host", "JS branch, or both + where", "branch index usually a traced value"),
    "while": ("host", "JS loop around jitted body", ""),
    "scan": ("host", "JS loop around jitted body", "carry + stacked outputs"),
}


def main(trace_path, out_path=None):
    d = json.load(open(trace_path))
    prims = d.get("normalized_primitives") or d["all_primitives"]
    rows, tally = [], {}
    for p, n in prims.items():
        status, target, note = MAP.get(p, ("unknown", "", "not in map yet"))
        tally[status] = tally.get(status, 0) + 1
        rows.append(f"| `{p}` | {n} | {status} | {target} | {note} |")
    order = ["direct", "compose", "inline", "host", "pair", "missing", "unknown"]
    summary = ", ".join(f"{tally[s]} {s}" for s in order if s in tally)
    text = (f"{len(prims)} distinct primitives: {summary}\n\n"
            "| JAX primitive | eqns traced | status | jax-js | note |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    if out_path:
        open(out_path, "w").write(text)
    print(text.splitlines()[0])


if __name__ == "__main__":
    main(*sys.argv[1:])
