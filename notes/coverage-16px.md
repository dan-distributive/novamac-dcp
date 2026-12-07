81 distinct primitives: 41 direct, 27 compose, 4 inline, 3 host, 5 pair, 1 missing

| JAX primitive | eqns traced | status | jax-js | note |
|---|---|---|---|---|
| `broadcast_in_dim` | 37292 | direct | broadcast |  |
| `mul` | 27043 | direct | mul |  |
| `reshape` | 19180 | direct | reshape |  |
| `div` | 11139 | compose | mul+reciprocal | float; idiv for ints |
| `add` | 10201 | direct | add |  |
| `jit` | 9801 | inline | translate sub-jaxpr | pjit nesting |
| `reduce_sum` | 9255 | direct | reduce |  |
| `add_any` | 9195 | direct | add |  |
| `select_n` | 8943 | direct | where | n-way select: nested where |
| `sub` | 7217 | compose | add+neg |  |
| `slice` | 6479 | direct | shrink | strides? |
| `convert_element_type` | 5932 | direct | cast |  |
| `squeeze` | 4350 | compose | reshape |  |
| `neg` | 3701 | direct | neg |  |
| `transpose` | 3337 | direct | transpose |  |
| `pad` | 3176 | direct | pad | negative/interior padding? |
| `conv_general_dilated` | 2526 | direct | conv | dimension_numbers, feature_group_count, lhs_dilation |
| `eq` | 2379 | direct | equal |  |
| `gt` | 1863 | compose | less (swapped) |  |
| `lt` | 1690 | direct | less |  |
| `scatter-add` | 1596 | direct | scatter | no float atomics in WGSL: check jax-js strategy |
| `gather` | 1518 | direct | gather | jax-js gather is numpy-style: general dimension_numbers need a lowering |
| `concatenate` | 1273 | direct | concatenate |  |
| `integer_pow` | 1150 | compose | mul chain |  |
| `rev` | 1144 | direct | flip |  |
| `max` | 1113 | direct | max |  |
| `ne` | 968 | direct | not_equal |  |
| `and` | 946 | compose | bool mul / bit ops |  |
| `logistic` | 924 | compose | 1/(1+exp(-x)) |  |
| `square` | 900 | compose | mul |  |
| `sqrt` | 771 | direct | sqrt |  |
| `rsqrt` | 616 | compose | reciprocal(sqrt) |  |
| `unstack` | 608 | compose | split+reshape |  |
| `stack` | 607 | compose | reshape+concatenate |  |
| `dot_general` | 562 | direct | dot | batch/contract dims via transpose+reshape |
| `abs` | 547 | compose | where(x<0,-x,x) |  |
| `log` | 530 | direct | log |  |
| `iota` | 490 | compose | arange |  |
| `stop_gradient` | 448 | direct | stop_gradient |  |
| `exp` | 442 | direct | exp |  |
| `pow` | 413 | compose | exp(y*log x) | negative bases |
| `or` | 390 | compose | bool max / bit ops |  |
| `min` | 349 | direct | min |  |
| `split` | 324 | direct | split |  |
| `ge` | 322 | compose | less_equal (swapped) |  |
| `le` | 320 | direct | less_equal |  |
| `sign` | 284 | compose | where/compare |  |
| `fft` | 276 | pair | fft on (real, imag) | jax-js has no complex dtype |
| `sin` | 218 | direct | sin |  |
| `cos` | 218 | direct | cos |  |
| `custom_jvp_call` | 218 | inline | call_jaxpr | forward only: derivatives already traced |
| `rem` | 200 | direct | mod | check sign convention (C fmod vs Python %) |
| `dynamic_update_slice` | 174 | compose | scatter / pad+where | runtime offsets |
| `floor` | 168 | direct | floor |  |
| `atan2` | 168 | compose | atan+where |  |
| `triangular_solve` | 157 | direct | triangular_solve | left_side/transpose_a/unit_diagonal flags |
| `scatter` | 141 | direct | scatter | dimension_numbers as gather |
| `conj` | 102 | pair | neg .imag |  |
| `copy` | 64 | compose | identity |  |
| `not` | 62 | compose | equal(x,false) |  |
| `dynamic_slice` | 48 | compose | gather | runtime offsets |
| `is_finite` | 39 | compose | compare |  |
| `lu` | 38 | direct | lu | pivots + permutation outputs |
| `custom_linear_solve` | 38 | inline | solve_jaxpr |  |
| `sort` | 38 | direct | sort | multi-operand sort (argsort) |
| `real` | 31 | pair | take .real |  |
| `imag` | 31 | pair | take .imag |  |
| `complex` | 31 | pair | make pair |  |
| `call_hi_primitive` | 27 | inline | ? | jax 0.12 hijax: see research |
| `random_bits` | 18 | direct | random_bits | threefry bit-parity to verify |
| `shift_right_logical` | 18 | direct | bit_shift |  |
| `bitcast_convert_type` | 18 | direct | bitcast |  |
| `random_split` | 14 | compose | threefry on key | key layout to verify |
| `expm1` | 11 | compose | exp-1 | loses precision near 0 |
| `erf_inv` | 10 | missing |  | needs a polynomial (Giles 2010), as XLA does |
| `scan` | 9 | host | JS loop around jitted body | carry + stacked outputs |
| `reduce_and` | 8 | compose | reduce min on bool |  |
| `round` | 4 | compose | floor(x+0.5) w/ ties | rounding mode param |
| `platform_index` | 1 | host | constant (gpu or cpu branch) | resolve at translation time |
| `cond` | 1 | host | JS branch, or both + where | branch index usually a traced value |
| `cholesky` | 1 | direct | cholesky |  |
