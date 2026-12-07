75 distinct primitives: 40 direct, 27 compose, 2 host, 5 pair, 1 missing

| JAX primitive | eqns traced | status | jax-js | note |
|---|---|---|---|---|
| `broadcast_in_dim` | 32387 | direct | broadcast |  |
| `mul` | 24585 | direct | mul |  |
| `reshape` | 18548 | direct | reshape |  |
| `div` | 9875 | compose | mul+reciprocal | float; idiv for ints |
| `reduce_sum` | 8957 | direct | reduce |  |
| `add` | 8938 | direct | add |  |
| `add_any` | 8744 | direct | add |  |
| `select_n` | 6901 | direct | where | n-way select: nested where |
| `sub` | 6453 | compose | add+neg |  |
| `slice` | 5255 | direct | shrink | strides? |
| `neg` | 3461 | direct | neg |  |
| `squeeze` | 3200 | compose | reshape |  |
| `pad` | 2904 | direct | pad | negative/interior padding? |
| `conv_general_dilated` | 2520 | direct | conv | dimension_numbers, feature_group_count, lhs_dilation |
| `transpose` | 1987 | direct | transpose |  |
| `eq` | 1777 | direct | equal |  |
| `gt` | 1673 | compose | less (swapped) |  |
| `convert_element_type` | 1466 | direct | cast |  |
| `gather` | 1407 | direct | gather | jax-js gather is numpy-style: general dimension_numbers need a lowering |
| `scatter-add` | 1244 | direct | scatter | no float atomics in WGSL: check jax-js strategy |
| `lt` | 1188 | direct | less |  |
| `concatenate` | 1185 | direct | concatenate |  |
| `rev` | 1138 | direct | flip |  |
| `max` | 1017 | direct | max |  |
| `integer_pow` | 969 | compose | mul chain |  |
| `logistic` | 924 | compose | 1/(1+exp(-x)) |  |
| `square` | 740 | compose | mul |  |
| `ne` | 638 | direct | not_equal |  |
| `rsqrt` | 616 | compose | reciprocal(sqrt) |  |
| `and` | 572 | compose | bool mul / bit ops |  |
| `stack` | 536 | compose | reshape+concatenate |  |
| `unstack` | 501 | compose | split+reshape |  |
| `dot_general` | 461 | direct | dot | batch/contract dims via transpose+reshape |
| `sqrt` | 461 | direct | sqrt |  |
| `exp` | 425 | direct | exp |  |
| `log` | 414 | direct | log |  |
| `iota` | 406 | compose | arange |  |
| `stop_gradient` | 384 | direct | stop_gradient |  |
| `abs` | 371 | compose | where(x<0,-x,x) |  |
| `min` | 333 | direct | min |  |
| `split` | 316 | direct | split |  |
| `pow` | 315 | compose | exp(y*log x) | negative bases |
| `or` | 264 | compose | bool max / bit ops |  |
| `fft` | 256 | pair | fft on (real, imag) | jax-js has no complex dtype |
| `le` | 240 | direct | less_equal |  |
| `ge` | 226 | compose | less_equal (swapped) |  |
| `sin` | 214 | direct | sin |  |
| `cos` | 214 | direct | cos |  |
| `floor` | 164 | direct | floor |  |
| `dynamic_update_slice` | 162 | compose | scatter / pad+where | runtime offsets |
| `scatter` | 141 | direct | scatter | dimension_numbers as gather |
| `sign` | 124 | compose | where/compare |  |
| `rem` | 104 | direct | mod | check sign convention (C fmod vs Python %) |
| `conj` | 96 | pair | neg .imag |  |
| `triangular_solve` | 81 | direct | triangular_solve | left_side/transpose_a/unit_diagonal flags |
| `atan2` | 76 | compose | atan+where |  |
| `is_finite` | 39 | compose | compare | unreliable on WebGPU (NaN/inf may be assumed absent) |
| `lu` | 38 | direct | lu | pivots + permutation outputs |
| `not` | 30 | compose | equal(x,false) |  |
| `real` | 29 | pair | take .real |  |
| `imag` | 29 | pair | take .imag |  |
| `complex` | 29 | pair | make pair |  |
| `scan` | 20 | host | JS loop around jitted body | carry + stacked outputs |
| `dynamic_slice` | 19 | compose | gather | runtime offsets |
| `random_bits` | 18 | direct | random_bits | threefry bit-parity to verify |
| `shift_right_logical` | 18 | direct | bit_shift |  |
| `bitcast_convert_type` | 18 | direct | bitcast |  |
| `random_split` | 14 | compose | threefry on key | key layout to verify |
| `lt_to` | 11 | compose | less + NaN ordering | total-order compare (sort keys) |
| `expm1` | 11 | compose | exp-1 | loses precision near 0 |
| `erf_inv` | 10 | missing |  | needs a polynomial (Giles 2010), as XLA does |
| `reduce_and` | 8 | compose | reduce min on bool |  |
| `round` | 4 | compose | floor(x+0.5) w/ ties | rounding mode param |
| `cond` | 1 | host | JS branch, or both + where | branch index usually a traced value |
| `cholesky` | 1 | direct | cholesky |  |
