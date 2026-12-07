# float32 division is not correctly rounded

**Project:** jax-js. Draft, not filed.

`np.divide` on float32 computes `a * (1/b)` (two roundings), so results differ from IEEE division (and
from XLA, numpy, PyTorch) by up to 1 ULP on a large share of inputs. On wasm, one float64 division
rounded to float32 is correctly rounded for float32 operands (53 >= 2*24 + 2).

Ask: emit a true division (wasm `f32.div`, WGSL `/`) instead of the reciprocal multiply.
Workaround in novamac-dcp: accurate-math.js divides in float64 on wasm.
