# WebGPU kernel timings on the Quadro T1000 Max-Q

The WebGPU bundle now tiles convolutions and their gradients as sums of products.
It hoists gather address calculations out of the tile loop when possible, prefetches
the next tile, and stages one operand as `vec4<f32>` for 32 × 128 × 8 tiles.
The bundle also adds workgroup reductions for long reductions with few outputs,
uses unsigned division only for indices proved nonnegative, and caches FFT
permutations and twiddle factors.

## 128 px sampler replay

The benchmark used the same recorded state for both backends, with two chains,
80 steps, segmented execution, and `ACCURATE_MATH=1`. Each timed sample followed
a full replay warm-up in the same process. The GPU was a Quadro T1000 Max-Q
(4 GiB, NVIDIA driver 595.99.02). WebGPU used Dawn 0.6.2 via Vulkan on Node 24.23.0.
Profiling was off for these wall-time measurements.

| Comparison | Baseline | Updated | Wall time saved |
|---|---:|---:|---:|
| Hoisting, prefetch, split reductions, unsigned indexing, and FFT tables enabled together | 61.28 s | 59.89 s | 2.3% |
| Vectorized convolution staging added on top | 63.15 s | 60.77 s | 3.8% |

Each row is a separate pair of timed runs. The second baseline already includes
the optimizations in the first row. In the vectorization pair, all recorded
log densities, step sizes, probe ratios, re-noise acceptance values, and
final-position errors against Python matched exactly. The earlier PTX benchmark
for the same replay had a median of 47.13 s across three warm runs.
[Replay setup and PTX reference timings](https://github.com/exergy-connect/novamac-dcp/blob/608cdc9/js/ptx/README.md#webgpu-vs-ptx-on-the-quadro-t1000-max-q)

## Timed GPU kernels

The convolution used FP32 inputs of shape `[2, 32, 128, 128]` and weights of
shape `[32, 32, 3, 3]`, with stride 1 and SAME padding. The gradient tests
used a fixed output cotangent. Times below are GPU time per operation from
Dawn timestamps and CUDA events. WebGPU control and PTX are medians from two
seven-batch runs of 60 operations per batch. The vectorized prototype is the
median of seven batches, with a fresh scalar control in the same session.

| Operation | WebGPU control | WebGPU vector prototype | PTX |
|---|---:|---:|---:|
| Forward convolution | 0.782 ms | 0.559 ms | 0.661 ms |
| Input gradient | 0.835 ms | 0.609 ms | 0.722 ms |
| Weight gradient | 2.451 ms | | 3.315 ms |

The vectorized forward and input-gradient outputs matched the scalar WGSL
path bit for bit, including a separate partial-tile test with 31 channels and
127 px inputs. The long strided FP32 sum over a `[65537, 16]` array on axis 0
went from 950 µs to 158 µs in a separate dispatch-and-readback benchmark.
For a 97-point FFT, the maximum absolute error divided by the largest
float64 reference magnitude fell from `1.3e-5` to `3.0e-7`. Unsigned index
arithmetic had no clear wall-time effect in the replay.

The measurements used the
[WebGPU/PTX benchmark branch at dc8a436](https://github.com/exergy-connect/novamac-dcp/tree/dc8a4360d98ce15f6bce28561f04e63a42f5865d).
To repeat the vectorization comparison, use that branch and follow the replay
commands in its PTX README. For the scalar control, preload a Node script
containing `globalThis.__jaxConvVector = false` with `node -r`. Use the same
Dawn addon, Vulkan adapter, and replay for both samples.
