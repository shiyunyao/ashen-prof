# AD102 ISA audit

83,464 native sm_89 instructions, 100.00% recognized

Counts are static observations, including cache/binary duplicates.
The sm_86 compatibility sample is excluded from the native coverage ratio.

| Source | Arch | Functions sampled | Instructions | Recognized |
|---|---|---:|---:|---:|
| `microbench/gate0_smoke_kernels` | sm_89 | 1 | 272 | 100.00% |
| `microbench/v9_ad102_bench` | sm_89 | 71 | 11480 | 100.00% |
| `workloads/sota_cutlass_gemm` | sm_89 | 1 | 1864 | 100.00% |
| `workloads/sota_marlin_w4a16` | sm_89 | 11 | 23152 | 100.00% |
| `fast_profiler/cache_v6_1/qwen14b_decode_v5.sass` | sm_89 | 12 | 2352 | 100.00% |
| `fast_profiler/cache_v6_1/qwen7b_decode.sass` | sm_89 | 12 | 2360 | 100.00% |
| `fast_profiler/cache_v6_1/workloads.sass` | sm_89 | 12 | 3408 | 100.00% |
| `fast_profiler/cache_sota_blind/cutlass.sass` | sm_89 | 1 | 1864 | 100.00% |
| `fast_profiler/cache_sota_blind/flash_attn2.sass` | sm_86 | 1 | 2000 | 100.00% |
| `fast_profiler/cache_sota_blind/marlin.sass` | sm_89 | 11 | 23152 | 100.00% |
| `/usr/local/cuda/lib64/libcublasLt.so` | sm_89 | 26 | 11656 | 100.00% |
| `/usr/local/cuda/lib64/libcufft.so` | sm_89 | 9 | 1904 | 100.00% |

Unsupported opcodes (all sources): `{}`
