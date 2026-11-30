# V9 OOD generalization / 泛化盲测

Freeze UTC: 2026-11-30T05:35:10.012590+00:00 · GPU 0: {'name': 'NVIDIA GeForce RTX 4090', 'uuid': 'GPU-decb4abd-66dc-4c44-be21-0f8df611ce89', 'driver': '615.71.09'}

Only launch 0 inside the measured window is scored. 仅比较窗口内第一个核函数；拒绝项不计入误差。

## Cycle accuracy / 周期精度

APE is relative to NCU cycles; P90 uses linear interpolation; factor = max(P/T,T/P). 覆盖率分母包含该域所有可预测样本；最后三列为数量。Missing v8.1 manifests are not imputed.

| Domain | Model | Coverage | Median APE % | Mean APE % | P90 % | Max % | GeoMean factor | ±15% | ±25% | >2× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | v9 | 22/22 | 35.410 | 42.096 | 82.025 | 150.609 | 1.497 | 5 | 9 | 3 |
| overall | v9_static | 22/22 | 86.798 | 257.840 | 941.947 | 2049.174 | 6.407 | 0 | 1 | 16 |
| overall | v8_1 | 4/22 | 66.777 | 70.356 | 120.419 | 134.079 | 2.550 | 1 | 1 | 2 |
| mainstream | v9 | 9/9 | 36.891 | 34.584 | 52.190 | 56.986 | 1.353 | 2 | 3 | 0 |
| mainstream | v9_static | 9/9 | 79.293 | 300.398 | 1020.980 | 1042.994 | 4.195 | 0 | 0 | 6 |
| mainstream | v8_1 | 3/9 | 45.010 | 64.294 | 116.265 | 134.079 | 1.692 | 1 | 1 | 1 |
| hard_irregular | v9 | 7/7 | 24.247 | 31.541 | 59.852 | 82.634 | 1.628 | 2 | 4 | 1 |
| hard_irregular | v9_static | 7/7 | 89.889 | 360.985 | 879.613 | 2049.174 | 13.062 | 0 | 0 | 5 |
| hard_irregular | v8_1 | 1/7 | 88.543 | 88.543 | 88.543 | 88.543 | 8.729 | 0 | 0 | 1 |
| closed_modern | v9 | 6/6 | 55.238 | 65.681 | 129.248 | 150.609 | 1.579 | 1 | 2 | 2 |
| closed_modern | v9_static | 6/6 | 81.480 | 73.668 | 91.923 | 92.259 | 5.269 | 0 | 1 | 5 |
| closed_modern | v8_1 | 0/6 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Anti-cancellation / 分量误差

Signed errors do not cancel across components. L2 is a percentage-point difference; L1 counts only global/local LD/ST sectors. NCU 的最大停顿项与模型瓶颈并非同一物理量，不作因果判断。The CSV retains both raw counts and absolute-unit deltas when a reference is zero.

| Case | Cycles Δ% | Warp inst Δ% | DRAM Δ% | L2 Δpp | L1 sectors Δ% | Model bottleneck | Top measured stall | Stall % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ood_01_stencil2d | 16.961 | 0.161 | N/A | -6.826 | 0.000 | lsu | long_scoreboard | 27.040 |
| ood_02_dw_conv2d | 50.991 | 0.000 | 11.169 | -65.170 | 0.047 | dram_bw | long_scoreboard | 86.680 |
| ood_03_implicit_gemm_conv2d | 56.986 | 0.000 | N/A | -0.020 | -0.031 | lsu | mio_throttle | 48.710 |
| ood_04_hist_shared | -14.249 | 0.000 | 2864.480 | -0.043 | 33.333 | atomic_global | long_scoreboard | 91.230 |
| ood_05_hist_global_hotspot | -82.634 | 0.000 | 4380.468 | -0.030 | 136.016 | atomic_global | long_scoreboard | 58.520 |
| ood_06_blelloch_scan | -28.601 | 0.000 | N/A | -0.040 | 0.000 | lsu | barrier | 40.870 |
| ood_07_bitonic_sort | 45.483 | 0.000 | N/A | 0.050 | 0.000 | lsu | barrier | 34.260 |
| ood_08_csr_spmv_powerlaw | -44.663 | 14.392 | N/A | 0.132 | 299.297 | l2_bw | long_scoreboard | 61.880 |
| ood_09_random_gather_l2spill | -39.385 | 0.000 | 2.640 | -21.380 | -0.005 | dram_bw | long_scoreboard | 81.610 |
| ood_10_fp64_nbody | -11.586 | 0.000 | N/A | 0.210 | 1.132 | compute | short_scoreboard | 93.430 |
| ood_11_sfu_blackscholes | -11.334 | 0.000 | 2259.296 | -0.020 | 0.000 | compute | not_selected | 49.790 |
| ood_12_dp4a_gemm | 49.757 | 0.000 | N/A | -0.200 | 1.852 | lsu | mio_throttle | 54.610 |
| ood_13_bf16_wmma_tallskinny | 36.891 | 0.000 | N/A | -0.040 | 0.000 | tail_wave_loss | long_scoreboard | 92.080 |
| ood_14_reg_spill_local | 17.636 | 0.000 | -99.982 | 0.100 | -75.690 | lsu | lg_throttle | 54.330 |
| ood_15_mandelbrot_div | -24.247 | 1.005 | N/A | 0.020 | 223.270 | compute | not_selected | 49.100 |
| ood_16_small_grid_latency | 0.634 | 0.000 | 1369.310 | -0.056 | 0.000 | latency_exposed | long_scoreboard | 95.290 |
| ood_17_cutlass_imma_rect | 33.930 | 0.000 | N/A | -0.030 | 0.000 | l2_bw | math_pipe_throttle | 45.560 |
| ood_18_cublas_rect_gemm | 150.609 | 0.000 | 495.464 | -0.030 | 1.488 | compute | math_pipe_throttle | 61.190 |
| ood_19_cublas_batched_gemm | 107.887 | 0.000 | -99.128 | 0.350 | 10.000 | compute | math_pipe_throttle | 51.000 |
| ood_20_cufft_1d | -2.230 | 0.000 | -99.718 | 1.130 | -6.802 | l2_bw | mio_throttle | 25.550 |
| ood_21_triton_fused_adamw | 76.546 | 0.000 | 2.211 | -42.900 | 0.000 | dram_bw | lg_throttle | 37.720 |
| ood_22_triton_fused_ce | 22.882 | 0.000 | -8.118 | -0.620 | 0.000 | dram_bw | long_scoreboard | 84.270 |

## Clock and duration / 频率与时长

NCU ms = cycles / in-kernel Hz × 1000; event ms covers the uninstrumented whole call. SMI samples are outside the kernel. 时钟差异和回放开销不可仅凭这两个样本分离；多核调用不计算时长差。

| Case | Kernels in ROI | NCU MHz | Post-run SMI MHz | Clock Δ% | NCU ms | Event ms | Duration Δ% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ood_01_stencil2d | 1 | 2419.107 | 2565.000 | -5.688 | 0.020 | 0.023 | -14.364 |
| ood_02_dw_conv2d | 1 | 2514.075 | 2535.000 | -0.825 | 0.222 | 0.228 | -2.831 |
| ood_03_implicit_gemm_conv2d | 1 | 2526.664 | 2535.000 | -0.329 | 0.563 | 0.568 | -0.862 |
| ood_04_hist_shared | 1 | 2522.523 | 2535.000 | -0.492 | 0.043 | 0.047 | -8.560 |
| ood_05_hist_global_hotspot | 1 | 2534.790 | 2535.000 | -0.008 | 0.620 | 0.624 | -0.652 |
| ood_06_blelloch_scan | 1 | 2506.513 | 2535.000 | -1.124 | 0.038 | 0.045 | -15.527 |
| ood_07_bitonic_sort | 1 | 2455.989 | 2535.000 | -3.117 | 0.021 | 0.027 | -19.351 |
| ood_08_csr_spmv_powerlaw | 1 | 2508.757 | 2535.000 | -1.035 | 0.023 | 0.028 | -17.940 |
| ood_09_random_gather_l2spill | 1 | 2534.344 | 2535.000 | -0.026 | 1.007 | 1.007 | 0.010 |
| ood_10_fp64_nbody | 1 | 2534.976 | 2535.000 | -0.001 | 7.589 | 7.594 | -0.060 |
| ood_11_sfu_blackscholes | 1 | 2323.923 | 2535.000 | -8.326 | 0.024 | 0.027 | -8.413 |
| ood_12_dp4a_gemm | 1 | 2503.000 | 2535.000 | -1.262 | 0.103 | 0.106 | -3.185 |
| ood_13_bf16_wmma_tallskinny | 1 | 2496.573 | 2535.000 | -1.516 | 0.030 | 0.034 | -10.322 |
| ood_14_reg_spill_local | 1 | 2530.850 | 2535.000 | -0.164 | 0.617 | 0.604 | 2.071 |
| ood_15_mandelbrot_div | 1 | 2423.824 | 2535.000 | -4.386 | 0.032 | 0.036 | -10.357 |
| ood_16_small_grid_latency | 1 | 2531.728 | 2535.000 | -0.129 | 0.038 | 0.042 | -10.518 |
| ood_17_cutlass_imma_rect | 1 | 2410.122 | 2535.000 | -4.926 | 0.053 | 0.057 | -8.114 |
| ood_18_cublas_rect_gemm | 1 | 2503.872 | 2535.000 | -1.228 | 0.166 | 0.181 | -8.160 |
| ood_19_cublas_batched_gemm | 1 | 2474.888 | 2535.000 | -2.371 | 0.064 | 0.082 | -21.836 |
| ood_20_cufft_1d | 1 | 2419.162 | 2535.000 | -4.570 | 0.025 | 0.027 | -7.813 |
| ood_21_triton_fused_adamw | 1 | 2529.119 | 2535.000 | -0.232 | 0.250 | 0.313 | -20.104 |
| ood_22_triton_fused_ce | 1 | 2530.851 | 2535.000 | -0.164 | 0.154 | 0.215 | -28.229 |
| ood_23_persistent_queue | 1 | 2534.817 | 2535.000 | -0.007 | 0.562 | 1.148 | -51.072 |

Collection wall time / 采集耗时: 27.61 s (Step 1) + 198.11 s (Step 2) = 225.71 s; <180 s: MISS.
Uninstrumented calls outside 0.05–5 ms / 超出时长范围: ood_01_stencil2d, ood_04_hist_shared, ood_06_blelloch_scan, ood_07_bitonic_sort, ood_08_csr_spmv_powerlaw, ood_10_fp64_nbody, ood_11_sfu_blackscholes, ood_13_bf16_wmma_tallskinny, ood_15_mandelbrot_div, ood_16_small_grid_latency, ood_20_cufft_1d.

## Outliers / 异常样本

All dynamic v9 APE >25% are listed. 以下比较只描述观测偏差，不能单独证明根因。

- `ood_18_cublas_rect_gemm`: cycles +150.6%; largest relative count discrepancy: dram_bytes +495.5%. L2 -0.0 pp; model compute, measured math_pipe_throttle (61.2%).
- `ood_19_cublas_batched_gemm`: cycles +107.9%; largest relative count discrepancy: dram_bytes -99.1%. L2 +0.3 pp; model compute, measured math_pipe_throttle (51.0%).
- `ood_05_hist_global_hotspot`: cycles -82.6%; largest relative count discrepancy: dram_bytes +4380.5%. L2 -0.0 pp; model atomic_global, measured long_scoreboard (58.5%).
- `ood_21_triton_fused_adamw`: cycles +76.5%; largest relative count discrepancy: dram_bytes +2.2%. L2 -42.9 pp; model dram_bw, measured lg_throttle (37.7%).
- `ood_03_implicit_gemm_conv2d`: cycles +57.0%; largest relative count discrepancy: l1_sectors -0.0%. L2 -0.0 pp; model lsu, measured mio_throttle (48.7%).
- `ood_02_dw_conv2d`: cycles +51.0%; largest relative count discrepancy: dram_bytes +11.2%. L2 -65.2 pp; model dram_bw, measured long_scoreboard (86.7%).
- `ood_12_dp4a_gemm`: cycles +49.8%; largest relative count discrepancy: l1_sectors +1.9%. L2 -0.2 pp; model lsu, measured mio_throttle (54.6%).
- `ood_07_bitonic_sort`: cycles +45.5%; largest relative count discrepancy: warp_inst +0.0%. L2 +0.0 pp; model lsu, measured barrier (34.3%).
- `ood_08_csr_spmv_powerlaw`: cycles -44.7%; largest relative count discrepancy: l1_sectors +299.3%. L2 +0.1 pp; model l2_bw, measured long_scoreboard (61.9%).
- `ood_09_random_gather_l2spill`: cycles -39.4%; largest relative count discrepancy: dram_bytes +2.6%. L2 -21.4 pp; model dram_bw, measured long_scoreboard (81.6%).
- `ood_13_bf16_wmma_tallskinny`: cycles +36.9%; largest relative count discrepancy: warp_inst +0.0%. L2 -0.0 pp; model tail_wave_loss, measured long_scoreboard (92.1%).
- `ood_17_cutlass_imma_rect`: cycles +33.9%; largest relative count discrepancy: warp_inst +0.0%. L2 -0.0 pp; model l2_bw, measured math_pipe_throttle (45.6%).
- `ood_06_blelloch_scan`: cycles -28.6%; largest relative count discrepancy: warp_inst +0.0%. L2 -0.0 pp; model lsu, measured barrier (40.9%).

## Refusal and provenance / 拒绝与来源

`ood_23_persistent_queue`: validated; frozen SASS CFG contains a persistent queue loop; `status=unsupported`, `predicted_cycles=null`. 未启用强制预测。

- Frozen commit: `b5a7d4b`
- Manifest SHA-256: `e7e35395790301f7c5708b77999ef36045861ae90c2907e417579012b99318a3`
- Prediction SHA-256: `72e431d4e2b86136976ff74c245f7286d01abc1efa4e3be218b8d8ad663e9fe0`
- `fast_profiler/isa_sm89.py`: `1e0c870a08e4765bd36ed539496ba808f2e5a3920b311702fbe355c42d86346f`
- `fast_profiler/stage1_summary.py`: `abe9efea92ae9c753823009c42032cc22d83c9ee18320aebbd4c4f1f44f5808b`
- `fast_profiler/_v9_calibration.py`: `24ab791d519a17c86aa30fb6316d846964132b3e0601209f019be29cdbe261e7`
- `fast_profiler/_v9_schedule.py`: `542fe87354da29a336fc1bbee609ee2461165dd3b017998a2bb02b2340863d24`
- `fast_profiler/vprof_v9.py`: `9f2ee95d7c5492ed5f0d54b6b7f7fdcfd9bdfa4fe4efc60f7ecac346d6e2b51e`
- `nvbit_summary/build/nvbit_summary.so`: `71fc1ddd4d69446cd0b3544ef74acd9e00893682e37a527386caf2b94fea8a65`
- `results/hw_params_4090_v9.json`: `5c386e1f55dc983781a219e9e92f63a2f718be9a53797cdea65a54855a31eb65`
