# v9.1 Generalization / 泛化评估

## Part A — Strictly Untouched 8-Workload Frozen Blind Split / 冻结后首次盲测

Frozen v9.1 at `f65421a`; all eight passed uninstrumented reference validation. 八项均通过独立数值校验。

| Coverage | Median APE % | Mean APE % | P90 % | Max % | GeoMean factor | ±15% | ±25% | >2× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8/8 | 23.237 | 36.414 | 84.254 | 90.106 | 1.328 | 2 | 4 | 0 |

Signed component errors / 分量有符号误差。L2 is the hit-rate difference in percentage points; L1 counts global/local load/store sectors. N/A means zero reference; raw deltas are in the CSV.

| Case | Cycles Δ% | Warp inst Δ% | DRAM bytes Δ% | L2 Δpp | L1 sectors Δ% | Model bottleneck | NCU top stall | Stall % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blind_01_cublas_fp16_tall | 90.106 | 0.000 | N/A | -0.050 | 3.947 | l2_bw | math_pipe_throttle | 56.320 |
| blind_02_cublas_bf16_gemm | 25.024 | 0.000 | N/A | -0.030 | 5.556 | compute | math_pipe_throttle | 54.580 |
| blind_03_cutlass_bf16_gemm | 0.621 | 0.000 | N/A | -0.030 | 0.000 | compute | math_pipe_throttle | 75.220 |
| blind_04_triton_layernorm | 21.449 | 0.000 | 7.675 | -1.891 | 0.000 | dram_bw | long_scoreboard | 39.360 |
| blind_05_triton_softmax | 21.328 | 0.000 | -0.729 | -50.262 | 0.000 | dram_bw | long_scoreboard | 74.970 |
| blind_06_stencil3d | 81.747 | 0.000 | N/A | -0.050 | -0.906 | l2_bw | long_scoreboard | 61.570 |
| blind_07_fp64_matmul | -0.393 | 0.000 | N/A | 0.090 | 0.000 | compute | short_scoreboard | 40.770 |
| blind_08_spmv_ellpack | 50.644 | 0.000 | N/A | -0.040 | 0.000 | latency_exposed | long_scoreboard | 87.160 |

## Part B — Post-Diagnosis v9.0 → v9.1 on 23 Workloads / 诊断后对比

Not untouched blind: these cases informed diagnosis. 此组参与过诊断；不与 A 组合并。

| Domain | Model | Coverage | Median APE % | Mean APE % | P90 % | Max % | GeoMean factor | ±15% | ±25% | >2× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | v9_0 | 22/23 | 35.410 | 42.096 | 82.025 | 150.609 | 1.497 | 5 | 9 | 3 |
| overall | v9_1 | 22/23 | 24.241 | 29.115 | 49.144 | 82.594 | 1.417 | 7 | 12 | 1 |
| mainstream | v9_0 | 9/9 | 36.891 | 34.584 | 52.190 | 56.986 | 1.353 | 2 | 3 | 0 |
| mainstream | v9_1 | 9/9 | 30.899 | 27.579 | 44.727 | 48.783 | 1.347 | 3 | 4 | 0 |
| hard_irregular | v9_0 | 7/7 | 24.247 | 31.541 | 59.852 | 82.634 | 1.628 | 2 | 4 | 1 |
| hard_irregular | v9_1 | 7/7 | 24.338 | 33.008 | 62.548 | 82.594 | 1.673 | 2 | 4 | 1 |
| closed_modern | v9_0 | 6/6 | 55.238 | 65.681 | 129.248 | 150.609 | 1.579 | 1 | 2 | 2 |
| closed_modern | v9_1 | 6/6 | 23.535 | 26.876 | 46.774 | 68.533 | 1.260 | 2 | 4 | 0 |

| Case | NCU cycles | v9.0 cycles | v9.1 cycles | v9.0 APE % | v9.1 APE % | v9.1 status |
| --- | --- | --- | --- | --- | --- | --- |
| ood_01_stencil2d | 48459.550 | 56678.580 | 44480.597 | 16.961 | 8.211 | ok |
| ood_02_dw_conv2d | 557843.170 | 842295.281 | 829974.954 | 50.991 | 48.783 | ok |
| ood_03_implicit_gemm_conv2d | 1423340.420 | 2234441.881 | 801158.022 | 56.986 | 43.713 | ok |
| ood_04_hist_shared | 108650.110 | 93169.000 | 93169.000 | 14.249 | 14.249 | ok |
| ood_05_hist_global_hotspot | 1570434.200 | 272715.842 | 273354.885 | 82.634 | 82.594 | ok |
| ood_06_blelloch_scan | 95127.170 | 67920.286 | 58038.638 | 28.601 | 38.988 | ok |
| ood_07_bitonic_sort | 52735.000 | 76720.667 | 43832.696 | 45.483 | 16.881 | ok |
| ood_08_csr_spmv_powerlaw | 56918.670 | 31496.810 | 28923.729 | 44.663 | 49.184 | ok |
| ood_09_random_gather_l2spill | 2551294.140 | 1546466.629 | 1383751.426 | 39.385 | 45.763 | ok |
| ood_10_fp64_nbody | 19238640.860 | 17009678.214 | 17009674.110 | 11.586 | 11.586 | ok |
| ood_11_sfu_blackscholes | 56666.550 | 50243.942 | 49917.059 | 11.334 | 11.911 | ok |
| ood_12_dp4a_gemm | 258069.330 | 386478.142 | 178328.894 | 49.757 | 30.899 | ok |
| ood_13_bf16_wmma_tallskinny | 75656.160 | 103566.416 | 101816.517 | 36.891 | 34.578 | ok |
| ood_14_reg_spill_local | 1560704.530 | 1835945.549 | 1834383.040 | 17.636 | 17.536 | ok |
| ood_15_mandelbrot_div | 77872.620 | 58991.100 | 58919.593 | 24.247 | 24.338 | ok |
| ood_16_small_grid_latency | 95111.950 | 95714.653 | 95056.941 | 0.634 | 0.058 | ok |
| ood_17_cutlass_imma_rect | 126637.440 | 169605.367 | 157211.970 | 33.930 | 24.143 | ok |
| ood_18_cublas_rect_gemm | 416644.230 | 1044148.277 | 702182.978 | 150.609 | 68.533 | ok |
| ood_19_cublas_batched_gemm | 158472.000 | 329442.519 | 198113.426 | 107.887 | 25.015 | ok |
| ood_20_cufft_1d | 59375.920 | 58051.697 | 50989.430 | 2.230 | 14.124 | ok |
| ood_21_triton_fused_adamw | 633291.280 | 1118047.588 | 778489.891 | 76.546 | 22.928 | ok |
| ood_22_triton_fused_ce | 390601.480 | 479980.655 | 365172.691 | 22.882 | 6.510 | ok |
| ood_23_persistent_queue | 1423309.860 | N/A | N/A | N/A | N/A | unsupported |

`ood_23_persistent_queue`: CFG loop confirmed; unsupported, no cycle estimate. 持续队列按预期拒绝，不计入误差分母。

## Part C — Honest Residual Boundaries & SHA-256 Provenance / 局限与溯源

Eight fixed shapes on one warm RTX 4090 are not a population estimate. 单卡固定形状不能外推到其他架构、冷缓存或任意输入。Native references sample 130 outputs; Triton checks all outputs.

A small cycle error can hide large component errors. Top NCU stall among the collected metrics is not a causal validation of the modeled bottleneck. 总周期接近并不证明各分量准确。

Factor = max(predicted/measured, measured/predicted); thresholds count scored cases. P90 uses linear interpolation. 倍数对高估和低估对称。

GPU: NVIDIA GeForce RTX 4090 (GPU-decb4abd-66dc-4c44-be21-0f8df611ce89), driver 615.71.09.

- Manifest SHA-256: `15bd4f71da97f41de0a908837a39e7772cce63108f0ef37ceb6566570b517c09`
- Blind predictions: `8fd9f8ffc3889a21decf5122d216d31fda1a6198d25d0aca2c2c238edaf5320d`
- Post-diagnosis predictions: `8f2e109b9750e1a1c9c7e4529a01e287232e9ccac4b3e25a90c4219c51446b7e`
- `fast_profiler/isa_sm89.py`: `d59672fc1cc371248ed1446440ae6455b650f1f115904508701e3a534798047a`
- `fast_profiler/stage1_summary.py`: `abe9efea92ae9c753823009c42032cc22d83c9ee18320aebbd4c4f1f44f5808b`
- `fast_profiler/_v9_calibration.py`: `b3d10510ecf3ebcce8987cc1c9c69cd2f10981227a6f6f18686c4b7f320f7a58`
- `fast_profiler/_v9_schedule.py`: `542fe87354da29a336fc1bbee609ee2461165dd3b017998a2bb02b2340863d24`
- `fast_profiler/vprof_v9.py`: `97e1ead49aa040b004ce468130756df2e36c48d8d009bb67a240ed68728cfd04`
- `nvbit_summary/build/nvbit_summary.so`: `e70220111cb072cbfd32c9a0311644346f86ee54cc1b91ec3deaabe3dfb34690`
- `results/hw_params_4090_v9.json`: `5c386e1f55dc983781a219e9e92f63a2f718be9a53797cdea65a54855a31eb65`
- `results/v9_0/ood_ncu_ground_truth.csv`: `00d68f6e0cf37044706320778ec0be11afd459e6bca1aa75b1f726556aa3606a`
- `results/v9_0/ood_v9_vs_v8_1_results.csv`: `494a8c0bc336827f4abd909641aecb921c00b2f5afb5aa520236163e5fe421ae`
- `results/v9_0/ood_frozen_predictions.json`: `72e431d4e2b86136976ff74c245f7286d01abc1efa4e3be218b8d8ad663e9fe0`
