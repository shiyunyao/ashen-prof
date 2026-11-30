# v9.2 Generalization Report

## Part A: Strictly Untouched blind12 Frozen Blind Split

12 scored cases. Both refusal canaries (2/2) are numerically validated, unsupported with null cycles, and excluded from every error denominator. All component counters describe launch 0 only.

| Domain | Version | Coverage | Median APE % | Mean APE % | P90 % | Max % | GeoMean factor | within 15% | within 25% | >2x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | v9_2 | 12/12 | 34.138 | 115.441 | 68.291 | 1008.831 | 1.842 | 3 | 3 | 4 |
| closed_modern | v9_2 | 7/7 | 31.710 | 171.712 | 445.119 | 1008.831 | 2.076 | 2 | 2 | 3 |
| mainstream | v9_2 | 3/3 | 36.565 | 37.602 | 43.109 | 44.745 | 1.493 | 0 | 0 | 0 |
| hard_irregular | v9_2 | 2/2 | 35.249 | 35.249 | 54.339 | 59.112 | 1.661 | 1 | 1 | 1 |

| Case | Cycles Δ% | Warp Inst Δ% | L2 Bytes Δ% | L2 Hit Δpp | DRAM Bytes Δ% | L1 Sectors Δ% | Bottleneck | NCU Top Stall | DSE Validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blind12_01_cublas_tf32_gemm | -1.917 | 0.000 | -0.092 | 0.000 | -99.957 | 0.000 | compute | math_pipe_throttle | schedule_sensitive |
| blind12_02_cublas_strided_batched_fp32 | -29.066 | 0.000 | -82.155 | 14.070 | -100.000 | 0.000 | compute | not_selected | reusable |
| blind12_03_cufft_2d_c2c | -69.311 | 0.000 | -5.148 | -0.030 | N/A | 0.000 | l2_bw | lg_throttle | schedule_sensitive |
| blind12_04_cusparse_csr_spmv | -57.309 | 0.285 | -37.969 | 0.890 | N/A | 0.082 | lsu | long_scoreboard | reusable |
| blind12_05_cutlass_tf32_gemm | 1008.831 | 0.000 | -12.669 | 0.080 | -28.837 | 1.216 | lsu | long_scoreboard | reusable |
| blind12_06_triton_fused_rope | 31.710 | 0.000 | 2.732 | -16.271 | 25.735 | 0.000 | dram_bw | long_scoreboard | reusable |
| blind12_07_triton_fused_swiglu | 3.838 | 0.000 | -0.112 | -0.067 | -0.769 | 0.000 | dram_bw | long_scoreboard | reusable |
| blind12_08_radix_scatter_pass | 44.745 | 2.269 | 113.361 | 0.610 | N/A | 9.117 | l2_bw | barrier | reusable |
| blind12_09_stream_compaction | -36.565 | 0.000 | 14.762 | 0.050 | N/A | 0.295 | l2_bw | barrier | reusable |
| blind12_10_pagerank_scatter_add | -59.112 | 0.000 | -0.240 | 0.000 | N/A | 0.000 | l2_bw | long_scoreboard | schedule_sensitive |
| blind12_11_conv3d_highreg | -31.496 | 0.000 | 45.754 | -0.200 | N/A | 0.000 | l2_bw | not_selected | reusable |
| blind12_12_fp64_sfu_rk4 | -11.385 | 0.000 | -2.884 | 0.220 | N/A | 0.000 | compute | short_scoreboard | reusable |
| blind12_13_canary_persistent_queue | N/A | N/A | N/A | N/A | N/A | N/A | N/A | barrier | unsupported |
| blind12_14_canary_spinlock_mutex | N/A | N/A | N/A | N/A | N/A | N/A | N/A | long_scoreboard | unsupported |

## Part B: Dev Set Regression

ood23 + blind8: 30 scored and one refusal. Never pooled with Part A. v9.0 predates blind8: no archived estimates for those eight; missing is not a refusal or a zero error.

| Domain | Version | Coverage | Median APE % | Mean APE % | P90 % | Max % | GeoMean factor | within 15% | within 25% | >2x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | v9_0 | 22/30 | 35.410 | 42.096 | 82.025 | 150.609 | 1.497 | 5 | 9 | 3 |
| overall | v9_1 | 30/30 | 24.241 | 31.061 | 69.854 | 90.106 | 1.393 | 9 | 16 | 1 |
| overall | v9_2 | 30/30 | 10.818 | 16.967 | 34.014 | 75.359 | 1.228 | 18 | 23 | 1 |
| closed_modern | v9_0 | 6/11 | 55.238 | 65.681 | 129.248 | 150.609 | 1.579 | 1 | 2 | 2 |
| closed_modern | v9_1 | 11/11 | 22.928 | 29.071 | 68.533 | 90.106 | 1.272 | 3 | 7 | 0 |
| closed_modern | v9_2 | 11/11 | 7.025 | 7.478 | 12.979 | 15.246 | 1.078 | 10 | 11 | 0 |
| mainstream | v9_0 | 9/10 | 36.891 | 34.584 | 52.190 | 56.986 | 1.353 | 2 | 3 | 0 |
| mainstream | v9_1 | 10/10 | 32.738 | 32.996 | 52.079 | 81.747 | 1.388 | 3 | 4 | 0 |
| mainstream | v9_2 | 10/10 | 20.767 | 23.386 | 42.881 | 44.683 | 1.313 | 3 | 6 | 0 |
| hard_irregular | v9_0 | 7/9 | 24.247 | 31.541 | 59.852 | 82.634 | 1.628 | 2 | 4 | 1 |
| hard_irregular | v9_1 | 9/9 | 24.338 | 31.344 | 57.034 | 82.594 | 1.562 | 3 | 5 | 1 |
| hard_irregular | v9_2 | 9/9 | 11.586 | 21.431 | 39.485 | 75.359 | 1.338 | 5 | 6 | 1 |

| Case | NCU cycles | v9_0 cycles / APE % / status | v9_1 cycles / APE % / status | v9_2 cycles / APE % / status |
| --- | --- | --- | --- | --- |
| ood_01_stencil2d | 48459.550 | 56678.580 / 16.961 / ok | 44480.597 / 8.211 / ok | 36852.180 / 23.953 / ok |
| ood_02_dw_conv2d | 557843.170 | 842295.281 / 50.991 / ok | 829974.954 / 48.783 / ok | 610010.641 / 9.352 / ok |
| ood_03_implicit_gemm_conv2d | 1423340.420 | 2234441.881 / 56.986 / ok | 801158.022 / 43.713 / ok | 787350.261 / 44.683 / ok |
| ood_04_hist_shared | 108650.110 | 93169.000 / 14.249 / ok | 93169.000 / 14.249 / ok | 97244.463 / 10.498 / ok |
| ood_05_hist_global_hotspot | 1570434.200 | 272715.842 / 82.634 / ok | 273354.885 / 82.594 / ok | 1413530.415 / 9.991 / ok |
| ood_06_blelloch_scan | 95127.170 | 67920.286 / 28.601 / ok | 58038.638 / 38.988 / ok | 54526.568 / 42.680 / ok |
| ood_07_bitonic_sort | 52735.000 | 76720.667 / 45.483 / ok | 43832.696 / 16.881 / ok | 43463.146 / 17.582 / ok |
| ood_08_csr_spmv_powerlaw | 56918.670 | 31496.810 / 44.663 / ok | 28923.729 / 49.184 / ok | 14025.475 / 75.359 / ok |
| ood_09_random_gather_l2spill | 2551294.140 | 1546466.629 / 39.385 / ok | 1383751.426 / 45.763 / ok | 2797881.501 / 9.665 / ok |
| ood_10_fp64_nbody | 19238640.860 | 17009678.214 / 11.586 / ok | 17009674.110 / 11.586 / ok | 17009635.755 / 11.586 / ok |
| ood_11_sfu_blackscholes | 56666.550 | 50243.942 / 11.334 / ok | 49917.059 / 11.911 / ok | 46849.585 / 17.324 / ok |
| ood_12_dp4a_gemm | 258069.330 | 386478.142 / 49.757 / ok | 178328.894 / 30.899 / ok | 172773.624 / 33.051 / ok |
| ood_13_bf16_wmma_tallskinny | 75656.160 | 103566.416 / 36.891 / ok | 101816.517 / 34.578 / ok | 70167.707 / 7.254 / ok |
| ood_14_reg_spill_local | 1560704.530 | 1835945.549 / 17.636 / ok | 1834383.040 / 17.536 / ok | 2036978.204 / 30.517 / ok |
| ood_15_mandelbrot_div | 77872.620 | 58991.100 / 24.247 / ok | 58919.593 / 24.338 / ok | 58092.033 / 25.401 / ok |
| ood_16_small_grid_latency | 95111.950 | 95714.653 / 0.634 / ok | 95056.941 / 0.058 / ok | 90753.604 / 4.582 / ok |
| ood_17_cutlass_imma_rect | 126637.440 | 169605.367 / 33.930 / ok | 157211.970 / 24.143 / ok | 124489.261 / 1.696 / ok |
| ood_18_cublas_rect_gemm | 416644.230 | 1044148.277 / 150.609 / ok | 702182.978 / 68.533 / ok | 441983.669 / 6.082 / ok |
| ood_19_cublas_batched_gemm | 158472.000 | 329442.519 / 107.887 / ok | 198113.426 / 25.015 / ok | 137904.263 / 12.979 / ok |
| ood_20_cufft_1d | 59375.920 | 58051.697 / 2.230 / ok | 50989.430 / 14.124 / ok | 52762.572 / 11.138 / ok |
| ood_21_triton_fused_adamw | 633291.280 | 1118047.588 / 76.546 / ok | 778489.891 / 22.928 / ok | 680744.286 / 7.493 / ok |
| ood_22_triton_fused_ce | 390601.480 | 479980.655 / 22.882 / ok | 365172.691 / 6.510 / ok | 363160.236 / 7.025 / ok |
| ood_23_persistent_queue | 1423309.860 | N/A / N/A / unsupported | N/A / N/A / unsupported | N/A / N/A / unsupported |
| blind_01_cublas_fp16_tall | 167649.910 | N/A / N/A / not_archived | 318712.180 / 90.106 / ok | 173958.423 / 3.763 / ok |
| blind_02_cublas_bf16_gemm | 150282.420 | N/A / N/A / not_archived | 187888.876 / 25.024 / ok | 137436.449 / 8.548 / ok |
| blind_03_cutlass_bf16_gemm | 213225.910 | N/A / N/A / not_archived | 214549.259 / 0.621 / ok | 206216.730 / 3.287 / ok |
| blind_04_triton_layernorm | 346328.880 | N/A / N/A / not_archived | 420613.640 / 21.449 / ok | 399129.219 / 15.246 / ok |
| blind_05_triton_softmax | 374711.390 | N/A / N/A / not_archived | 454629.077 / 21.328 / ok | 393470.567 / 5.006 / ok |
| blind_06_stencil3d | 19866.720 | N/A / N/A / not_archived | 36107.115 / 81.747 / ok | 25326.214 / 27.481 / ok |
| blind_07_fp64_matmul | 544139.700 | N/A / N/A / not_archived | 541999.382 / 0.393 / ok | 532399.510 / 2.158 / ok |
| blind_08_spmv_ellpack | 18433.200 | N/A / N/A / not_archived | 27768.469 / 50.644 / ok | 14078.666 / 23.623 / ok |

## Part C: Stage 1 Overhead, Residuals and Provenance

`blind12_01_cublas_tf32_gemm`: stride 1 2.193 s; stride 4 2.005 s; ratio (1/4) 1.09x. One sequential wall-time sample per setting, including process startup, validation and summary construction; not kernel time or an NCU measurement.

Largest absolute cycle errors on the blind scored set:

- `blind12_05_cutlass_tf32_gemm`: cycles +1008.83%; largest count residual dram_bytes -28.84%.
- `blind12_03_cufft_2d_c2c`: cycles -69.31%; largest count residual l2_bytes -5.15%.
- `blind12_10_pagerank_scatter_add`: cycles -59.11%; largest count residual l2_bytes -0.24%.

These discrepancies describe observations, not causal attribution. A matching total can hide opposing component errors. Zero reference counts have no percentage error. L1 covers global/local LD/ST sectors; L2 hit differences are percentage points. The largest measured stall is only the largest among collected stalls. Fixed shapes, warm cache and a single RTX 4090 do not establish transfer to other inputs or devices. CUDA events time the whole ROI; a multi-launch library call is not a single-kernel timing reference.

Device: {'name': 'NVIDIA GeForce RTX 4090', 'uuid': 'GPU-decb4abd-66dc-4c44-be21-0f8df611ce89', 'driver': '615.71.09'}; freeze UTC: 2026-11-30T09:00:09.958808+00:00; commit `4470b16`.

- `blind12_freeze_manifest.json`: `4cefef4664b637f3d586e52832e38718d2ccafd85ebe9023b0526ea29b4a4e23`
- `blind12_frozen_predictions.json`: `6b27d2c7956ccd65dc456012e128b7eda258853d4cdfb7dd8a4b089a5e08dd99`
- `dev31_v9_2_predictions.json`: `5e917d88ae8864a01783d0e7a4e1a9efb8c562832d023c15681c18682781d9c7`
- `fast_profiler/isa_sm89.py`: `08e9e4973adeaaf0aaee0e4cac0259939345d18703c303f7d2d4a485f603c4f1`
- `fast_profiler/stage1_summary.py`: `5037eba19518227f53c8a0cccc6699913378249222980ecbc63feebcd8943260`
- `fast_profiler/_v9_calibration.py`: `3dc098e1d4f910fdb27f603fac9607a9c95016f7f1e1dd4061da831c44f10ab3`
- `fast_profiler/_v9_schedule.py`: `48298e27582c800fe468a633d772b8b3e16010bc3c0305f8a109f3c07bd2a392`
- `fast_profiler/vprof_v9.py`: `f024e450ab912843fc1dd9b5f90eb449265b0f1fffb8b45cc2d063d2239e8def`
- `nvbit_summary/build/nvbit_summary.so`: `e6b5a95f91eff804fb28f7acb6a75a8d3afdf5ae6fa02f40f2888dbf2427f886`
- `results/hw_params_4090_v9_2.json`: `9848e07e94492ca9b9c75f4743fb30589ba8f37698c890ab9d1e2691bc594b3d`
- `results/v9_0/ood_ncu_ground_truth.csv`: `00d68f6e0cf37044706320778ec0be11afd459e6bca1aa75b1f726556aa3606a`
- `results/v9_0/ood_v9_vs_v8_1_results.csv`: `494a8c0bc336827f4abd909641aecb921c00b2f5afb5aa520236163e5fe421ae`
- `results/v9_0/ood_frozen_predictions.json`: `72e431d4e2b86136976ff74c245f7286d01abc1efa4e3be218b8d8ad663e9fe0`
- `results/v9_1/blind8_ncu_ground_truth.csv`: `ebbb0da4574eb595041d6bc2b6bf00d8dd734fa689792d1e2ea57f26a15904de`
- `results/v9_1/blind8_frozen_predictions.json`: `8fd9f8ffc3889a21decf5122d216d31fda1a6198d25d0aca2c2c238edaf5320d`
- `results/v9_1/ood23_v9_1_predictions.json`: `8f2e109b9750e1a1c9c7e4529a01e287232e9ccac4b3e25a90c4219c51446b7e`
- `workloads/ood_v9_suite`: `733be56f7d63c8ce568f4caf32fe7ad15ce78b74c4c789858a0451fe28ec89a8`
- `workloads/ood_v9_cutlass_imma`: `83f9f855e2d5f63f2a1970dc08695085928fce6a863cef6bf0f595eb0ecbf9d5`
- `workloads/ood_v9_common.cuh`: `f7edcd3107efac247b24c489528d7c25bec336061e04b70b54ab1116a7762543`
- `workloads/ood_v9_suite.cu`: `2b78e5579955abbe8e73726ca56e26e2ca983162836f901e15fe2d9cbd4b93a6`
- `workloads/ood_v9_cutlass_imma.cu`: `991c0b8faeb86c8d64d43de9437e896f2bab9dbc3eefd5ae98718910b576cbd9`
- `workloads/ood_v9_triton.py`: `d7eabc65618184787ccdc54d291b629a3417624cff0ff6acd3d8b797503752e8`
- `scripts/ood_v9_protocol.py`: `32099ce0a0b9baebfdc0839063210078ab916b99858020adb48842415d42bd7a`
- `scripts/run_v9_ood_predict.py`: `2a7b94eb83c586047d259022cd60e1eea4eb47d51b2caf993af34071ee1841a2`
- `scripts/run_v9_ood_ncu.py`: `51f5036da35da6f65c4eedfa0a112b88e0ea137e4d0df21c4368f8a58bb7bf1c`
- `workloads/ood_v9_1_blind`: `5d6162206bb88ddd9a3ceae07cc9ee14dffde7887c5b0d1c26cc010097ec4678`
- `workloads/ood_v9_1_cutlass_bf16`: `89b780fffd930d37e4273c808a7f82f4c09a7d5605a913e1feb417e78425cc4c`
- `workloads/ood_v9_1_blind.cu`: `6fb107f0c722df75011c6f969d7da0658d053ac70d34e1eda9064b9e668ccabf`
- `workloads/ood_v9_1_cutlass_bf16.cu`: `bee93828fadd56a0f3c49608810ef9ec255a4fce66827942fb1a55581e980672`
- `workloads/ood_v9_1_triton_blind.py`: `52d20af5c0aece2d3db556d9c4d0704557e4eeaf961d41b7b2704d96bdf04699`
- `scripts/run_v9_1_eval.py`: `5ff8149dc05cd34dfa8f47fbbdc277f8cbfb5f239f3fe41c54f72a6b574133bd`
- `workloads/ood_v9_2_blind12`: `c21662dc1ff6fc9fc930cea7a4a2e61623aeab8ea0ef28924d5213910f9405d3`
- `workloads/ood_v9_2_cutlass_tf32`: `6d2fc34db88838175fef477a0febcfed22f26d3084b971c4452641cb0671e261`
- `workloads/ood_v9_2_blind12.cu`: `6a555e3a2bf11a0fdd10718a3ecf053a85b41ed0c3146258fa9c9a73a9d5edfe`
- `workloads/ood_v9_2_cutlass_tf32.cu`: `41f623ced7443c789d9996a50cd73c875e09647d87e82be70a1e8fa7e2a2f77e`
- `workloads/ood_v9_2_triton_blind12.py`: `ff4cb832b5bb3d4e8a40e04a1b9bc1270a3cf46e76ef54ca392741fdd1672aeb`
- `scripts/run_v9_2_eval.py`: `31fef4351885facd3ee3f609a56e983874dd2a4370ed8ecf45cdfb06762d2f29`
- `scripts/audit_v9_2_blind12.py`: `ad6de5143107eb7c1833660630edfb2c60b50e91ddccd6b15d83bad23ac9a4ed`
