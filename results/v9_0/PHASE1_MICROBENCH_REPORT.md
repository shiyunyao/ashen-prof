# Phase 1: AD102 microbenchmark calibration

NVIDIA GeForce RTX 4090, GPU-decb4abd-66dc-4c44-be21-0f8df611ce89, 615.71.09
2026-11-30T03:47:56.358841+00:00

Suite wall time (excluding NCU): 3.04 s.

Mean CTA thread-0 clock64 span through final CTA barrier; not grid elapsed cycles.
Sample SD across measured launches, excluding warmups.
GPU 0 SM MHz sampled immediately before and after each axis; not an in-kernel average.

Rates count logical work, not physical DRAM bytes. A float stride touches min(32, 4 * stride) aligned 32-byte sectors per full warp. Cache and TLB labels specify access patterns, not measured residency or physical page size. The canary is expected to be unsupported; this suite does not run the classifier.

## Axis 1: Compute pipes

SM MHz before/after: 210 / 2535

| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |
|---|---:|---:|---:|---:|
| `fp32_fma_ilp1` | 128 x 32 | 0.0091968 +/- 0.000406 | 9391.79 +/- 0.905 | 9.121e+11 lane_ops/s |
| `fp32_fma_ilp8` | 512 x 256 | 0.063878 +/- 0.000378 | 69959.6 +/- 374 | 3.362e+13 lane_ops/s |
| `fp64_fma_ilp1` | 128 x 32 | 0.008064 +/- 0.000574 | 7171.95 +/- 0.25 | 6.502e+10 lane_ops/s |
| `fp64_fma_ilp8` | 512 x 256 | 0.21294 +/- 0.000428 | 340293 +/- 7.19 | 6.303e+11 lane_ops/s |
| `int32_mad_ilp1` | 128 x 32 | 0.0091456 +/- 0.00032 | 9389.12 +/- 0.139 | 9.172e+11 lane_ops/s |
| `int32_mad_ilp8` | 512 x 256 | 0.11035 +/- 0.000565 | 164250 +/- 1.73 | 1.946e+13 lane_ops/s |
| `dp4a_s8_ilp1` | 128 x 32 | 0.0091968 +/- 0.000562 | 9389.27 +/- 0.461 | 9.121e+11 lane_ops/s |
| `dp4a_s8_ilp8` | 512 x 256 | 0.11124 +/- 0.000349 | 165017 +/- 23.6 | 1.931e+13 lane_ops/s |
| `sfu_ex2_ilp1` | 128 x 32 | 0.019155 +/- 0.000556 | 35116.5 +/- 0.412 | 4.379e+11 lane_ops/s |
| `sfu_ex2_ilp8` | 512 x 256 | 0.41939 +/- 0.000485 | 656998 +/- 1.83 | 5.12e+12 lane_ops/s |
| `hmma_fp16_ilp1` | 128 x 32 | 0.0068352 +/- 0.00048 | 4525.96 +/- 15.2 | 2.397e+09 warp_mma/s |
| `hmma_fp16_ilp4` | 512 x 256 | 0.05767 +/- 0.000633 | 83087.7 +/- 26.6 | 3.636e+10 warp_mma/s |
| `hmma_bf16_ilp1` | 128 x 32 | 0.0071104 +/- 0.000626 | 4525.42 +/- 11.6 | 2.304e+09 warp_mma/s |
| `hmma_bf16_ilp4` | 512 x 256 | 0.057414 +/- 0.000591 | 83122.1 +/- 1.51 | 3.653e+10 warp_mma/s |
| `hmma_tf32_ilp1` | 128 x 32 | 0.0071552 +/- 0.000541 | 4527.69 +/- 16.1 | 2.29e+09 warp_mma/s |
| `hmma_tf32_ilp4` | 512 x 256 | 0.05767 +/- 0.000241 | 83100.3 +/- 22.2 | 3.636e+10 warp_mma/s |
| `imma_s8_ilp1` | 128 x 32 | 0.0070016 +/- 0.00044 | 3397.45 +/- 13.2 | 2.34e+09 warp_mma/s |
| `imma_s8_ilp4` | 512 x 256 | 0.032102 +/- 0.000478 | 41883.5 +/- 2.82 | 6.533e+10 warp_mma/s |
| `qmma_fp8_ilp1` | 128 x 32 | 0.0068288 +/- 0.000701 | 4541.65 +/- 7.39 | 2.399e+09 warp_mma/s |
| `qmma_fp8_ilp4` | 512 x 256 | 0.05744 +/- 0.00037 | 83231.3 +/- 23.4 | 3.651e+10 warp_mma/s |
| `mix_hmma_fp32` | 128 x 256 | 0.057843 +/- 0.000898 | 133136 +/- 11.8 | 3.626e+10 warp_instruction_pairs/s |
| `mix_hmma_int32` | 128 x 256 | 0.05856 +/- 0.00052 | 133040 +/- 13.2 | 3.581e+10 warp_instruction_pairs/s |
| `mix_hmma_sfu` | 128 x 256 | 0.057901 +/- 0.000564 | 132120 +/- 46.2 | 3.622e+10 warp_instruction_pairs/s |
| `mix_hmma_shared` | 128 x 256 | 0.058771 +/- 0.000485 | 133581 +/- 7.37 | 3.568e+10 warp_instruction_pairs/s |
| `mix_fp32_int32` | 128 x 256 | 0.011053 +/- 0.000484 | 14115.8 +/- 1.28 | 1.897e+11 warp_instruction_pairs/s |
| `mix_fp32_sfu` | 128 x 256 | 0.019066 +/- 0.000524 | 35423.6 +/- 0.608 | 1.1e+11 warp_instruction_pairs/s |
| `fp32_fma_warps_1` | 128 x 32 | 0.008576 +/- 0.000409 | 9391.23 +/- 0.266 | 9.781e+11 lane_ops/s |
| `hmma_fp16_warps_1` | 128 x 32 | 0.00672 +/- 0.000963 | 4521.97 +/- 14.8 | 2.438e+09 warp_mma/s |
| `fp32_fma_warps_2` | 128 x 64 | 0.0087168 +/- 0.000528 | 9400.34 +/- 0.42 | 1.925e+12 lane_ops/s |
| `hmma_fp16_warps_2` | 128 x 64 | 0.0068672 +/- 0.000478 | 4518.63 +/- 2.75 | 4.772e+09 warp_mma/s |
| `fp32_fma_warps_4` | 128 x 128 | 0.0088704 +/- 0.000495 | 9424.08 +/- 0.606 | 3.783e+12 lane_ops/s |
| `hmma_fp16_warps_4` | 128 x 128 | 0.007584 +/- 0.000576 | 4543.27 +/- 1.5 | 8.641e+09 warp_mma/s |
| `fp32_fma_warps_8` | 128 x 256 | 0.008736 +/- 0.000546 | 9442.03 +/- 1.12 | 7.682e+12 lane_ops/s |
| `hmma_fp16_warps_8` | 128 x 256 | 0.0083328 +/- 0.000681 | 8564.44 +/- 1.83 | 1.573e+10 warp_mma/s |
| `fp32_fma_warps_16` | 128 x 512 | 0.0093184 +/- 0.000715 | 10765.4 +/- 0.82 | 1.44e+13 lane_ops/s |
| `hmma_fp16_warps_16` | 128 x 512 | 0.011571 +/- 0.00033 | 16847.4 +/- 3.48 | 2.265e+10 warp_mma/s |
| `fp32_fma_warps_32` | 128 x 1024 | 0.013472 +/- 0.000381 | 20166 +/- 2.52 | 1.993e+13 lane_ops/s |
| `hmma_fp16_warps_32` | 128 x 1024 | 0.018349 +/- 0.000637 | 33323.1 +/- 6.34 | 2.857e+10 warp_mma/s |

## Axis 2: Control flow

SM MHz before/after: 2535 / 2535

| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |
|---|---:|---:|---:|---:|
| `ctrl_fixed_loop` | 128 x 256 | 0.030112 +/- 0.000268 | 64482.8 +/- 123 | 1.393e+11 lane_outer_iterations/s |
| `ctrl_lane_divergent_loop` | 128 x 256 | 0.071162 +/- 0.000343 | 166716 +/- 115 | 5.894e+10 lane_outer_iterations/s |
| `ctrl_dep_loop` | 128 x 256 | 0.004704 +/- 0.000375 | 2569.22 +/- 0.577 | 1.783e+12 lane_outer_iterations/s |
| `ctrl_indep_loop` | 128 x 256 | 0.0046976 +/- 0.000623 | 2415.04 +/- 0.746 | 1.786e+12 lane_outer_iterations/s |
| `ctrl_icache_compact` | 128 x 256 | 0.19785 +/- 0.000704 | 491844 +/- 0.528 | 1.325e+09 lane_outer_iterations/s |
| `ctrl_icache_unrolled` | 128 x 256 | 0.030272 +/- 0.00045 | 65879.6 +/- 0.744 | 8.66e+09 lane_outer_iterations/s |

## Axis 3: Memory topology

SM MHz before/after: 2535 / 2805

| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |
|---|---:|---:|---:|---:|
| `mem_read_32k` | 1 x 256 | 0.086054 +/- 0.000452 | 208160 +/- 463 | 2.437e+10 bytes/s |
| `mem_read_4m` | 512 x 256 | 0.0057088 +/- 0.000525 | 4091.77 +/- 4.12 | 1.469e+12 bytes/s |
| `mem_read_32m` | 512 x 256 | 0.022259 +/- 0.000718 | 42389.3 +/- 38 | 3.015e+12 bytes/s |
| `mem_read_48m` | 512 x 256 | 0.031322 +/- 0.000429 | 63379.1 +/- 78.9 | 3.214e+12 bytes/s |
| `mem_read_64m` | 512 x 256 | 0.040474 +/- 0.00043 | 84394.3 +/- 132 | 3.316e+12 bytes/s |
| `mem_read_72m` | 512 x 256 | 0.05479 +/- 0.00266 | 109450 +/- 4.61e+03 | 2.756e+12 bytes/s |
| `mem_read_80m` | 512 x 256 | 0.092909 +/- 0.00591 | 158727 +/- 7.17e+03 | 1.806e+12 bytes/s |
| `mem_read_96m` | 512 x 256 | 0.13645 +/- 0.00142 | 274514 +/- 6.27e+03 | 1.475e+12 bytes/s |
| `mem_read_128m` | 512 x 256 | 0.29108 +/- 0.000687 | 712028 +/- 694 | 9.222e+11 bytes/s |
| `mem_read_256m` | 512 x 256 | 0.57425 +/- 0.000978 | 1.42202e+06 +/- 656 | 9.349e+11 bytes/s |
| `mem_read_16m` | 512 x 256 | 0.013062 +/- 0.000472 | 19733.4 +/- 18.8 | 2.569e+12 bytes/s |
| `mem_write_16m` | 512 x 256 | 0.017811 +/- 0.000439 | 32207.9 +/- 50.3 | 1.884e+12 bytes/s |
| `mem_rw_16m` | 512 x 256 | 0.018579 +/- 0.000538 | 34411.6 +/- 27.9 | 1.806e+12 bytes/s |
| `mem_stride_1_16m` | 512 x 256 | 0.015194 +/- 0.000581 | 24248.8 +/- 11.7 | 2.208e+12 bytes/s |
| `mem_stride_2_16m` | 512 x 256 | 0.014957 +/- 0.00056 | 24449.2 +/- 20.4 | 2.243e+12 bytes/s |
| `mem_stride_4_16m` | 512 x 256 | 0.015168 +/- 0.000332 | 25083.1 +/- 249 | 2.212e+12 bytes/s |
| `mem_stride_8_16m` | 512 x 256 | 0.015629 +/- 0.000362 | 26313.9 +/- 70.5 | 2.147e+12 bytes/s |
| `mem_stride_16_16m` | 512 x 256 | 0.017574 +/- 0.000555 | 33365.6 +/- 5.85 | 1.909e+12 bytes/s |
| `mem_stride_32_16m` | 512 x 256 | 0.034771 +/- 0.000248 | 64830.9 +/- 142 | 9.65e+11 bytes/s |
| `mem_write_256m` | 512 x 256 | 0.67891 +/- 0.00166 | 1.61728e+06 +/- 3.79e+03 | 7.908e+11 bytes/s |
| `mem_rw_256m` | 512 x 256 | 0.71399 +/- 0.0182 | 1.75109e+06 +/- 4.68e+04 | 7.519e+11 bytes/s |
| `mem_stride_1_256m` | 512 x 256 | 0.58786 +/- 0.0258 | 1.45376e+06 +/- 6.61e+04 | 9.133e+11 bytes/s |
| `mem_stride_2_256m` | 512 x 256 | 0.5868 +/- 0.0252 | 1.45119e+06 +/- 6.55e+04 | 9.149e+11 bytes/s |
| `mem_stride_4_256m` | 512 x 256 | 0.58827 +/- 0.0261 | 1.45011e+06 +/- 6.62e+04 | 9.126e+11 bytes/s |
| `mem_stride_8_256m` | 512 x 256 | 0.58889 +/- 0.0257 | 1.45098e+06 +/- 6.62e+04 | 9.117e+11 bytes/s |
| `mem_stride_16_256m` | 512 x 256 | 0.59268 +/- 0.027 | 1.45433e+06 +/- 6.62e+04 | 9.058e+11 bytes/s |
| `mem_stride_32_256m` | 512 x 256 | 0.62126 +/- 0.0231 | 1.51036e+06 +/- 6.06e+04 | 8.642e+11 bytes/s |
| `mem_carveout_0` | 128 x 256 | 0.07351 +/- 0.000441 | 172839 +/- 102 | 2.739e+12 bytes/s |
| `mem_carveout_50` | 128 x 256 | 0.20682 +/- 0.000534 | 471812 +/- 37 | 9.735e+11 bytes/s |
| `mem_carveout_100` | 128 x 256 | 0.20621 +/- 0.000456 | 471769 +/- 49.3 | 9.763e+11 bytes/s |
| `mem_shared_stride_1` | 128 x 256 | 0.0048384 +/- 0.000606 | 3385.27 +/- 5.61 | 8.669e+11 lane_ops/s |
| `mem_shared_stride_2` | 128 x 256 | 0.004832 +/- 0.000465 | 3450.38 +/- 2.8 | 8.68e+11 lane_ops/s |
| `mem_shared_stride_4` | 128 x 256 | 0.0057344 +/- 0.000425 | 5133.44 +/- 3.35 | 7.314e+11 lane_ops/s |
| `mem_shared_stride_8` | 128 x 256 | 0.0072512 +/- 0.000362 | 9228.26 +/- 4.32 | 5.784e+11 lane_ops/s |
| `mem_shared_stride_16` | 128 x 256 | 0.010413 +/- 0.00022 | 17425.7 +/- 5.07 | 4.028e+11 lane_ops/s |
| `mem_shared_stride_32` | 128 x 256 | 0.016768 +/- 0.000484 | 33822.2 +/- 4.55 | 2.501e+11 lane_ops/s |
| `shared_lat` | 128 x 32 | 0.0060224 +/- 0.000458 | 6705.29 +/- 1.72 | 8.706e+10 lane_ops/s |
| `mem_local_spill_small` | 128 x 256 | 0.09015 +/- 0.000324 | 168887 +/- 106 | 4.653e+10 lane_ops/s |
| `mem_local_spill_large` | 128 x 256 | 0.15874 +/- 0.000347 | 365291 +/- 493 | 2.642e+10 lane_ops/s |
| `mem_const_uniform` | 128 x 256 | 0.0052288 +/- 0.000521 | 3543.03 +/- 10.1 | 8.022e+11 lane_ops/s |
| `mem_const_divergent` | 128 x 256 | 0.029651 +/- 0.000286 | 66366.3 +/- 6.84 | 1.415e+11 lane_ops/s |
| `mem_tex_1d` | 128 x 256 | 0.014854 +/- 0.000424 | 25709.2 +/- 122 | 2.824e+11 lane_ops/s |
| `mem_tex_1d_sampled` | 128 x 256 | 0.011168 +/- 0.000276 | 18088.7 +/- 3.81 | 3.756e+11 lane_ops/s |
| `mem_ldgsts_s2` | 128 x 256 | 0.029862 +/- 0.0217 | 61726.6 +/- 5.48e+04 | 1.405e+11 lane_ops/s |
| `mem_ldgsts_s4` | 128 x 256 | 0.030746 +/- 0.0258 | 64126.9 +/- 6.35e+04 | 1.364e+11 lane_ops/s |
| `mem_mshr_contig_1` | 128 x 256 | 0.57304 +/- 0.0186 | 1.38221e+06 +/- 4.56e+04 | 1.171e+11 u32_loads/s |
| `mem_mshr_contig_2` | 128 x 256 | 0.36623 +/- 0.0201 | 887300 +/- 5.13e+04 | 1.832e+11 u32_loads/s |
| `mem_mshr_contig_4` | 128 x 256 | 0.30086 +/- 0.0146 | 819780 +/- 4.27e+04 | 2.231e+11 u32_loads/s |
| `mem_mshr_contig_8` | 128 x 256 | 0.29695 +/- 0.015 | 814155 +/- 4.25e+04 | 2.26e+11 u32_loads/s |
| `mem_mshr_random_1` | 128 x 256 | 8.2212 +/- 0.00223 | 2.25109e+07 +/- 9.48e+03 | 8.163e+09 u32_loads/s |
| `mem_mshr_random_2` | 128 x 256 | 8.3399 +/- 0.0212 | 2.30552e+07 +/- 7.06e+04 | 8.047e+09 u32_loads/s |
| `mem_mshr_random_4` | 128 x 256 | 8.1839 +/- 0.0083 | 2.25043e+07 +/- 2.49e+04 | 8.2e+09 u32_loads/s |
| `mem_mshr_random_8` | 128 x 256 | 8.1734 +/- 0.0107 | 2.24671e+07 +/- 2.95e+04 | 8.211e+09 u32_loads/s |
| `mem_tlb_4k` | 1 x 32 | 7.0328 +/- 0.000523 | 1.97043e+07 +/- 337 | 2.982e+08 u32_loads/s |
| `mem_tlb_64k` | 1 x 32 | 7.0392 +/- 0.00059 | 1.97216e+07 +/- 448 | 2.979e+08 u32_loads/s |
| `mem_tlb_2048k` | 1 x 32 | 7.2719 +/- 0.000695 | 2.03732e+07 +/- 781 | 2.884e+08 u32_loads/s |

## Axis 4: Synchronization and atomics

SM MHz before/after: 2805 / 2805

| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |
|---|---:|---:|---:|---:|
| `sync_bar_aligned` | 128 x 256 | 0.005792 +/- 0.000648 | 5295.15 +/- 0.798 | 7.242e+11 lane_ops/s |
| `sync_bar_staggered` | 128 x 256 | 0.0089792 +/- 0.000308 | 14946 +/- 0.569 | 4.671e+11 lane_ops/s |
| `sync_membar_block` | 128 x 256 | 0.006592 +/- 0.000535 | 7909.33 +/- 3.91 | 6.363e+11 lane_ops/s |
| `sync_membar_global` | 128 x 256 | 0.02775 +/- 0.000674 | 58933.5 +/- 173 | 1.511e+11 lane_ops/s |
| `atomg_hotspot_1` | 128 x 256 | 0.22525 +/- 0.000644 | 605983 +/- 52.3 | 2.328e+09 updates/s |
| `atomg_hotspot_4` | 128 x 256 | 0.11446 +/- 0.00072 | 302585 +/- 32.6 | 4.581e+09 updates/s |
| `atomg_hotspot_16` | 128 x 256 | 0.045229 +/- 0.000386 | 112731 +/- 88 | 1.159e+10 updates/s |
| `atomg_hotspot_256` | 128 x 256 | 0.02105 +/- 0.000528 | 46584.5 +/- 63.7 | 2.491e+10 updates/s |
| `atomg_uniform` | 128 x 256 | 0.0049024 +/- 0.000452 | 3260.67 +/- 4.35 | 1.069e+11 updates/s |
| `atomg_staggered` | 128 x 256 | 0.008576 +/- 0.000542 | 11196 +/- 47.1 | 6.113e+10 updates/s |
| `redg_hotspot_1` | 128 x 256 | 0.22446 +/- 0.000458 | 568037 +/- 108 | 2.336e+09 updates/s |
| `redg_uniform` | 128 x 256 | 0.0049728 +/- 0.000329 | 1559.06 +/- 8.92 | 1.054e+11 updates/s |
| `atoms_hotspot_1` | 128 x 256 | 0.0053248 +/- 0.000458 | 4793.4 +/- 5.05 | 9.846e+10 updates/s |
| `atoms_hotspot_32` | 128 x 256 | 0.004096 +/- 6.79e-05 | 916.856 +/- 1.56 | 1.28e+11 updates/s |

## Axis 5: Occupancy and tails

SM MHz before/after: 2805 / 2805

| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |
|---|---:|---:|---:|---:|
| `wave_255` | 255 x 128 | 0.0080512 +/- 0.000837 | 11319.6 +/- 17.2 | 8.303e+12 lane_ops/s |
| `wave_256` | 256 x 128 | 0.0083584 +/- 0.000232 | 11314.7 +/- 16.2 | 8.029e+12 lane_ops/s |
| `wave_257` | 257 x 128 | 0.011014 +/- 0.000253 | 11312.6 +/- 18.3 | 6.117e+12 lane_ops/s |
| `occ_1cta` | 1024 x 128 | 0.032026 +/- 0.000314 | 9583.42 +/- 0.488 | 8.382e+12 lane_ops/s |
| `occ_2cta` | 1024 x 128 | 0.020499 +/- 0.000169 | 11063.5 +/- 4.79 | 1.309e+13 lane_ops/s |
| `occ_4cta` | 1024 x 128 | 0.018592 +/- 0.0002 | 18023.7 +/- 7.16 | 1.444e+13 lane_ops/s |
| `occ_8cta` | 1024 x 128 | 0.018605 +/- 0.000499 | 27194 +/- 8.11 | 1.443e+13 lane_ops/s |
| `skew_front` | 512 x 128 | 0.03383 +/- 0.00018 | 20158.4 +/- 50.1 | 7.439e+12 lane_ops/s |
| `skew_back` | 512 x 128 | 0.035091 +/- 0.000441 | 19217.3 +/- 11.8 | 7.172e+12 lane_ops/s |

## Axis 6: Cache state and unsupported canary

SM MHz before/after: 2805 / 2805

| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |
|---|---:|---:|---:|---:|
| `state_l2_cold_32m` | 512 x 256 | 0.053523 +/- 0.00095 | 135551 +/- 300 | 6.269e+11 bytes/s |
| `state_l2_warm_32m` | 512 x 256 | 0.011904 +/- 0.00057 | 21591.6 +/- 11.7 | 2.819e+12 bytes/s |
| `canary_persistent_queue` | 128 x 256 | 0.01065 +/- 0.000561 | 19414 +/- 402 | 3.846e+08 jobs/s |

## NCU anchors

| Case | sm__cycles_elapsed.avg | sm__inst_executed.avg.per_cycle_active | lts__t_sector_hit_rate.pct | dram__bytes_read.sum | dram__bytes_write.sum |
|---|---:|---:|---:|---:|---:|
| `fp32_fma_ilp1` | 13257.2 | 0.24 | 88.25 | 128.0 | 0.0 |
| `hmma_fp16_ilp4` | 135756.66 | 0.22 | 99.33 | 128.0 | 0.0 |
| `ctrl_icache_unrolled` | 70088.05 | 1.97 | 106.36 | 128.0 | 0.0 |
| `mem_read_256m` | 1454583.59 | 0.21 | 0.15 | 536904064.0 | 3425152.0 |
| `mem_mshr_random_8` | 20734578.05 | 0.0 | 2.14 | 2102206080.0 | 3111040.0 |
| `atomg_hotspot_1` | 620080.36 | 0.0 | 100.43 | 0.0 | 0.0 |
| `wave_257` | 24360.38 | 3.06 | 93.36 | 128.0 | 0.0 |
| `state_l2_cold_32m` | 120333.75 | 0.17 | 1.99 | 33563776.0 | 6116736.0 |
| `state_l2_warm_32m` | 27144.22 | 0.85 | 99.97 | 0.0 | 540160.0 |
