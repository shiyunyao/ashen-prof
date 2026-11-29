# SOTA error cancellation on AD102 / 周期误差抵消归因

**Result / 结论.** All six HMMA counts match, but none of the six total warp counts do. CUTLASS drops the epilogue, Marlin multiplies conditional reduction paths, and FlashAttention-2 drops repeated softmax work. The small cycle errors are not evidence of a correct instruction mix. 张量指令数由几何参数锚定；总周期接近，不代表执行路径正确。

Cycle error uses the original blind launch (`sota_blind_results.csv`); pipes, stalls and bytes use the separate deep launch (`sota_deep_profile_ncu.csv`). Warp and tensor totals agree across launches; times differ. Both cycle denominators and errors are in `sota_blind/sota_error_attribution.csv`. Unless noted, Δ = VProf − NCU. 两次采集不可混用时间分母。

## 1. Per-pipe instructions / 分管线指令

Each cell is **NCU / VProf**, in executed warp instructions; `+` preserves the individual counters/categories in heading order. Groups are bookkeeping proxies, not an opcode-to-pipe oracle. In particular, uniform and packed FP instructions can land in VProf `other`; `LDGSTS` is `shared`, `BAR` is `control`, and `DEPBAR` is `barrier`. Uncovered = measured warp total minus the nine measured pipes. The seven signed group deltas in the CSV close exactly to Δwarp. 覆盖率以 warp 指令为分母；pred-on 是活跃线程指令中谓词为真的比例，不是 warp 执行概率。

| Case | Tensor / tensor | FMA / fp32 | ALU+uniform / integer | LSU / shared+global | XU / sfu | CBU / control+barrier | ADU+FP64+uncovered / other | Coverage % | Pred-on ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cutlass_m1024 | 524,288 / 524,288 | 97,024 / 0 | 438,528+154,368 / 346,112 | 268,288 / 221,184+8,192 | 0 / 0 | 768 / 16,640+8,192 | 14,336+0+34,816 / 164,608 | 97.73 | 0.9552 |
| cutlass_m2048 | 16,777,216 / 16,777,216 | 1,562,624 / 0 | 11,372,544+4,773,888 / 11,026,432 | 7,651,328 / 7,077,888+262,144 | 0 / 0 | 6,144 / 526,336+262,144 | 311,296+0+671,744 / 5,249,024 | 98.44 | 0.9531 |
| marlin_b1 | 352,256 / 352,256 | 1,935,604 / 704,512 | 1,392,308+90,220 / 2,786,944 | 385,128 / 837,120+107,648 | 11,088 / 9,600 | 90,938 / 252,416+45,056 | 35,168+0+128,556 / 2,436,352 | 97.09 | 0.9022 |
| marlin_b16 | 352,256 / 352,256 | 1,943,156 / 704,512 | 1,393,980+90,220 / 2,786,944 | 387,080 / 837,120+107,648 | 11,088 / 9,600 | 90,230 / 252,416+45,056 | 35,168+0+128,856 / 2,436,352 | 97.09 | 0.9075 |
| flash_attn2_s1024 | 4,456,448 / 4,456,448 | 8,990,464 / 0 | 5,228,544+116,736 / 2,289,664 | 3,739,648 / 4,317,184+147,456 | 1,204,224 / 0 | 53,248 / 282,624+139,264 | 98,304+0+198,656 / 90,112 | 99.18 | 0.8928 |
| flash_attn2_s4096 | 34,078,720 / 34,078,720 | 65,560,448 / 0 | 33,460,224+430,080 / 17,162,240 | 27,140,096 / 33,013,760+1,081,344 | 9,093,120 / 0 | 106,496 / 2,138,112+1,064,960 | 589,824+0+1,380,352 / 573,440 | 99.20 | 0.8841 |

## 2. Hardware bottleneck and stalls / 硬件压力与停顿

| Case | Warps/active SM V / NCU | Occ. % | Issue % | Tensor / FMA / ALU % | LSU / XU % | SMEM conflicts/wavefront | Top three non-selected-state stalls (% per active warp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cutlass_m1024 | 4 / 3.998 | 8.33 | 3.89 | 21.21 / 0.27 / 2.22 | 11.47 / 0.00 | 0.00000 | math_pipe_throttle 67.75, wait 16.62, long_scoreboard 2.44 |
| cutlass_m2048 | 4 / 3.998 | 8.33 | 7.73 | 48.07 / 0.33 / 4.07 | 11.05 / 0.00 | 0.00000 | math_pipe_throttle 73.14, wait 17.19, long_scoreboard 0.46 |
| marlin_b1 | 8 / 7.973 | 16.61 | 23.53 | 29.87 / 17.94 / 14.76 | 19.12 / 0.55 | 0.00000 | math_pipe_throttle 47.00, wait 13.26, barrier 9.77 |
| marlin_b16 | 8 / 7.968 | 16.60 | 22.87 | 28.96 / 17.43 / 14.32 | 18.75 / 0.54 | 0.00000 | math_pipe_throttle 45.70, wait 12.98, barrier 10.31 |
| flash_attn2_s1024 | 8 / 7.522 | 15.67 | 12.50 | 36.97 / 4.73 / 5.42 | 18.79 / 6.05 | 0.00444 | math_pipe_throttle 65.58, wait 11.32, barrier 3.58 |
| flash_attn2_s4096 | 8 / 7.728 | 16.10 | 12.79 | 40.57 / 4.93 / 4.98 | 18.22 / 6.10 | 0.00132 | math_pipe_throttle 67.46, wait 10.59, barrier 4.67 |

NCU warps/active SM = occupancy × 48. Issue and tensor/FMA/ALU cycle activity use elapsed denominators; LSU/XU are **instruction throughput relative to peak during active cycles**, not cycles busy. The CSV retains all 13 scheduler states, including selected and not_selected, without renormalizing. Math-pipe throttle leads in every case; Marlin also shows substantial barrier pressure. Neither high activity nor a stall percentage is an additive kernel cycle cost. 活跃 warp 数与预测接近；能驻留不等于能发射。

## 3. Error-cancellation matrix / 误差抵消矩阵

| Case | Cycle Δ% (blind) | Warp Δ% | Count work / service residual (cycles) | Compute count effect / C↔M charge (cycles) | Memory/L2 sign: Δ L2 / DRAM bytes; cycle effect | Latency/barrier: service sign; modeled drain / NCU barrier stall | Cancellation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cutlass_m1024 | +9.02 | -15.87 | -14,094 / +21,072 | -339 / +11,627 | -495,168 / +0; -161 | +21,072; 0 / 1.37% | True |
| cutlass_m2048 | +17.33 | -4.51 | -54,925 / +244,252 | -1,358 / +177,832 | -549,120 / +172,787,680; -90 | +244,252; 0 / 0.45% | True |
| marlin_b1 | -9.25 | +70.36 | +19,909 / -23,326 | +1,519 / +3,920 | -490,528 / +66,136; -80 | -23,326; 0 / 9.77% | True |
| marlin_b16 | -7.37 | +69.94 | +20,669 / -23,490 | +1,514 / +5,845 | -507,808 / +105,486; -83 | -23,490; 0 / 10.31% | True |
| flash_attn2_s1024 | -8.69 | -51.33 | -279,120 / +246,267 | -15,788 / +52,024 | -536,960 / +46,427,971; -88 | +246,267; 0 / 3.58% | True |
| flash_attn2_s4096 | +161.55 | -48.14 | -3,749,342 / +7,913,003 | -26,600 / +551,787 | -663,296 / +2,111,824,384; +4,161,624 | +7,913,003; 0 / 4.67% | True |

**Exact cancellation test.** Write cycles = warp count W × effective cycles/warp-inst R (kernel elapsed time divided by chip-wide instructions, not instruction latency). Work = ΔW × mean(R); service = ΔR × mean(W), using the two endpoints. These signed terms sum exactly to the blind cycle error before rounding. Service is the exact sign of the combined non-count term; aggregate counters cannot separate its compute, memory and latency signs. Barrier evidence is shown as modeled drain / NCU barrier stall. `error_cancellation_detected` means work and service signs oppose, **not** that the net error is small. Service includes mix, parallelism, memory, waits and fixed costs; it is not a separately measured stall. 这是总误差的代数分解，不是硬件因果分解。

**Model sensitivities, not additional summands.** Count effect = frozen cycles minus cycles with measured non-tensor count at fixed modeled non-tensor mix. All SIMT limits scale linearly in that experiment; missing opcode classes are not restored. C↔M charge = 0.25 × min(compute, throughput), positive relative to full overlap, not a measured overlap error. Traffic effect = frozen minus cycles after replacing only L2/DRAM byte volumes in their throughput roofs, retaining issue, injection rate, hit-dependent latency and overlap rules. A positive byte error on a losing roof need not cost a single cycle. `?` means the sign of net latency error is unidentifiable: exposed latency competes in a roof and is not automatically added. 四个观测维度不能当成四项独立的实测时钟相加。

**Budgets behind the signs / 模型预算与实测命中率.** All cycle columns are VProf, not NCU timings. Hit compares estimated byte residency with measured **sector** hit %, not two identical counters; the raw 100.04% reading is retained.

| Case | Tensor / SIMT cycles | Exposed / wave cycles | L2 bytes V / NCU | DRAM bytes V / NCU | Hit % V / NCU |
| --- | --- | --- | --- | --- | --- |
| cutlass_m1024 | 67,650 / 4,260 | 9,460 / 4,000 | 35,651,584 / 36,146,752 | 0 / 0 | 100.00 / 100.04 |
| cutlass_m2048 | 1,082,400 / 68,112 | 44,628 / 4,600 | 1,090,519,040 / 1,091,068,160 | 181,864,800 / 9,077,120 | 83.32 / 99.89 |
| marlin_b1 | 22,083 / 14,023 | 3,261 / 4,000 | 24,037,472 / 24,528,000 | 66,136 / 0 | 99.72 / 100.00 |
| marlin_b16 | 22,083 / 14,023 | 3,262 / 4,000 | 35,841,632 / 36,349,440 | 105,486 / 0 | 99.71 / 100.00 |
| flash_attn2_s1024 | 279,371 / 37,116 | 1,496 / 4,600 | 319,029,248 / 319,566,208 | 56,475,075 / 10,047,104 | 82.30 / 99.58 |
| flash_attn2_s4096 | 2,136,366 / 283,128 | 9,972 / 5,400 | 2,248,671,232 / 2,249,334,528 | 2,248,671,232 / 136,846,848 | 0.00 / 95.52 |

## SASS evidence / 回边与路径

| Case | Detected back edges (inclusive PCs) | Shortest HMMA interval | Inside / outside | Outside kept through EXIT | HMMA in body | Body / outside weights (chip-wide) |
| --- | --- | --- | --- | --- | --- | --- |
| cutlass_m1024 | 2: 0x1d70-0x2730;0x7380-0x7380 | 0x1d70-0x2730 | 157 / 1707 | 12 @ 0xb0 | 64 | 8,192 / 256 |
| cutlass_m2048 | 2: 0x1d70-0x2730;0x7380-0x7380 | 0x1d70-0x2730 | 157 / 1707 | 12 @ 0xb0 | 64 | 262,144 / 2,048 |
| marlin_b1 | 3: 0x4c50-0x4c90;0x18a0-0x6a20;0x6a40-0x6a40 | 0x18a0-0x6a20 | 1305 / 407 | 341 @ 0x1540 | 64 | 5,504 / 1,024 |
| marlin_b16 | 3: 0x4c50-0x4c90;0x18a0-0x6a20;0x6a40-0x6a40 | 0x18a0-0x6a20 | 1305 / 407 | 341 @ 0x1540 | 64 | 5,504 / 1,024 |
| flash_attn2_s1024 | 3: 0x36f0-0x4150;0x38c0-0x5e30;0x7c60-0x7c60 | 0x36f0-0x4150 | 167 / 1833 | 23 @ 0x160 | 64 | 69,632 / 4,096 |
| flash_attn2_s4096 | 3: 0x36f0-0x4150;0x38c0-0x5e30;0x7c60-0x7c60 | 0x36f0-0x4150 | 167 / 1833 | 23 @ 0x160 | 64 | 532,480 / 8,192 |

Back edges include the terminal branch-to-self; these are lexical PC intervals, not measured trip counts. Body weight = manifest HMMA / static body HMMA. Outside weight = launched warps, only up to the first lexical EXIT (predicated in all three). The script reconstructs every VProf category from these weights. Aggregate counters cannot identify execution counts at individual PCs. 回边不等于实测循环次数。

- **cutlass:** The K mainloop is the only HMMA back edge. The predicated entry EXIT cuts off setup and the branched epilogue (0x2f50); zero modeled FP32 is not zero executed FMA.

- **marlin:** The HMMA interval spans stripe computation AND conditional reduction/writeback: 0x4200 can jump to 0x6a00. Mutually exclusive paths and the 0x4c50 lock poll all get one body weight; neither reduction frequency nor spin trips are recovered.

- **flash_attn2:** The short HMMA interval overlaps, but does not contain, the 600-instruction KV back edge (0x38c0–0x5e30; 128 HMMA, 34 MUFU). Repeated softmax/rescaling and the output path are not priced by their trips; modeled FP32 and SFU are both zero.

## Interpretation / 分案例解释

- **CUTLASS:** The tensor anchor survives the early EXIT but epilogue FMA does not. At m1024 the fixed-mix count deficit costs only 339 modeled cycles, while the model charges 11,627 cycles for incomplete compute/memory overlap. At m2048 excess predicted DRAM is below the L2 roof; it does not explain the +17.33% error. 漏算非张量指令与偏高的单位指令耗时相抵。

- **Marlin:** The same padded MMA geometry gives both batches the same modeled mix. At fixed mix, the ~70% excess work adds only ~1.5k modeled cycles: tensor dominates and only a quarter of SIMT is charged alongside it. Barrier stalls are 9.77% / 10.31%, modeled drain is zero, and both launches read/write zero measured DRAM bytes. Synchronization is a candidate for the remaining underestimate, not a measured missing-cycle total. 归约分支重复计费，但同步代价可能低估。

- **FlashAttention-2:** At s1024 missing repeated FMA/XU work coexists with an explicit +52,024-cycle overlap charge; excess DRAM bytes are non-binding. At s4096 the 0% modeled hit versus 95.52% measured puts 2.249 GB on DRAM instead of 0.137 GB. Substituting measured tier bytes alone removes 4.162M cycles, almost the entire net overprediction despite the instruction deficit. 短序列两项抵消；长序列缓存层级错判主导总误差。

## Four blind spots and v8.0 priorities / 四个盲区与修正顺序

1. **P0, path weights.** `fast_profiler/vprof.py:120` (`loop_regions`) slices lexical back edges; `:465`, `:476`, `:491` and `:503` (`warp_instruction_mix`) pick one interval, multiply it, truncate outside at EXIT, then reset tensor count. Build a control-flow graph with conditional exits and weights for K tiles, stripe reductions and causal KV tiles. Validate per-PC/block counts on held-out shapes.

2. **P0, residency.** `resident_hit_rate` (`:408`) interpolates warm streaming samples by footprint; `multi_regime_cycles` (`:568`, `:575`) turns that scalar into DRAM bytes. Model KV tile reuse distance and scheduling order. Test fixed traffic with shuffled tile order and warm/cold runs; validate L2 **and** DRAM bytes before cycles.

3. **P1, pipe service.** `classify`/`_classify` (`:236`, `:253`) group opcode names, not AD102 issue pipes; `occupancy` (`:398`) gives a residency ceiling and `multi_regime_cycles` (`:535`, `:547`, `:553`) converts it and coarse pipe maxima into service. Split uniform, packed math, conversion and LSU classes; validate issue-active and pipe throughput across residency sweeps, not just total warps.

4. **P1, overlap and synchronization.** `multi_regime_cycles` (`:556`, `:560`, `:583`, `:588`, `:597`, `:613`) uses fixed overlap, residency-divided latency, optional staged rounds (absent here), and fixed wave costs. Model async producer/consumer and lock dependencies. Vary stage depth and stripe splits at fixed MMA work; validate barrier/scoreboard trends separately from wall time.

Reproduce / 复核: `python3 scripts/analyze_sota_error_attribution.py --check`. No model fitting or frozen-file edits.
