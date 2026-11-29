# Frozen VProf v7.0: SOTA blind test / 冻结模型盲测

**Finding / 结论.** The source-derived tensor counts match every measured tensor count. This does not guarantee cycle accuracy: the largest miss is long causal attention, where the model charges repeated KV reads to DRAM. 张量指令数全部命中，但长序列注意力的缓存复用被误判为显存流量。

| Case | NCU cycles | VProf cycles | Signed error | NCU warp inst. | VProf warp inst. | Predicted regime | NCU stalls: math / scoreboard / barrier (%) |
|---|---:|---:|---:|---:|---:|---|---:|
| `cutlass_m1024` | 77,365 | 84,342 | +9.02% | 1,532,416 | 1,289,216 | Compute-Tensor | 67.68 / 2.42 / 1.38 |
| `cutlass_m2048` | 1,092,533 | 1,281,860 | +17.33% | 43,126,784 | 41,181,184 | Compute-Tensor | 73.16 / 0.47 / 0.43 |
| `marlin_b1` | 36,925 | 33,508 | -9.25% | 4,421,266 | 7,531,904 | Compute-Tensor | 46.84 / 4.11 / 9.91 |
| `marlin_b16` | 38,254 | 35,433 | -7.37% | 4,432,034 | 7,531,904 | Compute-Tensor | 45.60 / 4.90 / 10.28 |
| `flash_attn2_s1024` | 378,128 | 345,274 | -8.69% | 24,086,272 | 11,722,752 | Compute-Tensor | 65.51 / 2.58 / 3.59 |
| `flash_attn2_s4096` | 2,577,313 | 6,740,973 | +161.55% | 171,839,360 | 89,112,576 | DRAM-Bandwidth | 67.35 / 2.05 / 4.72 |

Positive error means VProf predicts more cycles than NCU measured; cycles are displayed rounded, errors use the unrounded predictions. Stall percentages are per active warp, not fractions of elapsed cycles. Regime labels are predictions, not NCU classifications. 正误差表示预测偏慢；停顿比例不能直接解释为耗时占比。

## CUTLASS vs. hand-written prefill / 同等张量工作的代价

`prefill_gemm_optimized` and `cutlass_m1024` both execute **524,288 tensor instructions**. Measured cycles fall from **172,063 to 77,365**: a **2.224×** speedup. Total warp instructions fall from 35,463,168 to 1,532,416, a factor of 23.14. Long-scoreboard stalls drop from 39.37% to 2.42%. Both CUTLASS shapes show math-pipe pressure, not a dominant long-scoreboard stall.

The hand-written kernel copies operands in scalar loops and synchronizes around each tile. CUTLASS uses vectorized async staging and reuses larger tiles. The measurements support a real cost for instructions outside the tensor operations (the **versatility/control tax**); they do not isolate control flow as the sole cause. The output types also differ: single precision for prefill, half precision for CUTLASS. 同样的张量工作，外围指令和等待显著减少；这不是只改变控制流的消融实验。

## Blind spots / 盲区

- **CUTLASS:** Cycle predictions are high even though warp instruction estimates are low. The frozen model adds a fixed overlap term (α = 0.25) to competing compute and transfer costs. A pipelined kernel can hide more of the smaller cost. This is a hypothesis, not an estimate of α from these cases. 固定重叠系数不能区分流水线深度。
- **Marlin:** Both batches execute 352,256 tensor instructions because both compute a padded M tile. Both measure 0 DRAM bytes. Yet VProf overcounts warp instructions while underpredicting time. Its shortest MMA loop plus a common outside-loop cost does not distinguish predicated paths and stripe reductions; its latency roof does not explicitly schedule async waits or lock dependencies. The recorded barrier stalls make those useful targets to test. 批量变小不等于张量工作减少；周期误差较小也不代表指令模型准确。
- **FlashAttention:** Warp instructions are undercounted at both lengths. In the long case VProf estimates 2,248,671,232 L2 bytes, close to NCU's 2,249,333,312, but assigns 2,248,671,232 bytes to DRAM versus 136,740,608 measured. The measured L2 sector hit rate is 95.52%. Math throttling dominates the listed stalls. The streaming-footprint approximation misses reuse across causal query tiles; the primary error is **where bytes are served**, not the number of tensor instructions. 长序列总访问量估算接近实测，但访问层级判错，周期因此严重高估。

**v8.0 research / 后续实验:** Sweep query-tile order and warm/cold cache state at fixed geometry to test reuse distance. Vary async stage depth at fixed arithmetic to separate copy overlap from exposed latency. Validate path-weighted counts for softmax, predication, and stripe reductions against held-out instruction and stall counters before evaluating cycles. 保持本版冻结，用独立留出集验证新机制。

## Audit trail / 复核

The generator reads no profiler data. CUTLASS counts per-CTA input reads and a write-only epilogue. Marlin uses the small-M dispatch and the longest CTA stripe for serialized iterations, counts predicated A/C payloads, partial C write/read pairs, and compulsory lock accesses; extra spin polls are unknown. FlashAttention counts whole diagonal MMA tiles, mean causal KV iterations, and output plus log-sum-exp writes. The attention input represents mean work, not a measured CTA-tail correction.

The runner selects one SASS function per case and adds launch-time dynamic shared memory to the static `.res` allocation before occupancy modeling. `cudaFuncSetAttribute` sets the opt-in limit; the launch specifies the allocation. All predictions precede the measurement join. 只在预测结束后读取实测值；未按实测数据调参。

Sources: `sota_blind/sota_ground_truth_ncu.csv`, `sota_blind/sota_blind_results.csv`, `v7_0/vaai_ground_truth_ncu.csv` (paths relative to this report). Recheck from the repository root with `python3 scripts/sota_blind_report.py --check`.
