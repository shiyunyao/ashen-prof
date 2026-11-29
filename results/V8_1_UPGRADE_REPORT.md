# v8.1 AD102 升级评估 / Frozen upgrade evaluation

白盒模型无拟合参数：张量与标量数学指令共享发射资源；`LDGSTS` 同时占用 LSU 和发射带宽；可独立执行的工作单独计入重叠。张量与标量完全串行是保守的硬件发射假设，并非混合管线吞吐量实测值。

The white-box model has zero fitted parameters. It charges tensor and scalar math to a shared issue resource, counts `LDGSTS` against both LSU and issue capacity, and models independent work separately for overlap. Full tensor–scalar serialization is a conservative hardware-issue assumption, not measured mixed-pipe throughput.

各列版本顺序 / Version order: **v7.0 → v8.0 → v8.1**. 正误差表示高估 / Positive errors mean overprediction. Cycle MAPE is the unweighted mean absolute cycle error percentage / 各用例周期误差绝对百分比的算术平均。

## Table 1 — 原始六例 / Original 6 SOTA cases

| Case / 用例 | Warp inst error (%) | Cycle error (%) | Cancelled kcycles / 抵消量 |
|---|---:|---:|---:|
| `cutlass_m1024` | -15.87 → +12.18 → +12.18 | +9.02 → -2.94 → -0.53 | 14.09 → 8.79 → 8.89 |
| `cutlass_m2048` | -4.51 → +3.46 → +3.46 | +17.33 → +4.14 → +5.85 | 54.92 → 0.00 → 0.00 |
| `marlin_b1` | +70.36 → +6.86 → +6.86 | -9.25 → -23.90 → -10.68 | 19.91 → 2.17 → 2.32 |
| `marlin_b16` | +69.94 → +6.60 → +6.60 | -7.37 → -24.73 → -12.52 | 20.67 → 2.15 → 2.30 |
| `flash_attn2_s1024` | -51.33 → +10.99 → +10.99 | -8.69 → -16.52 → -3.45 | 246.27 → 36.40 → 38.84 |
| `flash_attn2_s4096` | -48.14 → +3.08 → +3.08 | +161.55 → -8.37 → +4.92 | 3749.34 → 74.97 → 0.00 |
| **Cycle MAPE** | | **35.54% → 13.43% → 6.32%** | |

## Table 2 — 三个留出用例 / 3 held-out SOTA cases

冻结模型先完成预测，再读取测量值评分；`v8.1` 实现阶段未读取留出集，但其 `v8.0` 残差已在 Phase 1 归因报告中交叉检视，故不宣称全流程严格盲测。 / The frozen model predicts before the runner reads measurements; the `v8.1` implementation did not inspect this set, though its `v8.0` residuals were cross-checked during Phase 1 diagnosis (so this is a frozen held-out check rather than a strictly untouched blind split).

| Case / 用例 | Warp inst error (%) | Cycle error (%) | Cancelled kcycles / 抵消量 |
|---|---:|---:|---:|
| `cutlass_m4096` | -4.51 → +3.46 → +3.46 | +200.24 → +4.09 → +5.79 | 204.03 → 0.00 → 0.00 |
| `marlin_b64` | +109.38 → +5.97 → +5.97 | -5.46 → -17.62 → -11.94 | 93.14 → 6.23 → 6.42 |
| `flash_attn2_s2048` | -49.29 → +5.92 → +5.92 | +161.50 → -10.35 → +3.03 | 2040.27 → 73.50 → 37.74 |
| **Cycle MAPE** | | **122.40% → 10.69% → 6.92%** | |

**残差 / Residuals.** 指令数误差未变；工作量与单位指令服务时间的误差可互相抵消，因此周期接近不代表两者都准确。三个未见形状不足以验证混合管线假设。 / Warp-count errors are unchanged. Opposing errors in instruction count and cycles per instruction can cancel; a close cycle prediction does not validate either component. Three unseen shapes do not establish mixed-pipe throughput.

**零回归 / Zero regression.** `check_v8_model.py` 验证 v6.1 逐行完全一致（52/52）、v7.0 VAAI 预测完全一致（8/8）且排序不变（4/4）。 / v6.1: 52/52 rows exact; v7.0 VAAI: 8/8 predictions exact and 4/4 orderings preserved.
