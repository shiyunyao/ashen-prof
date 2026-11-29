# v8.0 白盒模型升级 / White-box model upgrade

- **控制流 / Control flow:** 按自然循环与条件退出加权指令路径。 CFG natural loops and predicated `EXIT` weight paths by the work actually executed.
- **执行管线 / Execution pipes:** 按 AD102 管线区分指令。 AD102 classification distinguishes Uniform, FP64 and `LDGSTS` instead of treating them as generic work.
- **缓存驻留 / Cache residency:** 用并发分块的复用距离估计 L2 驻留，并保留跨启动热缓存溢出下限。 Concurrent tile reuse distance sets L2 residency, subject to a warm-cache cross-launch spill floor.
- **异步与同步 / Overlap and waits:** 多级异步拷贝可隐藏延迟，但 CTA 屏障仍需等待。 Multi-stage `LDGSTS` overlaps copy and compute; CTA barrier and sync drain add exposed wait time.

各格均为 v7.0 → v8.0。误差以 NCU 为基准，正值为高估；L2 列为预测命中率。 Each cell reads v7.0 → v8.0. Errors are signed against NCU; MB is decimal. Cancelled kcycles count opposing work and service errors that mask each other, not time saved.

## Table 1 — Original 6 SOTA Cases / 原始算例

| Case / 算例 | Warp Inst Error % | DRAM Error MB | L2 Hit % | Cycle Error % | Cancelled kcycles |
|---|---:|---:|---:|---:|---:|
| `cutlass_m1024` | -15.87 → +12.18 | +0.000 → +0.000 | 100.00 → 100.00 | +9.02 → -2.94 | 14.09 → 8.79 |
| `cutlass_m2048` | -4.51 → +3.46 | +172.788 → +2.115 | 83.32 → 98.97 | +17.33 → +4.14 | 54.92 → 0.00 |
| `marlin_b1` | +70.36 → +6.86 | +0.066 → +0.066 | 99.72 → 99.72 | -9.25 → -23.90 | 19.91 → 2.17 |
| `marlin_b16` | +69.94 → +6.60 | +0.105 → +0.105 | 99.71 → 99.71 | -7.37 → -24.73 | 20.67 → 2.15 |
| `flash_attn2_s1024` | -51.33 → +10.99 | +46.428 → +1.879 | 82.30 → 96.26 | -8.69 → -16.52 | 246.27 → 36.40 |
| `flash_attn2_s4096` | -48.14 → +3.08 | +2111.824 → -2.105 | 0.00 → 94.01 | +161.55 → -8.37 | 3749.34 → 74.97 |

## Table 2 — 3 Unseen Held-Out SOTA Cases / 未见留出算例

包含未见的 `Marlin<256, 4, 8, 8, 4, 8>` SASS 模板及 96–128 MiB 的 L2 溢出形状。 The held-out set tests a new Marlin SASS template and shapes whose footprints spill beyond L2.

| Case / 算例 | Warp Inst Error % | DRAM Error MB | L2 Hit % | Cycle Error % | Cancelled kcycles |
|---|---:|---:|---:|---:|---:|
| `cutlass_m4096` | -4.51 → +3.46 | +2113.193 → +32.819 | 0.00 → 95.38 | +200.24 → +4.09 | 204.03 → 0.00 |
| `marlin_b64` | +109.38 → +5.97 | +0.262 → +0.262 | 99.64 → 99.64 | -5.46 → -17.62 | 93.14 → 6.23 |
| `flash_attn2_s2048` | -49.29 → +5.92 | +1037.965 → -2.222 | 0.00 → 88.53 | +161.50 → -10.35 | 2040.27 → 73.50 |

## 结果解读 / Interpretation

Marlin 的指令高估由 69.9–109.4% 降至 6.0–6.9%，抵消减少后，总周期低估 17.6–24.7%。 Correcting the instruction overcount exposes a service-side shortfall previously masked by excess work. The residual cycle underestimate is consistent with underpriced synchronization and waits; it is not a direct measurement of wait latency.

**零回归 / Zero regression:** `check_v8_model.py` verifies v6.1 (52/52 rows byte-identical) and v7.0 VAAI (8/8 predictions exact; 4/4 naive/optimized orderings preserved). 旧版结果与优化排序均保持不变。

数据来源 / Comparison inputs: `v8_0/v8_vs_v7_comparison.csv`, `v8_0/heldout_v8_vs_v7.csv`.
