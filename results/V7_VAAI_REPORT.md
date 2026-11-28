# V7.0 Versatile AI Architecture DSE / 多 regime AI 架构设计空间探索

## Executive Summary / 摘要

V7.0 combines calibrated Ada measurements with a deterministic, offline architecture exploration engine. The model reproduces eight measured VAAI kernel comparisons with the correct optimized-versus-naive ordering in all four pairs. The DSE adds single-knob sensitivity, a bounded normalized resource-budget search, and per-workload counterfactual decomposition. It is a fast screening model, not a replacement for trace-driven simulation or implementation-level PPA.

V7.0 将 Ada 实测参数与确定性离线架构探索结合。模型对八个 VAAI kernel 的 NCU 对比均复现了四组优化/朴素排序。DSE 提供单参数敏感性、受限预算搜索及逐 workload 反事实分解。它用于快速筛选，不替代 trace 仿真或实现级 PPA。

## Phase 1: Measured Hardware / 实测硬件

Values below are read from `results/hw_params_4090_v7.json`:

| Quantity | RTX 4090 measurement |
| --- | ---: |
| Sustained FP16/FP32 HMMA throughput | 165.54 TFLOP/s |
| Dependent HMMA chain latency | 33.03 cycles/warp-HMMA |
| L2-resident read bandwidth | 3,827.36 GB/s |
| DRAM-dominated read bandwidth | 947.11 GB/s |
| Read spill-knee bracket | 48–64 MiB |
| Device | 128 SM, 72 MiB L2, 1,008 GB/s theoretical DRAM |

These are measured/calibrated inputs for the model, not guaranteed clocks or peak specifications. The hardware profile records that frequency locking was unavailable.

以上数值来自 `results/hw_params_4090_v7.json`。它们是模型的实测/校准输入，并非锁频保证或厂商峰值规格；硬件记录明确标注未能锁频。

## Phase 2–3: VAAI Validation / VAAI 验证

Cycles and signed error are taken from `vaai_fast_model.csv`; NCU cycles are joined by workload and variant from `vaai_ground_truth_ncu.csv`. Error is `(VProf / NCU - 1) × 100%`. The model orders optimized below naive in all four pairs (4/4).

| Kernel | Variant | NCU cycles | VProf cycles | Error | Predicted regime | Versatility tax |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Prefill GEMM | Naive | 830,745 | 785,568.817 | -5.44% | Compute-SIMT | 0.7987 |
| Prefill GEMM | Optimized | 172,063 | 155,835.820 | -9.43% | Compute-SIMT | 0.9852 |
| L2 residency | Naive | 904,939 | 929,023.056 | +2.66% | DRAM-Bandwidth | 0.4286 |
| L2 residency | Optimized | 182,485 | 225,120.687 | +23.36% | L2-Bandwidth | 0.4286 |
| MoE routing | Naive | 572,637 | 616,566.455 | +7.67% | Wave-Tail-Skew | 0.8182 |
| MoE routing | Optimized | 383,738 | 389,488.167 | +1.50% | DRAM-Bandwidth | 0.8182 |
| Paged KV | Naive | 2,336,611 | 2,331,908.000 | -0.20% | Latency-Exposed | 0.8046 |
| Paged KV | Optimized | 750,065 | 757,473.007 | +0.99% | DRAM-Bandwidth | 0.7736 |

The Qwen14B seq4096 entry in DSE is a separate end-to-end estimate: the ten operators in the v6.1 manifest are modeled with v7 hardware/model semantics, each of the 48 transformer layers is counted once per operator, and the LM head is counted once. Its RTX 4090 aggregate is 45,136,531.721 modeled cycles. This is not an NCU end-to-end validation row.

Qwen14B seq4096 是单独的端到端估算：使用 v6.1 manifest 中的十个算子，但应用 v7 硬件与模型语义；每层算子计 48 次，LM head 计一次。RTX 4090 聚合预测为 45,136,531.721 cycles。该值不是 NCU 端到端验证结果。

The frozen v6.1 reproduction remains a separate path using `hw_params_4090.json` and its historical caches. Phase 4 validation checks its generated CSVs in an isolated copy for byte identity; no `results/v6_1/*` file is changed by the v7 flow.

## Phase 4: DSE Findings / DSE 发现

All findings below are calculated from the generated `dse_sensitivity.csv`, `dse_pareto.csv`, and `versatility_tax.csv` files. The sensitivity sweep contains 240 workload/knob points; two 32,768-register-capacity MoE cases are marked infeasible because a 1,024-thread CTA cannot reside, rather than being assigned synthetic cycle values. The Pareto grid contains 157 feasible architectures, all within a 1.10 normalized proxy budget.

1. **Tensor peak alone does little for control-heavy prefill.** Raising `tensor_throughput_scale` from 1× to 4× improves optimized prefill by only 1.041× (155,835.820 to 149,673.225 cycles). Halving `non_math_overhead_scale` yields 1.476× (to 105,580.799 cycles). This model classifies the baseline as Compute-SIMT, so the result points to control/integer issue rather than tensor peak as the stronger modeled lever.

   **仅提高 Tensor 峰值对控制开销显著的 Prefill 帮助有限。** `tensor_throughput_scale` 从 1× 增至 4×，优化版仅提升 1.041×；将 `non_math_overhead_scale` 减半则提升 1.476×。模型将基线判为 Compute-SIMT，说明在当前模型中控制/整数发射是更强的杠杆。

2. **Capacity and bandwidth are workload-dependent.** For the L2-residency naive stream, 2× DRAM bandwidth gives 1.987× speedup, while the 144 MiB L2 counterfactual gives 1.000×; Qwen14B decode gives 1.316× under 2× DRAM bandwidth and 1.000× under 144 MiB L2. Only the VAAI stream uses the measured spill curve. The Qwen manifest has no per-operator working-set descriptor: the model treats its weight/KV traffic as DRAM-streamed across layers, so increasing L2 capacity alone cannot create modeled hits. This is an assumption, not a measured cache hit rate. At the 192 MiB sensitivity point, the L2-residency naive stream improves 4.127×. Do not infer that all workloads need a larger cache: the optimized L2-resident stream stays at 1.000× in both counterfactuals.

   **容量与带宽收益取决于 workload。** L2-residency naive 在 DRAM 带宽翻倍时提升 1.987×，而 L2 增至 144 MiB 时为 1.000×；Qwen14B decode 对应为 1.316× 与 1.000×。只有 VAAI stream 使用实测溢出曲线。Qwen manifest 没有逐算子的工作集描述；模型将跨层权重与 KV 流量视为 DRAM 流式访问，因此单独增加 L2 容量不会产生模拟命中。这是建模假设，不是实测命中率。敏感性扫描的 192 MiB 点使 L2-residency naive 提升 4.127×。优化后的 L2-resident stream 在这两种反事实下均为 1.000×。

3. **Irregularity changes the useful lever.** Ideal balancing (`cta_work_skew = 1`) improves naive MoE by 1.583×, while halving DRAM latency improves naive paged-KV by 1.369×. Doubling DRAM bandwidth changes naive paged-KV by only 1.000×, whereas the block-coalesced optimized paged-KV improves 1.952×. The model therefore distinguishes wave-tail and latency-exposed behavior from bandwidth-limited coalesced traffic.

   **不规则访存对应不同优化杠杆。** 理想负载均衡使 naive MoE 提升 1.583×；DRAM 延迟减半使 naive paged-KV 提升 1.369×。naive paged-KV 对 DRAM 带宽翻倍仅为 1.000×，而 block-coalesced 优化版提升 1.952×。模型由此区分 wave-tail、延迟暴露与合并访存带宽瓶颈。

4. **The budgeted versatility gap is measurable but proxy-bound.** Under the 1.10 budget, the best versatile point is `(128 SM, 36 MiB L2, 1,512 GB/s DRAM, 1.5× tensor)` at cost proxy 1.075 and geometric score 1.186×. The specialist reference independently selects the best architecture for each class; the geometric mean of those four optima is 1.284×. Against the best single versatile point, this is a 1.083× gap (8.3%). Seven candidates are Pareto-optimal across the four class scores. The analytical normalized resource-budget proxy uses weights 0.45 SM, 0.20 L2 capacity, 0.20 DRAM bandwidth, and 0.15 tensor scale, normalized to the RTX 4090 = 1.00. It is not silicon area, cost, power, or post-layout PPA.

   **预算内的通用性差距可量化，但受代理指标限制。** 在 1.10 预算下，最佳 versatile 点为 `(128 SM, 36 MiB L2, 1,512 GB/s DRAM, 1.5× tensor)`，成本代理值 1.075，几何平均分 1.186×。四个 workload 类别各自独立优化后，其几何平均分为 1.284×；相对单一 versatile 点的差距为 1.083×（8.3%）。四类得分空间中有七个 Pareto 点。资源预算代理按 SM/L2/DRAM/Tensor 权重 `0.45/0.20/0.20/0.15` 计算并以 RTX 4090=1.00 归一化；它不代表硅面积、成本、功耗或布局后 PPA。

## Method and Limits / 方法与局限

- DSE uses `vprof.model(...)`, calibrated v7 hardware JSON, cached VAAI SASS/resources, and the cached v6.1 Qwen SASS/resources plus seq4096 manifest. No GPU, CUDA toolkit, NCU, network, or third-party Python package is needed.
- The Qwen manifest contains per-kernel decode specs, not a full trace. The aggregate is a weighted sum of model predictions and does not model cross-layer cache state, runtime scheduling, or inter-kernel overlap.
- MoE skew is a static max/mean CTA-work descriptor. It does not estimate a runtime token-to-expert distribution or its variance from traces.
- The area/cost result is a first-order normalized resource proxy, not calibrated PPA. It omits floorplanning, SRAM banking/area, PHY implementation, power, timing closure, and technology-node effects.
- Hardware measurements were collected without a graphics-clock lock. Boost variation remains a source of measurement uncertainty.
- The model uses calibrated regimes and interpolated residency/bandwidth measurements; it is not an address-level cache replacement simulation or cycle-accurate execution trace.
- Two requested sensitivity points (the 32,768 registers/SM setting for both 1,024-thread MoE variants) cannot host one CTA at the cached register use and are reported as infeasible, with cycles/speedup left empty.

- DSE 使用 `vprof.model(...)`、v7 校准硬件 JSON、缓存的 VAAI SASS/资源，以及 v6.1 缓存中的 Qwen SASS/资源和 seq4096 manifest。无需 GPU、CUDA、NCU、网络或第三方 Python 包。
- Qwen manifest 提供逐 kernel decode 描述而非完整 trace；聚合值是加权模型预测，不包含跨层 cache 状态、运行时调度或 kernel 间重叠。
- MoE skew 是静态 CTA 工作量最大值/均值描述，不从 trace 估算运行时 token-expert 分布及其方差。
- 面积/成本结果是一级归一化资源代理，不是校准 PPA；未覆盖 floorplanning、SRAM bank/面积、PHY 实现、功耗、时序收敛与工艺节点影响。
- 硬件测量未锁定 graphics clock，Boost 波动仍会带来测量不确定性。
- 模型使用校准 regime 及插值驻留/带宽数据，不是逐地址 cache 替换仿真或周期精确执行 trace。

## Reproduction / 复现

Run `./scripts/check_repo.sh`, then `./scripts/reproduce_v7_0.sh`. The latter regenerates the eight-row VAAI comparison, all three DSE CSVs, and `results/v7_0/manifest.json` hashes. Run `./scripts/run_v7_dse.sh` to regenerate only the DSE tables. Both runs complete in a few seconds on CPU without GPU or CUDA. The DSE timer measures wall-clock elapsed time (`time.perf_counter()`); host-dependent timings are excluded from deterministic CSVs and the manifest.
