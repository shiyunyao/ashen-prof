# v8.1 Residual Attribution / v8.1 残差归因

## Finding / 结论

**EN.** The Marlin and FlashAttention-2 shortfalls are not explained by a single measured “missing cycle” counter. The strongest physical evidence is (1) synchronization/dependency exposure, especially Marlin's CTA barrier and async producer-consumer handoff; (2) SIMT service undercount from the static instruction/CPI abstraction, notably repeated FlashAttention softmax/rescaling and address/control work; and (3) latency overlap and residency being represented by scalar averages rather than per-warp readiness. The sub-1% Marlin L2-hit delta is too small to explain a 24% cycle gap. Flash s4096’s hit-rate error is larger but still does not by itself identify the whole residual.

**中文。** Marlin 与 FlashAttention-2 的低估不能归因于单个已测“缺失周期”计数器。最有力的物理线索是：(1) 同步/依赖等待暴露，尤其 Marlin 的 CTA 屏障及异步生产者-消费者交接；(2) 静态指令/CPI 抽象低估 SIMT 服务量，FlashAttention 的重复 softmax/重缩放及地址/控制工作尤为相关；(3) 用标量平均值而非逐 warp 就绪状态建模延迟隐藏。Marlin 不到 1% 的 L2 命中率差异不足以解释约 24% 周期差。Flash s4096 命中率误差更明显，但仍不能单独解释全部残差。

## Zero-fit v8.1 hypotheses / 零拟合物理假设

- **Exposed barrier handoff:** derive producer-to-consumer wait from dynamic `LDGSTS` groups, `BAR`/`DEPBAR` ordering, stage count, and measured/architectural completion latency; only charge dependency edges not hidden by independent warps. Do not multiply static BAR count by an arbitrary penalty.
- **Dependency-aware issue bound:** construct SASS dependency chains by opcode class (MUFU/SFU, shared LDS/LDSM, integer address generation, tensor issue); bound issue by the maximum chain-ready/service time and available resident warps, not a tuned CPI multiplier.
- **Reuse-aware memory latency:** use L2/DRAM sector counts and outstanding requests to calculate exposed latency; do not infer a cycle penalty from hit-rate percentage alone.

**Compatibility gate.** These remain proposals, not patched equations. Apply them as additive, nonnegative exposed costs only when corresponding SASS dependency evidence exists, leaving CUTLASS tensor throughput and memory roof unchanged. Before adoption, rerun frozen v6.1 (52/52), v7.0 VAAI (8/8), and all CUTLASS shapes; no claim of non-regression is possible from this diagnostic-only phase.

## Evidence limits / 证据边界

The six-case deep profile supplies full stall and pipe metrics; held-out NCU CSV supplies only long-scoreboard, math-pipe-throttle, and barrier stalls, and lacks the full deep-profile pipe/occupancy set. Empty fields are unavailable, not zero. Warp-stall percentages overlap and are not additive cycle shares. `sm__warps_active` is reported as a peak-warp-normalized estimate.

- `cutlass_m1024`: -3.03% cycles; predicted/measured CPI 0.04368/0.05053; top measured stalls: math_pipe_throttle:67.75%; wait:16.62%; long_scoreboard:2.44%
- `cutlass_m2048`: +4.13% cycles; predicted/measured CPI 0.02550/0.02534; top measured stalls: math_pipe_throttle:73.14%; wait:17.19%; long_scoreboard:0.46%
- `marlin_b1`: -23.86% cycles; predicted/measured CPI 0.00595/0.00835; top measured stalls: math_pipe_throttle:47%; wait:13.26%; barrier:9.77%
- `marlin_b16`: -24.43% cycles; predicted/measured CPI 0.00609/0.00860; top measured stalls: math_pipe_throttle:45.7%; wait:12.98%; barrier:10.31%
- `flash_attn2_s1024`: -17.44% cycles; predicted/measured CPI 0.01181/0.01587; top measured stalls: math_pipe_throttle:65.58%; wait:11.32%; barrier:3.58%
- `flash_attn2_s4096`: -9.82% cycles; predicted/measured CPI 0.01333/0.01524; top measured stalls: math_pipe_throttle:67.46%; wait:10.59%; barrier:4.67%
- `cutlass_m4096`: +4.09% cycles; predicted/measured CPI 0.02546/0.02530; top measured stalls: math_pipe_throttle:73.24%; long_scoreboard:0.47%; barrier:0.42%
- `marlin_b64`: -17.62% cycles; predicted/measured CPI 0.01282/0.01649; top measured stalls: math_pipe_throttle:65.77%; barrier:5.06%; long_scoreboard:2.4%
- `flash_attn2_s2048`: -10.35% cycles; predicted/measured CPI 0.01273/0.01504; top measured stalls: math_pipe_throttle:65.78%; barrier:4.37%; long_scoreboard:3.73%