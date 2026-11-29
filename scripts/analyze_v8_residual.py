#!/usr/bin/env python3
"""Build a read-only v8 residual audit from frozen predictions and NCU profiles."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v8_1'
V8 = ROOT / 'results/v8_0/sota_v8_results.csv'
DEEP = ROOT / 'results/sota_blind/sota_deep_profile_ncu.csv'
HELDOUT = ROOT / 'results/v8_0/heldout_ground_truth_ncu.csv'
COMPARE = ROOT / 'results/v8_0/heldout_v8_vs_v7.csv'
CSV_OUT = OUT / 'v8_residual_attribution.csv'
REPORT = ROOT / 'results/V8_RESIDUAL_ATTRIBUTION.md'
STALLS = ('barrier', 'long_scoreboard', 'short_scoreboard', 'wait', 'mio_throttle',
          'math_pipe_throttle', 'lg_throttle', 'not_selected', 'drain')
PIPES = {'tensor': 'sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_elapsed',
         'fma': 'sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed',
         'alu': 'sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed',
         'lsu': 'sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active',
         'xu': 'sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active'}


def load(path):
    with path.open(newline='') as stream:
        return {row['case']: row for row in csv.DictReader(stream)}


def make_rows():
    v8, deep, held, heldcmp = map(load, (V8, DEEP, HELDOUT, COMPARE))
    records = []
    for case in list(v8) + list(held):
        pred = v8.get(case, {})
        measured = deep.get(case, held.get(case))
        if measured is None:
            raise ValueError(f'missing NCU case {case}')
        cycles = float(measured.get('gpc__cycles_elapsed.max', measured.get('ncu_cycles', 0)))
        warps_inst = float(measured.get('sm__inst_executed.sum', measured.get('ncu_warp_inst', 0)))
        predicted_cycles = float(pred.get('vprof_cycles', 0))
        predicted_inst = float(pred.get('vprof_warp_inst', 0))
        if case in heldcmp:
            comparison = heldcmp[case]
            predicted_cycles = cycles * (1 + float(comparison['v8_cycle_error_pct']) / 100)
            predicted_inst = warps_inst * (1 + float(comparison['v8_warp_inst_error_pct']) / 100)
        row = {'case': case, 'pred_cycles': predicted_cycles, 'ncu_cycles': cycles,
               'cycle_error_pct': (predicted_cycles / cycles - 1) * 100,
               'pred_warp_inst': predicted_inst, 'ncu_warp_inst': warps_inst,
               'pred_cpi': predicted_cycles / predicted_inst if predicted_inst else 0,
               'ncu_cpi': cycles / warps_inst if warps_inst else 0,
               'compute_cycles': pred.get('compute_cycles', ''),
               'mem_cycles': max(float(pred.get('l2_throughput_cycles', 0) or 0),
                                 float(pred.get('dram_throughput_cycles', 0) or 0),
                                 float(pred.get('exposed_latency_cycles', 0) or 0)),
               'sync_cycles': pred.get('barrier_drain_cycles', ''),
               'pipe_bottleneck': pred.get('bottleneck', ''),
               'pred_active_warps': (float(pred.get('ctas_per_sm', 0) or 0) *
                                      (8 if case.startswith('marlin_') else 4)),
               'pred_waves': pred.get('waves', ''),
               'ncu_active_warps': float(measured.get('sm__warps_active.avg.pct_of_peak_sustained_active', 0)) * 64 / 100}
        for pipe, metric in PIPES.items():
            row[f'ncu_pipe_{pipe}_pct'] = measured.get(metric, '')
        stall_values = []
        for stall in STALLS:
            key = f'smsp__warp_issue_stalled_{stall}_per_warp_active.pct'
            value = measured.get(key, '')
            row[f'ncu_stall_{stall}_pct'] = value
            if value != '':
                stall_values.append((float(value), stall))
        row['top3_stalls'] = '; '.join(f'{name}:{value:g}%' for value, name in
                                      sorted(stall_values, reverse=True)[:3])
        records.append(row)
    return records


def report(rows):
    by = {r['case']: r for r in rows}
    marlin = [by[k] for k in by if k.startswith('marlin_')]
    flash = [by[k] for k in by if k.startswith('flash_attn2_')]
    return '''# v8.1 Residual Attribution / v8.1 残差归因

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

''' + '\n'.join(f"- `{r['case']}`: {r['cycle_error_pct']:+.2f}% cycles; predicted/measured CPI {r['pred_cpi']:.5f}/{r['ncu_cpi']:.5f}; top measured stalls: {r['top3_stalls'] or 'limited held-out counters'}" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows = make_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    import io
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    text = buffer.getvalue(); md = report(rows)
    if args.check:
        if not CSV_OUT.exists() or CSV_OUT.read_text() != text or not REPORT.exists() or REPORT.read_text() != md:
            raise SystemExit('v8.1 attribution artifacts differ; rerun without --check')
    else:
        CSV_OUT.write_text(text); REPORT.write_text(md)
    print(f'{CSV_OUT}\n{REPORT}')


if __name__ == '__main__':
    main()
