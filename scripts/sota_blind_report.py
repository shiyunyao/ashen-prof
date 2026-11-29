"""Render or check the bilingual report using only the blind and baseline CSVs."""

import argparse
import csv
import math
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / 'results'
REPORT = RESULTS / 'SOTA_BLIND_REPORT.md'
CYCLES = 'gpc__cycles_elapsed.max'
INST = 'sm__inst_executed.sum'
TENSOR = 'sm__inst_executed_pipe_tensor.sum'
STALL = 'smsp__warp_issue_stalled_{}_per_warp_active.pct'


def records(path):
    with (RESULTS / path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def number(row, field):
    return float(row[field])


def render():
    rows = records('sota_blind/sota_blind_results.csv')
    truth = {row['case']: row for row in records('sota_blind/sota_ground_truth_ncu.csv')}
    pred = {row['case']: row for row in rows}
    baseline, = (row for row in records('v7_0/vaai_ground_truth_ncu.csv')
                 if row['kernel_key'] == 'prefill_gemm_optimized')
    cut = truth['cutlass_m1024']
    long = truth['flash_attn2_s4096']
    long_pred = pred['flash_attn2_s4096']
    if not (len(rows) == len(pred) == len(truth) == 6 and pred.keys() == truth.keys()):
        raise ValueError('incomplete comparison')
    if number(baseline, TENSOR) != number(cut, TENSOR):
        raise ValueError('baseline tensor work differs')
    table = []
    for row in rows:
        case = row['case']
        ncu = truth[case]
        measured = number(ncu, CYCLES)
        predicted = number(row, 'vprof_cycles')
        error = 100 * (predicted - measured) / measured
        for key, metric in [('ncu_cycles', CYCLES), ('ncu_warp_inst', INST),
                            ('ncu_tensor_inst', TENSOR), ('vprof_tensor_inst', TENSOR),
                            ('shared_bytes', 'launch__shared_mem_per_block_dynamic'),
                            ('registers_per_thread', 'launch__registers_per_thread')]:
            expected = number(ncu, metric)
            if key == 'shared_bytes':
                expected += number(ncu, 'launch__shared_mem_per_block_static')
            if number(row, key) != expected:
                raise ValueError(f'{case}: {key} mismatch')
        if not math.isclose(error, number(row, 'signed_error_pct'), abs_tol=1e-12):
            raise ValueError(f'{case}: signed error mismatch')
        stalls = ' / '.join(f'{number(ncu, STALL.format(kind)):.2f}'
                           for kind in ('math_pipe_throttle', 'long_scoreboard', 'barrier'))
        table.append(f"| `{case}` | {measured:,.0f} | {predicted:,.0f} | {error:+.2f}% | "
                     f"{number(ncu, INST):,.0f} | {number(row, 'vprof_warp_inst'):,.0f} | "
                     f"{row['regime']} | {stalls} |")
    return f"""# Frozen VProf v7.0: SOTA blind test / 冻结模型盲测

**Finding / 结论.** The source-derived tensor counts match every measured tensor count. This does not guarantee cycle accuracy: the largest miss is long causal attention, where the model charges repeated KV reads to DRAM. 张量指令数全部命中，但长序列注意力的缓存复用被误判为显存流量。

| Case | NCU cycles | VProf cycles | Signed error | NCU warp inst. | VProf warp inst. | Predicted regime | NCU stalls: math / scoreboard / barrier (%) |
|---|---:|---:|---:|---:|---:|---|---:|
{chr(10).join(table)}

Positive error means VProf predicts more cycles than NCU measured; cycles are displayed rounded, errors use the unrounded predictions. Stall percentages are per active warp, not fractions of elapsed cycles. Regime labels are predictions, not NCU classifications. 正误差表示预测偏慢；停顿比例不能直接解释为耗时占比。

## CUTLASS vs. hand-written prefill / 同等张量工作的代价

`prefill_gemm_optimized` and `cutlass_m1024` both execute **{number(cut, TENSOR):,.0f} tensor instructions**. Measured cycles fall from **{number(baseline, CYCLES):,.0f} to {number(cut, CYCLES):,.0f}**: a **{number(baseline, CYCLES) / number(cut, CYCLES):.3f}×** speedup. Total warp instructions fall from {number(baseline, INST):,.0f} to {number(cut, INST):,.0f}, a factor of {number(baseline, INST) / number(cut, INST):.2f}. Long-scoreboard stalls drop from {number(baseline, STALL.format('long_scoreboard')):.2f}% to {number(cut, STALL.format('long_scoreboard')):.2f}%. Both CUTLASS shapes show math-pipe pressure, not a dominant long-scoreboard stall.

The hand-written kernel copies operands in scalar loops and synchronizes around each tile. CUTLASS uses vectorized async staging and reuses larger tiles. The measurements support a real cost for instructions outside the tensor operations (the **versatility/control tax**); they do not isolate control flow as the sole cause. The output types also differ: single precision for prefill, half precision for CUTLASS. 同样的张量工作，外围指令和等待显著减少；这不是只改变控制流的消融实验。

## Blind spots / 盲区

- **CUTLASS:** Cycle predictions are high even though warp instruction estimates are low. The frozen model adds a fixed overlap term (α = {number(long_pred, 'overlap_alpha'):g}) to competing compute and transfer costs. A pipelined kernel can hide more of the smaller cost. This is a hypothesis, not an estimate of α from these cases. 固定重叠系数不能区分流水线深度。
- **Marlin:** Both batches execute {number(truth['marlin_b1'], TENSOR):,.0f} tensor instructions because both compute a padded M tile. Both measure {number(truth['marlin_b1'], 'dram__bytes.sum'):,.0f} DRAM bytes. Yet VProf overcounts warp instructions while underpredicting time. Its shortest MMA loop plus a common outside-loop cost does not distinguish predicated paths and stripe reductions; its latency roof does not explicitly schedule async waits or lock dependencies. The recorded barrier stalls make those useful targets to test. 批量变小不等于张量工作减少；周期误差较小也不代表指令模型准确。
- **FlashAttention:** Warp instructions are undercounted at both lengths. In the long case VProf estimates {number(long_pred, 'l2_traffic_bytes'):,.0f} L2 bytes, close to NCU's {number(long, 'lts__t_bytes.sum'):,.0f}, but assigns {number(long_pred, 'dram_traffic_bytes'):,.0f} bytes to DRAM versus {number(long, 'dram__bytes.sum'):,.0f} measured. The measured L2 sector hit rate is {number(long, 'lts__t_sector_hit_rate.pct'):.2f}%. Math throttling dominates the listed stalls. The streaming-footprint approximation misses reuse across causal query tiles; the primary error is **where bytes are served**, not the number of tensor instructions. 长序列总访问量估算接近实测，但访问层级判错，周期因此严重高估。

**v8.0 research / 后续实验:** Sweep query-tile order and warm/cold cache state at fixed geometry to test reuse distance. Vary async stage depth at fixed arithmetic to separate copy overlap from exposed latency. Validate path-weighted counts for softmax, predication, and stripe reductions against held-out instruction and stall counters before evaluating cycles. 保持本版冻结，用独立留出集验证新机制。

## Audit trail / 复核

The generator reads no profiler data. CUTLASS counts per-CTA input reads and a write-only epilogue. Marlin uses the small-M dispatch and the longest CTA stripe for serialized iterations, counts predicated A/C payloads, partial C write/read pairs, and compulsory lock accesses; extra spin polls are unknown. FlashAttention counts whole diagonal MMA tiles, mean causal KV iterations, and output plus log-sum-exp writes. The attention input represents mean work, not a measured CTA-tail correction.

The runner selects one SASS function per case and adds launch-time dynamic shared memory to the static `.res` allocation before occupancy modeling. `cudaFuncSetAttribute` sets the opt-in limit; the launch specifies the allocation. All predictions precede the measurement join. 只在预测结束后读取实测值；未按实测数据调参。

Sources: `sota_blind/sota_ground_truth_ncu.csv`, `sota_blind/sota_blind_results.csv`, `v7_0/vaai_ground_truth_ncu.csv` (paths relative to this report). Recheck from the repository root with `python3 scripts/sota_blind_report.py --check`.
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    expected = render()
    if parser.parse_args().check:
        if REPORT.read_text() != expected:
            raise SystemExit('report differs from CSV-backed rendering')
        print('report verified against blind and baseline CSVs')
    else:
        REPORT.write_text(expected)
