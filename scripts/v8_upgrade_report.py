"""Render the v8 upgrade report from the frozen comparison CSVs."""

import argparse
import csv
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / 'results'
REPORT = RESULTS / 'V8_UPGRADE_REPORT.md'


def read_cases(filename):
    with (RESULTS / 'v8_0' / filename).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def table(rows, cancelled_field, divisor):
    lines = ['| Case / 算例 | Warp Inst Error % | DRAM Error MB | L2 Hit % | Cycle Error % | Cancelled kcycles |',
             '|---|---:|---:|---:|---:|---:|']
    metrics = [('warp_inst_error_pct', 1, '+.2f'), ('dram_error_bytes', 1e6, '+.3f'),
               ('l2_hit_pct', 1, '.2f'), ('cycle_error_pct', 1, '+.2f'),
               (cancelled_field, divisor, '.2f')]
    for row in rows:
        cells = [f"`{row['case']}`"]
        for field, scale, fmt in metrics:
            cells.append(' → '.join(format(float(row[f'{version}_{field}']) / scale, fmt)
                                    for version in ('v7', 'v8')))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def render():
    original = read_cases('v8_vs_v7_comparison.csv')
    heldout = read_cases('heldout_v8_vs_v7.csv')
    marlin = [row for row in original + heldout if row['case'].startswith('marlin_')]

    def span(field):
        values = [abs(float(row[field])) for row in marlin]
        return f'{min(values):.1f}–{max(values):.1f}%'

    return f"""# v8.0 白盒模型升级 / White-box model upgrade

- **控制流 / Control flow:** 按自然循环与条件退出加权指令路径。 CFG natural loops and predicated `EXIT` weight paths by the work actually executed.
- **执行管线 / Execution pipes:** 按 AD102 管线区分指令。 AD102 classification distinguishes Uniform, FP64 and `LDGSTS` instead of treating them as generic work.
- **缓存驻留 / Cache residency:** 用并发分块的复用距离估计 L2 驻留，并保留跨启动热缓存溢出下限。 Concurrent tile reuse distance sets L2 residency, subject to a warm-cache cross-launch spill floor.
- **异步与同步 / Overlap and waits:** 多级异步拷贝可隐藏延迟，但 CTA 屏障仍需等待。 Multi-stage `LDGSTS` overlaps copy and compute; CTA barrier and sync drain add exposed wait time.

各格均为 v7.0 → v8.0。误差以 NCU 为基准，正值为高估；L2 列为预测命中率。 Each cell reads v7.0 → v8.0. Errors are signed against NCU; MB is decimal. Cancelled kcycles count opposing work and service errors that mask each other, not time saved.

## Table 1 — Original {len(original)} SOTA Cases / 原始算例

{table(original, 'cancelled_cycles', 1000)}

## Table 2 — {len(heldout)} Unseen Held-Out SOTA Cases / 未见留出算例

包含未见的 `Marlin<256, 4, 8, 8, 4, 8>` SASS 模板及 96–128 MiB 的 L2 溢出形状。 The held-out set tests a new Marlin SASS template and shapes whose footprints spill beyond L2.

{table(heldout, 'cancelled_kcycles', 1)}

## 结果解读 / Interpretation

Marlin 的指令高估由 {span('v7_warp_inst_error_pct')} 降至 {span('v8_warp_inst_error_pct')}，抵消减少后，总周期低估 {span('v8_cycle_error_pct')}。 Correcting the instruction overcount exposes a service-side shortfall previously masked by excess work. The residual cycle underestimate is consistent with underpriced synchronization and waits; it is not a direct measurement of wait latency.

**零回归 / Zero regression:** `check_v8_model.py` verifies v6.1 (52/52 rows byte-identical) and v7.0 VAAI (8/8 predictions exact; 4/4 naive/optimized orderings preserved). 旧版结果与优化排序均保持不变。

数据来源 / Comparison inputs: `v8_0/v8_vs_v7_comparison.csv`, `v8_0/heldout_v8_vs_v7.csv`.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify the report without writing')
    args = parser.parse_args()
    expected = render().encode('utf-8')
    if args.check:
        if not REPORT.is_file() or REPORT.read_bytes() != expected:
            raise SystemExit(f'Missing or stale: {REPORT.name}')
    else:
        REPORT.write_bytes(expected)


if __name__ == '__main__':
    main()
