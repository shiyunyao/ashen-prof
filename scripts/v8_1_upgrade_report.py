"""Render or check the bilingual frozen v8.1 evaluation report."""

import argparse
import csv
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / 'results'
REPORT = RESULTS / 'V8_1_UPGRADE_REPORT.md'
VERSIONS = ('v7_0', 'v8_0', 'v8_1')


def table(filename, count, cancelled, divisor):
    with (RESULTS / 'v8_1' / filename).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != count or len({row['case'] for row in rows}) != count:
        raise ValueError(f'{filename}: expected {count} unique cases')
    lines = ['| Case / 用例 | Warp inst error (%) | Cycle error (%) | Cancelled kcycles / 抵消量 |',
             '|---|---:|---:|---:|']
    for row in rows:
        cells = [f"`{row['case']}`"]
        for metric in ('warp_inst_error_pct', 'cycle_error_pct', cancelled):
            values = [float(row[f'{version}_{metric}']) for version in VERSIONS]
            cells.append(' → '.join(f'{value / divisor:.2f}' if metric == cancelled else f'{value:+.2f}'
                                    for value in values))
        lines.append('| ' + ' | '.join(cells) + ' |')
    mape = [mean(abs(float(row[f'{version}_cycle_error_pct'])) for row in rows) for version in VERSIONS]
    lines.append('| **Cycle MAPE** | | **' + ' → '.join(f'{value:.2f}%' for value in mape) + '** | |')
    return '\n'.join(lines)


def render():
    original = table('v8_1_vs_v8_0_comparison.csv', 6, 'cancelled_cycles', 1000)
    heldout = table('heldout_v8_1_comparison.csv', 3, 'cancelled_kcycles', 1)
    return f'''# v8.1 AD102 升级评估 / Frozen upgrade evaluation

白盒模型无拟合参数：张量与标量数学指令共享发射资源；`LDGSTS` 同时占用 LSU 和发射带宽；可独立执行的工作单独计入重叠。张量与标量完全串行是保守的硬件发射假设，并非混合管线吞吐量实测值。

The white-box model has zero fitted parameters. It charges tensor and scalar math to a shared issue resource, counts `LDGSTS` against both LSU and issue capacity, and models independent work separately for overlap. Full tensor–scalar serialization is a conservative hardware-issue assumption, not measured mixed-pipe throughput.

各列版本顺序 / Version order: **v7.0 → v8.0 → v8.1**. 正误差表示高估 / Positive errors mean overprediction. Cycle MAPE is the unweighted mean absolute cycle error percentage / 各用例周期误差绝对百分比的算术平均。

## Table 1 — 原始六例 / Original 6 SOTA cases

{original}

## Table 2 — 三个留出用例 / 3 held-out SOTA cases

冻结模型先完成预测，再读取测量值评分；`v8.1` 实现阶段未读取留出集，但其 `v8.0` 残差已在 Phase 1 归因报告中交叉检视，故不宣称全流程严格盲测。 / The frozen model predicts before the runner reads measurements; the `v8.1` implementation did not inspect this set, though its `v8.0` residuals were cross-checked during Phase 1 diagnosis (so this is a frozen held-out check rather than a strictly untouched blind split).

{heldout}

**残差 / Residuals.** 指令数误差未变；工作量与单位指令服务时间的误差可互相抵消，因此周期接近不代表两者都准确。三个未见形状不足以验证混合管线假设。 / Warp-count errors are unchanged. Opposing errors in instruction count and cycles per instruction can cancel; a close cycle prediction does not validate either component. Three unseen shapes do not establish mixed-pipe throughput.

**零回归 / Zero regression.** `check_v8_model.py` 验证 v6.1 逐行完全一致（52/52）、v7.0 VAAI 预测完全一致（8/8）且排序不变（4/4）。 / v6.1: 52/52 rows exact; v7.0 VAAI: 8/8 predictions exact and 4/4 orderings preserved.
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    text = render()
    if args.check:
        if not REPORT.exists() or REPORT.read_bytes() != text.encode():
            raise SystemExit(f'missing or stale: {REPORT}')
    else:
        REPORT.write_text(text, encoding='utf-8')
