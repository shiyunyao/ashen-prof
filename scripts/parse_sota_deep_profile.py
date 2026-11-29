#!/usr/bin/env python3
"""Consolidate six single-launch SOTA raw NCU reports (base units)."""
import argparse
import csv
import io
import math
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from parse_sota_ncu import CASES, ROOT, read_raw


PIPE_INST = tuple(f"sm__inst_executed_pipe_{pipe}.sum" for pipe in
                  "tensor fma alu lsu xu uniform cbu adu fp64".split())
STALLS = tuple(f"smsp__warp_issue_stalled_{reason}_per_warp_active.pct" for reason in
               "selected not_selected math_pipe_throttle long_scoreboard short_scoreboard barrier "
               "wait mio_throttle lg_throttle drain no_instruction branch_resolving membar".split())
METRICS = (
    "gpc__cycles_elapsed.max", "gpu__time_duration.sum", "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__issue_active.avg.pct_of_peak_sustained_elapsed",
    *(f"sm__pipe_{pipe}.avg.pct_of_peak_sustained_elapsed" for pipe in
      ("tensor_cycles_active_v2", "fma_cycles_active", "alu_cycles_active")),
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "sm__inst_executed.sum", *PIPE_INST, "smsp__inst_executed.sum",
    "smsp__thread_inst_executed.sum", "smsp__thread_inst_executed_pred_on.sum", *STALLS,
    "dram__bytes.sum", "lts__t_bytes.sum", "lts__t_sector_hit_rate.pct", "l1tex__t_sector_hit_rate.pct",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
)
OUTPUT = ROOT / "results/sota_blind/sota_deep_profile_ncu.csv"


def check_metrics():
    bases = dict.fromkeys(metric.split('.')[0] for metric in METRICS)
    report = subprocess.check_output([
        "/usr/local/cuda-13.4/bin/ncu", "--config-file", "0", "--chips", "ad102", "--query-metrics-mode",
        "suffix", "--csv", "--metrics", ",".join(bases),
    ], text=True)
    available = {row['Metric name'] for row in csv.DictReader(io.StringIO(report)) if row['ad102'] == '1'}
    missing = set(METRICS) - available
    if missing:
        raise ValueError("missing AD102 metrics: " + ", ".join(sorted(missing)))
    print(f"Verified {len(METRICS)} AD102 metrics")


def parse_case(run_dir, case, library, shape):
    _, raw = read_raw(run_dir / f"{case}.csv")
    record = dict(case=case, library=library, shape=shape, kernel_name=raw.get("Kernel Name", ""))
    for metric in METRICS:
        text = raw.get(metric, "").replace(",", "").strip()
        try:
            value = int(text) if text.isdigit() else float(text)
            if not math.isfinite(value) or value < 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"{case}: invalid or missing {metric}: {text!r}") from None
        record[metric] = value
    for metric in ("sm__inst_executed.sum", "smsp__inst_executed.sum", "smsp__thread_inst_executed.sum"):
        if not record[metric]:
            raise ValueError(f"{case}: zero {metric}; instruction ratio undefined")
    pipe_sum = sum(record[metric] for metric in PIPE_INST)
    record.update(
        pipe_sum_inst=pipe_sum,
        pipe_sum_coverage_pct=100 * pipe_sum / record['sm__inst_executed.sum'],
        thread_pred_on_ratio=record['smsp__thread_inst_executed_pred_on.sum'] / record['smsp__thread_inst_executed.sum'],
        smem_bank_conflict_ratio=record['l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum'] /
                                 max(1, record['l1tex__data_pipe_lsu_wavefronts_mem_shared.sum']),
        stall_sum_pct=math.fsum(record[metric] for metric in STALLS),
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--metrics', action='store_true', help='print NCU metric list')
    modes.add_argument('--check-metrics', action='store_true', help='query offline AD102 metric catalog')
    modes.add_argument('--check', action='store_true', help='verify the consolidated CSV without writing')
    parser.add_argument('run_dir', type=Path, nargs='?')
    args = parser.parse_args()
    if args.metrics:
        print(','.join(METRICS))
    elif args.check_metrics:
        check_metrics()
    elif args.run_dir is None:
        parser.error('run_dir is required when parsing')
    else:
        rows = [parse_case(args.run_dir, case, *shape) for case, shape in CASES.items()]
        if args.check:
            with OUTPUT.open(newline='') as handle:
                if list(csv.DictReader(handle)) != [{key: str(value) for key, value in row.items()} for row in rows]:
                    raise SystemExit(f'{OUTPUT}: differs from raw NCU reports')
            return
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', newline='', dir=OUTPUT.parent, delete=False) as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        Path(handle.name).replace(OUTPUT)
        print(OUTPUT)


if __name__ == '__main__':
    main()
