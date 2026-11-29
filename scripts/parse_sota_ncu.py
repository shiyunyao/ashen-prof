#!/usr/bin/env python3
"""Parse the six raw NCU CSV reports from the SOTA blind collection."""
import argparse
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "cutlass_m1024": ("cutlass", "m1024"), "cutlass_m2048": ("cutlass", "m2048"),
    "marlin_b1": ("marlin", "b1"), "marlin_b16": ("marlin", "b16"),
    "flash_attn2_s1024": ("flash_attn2", "s1024"), "flash_attn2_s4096": ("flash_attn2", "s4096"),
}
METRICS = (
    "gpc__cycles_elapsed.max", "gpu__time_duration.sum", "sm__inst_executed_pipe_tensor.sum",
    "sm__inst_executed.sum", "smsp__thread_inst_executed.sum", "dram__bytes.sum", "lts__t_bytes.sum",
    "l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct", "Grid Size", "Block Size",
    "launch__registers_per_thread", "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
)


def read_raw(path):
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    header_index = next((i for i, row in enumerate(rows) if row and row[0] == "ID"), None)
    if header_index is None or header_index + 2 >= len(rows):
        raise ValueError(f"{path}: malformed NCU raw CSV")
    header = rows[header_index]
    units = dict(zip(header, rows[header_index + 1]))
    records = [dict(zip(header, row)) for row in rows[header_index + 2:] if row and row[0].isdigit()]
    if len(records) != 1:
        raise ValueError(f"{path}: expected one kernel record, got {len(records)}")
    return units, records[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path, nargs="?", default=ROOT / "results/evidence/sota_blind_ncu_raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/sota_blind/sota_ground_truth_ncu.csv")
    args = parser.parse_args()
    output_rows = []
    for case, (library, shape) in CASES.items():
        units, row = read_raw(args.raw_dir / f"{case}.csv")
        record = {"case": case, "library": library, "shape": shape,
                  "kernel_name": row.get("Kernel Name", "").split("(")[0].strip(),
                  "device": row.get("Device", ""), "compute_capability": row.get("CC", "")}
        for metric in METRICS:
            col = metric
            if col not in row:
                aliases = {
                    "launch__registers_per_thread": "Registers Per Thread",
                    "launch__shared_mem_per_block_static": "Static SMem",
                    "launch__shared_mem_per_block_dynamic": "Dynamic SMem",
                }
                col = aliases.get(metric, metric)
                if col not in row:
                    raise ValueError(f"{case}: NCU CSV missing {metric}")
            text = row[col].strip()
            if metric in ("Grid Size", "Block Size"):
                record[metric.lower().replace(" ", "_")] = text
                continue
            value = float(text.replace(",", ""))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{case}: invalid {metric} value {text!r}")
            record[metric] = value
            record[f"{metric}__unit"] = units.get(col, "")
        output_rows.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
