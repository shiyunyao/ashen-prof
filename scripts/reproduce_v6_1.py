#!/usr/bin/env python3
"""Reproduce the frozen v6.1 offline Tier 2 regression dataset."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
RESULTS = ROOT / "results" / "v6_1"
CACHE = ROOT / "fast_profiler" / "cache_v6_1"
HARDWARE = ROOT / "results" / "hw_params_4090.json"
VPROF_PATH = ROOT / "fast_profiler" / "vprof.py"

QWEN_OPERATORS = [
    "rmsnorm_attn",
    "qkv_proj",
    "decode_attention_splitk",
    "decode_attention_reduce",
    "o_proj",
    "rmsnorm_mlp",
    "gate_up_proj",
    "silu_mul",
    "down_proj",
    "lm_head",
]
BASIC_WORKLOADS = ["vec_add", "gemv", "gemm_simt", "rmsnorm", "transpose", "softmax"]


def load_vprof() -> Any:
    spec = importlib.util.spec_from_file_location("vprof_v6_1", VPROF_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {VPROF_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dominant_stall(row: dict[str, str]) -> str:
    if row.get("dominant_stall"):
        return row["dominant_stall"]
    candidates = {
        "long_scoreboard": float(row.get("long_scoreboard_stall_pct", 0.0)),
        "math_pipe_throttle": float(row.get("math_pipe_throttle_stall_pct", 0.0)),
        "barrier": float(row.get("barrier_stall_pct", 0.0)),
    }
    return max(candidates, key=candidates.get)


def profile_group(
    vprof: Any,
    hardware: dict[str, Any],
    binary: Path,
    manifest: Path,
    sass_cache: Path,
    resource_cache: Path,
    workloads: Iterable[str],
) -> tuple[list[dict[str, Any]], float, float]:
    load_started = time.perf_counter()
    sections = vprof.parse_sass(vprof.load_sass(binary, sass_cache))
    resources = vprof.parse_resources(binary, resource_cache)
    load_ms = (time.perf_counter() - load_started) * 1000.0

    rows: list[dict[str, Any]] = []
    model_started = time.perf_counter()
    for workload in workloads:
        started = time.perf_counter()
        spec = vprof.load_spec(manifest, workload, "optimized")
        section = vprof.select_section(sections, spec["kernel_key"])
        resource = resources.get(section["name"], {})
        result = vprof.model(workload, "optimized", hardware, spec, section, resource)
        result["profile_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        rows.append(result)
    model_ms = (time.perf_counter() - model_started) * 1000.0
    return rows, load_ms, model_ms


def qwen_regression(
    vprof: Any,
    hardware: dict[str, Any],
    model: str,
    layers: int,
    binary_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    truth_path = RESULTS / f"{model}_ground_truth_ncu.csv"
    binary = ROOT / "workloads" / binary_name
    truth = read_csv(truth_path)
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for seq_len in (512, 4096):
        manifest = ROOT / "workloads" / f"{model}_manifest_seq{seq_len}.json"
        sass_cache = CACHE / f"{binary_name}.sass"
        resource_cache = CACHE / f"{binary_name}.res"
        ground_truth = {
            row["operator"]: row
            for row in truth
            if row["seq_len"] == str(seq_len) and row["layer"] == "0"
        }
        workloads = [f"{model}_{operator}" for operator in QWEN_OPERATORS]
        predicted, load_ms, model_ms = profile_group(
            vprof,
            hardware,
            binary,
            manifest,
            sass_cache,
            resource_cache,
            workloads,
        )
        ncu_total = 0.0
        vprof_total = 0.0
        for result, operator in zip(predicted, QWEN_OPERATORS):
            ncu_cycles = float(ground_truth[operator]["ncu_gpc_cycles"])
            predicted_cycles = float(result["predicted_cycles"])
            all_rows.append(
                {
                    "model": model,
                    "seq_len": seq_len,
                    "operator": operator,
                    "vprof_predicted_cycles": predicted_cycles,
                    "ncu_gpc_cycles": ncu_cycles,
                    "relative_error_pct": (predicted_cycles - ncu_cycles)
                    / ncu_cycles
                    * 100.0,
                    "predicted_bottleneck": result["bottleneck"],
                    "ncu_dominant_stall": dominant_stall(ground_truth[operator]),
                    "ncu_l2_sector_hit_rate_pct": ground_truth[operator].get(
                        "l2_sector_hit_rate_pct", ""
                    ),
                    "wave_overhead_cycles": result["wave_overhead_cycles"],
                    "loop_count": result["loop_count"],
                    "critical_path_cycles": result["critical_path_cycles"],
                    "status": "success",
                }
            )
            multiplier = 1 if operator == "lm_head" else layers
            ncu_total += multiplier * ncu_cycles
            vprof_total += multiplier * predicted_cycles
        summaries.append(
            {
                "model": model,
                "seq_len": seq_len,
                "ncu_total_cycles": ncu_total,
                "vprof_total_cycles": vprof_total,
                "relative_error_pct": (vprof_total - ncu_total) / ncu_total * 100.0,
                "status": "success",
            }
        )
    write_csv(RESULTS / f"{model}_fast_model.csv", all_rows)
    return all_rows, summaries


def basic_regression(vprof: Any, hardware: dict[str, Any]) -> tuple[list[dict[str, Any]], float, float]:
    truth = {
        (row["workload"], row["variant"]): row
        for row in read_csv(RESULTS / "ground_truth_ncu.csv")
    }
    binary = ROOT / "workloads" / "workloads"
    manifest = ROOT / "workloads" / "workload_manifest.json"
    load_started = time.perf_counter()
    sections = vprof.parse_sass(vprof.load_sass(binary, CACHE / "workloads.sass"))
    resources = vprof.parse_resources(binary, CACHE / "workloads.res")
    cache_load_ms = (time.perf_counter() - load_started) * 1000.0

    rows: list[dict[str, Any]] = []
    model_started = time.perf_counter()
    for workload in BASIC_WORKLOADS:
        predictions: dict[str, dict[str, Any]] = {}
        for variant in ("naive", "optimized"):
            started = time.perf_counter()
            spec = vprof.load_spec(manifest, workload, variant)
            section = vprof.select_section(sections, spec["kernel_key"])
            result = vprof.model(
                workload,
                variant,
                hardware,
                spec,
                section,
                resources.get(section["name"], {}),
            )
            result["profile_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
            predictions[variant] = result
            ncu_cycles = float(truth[(workload, variant)]["ncu_gpc_cycles_elapsed"])
            rows.append(
                {
                    "workload": workload,
                    "variant": variant,
                    "ncu_cycles": ncu_cycles,
                    "vprof_cycles": result["predicted_cycles"],
                    "relative_error_pct": (result["predicted_cycles"] - ncu_cycles)
                    / ncu_cycles
                    * 100.0,
                    "vprof_bottleneck": result["bottleneck"],
                    "wave_overhead_cycles": result["wave_overhead_cycles"],
                    "status": "success",
                }
            )
        hardware_opt_faster = float(
            truth[(workload, "optimized")]["ncu_gpc_cycles_elapsed"]
        ) < float(truth[(workload, "naive")]["ncu_gpc_cycles_elapsed"])
        vprof_opt_faster = (
            predictions["optimized"]["predicted_cycles"]
            < predictions["naive"]["predicted_cycles"]
        )
        optimized_row = rows[-1]
        optimized_row["hardware_opt_faster"] = hardware_opt_faster
        optimized_row["vprof_opt_faster"] = vprof_opt_faster
        optimized_row["ordering_correct"] = hardware_opt_faster == vprof_opt_faster
    model_ms = (time.perf_counter() - model_started) * 1000.0
    write_csv(RESULTS / "fast_model_results.csv", rows)
    return rows, cache_load_ms, model_ms


def write_run_manifest(summary: list[dict[str, Any]]) -> None:
    inputs = {
        name: sha256(RESULTS / name)
        for name in (
            "qwen14b_ground_truth_ncu.csv",
            "qwen7b_ground_truth_ncu.csv",
            "ground_truth_ncu.csv",
        )
    }
    outputs = {
        name: sha256(RESULTS / name)
        for name in (
            "qwen14b_fast_model.csv",
            "qwen7b_fast_model.csv",
            "fast_model_results.csv",
            "offline_summary.csv",
        )
    }
    manifest = {
        "schema": "rtx4090_modeling.v6.1",
        "mode": "offline_reproduction",
        "cuda_visible_devices": "not_used",
        "gpu_or_ncu_invoked": False,
        "vprof_sha256": sha256(VPROF_PATH),
        "reproduction_script_sha256": sha256(ROOT / "scripts" / "reproduce_v6_1.py"),
        "hardware_sha256": sha256(HARDWARE),
        "inputs_sha256": inputs,
        "outputs_sha256": outputs,
        "cache_sha256": {
            path.name: sha256(path)
            for path in sorted(CACHE.iterdir())
            if path.is_file()
        },
        "summary": summary,
        "command": "./scripts/reproduce_v6_1.sh",
    }
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    required = [
        HARDWARE,
        VPROF_PATH,
        ROOT / "workloads" / "qwen14b_decode.cu",
        ROOT / "workloads" / "qwen7b_decode.cu",
        ROOT / "workloads" / "workloads.cu",
        CACHE / "qwen14b_decode_v5.sass",
        CACHE / "qwen14b_decode_v5.res",
        CACHE / "qwen7b_decode.sass",
        CACHE / "qwen7b_decode.res",
        CACHE / "workloads.sass",
        CACHE / "workloads.res",
    ]
    required.extend(RESULTS / name for name in (
        "qwen14b_ground_truth_ncu.csv",
        "qwen7b_ground_truth_ncu.csv",
        "ground_truth_ncu.csv",
    ))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing v6.1 inputs:\n" + "\n".join(missing))

    vprof = load_vprof()
    hardware = json.loads(HARDWARE.read_text())
    _, q14_summary = qwen_regression(vprof, hardware, "qwen14b", 48, "qwen14b_decode_v5")
    _, q7_summary = qwen_regression(vprof, hardware, "qwen7b", 28, "qwen7b_decode")
    basic_rows, basic_cache_ms, basic_model_ms = basic_regression(vprof, hardware)
    basic_summary = {
        "model": "basic_6_workloads",
        "ordering_correct": sum(
            bool(row.get("ordering_correct"))
            for row in basic_rows
            if row["variant"] == "optimized"
        ),
        "ordering_total": len(BASIC_WORKLOADS),
        "status": "success",
    }
    summary = q14_summary + q7_summary + [basic_summary]
    failed_statuses = [row for row in basic_rows if row["status"] != "success"]
    ordering_rows = [row for row in basic_rows if row["variant"] == "optimized"]
    if failed_statuses or not all(row["ordering_correct"] for row in ordering_rows):
        raise SystemExit("v6.1 basic workload status or ordering gate failed")
    write_csv(RESULTS / "offline_summary.csv", q14_summary + q7_summary)
    write_run_manifest(summary)

    print(json.dumps({"status": "success", "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
