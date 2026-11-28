#!/usr/bin/env python3
"""Offline multi-regime architecture exploration using the calibrated v7 model."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fast_profiler"))
import vprof

RESULTS = ROOT / "results" / "v7_0"
SENSITIVITY = {
    "sm_count": [64, 96, 128, 160, 192],
    "l2_cache_mib": [16, 36, 72, 128, 192],
    "dram_bw_gb_s": [504, 756, 1008, 1512, 2016],
    "dram_latency_cycles": [300, 450, 613.6, 800],
    "tensor_throughput_scale": [0.5, 1.0, 2.0, 4.0],
    "registers_per_sm": [32768, 65536, 98304],
    "non_math_overhead_scale": [0.25, 0.5, 0.75, 1.0],
}
PORTFOLIO = (
    "prefill_gemm_optimized", "l2_residency_naive", "l2_residency_optimized",
    "moe_routing_naive", "moe_routing_optimized", "paged_kv_naive",
    "paged_kv_optimized", "qwen14b_decode_seq4096",
)
_AGGREGATE_CACHE: dict[str, dict[str, Any]] = {}


def geomean(values: list[float]) -> float:
    return math.prod(values) ** (1 / len(values)) if values else 0.0


def load_profiles(hardware: dict[str, Any]) -> dict[str, tuple[str, str, dict, dict, dict]]:
    vaai_manifest = json.loads((ROOT / "workloads/vaai_manifest.json").read_text())
    qwen_manifest = json.loads((ROOT / "workloads/qwen14b_manifest_seq4096.json").read_text())
    vaai_cache = ROOT / "fast_profiler/cache_v7"
    qwen_cache = ROOT / "fast_profiler/cache_v6_1"
    vaai_sections = vprof.parse_sass((vaai_cache / "vaai_workloads.sass").read_text())
    qwen_sections = vprof.parse_sass((qwen_cache / "qwen14b_decode_v5.sass").read_text())
    vaai_resources = vprof.parse_resources(ROOT / "workloads/vaai_workloads", vaai_cache / "vaai_workloads.res")
    qwen_resources = vprof.parse_resources(ROOT / "workloads/qwen14b_decode_v5", qwen_cache / "qwen14b_decode_v5.res")
    profiles = {}
    for workload, variants in vaai_manifest.items():
        for variant, spec in variants.items():
            section = vprof.select_section(vaai_sections, spec["kernel_key"])
            profiles[f"{workload}_{variant}"] = (
                workload, variant, spec, section, vaai_resources.get(section["name"], {})
            )
    for workload, variants in qwen_manifest.items():
        spec = variants["optimized"]
        section = vprof.select_section(qwen_sections, spec["kernel_key"])
        profiles[workload] = (workload, "optimized", spec, section, qwen_resources.get(section["name"], {}))
    profiles["qwen14b_decode_seq4096"] = ("aggregate", "optimized", {}, {}, {})
    return profiles


def evaluate(profile: tuple, hardware: dict[str, Any]) -> dict[str, Any]:
    workload, variant, spec, section, resources = profile
    if workload == "aggregate":
        cache_key = json.dumps(hardware, sort_keys=True, separators=(',', ':'))
        if cache_key in _AGGREGATE_CACHE:
            return _AGGREGATE_CACHE[cache_key]
        components = []
        for key, item in PROFILES.items():
            if key == "qwen14b_decode_seq4096" or not key.startswith("qwen14b_"):
                continue
            result = evaluate(item, hardware)
            layers = 1 if key == "qwen14b_lm_head" else 48
            components.append((layers, result))
        cycles = sum(layers * row["predicted_cycles"] for layers, row in components)
        tax_weight = sum(layers * row["predicted_cycles"] * row["versatility_tax_ratio"]
                         for layers, row in components)
        result = {"predicted_cycles": cycles, "regime": "48-layer+LM-head aggregate",
                  "versatility_tax_ratio": tax_weight / cycles if cycles else 0.0}
        _AGGREGATE_CACHE[cache_key] = result
        return result
    return vprof.model(workload, variant, hardware, spec, section, resources)


def with_overrides(hardware: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    return {**hardware, "dse_overrides": overrides}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sensitivity(hardware: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for workload in PORTFOLIO:
        profile = PROFILES[workload]
        baseline = evaluate(profile, hardware)
        for knob, values in SENSITIVITY.items():
            for value in values:
                model_key = "theoretical_memory_bandwidth_gb_per_s" if knob == "dram_bw_gb_s" else knob
                try:
                    result = evaluate(profile, with_overrides(hardware, {model_key: value}))
                    swept_cycles = result["predicted_cycles"]
                    swept_regime = result["regime"]
                    status = "ok"
                except ValueError as error:
                    if "CTA exceeds per-SM residency limits" not in str(error):
                        raise
                    swept_cycles = ""
                    swept_regime = "Infeasible-CTA-residency"
                    status = "infeasible"
                rows.append({
                    "workload": workload, "knob": knob, "value": value,
                    "baseline_cycles": baseline["predicted_cycles"],
                    "swept_cycles": swept_cycles,
                    "speedup_vs_4090": baseline["predicted_cycles"] / swept_cycles if swept_cycles else "",
                    "baseline_regime": baseline["regime"], "swept_regime": swept_regime,
                    "regime_transition": f"{baseline['regime']} -> {swept_regime}", "status": status,
                })
    return rows


def architecture_grid() -> list[dict[str, float]]:
    dimensions = itertools.product((64, 96, 128, 160, 192), (36, 72, 108, 144),
                                   (756, 1008, 1260, 1512), (0.5, 1.0, 1.5, 2.0))
    grid = []
    for sms, l2, bw, tensor in dimensions:
        cost = 0.45 * sms / 128 + 0.20 * l2 / 72 + 0.20 * bw / 1008 + 0.15 * tensor
        if cost <= 1.10 + 1e-12:
            grid.append({"sm_count": sms, "l2_cache_mib": l2, "dram_bw_gb_s": bw,
                         "tensor_throughput_scale": tensor, "normalized_area_cost_proxy": cost})
    return grid


def run_pareto(hardware: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = {}
    keys = ("prefill_gemm_optimized", "l2_residency_naive", "moe_routing_naive",
            "paged_kv_naive", "qwen14b_decode_seq4096")
    for key in keys:
        baseline[key] = evaluate(PROFILES[key], hardware)["predicted_cycles"]
    rows = []
    for index, arch in enumerate(architecture_grid()):
        overrides = {"sm_count": int(arch["sm_count"]), "l2_cache_mib": arch["l2_cache_mib"],
                     "theoretical_memory_bandwidth_gb_per_s": arch["dram_bw_gb_s"],
                     "tensor_throughput_scale": arch["tensor_throughput_scale"]}
        candidate = with_overrides(hardware, overrides)
        scores = {key: baseline[key] / evaluate(PROFILES[key], candidate)["predicted_cycles"] for key in keys}
        prefill = scores["prefill_gemm_optimized"]
        l2_score = scores["l2_residency_naive"]
        irregular = geomean([scores["moe_routing_naive"], scores["paged_kv_naive"]])
        decode = scores["qwen14b_decode_seq4096"]
        versatile = geomean([prefill, l2_score, irregular, decode])
        rows.append({**arch, "prefill_score": prefill, "decode_score": decode,
                     "irregular_score": irregular, "l2_dram_score": l2_score,
                     "versatile_geomean": versatile})
    dimensions = ("prefill_score", "decode_score", "irregular_score", "l2_dram_score")
    for row in rows:
        row["is_pareto"] = not any(
            all(other[key] >= row[key] for key in dimensions)
            and any(other[key] > row[key] for key in dimensions)
            for other in rows if other is not row
        )
    best_versatile = max(rows, key=lambda row: row["versatile_geomean"])
    specialist_scores = {key: max(row[key] for row in rows) for key in dimensions}
    specialist_geomean = geomean(list(specialist_scores.values()))
    for row in rows:
        row["best_versatile_architecture"] = row is best_versatile
        row["specialist_prefill_optimum"] = specialist_scores["prefill_score"]
        row["specialist_decode_optimum"] = specialist_scores["decode_score"]
        row["specialist_irregular_optimum"] = specialist_scores["irregular_score"]
        row["specialist_l2_dram_optimum"] = specialist_scores["l2_dram_score"]
        row["specialist_geomean_score"] = specialist_geomean
        row["versatility_gap_ratio"] = specialist_geomean / best_versatile["versatile_geomean"]
        row["budget_limit"] = 1.10
        row["cost_proxy_label"] = "analytical normalized resource-budget proxy; RTX 4090=1.00; not silicon PPA"
    return rows


def run_tax(hardware: dict[str, Any]) -> list[dict[str, Any]]:
    scenarios = {
        "baseline": {},
        "non_math_overhead_scale_0.5": {"non_math_overhead_scale": 0.5},
        "2x_dram_bw": {"theoretical_memory_bandwidth_gb_per_s": 2016},
        "2x_l2_capacity": {"l2_cache_mib": 144},
        "0.5x_dram_latency": {"dram_latency_cycles": hardware["measured_pointer_chase"]["dram"]["cycles_per_access"] / 2},
        "ideal_balanced_cta": {"_balance_skew": True},
    }
    rows = []
    for workload in PORTFOLIO:
        profile = PROFILES[workload]
        base = evaluate(profile, hardware)
        for scenario, overrides in scenarios.items():
            changed_profile = profile
            effective = dict(overrides)
            if effective.pop("_balance_skew", False) and profile[2].get("cta_work_skew", 1) > 1:
                spec = {**profile[2], "cta_work_skew": 1.0}
                changed_profile = (*profile[:2], spec, *profile[3:])
            result = base if scenario == "baseline" else evaluate(changed_profile, with_overrides(hardware, effective))
            rows.append({"workload": workload, "scenario": scenario,
                         "versatility_tax_ratio": base["versatility_tax_ratio"],
                         "predicted_cycles": result["predicted_cycles"], "regime": result["regime"],
                         "counterfactual_speedup": base["predicted_cycles"] / result["predicted_cycles"]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    hardware = json.loads((ROOT / "results/hw_params_4090_v7.json").read_text())
    global PROFILES
    PROFILES = load_profiles(hardware)
    if args.check_only:
        print(f"loaded {len(PROFILES) - 1} VAAI/Qwen profiles")
        return 0
    outputs = {
        "dse_sensitivity.csv": run_sensitivity(hardware),
        "dse_pareto.csv": run_pareto(hardware),
        "versatility_tax.csv": run_tax(hardware),
    }
    for name, rows in outputs.items():
        write_csv(RESULTS / name, rows)
    elapsed = time.perf_counter() - start
    print(f"wrote {sum(map(len, outputs.values()))} deterministic rows in {elapsed:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
