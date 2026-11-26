#!/usr/bin/env python3
"""Generic value-less SASS profiler for RTX 4090 workloads."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


FUNCTION_RE = re.compile(r"^\s*Function\s*:\s+(\S+)")
INSTRUCTION_RE = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/\s+(?:@!?[A-Z0-9.]+\s+)?"
    r"([A-Z][A-Z0-9_.]*)\b"
)
BRANCH_TARGET_RE = re.compile(r"\b(?:BRA|BRX|JMP)\s+(0x[0-9a-fA-F]+)")
REGISTER_RE = re.compile(r"\b(?:R\d+|UR\d+|P\d+|PT|RZ|URZ)\b")
DEFAULT_WARP_LANES = 32
DEFAULT_SECTOR_BYTES = 32
DEFAULT_BANKS = 32
DEFAULT_BANK_WIDTH = 4
DEFAULT_OVERLAP_ALPHA = 0.25
DEFAULT_SFU_LATENCY = 8.0
DEFAULT_SHUFFLE_LATENCY = 4.0
DEFAULT_BARRIER_LATENCY = 4.0
DEFAULT_LAUNCH_OVERHEAD = 4000.0
DEFAULT_WAVE_SWITCH_OVERHEAD = 200.0


def load_spec(manifest: Path, workload: str, variant: str) -> dict[str, Any]:
    data = json.loads(manifest.read_text())
    try:
        spec = dict(data[workload][variant])
    except KeyError as error:
        raise ValueError(f"no manifest entry for {workload}/{variant}") from error
    required = {
        "kernel_key",
        "grid_ctas",
        "threads_per_cta",
        "active_threads",
        "semantic_compute_ops",
        "logical_bytes",
        "serialized_memory_ops",
        "memory_instruction_bytes",
    }
    missing = sorted(required - spec.keys())
    if missing:
        raise ValueError(f"manifest entry is missing: {', '.join(missing)}")
    return spec


def find_tool(name: str) -> str:
    candidates: list[Path] = []
    for variable in ("CUDA_INSTALL_PATH", "CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(variable)
        if cuda_root:
            candidates.append(Path(cuda_root) / "bin" / name)
    candidates.extend(
        Path(root) / "bin" / name
        for root in ("/usr/local/cuda", "/usr/local/cuda-13.4", "/usr/local/cuda-13")
    )
    resolved = shutil.which(name)
    if resolved:
        candidates.append(Path(resolved))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError(f"could not find {name}")


def load_sass(binary: Path, cache: Path | None) -> str:
    if cache is not None and cache.is_file():
        return cache.read_text()
    result = subprocess.run(
        [find_tool("cuobjdump"), "-sass", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(result.stdout)
    return result.stdout


def parse_sass(sass: str) -> dict[str, dict[str, Any]]:
    sections: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    for line in sass.splitlines():
        match = FUNCTION_RE.match(line)
        if match:
            name = match.group(1)
            current = {"name": name, "opcodes": [], "instructions": [], "counts": {}}
            sections[name] = current
            continue
        if current is None:
            continue
        match = INSTRUCTION_RE.match(line)
        if not match:
            continue
        pc = int(match.group(1), 16)
        opcode = match.group(2)
        base = opcode.split(".", 1)[0]
        current["instructions"].append({"pc": pc, "opcode": opcode, "line": line})
        current["opcodes"].append(opcode)
        current["counts"][base] = current["counts"].get(base, 0) + 1
    return sections


def loop_regions(section: dict[str, Any]) -> list[list[dict[str, Any]]]:
    instructions = section.get("instructions", [])
    pc_to_index = {instruction["pc"]: index for index, instruction in enumerate(instructions)}
    regions: list[list[dict[str, Any]]] = []
    for index, instruction in enumerate(instructions):
        base = instruction["opcode"].split(".", 1)[0]
        if base not in {"BRA", "BRX", "JMP"}:
            continue
        target_match = BRANCH_TARGET_RE.search(instruction["line"])
        if target_match is None:
            continue
        target_pc = int(target_match.group(1), 16)
        target_index = pc_to_index.get(target_pc)
        if target_index is not None and target_index <= index:
            regions.append(instructions[target_index : index + 1])
    return regions


def critical_path_model(
    spec: dict[str, Any], section: dict[str, Any], hardware: dict[str, Any]
) -> dict[str, float]:
    trip_count = int(spec.get("loop_trip_count", 0))
    if trip_count <= 0:
        return {"critical_path_cycles": 0.0, "critical_path_body_cycles": 0.0, "loop_count": 0.0}
    dram_latency = float(hardware["measured_pointer_chase"]["dram"]["cycles_per_access"])
    longest_body = 0.0
    memory_phase_paths: list[float] = []
    regions = loop_regions(section)
    for region in regions:
        ready: dict[str, float] = {}
        path = 0.0
        for instruction in region:
            opcode = instruction["opcode"]
            base = opcode.split(".", 1)[0]
            operand_text = instruction["line"].split(opcode, 1)[1].split(";", 1)[0]
            registers = REGISTER_RE.findall(operand_text)
            is_store = base.startswith(("STG", "ST"))
            destination = None if is_store or base in {"BRA", "BRX", "JMP", "BAR", "BSSY", "BSYNC"} else (registers[0] if registers else None)
            sources = registers if destination is None else registers[1:]
            dependency_ready = max((ready.get(register, 0.0) for register in sources), default=0.0)
            if base.startswith(("LDG", "LD")):
                latency = dram_latency
            elif base in {"MUFU", "RCP", "RSQ", "EX2", "LG2", "SIN", "COS"}:
                latency = DEFAULT_SFU_LATENCY
            elif base.startswith("SHFL"):
                latency = DEFAULT_SHUFFLE_LATENCY
            elif base.startswith("BAR") or base in {"MEMBAR", "DEPBAR"}:
                latency = DEFAULT_BARRIER_LATENCY
            elif base in {"FFMA", "FADD", "FMUL", "FMA", "HADD2", "FMNMX"}:
                latency = 4.0
            else:
                latency = 1.0
            completion = dependency_ready + latency
            if destination is not None:
                ready[destination] = completion
            path = max(path, completion)
        longest_body = max(longest_body, path)
        if any(
            instruction["opcode"].split(".", 1)[0].startswith(("LDG", "LD"))
            for instruction in region
        ):
            memory_phase_paths.append(path)
    if memory_phase_paths:
        longest_body = sum(sorted(memory_phase_paths, reverse=True)[:2])
    return {
        "critical_path_cycles": longest_body * trip_count,
        "critical_path_body_cycles": longest_body,
        "loop_count": float(len(regions)),
    }


def parse_resources(
    binary: Path, cache: Path | None = None
) -> dict[str, dict[str, int]]:
    if cache is not None and cache.is_file():
        output = cache.read_text()
    else:
        result = subprocess.run(
            [find_tool("cuobjdump"), "-res-usage", str(binary)],
            check=True,
            capture_output=True,
            text=True,
        )
        output = result.stdout
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(output)
    resources: dict[str, dict[str, int]] = {}
    current: str | None = None
    for line in output.splitlines():
        match = re.match(r"^ Function (\S+):$", line)
        if match:
            current = match.group(1)
            resources[current] = {}
            continue
        if current is None:
            continue
        match = re.search(r"REG:(\d+).*SHARED:(\d+)", line)
        if match:
            resources[current] = {
                "registers_per_thread": int(match.group(1)),
                "shared_bytes": int(match.group(2)),
            }
    return resources


def select_section(sections: dict[str, dict[str, Any]], kernel_key: str) -> dict[str, Any]:
    matches = [section for name, section in sections.items() if kernel_key in name]
    if len(matches) != 1:
        names = ", ".join(sections)
        raise ValueError(
            f"expected one SASS section for {kernel_key}, found {len(matches)}: {names}"
        )
    return matches[0]


def classify(opcodes: list[str]) -> dict[str, int]:
    categories = {
        "fp32": 0,
        "integer": 0,
        "sfu": 0,
        "tensor": 0,
        "shared": 0,
        "global": 0,
        "barrier": 0,
        "control": 0,
        "other": 0,
    }
    for opcode in opcodes:
        base = opcode.split(".", 1)[0]
        if base in {"FFMA", "FADD", "FMUL", "FMA", "FSEL", "DADD", "DMUL"}:
            categories["fp32"] += 1
        elif base in {"MUFU", "RCP", "RSQ", "EX2", "LG2", "SIN", "COS"}:
            categories["sfu"] += 1
        elif base.startswith(("HMMA", "IMMA", "WGMMA")):
            categories["tensor"] += 1
        elif base in {"LDS", "STS", "LDSM", "LDGSTS"}:
            categories["shared"] += 1
        elif base.startswith(("LDG", "STG")) or base in {"LD", "ST"}:
            categories["global"] += 1
        elif base.startswith(("BAR", "BRA", "BRX", "JMP")) or base in {
            "MEMBAR",
            "DEPBAR",
            "EXIT",
        }:
            categories["barrier" if base in {"MEMBAR", "DEPBAR"} else "control"] += 1
        elif base.startswith(("I", "LOP", "SHF", "LEA", "PLOP", "BMSK", "IMNMX")):
            categories["integer"] += 1
        else:
            categories["other"] += 1
    return categories


def memory_bytes_per_instruction(opcodes: list[str]) -> int:
    total = 0
    for opcode in opcodes:
        base = opcode.split(".", 1)[0]
        if not (base.startswith(("LDG", "STG")) or base in {"LD", "ST"}):
            continue
        if ".128" in opcode:
            total += 16
        elif ".64" in opcode:
            total += 8
        else:
            total += 4
    return total


def lane_address_offset(pattern: dict[str, Any], lane: int) -> int:
    mode = pattern.get("lane_address_mode", "linear")
    if mode == "broadcast":
        return int(pattern.get("base_offset_bytes", 0))
    if mode == "grouped_2d_words":
        group_width = int(pattern["group_width"])
        row_stride_words = int(pattern["row_stride_words"])
        column_stride_words = int(pattern.get("column_stride_words", 1))
        return int(pattern.get("base_offset_bytes", 0)) + (
            (lane % group_width) * row_stride_words
            + (lane // group_width) * column_stride_words
        ) * DEFAULT_BANK_WIDTH
    return int(pattern.get("base_offset_bytes", 0)) + lane * int(
        pattern.get("lane_stride_bytes", pattern.get("bytes_per_lane", 4))
    )


def pattern_sector_count(pattern: dict[str, Any]) -> int:
    lanes = int(pattern.get("lanes", DEFAULT_WARP_LANES))
    bytes_per_lane = int(pattern.get("bytes_per_lane", 4))
    sector_bytes = int(pattern.get("sector_bytes", DEFAULT_SECTOR_BYTES))
    sectors: set[int] = set()
    for lane in range(lanes):
        start = lane_address_offset(pattern, lane)
        for byte_offset in range(bytes_per_lane):
            sectors.add((start + byte_offset) // sector_bytes)
    return max(1, len(sectors))


def global_transaction_model(spec: dict[str, Any]) -> dict[str, Any]:
    patterns = spec.get("global_access_patterns", [])
    if not patterns:
        return {
            "sector_amplification": 1.0,
            "sectors_per_warp": DEFAULT_WARP_LANES * 4 // DEFAULT_SECTOR_BYTES,
            "logical_bytes_per_warp": DEFAULT_WARP_LANES * 4,
            "pattern_count": 0,
        }
    transaction_bytes = 0.0
    logical_bytes = 0.0
    sectors_per_warp = 0.0
    total_weight = 0.0
    for pattern in patterns:
        weight = float(pattern.get("weight", 1.0))
        lanes = int(pattern.get("lanes", DEFAULT_WARP_LANES))
        bytes_per_lane = int(pattern.get("bytes_per_lane", 4))
        sector_bytes = int(pattern.get("sector_bytes", DEFAULT_SECTOR_BYTES))
        sectors = pattern_sector_count(pattern)
        transaction_bytes += weight * sectors * sector_bytes
        logical_bytes += weight * lanes * bytes_per_lane
        sectors_per_warp += weight * sectors
        total_weight += weight
    return {
        "sector_amplification": transaction_bytes / max(1.0, logical_bytes),
        "sectors_per_warp": sectors_per_warp / max(1.0, total_weight),
        "logical_bytes_per_warp": logical_bytes / max(1.0, total_weight),
        "pattern_count": len(patterns),
    }


def pattern_bank_conflict_factor(pattern: dict[str, Any]) -> float:
    if pattern.get("lane_address_mode") == "broadcast":
        return 1.0
    lanes = int(pattern.get("lanes", DEFAULT_WARP_LANES))
    bytes_per_lane = int(pattern.get("bytes_per_lane", 4))
    bank_width = int(pattern.get("bank_width_bytes", DEFAULT_BANK_WIDTH))
    bank_count = int(pattern.get("bank_count", DEFAULT_BANKS))
    banks: list[int] = []
    for lane in range(lanes):
        start = lane_address_offset(pattern, lane)
        for byte_offset in range(0, bytes_per_lane, bank_width):
            banks.append(((start + byte_offset) // bank_width) % bank_count)
    return len(banks) / max(1, len(set(banks)))


def shared_bank_model(spec: dict[str, Any]) -> dict[str, Any]:
    patterns = spec.get("shared_access_patterns", [])
    if not patterns:
        return {"conflict_factor": 1.0, "pattern_count": 0}
    weighted_factor = 0.0
    total_weight = 0.0
    for pattern in patterns:
        weight = float(pattern.get("weight", 1.0))
        weighted_factor += weight * pattern_bank_conflict_factor(pattern)
        total_weight += weight
    return {
        "conflict_factor": weighted_factor / max(1.0, total_weight),
        "pattern_count": len(patterns),
    }


def occupancy(spec: dict[str, Any], resources: dict[str, int], sm_count: int) -> dict[str, float]:
    threads = int(spec["threads_per_cta"])
    warps_per_cta = math.ceil(threads / 32)
    registers = resources.get("registers_per_thread", 32)
    shared_bytes = resources.get("shared_bytes", 0)
    register_limit = max(1, 65536 // max(1, registers * threads))
    shared_limit = 32 if shared_bytes == 0 else max(1, (100 * 1024) // shared_bytes)
    warp_limit = max(1, 48 // warps_per_cta)
    ctas_per_sm = min(32, register_limit, shared_limit, warp_limit)
    active_warps_per_sm = ctas_per_sm * warps_per_cta
    waves = math.ceil(int(spec["grid_ctas"]) / (sm_count * ctas_per_sm))
    return {
        "warps_per_cta": warps_per_cta,
        "ctas_per_sm": ctas_per_sm,
        "active_warps_per_sm": active_warps_per_sm,
        "waves": waves,
    }


def model(
    workload: str,
    variant: str,
    hardware: dict[str, Any],
    spec: dict[str, Any],
    section: dict[str, Any],
    resources: dict[str, int],
) -> dict[str, Any]:
    device = hardware["device"]
    counts = classify(section["opcodes"])
    global_model = global_transaction_model(spec)
    shared_model = shared_bank_model(spec)
    critical_path = critical_path_model(spec, section, hardware)
    occupancy_info = occupancy(spec, resources, int(device["sm_count"]))
    body_instruction_count = sum(
        counts[name]
        for name in ("fp32", "integer", "sfu", "tensor", "shared", "global", "other")
    )
    semantic_ops = float(spec["semantic_compute_ops"])
    body_scale = semantic_ops / max(1, body_instruction_count)
    dynamic_counts = {
        name: count * body_scale for name, count in counts.items()
    }
    global_amplification = float(global_model["sector_amplification"])
    dynamic_counts["global"] = (
        float(spec["logical_bytes"])
        / float(spec["memory_instruction_bytes"])
        * global_amplification
    )

    sm_count = int(device["sm_count"])
    issue_width = 4.0
    weighted_instructions = (
        dynamic_counts["fp32"]
        + dynamic_counts["integer"]
        + dynamic_counts["sfu"] * issue_width
        + dynamic_counts["tensor"]
        + dynamic_counts["shared"]
        + dynamic_counts["global"]
        + dynamic_counts["other"]
    )
    occupancy_factor = min(1.0, occupancy_info["active_warps_per_sm"] / 32.0)
    compute_cycles = weighted_instructions / (sm_count * issue_width)
    compute_cycles /= max(0.35, occupancy_factor)
    bandwidth_bytes_per_cycle = (
        float(device["theoretical_memory_bandwidth_gb_per_s"]) * 1e9 / 2.52e9
    )
    effective_bytes = (
        float(spec.get("effective_memory_bytes", spec["logical_bytes"]))
        * global_amplification
    )
    throughput_cycles = effective_bytes / bandwidth_bytes_per_cycle
    latency = float(hardware["measured_pointer_chase"]["l2"]["cycles_per_access"])
    grid_warps_per_sm = float(spec["active_threads"]) / 32.0 / sm_count
    active_warps = max(
        1.0,
        min(occupancy_info["active_warps_per_sm"], grid_warps_per_sm),
    )
    transaction_amplification = max(
        global_amplification, float(shared_model["conflict_factor"])
    )
    raw_latency_cycles = (
        latency
        * float(spec["serialized_memory_ops"])
        * transaction_amplification
    )
    exposed_latency_cycles = raw_latency_cycles / max(1.0, active_warps)
    wave_overhead = DEFAULT_LAUNCH_OVERHEAD + max(
        0.0, occupancy_info["waves"] - 1.0
    ) * DEFAULT_WAVE_SWITCH_OVERHEAD
    shared_penalty = (
        dynamic_counts["shared"]
        * float(shared_model["conflict_factor"])
        / (sm_count * issue_width)
    )
    overlap_alpha = DEFAULT_OVERLAP_ALPHA
    overlapped_compute_memory = (
        max(compute_cycles, throughput_cycles)
        + overlap_alpha * min(compute_cycles, throughput_cycles)
    )
    memory_cycles = overlapped_compute_memory + exposed_latency_cycles + shared_penalty
    predicted_cycles = max(
        overlapped_compute_memory + exposed_latency_cycles,
        critical_path["critical_path_cycles"],
    ) + shared_penalty + wave_overhead
    if memory_cycles >= compute_cycles * 1.25 and exposed_latency_cycles >= throughput_cycles:
        bottleneck = "Latency-bound"
    elif memory_cycles >= compute_cycles:
        bottleneck = "Memory-bound"
    else:
        bottleneck = "Compute-bound"
    return {
        "workload": workload,
        "variant": variant,
        "kernel": spec["kernel_key"],
        "predicted_cycles": round(predicted_cycles, 3),
        "predicted_ms_at_2_52GHz": round(predicted_cycles / 2.52e6, 6),
        "bottleneck": bottleneck,
        "profiled_instruction_count": len(section["opcodes"]),
        "static_instruction_counts": counts,
        "dynamic_instruction_counts": dynamic_counts,
        "registers_per_thread": resources.get("registers_per_thread", 0),
        "shared_bytes": resources.get("shared_bytes", 0),
        "grid_ctas": spec["grid_ctas"],
        "threads_per_cta": spec["threads_per_cta"],
        "waves": occupancy_info["waves"],
        "ctas_per_sm": occupancy_info["ctas_per_sm"],
        "compute_cycles": round(compute_cycles, 3),
        "throughput_cycles": round(throughput_cycles, 3),
        "latency_cycles": round(exposed_latency_cycles, 3),
        "raw_latency_cycles": round(raw_latency_cycles, 3),
        "exposed_latency_cycles": round(exposed_latency_cycles, 3),
        "overlap_alpha": overlap_alpha,
        "critical_path_cycles": round(critical_path["critical_path_cycles"], 3),
        "critical_path_body_cycles": round(critical_path["critical_path_body_cycles"], 3),
        "loop_count": int(critical_path["loop_count"]),
        "wave_overhead_cycles": round(wave_overhead, 3),
        "static_memory_bytes_per_iteration": memory_bytes_per_instruction(section["opcodes"]),
        "global_sector_amplification": round(global_amplification, 4),
        "estimated_sectors_per_warp": round(float(global_model["sectors_per_warp"]), 3),
        "shared_bank_conflict_factor": round(
            float(shared_model["conflict_factor"]), 4
        ),
        "global_pattern_count": int(global_model["pattern_count"]),
        "shared_pattern_count": int(shared_model["pattern_count"]),
    }


def write_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "workload",
        "variant",
        "predicted_cycles",
        "predicted_ms_at_2_52GHz",
        "bottleneck",
        "profiled_instruction_count",
        "registers_per_thread",
        "shared_bytes",
        "grid_ctas",
        "threads_per_cta",
        "waves",
        "ctas_per_sm",
        "compute_cycles",
        "throughput_cycles",
        "latency_cycles",
        "raw_latency_cycles",
        "exposed_latency_cycles",
        "overlap_alpha",
        "critical_path_cycles",
        "critical_path_body_cycles",
        "loop_count",
        "wave_overhead_cycles",
        "profile_ms",
        "status",
        "global_sector_amplification",
        "estimated_sectors_per_warp",
        "shared_bank_conflict_factor",
        "global_pattern_count",
        "shared_pattern_count",
    ]
    exists = path.is_file() and path.stat().st_size > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--variant", required=True, choices=["naive", "optimized"])
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("workloads/workload_manifest.json"))
    parser.add_argument("--sass-cache", type=Path)
    parser.add_argument("--res-cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    hardware = json.loads(args.hardware.read_text())
    spec = load_spec(args.manifest, args.workload, args.variant)
    sections = parse_sass(load_sass(args.binary, args.sass_cache))
    section = select_section(sections, spec["kernel_key"])
    resource_cache = args.res_cache
    if resource_cache is None and args.sass_cache is not None:
        resource_cache = args.sass_cache.with_suffix(".res")
    resources = parse_resources(args.binary, resource_cache)
    resource = resources.get(section["name"], {})
    row = model(args.workload, args.variant, hardware, spec, section, resource)
    row["profile_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
    row["status"] = "success"
    if args.output:
        write_csv(args.output, row)
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
