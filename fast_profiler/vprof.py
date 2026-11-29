#!/usr/bin/env python3
"""Generic value-less SASS profiler for RTX 4090 workloads."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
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
        predicate = re.search(r"@(!?)([A-Z][A-Z0-9.]*)", line)
        current["instructions"].append({
            "pc": pc,
            "opcode": opcode,
            "base": base,
            "predicated": bool(predicate and predicate.group(2) != "PT"),
            "line": line,
        })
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


def build_sass_cfg(section: dict[str, Any]) -> dict[str, Any]:
    instructions = section.get("instructions", [])
    if not instructions:
        return {"blocks": [], "entry": None, "loops": [], "has_strong_wait_loop": False}
    pc_to_index = {inst["pc"]: index for index, inst in enumerate(instructions)}
    leaders = {0}
    for index, inst in enumerate(instructions):
        base = inst.get("base", inst["opcode"].split(".", 1)[0])
        target = BRANCH_TARGET_RE.search(inst["line"])
        if base in {"BRA", "BRX", "JMP"} and target:
            target_index = pc_to_index.get(int(target.group(1), 16))
            if target_index is not None:
                leaders.add(target_index)
        if base in {"BRA", "BRX", "JMP", "EXIT", "RET"} and index + 1 < len(instructions):
            leaders.add(index + 1)
    starts = sorted(leaders)
    blocks = []
    index_to_block = {}
    for block_id, start in enumerate(starts):
        end = starts[block_id + 1] if block_id + 1 < len(starts) else len(instructions)
        block = {"id": block_id, "instructions": instructions[start:end], "successors": []}
        blocks.append(block)
        for index in range(start, end):
            index_to_block[index] = block_id
    for block_id, block in enumerate(blocks):
        last = block["instructions"][-1]
        base = last.get("base", last["opcode"].split(".", 1)[0])
        following = block_id + 1 if block_id + 1 < len(blocks) else None
        target = BRANCH_TARGET_RE.search(last["line"])
        target_id = None
        if target:
            target_id = index_to_block.get(pc_to_index.get(int(target.group(1), 16), -1))
        predicated = last.get("predicated", False)
        if base in {"BRA", "BRX", "JMP"}:
            successors = [target_id] if target_id is not None else []
            if predicated and following is not None:
                successors.append(following)
        elif base in {"EXIT", "RET"}:
            successors = [following] if predicated and following is not None else []
        else:
            successors = [following] if following is not None else []
        block["successors"] = list(dict.fromkeys(successors))
    predecessors = {block["id"]: set() for block in blocks}
    for block in blocks:
        for successor in block["successors"]:
            predecessors[successor].add(block["id"])
    all_blocks = set(predecessors)
    dominators = {block_id: ({block_id} if block_id == 0 else set(all_blocks)) for block_id in all_blocks}
    changed = True
    while changed:
        changed = False
        for block_id in all_blocks - {0}:
            incoming = predecessors[block_id]
            common = set.intersection(*(dominators[parent] for parent in incoming)) if incoming else set()
            updated = {block_id} | common
            if updated != dominators[block_id]:
                dominators[block_id] = updated
                changed = True
    loops = []
    for tail in blocks:
        for head in tail["successors"]:
            if head > tail["id"] or (head == tail["id"] and len(tail["instructions"]) == 1):
                continue
            if head not in dominators[tail["id"]]:
                continue
            members = {head, tail["id"]}
            stack = [tail["id"]] if tail["id"] != head else []
            while stack:
                node = stack.pop()
                for predecessor in predecessors[node]:
                    if predecessor not in members:
                        members.add(predecessor)
                        stack.append(predecessor)
            loops.append({"head": head, "tail": tail["id"], "blocks": members})
    strong_wait = False
    for loop in loops:
        if any(loop['blocks'] < outer['blocks'] for outer in loops):
            ops = [inst['opcode'] for member in loop['blocks'] for inst in blocks[member]['instructions']]
            if (not any(op.startswith(('HMMA', 'IMMA', 'WGMMA')) for op in ops)
                    and any(op.startswith(('LDG.E.STRONG', 'ATOM', 'MEMBAR')) for op in ops)):
                strong_wait = True
                break
    return {"blocks": blocks, "entry": 0, "loops": loops, "has_strong_wait_loop": strong_wait}


def ad102_pipe_counts(opcodes: list[str]) -> dict[str, int]:
    pipes = dict.fromkeys(("tensor", "fma", "alu", "uniform", "shared", "global", "ldgsts", "sfu", "barrier", "control", "other"), 0)
    pipes["fp64"] = 0
    pipes['bar'] = 0
    fma = {"FFMA", "FADD", "FMUL", "FMA", "FSEL", "FMNMX", "FSET", "FSETP", "HFMA2", "HADD2", "HMUL2", "HSET2", "HSETP2", "HMN2", "F2FP", "F2F", "I2F", "F2I", "FCHK", "FRND"}
    sfu = {"MUFU", "RCP", "RSQ", "EX2", "LG2", "SIN", "COS"}
    control = {"BRA", "BRX", "JMP", "BSSY", "BSYNC", "WARPSYNC", "BAR", "EXIT", "RET", "CALL", "MEMBAR", "DEPBAR", "ERRBAR", "CCTL"}
    shared = {"LDS", "STS", "LDSM", "LDGSTS"}
    for opcode in opcodes:
        base = opcode.split(".", 1)[0]
        if base.startswith(("HMMA", "IMMA", "WGMMA")):
            pipes["tensor"] += 1
        elif base in {"DADD", "DMUL", "DFMA", "DMNMX", "DSET", "DSETP"}:
            pipes["fp64"] += 1
        elif base in fma:
            pipes["fma"] += 1
        elif base == "LDGSTS":
            pipes["shared"] += 1
            pipes["ldgsts"] += 1
        elif base in shared:
            pipes["shared"] += 1
        elif base.startswith(("LDG", "STG")) or base in {"LD", "ST", "ATOM", "RED"}:
            pipes["global"] += 1
        elif base in sfu:
            pipes["sfu"] += 1
        elif base in control:
            pipes["barrier" if base in {"BAR", "MEMBAR", "DEPBAR", "ERRBAR"} else "control"] += 1
            if base == 'BAR':
                pipes['bar'] += 1
        elif base.startswith("U") or base in {"S2UR", "R2UR", "VOTEU"}:
            pipes["uniform"] += 1
        elif base.startswith(("I", "LOP", "SHF", "LEA", "PLOP", "BMSK", "IMNMX")):
            pipes["alu"] += 1
        else:
            pipes["other"] += 1
    return pipes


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
    return _classify(tuple(opcodes)).copy()


@lru_cache(maxsize=512)
def _classify(opcodes: tuple[str, ...]) -> dict[str, int]:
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


def occupancy(spec: dict[str, Any], resources: dict[str, int], sm_count: int,
              device: dict[str, Any] | None = None) -> dict[str, float]:
    device = device or {}
    threads = int(spec["threads_per_cta"])
    warps_per_cta = math.ceil(threads / 32)
    registers = resources.get("registers_per_thread", 32)
    shared_bytes = resources.get("shared_bytes", 0)
    cta_limit = int(device.get('max_ctas_per_sm', 32))
    register_limit = int(device.get('registers_per_sm', 65536)) // max(1, registers * threads)
    shared_limit = int(device.get('shared_memory_bytes_per_sm', 100 * 1024)) // shared_bytes if shared_bytes else cta_limit
    warp_limit = int(device.get('max_warps_per_sm', 48)) // warps_per_cta
    ctas_per_sm = min(cta_limit, register_limit, shared_limit, warp_limit)
    if ctas_per_sm < 1:
        raise ValueError('CTA exceeds per-SM residency limits')
    active_warps_per_sm = ctas_per_sm * warps_per_cta
    waves = math.ceil(int(spec["grid_ctas"]) / (sm_count * ctas_per_sm))
    return {
        "warps_per_cta": warps_per_cta,
        "ctas_per_sm": ctas_per_sm,
        "active_warps_per_sm": active_warps_per_sm,
        "waves": waves,
    }


def resident_hit_rate(working_set: float, capacity: float, samples: list) -> float:
    """Interpolate warm read miss bytes/payload in reference-capacity coordinates."""
    if capacity <= 0:
        return 0.0
    size = working_set / capacity * 72.0
    previous_size, previous_miss = 0.0, 0.0
    for sample in sorted(samples, key=lambda point: point['working_set_mib']):
        next_size = sample['working_set_mib']
        miss = min(1.0, max(0.0, sample['dram_bytes_per_payload_byte']))
        if size <= next_size:
            fraction = (size - previous_size) / (next_size - previous_size)
            return 1 - (previous_miss + fraction * (miss - previous_miss))
        previous_size, previous_miss = next_size, miss
    return 1 - previous_miss


def staged_body(body: list, regions: list, loads: list) -> list:
    """Count bulk and remainder paths of unrolled, scalar global-to-shared copies."""
    nested = [region for region in regions if body[0]['pc'] <= region[0]['pc']
              and region[-1]['pc'] < body[-1]['pc']
              and any(inst['opcode'].startswith('LDG.') for inst in region)]
    if not loads or len(nested) != len(loads):
        return body
    result = []
    remaining = body
    for region, copies in zip(nested, loads):
        start = remaining.index(region[0])
        setup = remaining[:start]
        unroll = sum(inst['opcode'].startswith('LDG.') for inst in region)
        trips, remainder = divmod(copies, unroll)
        # A peeled prefix can skip up to (unroll - 1 - remainder) loads.
        # Only discard a forward branch arm entirely bypassed by that remainder.
        skip_budget = unroll - 1 - remainder
        index = 0
        while index < len(setup):
            inst = setup[index]
            result.append(inst)
            index += 1
            target = BRANCH_TARGET_RE.search(inst['line'])
            if not target or '@' not in inst['line']:
                continue
            dest = int(target.group(1), 16)
            arm = [item for item in setup[index:] if item['pc'] < dest]
            skipped = sum(item['opcode'].startswith('LDG.') for item in arm)
            if dest < region[0]['pc'] and 0 < skipped <= skip_budget:
                index += len(arm)
                skip_budget -= skipped
        result.extend(region * trips)
        remaining = remaining[start + len(region):]
    return result + remaining


def cfg_warp_instruction_mix(spec: dict, section: dict, cfg: dict | None = None) -> tuple[dict[str, float], dict[str, float]]:
    if cfg is None:
        cfg = build_sass_cfg(section)
    blocks = cfg["blocks"]
    if not blocks:
        return {}, {}
    warps = spec["grid_ctas"] * math.ceil(spec["threads_per_cta"] / 32)
    hmma = lambda block: sum(
        inst["base"].startswith(("HMMA", "IMMA", "WGMMA")) for inst in block["instructions"]
    )
    phase_compute = {"FFMA", "FADD", "FMUL", "FMA", "HFMA2", "HADD2", "MUFU"}
    candidates = [loop for loop in cfg["loops"] if sum(hmma(blocks[i]) for i in loop["blocks"]) > 0]
    weights: dict[int, float] = {}
    selected: set[int] = set()
    if candidates:
        ordered = sorted(candidates, key=lambda item: (
            sum(hmma(blocks[i]) for i in item["blocks"]),
            sum(inst["base"] in phase_compute for i in item["blocks"] for inst in blocks[i]["instructions"]),
            len(item["blocks"]),
        ), reverse=True)
        owner = {}
        for loop in ordered:
            members = loop["blocks"]
            if selected.isdisjoint(members):
                selected.update(members)
                owner.update(dict.fromkeys(members, members))
        spine_hmma = sum(hmma(blocks[i]) for i in selected)
        trip_weight = float(spec.get("warp_hmma_count", 0)) / max(1, spine_hmma)
        if not trip_weight:
            raise ValueError("warp_hmma_count required for CFG tensor loop")
        exceptional: set[int] = set()
        waits = [loop["blocks"] for loop in cfg["loops"]
                 if loop["blocks"] < owner.get(loop["head"], set())
                 and not any(hmma(blocks[i]) for i in loop["blocks"])]
        exceptional.update(*waits)
        for block in blocks:
            if block["id"] not in selected:
                continue
            last = block["instructions"][-1]
            target = BRANCH_TARGET_RE.search(last["line"])
            if not target or not last.get("predicated"):
                continue
            target_pc = int(target.group(1), 16)
            target_id = next((item["id"] for item in blocks if item["instructions"][0]["pc"] == target_pc), None)
            members = owner[block["id"]]
            if target_id is None or target_id <= block["id"] or target_id not in members:
                continue
            arm = set(range(block["id"] + 1, target_id)) & members
            if not any(hmma(blocks[i]) for i in arm) and (
                any(wait <= arm for wait in waits) or any(
                    inst["base"] in {"BAR", "STG", "ATOM", "RED", "MEMBAR"}
                    or inst["opcode"].startswith("LDG.E.STRONG")
                    for i in arm for inst in blocks[i]["instructions"]
                )
            ):
                exceptional.update(arm)
        for block_id in selected:
            weights[block_id] = warps if block_id in exceptional else trip_weight
    reachable = set()
    stack = [cfg["entry"]]
    while stack:
        block_id = stack.pop()
        if block_id in reachable:
            continue
        reachable.add(block_id)
        stack.extend(blocks[block_id]["successors"])
    for block_id in reachable - selected:
        weights[block_id] = warps
    mix: Counter[str] = Counter()
    for block_id, weight in weights.items():
        for inst in blocks[block_id]["instructions"]:
            mix[inst["opcode"]] += weight
    pipe_counts: Counter[str] = Counter()
    for opcode, count in mix.items():
        for pipe, present in ad102_pipe_counts([opcode]).items():
            if present:
                pipe_counts[pipe] += count
    dynamic = {
        "fp32": float(pipe_counts["fma"]),
        "fp64": float(pipe_counts["fp64"]),
        "integer": float(pipe_counts["alu"]),
        "uniform": float(pipe_counts["uniform"]),
        "sfu": float(pipe_counts["sfu"]),
        "tensor": float(spec.get("warp_hmma_count", pipe_counts["tensor"])),
        "shared": float(pipe_counts["shared"] - pipe_counts["ldgsts"]),
        "ldgsts": float(pipe_counts["ldgsts"]),
        "global": float(pipe_counts["global"]),
        "barrier": float(pipe_counts["barrier"]),
        "control": float(pipe_counts["control"]),
        "other": float(pipe_counts["other"]),
    }
    pipe_counts["tensor"] = dynamic["tensor"]
    return dynamic, dict(pipe_counts)


def warp_instruction_mix(
    spec: dict, section: dict, bytes_per_request: float, include_pipe_counts: bool = False
) -> tuple[dict, float] | tuple[dict, float, dict[str, float]]:
    """Use warp, not lane, instructions. Anchor loop trips to MMA or MAC work."""
    if spec.get("warp_hmma_count") and not spec.get("staged_loads_per_lane"):
        dynamic, pipe_counts = cfg_warp_instruction_mix(spec, section)
        return (dynamic, 0.0, pipe_counts) if include_pipe_counts else (dynamic, 0.0)
    regions = loop_regions(section)
    tensor = classify(section['opcodes'])['tensor']
    anchor = ('HMMA', 'IMMA', 'WGMMA') if tensor else ('FFMA', 'FMA')
    loops = [region for region in regions if any(inst['opcode'].startswith(anchor) for inst in region)]
    region = min(loops, key=len) if loops else section.get('instructions', [])
    body = staged_body(region, regions, spec.get('staged_loads_per_lane', [])) if tensor and region else region
    opcodes = [inst['opcode'] for inst in body] if body else section['opcodes']
    counts = classify(opcodes)
    warp_hmma = spec.get('warp_hmma_count', 0)
    if tensor or warp_hmma:
        if not warp_hmma and all(op.startswith('HMMA.16816') for op in opcodes if op.startswith(anchor)):
            warp_hmma = spec['semantic_compute_ops'] / 4096
        if not warp_hmma:
            raise ValueError('warp_hmma_count required for unknown MMA shape')
        scale = warp_hmma / max(1, counts['tensor'])
    else:
        flops = 2 * sum(op.startswith(anchor) for op in opcodes) or counts['fp32']
        scale = spec['semantic_compute_ops'] / (32 * flops) if flops else (
            spec['logical_bytes'] / (32 * spec['memory_instruction_bytes'] * max(1, counts['global'])))
    mix = Counter({key: value * scale for key, value in Counter(opcodes).items()})
    if loops and not tensor and not counts['global']:
        enclosing = [outer for outer in regions if outer[0]['pc'] <= region[0]['pc'] and
                     outer[-1]['pc'] >= region[-1]['pc'] and any(i['opcode'].startswith('LDG') for i in outer)]
        if enclosing:
            staging = [inst['opcode'] for inst in min(enclosing, key=len)
                       if not region[0]['pc'] <= inst['pc'] <= region[-1]['pc']]
            requests = spec.get('total_access_bytes', spec['logical_bytes']) / bytes_per_request
            weight = requests / classify(staging)['global']
            mix.update({key: count * weight for key, count in Counter(staging).items()})
    if loops and tensor:
        outside = [inst['opcode'] for inst in section['instructions']
                   if not region[0]['pc'] <= inst['pc'] <= region[-1]['pc']]
        if 'EXIT' in outside:
            outside = outside[:outside.index('EXIT') + 1]
        warps = spec['grid_ctas'] * math.ceil(spec['threads_per_cta'] / 32)
        mix.update({key: count * warps for key, count in Counter(outside).items()})
    dynamic = dict.fromkeys(counts, 0.0)
    pipe_counts: Counter[str] = Counter()
    for opcode, count in mix.items():
        for pipe, present in ad102_pipe_counts([opcode]).items():
            if present:
                pipe_counts[pipe] += count
        for category, present in classify([opcode]).items():
            if present:
                dynamic[category] += count
    dynamic['tensor'] = warp_hmma
    if include_pipe_counts:
        return dynamic, mix['HADD2.F32'], dict(pipe_counts)
    return dynamic, mix['HADD2.F32']


@lru_cache(maxsize=512)
def _tag_geometry(patterns_key: tuple) -> tuple[float, float]:
    tags = payload = 0.0
    for encoded in patterns_key:
        pattern = dict(encoded)
        lanes = pattern.get('lanes', 32)
        width = pattern['bytes_per_lane']
        addresses = (lane_address_offset(pattern, lane) for lane in range(lanes))
        lines = {byte // 128 for start in addresses for byte in range(start, start + width)}
        tags += len(lines) * pattern.get('weight', 1)
        payload += width * lanes * pattern.get('weight', 1)
    return tags, payload


def tag_issue_cycles(spec: dict, access: float, sectors: float, active_sms: float, rate: float) -> float:
    """One tag lookup or up to `rate` sectors per L1TEX wavefront."""
    patterns_key = tuple(tuple(sorted(pattern.items())) for pattern in spec.get('global_access_patterns', []))
    tags, payload = _tag_geometry(patterns_key)
    return max(sectors / rate, access * tags / payload if payload else 0) / active_sms


def multi_regime_cycles(spec: dict, section: dict, hardware: dict, occ: dict,
                        transactions: dict, conflict: float, critical: float) -> dict:
    device = hardware['device']
    bench = hardware.get('v7_microbench', {})
    streaming = bench.get('streaming_bandwidth', {})
    sm_count = device['sm_count']
    grid = spec['grid_ctas']
    active_sms = min(grid, sm_count)
    warps = min(occ['active_warps_per_sm'], grid * occ['warps_per_cta'] / active_sms)
    waves_per_sm = math.ceil(grid / active_sms)
    wave_util = grid / (active_sms * waves_per_sm)
    amplification = transactions['sector_amplification']
    tensor_cfg = spec.get('warp_hmma_count') and not spec.get('staged_loads_per_lane')
    cfg = build_sass_cfg(section) if tensor_cfg or any(
        op.startswith(('LDG.E.STRONG', 'ATOM', 'MEMBAR')) for op in section['opcodes']) else None
    strong_wait = bool(cfg and cfg['has_strong_wait_loop'])
    if tensor_cfg:
        dynamic, pipe_counts = cfg_warp_instruction_mix(spec, section, cfg)
        conversions = 0.0
    else:
        dynamic, conversions, pipe_counts = warp_instruction_mix(
            spec, section, transactions['logical_bytes_per_warp'], include_pipe_counts=True
        )
    total = sum(dynamic.values())
    tensor = 0.0
    if dynamic['tensor']:
        pipe = bench.get('hmma_fp16_fp32')
        if not pipe:
            raise ValueError('tensor model needs the measured HMMA pipe rate')
        rate = pipe['device_warp_hmma_per_gpc_cycle'] / 128 * device.get('tensor_throughput_scale', 1.0)
        rate = min(rate, warps / pipe['dependent_cycles_per_hmma'])
        tensor = dynamic['tensor'] / (rate * active_sms * wave_util)
    schedulers = 4
    overhead = device.get('non_math_overhead_scale', 1.0)
    if overhead < 0:
        raise ValueError('non_math_overhead_scale must be nonnegative')
    issue_work = total if tensor_cfg else total - dynamic['tensor']
    issue = (issue_work + (overhead - 1) * (dynamic['integer'] + dynamic.get('uniform', 0) + dynamic['control'])) / schedulers
    int_pipe = (dynamic['integer'] + dynamic.get('uniform', 0)) * overhead / 2
    lsu_pipe = dynamic['shared'] * conflict + dynamic['global'] + dynamic.get('ldgsts', 0)
    async_copy = pipe_counts.get('ldgsts', 0) > 0
    stages = max(2, int(spec.get('pipeline_stages', 0))) if async_copy else 1
    alpha = DEFAULT_OVERLAP_ALPHA / stages
    capacity = active_sms * wave_util
    if tensor_cfg:
        scalar_math = (dynamic['fp32'] / schedulers + dynamic['sfu'] * 2 + dynamic['fp64'] * 16) / capacity
        math_service = tensor + scalar_math
        independent = (max(int_pipe, lsu_pipe) + DEFAULT_OVERLAP_ALPHA * min(int_pipe, lsu_pipe)) / capacity
        simt = max(issue / capacity, scalar_math, independent)
        compute = max(issue / capacity, max(math_service, independent)
                      + DEFAULT_OVERLAP_ALPHA * min(math_service, independent))
    else:
        arithmetic = max(int_pipe, conversions, dynamic['sfu'] * 2, dynamic['fp32'] / schedulers)
        simt = max(issue, max(arithmetic, lsu_pipe) + alpha * min(arithmetic, lsu_pipe)) / capacity
        compute = max(simt, tensor) + alpha * min(simt, tensor)

    access = spec.get('total_access_bytes', spec.get('effective_memory_bytes', spec['logical_bytes']))
    hit = 0.0
    l2_bw = dram_bw = 1008 / 2.52
    if streaming:
        l2_bw = streaming['l2_resident_read']['effective_bytes_per_gpc_cycle']
        dram_bw = streaming['dram_dominated_read']['effective_bytes_per_gpc_cycle']
        if 'working_set_bytes' in spec:
            hit = resident_hit_rate(spec['working_set_bytes'], device['l2_cache_bytes'], streaming['read'])
    l2_bw *= device.get('l2_bw_scale', device.get('l2_bandwidth_scale', 1.0))
    dram_bw *= (device['theoretical_memory_bandwidth_gb_per_s'] / 1008) * device.get('dram_bw_scale', 1.0)
    sector_bytes = access * amplification
    # A sparse gather without tile-local reuse forwards its unused sector bytes too.
    fill = spec.get('sector_fill_fraction', 1 / max(1.0, amplification))
    l2_bytes = min(sector_bytes, access / fill)
    dram_bytes = l2_bytes * (1 - hit)
    if streaming and 'concurrent_working_set_bytes' in spec:
        footprint = spec['concurrent_working_set_bytes']
        if not 0 <= footprint <= spec['working_set_bytes']:
            raise ValueError('concurrent working set must be a subset of the working set')
        reuse_hit = resident_hit_rate(footprint, device['l2_cache_bytes'], streaming['read'])
        compulsory_bytes = spec['working_set_bytes'] * (1 - hit)
        dram_bytes = min(l2_bytes, max((1 - reuse_hit) * l2_bytes, compulsory_bytes))
        hit = max(0.0, min(1.0, 1 - dram_bytes / max(1.0, l2_bytes)))
    l2 = l2_bytes / l2_bw
    dram = dram_bytes / dram_bw
    lsu = tag_issue_cycles(spec, access, sector_bytes / 32, active_sms, device.get('l1_sector_throughput', 4))
    chase = hardware['measured_pointer_chase']
    latency = hit * chase['l2']['cycles_per_access'] + (1 - hit) * chase['dram']['cycles_per_access']
    raw = spec['serialized_memory_ops'] * latency
    exposed = raw / max(1, warps / schedulers)
    # A CTA barrier drains the global-to-shared producer before the consumer runs.
    # Charge one unhidden round trip per serialized tile per residency wave.
    staged = any(op.startswith('BAR.') for op in section['opcodes']) and any(
        op.startswith('STS') for op in section['opcodes'])
    wave_latency = spec.get('cta_staged_load_rounds', 0) * latency * occ['waves'] if staged else 0.0
    warps_per_cta = occ['warps_per_cta']
    bar_per_cta_warp = pipe_counts.get('bar', 0) / (grid * warps_per_cta)
    if not wave_latency and warps_per_cta > 1 and bar_per_cta_warp and (async_copy or strong_wait):
        drain = bar_per_cta_warp * DEFAULT_BARRIER_LATENCY * (warps_per_cta - 1) / schedulers
        wave_latency = occ['waves'] * (drain + (chase['l2']['cycles_per_access'] if strong_wait else 0))
    # The chip-side bandwidth and the SM-side L2 injection limit are separate roofs.
    # This allows a few SMs to use more than their pro-rata share of DRAM.
    injection = l2_bytes / (l2_bw / 128 * active_sms)
    throughput = max(l2, injection, dram, lsu)
    limits = {'Compute-Tensor' if tensor >= simt and tensor else 'Compute-SIMT': compute,
              'L2-Bandwidth': max(l2, injection), 'DRAM-Bandwidth': dram,
              'Latency-Exposed': lsu + exposed}
    regime = max(limits, key=limits.get)
    balanced = max(max(limits.values()), compute + wave_latency, critical) + alpha * min(compute, throughput)
    skew = spec.get('cta_work_skew', 1.0)
    tail = 0.0
    bulk = balanced
    if skew > 1:
        hot = spec.get('hot_cta_count', min(sm_count, max(1, grid // skew)))
        fraction = hot * (skew - 1) / grid
        if not 0 < hot <= grid or not 0 < fraction < 1:
            raise ValueError('inconsistent hot CTA count or max/mean work skew')
        tail_sms = min(hot, sm_count)
        local_share = fraction * active_sms / tail_sms
        bulk = balanced * (1 - fraction)
        tail = max(fraction * max(l2, dram), local_share * max(injection, compute, lsu),
                   (skew - 1) * math.ceil(hot / tail_sms) * raw / max(1, occ['warps_per_cta'] / schedulers))
        if tail > balanced * fraction:
            regime = 'Wave-Tail-Skew'
    wave_overhead = DEFAULT_LAUNCH_OVERHEAD + (occ['waves'] - 1) * DEFAULT_WAVE_SWITCH_OVERHEAD
    cycles = bulk + tail + wave_overhead
    bottleneck = ('Compute-bound' if regime.startswith('Compute') else
                  'Latency-bound' if regime == 'Latency-Exposed' else 'Memory-bound')
    diagnostics = dict(issue_floor_cycles=issue / capacity, scalar_math_cycles=scalar_math,
                       lsu_instruction_cycles=lsu_pipe / capacity, independent_cycles=independent) if tensor_cfg else {}
    return dict(**diagnostics, dynamic_instruction_counts=dynamic, ad102_pipe_instruction_counts=pipe_counts,
                predicted_cycles=round(cycles, 3),
                predicted_ms_at_2_52GHz=round(cycles / 2.52e6, 6), bottleneck=bottleneck, regime=regime,
                versatility_tax_ratio=(total - dynamic['fp32'] - dynamic['tensor']) / total if total else 0,
                l2_estimated_hit_rate=hit, l2_traffic_bytes=l2_bytes, dram_traffic_bytes=dram_bytes,
                tensor_cycles=round(tensor, 3), simt_compute_cycles=round(simt, 3),
                wave_overhead_cycles=round(wave_overhead, 3), overlap_alpha=alpha,
                barrier_drain_cycles=round(wave_latency, 3), bar_per_cta_warp=bar_per_cta_warp,
                has_strong_wait_loop=strong_wait,
                l2_throughput_cycles=round(max(l2, injection), 3), dram_throughput_cycles=round(dram, 3),
                lsu_sector_cycles=round(lsu, 3), skew_tail_cycles=round(tail, 3), compute_cycles=round(compute, 3),
                throughput_cycles=round(throughput, 3), raw_latency_cycles=round(raw, 3),
                latency_cycles=round(exposed, 3), exposed_latency_cycles=round(exposed, 3))


def model(
    workload: str,
    variant: str,
    hardware: dict[str, Any],
    spec: dict[str, Any],
    section: dict[str, Any],
    resources: dict[str, int],
) -> dict[str, Any]:
    if hardware.get('dse_overrides'):
        overrides = dict(hardware['dse_overrides'])
        hardware = {**hardware, 'device': {**hardware['device'], **overrides}}
        if 'l2_cache_mib' in overrides:
            hardware['device']['l2_cache_bytes'] = int(overrides['l2_cache_mib'] * 1024 ** 2)
        if 'dram_latency_cycles' in overrides or 'l2_latency_cycles' in overrides:
            chase = {**hardware['measured_pointer_chase']}
            for level in ('dram', 'l2'):
                key = f'{level}_latency_cycles'
                if key in overrides:
                    chase[level] = {**chase[level], 'cycles_per_access': overrides[key]}
            hardware['measured_pointer_chase'] = chase
    device = hardware["device"]
    counts = classify(section["opcodes"])
    global_model = global_transaction_model(spec)
    shared_model = shared_bank_model(spec)
    critical_path = critical_path_model(spec, section, hardware)
    occupancy_info = occupancy(spec, resources, int(device["sm_count"]), device)
    global_amplification = float(global_model['sector_amplification'])
    row = {
        'workload': workload, 'variant': variant, 'kernel': spec['kernel_key'],
        'profiled_instruction_count': len(section['opcodes']), 'static_instruction_counts': counts,
        'registers_per_thread': resources.get('registers_per_thread', 0), 'shared_bytes': resources.get('shared_bytes', 0),
        'grid_ctas': spec['grid_ctas'], 'threads_per_cta': spec['threads_per_cta'],
        'waves': occupancy_info['waves'], 'ctas_per_sm': occupancy_info['ctas_per_sm'],
        'critical_path_cycles': round(critical_path['critical_path_cycles'], 3),
        'critical_path_body_cycles': round(critical_path['critical_path_body_cycles'], 3),
        'loop_count': int(critical_path['loop_count']),
        'static_memory_bytes_per_iteration': memory_bytes_per_instruction(section['opcodes']),
        'global_sector_amplification': round(global_amplification, 4),
        'estimated_sectors_per_warp': round(float(global_model['sectors_per_warp']), 3),
        'shared_bank_conflict_factor': round(float(shared_model['conflict_factor']), 4),
        'global_pattern_count': int(global_model['pattern_count']), 'shared_pattern_count': int(shared_model['pattern_count']),
    }
    if 'v7_microbench' in hardware or spec.keys() & {
        'working_set_bytes', 'total_access_bytes', 'cta_work_skew', 'warp_hmma_count'
    }:
        row.update(multi_regime_cycles(spec, section, hardware, occupancy_info, global_model,
                                       shared_model['conflict_factor'], critical_path['critical_path_cycles']))
        return row
    body_instruction_count = sum(
        counts[name]
        for name in ("fp32", "integer", "sfu", "tensor", "shared", "global", "other")
    )
    semantic_ops = float(spec["semantic_compute_ops"])
    body_scale = semantic_ops / max(1, body_instruction_count)
    dynamic_counts = {
        name: count * body_scale for name, count in counts.items()
    }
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
    row.update({
        "predicted_cycles": round(predicted_cycles, 3),
        "predicted_ms_at_2_52GHz": round(predicted_cycles / 2.52e6, 6),
        "bottleneck": bottleneck,
        "dynamic_instruction_counts": dynamic_counts,
        "compute_cycles": round(compute_cycles, 3),
        "throughput_cycles": round(throughput_cycles, 3),
        "latency_cycles": round(exposed_latency_cycles, 3),
        "raw_latency_cycles": round(raw_latency_cycles, 3),
        "exposed_latency_cycles": round(exposed_latency_cycles, 3),
        "overlap_alpha": overlap_alpha,
        "wave_overhead_cycles": round(wave_overhead, 3),
    })
    total = sum(dynamic_counts.values())
    row.update(regime=('Latency-Exposed' if bottleneck == 'Latency-bound' else
                       'Compute-SIMT' if compute_cycles > throughput_cycles else 'DRAM-Bandwidth'),
               l2_estimated_hit_rate=0.0, tensor_cycles=0.0, l2_throughput_cycles=0.0,
               dram_throughput_cycles=row['throughput_cycles'], lsu_sector_cycles=0.0, skew_tail_cycles=0.0,
               versatility_tax_ratio=1 - (dynamic_counts['fp32'] + dynamic_counts['tensor']) / total if total else 0)
    return row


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
