#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path


LAYERS = 28
HIDDEN = 3584
INTERMEDIATE = 18944
QUERY_HEADS = 28
KV_HEADS = 4
HEAD_DIM = 128
VOCAB = 152064


def ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def patterns(*entries: tuple[int, int, int]) -> list[dict[str, int]]:
    return [
        {
            "bytes_per_lane": bytes_per_lane,
            "lane_stride_bytes": lane_stride_bytes,
            "weight": weight,
        }
        for bytes_per_lane, lane_stride_bytes, weight in entries
    ]


def norm_entry(kernel_key: str) -> dict[str, object]:
    return {
        "kernel_key": kernel_key,
        "grid_ctas": 1,
        "threads_per_cta": 256,
        "active_threads": 256,
        "semantic_compute_ops": 3 * HIDDEN,
        "logical_bytes": 9 * HIDDEN,
        "serialized_memory_ops": 2,
        "memory_instruction_bytes": 4,
        "loop_trip_count": ceil_div(HIDDEN, 256),
        "global_access_patterns": patterns((4, 4, 2)),
    }


def gemv_entry(kernel_key: str, rows: int, columns: int) -> dict[str, object]:
    packed_columns = ceil_div(columns, 8)
    scale_groups = ceil_div(columns, 32)
    packed_bytes = rows * packed_columns * 4
    scale_bytes = rows * scale_groups * 2
    logical_bytes = packed_bytes + scale_bytes + columns * 4 + rows * 4
    grid_ctas = ceil_div(rows, 8)
    return {
        "kernel_key": kernel_key,
        "grid_ctas": grid_ctas,
        "threads_per_cta": 256,
        "active_threads": grid_ctas * 256,
        "semantic_compute_ops": rows * columns,
        "logical_bytes": logical_bytes,
        "serialized_memory_ops": ceil_div(columns, 256),
        "memory_instruction_bytes": 4,
        "global_access_patterns": patterns((4, 4, 1)),
    }


def attention_split_entry(sequence_length: int) -> dict[str, object]:
    splits = 4 if sequence_length == 512 else 16
    split_tokens = sequence_length // splits
    grid_ctas = QUERY_HEADS * splits
    logical_bytes = (
        QUERY_HEADS * sequence_length * HEAD_DIM * 4
        + QUERY_HEADS * splits * HEAD_DIM * 4
        + QUERY_HEADS * HEAD_DIM * 4
        + QUERY_HEADS * splits * 8
    )
    return {
        "kernel_key": "decode_attention_splitk_kernel",
        "grid_ctas": grid_ctas,
        "threads_per_cta": HEAD_DIM,
        "active_threads": grid_ctas * HEAD_DIM,
        "semantic_compute_ops": QUERY_HEADS * sequence_length * HEAD_DIM * 4,
        "logical_bytes": logical_bytes,
        "serialized_memory_ops": split_tokens,
        "memory_instruction_bytes": 4,
        "loop_trip_count": split_tokens,
        "global_access_patterns": patterns((2, 2, 2), (4, 4, 1)),
    }


def attention_reduce_entry(sequence_length: int) -> dict[str, object]:
    splits = 4 if sequence_length == 512 else 16
    logical_bytes = (
        QUERY_HEADS * splits * HEAD_DIM * 4
        + QUERY_HEADS * splits * 8
        + QUERY_HEADS * HEAD_DIM * 4
    )
    return {
        "kernel_key": "decode_attention_reduce_kernel",
        "grid_ctas": QUERY_HEADS,
        "threads_per_cta": HEAD_DIM,
        "active_threads": QUERY_HEADS * HEAD_DIM,
        "semantic_compute_ops": QUERY_HEADS * HEAD_DIM * 2 * splits,
        "logical_bytes": logical_bytes,
        "serialized_memory_ops": splits,
        "memory_instruction_bytes": 4,
        "loop_trip_count": splits,
        "global_access_patterns": patterns((4, 4, 1)),
    }


def make_manifest(sequence_length: int) -> dict[str, dict[str, dict[str, object]]]:
    qkv_size = (QUERY_HEADS + 2 * KV_HEADS) * HEAD_DIM
    entries = {
        "rmsnorm_attn": norm_entry("rmsnorm_attn_kernel"),
        "qkv_proj": gemv_entry("qkv_proj_kernel", qkv_size, HIDDEN),
        "decode_attention_splitk": attention_split_entry(sequence_length),
        "decode_attention_reduce": attention_reduce_entry(sequence_length),
        "o_proj": gemv_entry("o_proj_kernel", HIDDEN, HIDDEN),
        "rmsnorm_mlp": norm_entry("rmsnorm_mlp_kernel"),
        "gate_up_proj": gemv_entry("gate_up_proj_kernel", 2 * INTERMEDIATE, HIDDEN),
        "silu_mul": {
            "kernel_key": "silu_mul_kernel",
            "grid_ctas": ceil_div(INTERMEDIATE, 256),
            "threads_per_cta": 256,
            "active_threads": ceil_div(INTERMEDIATE, 256) * 256,
            "semantic_compute_ops": 3 * INTERMEDIATE,
            "logical_bytes": 12 * INTERMEDIATE,
            "serialized_memory_ops": 1,
            "memory_instruction_bytes": 4,
            "global_access_patterns": patterns((4, 4, 1)),
        },
        "down_proj": gemv_entry("down_proj_kernel", HIDDEN, INTERMEDIATE),
        "lm_head": gemv_entry("lm_head_kernel", VOCAB, HIDDEN),
    }
    return {f"qwen7b_{name}": {"optimized": spec} for name, spec in entries.items()}


def main() -> None:
    root = Path(__file__).resolve().parent
    for sequence_length in (512, 4096):
        path = root / f"qwen7b_manifest_seq{sequence_length}.json"
        path.write_text(json.dumps(make_manifest(sequence_length), indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
