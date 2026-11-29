"""Derive blind inputs from the Phase 1 launchers, not profiler measurements."""

import argparse
import json
from pathlib import Path


MANIFEST = Path(__file__).with_name('sota_blind_manifest.json')
HALF = 2
HMMA_FLOPS = 2 * 16 * 8 * 16


def ceildiv(size, tile):
    return (size + tile - 1) // tile


def entry(key, grid, threads, flops, footprint, traffic, steps, dynamic_smem, hmmas):
    return dict(kernel_key=key, grid_ctas=grid, threads_per_cta=threads,
                active_threads=grid * threads, semantic_compute_ops=flops,
                working_set_bytes=footprint, total_access_bytes=traffic, logical_bytes=traffic,
                serialized_memory_ops=steps, dynamic_shared_bytes=dynamic_smem,
                memory_instruction_bytes=16, warp_hmma_count=hmmas)


def cutlass(rows, cols, depth):
    """sota_cutlass_gemm.cu: beta=0; multistage operand buffers alias the epilogue."""
    tile_m, tile_n, tile_k, stages = 128, 128, 32, 4
    grid = ceildiv(rows, tile_m) * ceildiv(cols, tile_n)
    steps = depth // tile_k
    inputs = (tile_m + tile_n) * tile_k * HALF
    flops = 2 * rows * cols * depth
    return entry('13MmaMultistageINS1_9GemmShapeILi128ELi128ELi32EEE', grid,
                 32 * (tile_m // 64) * (tile_n // 64), flops,
                 (rows * depth + cols * depth + rows * cols) * HALF,
                 grid * steps * inputs + rows * cols * HALF, steps,
                 stages * inputs, flops // HMMA_FLOPS)


def marlin(rows):
    """marlin_cuda_kernel.cu: small-M dispatch, init_slice, global_reduce, barrier_*.

    Each interior stripe boundary splits a column unless it is on a K wrap.
    C holds the partials. Count one successful lock load and one release per
    contributor (instruction payload, not sectors); extra spin polls are unknown.
    """
    depth, cols, group = 4096, 11008, 128
    tile_k, tile_n, padded_m = 16 * 8, 16 * 8, 16
    grid = 128  # marlin_cuda defaults to cudaDevAttrMultiProcessorCount on this device.
    k_tiles, n_tiles = depth // tile_k, cols // tile_n
    stripe = ceildiv(k_tiles * n_tiles, grid)
    splits = [offset // k_tiles for offset in range(stripe, k_tiles * n_tiles, stripe)
              if offset % k_tiles]
    locks = len(set(splits))
    contributors = len(splits) + locks
    partials = 2 * len(splits) * rows * tile_n * HALF
    lock_traffic = contributors * (4 + 4)
    activation = rows * depth * HALF
    weights = depth * cols // 2
    scales = (depth // group) * cols * HALF
    output = rows * cols * HALF
    return entry('_Z6MarlinILi256ELi1ELi8ELi8ELi4ELi8EE', grid, 256,
                 2 * rows * cols * depth, activation + weights + scales + output + 4 * locks,
                 n_tiles * activation + weights + scales + output + partials + lock_traffic,
                 stripe, 96 * 1024, 2 * padded_m * cols * depth // HMMA_FLOPS)


def flash(batch, length):
    """sota_flash_attn2.py + Flash_fwd_kernel_traits<128,64,64,4,false,false>.

    Causality skips whole KV blocks, not the masked half of diagonal MMAs.
    Separate Q/K/V shared buffers; one fp32 log-sum-exp per query row.
    """
    heads, dim, block_m, block_n, warps = 32, 128, 64, 64, 4
    planes = batch * heads
    blocks = length // block_m
    pairs = planes * blocks * (blocks + 1) // 2
    tensor_bytes = planes * length * dim * HALF
    lse_bytes = planes * length * 4
    kv_tile_bytes = 2 * block_n * dim * HALF
    useful_flops = 4 * planes * (length * (length + 1) // 2) * dim
    return entry('23Flash_fwd_kernel_traitsILi128ELi64ELi64ELi4ELb0ELb0E',
                 planes * blocks, warps * 32, useful_flops, 4 * tensor_bytes + lse_bytes,
                 pairs * kv_tile_bytes + 2 * tensor_bytes + lse_bytes,
                 pairs / (planes * blocks), block_m * dim * HALF + kv_tile_bytes,
                 pairs * 4 * block_m * block_n * dim // HMMA_FLOPS)


def manifest():
    return {'cutlass': {'m1024': cutlass(1024, 1024, 1024),
                        'm2048': cutlass(2048, 4096, 4096)},
            'marlin': {'b1': marlin(1), 'b16': marlin(16)},
            'flash_attn2': {'s1024': flash(2, 1024), 's4096': flash(1, 4096)}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    text = json.dumps(manifest(), indent=2) + '\n'
    if parser.parse_args().check:
        if text != MANIFEST.read_text():
            raise SystemExit(f'{MANIFEST} disagrees with source geometry')
    else:
        MANIFEST.write_text(text)
