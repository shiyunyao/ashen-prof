"""Derive the v7 inputs from launch geometry and global data movement, not timings."""

import argparse
import json
from pathlib import Path


def manifest():
    result = {}

    def entry(name, opt, blocks, threads, macs, footprint, access, steps, width, label,
              skew=1, hmma=0, stride=None):
        variant = 'optimized' if opt else 'naive'
        spec = dict(kernel_key=f'{name}_{variant}', grid_ctas=blocks, threads_per_cta=threads,
                    active_threads=blocks * threads, semantic_compute_ops=macs, logical_bytes=access,
                    serialized_memory_ops=steps, memory_instruction_bytes=width,
                    working_set_bytes=footprint, total_access_bytes=access, cta_work_skew=float(skew),
                    warp_hmma_count=hmma, regime_label=label)
        if stride is not None:
            spec['global_access_patterns'] = [dict(bytes_per_lane=width, lane_stride_bytes=stride, weight=1)]
        result.setdefault(name, {})[variant] = spec

    side, threads = 1024, 256
    for opt in (False, True):
        tile_rows, tile_cols = (64, 32) if opt else (16, 16)
        blocks = side**2 // (tile_rows * tile_cols)
        inputs = blocks * (tile_rows + tile_cols) * side * 2
        entry('prefill_gemm', opt, blocks, threads, 2 * side**3, side**2 * 8, inputs + side**2 * 4,
              side // 16, 2, 'Tensor Core prefill' if opt else 'SIMT prefill',
              hmma=side**3 // (16 * 8 * 16) if opt else 0)
        result['prefill_gemm']['optimized' if opt else 'naive']['cta_staged_load_rounds'] = side // 16
        if opt:
            result['prefill_gemm']['optimized']['staged_loads_per_lane'] = [
                extent * 16 // threads for extent in (tile_rows, tile_cols)]

        stream_blocks, mib = 512, 2**20
        sink = stream_blocks * threads // 32 * 4
        payload = 320 * mib
        entry('l2_residency', opt, stream_blocks, threads, payload // 2, (32 if opt else 160) * mib + sink,
              payload + sink, payload // (16 * stream_blocks * threads), 16,
              'L2-resident sweeps' if opt else 'Beyond-L2 sweeps', stride=16)

        slices, hidden, rows = 256, 4096, 64
        expert_bytes = slices * (8 + 2 * hidden + 2 * rows * hidden + 4 * rows)
        entry('moe_routing', opt, slices, 1024, 2 * slices * hidden * rows, expert_bytes, expert_bytes,
              rows // 32 * (hidden // 32), 2, 'Balanced experts' if opt else 'Skewed experts',
              skew=1 if opt else 8, stride=2)
        result['moe_routing']['optimized' if opt else 'naive']['cta_staged_load_rounds'] = 2
        if not opt:
            result['moe_routing']['naive']['hot_cta_count'] = slices - 248

        heads, tokens, dims = 128, 4096, 128
        per_page = 16 if opt else 1
        kv_bytes = heads * (tokens * (2 * dims * 2) + dims * (2 + 4) + tokens // per_page * 4)
        warps, tiles = threads // 32, tokens // 32
        # Per warp, count K and V loads downstream of the page lookup, not stall cycles:
        # 16 scalar dimensions or two token pairs per tile. Independent loads can overlap.
        steps = tiles * 2 * (32 // (2 * warps) if opt else dims // warps)
        entry('paged_kv', opt, heads, threads, 4 * heads * tokens * dims, kv_bytes, kv_bytes,
              steps, 16 if opt else 2, 'Block-paged KV' if opt else 'Fragmented KV')
        # Grouped offsets are in 4-byte words: 16 B within a token, 512 B to its neighbor.
        # For random page_size=1 only sector membership matters: distinct aligned pages
        # imply 32 distinct sectors for every scalar gather, regardless of permutation.
        payload = (dict(bytes_per_lane=16, lane_address_mode='grouped_2d_words', group_width=16,
                        row_stride_words=4, column_stride_words=2 * dims * 2 // 4) if opt else
                   dict(bytes_per_lane=2, lane_stride_bytes=2 * dims * 2))
        spec = result['paged_kv']['optimized' if opt else 'naive']
        spec['cta_staged_load_rounds'] = 2 * tiles
        spec['sector_fill_fraction'] = 1.0
        spec['global_access_patterns'] = [
            dict(payload, weight=warps * steps),
            dict(bytes_per_lane=4, lanes=32 // per_page, lane_stride_bytes=4, weight=tiles),
            dict(bytes_per_lane=2, lane_stride_bytes=2, weight=dims // 32),
            dict(bytes_per_lane=4, lane_stride_bytes=4, weight=dims // 32),
        ]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = Path(__file__).with_name('vaai_manifest.json')
    text = json.dumps(manifest(), indent=2) + '\n'
    if args.check:
        if text != path.read_text():
            raise SystemExit(f'{path} disagrees with the benchmark geometry')
    else:
        path.write_text(text)
