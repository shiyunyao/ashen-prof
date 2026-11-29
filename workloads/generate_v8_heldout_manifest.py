"""Derive the three held-out launches from harness geometry, without measurement inputs."""

import argparse
import json
from pathlib import Path

from generate_sota_manifest import HALF, HMMA_FLOPS, cutlass, flash, marlin
from generate_v8_sota_manifest import add_pipeline_geometry


MANIFEST = Path(__file__).with_name('sota_v8_heldout_manifest.json')


def manifest():
    rows, tile_n, tile_k, stages = 64, 128, 128, 4
    stripe = marlin(rows)
    stripe.update(kernel_key='_Z6MarlinILi256ELi4ELi8ELi8ELi4ELi8EE',
                  warp_hmma_count=stripe['semantic_compute_ops'] // HMMA_FLOPS,
                  dynamic_shared_bytes=stages * (rows * tile_k * HALF + tile_k * tile_n // 2 + tile_n * HALF))
    specs = {'cutlass': {'m4096': cutlass(4096, 4096, 4096)}, 'marlin': {'b64': stripe},
             'flash_attn2': {'s2048': flash(2, 2048)}}
    return add_pipeline_geometry(specs, [('m4096', 4096, 4096)], [('s2048', 2048)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    text = json.dumps(manifest(), indent=2) + '\n'
    if parser.parse_args().check:
        if not MANIFEST.is_file() or MANIFEST.read_text() != text:
            raise SystemExit(f'{MANIFEST} disagrees with source geometry')
    else:
        MANIFEST.write_text(text)
