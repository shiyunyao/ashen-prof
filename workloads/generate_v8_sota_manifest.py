"""Extend the blind source geometry with AD102 concurrent tiles and async stages."""

import argparse
import json
from pathlib import Path

from generate_sota_manifest import HALF, ceildiv, manifest as blind_manifest


MANIFEST = Path(__file__).with_name('sota_v8_manifest.json')


def active_ctas(spec):
    """Shared memory is the limiting residency resource for these three launchers."""
    ctas_per_sm = (100 * 1024) // spec['dynamic_shared_bytes']
    return min(spec['grid_ctas'], 128 * ctas_per_sm)


def add_pipeline_geometry(specs, cutlass_shapes, flash_shapes):
    for shape, rows, depth in cutlass_shapes:
        spec = specs['cutlass'][shape]
        active = active_ctas(spec)
        tile_m, tile_n = 128, 128
        grid_m = ceildiv(rows, tile_m)
        m_tiles, n_tiles = min(active, grid_m), ceildiv(active, grid_m)
        strips = (m_tiles * tile_m + n_tiles * tile_n) * depth
        spec.update(pipeline_stages=4, concurrent_working_set_bytes=HALF * (strips + active * tile_m * tile_n))
    for spec in specs['marlin'].values():
        assert active_ctas(spec) == spec['grid_ctas']
        spec.update(pipeline_stages=4, concurrent_working_set_bytes=spec['working_set_bytes'])
    for shape, length in flash_shapes:
        spec = specs['flash_attn2'][shape]
        active = active_ctas(spec)
        block_m, dim = 64, 128
        heads = ceildiv(active, length // block_m)
        kv = heads * 2 * length * dim * HALF
        qo = active * 2 * block_m * dim * HALF
        spec.update(pipeline_stages=2, concurrent_working_set_bytes=kv + qo)
    return specs


def manifest():
    return add_pipeline_geometry(blind_manifest(), [('m1024', 1024, 1024), ('m2048', 2048, 4096)],
                                 [('s1024', 1024), ('s4096', 4096)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    text = json.dumps(manifest(), indent=2) + '\n'
    if parser.parse_args().check:
        if MANIFEST.read_text() != text:
            raise SystemExit(f'{MANIFEST} disagrees with source geometry')
    else:
        MANIFEST.write_text(text)
