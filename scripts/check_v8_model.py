"""Read-only regression, mechanism and single-parameter sensitivity checks."""

import csv
import io
import json
from unittest.mock import patch

import reproduce_v6_1 as legacy
from run_v8_sota_eval import HW, ROOT, profiles, vprof
import vaai_dse


def check_v61():
    checked = []

    def compare(path, rows):
        buffer = io.StringIO(newline='')
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        assert buffer.getvalue().encode() == path.read_bytes(), path
        checked.extend(rows)

    hardware = json.loads(legacy.HARDWARE.read_text())
    with patch.object(legacy, 'write_csv', compare):
        legacy.basic_regression(vprof, hardware)
        legacy.qwen_regression(vprof, hardware, 'qwen7b', 28, 'qwen7b_decode')
        legacy.qwen_regression(vprof, hardware, 'qwen14b', 48, 'qwen14b_decode_v5')
    assert len(checked) == 52
    print('v6.1: 52/52 rows byte-identical')


def check_vaai(hardware):
    portfolio = vaai_dse.load_profiles(hardware)
    pairs = {}
    with (ROOT / 'results/v7_0/vaai_fast_model.csv').open() as handle:
        for frozen in csv.DictReader(handle):
            name, variant = frozen['workload'], frozen['variant']
            profile = portfolio[f'{name}_{variant}']
            row = vaai_dse.evaluate(profile, hardware)
            cycles = row['predicted_cycles']
            assert cycles == float(frozen['vprof_cycles']), (name, variant)
            for field in ('l2_estimated_hit_rate', 'dram_traffic_bytes'):
                assert row[field] == float(frozen[field])
            pairs.setdefault(name, {})[variant] = (cycles, 100 * (cycles / float(frozen['ncu_cycles']) - 1))
    assert len(pairs) == 4
    for name, pair in pairs.items():
        assert pair['optimized'][0] < pair['naive'][0]
        print(f"{name}: unchanged naive/optimized errors {pair['naive'][1]:+.2f}% / {pair['optimized'][1]:+.2f}%")


def check_sota(hardware):
    sweeps = {
        'sm_count': [64, 96, 128, 160, 192], 'l2_cache_bytes': [0, 16 << 20, 72 << 20, 192 << 20],
        'theoretical_memory_bandwidth_gb_per_s': [504, 1008, 2016], 'dram_bw_scale': [0.5, 1, 2],
        'l2_bw_scale': [0.5, 1, 2], 'tensor_throughput_scale': [0.5, 1, 2],
        'registers_per_sm': [49152, 65536, 98304], 'shared_memory_bytes_per_sm': [96 << 10, 100 << 10, 192 << 10],
        'max_warps_per_sm': [8, 16, 48], 'max_ctas_per_sm': [1, 2, 32], 'l1_sector_throughput': [1, 2, 4],
        'non_math_overhead_scale': [0.25, 0.5, 1], 'l2_latency_cycles': [150, 295, 450],
        'dram_latency_cycles': [300, 450, 614, 800],
    }
    increasing = {'non_math_overhead_scale', 'l2_latency_cycles', 'dram_latency_cycles'}
    responding = set()
    for library, shape, spec, section, resource in profiles():
        def predict(overrides=None, **changes):
            return vprof.model(library, shape, {**hardware, 'dse_overrides': overrides or {}},
                               {**spec, **changes}, section, resource)

        base = predict()
        mix = base['dynamic_instruction_counts']
        pipes = base['ad102_pipe_instruction_counts']
        assert mix['ldgsts'] == pipes['ldgsts'] > 0
        assert mix['shared'] + mix['ldgsts'] == pipes['shared']
        assert sum(mix.values()) == sum(value for key, value in pipes.items() if key not in ('ldgsts', 'bar'))
        warps = spec['threads_per_cta'] // 32
        assert base['has_strong_wait_loop'] == (library == 'marlin')
        drain = base['bar_per_cta_warp'] * vprof.DEFAULT_BARRIER_LATENCY * (warps - 1) / 4
        if base['has_strong_wait_loop']:
            drain += hardware['measured_pointer_chase']['l2']['cycles_per_access']
        assert base['barrier_drain_cycles'] == round(base['waves'] * drain, 3) > 0
        assert base['overlap_alpha'] == vprof.DEFAULT_OVERLAP_ALPHA / spec['pipeline_stages']
        residency_min = dict(registers_per_sm=spec['threads_per_cta'] * resource['registers_per_thread'],
                             max_warps_per_sm=warps, shared_memory_bytes_per_sm=resource['shared_bytes'])
        for knob, values in sweeps.items():
            if knob in residency_min:
                values = sorted({residency_min[knob], *values})
            rows = [predict({knob: value}) for value in values]
            cycles = [row['predicted_cycles'] for row in rows]
            assert cycles == sorted(cycles, reverse=knob not in increasing), (library, shape, knob, cycles)
            if any(rows[0][field] != rows[-1][field] for field in (
                    'predicted_cycles', 'raw_latency_cycles', 'dram_throughput_cycles', 'lsu_sector_cycles',
                    'simt_compute_cycles', 'ctas_per_sm')):
                responding.add(knob)
            if knob == 'l2_cache_bytes':
                misses = [row['dram_traffic_bytes'] for row in rows]
                assert misses == sorted(misses, reverse=True) and misses[0] > misses[-1]
        stages = [predict(pipeline_stages=depth) for depth in (0, 2, 4, 8)]
        assert all(row['compute_cycles'] == base['compute_cycles'] for row in stages)
        assert [row['overlap_alpha'] for row in stages] == [vprof.DEFAULT_OVERLAP_ALPHA / depth for depth in (2, 2, 4, 8)]
        cycles = [row['predicted_cycles'] for row in stages]
        assert cycles == sorted(cycles, reverse=True) and cycles[0] > cycles[-1]
        sizes = (spec['concurrent_working_set_bytes'] // 2, spec['concurrent_working_set_bytes'], spec['working_set_bytes'])
        rows = [predict(concurrent_working_set_bytes=size) for size in sizes]
        for key in ('dram_traffic_bytes', 'predicted_cycles'):
            assert [row[key] for row in rows] == sorted(row[key] for row in rows)
        if library == 'flash_attn2' and shape == 's4096':
            assert rows[0]['dram_traffic_bytes'] == rows[1]['dram_traffic_bytes'] == spec['working_set_bytes']
            assert rows[2]['dram_traffic_bytes'] == rows[2]['l2_traffic_bytes']
    assert responding == sweeps.keys(), sweeps.keys() - responding
    print(f'{len(sweeps)} hardware sweeps + concurrent footprint and stage depth: monotonic on all six cases')


if __name__ == '__main__':
    check_v61()
    profile_hardware = json.loads(HW.read_text())
    check_vaai(profile_hardware)
    check_sota(profile_hardware)
