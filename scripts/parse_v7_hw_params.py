"""Merge one complete, warm-cache v7 collection into a separate hardware profile."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
SIZES = (16, 32, 48, 64, 68, 70, 72, 74, 76, 80, 96, 160, 256)
CYCLES = 'gpc__cycles_elapsed.max'
TIME = 'gpu__time_duration.sum'
HMMA = 'sm__inst_executed_pipe_tensor.sum'
DRAM = 'dram__bytes.sum'
L2 = 'lts__t_bytes.sum'
HIT = 'lts__t_sector_hit_rate.pct'
UNITS = {CYCLES: 'cycle', TIME: 'ns', HMMA: 'inst', DRAM: 'byte', L2: 'byte', HIT: '%'}


def counters(path, kernel, metrics):
    with path.open(newline='') as source:
        rows = csv.reader(source)
        header = next((row for row in rows if row[:1] == ['ID']), None)
        if not header:
            raise ValueError(f'{path}: no NCU raw CSV header')
        units = dict(zip(header, next(rows, [])))
        records = [dict(zip(header, row)) for row in rows if row and row[0].isdigit()]
    if len(records) != 1 or kernel not in records[0]['Kernel Name']:
        raise ValueError(f'{path}: expected exactly one profiled {kernel} launch')
    result = {}
    for name in (CYCLES, TIME, *metrics):
        if units.get(name) != UNITS[name]:
            raise ValueError(f'{path}: missing {name} or unexpected unit {units.get(name)!r}')
        value = float(records[0][name].replace(',', ''))
        if not math.isfinite(value) or value < 0 or (name not in (DRAM, HIT) and not value):
            raise ValueError(f'{path}: invalid {name}: {value}')
        result[name] = value
    return result


def samples(run, case, mib=None):
    tag = case if mib is None else f'{case}_{mib}'
    path = run / f'{tag}.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if ([row['trial'] for row in rows] != list(range(5)) or
            any(row['case'] != case or row.get('mib') != mib or
                not 0 < row['event_ms'] < math.inf for row in rows)):
        raise ValueError(f'{path}: incomplete or inconsistent timing samples')
    return rows


def tensor(run):
    result = {}
    for case, kernel in [('tensor', 'hmma_throughput'), ('latency', 'hmma_latency')]:
        rows = samples(run, case)
        raw = counters(run / f'{case}.csv', kernel, (HMMA,))
        if any(row['warp_mmas'] != raw[HMMA] for row in rows):
            raise ValueError(f'{case}: tensor instruction counter disagrees with issued warp MMAs')
        per_ms = raw[HMMA] / median(row['event_ms'] for row in rows)
        if case == 'tensor':
            result['sustained_dense_tflops'] = per_ms * (2 * 16 * 8 * 16) / 1e9
            result['device_warp_hmma_per_gpc_cycle'] = raw[HMMA] / raw[CYCLES]
        else:
            if any(row['chain_cycles'] <= 0 for row in rows):
                raise ValueError('Missing dependent-chain clock measurement')
            # Single-warp kernel (1x32): raw[HMMA] equals dependent chain length (iterations=4096).
            result['dependent_cycles_per_hmma'] = median(row['chain_cycles'] for row in rows) / raw[HMMA]
            result['dependent_chain_length_warp_hmma'] = int(raw[HMMA])
        result[f'{case}_counters'] = raw
    return result


def sweep(run, case, mib):
    rows = samples(run, case, mib)
    payload = mib * 2**20 * (2 if case == 'rmw' else 1)
    raw = counters(run / f'{case}_{mib}.csv', 'stream_sweep', (DRAM, L2, HIT))
    if raw[HIT] > 105.0:
        raise ValueError(f'{case}_{mib}: invalid L2 hit percentage: {raw[HIT]}')
    return {
        'working_set_mib': mib,
        'effective_gb_per_s': payload / (median(row['event_ms'] for row in rows) * 1e6),
        'effective_bytes_per_gpc_cycle': payload / raw[CYCLES],
        'l2_traffic_gb_per_s': raw[L2] / raw[TIME],
        'l2_traffic_bytes_per_gpc_cycle': raw[L2] / raw[CYCLES],
        'dram_traffic_gb_per_s': raw[DRAM] / raw[TIME],
        'dram_traffic_bytes_per_gpc_cycle': raw[DRAM] / raw[CYCLES],
        'dram_bytes_per_payload_byte': raw[DRAM] / payload,
        'counters': raw,
    }


def memory(run):
    curves = {case: [sweep(run, case, mib) for mib in SIZES] for case in ('read', 'rmw')}
    reads = curves['read']
    spill = [point['dram_bytes_per_payload_byte'] >= 0.10 for point in reads]
    crossing = next((index for index in range(1, len(spill))
                     if not any(spill[:index]) and all(spill[index:])), None)
    curves['read_spill_onset_bracket_mib'] = list(SIZES[crossing - 1:crossing + 1]) if crossing else None
    curves['knee_method'] = ('Last resident and first spilling read sizes, at 10% counted DRAM bytes '
                             'per requested byte. Null if no unambiguous sustained crossing.')
    for name, points in [('l2_resident', [point for point in reads if point['dram_bytes_per_payload_byte'] < 0.1]),
                         ('dram_dominated', [point for point in reads if point['dram_bytes_per_payload_byte'] >= 0.9])]:
        curves[f'{name}_read'] = {
            'sizes_mib': [point['working_set_mib'] for point in points],
            **{key: median(point[key] for point in points) if points else None
               for key in ('effective_gb_per_s', 'effective_bytes_per_gpc_cycle')},
        }
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', help='raw evidence directory printed by the runner')
    parser.add_argument('--list-sizes', action='store_true')
    args = parser.parse_args()
    if args.list_sizes:
        print(*SIZES)
        return
    if args.run is None:
        parser.error('specify a run directory')
    base = ROOT / 'results/hw_params_4090.json'
    output = base.with_stem('hw_params_4090_v7')
    merged = json.loads(base.read_text())
    run = args.run.resolve()
    merged['v7_microbench'] = {
        'evidence_directory': str(run.relative_to(ROOT) if run.is_relative_to(ROOT) else run),
        'method': ('Median of five unprofiled event samples; 32 full sweeps/sample for memory. '
                   'Read counts payload once, RMW twice; neither counts checksum stores. '
                   'Physical traffic and GPC cycles come from one separately profiled warm sweep. '
                   'HMMA counts warp instructions; clock64 chain includes amortized loop and store issue.'),
        'hmma_fp16_fp32': tensor(run),
        'streaming_bandwidth': memory(run),
    }
    temp = output.with_suffix('.json.tmp')
    temp.write_text(json.dumps(merged, indent=2, allow_nan=False) + '\n')
    temp.replace(output)
    print(output)


if __name__ == '__main__':
    main()
