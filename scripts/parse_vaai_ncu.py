"""Parse one complete GPU-0 NCU --page raw --print-units base collection."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'workloads/vaai_manifest.json'
CACHE = ROOT / 'fast_profiler/cache_v7'
BINARY = ROOT / 'workloads/vaai_workloads'
OUTPUT = ROOT / 'results/v7_0/vaai_ground_truth_ncu.csv'
CYCLES = 'gpc__cycles_elapsed.max'
TIME = 'gpu__time_duration.sum'
TENSOR = 'sm__inst_executed_pipe_tensor.sum'
SECTORS = 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'
REQUESTS = 'l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum'
METRICS = {
    SECTORS: 'sector', REQUESTS: 'request',
    CYCLES: 'cycle', TIME: 'ns', TENSOR: 'inst', 'sm__inst_executed.sum': 'inst',
    'smsp__thread_inst_executed.sum': 'inst', 'dram__bytes.sum': 'byte', 'lts__t_bytes.sum': 'byte',
    'l1tex__t_sector_hit_rate.pct': '%', 'lts__t_sector_hit_rate.pct': '%',
    'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct': '%',
    'smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct': '%',
}


def specs():
    for workload, variants in json.loads(MANIFEST.read_text()).items():
        for variant, spec in variants.items():
            yield workload, variant, spec


def check_caches():
    sys.path.insert(0, str(ROOT / 'fast_profiler'))
    import vprof
    sections = vprof.parse_sass((CACHE / 'vaai_workloads.sass').read_text())
    resource_path = CACHE / 'vaai_workloads.res'
    if not resource_path.is_file():
        raise ValueError('missing resource cache')
    resources = vprof.parse_resources(BINARY, resource_path)
    keys = {spec['kernel_key'] for _, _, spec in specs()}
    if len(keys) != 8 or keys != sections.keys() or keys != resources.keys():
        raise ValueError('expected exactly eight matching manifest, SASS and resource names')
    for workload, variant, _ in specs():
        spec = vprof.load_spec(MANIFEST, workload, variant)
        key = spec['kernel_key']
        section = vprof.select_section(sections, key)
        ops = section['opcodes']
        if not ops or not resources[key] or ('HMMA.16816.F32' in ops) != bool(spec['warp_hmma_count']):
            raise ValueError(f'{key}: invalid SASS or resources')
    for key, opcode in [('prefill_gemm_naive', 'FFMA'), ('paged_kv_optimized', 'LDG.E.128'),
                        ('paged_kv_naive', 'LDG.E.U16')]:
        if opcode not in sections[key]['opcodes']:
            raise ValueError(f'{key}: missing expected {opcode}')


def dimensions(text):
    match = re.fullmatch(r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', text)
    if not match:
        raise ValueError(f'invalid launch dimensions: {text}')
    return math.prod(map(int, match.groups()))


def parse_file(path, spec):
    with path.open(newline='') as handle:
        rows = csv.reader(handle)
        header = next((row for row in rows if row[:1] == ['ID']), None)
        if header is None:
            raise ValueError(f'{path}: missing raw CSV header')
        units = dict(zip(header, next(rows, [])))
        records = [dict(zip(header, row)) for row in rows if row and row[0].isdigit()]
    if len(records) != 1:
        raise ValueError(f'{path}: expected exactly one profiled kernel, found {len(records)}')
    row = records[0]
    kernel = row['Kernel Name'].split('(')[0].strip().split('::')[-1]
    if (kernel != spec['kernel_key'] or row['Device'] != '0' or row['CC'] != '8.9' or
            dimensions(row['Grid Size']) != spec['grid_ctas'] or
            dimensions(row['Block Size']) != spec['threads_per_cta']):
        raise ValueError(f'{path}: kernel, device or launch shape mismatch')
    counters = {}
    for metric, unit in METRICS.items():
        allowed = (unit, '') if metric in (SECTORS, REQUESTS) else (unit,)
        if units.get(metric) not in allowed:
            raise ValueError(f'{path}: missing {metric} or unexpected unit {units.get(metric)!r}')
        value = float(row[metric].replace(',', ''))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{path}: invalid {metric} value {value}')
        counters[metric] = value
    if not counters[CYCLES] or not counters[TIME] or counters[TENSOR] != spec['warp_hmma_count']:
        raise ValueError(f'{path}: invalid duration or tensor instruction count')
    if not counters[REQUESTS]:
        raise ValueError(f'{path}: no global load requests')
    counters['global_ld_sectors_per_request'] = counters[SECTORS] / counters[REQUESTS]
    return counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--metrics', action='store_true')
    parser.add_argument('--check-caches', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='validate manifest and offline caches without NCU data')
    args = parser.parse_args()
    if args.metrics:
        print(','.join(METRICS))
        return
    if args.check_caches or args.dry_run:
        check_caches()
        if args.dry_run:
            print(f'Dry run passed for {sum(1 for _ in specs())} unique workload variants.')
        else:
            print('Verified all eight manifest/SASS/resource matches and opcode checks.')
        return
    if args.directory is None:
        parser.error('supply a raw evidence directory')
    results = []
    for workload, variant, spec in specs():
        key = spec['kernel_key']
        raw = args.directory / f'{key}.csv'
        results.append(dict(workload=workload, variant=variant, kernel_key=key,
                            raw_csv=str(raw), **parse_file(raw, spec)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
