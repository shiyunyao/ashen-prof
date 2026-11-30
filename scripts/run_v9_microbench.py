"""Collect the Phase 1 AD102 curves; run from any directory on the GPU host."""

import argparse
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / 'microbench/v9_ad102_bench'
RESULTS = ROOT / 'results'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID', LC_ALL='C')
AXES = ('Compute pipes', 'Control flow', 'Memory topology', 'Synchronization and atomics',
        'Occupancy and tails', 'Cache state and unsupported canary')
ANCHORS = ('fp32_fma_ilp1', 'hmma_fp16_ilp4', 'ctrl_icache_unrolled', 'mem_read_256m',
           'mem_mshr_random_8', 'atomg_hotspot_1', 'wave_257',
           'state_l2_cold_32m', 'state_l2_warm_32m')
METRICS = ('sm__cycles_elapsed.avg', 'sm__inst_executed.avg.per_cycle_active',
           'lts__t_sector_hit_rate.pct', 'dram__bytes_read.sum', 'dram__bytes_write.sum')


def command(*args):
    return subprocess.run(args, env=ENV, text=True, check=True, stdout=subprocess.PIPE).stdout


def gpu(field):
    return command('nvidia-smi', '-i', '0', f'--query-gpu={field}',
                   '--format=csv,noheader,nounits').strip()


def parse_metrics(text):
    values = {}
    header = None
    for row in csv.reader(io.StringIO(text)):
        if 'Metric Name' in row:
            header = row
        elif header and len(row) == len(header):
            record = dict(zip(header, row))
            key = record['Metric Name']
            if key in METRICS:
                if key in values:
                    raise ValueError(f'duplicate NCU observation: {key}')
                value = float(record['Metric Value'].replace(',', ''))
                if not math.isfinite(value):
                    raise ValueError(f'invalid NCU metric: {key}')
                values[key] = {'value': value, 'unit': record['Metric Unit']}
    if values.keys() != set(METRICS):
        raise ValueError(f'missing NCU metrics: {set(METRICS) - values.keys()}\n{text[-1500:]}')
    return values


def calibrate(ncu, name):
    text = command(ncu, '--profile-from-start', 'off', '--kernel-name-base', 'function',
                   '--kernel-name', 'regex:^bench', '--launch-skip', '1', '--launch-count', '1',
                   '--replay-mode', 'application', '--cache-control', 'none', '--clock-control', 'none',
                   '--csv', '--page', 'details', '--print-details', 'all', '--print-units', 'base', '--metrics', ','.join(METRICS),
                   BINARY, '--case', name, '--ncu-single')
    return parse_metrics(text)


def collect(opts):
    catalog = json.loads(command(BINARY, '--list'))
    data = {'schema_version': 9, 'gpu': gpu('name,uuid,driver_version'),
            'utc': datetime.now(timezone.utc).isoformat(), 'axes': {}, 'ncu': {},
            'cycles_definition': 'Mean CTA thread-0 clock64 span through final CTA barrier; not grid elapsed cycles.',
            'std_definition': 'Sample SD across measured launches, excluding warmups.',
            'clock_definition': 'GPU 0 SM MHz sampled immediately before and after each axis; not an in-kernel average.'}
    start = time.monotonic()
    for number, title in enumerate(AXES, 1):
        print(f'Axis {number}: {title}', file=sys.stderr, flush=True)
        before = int(gpu('clocks.sm'))
        lines = command(BINARY, '--axis', str(number), '--warmup', str(opts.warmup),
                        '--repeats', str(opts.repeats)).splitlines()
        after = int(gpu('clocks.sm'))
        rows = [json.loads(line) for line in lines]
        expected = [item['case'] for item in catalog if item['axis'] == number]
        if not rows or [row['case'] for row in rows] != expected:
            raise RuntimeError(f'incomplete registry for axis {number}')
        for row in rows:
            meta = row['metadata']
            row['items_per_second'] = row['work_items'] * 1000 / row['ms_mean']
            row['cta_cycles_per_outer_iteration'] = row['cycles_mean'] / meta['iters']
            if meta['work_unit'] == 'bytes':
                row['logical_GB_per_s'] = row['items_per_second'] / 1e9
        data['axes'][str(number)] = dict(title=title, sm_mhz_before=before, sm_mhz_after=after, cases=rows)
    data['suite_seconds_excluding_ncu'] = time.monotonic() - start
    if opts.with_ncu:
        ncu = shutil.which('ncu') or '/usr/local/cuda/bin/ncu'
        for name in ANCHORS:
            print(f'NCU: {name}', file=sys.stderr, flush=True)
            data['ncu'][name] = calibrate(ncu, name)
    return data


def report(data):
    lines = ['# Phase 1: AD102 microbenchmark calibration', '', data['gpu'], data['utc'], '',
             f"Suite wall time (excluding NCU): {data['suite_seconds_excluding_ncu']:.2f} s.",
             '', data['cycles_definition'], data['std_definition'], data['clock_definition'], '',
             'Rates count logical work, not physical DRAM bytes. A float stride touches '
             'min(32, 4 * stride) aligned 32-byte sectors per full warp. Cache and TLB '
             'labels specify access patterns, not measured residency or physical page size. '
             'The canary is expected to be unsupported; this suite does not run the classifier.']
    for number, axis in data['axes'].items():
        lines.extend(['', f"## Axis {number}: {axis['title']}", '',
                      f"SM MHz before/after: {axis['sm_mhz_before']} / {axis['sm_mhz_after']}", '',
                      '| Case | Grid x block | ms mean +/- SD | CTA cycles mean +/- SD | Logical work/s |',
                      '|---|---:|---:|---:|---:|'])
        for row in axis['cases']:
            lines.append(f"| `{row['case']}` | {row['grid']} x {row['block']} | "
                         f"{row['ms_mean']:.5g} +/- {row['ms_std']:.3g} | "
                         f"{row['cycles_mean']:.6g} +/- {row['cycles_std']:.3g} | "
                         f"{row['items_per_second']:.4g} {row['metadata']['work_unit']}/s |")
    lines.extend(['', '## NCU anchors', ''])
    if data['ncu']:
        lines += ['| Case | ' + ' | '.join(METRICS) + ' |', '|---|' + '---:|' * len(METRICS)]
        for case, metrics in data['ncu'].items():
            lines.append(f'| `{case}` | ' + ' | '.join(str(metrics[key]['value']) for key in METRICS) + ' |')
    else:
        lines.append('Not collected (enable with `--with-ncu`).')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-ncu', action='store_true')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=5)
    opts = parser.parse_args()
    if opts.warmup < 1 or opts.repeats < 2:
        parser.error('collection requires at least one warmup and two repeats')
    data = collect(opts)
    directory = RESULTS / 'v9_0'
    directory.mkdir(parents=True, exist_ok=True)
    (RESULTS / 'hw_params_4090_v9.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    (directory / 'PHASE1_MICROBENCH_REPORT.md').write_text(report(data))


if __name__ == '__main__':
    main()
