#!/usr/bin/env python3
"""Collect one base summary per DSE family, predict offline, and NCU fixed GPU variants."""

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_profiler.stage1_summary import run_stage1
from fast_profiler.vprof_v9 import load_hw_v9, predict_kernel

BENCH = ROOT/'microbench/v9_ad102_bench'
OUT = ROOT/'results/v9_0'
METRICS = ('sm__cycles_elapsed.avg', 'dram__bytes_read.sum', 'dram__bytes_write.sum',
           'lts__t_sector_hit_rate.pct')
FAMILIES = {
    'carveout': ('mem_carveout_0', [
        ('0%', {}, 'mem_carveout_0'),
        ('50%', {'carveout_shared_bytes': 64*1024}, 'mem_carveout_50'),
        ('100%', {'carveout_shared_bytes': 102400}, 'mem_carveout_100')]),
    'occupancy': ('occ_8cta', [
        (f'{count} CTAs/SM', {'dynamic_shared_bytes': shared*1024}, f'occ_{count}cta')
        for count, shared in ((8, 11), (4, 22), (2, 44), (1, 64))]),
    'partial_wave': ('wave_256', [
        (f'grid {grid}', {'grid_ctas': grid}, f'wave_{grid}') for grid in (255, 256, 257)]),
    'l2_state': ('state_l2_warm_32m', [
        (state, {'l2_state': state}, f'state_l2_{state}_32m') for state in ('warm', 'cold')]),
}


def ncu_case(case, env):
    executable = os.environ.get('NCU', '/usr/local/cuda/bin/ncu')
    proc = subprocess.run([executable, '--profile-from-start', 'off', '--kernel-name-base', 'function',
                           '--kernel-name', 'regex:^bench', '--launch-skip', '0', '--launch-count', '1',
                           '--replay-mode', 'application', '--cache-control', 'none', '--clock-control', 'none',
                           '--csv', '--page', 'details', '--print-units', 'base', '--metrics', ','.join(METRICS),
                           str(BENCH), '--case', case, '--ncu-single'], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    values = {}
    header = None
    for row in csv.reader(io.StringIO(proc.stdout)):
        if 'Metric Name' in row:
            header = row
        elif header and len(row) == len(header):
            record = dict(zip(header, row))
            if record.get('Metric Name') in METRICS:
                values[record['Metric Name']] = float(record['Metric Value'].replace(',', ''))
    if set(values) != set(METRICS):
        raise RuntimeError(f'{case}: incomplete NCU metrics {values.keys()}')
    return dict(cycles=values[METRICS[0]], dram_read_bytes=values[METRICS[1]],
                dram_write_bytes=values[METRICS[2]], l2_hit_rate_pct=values[METRICS[3]])


def main():
    hw = load_hw_v9()
    env = dict(os.environ, PATH='/usr/local/cuda/bin:'+os.environ.get('PATH', ''),
               CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               NVDISASM='/usr/local/cuda/bin/nvdisasm', NOBANNER='1')
    output = {'schema_version': 9, 'families': {}, 'measurement_scope':
              'NCU cycles and physical DRAM/L2 metrics on GPU 0; Stage 1 is run once per family base.'}
    for family, (base, variants) in FAMILIES.items():
        with tempfile.TemporaryDirectory(prefix=f'v9-{family}-') as directory:
            path = Path(directory)/'summary.json'
            doc = run_stage1([str(BENCH), '--case', base, '--warmup', '0', '--repeats', '1',
                              '--l2-flush', '0', '--ncu-single'], path, env=env)
        if len(doc.get('kernels', [])) != 1:
            raise RuntimeError(f'{family}: expected one base summary')
        summary = doc['kernels'][0]
        rows = []
        for label, knobs, measured_case in variants:
            prediction = predict_kernel(summary, hw, dse_overrides=knobs)
            measurement = ncu_case(measured_case, env)
            rows.append(dict(label=label, knobs=knobs, predictor=prediction,
                             measured_case=measured_case, measured_ncu=measurement))
        output['families'][family] = dict(base=base, rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'counterfactual_dse.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    lines = ['# Phase 3 Counterfactual DSE', '', output['measurement_scope'], '']
    for family, data in output['families'].items():
        lines += [f'## {family.replace("_", " ").title()}', '', f"Base Stage 1 summary: `{data['base']}`.", '',
                  '| Variant | Predicted cycles | Predicted DRAM bytes | NCU cycles | NCU DRAM bytes | L2 hit |',
                  '|---|---:|---:|---:|---:|---:|']
        for row in data['rows']:
            pred, measured = row['predictor'], row['measured_ncu']
            lines.append(f"| {row['label']} | {pred['predicted_cycles']:.1f} | {pred['pred_dram_bytes']:.0f} | "
                         f"{measured['cycles']:.1f} | {measured['dram_read_bytes']+measured['dram_write_bytes']:.0f} | "
                         f"{measured['l2_hit_rate_pct']:.2f}% |")
        lines.append('')
    (OUT/'PHASE3_COUNTERFACTUAL_DSE.md').write_text('\n'.join(lines))
    print(f'Wrote {OUT / "counterfactual_dse.json"}')


if __name__ == '__main__':
    main()
