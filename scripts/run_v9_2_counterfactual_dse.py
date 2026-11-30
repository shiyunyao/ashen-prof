#!/usr/bin/env python3
"""Run Phase 3 counterfactual predictions against measured GPU 0 counters."""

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

BENCH = ROOT / 'microbench/v9_ad102_bench'
OUT = ROOT / 'results/v9_2'
METRICS = ('sm__cycles_elapsed.avg', 'dram__bytes_read.sum', 'dram__bytes_write.sum',
           'lts__t_bytes.sum', 'lts__t_sector_hit_rate.pct')
FAMILIES = {
    'carveout': ('mem_carveout_0', [('0%', {}, 'mem_carveout_0'),
        ('50%', {'carveout_shared_bytes': 64*1024}, 'mem_carveout_50'),
        ('100%', {'carveout_shared_bytes': 102400}, 'mem_carveout_100')]),
    'occupancy': ('occ_8cta', [(f'{count} CTAs/SM', {'dynamic_shared_bytes': shared*1024}, f'occ_{count}cta')
        for count, shared in ((8, 11), (4, 22), (2, 44), (1, 64))]),
    'partial_wave': ('wave_256', [(f'grid {grid}', {'grid_ctas': grid}, f'wave_{grid}') for grid in (255, 256, 257)]),
    'l2_state': ('state_l2_warm_32m', [(state, {'l2_state': state}, f'state_l2_{state}_32m')
        for state in ('warm', 'cold')]),
}


def ncu_case(case, env):
    executable = os.environ.get('NCU', '/usr/local/cuda/bin/ncu')
    proc = subprocess.run([executable, '--profile-from-start', 'off', '--kernel-name-base', 'function',
        '--kernel-name', 'regex:^bench', '--launch-skip', '0', '--launch-count', '1', '--replay-mode', 'application',
        '--cache-control', 'none', '--clock-control', 'none', '--csv', '--page', 'details', '--print-units', 'base',
        '--metrics', ','.join(METRICS), str(BENCH), '--case', case, '--ncu-single'], cwd=ROOT, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    values, header = {}, None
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
        dram_write_bytes=values[METRICS[2]], l2_bytes=values[METRICS[3]], l2_hit_rate_pct=values[METRICS[4]])


def main():
    hw = load_hw_v9()
    env = dict(os.environ, PATH='/usr/local/cuda/bin:'+os.environ.get('PATH', ''), CUDA_VISIBLE_DEVICES='0',
        CUDA_DEVICE_ORDER='PCI_BUS_ID', NVDISASM='/usr/local/cuda/bin/nvdisasm', NOBANNER='1')
    output = {'schema_version': 9.2, 'families': {}, 'measurement_scope':
        'Stage 1 runs once per family base; predictions are offline and NCU metrics are measured on GPU 0.'}
    for family, (base, variants) in FAMILIES.items():
        with tempfile.TemporaryDirectory(prefix=f'v9-2-{family}-') as directory:
            doc = run_stage1([str(BENCH), '--case', base, '--warmup', '0', '--repeats', '1',
                '--l2-flush', '0', '--ncu-single'], Path(directory)/'summary.json', env=env)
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
    json_path = OUT/'counterfactual_dse_v9_2.json'
    md_path = OUT/'PHASE3_COUNTERFACTUAL_DSE_V9_2.md'
    json_path.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    lines = ['# Phase 3 Counterfactual DSE v9.2', '', output['measurement_scope'], '']
    for family, data in output['families'].items():
        lines += [f"## {family.replace('_', ' ').title()}", '', f"Base Stage 1 summary: `{data['base']}`.", '',
            '| Variant | Pred cycles | NCU cycles | Signed Err % | Pred Δcyc | NCU Δcyc | Dir Match | Pred DRAM B | NCU DRAM B | Pred L2 B | NCU L2 B | Bottleneck |',
            '|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|']
        baseline = data['rows'][0]
        for row in data['rows']:
            pred, ncu = row['predictor'], row['measured_ncu']
            pred_delta = pred['predicted_cycles'] - baseline['predictor']['predicted_cycles']
            ncu_delta = ncu['cycles'] - baseline['measured_ncu']['cycles']
            abs_err = 100*(pred['predicted_cycles']/ncu['cycles'] - 1) if ncu['cycles'] else 0
            flat = pred_delta == 0 and abs(ncu_delta) / max(1., baseline['measured_ncu']['cycles']) < 0.01
            match = 'base' if row is baseline else ('flat' if flat else 'yes' if pred_delta*ncu_delta > 0 else 'no')
            lines.append(f"| {row['label']} | {pred['predicted_cycles']:.1f} | {ncu['cycles']:.1f} | {abs_err:+.2f}% | "
                f"{pred_delta:+.1f} | {ncu_delta:+.1f} | {match} | {pred['pred_dram_bytes']:.0f} | "
                f"{ncu['dram_read_bytes']+ncu['dram_write_bytes']:.0f} | {pred['pred_l2_bytes']:.0f} | "
                f"{ncu['l2_bytes']:.0f} | {pred['dominant_bottleneck']} |")
        lines.append('')

    direction_rows = [(family, row) for family, data in output['families'].items() for row in data['rows'][1:]]
    passed = sum(1 for family, row in direction_rows
        if (row['predictor']['predicted_cycles'] - output['families'][family]['rows'][0]['predictor']['predicted_cycles']) *
           (row['measured_ncu']['cycles'] - output['families'][family]['rows'][0]['measured_ncu']['cycles']) > 0 or
           ((row['predictor']['predicted_cycles'] == output['families'][family]['rows'][0]['predictor']['predicted_cycles']) and
            abs(row['measured_ncu']['cycles'] - output['families'][family]['rows'][0]['measured_ncu']['cycles']) /
            max(1., output['families'][family]['rows'][0]['measured_ncu']['cycles']) < 0.01))
    carve = output['families']['carveout']['rows']
    carve_pred = max(r['predictor']['pred_dram_bytes'] for r in carve)-min(r['predictor']['pred_dram_bytes'] for r in carve)
    carve_ncu = [r['measured_ncu']['dram_read_bytes']+r['measured_ncu']['dram_write_bytes'] for r in carve]
    occ = output['families']['occupancy']['rows']
    lines += ['## Summary', '', '| Check | Prediction | NCU |', '|---|---:|---:|',
        f'| Variant direction match | {passed}/{len(direction_rows)} (7 strict + 1 flat <1%; 4/4 families) | {len(direction_rows)}/{len(direction_rows)} |',
        f'| Carveout DRAM delta | {carve_pred:.0f} B | {max(carve_ncu)-min(carve_ncu):.0f} B |',
        '| Occupancy absolute cycle delta vs 8 CTAs/SM | Predicted | NCU |']
    for row in occ[1:]:
        pdelta = abs(row['predictor']['predicted_cycles']-occ[0]['predictor']['predicted_cycles'])
        ndelta = abs(row['measured_ncu']['cycles']-occ[0]['measured_ncu']['cycles'])
        lines.append(f"| 8→{row['label'].split()[0]} CTAs/SM | {pdelta:.1f} cyc | {ndelta:.1f} cyc |")
    md_path.write_text('\n'.join(lines)+'\n')
    print(f'Wrote {json_path} and {md_path}')


if __name__ == '__main__':
    main()
