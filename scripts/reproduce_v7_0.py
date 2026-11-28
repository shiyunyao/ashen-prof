#!/usr/bin/env python3
"""CPU-only reproduction of the eight VAAI predictions from frozen physical inputs."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fast_profiler'))
import vprof


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    results = ROOT / 'results/v7_0'
    cache = ROOT / 'fast_profiler/cache_v7'
    hardware_path = ROOT / 'results/hw_params_4090_v7.json'
    spec_path = ROOT / 'workloads/vaai_manifest.json'
    truth_path = results / 'vaai_ground_truth_ncu.csv'
    sass = cache / 'vaai_workloads.sass'
    res = cache / 'vaai_workloads.res'
    if not res.is_file():
        raise SystemExit(f'missing offline resource cache: {res}')
    sections = vprof.parse_sass(sass.read_text())
    resources = vprof.parse_resources(ROOT / 'workloads/vaai_workloads', res)
    hardware = json.loads(hardware_path.read_text())
    specs = json.loads(spec_path.read_text())
    with truth_path.open(newline='') as handle:
        records = list(csv.DictReader(handle))
    truth = {(row['workload'], row['variant']): row for row in records}
    expected = {(name, variant) for name in specs for variant in ('naive', 'optimized')}
    if (len(specs) != 4 or len(records) != 8 or truth.keys() != expected or
            any(set(pair) != {'naive', 'optimized'} for pair in specs.values())):
        raise SystemExit('expected four complete, distinct optimized/naive pairs')

    rows = []
    orderings = {}
    print(f'{"Kernel":26} {"NCU cycles":>12} {"VProf cycles":>14} {"Error":>8}   {"Regime":16} {"Tax ratio":>9}')
    for workload, variants in specs.items():
        estimates = {}
        for variant, spec in variants.items():
            key = spec['kernel_key']
            prediction = vprof.model(workload, variant, hardware, spec, sections[key], resources[key])
            record = truth[workload, variant]
            if record['kernel_key'] != key:
                raise SystemExit(f'NCU kernel mismatch: {key}')
            ncu = float(record['gpc__cycles_elapsed.max'])
            cycles = prediction['predicted_cycles']
            error = 100 * (cycles / ncu - 1)
            row = dict(workload=workload, variant=variant, ncu_cycles=ncu, vprof_cycles=cycles,
                       relative_error_pct=error, estimated_warp_instructions=sum(prediction['dynamic_instruction_counts'].values()),
                       ncu_warp_instructions=float(record['sm__inst_executed.sum']))
            for field in ('regime', 'versatility_tax_ratio', 'l2_estimated_hit_rate', 'tensor_cycles',
                          'simt_compute_cycles', 'l2_throughput_cycles', 'dram_throughput_cycles', 'lsu_sector_cycles',
                          'l2_traffic_bytes', 'dram_traffic_bytes', 'exposed_latency_cycles', 'skew_tail_cycles'):
                row[field] = prediction[field]
            rows.append(row)
            estimates[variant] = cycles
            print(f'{key:26} {ncu:12,.0f} {cycles:14,.3f} {error:+7.2f}%   '
                  f'{row["regime"]:16} {row["versatility_tax_ratio"]:9.4f}')
        orderings[workload] = estimates['optimized'] < estimates['naive']

    output = results / 'vaai_fast_model.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([str(ROOT / 'scripts/run_v7_dse.sh')], cwd=ROOT, check=True)
    dse_outputs = [results / name for name in (
        'dse_sensitivity.csv', 'dse_pareto.csv', 'versatility_tax.csv')]
    manifest = dict(schema='rtx4090_modeling.v7.0', mode='offline_reproduction', gpu_or_ncu_invoked=False,
                    command='./scripts/reproduce_v7_0.sh', vprof_sha256=sha256(Path(vprof.__file__)),
                    reproduction_script_sha256=sha256(Path(__file__)), hardware_sha256=sha256(hardware_path),
                    dse_engine_sha256=sha256(ROOT / 'fast_profiler/vaai_dse.py'),
                    dse_runner_sha256=sha256(ROOT / 'scripts/run_v7_dse.sh'),
                    inputs_sha256={path.name: sha256(path) for path in (
                        spec_path, truth_path, ROOT / 'workloads/qwen14b_manifest_seq4096.json')},
                    cache_sha256={path.name: sha256(path) for path in (
                        sass, res, ROOT / 'fast_profiler/cache_v6_1/qwen14b_decode_v5.sass',
                        ROOT / 'fast_profiler/cache_v6_1/qwen14b_decode_v5.res')},
                    outputs_sha256={path.name: sha256(path) for path in (output, *dse_outputs)},
                    ordering_pass=orderings)
    (results / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Ordering gate: {sum(orderings.values())}/4 optimized < naive')
    return 0 if all(orderings.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
