"""Run frozen VProf against offline caches, then unblind the six predictions."""

import csv
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'fast_profiler/vprof.py'
HW = ROOT / 'results/hw_params_4090_v7.json'
SPEC = ROOT / 'workloads/sota_blind_manifest.json'
CACHE = MODEL.parent / 'cache_sota_blind'
OUT = ROOT / 'results/sota_blind'
TRUTH = OUT / 'sota_ground_truth_ncu.csv'
CSV = OUT / 'sota_blind_results.csv'
FREEZE = '70194ee5ab483141b6f5bc8828043a026a5785c4'
PINS = {MODEL: '5c2f8ce48d98a5afcb303151a8ca9c564b0533cba1861ef7754b1eb401d6e104',
        HW: '5bc2a48237c5eb0e9f6fa8541fbfd85c6218745eb49260a228185193ea1ff030',
        TRUTH: '7d25be1b298050ec97233956fab388527cec77c9d886d57e4c18091c3356408c'}
FIELDS = ('regime', 'bottleneck', 'versatility_tax_ratio', 'compute_cycles', 'tensor_cycles',
          'simt_compute_cycles', 'throughput_cycles', 'l2_throughput_cycles', 'dram_throughput_cycles',
          'lsu_sector_cycles', 'raw_latency_cycles', 'exposed_latency_cycles', 'barrier_drain_cycles',
          'critical_path_cycles', 'wave_overhead_cycles', 'skew_tail_cycles', 'overlap_alpha',
          'l2_estimated_hit_rate', 'l2_traffic_bytes', 'dram_traffic_bytes', 'registers_per_thread',
          'shared_bytes', 'waves', 'ctas_per_sm')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pin(path):
    if digest(path) != PINS[path]:
        raise ValueError(f'{path}: frozen input checksum mismatch')


def predict(inputs):
    verify_pin(MODEL)
    verify_pin(HW)
    sys.path.insert(0, str(MODEL.parent))
    import vprof

    hardware = json.loads(HW.read_text())
    predictions = {}
    for library, variants in json.loads(SPEC.read_text()).items():
        sass, res = (CACHE / f'{library}.{ext}' for ext in ('sass', 'res'))
        if not res.is_file():
            raise FileNotFoundError(res)
        sections = vprof.parse_sass(sass.read_text())
        resources = vprof.parse_resources(None, res)
        inputs.extend((sass, res))
        for shape in variants:
            spec = vprof.load_spec(SPEC, library, shape)
            section = vprof.select_section(sections, spec['kernel_key'])
            resource = resources[section['name']].copy()
            resource['shared_bytes'] += spec.get('dynamic_shared_bytes', 0)
            row = vprof.model(library, shape, hardware, spec, section, resource)
            mix = row['dynamic_instruction_counts']
            predictions[f'{library}_{shape}'] = dict(vprof_cycles=row['predicted_cycles'],
                vprof_warp_inst=sum(mix.values()), vprof_tensor_inst=mix['tensor'],
                **{key: row[key] for key in FIELDS})
    return predictions


def main():
    inputs = [MODEL, HW, SPEC, Path(__file__).resolve(), Path(__file__).with_suffix('.sh').resolve(),
              ROOT / 'workloads/generate_sota_manifest.py', TRUTH]
    predictions = predict(inputs)
    verify_pin(TRUTH)
    with TRUTH.open(newline='') as handle:
        measured = list(csv.DictReader(handle))
    if len(measured) != 6 or {row['case'] for row in measured} != predictions.keys() or len(predictions) != 6:
        raise ValueError('expected a one-to-one comparison of six cases')
    rows = []
    for truth in measured:
        pred = predictions[truth['case']]
        cycles = int(float(truth['gpc__cycles_elapsed.max']))
        rows.append(dict(case=truth['case'], ncu_cycles=cycles,
                         signed_error_pct=100 * (pred['vprof_cycles'] - cycles) / cycles,
                         ncu_warp_inst=int(float(truth['sm__inst_executed.sum'])),
                         ncu_tensor_inst=int(float(truth['sm__inst_executed_pipe_tensor.sum'])), **pred))
    with CSV.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    provenance = dict(frozen_commit=FREEZE, algorithm='sha256',
                      inputs={str(path.relative_to(ROOT)): digest(path) for path in inputs},
                      outputs={str(CSV.relative_to(ROOT)): digest(CSV)})
    (OUT / 'manifest.json').write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n')
    print('Case                 NCU cycles  VProf cycles     Error  Predicted regime')
    for row in rows:
        print('{case:19} {ncu_cycles:10,d} {vprof_cycles:13,.0f} {signed_error_pct:+8.2f}%  {regime}'.format(**row))


if __name__ == '__main__':
    main()
