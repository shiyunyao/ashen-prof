"""Predict with frozen v7 and v8 before opening the three held-out measurements."""

import argparse
import csv
import json
import subprocess
from types import ModuleType

from parse_v8_heldout_ncu import CACHE, ROOT, SPEC, TRUTH, write_rows
from run_sota_blind_eval import HW, MODEL, digest, verify_pin
from run_v8_sota_eval import metrics, vprof


OUTPUT = TRUTH.with_name('heldout_v8_vs_v7.csv')
V8_SHA256 = '91553d2142b50dbf27157403df11765b806088bae3aa129904e8ce12f3eba094'


def predict():
    verify_pin(HW)
    if digest(MODEL) != V8_SHA256:
        raise ValueError('v8 model differs from the Phase 3 freeze')
    revision = '967d3ca:fast_profiler/vprof.py'
    v7 = ModuleType('vprof_v7')
    source = subprocess.check_output(['git', 'show', revision], cwd=ROOT)
    exec(compile(source, revision, 'exec'), v7.__dict__)
    hardware = json.loads(HW.read_text())
    cases = {}
    for library, variants in json.loads(SPEC.read_text()).items():
        sass = (CACHE / f'{library}.sass').read_text()
        for version, profiler in [('v7', v7), ('v8', vprof)]:
            sections = profiler.parse_sass(sass)
            resources = profiler.parse_resources(None, CACHE / f'{library}.res')
            for shape, spec in variants.items():
                section = profiler.select_section(sections, spec['kernel_key'])
                resource = resources[section['name']].copy()
                resource['shared_bytes'] += spec['dynamic_shared_bytes']
                row = profiler.model(library, shape, hardware, spec, section, resource)
                cases.setdefault(f'{library}_{shape}', {})[version] = dict(
                    vprof_cycles=row['predicted_cycles'], vprof_warp_inst=sum(row['dynamic_instruction_counts'].values()),
                    dram_traffic_bytes=row['dram_traffic_bytes'], l2_estimated_hit_rate=row['l2_estimated_hit_rate'])
    return cases


def compare(cases, truth):
    measured = {row['case']: row for row in truth}
    if cases.keys() != measured.keys() or len(measured) != len(truth) or len(truth) != 3:
        raise ValueError('expected exactly one measurement per held-out case')
    rows = []
    for case, versions in cases.items():
        row = measured[case]
        reference = dict(ncu_cycles=float(row['gpc__cycles_elapsed.max']),
                         ncu_warp_inst=float(row['sm__inst_executed.sum']),
                         ncu_dram_bytes=float(row['dram__bytes.sum']),
                         ncu_l2_hit_pct=float(row['lts__t_sector_hit_rate.pct']))
        result = dict(case=case, **reference)
        for version, pred in versions.items():
            effects = metrics(pred, reference)
            effects['cancelled_kcycles'] = effects.pop('cancelled_cycles') / 1000
            result.update({f'{version}_{key}': value for key, value in effects.items()})
        rows.append(result)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='print both predictions per case; never read NCU')
    args = parser.parse_args()
    cases = predict()
    if args.dry_run:
        print(json.dumps(cases, indent=2, allow_nan=False))
    else:
        with TRUTH.open(newline='') as handle:
            comparison = compare(cases, list(csv.DictReader(handle)))
        write_rows(OUTPUT, comparison)
