"""Predict with frozen v8.1, then join held-out measurements and frozen baselines."""

import csv
import json

from parse_v8_heldout_ncu import CACHE, SPEC, TRUTH, write_rows
from run_v8_heldout_eval import OUTPUT as BASELINE, compare
from run_sota_blind_eval import HW, MODEL, digest, verify_pin
from run_v8_1_sota_eval import OUT, vprof


def predict():
    if digest(MODEL) != '99c727cef789539e176145072fff8f745bd9d6d8c7a11bfbdc4397a03df5e82c':
        raise ValueError('model differs from the v8.1 freeze')
    verify_pin(HW)
    hardware = json.loads(HW.read_text())
    predictions = {}
    for library, variants in json.loads(SPEC.read_text()).items():
        sections = vprof.parse_sass((CACHE / f'{library}.sass').read_text())
        resources = vprof.parse_resources(None, CACHE / f'{library}.res')
        for shape, spec in variants.items():
            section = vprof.select_section(sections, spec['kernel_key'])
            resource = resources[section['name']].copy()
            resource['shared_bytes'] += spec['dynamic_shared_bytes']
            row = vprof.model(library, shape, hardware, spec, section, resource)
            predictions[f'{library}_{shape}'] = {'v8_1': dict(
                vprof_cycles=row['predicted_cycles'], vprof_warp_inst=sum(row['dynamic_instruction_counts'].values()),
                dram_traffic_bytes=row['dram_traffic_bytes'], l2_estimated_hit_rate=row['l2_estimated_hit_rate'])}
    return predictions


def main():
    predictions = predict()
    with TRUTH.open(newline='') as handle:
        rows = compare(predictions, list(csv.DictReader(handle)))
    with BASELINE.open(newline='') as handle:
        baseline = list(csv.DictReader(handle))
    by_case = {row['case']: row for row in baseline}
    if len(baseline) != len(rows) or by_case.keys() != predictions.keys():
        raise ValueError('held-out baseline cases disagree with manifest')
    for row in rows:
        old = by_case[row['case']]
        for key, value in old.items():
            if key.startswith('ncu_') and float(value) != row[key]:
                raise ValueError(f"{row['case']}: baseline reference differs for {key}")
            if key.startswith(('v7_', 'v8_')):
                version, metric = key.split('_', 1)
                row[f'{version}_0_{metric}'] = float(value)
        for version in ('v7_0', 'v8_0', 'v8_1'):
            row[f'{version}_dram_error_mb'] = row.pop(f'{version}_dram_error_bytes') / 1e6
    write_rows(OUT / 'heldout_v8_1_comparison.csv', rows)


if __name__ == '__main__':
    main()
