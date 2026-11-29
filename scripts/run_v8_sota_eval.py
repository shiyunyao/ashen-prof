"""Offline v8 predictions; compare to the frozen blind cycles and deep traffic counters."""

import csv
import json
import math
import sys

from analyze_sota_error_attribution import read_cases
from parse_sota_deep_profile import OUTPUT as DEEP
from run_sota_blind_eval import CACHE, CSV as BLIND, FIELDS, HW, MODEL, ROOT, TRUTH, verify_pin

sys.path.insert(0, str(MODEL.parent))
import vprof


SPEC = ROOT / 'workloads/sota_v8_manifest.json'
OUT = ROOT / 'results/v8_0'


def profiles():
    for library, variants in json.loads(SPEC.read_text()).items():
        sections = vprof.parse_sass((CACHE / f'{library}.sass').read_text())
        resources = vprof.parse_resources(None, CACHE / f'{library}.res')
        for shape, spec in variants.items():
            section = vprof.select_section(sections, spec['kernel_key'])
            resource = resources[section['name']].copy()
            resource['shared_bytes'] += spec['dynamic_shared_bytes']
            yield library, shape, spec, section, resource


def metrics(pred, reference):
    cycles, warps = float(pred['vprof_cycles']), float(pred['vprof_warp_inst'])
    ref_cycles, ref_warps = reference['ncu_cycles'], reference['ncu_warp_inst']
    cpi, ref_cpi = cycles / warps, ref_cycles / ref_warps
    work = (warps - ref_warps) * (cpi + ref_cpi) / 2
    service = (cpi - ref_cpi) * (warps + ref_warps) / 2
    assert math.isclose(work + service, cycles - ref_cycles, abs_tol=1e-7)
    return dict(warp_inst_error_pct=100 * (warps - ref_warps) / ref_warps,
                dram_error_bytes=float(pred['dram_traffic_bytes']) - reference['ncu_dram_bytes'],
                l2_hit_pct=100 * float(pred['l2_estimated_hit_rate']),
                cycle_error_pct=100 * (cycles - ref_cycles) / ref_cycles,
                work_effect_cycles=work, service_effect_cycles=service,
                cancelled_cycles=min(abs(work), abs(service)) if work * service < 0 else 0.0)


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    verify_pin(HW)
    hardware = json.loads(HW.read_text())
    predictions = {}
    for library, shape, spec, section, resource in profiles():
        row = vprof.model(library, shape, hardware, spec, section, resource)
        mix = row['dynamic_instruction_counts']
        predictions[f'{library}_{shape}'] = dict(case=f'{library}_{shape}',
            vprof_cycles=row['predicted_cycles'], vprof_warp_inst=sum(mix.values()),
            vprof_tensor_inst=mix['tensor'], concurrent_working_set_bytes=spec['concurrent_working_set_bytes'],
            pipeline_stages=spec['pipeline_stages'], ldgsts=row['ad102_pipe_instruction_counts'].get('ldgsts', 0),
            **{key: row[key] for key in (*FIELDS, 'bar_per_cta_warp', 'has_strong_wait_loop')})

    verify_pin(TRUTH)
    truth, deep, frozen = map(read_cases, (TRUTH, DEEP, BLIND))
    if predictions.keys() != truth.keys():
        raise ValueError('manifest and frozen cases disagree')
    comparison = []
    for case, pred in predictions.items():
        record = dict(case=case, ncu_cycles=int(float(truth[case]['gpc__cycles_elapsed.max'])),
                      ncu_warp_inst=int(float(truth[case]['sm__inst_executed.sum'])),
                      ncu_dram_bytes=int(deep[case]['dram__bytes.sum']),
                      ncu_l2_hit_pct=float(deep[case]['lts__t_sector_hit_rate.pct']))
        before, after = (metrics(row, record) for row in (frozen[case], pred))
        pred.update(record, **after)
        for key in before:
            record[f'v7_{key}'], record[f'v8_{key}'] = before[key], after[key]
        comparison.append(record)
        print(f"{case:19} cycle error {before['cycle_error_pct']:+7.2f}% -> {after['cycle_error_pct']:+7.2f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv('sota_v8_results.csv', list(predictions.values()))
    write_csv('v8_vs_v7_comparison.csv', comparison)


if __name__ == '__main__':
    main()
