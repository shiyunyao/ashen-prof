"""Evaluate the original six CFG cases; frozen predictions are read-only inputs."""

import csv
import json

from run_v8_sota_eval import (BLIND, DEEP, FIELDS, HW, OUT as V80, ROOT, TRUTH,
                              metrics, profiles, read_cases, verify_pin, vprof)


OUT = ROOT / 'results/v8_1'


def main():
    verify_pin(HW)
    hardware = json.loads(HW.read_text())
    predictions = {}
    for library, shape, spec, section, resource in profiles():
        row = vprof.model(library, shape, hardware, spec, section, resource)
        mix = row['dynamic_instruction_counts']
        case = f'{library}_{shape}'
        predictions[case] = dict(case=case, vprof_cycles=row['predicted_cycles'],
            vprof_warp_inst=sum(mix.values()), vprof_tensor_inst=mix['tensor'], ldgsts=mix['ldgsts'],
            concurrent_working_set_bytes=spec['concurrent_working_set_bytes'], pipeline_stages=spec['pipeline_stages'],
            **{key: row[key] for key in (*FIELDS, 'bar_per_cta_warp', 'has_strong_wait_loop',
               'issue_floor_cycles', 'lsu_instruction_cycles', 'scalar_math_cycles', 'independent_cycles')})

    verify_pin(TRUTH)
    truth, deep, v7, v8 = map(read_cases, (TRUTH, DEEP, BLIND, V80 / 'sota_v8_results.csv'))
    if predictions.keys() != truth.keys():
        raise ValueError('manifest and original six reference cases disagree')
    comparison = []
    for case, pred in predictions.items():
        reference = dict(ncu_cycles=int(float(truth[case]['gpc__cycles_elapsed.max'])),
                         ncu_warp_inst=int(float(truth[case]['sm__inst_executed.sum'])),
                         ncu_dram_bytes=int(deep[case]['dram__bytes.sum']),
                         ncu_l2_hit_pct=float(deep[case]['lts__t_sector_hit_rate.pct']))
        record = dict(case=case, **reference)
        for version, prediction in [('v7_0', v7[case]), ('v8_0', v8[case]), ('v8_1', pred)]:
            values = metrics(prediction, reference)
            if version == 'v8_1':
                pred.update(reference, **values)
            values['dram_error_mb'] = values.pop('dram_error_bytes') / 1e6
            record.update({f'{version}_{key}': value for key, value in values.items()})
        comparison.append(record)
        print(f"{case:19} cycle error {record['v7_0_cycle_error_pct']:+.2f}% -> "
              f"{record['v8_0_cycle_error_pct']:+.2f}% -> {record['v8_1_cycle_error_pct']:+.2f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [('sota_v8_1_results.csv', list(predictions.values())),
                       ('v8_1_vs_v8_0_comparison.csv', comparison)]:
        with (OUT / name).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
