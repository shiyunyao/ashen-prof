"""Parse one base-unit NCU launch per held-out case, checking the exact SASS symbol."""

import argparse
import csv
import json
import math
from pathlib import Path

from parse_sota_ncu import read_raw
from run_sota_blind_eval import CACHE, ROOT


SPEC = ROOT / 'workloads/sota_v8_heldout_manifest.json'
TRUTH = ROOT / 'results/v8_0/heldout_ground_truth_ncu.csv'
METRICS = ('gpc__cycles_elapsed.max', 'gpu__time_duration.sum', 'sm__inst_executed_pipe_tensor.sum',
           'sm__inst_executed.sum', 'dram__bytes.sum', 'lts__t_bytes.sum', 'lts__t_sector_hit_rate.pct',
           *(f'smsp__warp_issue_stalled_{reason}_per_warp_active.pct' for reason in
             ('long_scoreboard', 'math_pipe_throttle', 'barrier')))


def parse_cases(raw_dir):
    records = []
    for library, variants in json.loads(SPEC.read_text()).items():
        symbols = {line.split()[-1] for line in (CACHE / f'{library}.sass').read_text().splitlines()
                   if line.lstrip().startswith('Function :')}
        for shape, spec in variants.items():
            case = f'{library}_{shape}'
            units, row = read_raw(raw_dir / f'{case}.csv')
            kernel = row['Kernel Name']
            if {name for name in symbols if spec['kernel_key'] in name} != {kernel}:
                raise ValueError(f'{case}: unexpected measured kernel: {kernel}')
            record = dict(case=case, library=library, shape=shape, kernel_name=kernel, device=row['Device'])
            for metric in METRICS:
                text = row.get(metric, '').replace(',', '').strip()
                try:
                    value = int(text) if text.isdigit() else float(text)
                    if not math.isfinite(value) or value < 0 or (metric.endswith('.pct') and value > 105.0):
                        raise ValueError
                    if metric in METRICS[:4] and value == 0:
                        raise ValueError
                except ValueError:
                    raise ValueError(f'{case}: invalid or missing {metric}: {text!r}') from None
                record[metric] = value
                record[f'{metric}__unit'] = units[metric]
            records.append(record)
    return records


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_dir', type=Path, nargs='?')
    parser.add_argument('--metrics', action='store_true')
    parser.add_argument('--output', type=Path, default=TRUTH)
    args = parser.parse_args()
    if args.metrics:
        print(','.join(METRICS))
    elif args.raw_dir is None:
        parser.error('raw_dir is required when parsing')
    else:
        write_rows(args.output, parse_cases(args.raw_dir))
