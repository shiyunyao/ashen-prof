"""Step 2: verify sealed inputs before collecting any blind NCU observations."""

import argparse
import csv
import io
import json
import math
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import ood_v9_protocol as protocol

PINS = {
    'fast_profiler/isa_sm89.py': '1e0c870a08e4765bd36ed539496ba808f2e5a3920b311702fbe355c42d86346f',
    'fast_profiler/stage1_summary.py': 'abe9efea92ae9c753823009c42032cc22d83c9ee18320aebbd4c4f1f44f5808b',
    'fast_profiler/_v9_calibration.py': '24ab791d519a17c86aa30fb6316d846964132b3e0601209f019be29cdbe261e7',
    'fast_profiler/_v9_schedule.py': '542fe87354da29a336fc1bbee609ee2461165dd3b017998a2bb02b2340863d24',
    'fast_profiler/vprof_v9.py': '9f2ee95d7c5492ed5f0d54b6b7f7fdcfd9bdfa4fe4efc60f7ecac346d6e2b51e',
    'nvbit_summary/build/nvbit_summary.so': '71fc1ddd4d69446cd0b3544ef74acd9e00893682e37a527386caf2b94fea8a65',
    'results/hw_params_4090_v9.json': '5c386e1f55dc983781a219e9e92f63a2f718be9a53797cdea65a54855a31eb65',
}
CYCLES = 'sm__cycles_elapsed.avg'
HZ = CYCLES + '.per_second'
INST = 'smsp__inst_executed.sum'
READ, WRITE = ('dram__bytes_' + direction + '.sum' for direction in ('read', 'write'))
HIT = 'lts__t_sector_hit_rate.pct'
SECTORS = [f'l1tex__t_sectors_pipe_lsu_mem_{space}_op_{operation}.sum'
           for space in ('global', 'local') for operation in ('ld', 'st')]
STALLS = {name: f'smsp__warp_issue_stalled_{name}_per_warp_active.pct' for name in (
    'long_scoreboard', 'math_pipe_throttle', 'barrier', 'short_scoreboard', 'lg_throttle',
    'mio_throttle', 'wait', 'drain', 'not_selected')}
METRICS = [CYCLES, HZ, INST, READ, WRITE, HIT, *SECTORS, *STALLS.values()]
MODELS = ('v9', 'v9_static', 'v8_1')


def verify_freeze(expected=None):
    protocol.verify(PINS)
    seal = protocol.digest(protocol.MANIFEST)
    if expected is not None and expected != seal:
        raise ValueError('manifest SHA-256 differs from archived freeze')
    manifest = json.loads(protocol.MANIFEST.read_text())
    if (manifest['schema'] != 1 or manifest['frozen_commit'] != 'b5a7d4b' or manifest['frozen_files'] != PINS
            or manifest['legacy_files'] != protocol.LEGACY or manifest['launch_policy'] != 'first_in_window'
            or manifest['workload_and_harness'].keys() != set(protocol.INPUTS)):
        raise ValueError('invalid manifest schema, pins or workload inventory')
    protocol.verify({**protocol.LEGACY, **manifest['workload_and_harness']})
    if protocol.digest(protocol.PREDICTIONS) != manifest['prediction_sha256']:
        raise ValueError('frozen prediction SHA-256 mismatch')
    rows = json.loads(protocol.PREDICTIONS.read_text())
    if rows.keys() != protocol.CASES.keys():
        raise ValueError('incomplete case inventory')
    for case, row in rows.items():
        if row['domain'] != protocol.CASES[case] or row['kernel_index'] != 0 or not (
            len(row['window_kernels']) == row['kernel_count'] >= 1 and row['window_kernels'][0] == row['kernel_name']):
            raise ValueError(f'{case}: invalid frozen identity')
        model = row['v9']
        if row['domain'] == 'refusal':
            if model['status'] != 'unsupported' or model['predicted_cycles'] is not None or not row['persistent_queue_loops']:
                raise ValueError('missing CFG-based refusal')
        elif model['status'] != 'ok' or not math.isfinite(model['predicted_cycles']) or model['predicted_cycles'] <= 0:
            raise ValueError(f'{case}: missing prediction')
    return seal, manifest, rows


def validated(text, case):
    records = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
    if len(records) != 1:
        raise ValueError(f'{case}: expected exactly one validation record')
    row = records[0]
    if (row['case'] != case or row['domain'] != protocol.CASES[case] or row['validated'] is not True
            or not re.fullmatch(r'(?:[0-9a-f]{16}|[0-9a-f]{64})', row['checksum_hex'])
            or not math.isfinite(row['kernel_ms']) or row['kernel_ms'] <= 0):
        raise ValueError(f'{case}: invalid numerical validation record: {row}')
    return row


def same_symbol(symbol, stage1):
    if symbol == stage1:
        return True
    def normalize(name):
        return ''.join(name.removeprefix('void ').split())
    target = normalize(stage1)
    for tool in ('c++filt', '/usr/local/cuda/bin/cu++filt'):
        try:
            demangled = subprocess.check_output([tool, symbol], text=True).strip()
        except OSError:
            continue
        if normalize(demangled) == target:
            return True
    return False


def parse_metrics(text, pred):
    header = None
    values, identities = {}, set()
    for fields in csv.reader(io.StringIO(text)):
        if 'Metric Name' in fields:
            header = fields
        elif header and len(fields) == len(header):
            row = dict(zip(header, fields))
            key = row['Metric Name']
            if key not in METRICS:
                continue
            identities.add(tuple(row[field] for field in ('ID', 'Kernel Name', 'Grid Size', 'Block Size')))
            value = float(row['Metric Value'].replace(',', ''))
            if key in values or not math.isfinite(value) or value < 0 or (key.endswith('.pct') and value > 105):
                raise ValueError(f'invalid/duplicate counter {key}: {value}')
            values[key] = value
    if values.keys() != set(METRICS) or len(identities) != 1:
        raise ValueError(f'expected one complete launch; missing {set(METRICS)-values.keys()}, identities={identities}')
    launch_id, symbol, grid, block = identities.pop()
    for dimensions, field in ((grid, 'grid_dim'), (block, 'block_dim')):
        if [int(part) for part in re.findall(r'\d+', dimensions)] != pred['launch'][field]:
            raise ValueError(f'{symbol}: unexpected {field}: {dimensions} vs {pred["launch"][field]}')
    if not same_symbol(symbol, pred['kernel_name']) or min(values[key] for key in (CYCLES, HZ, INST)) <= 0:
        raise ValueError(f'kernel mismatch or empty launch: {symbol} vs {pred["kernel_name"]}')
    return dict(ncu_id=launch_id, ncu_kernel=symbol, **values)


def collect(case, pred, env):
    target = protocol.command(case)
    before = float(protocol.gpu('clocks.sm'))
    output = subprocess.check_output(target, env=env, text=True)
    after = float(protocol.gpu('clocks.sm'))
    clean = validated(output, case)
    with tempfile.TemporaryDirectory() as temp:
        log = Path(temp) / 'details.csv'
        cmd = ['/usr/local/cuda/bin/ncu', '--config-file', 'off', '--devices', '0', '--profile-from-start', 'off',
               '--launch-skip', '0', '--launch-count', '1', '--cache-control', 'none', '--clock-control', 'none',
               '--replay-mode', 'application', '--csv', '--page', 'details', '--print-details', 'all', '--print-units', 'base',
               '--print-metric-name', 'name', '--print-kernel-base', 'mangled', '--rename-kernels', 'off',
               '--log-file', str(log), '--metrics', ','.join(METRICS), *target]
        result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
        text = log.read_text() if log.exists() else ''
        if result.returncode:
            raise RuntimeError(f'{case}: NCU exited {result.returncode}: {text[-2500:]}')
        metrics = parse_metrics(text, pred)
    return dict(**clean, live_sm_mhz_before=before, live_sm_mhz_after=after, kernel_count=pred['kernel_count'],
                kernel_index=pred['kernel_index'], **metrics)


def percent(prediction, reference):
    return 100*(prediction/reference-1) if reference else None


def compare(truth, pred):
    cycles = truth[CYCLES]
    ncu_ms = 1000*cycles/truth[HZ]
    row = dict(case=truth['case'], domain=truth['domain'], ncu_cycles=cycles, kernel_count=pred['kernel_count'],
               ncu_ms=ncu_ms, kernel_ms=truth['kernel_ms'], ncu_mhz=truth[HZ]/1e6,
               live_mhz=truth['live_sm_mhz_after'], clock_delta_pct=percent(truth[HZ]/1e6,truth['live_sm_mhz_after']),
               duration_delta_pct=percent(ncu_ms,truth['kernel_ms']) if pred['kernel_count'] == 1 else None)
    for model in MODELS:
        result = pred[model]
        estimated = result['predicted_cycles']
        error = percent(estimated,cycles) if estimated is not None else None
        row.update({f'{model}_status': result['status'], f'{model}_cycles': estimated, f'{model}_error_pct': error,
                    f'{model}_ape': abs(error) if error is not None else None,
                    f'{model}_factor': max(estimated/cycles,cycles/estimated) if estimated else None})
    row['v8_1_reason'] = pred['v8_1'].get('reason', '')
    model = pred['v9']
    for name, predicted, measured in [('warp_inst', model.get('pred_warp_insts'), truth[INST]),
            ('dram_bytes', model.get('pred_dram_bytes'), truth[READ]+truth[WRITE]),
            ('l1_sectors', model.get('pred_l1_sectors'), sum(truth[key] for key in SECTORS)),
            ('l2_hit_pct', 100*model['pred_l2_hit_rate'] if 'pred_l2_hit_rate' in model else None, truth[HIT])]:
        row[f'pred_{name}'], row[f'ncu_{name}'] = predicted, measured
        row[f'{name}_delta'] = predicted-measured if predicted is not None else None
        if name != 'l2_hit_pct':
            row[f'{name}_error_pct'] = percent(predicted, measured) if predicted is not None else None
    stall = max(STALLS, key=lambda name: truth[STALLS[name]])
    row.update(bottleneck=model.get('dominant_bottleneck'), top_stall=stall, stall_pct=truth[STALLS[stall]])
    return row


def summary(rows, model):
    errors = sorted(row[f'{model}_ape'] for row in rows if row[f'{model}_ape'] is not None)
    factors = [row[f'{model}_factor'] for row in rows if row[f'{model}_factor'] is not None]
    if not errors:
        return [f'0/{len(rows)}', *(['N/A']*8)]
    pos = 0.9*(len(errors)-1)
    p90 = errors[int(pos)] + (pos-int(pos))*(errors[math.ceil(pos)]-errors[int(pos)])
    return [f'{len(errors)}/{len(rows)}', statistics.median(errors), statistics.mean(errors), p90, max(errors),
            statistics.geometric_mean(factors), sum(err <= 15+1e-10 for err in errors),
            sum(err <= 25+1e-10 for err in errors), sum(factor > 2 for factor in factors)]


def fmt(value):
    if value is None:
        return 'N/A'
    return f'{value:.3f}' if isinstance(value, float) else str(value)


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |',
            *['| ' + ' | '.join(map(fmt, row)) + ' |' for row in rows], '']


def report(rows, manifest, seal, collection_wall_s):
    scored = [row for row in rows if row['domain'] != 'refusal']
    lines = ['# V9 OOD generalization / 泛化盲测', '', f"Freeze UTC: {manifest['utc']} · GPU 0: {manifest['device']}", '',
             'Only launch 0 inside the measured window is scored. 仅比较窗口内第一个核函数；拒绝项不计入误差。', '',
             '## Cycle accuracy / 周期精度', '',
             'APE is relative to NCU cycles; P90 uses linear interpolation; factor = max(P/T,T/P). '
             '覆盖率分母包含该域所有可预测样本；最后三列为数量。Missing v8.1 manifests are not imputed.', '']
    summaries = []
    for domain in ('overall','mainstream','hard_irregular','closed_modern'):
        group = [row for row in scored if domain == 'overall' or domain == row['domain']]
        for model in MODELS:
            summaries.append([domain, model, *summary(group,model)])
    lines += table(['Domain','Model','Coverage','Median APE %','Mean APE %','P90 %','Max %','GeoMean factor','±15%','±25%','>2×'], summaries)
    lines += ['## Anti-cancellation / 分量误差', '',
              'Signed errors do not cancel across components. L2 is a percentage-point difference; L1 counts only global/local LD/ST sectors. '
              'NCU 的最大停顿项与模型瓶颈并非同一物理量，不作因果判断。The CSV retains both raw counts and absolute-unit deltas when a reference is zero.', '']
    lines += table(['Case','Cycles Δ%','Warp inst Δ%','DRAM Δ%','L2 Δpp','L1 sectors Δ%','Model bottleneck','Top measured stall','Stall %'],
                   ([row[key] for key in ('case','v9_error_pct','warp_inst_error_pct','dram_bytes_error_pct','l2_hit_pct_delta',
                     'l1_sectors_error_pct','bottleneck','top_stall','stall_pct')] for row in scored))
    lines += ['## Clock and duration / 频率与时长', '',
              'NCU ms = cycles / in-kernel Hz × 1000; event ms covers the uninstrumented whole call. '
              'SMI samples are outside the kernel. 时钟差异和回放开销不可仅凭这两个样本分离；多核调用不计算时长差。', '']
    lines += table(['Case','Kernels in ROI','NCU MHz','Post-run SMI MHz','Clock Δ%','NCU ms','Event ms','Duration Δ%'],
                   ([row[key] for key in ('case','kernel_count','ncu_mhz','live_mhz','clock_delta_pct','ncu_ms','kernel_ms','duration_delta_pct')] for row in rows))
    wall = manifest['prediction_wall_s'] + collection_wall_s
    outside = [row['case'] for row in rows if not 0.05 <= row['kernel_ms'] <= 5]
    lines += [f"Collection wall time / 采集耗时: {manifest['prediction_wall_s']:.2f} s (Step 1) + "
              f"{collection_wall_s:.2f} s (Step 2) = {wall:.2f} s; <180 s: {'PASS' if wall < 180 else 'MISS'}.",
              f"Uninstrumented calls outside 0.05–5 ms / 超出时长范围: {', '.join(outside) or 'none / 无'}.", '']
    lines += ['## Outliers / 异常样本', '', 'All dynamic v9 APE >25% are listed. 以下比较只描述观测偏差，不能单独证明根因。', '']
    outliers = sorted((row for row in scored if row['v9_ape'] > 25), key=lambda row: -row['v9_ape'])
    for row in outliers:
        components = {name:row[f'{name}_error_pct'] for name in ('warp_inst','dram_bytes','l1_sectors') if row[f'{name}_error_pct'] is not None}
        largest = max(components, key=lambda key: abs(components[key]))
        lines.append(f"- `{row['case']}`: cycles {row['v9_error_pct']:+.1f}%; largest relative count discrepancy: "
                     f"{largest} {components[largest]:+.1f}%. L2 {row['l2_hit_pct_delta']:+.1f} pp; model "
                     f"{row['bottleneck']}, measured {row['top_stall']} ({row['stall_pct']:.1f}%).")
    if not outliers:
        lines.append('None / 无。')
    lines += ['', '## Refusal and provenance / 拒绝与来源', '',
              '`ood_23_persistent_queue`: validated; frozen SASS CFG contains a persistent queue loop; '
              '`status=unsupported`, `predicted_cycles=null`. 未启用强制预测。', '',
              f"- Frozen commit: `{manifest['frozen_commit']}`", f'- Manifest SHA-256: `{seal}`',
              f"- Prediction SHA-256: `{manifest['prediction_sha256']}`"]
    lines.extend(f'- `{path}`: `{digest}`' for path, digest in manifest['frozen_files'].items())
    return '\n'.join(lines) + '\n'


def csv_text(rows):
    handle = io.StringIO(newline='')
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-sha256', help='compare with digest archived after Step 1')
    args = parser.parse_args()
    started = time.monotonic()
    seal, manifest, predictions = verify_freeze(args.manifest_sha256)
    protocol.require_absent([protocol.GROUND, protocol.COMPARISON, protocol.REPORT])
    device = protocol.device()
    if device != manifest['device']:
        raise ValueError('GPU or driver differs from Step 1')
    env = protocol.environment(device['uuid'])
    measurements, rows = [], []
    for case in protocol.CASES:
        print(f'Ground truth: {case}', flush=True)
        truth = collect(case, predictions[case], env)
        measurements.append(truth)
        rows.append(compare(truth, predictions[case]))
    verify_freeze(seal)
    outputs = [(protocol.GROUND, csv_text(measurements)), (protocol.COMPARISON, csv_text(rows)),
               (protocol.REPORT, report(rows, manifest, seal, time.monotonic()-started))]
    for path, content in outputs:
        protocol.publish(path, content)
        print(path)


if __name__ == '__main__':
    main()
