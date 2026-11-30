"""Seal blind12 and dev31 independently of any blind NCU observations."""

import argparse
import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import ood_v9_protocol as protocol
import run_v9_1_eval as prior
import run_v9_ood_ncu as ncu

PINS = {
    'fast_profiler/isa_sm89.py': '08e9e4973adeaaf0aaee0e4cac0259939345d18703c303f7d2d4a485f603c4f1',
    'fast_profiler/stage1_summary.py': '5037eba19518227f53c8a0cccc6699913378249222980ecbc63feebcd8943260',
    'fast_profiler/_v9_calibration.py': '3dc098e1d4f910fdb27f603fac9607a9c95016f7f1e1dd4061da831c44f10ab3',
    'fast_profiler/_v9_schedule.py': '48298e27582c800fe468a633d772b8b3e16010bc3c0305f8a109f3c07bd2a392',
    'fast_profiler/vprof_v9.py': 'f024e450ab912843fc1dd9b5f90eb449265b0f1fffb8b45cc2d063d2239e8def',
    'nvbit_summary/build/nvbit_summary.so': 'e6b5a95f91eff804fb28f7acb6a75a8d3afdf5ae6fa02f40f2888dbf2427f886',
    'results/hw_params_4090_v9_2.json': '9848e07e94492ca9b9c75f4743fb30589ba8f37698c890ab9d1e2691bc594b3d',
}
HISTORY = {
    **prior.HISTORY,
    'results/v9_1/blind8_ncu_ground_truth.csv': 'ebbb0da4574eb595041d6bc2b6bf00d8dd734fa689792d1e2ea57f26a15904de',
    'results/v9_1/blind8_frozen_predictions.json': '8fd9f8ffc3889a21decf5122d216d31fda1a6198d25d0aca2c2c238edaf5320d',
    'results/v9_1/ood23_v9_1_predictions.json': '8f2e109b9750e1a1c9c7e4529a01e287232e9ccac4b3e25a90c4219c51446b7e',
}
NAMES = ('cublas_tf32_gemm cublas_strided_batched_fp32 cufft_2d_c2c cusparse_csr_spmv cutlass_tf32_gemm '
         'triton_fused_rope triton_fused_swiglu radix_scatter_pass stream_compaction pagerank_scatter_add '
         'conv3d_highreg fp64_sfu_rk4 canary_persistent_queue canary_spinlock_mutex').split()
BLIND = {f'blind12_{idx:02}_{name}': ('closed_modern' if idx <= 7 else 'refusal' if idx >= 13 else
         'hard_irregular' if idx in (10, 12) else 'mainstream') for idx, name in enumerate(NAMES, 1)}
DEV = {**protocol.CASES, **prior.BLIND}
NATIVE = 'workloads/ood_v9_2_blind12'
CUTLASS = 'workloads/ood_v9_2_cutlass_tf32'
TRITON = 'workloads/ood_v9_2_triton_blind12.py'
INPUTS = (*prior.INPUTS, NATIVE, CUTLASS, NATIVE+'.cu', CUTLASS+'.cu', TRITON,
          'scripts/run_v9_2_eval.py', 'scripts/audit_v9_2_blind12.py')
OUT = protocol.ROOT / 'results/v9_2'
BLIND_PRED, DEV_PRED, MANIFEST, GROUND, RESULTS, COMPARISON, REPORT = [OUT / name for name in (
    'blind12_frozen_predictions.json', 'dev31_v9_2_predictions.json', 'blind12_freeze_manifest.json',
    'blind12_ncu_ground_truth.csv', 'blind12_v9_2_results.csv', 'dev31_v9_2_comparison.csv',
    'V9_2_GENERALIZATION_REPORT.md')]
SETS = ((BLIND_PRED, BLIND), (DEV_PRED, DEV))
SCORES = (GROUND, RESULTS, COMPARISON, REPORT)
L2 = 'lts__t_bytes.sum'
METRICS = (*ncu.METRICS, L2)


def command(case):
    if case in DEV:
        return prior.command(case)
    if case == 'blind12_05_cutlass_tf32_gemm':
        return [str(protocol.ROOT / CUTLASS)]
    if 'triton' in case:
        return [protocol.PYTHON, str(protocol.ROOT / TRITON), case]
    return [str(protocol.ROOT / NATIVE), case]


def check_prediction(case, domain, row):
    kernels = row['window_kernels']
    if not (kernels and row['kernel_index'] == 0 and row['kernel_count'] == len(kernels)
            and row['kernel_name'] == kernels[0] and row['domain'] == domain):
        raise ValueError(f'{case}: invalid launch identity')
    model = row['v9_2']
    cycles = model['predicted_cycles']
    spin, queue = bool(row['spin_loops']), bool(row['persistent_queue_loops'])
    if domain == 'refusal':
        mutex = case.endswith('spinlock_mutex')
        if (model['status'] != 'unsupported' or cycles is not None or queue == mutex
                or case in BLIND and spin != mutex):
            raise ValueError(f'{case}: expected CFG-based refusal')
    elif (spin or queue or model['status'] != 'ok' or not math.isfinite(cycles) or cycles <= 0
          or case in BLIND and model['unsupported_opcodes']):
        raise ValueError(f'{case}: invalid scored prediction')


def stage1(case, temp, env, stride):
    from fast_profiler.stage1_summary import run_stage1

    sys.stdout.flush()
    with open(os.devnull, 'w') as sink:
        saved = os.dup(1)
        try:
            os.dup2(sink.fileno(), 1)
            start = time.monotonic()
            doc = run_stage1(command(case), temp/'summary.json', profile_from_start=False,
                             env=env, mem_sample_stride=stride)
            elapsed = time.monotonic()-start
        finally:
            os.dup2(saved, 1)
            os.close(saved)
    return doc['kernels'], elapsed


def predict():
    protocol.verify({**PINS, **HISTORY})
    protocol.require_absent([MANIFEST, BLIND_PRED, DEV_PRED, *SCORES])
    inputs = protocol.hashes(INPUTS)
    device = protocol.device()
    env = protocol.environment(device['uuid'])
    from fast_profiler._v9_calibration import load_hw_v9
    from fast_profiler.vprof_v9 import predict_kernel

    hardware = load_hw_v9()
    predictions, overhead = {}, {}
    with tempfile.TemporaryDirectory() as temp:
        for path, cases in SETS:
            rows = {}
            for case, domain in cases.items():
                print(f'Stage 1: {case}', flush=True)
                kernels, elapsed = stage1(case, Path(temp), env, 1)
                if not kernels:
                    raise ValueError(f'{case}: empty profiling window')
                kernel = kernels[0]
                counts = kernel['dynamic_summary']
                if not counts['dynamic_data_available'] or not counts['total_warp_insts']:
                    raise ValueError(f'{case}: missing dynamic counts')
                cfg = kernel['cfg_analysis']
                row = dict(domain=domain, kernel_index=0, kernel_count=len(kernels), kernel_name=kernel['name'],
                           window_kernels=[item['name'] for item in kernels], launch=kernel['launch'],
                           spin_loops=cfg['spin_loops'], persistent_queue_loops=cfg['persistent_queue_loops'],
                           v9_2=predict_kernel(kernel, hardware, l2_state='warm'))
                check_prediction(case, domain, row)
                rows[case] = row
                if case == 'blind12_01_cublas_tf32_gemm':
                    other, stride4 = stage1(case, Path(temp), env, 4)
                    if ([(item['name'], item['launch']) for item in kernels] !=
                            [(item['name'], item['launch']) for item in other]):
                        raise ValueError('stride experiment changed launch identity')
                    overhead = dict(case=case, stride1_s=elapsed, stride4_s=stride4)
            predictions[path] = rows
    protocol.verify({**PINS, **HISTORY, **inputs})
    for path, rows in predictions.items():
        protocol.publish(path, protocol.json_text(rows))
    manifest = dict(schema=1, frozen_commit='4470b16', frozen_files=PINS, history=HISTORY,
                    launch_policy='first_in_window', workload_and_harness=inputs, device=device,
                    prediction_sha256={path.name: protocol.digest(path) for path, _ in SETS},
                    stage1_overhead=overhead, utc=datetime.now(timezone.utc).isoformat())
    protocol.publish(MANIFEST, protocol.json_text(manifest))
    print(f'Archive manifest SHA-256 independently: {protocol.digest(MANIFEST)}')


def verify_seal(seal):
    protocol.verify({**PINS, **HISTORY})
    if protocol.digest(MANIFEST) != seal:
        raise ValueError('manifest SHA-256 mismatch')
    manifest = json.loads(MANIFEST.read_text())
    if (manifest['schema'] != 1 or manifest['frozen_commit'] != '4470b16' or manifest['frozen_files'] != PINS
            or manifest['history'] != HISTORY or manifest['launch_policy'] != 'first_in_window'
            or set(manifest['workload_and_harness']) != set(INPUTS)
            or set(manifest['prediction_sha256']) != {path.name for path, _ in SETS}):
        raise ValueError('invalid manifest inventory')
    protocol.verify(manifest['workload_and_harness'])
    predictions = []
    for path, cases in SETS:
        if protocol.digest(path) != manifest['prediction_sha256'][path.name]:
            raise ValueError(f'{path}: prediction digest mismatch')
        rows = json.loads(path.read_text())
        if rows.keys() != cases.keys():
            raise ValueError(f'{path}: incomplete inventory')
        for case, domain in cases.items():
            check_prediction(case, domain, rows[case])
        predictions.append(rows)
    return manifest, *predictions


def parse_metrics(text, pred):
    counters = ncu.parse_metrics(text, pred)
    header, extra = None, []
    for fields in csv.reader(io.StringIO(text)):
        if 'Metric Name' in fields:
            header = fields
        elif header and len(fields) == len(header):
            row = dict(zip(header, fields))
            if row['Metric Name'] == L2:
                if (row['ID'] != counters['ncu_id'] or row['Kernel Name'] != counters['ncu_kernel'] or
                    any(list(map(int, re.findall(r'\d+', row[label]))) != pred['launch'][key]
                        for label, key in [('Grid Size','grid_dim'), ('Block Size','block_dim')])):
                    raise ValueError('L2 counter belongs to different launch')
                extra.append(float(row['Metric Value'].replace(',', '')))
    if len(extra) != 1 or not math.isfinite(extra[0]) or extra[0] < 0:
        raise ValueError('missing, duplicate or invalid L2 byte count')
    return {**counters, L2: extra[0]}


def collect(case, pred, env):
    target = command(case)
    text = subprocess.check_output(target, text=True, env=env)
    clean = json.loads(text)
    if (clean['case'] != case or clean['domain'] != BLIND[case] or clean['validated'] is not True
            or not re.fullmatch(r'(?:[0-9a-f]{16}|[0-9a-f]{64})', clean['checksum_hex'])
            or not math.isfinite(clean['kernel_ms']) or clean['kernel_ms'] <= 0):
        raise ValueError(f'{case}: invalid validation record')
    with tempfile.TemporaryDirectory() as temp:
        log = Path(temp)/'details.csv'
        subprocess.run(['/usr/local/cuda/bin/ncu', '--config-file', 'off', '--devices', '0', '--profile-from-start', 'off',
                        '--launch-skip', '0', '--launch-count', '1', '--cache-control', 'none', '--clock-control', 'none',
                        '--replay-mode', 'application', '--csv', '--page', 'details', '--print-details', 'all',
                        '--print-units', 'base', '--print-metric-name', 'name', '--print-kernel-base', 'mangled',
                        '--rename-kernels', 'off', '--log-file', str(log), '--metrics', ','.join(METRICS), *target],
                       env=env, check=True)
        counters = parse_metrics(log.read_text(), pred)
    return dict(**clean, numerical_check='PASS', kernel_index=0, kernel_count=pred['kernel_count'], **counters)


def blind_result(truth, pred):
    model = pred['v9_2']
    row = dict(case=truth['case'], domain=truth['domain'], ncu_cycles=truth[ncu.CYCLES], numerical_check='PASS',
               kernel_index=0, kernel_count=truth['kernel_count'], dse_validity=model['dse_validity'])
    prior.estimate(row, 'v9_2', model['predicted_cycles'], model['status'])
    hit = model.get('pred_l2_hit_rate')
    for name, predicted, measured in (
        ('warp_inst', model.get('pred_warp_insts'), truth[ncu.INST]),
        ('l2_bytes', model.get('pred_l2_bytes'), truth[L2]),
        ('l2_hit_pct', 100*hit if hit is not None else None, truth[ncu.HIT]),
        ('dram_bytes', model.get('pred_dram_bytes'), truth[ncu.READ]+truth[ncu.WRITE]),
        ('l1_sectors', model.get('pred_l1_sectors'), sum(truth[key] for key in ncu.SECTORS)),
    ):
        row['pred_'+name], row['ncu_'+name] = predicted, measured
        row[name+'_delta'] = predicted-measured if predicted is not None else None
        if name != 'l2_hit_pct':
            row[name+'_error_pct'] = ncu.percent(predicted, measured) if predicted is not None else None
    stall = max(ncu.STALLS, key=lambda label: truth[ncu.STALLS[label]])
    return dict(**row, bottleneck=model.get('dominant_bottleneck'), top_stall=stall, stall_pct=truth[ncu.STALLS[stall]])


def historical_results(dev):
    joined = []
    for path, cases, old_path in ((protocol.GROUND, protocol.CASES, prior.OLD_PRED), (prior.GROUND, prior.BLIND, prior.BLIND_PRED)):
        with path.open(newline='') as handle:
            truths = list(csv.DictReader(handle))
        archived = json.loads(old_path.read_text())
        baseline = json.loads(protocol.PREDICTIONS.read_text()) if cases is protocol.CASES else {}
        if len(truths) != len(cases) or {item['case'] for item in truths} != cases.keys() or archived.keys() != cases.keys():
            raise ValueError(f'{path}: invalid archive inventory')
        for truth in truths:
            case = truth['case']
            target = dev[case]
            for archive in [archived[case]] + ([baseline[case]] if baseline else []):
                if any(archive[key] != target[key] for key in ('domain','kernel_index','window_kernels','launch')):
                    raise ValueError(f'{case}: archived prediction target changed')
            if (truth['domain'] != cases[case] or int(truth['kernel_index']) != 0
                    or int(truth['kernel_count']) != target['kernel_count'] or not ncu.same_symbol(truth['ncu_kernel'], target['kernel_name'])):
                raise ValueError(f'{case}: archived truth target changed')
            row = dict(case=case, domain=cases[case], ncu_cycles=float(truth[ncu.CYCLES]))
            for version, model in (('v9_0', baseline[case]['v9'] if baseline else None),
                                   ('v9_1', archived[case]['v9_1']), ('v9_2', target['v9_2'])):
                prior.estimate(row, version, model['predicted_cycles'] if model else None, model['status'] if model else 'not_archived')
            joined.append(row)
    return joined


def report(blind, dev, manifest, seal):
    scored = [row for row in blind if row['domain'] != 'refusal']
    lines = ['# v9.2 Generalization Report', '', '## Part A: Strictly Untouched blind12 Frozen Blind Split', '',
             '12 scored cases. Both refusal canaries (2/2) are numerically validated, unsupported with null cycles, '
             'and excluded from every error denominator. All component counters describe launch 0 only.', '']
    summary_header = ['Domain','Version','Coverage','Median APE %','Mean APE %','P90 %','Max %','GeoMean factor','within 15%','within 25%','>2x']

    def summaries(rows, versions):
        return ncu.table(summary_header, ([domain, version, *ncu.summary(
            [row for row in rows if domain == 'overall' or row['domain'] == domain], version)]
            for domain in ('overall','closed_modern','mainstream','hard_irregular') for version in versions))

    lines += summaries(scored, ['v9_2'])
    fields = ('case','v9_2_error_pct','warp_inst_error_pct','l2_bytes_error_pct','l2_hit_pct_delta',
              'dram_bytes_error_pct','l1_sectors_error_pct','bottleneck','top_stall','dse_validity')
    lines += ncu.table(['Case','Cycles Δ%','Warp Inst Δ%','L2 Bytes Δ%','L2 Hit Δpp','DRAM Bytes Δ%',
                        'L1 Sectors Δ%','Bottleneck','NCU Top Stall','DSE Validity'], ([row[key] for key in fields] for row in blind))
    lines += ['## Part B: Dev Set Regression', '', 'ood23 + blind8: 30 scored and one refusal. Never pooled with Part A. '
              'v9.0 predates blind8: no archived estimates for those eight; missing is not a refusal or a zero error.', '']
    versions = ('v9_0', 'v9_1', 'v9_2')
    lines += summaries([row for row in dev if row['domain'] != 'refusal'], versions)
    lines += ncu.table(['Case','NCU cycles',*[f'{version} cycles / APE % / status' for version in versions]],
                       ([row['case'],row['ncu_cycles'], *[' / '.join(ncu.fmt(row[version+'_'+key]) for key in ('cycles','ape','status'))
                        for version in versions]] for row in dev))
    overhead = manifest['stage1_overhead']
    lines += ['## Part C: Stage 1 Overhead, Residuals and Provenance', '',
              f"`{overhead['case']}`: stride 1 {overhead['stride1_s']:.3f} s; stride 4 {overhead['stride4_s']:.3f} s; "
              f"ratio (1/4) {overhead['stride1_s']/overhead['stride4_s']:.2f}x. One sequential wall-time sample per setting, "
              'including process startup, validation and summary construction; not kernel time or an NCU measurement.', '',
              'Largest absolute cycle errors on the blind scored set:', '']
    for row in sorted(scored, key=lambda item: -item['v9_2_ape'])[:3]:
        errors = [(row[key+'_error_pct'],key) for key in ('warp_inst','l2_bytes','dram_bytes','l1_sectors')]
        delta, component = max((item for item in errors if item[0] is not None), key=lambda item: abs(item[0]))
        lines.append(f"- `{row['case']}`: cycles {row['v9_2_error_pct']:+.2f}%; largest count residual {component} {delta:+.2f}%.")
    lines += ['', 'These discrepancies describe observations, not causal attribution. A matching total can hide opposing '
              'component errors. Zero reference counts have no percentage error. L1 covers global/local LD/ST sectors; '
              'L2 hit differences are percentage points. The largest measured stall is only the largest among collected stalls. '
              'Fixed shapes, warm cache and a single RTX 4090 do not establish transfer to other inputs or devices. '
              'CUDA events time the whole ROI; a multi-launch library call is not a single-kernel timing reference.', '',
              f"Device: {manifest['device']}; freeze UTC: {manifest['utc']}; commit `4470b16`.", '',
              f'- `{MANIFEST.name}`: `{seal}`']
    for group in ('prediction_sha256','frozen_files','history','workload_and_harness'):
        lines += [f'- `{path}`: `{digest}`' for path, digest in manifest[group].items()]
    return '\n'.join(lines)+'\n'


def score(seal):
    manifest, blind, dev = verify_seal(seal)
    protocol.require_absent(SCORES)
    comparison = historical_results(dev)
    device = protocol.device()
    if device != manifest['device']:
        raise ValueError('GPU or driver changed after freeze')
    env = protocol.environment(device['uuid'])
    truths, rows = [], []
    for case in BLIND:
        print(f'NCU and numerical check: {case}', flush=True)
        truth = collect(case, blind[case], env)
        truths.append(truth)
        rows.append(blind_result(truth, blind[case]))
    verify_seal(seal)
    contents = (ncu.csv_text(truths), ncu.csv_text(rows), ncu.csv_text(comparison), report(rows, comparison, manifest, seal))
    for path, content in zip(SCORES, contents):
        protocol.publish(path, content)
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['predict','score'], required=True)
    parser.add_argument('--manifest-sha256')
    args = parser.parse_args()
    if args.stage == 'predict' and args.manifest_sha256 is None:
        predict()
    elif args.stage == 'score' and re.fullmatch('[0-9a-f]{64}', args.manifest_sha256 or ''):
        score(args.manifest_sha256)
    else:
        parser.error('supply --manifest-sha256 <archived SHA-256> for score only')


if __name__ == '__main__':
    main()
