"""Seal both prediction sets before collecting any blind NCU counters."""

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import ood_v9_protocol as protocol
import run_v9_ood_ncu as ncu

sys.dont_write_bytecode = True
sys.path.insert(0, str(protocol.ROOT))
PINS = {
    'fast_profiler/isa_sm89.py': 'd59672fc1cc371248ed1446440ae6455b650f1f115904508701e3a534798047a',
    'fast_profiler/stage1_summary.py': 'abe9efea92ae9c753823009c42032cc22d83c9ee18320aebbd4c4f1f44f5808b',
    'fast_profiler/_v9_calibration.py': 'b3d10510ecf3ebcce8987cc1c9c69cd2f10981227a6f6f18686c4b7f320f7a58',
    'fast_profiler/_v9_schedule.py': '542fe87354da29a336fc1bbee609ee2461165dd3b017998a2bb02b2340863d24',
    'fast_profiler/vprof_v9.py': '97e1ead49aa040b004ce468130756df2e36c48d8d009bb67a240ed68728cfd04',
    'nvbit_summary/build/nvbit_summary.so': 'e70220111cb072cbfd32c9a0311644346f86ee54cc1b91ec3deaabe3dfb34690',
    'results/hw_params_4090_v9.json': '5c386e1f55dc983781a219e9e92f63a2f718be9a53797cdea65a54855a31eb65',
}
HISTORY = {
    'results/v9_0/ood_ncu_ground_truth.csv': '00d68f6e0cf37044706320778ec0be11afd459e6bca1aa75b1f726556aa3606a',
    'results/v9_0/ood_v9_vs_v8_1_results.csv': '494a8c0bc336827f4abd909641aecb921c00b2f5afb5aa520236163e5fe421ae',
    'results/v9_0/ood_frozen_predictions.json': '72e431d4e2b86136976ff74c245f7286d01abc1efa4e3be218b8d8ad663e9fe0',
}
BLIND = dict(blind_01_cublas_fp16_tall='closed_modern', blind_02_cublas_bf16_gemm='closed_modern',
             blind_03_cutlass_bf16_gemm='closed_modern', blind_04_triton_layernorm='closed_modern',
             blind_05_triton_softmax='closed_modern', blind_06_stencil3d='mainstream',
             blind_07_fp64_matmul='hard_irregular', blind_08_spmv_ellpack='hard_irregular')
NATIVE = 'workloads/ood_v9_1_blind'
CUTLASS = 'workloads/ood_v9_1_cutlass_bf16'
TRITON = 'workloads/ood_v9_1_triton_blind.py'
INPUTS = (*protocol.INPUTS, NATIVE, CUTLASS, NATIVE+'.cu', CUTLASS+'.cu', TRITON, 'scripts/run_v9_1_eval.py')
OUT = protocol.ROOT / 'results/v9_1'
BLIND_PRED = OUT / 'blind8_frozen_predictions.json'
OLD_PRED = OUT / 'ood23_v9_1_predictions.json'
MANIFEST = OUT / 'blind8_freeze_manifest.json'
GROUND = OUT / 'blind8_ncu_ground_truth.csv'
RESULTS = OUT / 'blind8_v9_1_results.csv'
COMPARISON = OUT / 'ood23_v9_1_vs_v9_0.csv'
REPORT = OUT / 'V9_1_GENERALIZATION_REPORT.md'


def command(case):
    if case in protocol.CASES:
        return protocol.command(case)
    if case == 'blind_03_cutlass_bf16_gemm':
        return [str(protocol.ROOT / CUTLASS)]
    if 'triton' in case:
        return [protocol.PYTHON, str(protocol.ROOT / TRITON), case]
    return [str(protocol.ROOT / NATIVE), case]


def check_prediction(case, domain, row):
    if (row['domain'] != domain or row['kernel_index'] != 0 or not row['window_kernels']
            or row['kernel_count'] != len(row['window_kernels']) or row['kernel_name'] != row['window_kernels'][0]
            or (case in BLIND and row['kernel_count'] != 1)):
        raise ValueError(f'{case}: wrong prediction target')
    model = row['v9_1']
    cycles = model['predicted_cycles']
    if domain == 'refusal':
        if not row['persistent_queue_loops'] or model['status'] != 'unsupported' or cycles is not None:
            raise ValueError(f'{case}: expected CFG-based refusal')
    elif model['status'] != 'ok' or not math.isfinite(cycles) or cycles <= 0:
        raise ValueError(f'{case}: missing finite positive prediction')


def predict():
    protocol.verify(PINS)
    protocol.require_absent([MANIFEST, BLIND_PRED, OLD_PRED, GROUND, RESULTS, COMPARISON, REPORT])
    device = protocol.device()
    env = protocol.environment(device['uuid'])
    inputs = protocol.hashes(INPUTS)
    from fast_profiler._v9_calibration import load_hw_v9
    from fast_profiler.stage1_summary import run_stage1
    from fast_profiler.vprof_v9 import predict_kernel

    hardware = load_hw_v9()
    predictions = {}
    with tempfile.TemporaryDirectory() as temp:
        for path, cases in ((BLIND_PRED, BLIND), (OLD_PRED, protocol.CASES)):
            rows = {}
            for case, domain in cases.items():
                print(f'Stage 1: {case}', flush=True)
                doc = run_stage1(command(case), Path(temp)/'summary.json', profile_from_start=False, env=env)
                kernels = doc['kernels']
                if not kernels or (case in BLIND and len(kernels) != 1):
                    raise ValueError(f'{case}: unexpected ROI launch count {len(kernels)}')
                kernel = kernels[0]
                counts = kernel['dynamic_summary']
                if not counts['dynamic_data_available'] or not counts['total_warp_insts']:
                    raise ValueError(f'{case}: missing dynamic instruction counts')
                row = dict(domain=domain, kernel_index=0, kernel_count=len(kernels), kernel_name=kernel['name'],
                           window_kernels=[item['name'] for item in kernels], launch=kernel['launch'],
                           persistent_queue_loops=kernel['cfg_analysis']['persistent_queue_loops'],
                           v9_1=predict_kernel(kernel, hardware, l2_state='warm'))
                check_prediction(case, domain, row)
                rows[case] = row
            predictions[path] = rows
    protocol.verify({**PINS, **inputs})
    for path, rows in predictions.items():
        protocol.publish(path, protocol.json_text(rows))
    manifest = dict(schema=1, frozen_commit='f65421a', frozen_files=PINS, workload_and_harness=inputs,
                    utc=datetime.now(timezone.utc).isoformat(), device=device,
                    prediction_sha256=protocol.digest(BLIND_PRED), ood23_sha256=protocol.digest(OLD_PRED))
    protocol.publish(MANIFEST, protocol.json_text(manifest))
    print(f'Archive manifest SHA-256 independently: {protocol.digest(MANIFEST)}')


def verify_seal(seal):
    protocol.verify(PINS)
    if protocol.digest(MANIFEST) != seal:
        raise ValueError('manifest SHA-256 mismatch')
    manifest = json.loads(MANIFEST.read_text())
    if (manifest['schema'] != 1 or manifest['frozen_commit'] != 'f65421a' or manifest['frozen_files'] != PINS
            or set(manifest['workload_and_harness']) != set(INPUTS)):
        raise ValueError('invalid manifest inventory')
    protocol.verify(manifest['workload_and_harness'])
    sets = []
    for path, key, cases in ((BLIND_PRED,'prediction_sha256',BLIND), (OLD_PRED,'ood23_sha256',protocol.CASES)):
        if protocol.digest(path) != manifest[key]:
            raise ValueError(f'{path.name}: SHA-256 mismatch')
        rows = json.loads(path.read_text())
        if rows.keys() != cases.keys():
            raise ValueError(f'{path.name}: incomplete case inventory')
        for case, domain in cases.items():
            check_prediction(case, domain, rows[case])
        sets.append(rows)
    return manifest, *sets


def collect(case, pred, env):
    target = command(case)
    text = subprocess.check_output(target, text=True, env=env)
    records = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
    if len(records) != 1:
        raise ValueError(f'{case}: expected one clean validation record')
    clean = records[0]
    if (clean['case'] != case or clean['domain'] != BLIND[case] or clean['validated'] is not True
            or not re.fullmatch(r'(?:[0-9a-f]{16}|[0-9a-f]{64})', clean['checksum_hex'])
            or not math.isfinite(clean['kernel_ms']) or clean['kernel_ms'] <= 0):
        raise ValueError(f'{case}: numerical validation failed')
    with tempfile.TemporaryDirectory() as temp:
        log = Path(temp)/'details.csv'
        subprocess.run(['/usr/local/cuda/bin/ncu', '--config-file', 'off', '--devices', '0', '--profile-from-start', 'off',
                        '--launch-skip', '0', '--launch-count', '1', '--cache-control', 'none', '--clock-control', 'none',
                        '--replay-mode', 'application', '--csv', '--page', 'details', '--print-details', 'all',
                        '--print-units', 'base', '--print-metric-name', 'name', '--print-kernel-base', 'mangled',
                        '--rename-kernels', 'off', '--log-file', str(log), '--metrics', ','.join(ncu.METRICS), *target],
                       env=env, check=True)
        counters = ncu.parse_metrics(log.read_text(), pred)
    return dict(**clean, numerical_check='PASS', kernel_count=1, kernel_index=0, **counters)


def estimate(row, version, cycles, status):
    actual = row['ncu_cycles']
    error = ncu.percent(cycles, actual) if cycles is not None else None
    row.update({f'{version}_status': status, f'{version}_cycles': cycles, f'{version}_error_pct': error,
                f'{version}_ape': abs(error) if error is not None else None,
                f'{version}_factor': max(cycles/actual, actual/cycles) if cycles else None})


def blind_result(truth, pred):
    model = pred['v9_1']
    row = dict(case=truth['case'], domain=truth['domain'], ncu_cycles=truth[ncu.CYCLES], numerical_check='PASS')
    estimate(row, 'v9_1', model['predicted_cycles'], model['status'])
    for name, predicted, measured in (
        ('warp_inst', model['pred_warp_insts'], truth[ncu.INST]),
        ('dram_bytes', model['pred_dram_bytes'], truth[ncu.READ]+truth[ncu.WRITE]),
        ('l1_sectors', model['pred_l1_sectors'], sum(truth[key] for key in ncu.SECTORS)),
        ('l2_hit_pct', 100*model['pred_l2_hit_rate'], truth[ncu.HIT]),
    ):
        row['pred_'+name], row['ncu_'+name] = predicted, measured
        row[name+'_delta'] = predicted-measured
        if name != 'l2_hit_pct':
            row[name+'_error_pct'] = ncu.percent(predicted, measured)
    stall = max(ncu.STALLS, key=lambda name: truth[ncu.STALLS[name]])
    return dict(**row, bottleneck=model['dominant_bottleneck'], top_stall=stall, stall_pct=truth[ncu.STALLS[stall]])


def historical_results(rows):
    protocol.verify(HISTORY)
    archived = json.loads(protocol.PREDICTIONS.read_text())
    def read(path):
        with path.open(newline='') as handle:
            items = list(csv.DictReader(handle))
        indexed = {item['case']: item for item in items}
        if len(items) != len(indexed) or indexed.keys() != protocol.CASES.keys():
            raise ValueError(f'{path}: invalid case inventory')
        return indexed
    ground, baseline = read(protocol.GROUND), read(protocol.COMPARISON)
    joined = []
    for case, domain in protocol.CASES.items():
        pred, old, truth = rows[case], baseline[case], ground[case]
        cycles = float(truth[ncu.CYCLES])
        if (truth['domain'] != domain or old['domain'] != domain or float(old['ncu_cycles']) != cycles
                or any(pred[key] != archived[case][key] for key in ('window_kernels','kernel_index','launch'))):
            raise ValueError(f'{case}: archived measurement does not match prediction target')
        check_prediction(case, domain, pred)
        row = dict(case=case, domain=domain, ncu_cycles=cycles)
        estimate(row, 'v9_0', float(old['v9_cycles']) if old['v9_cycles'] else None, old['v9_status'])
        estimate(row, 'v9_1', pred['v9_1']['predicted_cycles'], pred['v9_1']['status'])
        joined.append(row)
    return joined


def report(blind, old, manifest, seal):
    metrics = ['Coverage','Median APE %','Mean APE %','P90 %','Max %','GeoMean factor','±15%','±25%','>2×']
    lines = ['# v9.1 Generalization / 泛化评估', '',
             '## Part A — Strictly Untouched 8-Workload Frozen Blind Split / 冻结后首次盲测', '',
             'Frozen v9.1 at `f65421a`; all eight passed uninstrumented reference validation. 八项均通过独立数值校验。', '']
    lines += ncu.table(metrics, [ncu.summary(blind, 'v9_1')])
    lines += ['Signed component errors / 分量有符号误差。L2 is the hit-rate difference in percentage points; '
              'L1 counts global/local load/store sectors. N/A means zero reference; raw deltas are in the CSV.', '']
    fields = ('case','v9_1_error_pct','warp_inst_error_pct','dram_bytes_error_pct','l2_hit_pct_delta','l1_sectors_error_pct',
              'bottleneck','top_stall','stall_pct')
    lines += ncu.table(['Case','Cycles Δ%','Warp inst Δ%','DRAM bytes Δ%','L2 Δpp','L1 sectors Δ%',
                        'Model bottleneck','NCU top stall','Stall %'], ([row[key] for key in fields] for row in blind))
    lines += ['## Part B — Post-Diagnosis v9.0 → v9.1 on 23 Workloads / 诊断后对比', '',
              'Not untouched blind: these cases informed diagnosis. 此组参与过诊断；不与 A 组合并。', '']
    summaries = []
    for domain in ('overall','mainstream','hard_irregular','closed_modern'):
        group = [row for row in old if domain == 'overall' or row['domain'] == domain]
        for model in ('v9_0','v9_1'):
            summaries.append([domain, model, *ncu.summary(group, model)])
    lines += ncu.table(['Domain','Model',*metrics], summaries)
    fields = ('case','ncu_cycles','v9_0_cycles','v9_1_cycles','v9_0_ape','v9_1_ape','v9_1_status')
    lines += ncu.table(['Case','NCU cycles','v9.0 cycles','v9.1 cycles','v9.0 APE %','v9.1 APE %','v9.1 status'],
                       ([row[key] for key in fields] for row in old))
    lines += ['`ood_23_persistent_queue`: CFG loop confirmed; unsupported, no cycle estimate. '
              '持续队列按预期拒绝，不计入误差分母。', '',
              '## Part C — Honest Residual Boundaries & SHA-256 Provenance / 局限与溯源', '',
              'Eight fixed shapes on one warm RTX 4090 are not a population estimate. '
              '单卡固定形状不能外推到其他架构、冷缓存或任意输入。Native references sample 130 outputs; Triton checks all outputs.', '',
              'A small cycle error can hide large component errors. Top NCU stall among the collected metrics is not '
              'a causal validation of the modeled bottleneck. 总周期接近并不证明各分量准确。', '',
              'Factor = max(predicted/measured, measured/predicted); thresholds count scored cases. '
              'P90 uses linear interpolation. 倍数对高估和低估对称。', '',
              f"GPU: {manifest['device']['name']} ({manifest['device']['uuid']}), driver {manifest['device']['driver']}.", '',
              f'- Manifest SHA-256: `{seal}`', f"- Blind predictions: `{manifest['prediction_sha256']}`",
              f"- Post-diagnosis predictions: `{manifest['ood23_sha256']}`"]
    lines.extend(f'- `{path}`: `{digest}`' for path, digest in {**PINS, **HISTORY}.items())
    return '\n'.join(lines)+'\n'


def score(seal):
    manifest, blind, prior = verify_seal(seal)
    protocol.require_absent([GROUND, RESULTS, COMPARISON, REPORT])
    old = historical_results(prior)
    device = protocol.device()
    if manifest['device'] != device:
        raise ValueError('GPU or driver changed after freeze')
    env = protocol.environment(device['uuid'])
    truths, rows = [], []
    for case in BLIND:
        print(f'NCU and numerical check: {case}', flush=True)
        truth = collect(case, blind[case], env)
        truths.append(truth)
        rows.append(blind_result(truth, blind[case]))
    verify_seal(seal)
    outputs = [(GROUND,ncu.csv_text(truths)), (RESULTS,ncu.csv_text(rows)), (COMPARISON,ncu.csv_text(old)),
               (REPORT,report(rows,old,manifest,seal))]
    for path, content in outputs:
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
