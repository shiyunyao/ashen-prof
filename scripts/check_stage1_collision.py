"""Run Stage 1 discrimination cases and numeric-safety checks on GPU 0."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_profiler.stage1_summary import run_stage1

BENCH = ROOT / 'microbench/v9_ad102_bench'
OUT = ROOT / 'results/v9_0'
TRITON_PYTHON = Path('/home/syy/miniconda3/envs/flash-attn/bin/python')
CASES = {
    'atomics': ['atomg_hotspot_1', 'atomg_hotspot_4', 'atomg_hotspot_16',
                'atomg_hotspot_256', 'atomg_uniform', 'atomg_staggered',
                'redg_hotspot_1', 'atoms_hotspot_1'],
    'global_sectors': ['mem_stride_1_16m', 'mem_stride_8_16m', 'mem_stride_32_16m'],
    'shared_banks': ['mem_shared_stride_1', 'mem_shared_stride_8', 'mem_shared_stride_32'],
    'branch_divergence': ['ctrl_fixed_loop', 'ctrl_lane_divergent_loop'],
    'barrier_stagger': ['sync_bar_aligned', 'sync_bar_staggered'],
    'cta_tail_order': ['skew_front', 'skew_back'],
    'local_spill': ['mem_local_spill_small', 'mem_local_spill_large'],
    'constant_divergence': ['mem_const_uniform', 'mem_const_divergent'],
    'unsupported': ['canary_persistent_queue'],
}


def execute(command, env):
    return subprocess.run(command, cwd=ROOT, env=env, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900).stdout


def safety_checks(env):
    commands = {
        'custom': [str(ROOT / 'microbench/gate0_smoke_kernels'), '--mode', 'custom'],
        'cublas': [str(ROOT / 'microbench/gate0_smoke_kernels'), '--mode', 'cublas'],
        'triton': [str(TRITON_PYTHON), str(ROOT / 'scripts/gate0_triton_smoke.py'), '--mode', 'triton'],
    }
    rows = {}
    for mode, command in commands.items():
        baseline_env = dict(env)
        baseline_env.pop('CUDA_INJECTION64_PATH', None)
        baseline = execute(command, baseline_env)
        injected_env = dict(env, CUDA_INJECTION64_PATH=str(ROOT / 'nvbit_summary/build/nvbit_summary.so'),
                            V9_PROFILE_FROM_START='1')
        with tempfile.TemporaryDirectory(prefix='stage1-checksum-') as directory:
            capture = Path(directory) / 'summary.json'
            injected = execute(command, dict(injected_env, V9_SUMMARY_OUT=str(capture)))
            if not any(sum(kernel['dynamic']['bb_warp_exec']) for kernel in
                       json.loads(capture.read_text())['kernels']):
                raise AssertionError(f'{mode}: injected process captured no work')

        def checksum(text):
            match = re.search(r'"checksum_hex"\s*:\s*"([0-9a-f]+)"', text)
            if not match:
                raise AssertionError(f'{mode}: checksum missing')
            return match.group(1)

        before, after = checksum(baseline), checksum(injected)
        if before != after:
            raise AssertionError(f'{mode}: checksum mismatch: {before} != {after}')
        rows[mode] = {'checksum': before, 'match': True}
    return rows


def discriminate(rows):
    def values(group, field, section='memory_summary'):
        return [rows[name][section][field] for name in CASES[group]]

    def increasing(seq):
        return seq[0] > 0 and all(left < right for left, right in zip(seq, seq[1:]))

    atomic = [rows[name]['memory_summary'] for name in CASES['atomics']]
    fixed, divergent = [rows[name]['dynamic_summary'] for name in CASES['branch_divergence']]
    aligned, staggered = [rows[name]['within_cta_warp_work_skew'] for name in CASES['barrier_stagger']]
    front, back = values('cta_tail_order', 'center_of_mass', 'cta_work_stats')
    uniform, distinct = values('constant_divergence', 'const_mean_unique_addrs_per_warp')
    small, large = values('local_spill', 'local_size_bytes', 'resources')
    local_work = [row.get('lsu_local', 0) for row in values('local_spill', 'unit_dynamic_counts', 'dynamic_summary')]
    sectors = values('global_sectors', 'mean_sectors_per_req')
    lines = values('global_sectors', 'mean_lines_per_req')
    return {
        'atomics': ([item['global_atomic_unique_addrs'] for item in atomic[:4]] == [1, 4, 16, 256]
                    and increasing([item['global_atomic_effective_hotspots'] for item in atomic[:5]])
                    and atomic[0]['global_atomic_top1_share'] == atomic[1]['global_atomic_top4_share'] == 1
                    and atomic[3]['atomic_phase_overlap'] > atomic[5]['atomic_phase_overlap']
                    and all(item['atomg_samples'] > 0 and item['redg_samples'] == item['atoms_samples'] == 0
                            for item in atomic[:6])
                    and atomic[6]['redg_samples'] > 0 and atomic[6]['atomg_samples'] == 0
                    and atomic[7]['atoms_samples'] > 0 and atomic[7]['global_atomic_unique_addrs'] == 0
                    and atomic[7]['shared_atomic_effective_hotspots'] == 1),
        'global_sectors': sectors[1] > 2 * sectors[0] > 0 and sectors[2] > 2 * sectors[0] and increasing(lines),
        'shared_banks': increasing(values('shared_banks', 'mean_bank_conflict_wavefronts'))
                        and values('shared_banks', 'max_bank_conflict_wavefronts') == [1, 8, 32],
        'branch_divergence': (fixed['active_lane_efficiency'] > divergent['active_lane_efficiency']
                              and fixed['pred_on_lane_insts'] / fixed['pred_on_warp_insts'] >
                              divergent['pred_on_lane_insts'] / divergent['pred_on_warp_insts']),
        'barrier_stagger': staggered > aligned >= 1,
        'cta_tail_order': front < 0.5 < back,
        'local_spill': large > small > 0 and increasing(local_work) and min(values('local_spill', 'local_samples')) > 0,
        'constant_divergence': distinct > uniform == 1 and min(values('constant_divergence', 'const_samples')) > 0,
        'unsupported': all(rows[name]['dse_validity'] == 'unsupported' and rows[name]['cfg_analysis']['persistent_queue_loops']
                           for name in CASES['unsupported']),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PATH='/usr/local/cuda/bin:' + os.environ.get('PATH', ''),
               CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               NVDISASM='/usr/local/cuda/bin/nvdisasm', NOBANNER='1')
    result = {'passed': False, 'cases': {}, 'checksums': {}, 'assertions': {}, 'errors': []}
    try:
        for group, cases in CASES.items():
            for case in cases:
                with tempfile.TemporaryDirectory(prefix='stage1-') as directory:
                    out_file = Path(directory) / 'summary.json'
                    cmd = [str(BENCH), '--case', case, '--warmup', '0', '--repeats', '1', '--l2-flush', '0', '--ncu-single']
                    doc = run_stage1(cmd, out_file, profile_from_start=False, env=env)
                kernels = doc.get('kernels', [])
                if len(kernels) != 1:
                    raise AssertionError(f'{case}: expected one captured measured launch, got {len(kernels)}')
                result['cases'][case] = kernels[0]
                dynamic = kernels[0]['dynamic']
                work = kernels[0]['dynamic_summary']['total_warp_insts']
                if not work or not work == sum(dynamic['warp_work_in_cta']) == sum(dynamic['cta_work_insts']):
                    raise AssertionError(f'{case}: inconsistent warp instruction accounting')
        result['assertions'] = discriminate(result['cases'])
        result['errors'].extend(f'{group}: collision assertion failed' for group, passed in result['assertions'].items() if not passed)
        result['checksums'] = safety_checks(env)
        result['passed'] = not result['errors']
    except Exception as error:
        result['errors'].append(str(error))
    (OUT / 'stage1_collision_check.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    lines = ['# Phase 2 Stage 1 Collision Check', '', 'PASS' if result['passed'] else 'FAIL', '',
             f"Captured {len(result['cases'])} of {sum(map(len, CASES.values()))} requested benchmark cases.", '',
             '| Group | Cases | Status |', '|---|---:|---|']
    for group, cases in CASES.items():
        count = sum(case in result['cases'] for case in cases)
        lines.append(f'| {group} | {count}/{len(cases)} | {"PASS" if result["assertions"].get(group) else "FAIL"} |')
    lines.extend(['', '## Numeric Safety', ''])
    for mode, row in result['checksums'].items():
        lines.append(f"- {mode}: checksum `{row['checksum']}`, match={row['match']}")
    if result['errors']:
        lines.extend(['', '## Errors', ''] + [f'- {error}' for error in result['errors']])
    (OUT / 'PHASE2_STAGE1_REPORT.md').write_text('\n'.join(lines) + '\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
