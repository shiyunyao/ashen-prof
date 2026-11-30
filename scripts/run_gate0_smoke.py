import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from decimal import Decimal


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / '.sota_src/nvbit_1.8.2/build'
OUT = ROOT / 'results/v9_0'
PYTHON = '/home/syy/miniconda3/envs/flash-attn/bin/python'
MODES = ('custom', 'cublas', 'cutlass', 'triton', 'torch_cublas')
KERNEL = re.compile(r'^kernel \d+ - .+ - #thread-blocks \d+,\s+kernel instructions (\d+), total instructions (\d+)$', re.M)


def measurement(mode, output):
    if mode == 'cutlass':
        checksum, = re.findall(r'^validated=16 checksum=([-+\d.eE]+) shape=m1024$', output, re.M)
        return str(Decimal(checksum).normalize()), None
    row, = [json.loads(line) for line in output.splitlines() if line.startswith('{')]
    width = 64 if mode in ('triton', 'torch_cublas') else 16
    if row['mode'] != mode or not re.fullmatch(rf'[0-9a-f]{{{width}}}', row['checksum_hex']):
        raise ValueError('invalid workload identity or checksum')
    ms = row['kernel_ms']
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError('invalid CUDA event time')
    return row['checksum_hex'], ms


def run(mode, tool, baseline):
    if mode == 'cutlass':
        command = ['workloads/sota_cutlass_gemm', 'm1024']
    elif mode in ('custom', 'cublas'):
        command = ['microbench/gate0_smoke_kernels', '--mode', mode]
    else:
        command = [PYTHON, 'scripts/gate0_triton_smoke.py', '--mode', mode]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PATH='/usr/local/cuda/bin:' + os.environ['PATH'],
               NVDISASM='/usr/local/cuda/bin/nvdisasm', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    env.pop('CUDA_INJECTION64_PATH', None)
    if tool != 'baseline':
        env['CUDA_INJECTION64_PATH'] = str(BUILD / tool / (tool + '.so'))
    row = dict(mode=mode, tool=tool, passed=False)
    start = time.monotonic()
    try:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors='replace', timeout=600)
        row['wall_s'] = time.monotonic() - start
        output = process.stdout
        log = OUT / f'gate0_{mode}_{tool}.log'
        log.write_text(output)
        row.update(log=log.name, returncode=process.returncode)
        if process.returncode:
            raise ValueError(f'process exited {process.returncode}; see {log.name}')
        checksum, ms = measurement(mode, output)
        row.update(checksum=checksum, kernel_ms=ms)
        records = KERNEL.findall(output)
        if tool == 'baseline':
            if records:
                raise ValueError('baseline emitted NVBit kernel records')
        else:
            total = sum(int(count) for count, _ in records)
            row.update(kernel_count=len(records), instruction_count=total)
            if not total or total != int(records[-1][1]):
                raise ValueError('missing or inconsistent NVBit instruction counts')
            if not baseline['passed']:
                raise ValueError('no valid baseline')
            row.update(checksum_match=checksum == baseline['checksum'],
                       wall_ratio=row['wall_s'] / baseline['wall_s'],
                       kernel_ratio=ms / baseline['kernel_ms'] if ms is not None else None)
            if not row['checksum_match']:
                raise ValueError('checksum mismatch')
        row['passed'] = True
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError, ArithmeticError) as error:
        row['error'] = str(error)
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in MODES:
        baseline = run(mode, 'baseline', None)
        rows.append(baseline)
        for tool in ('instr_count_bb', 'opcode_hist'):
            rows.append(run(mode, tool, baseline))
    passed = all(row['passed'] for row in rows)
    (OUT / 'gate0_nvbit_smoke.json').write_text(json.dumps(dict(passed=passed, runs=rows), indent=2) + '\n')
    lines = ['# Gate 0: NVBit 1.8.2 / CUDA 13.4 / sm_89', '', 'PASS' if passed else 'FAIL', '',
             'Ratios are instrumented / baseline. Wall time includes startup and JIT/cache effects.',
             'CUTLASS compares its 16-sample checksum and does not expose CUDA event time.', '',
             '| Target | Tool | Result | Kernels | Instructions | Wall ratio | Kernel ratio |',
             '|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        values = [row['mode'], row['tool'], 'PASS' if row['passed'] else 'FAIL: ' + row['error']]
        for key in ('kernel_count', 'instruction_count', 'wall_ratio', 'kernel_ratio'):
            value = row.get(key)
            values.append('N/A' if value is None else format(value, '.4f') if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    (OUT / 'GATE0_TOOLCHAIN_REPORT.md').write_text('\n'.join(lines) + '\n')
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
