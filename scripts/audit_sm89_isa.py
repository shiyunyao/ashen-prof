"""Regenerate (or verify) the AD102 opcode coverage inventory."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_profiler.isa_sm89 import LINE, classify_opcode

DUMP = '/usr/local/cuda/bin/cuobjdump'
BINARIES = ('microbench/gate0_smoke_kernels', 'microbench/v9_ad102_bench', 'workloads/sota_cutlass_gemm', 'workloads/sota_marlin_w4a16')
LIMIT = 50000
ADDRESS = re.compile(r'\s*/\*[0-9a-fA-F]+\*/')


def scan(lines, expected_arch, cap=None):
    opcodes = Counter()
    arch = name = None
    functions = set()
    total = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('arch = '):
            arch = stripped.split()[-1]
            name = None
        elif stripped.startswith('code for sm_'):
            arch = stripped.split()[-1]
        elif stripped.startswith('Function :'):
            name = stripped.partition(':')[2].strip()
        elif ADDRESS.match(line):
            if arch != expected_arch or not name:
                raise ValueError(f'unexpected instruction context: {arch} {name}')
            match = LINE.match(line)
            if not match:
                raise ValueError(f'unparsed instruction: {line}')
            opcodes[match[3]] += 1
            functions.add(name)
            total += 1
            if total == cap:
                break
    if not total:
        raise ValueError(f'no {expected_arch} instructions')
    unknown = {op: count for op, count in opcodes.items() if not classify_opcode(op).supported}
    return dict(architecture=expected_arch, instruction_count=total, functions_sampled=len(functions),
                sample_cap=cap, opcodes=dict(opcodes), unsupported_opcodes=unknown,
                coverage_ratio=1 - sum(unknown.values()) / total)


def binary_scan(path, cap=None):
    with tempfile.TemporaryDirectory() as tmp:
        sample = None
        if cap:
            index = 7 if path.stem == 'libcublasLt' else 1
            sample = f'{path.stem}.{index}.sm_89.cubin'
            subprocess.run([DUMP, '-arch', 'sm_89', '-xelf', sample, path], cwd=tmp,
                           stdout=subprocess.DEVNULL, check=True, timeout=8)
            path = Path(tmp) / sample
        with subprocess.Popen([DUMP, '-arch', 'sm_89', '-sass', path], stdout=subprocess.PIPE,
                              text=True, start_new_session=True, cwd=tmp, env={**os.environ, 'TMPDIR': tmp}) as proc:
            try:
                stats = scan(proc.stdout, 'sm_89', cap)
                if sample:
                    stats['sample_cubin'] = sample
                if stats['instruction_count'] != cap and proc.wait() != 0:
                    raise RuntimeError(f'cuobjdump failed: {path}')
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
            return stats


def audit():
    rows = {path: binary_scan(ROOT / path) for path in BINARIES}
    for cache in ('cache_v6_1', 'cache_sota_blind'):
        files = sorted((ROOT / 'fast_profiler' / cache).glob('*.sass'))
        if not files or (cache == 'cache_sota_blind' and not any(p.name == 'flash_attn2.sass' for p in files)):
            raise FileNotFoundError(cache)
        for path in files:
            with path.open() as stream:
                rows[str(path.relative_to(ROOT))] = scan(stream, 'sm_86' if path.name == 'flash_attn2.sass' else 'sm_89')
    for library in ('libcublasLt', 'libcufft'):
        path = Path('/usr/local/cuda/lib64') / (library + '.so')
        rows[str(path)] = binary_scan(path, LIMIT)
    unknown = Counter()
    for row in rows.values():
        unknown.update(row['unsupported_opcodes'])
    native = [row for row in rows.values() if row['architecture'] == 'sm_89']
    total = sum(row['instruction_count'] for row in native)
    ratio = 1 - sum(sum(row['unsupported_opcodes'].values()) for row in native) / total
    return dict(sources=rows, sm89_instructions=total, coverage_ratio=ratio, unsupported_opcodes=dict(unknown))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='rescan inputs and compare both reports without writing')
    args = parser.parse_args()
    report = audit()
    summary = f"{report['sm89_instructions']:,} native sm_89 instructions, {report['coverage_ratio']:.2%} recognized"
    markdown = ['# AD102 ISA audit', '', summary, '', 'Counts are static observations, including cache/binary duplicates.',
                'The sm_86 compatibility sample is excluded from the native coverage ratio.', '',
                '| Source | Arch | Functions sampled | Instructions | Recognized |', '|---|---|---:|---:|---:|']
    for path, row in report['sources'].items():
        markdown.append(f"| `{path}` | {row['architecture']} | {row['functions_sampled']} | {row['instruction_count']} | {row['coverage_ratio']:.2%} |")
    markdown.extend(['', f"Unsupported opcodes (all sources): `{report['unsupported_opcodes']}`", ''])
    directory = ROOT / 'results/v9_2'
    outputs = {'sm89_isa_audit.json': json.dumps(report, sort_keys=True, indent=2) + '\n',
               'SM89_ISA_AUDIT.md': '\n'.join(markdown)}
    for name, content in outputs.items():
        path = directory / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f'missing or stale report: {path}')
        else:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    print(summary)
    if report['unsupported_opcodes']:
        raise SystemExit(f"unsupported opcodes: {report['unsupported_opcodes']}")


if __name__ == '__main__':
    main()
