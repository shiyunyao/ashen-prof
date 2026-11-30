"""Offline SM89 CFG checks. Vendor library dispatch requires a real Stage 1 ROI."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'workloads')]
from fast_profiler.isa_sm89 import analyze_sass_section, build_cfg_and_deps


def audit(binary, expected):
    text = subprocess.check_output(['/usr/local/cuda/bin/cuobjdump', '-sass', str(binary)], text=True)
    sections = re.split(r'Function : (\S+)\n', text)
    seen = set()
    for symbol, body in zip(sections[1::2], sections[2::2]):
        name = symbol if symbol.startswith('blind12_') else 'cutlass' if 'cutlass' in symbol else symbol
        cfg = build_cfg_and_deps(body)
        spin, queue = (len(cfg[key]) for key in ('spin_loops', 'persistent_queue_loops'))
        unknown = analyze_sass_section(body)['unsupported_opcodes']
        print(f'{name}: spin={spin}, queue={queue}, unknown={unknown}')
        if (bool(spin), bool(queue)) != expected[name] or not (spin or queue) and unknown:
            raise ValueError(f'{name}: unexpected classifier result')
        seen.add(name)
    if seen != set(expected):
        raise ValueError(f'missing functions: {set(expected)-seen}')


def main():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from ood_v9_2_triton_blind12 import blind12_06_triton_fused_rope, blind12_07_triton_fused_swiglu
    from run_v9_2_eval import BLIND, NATIVE, CUTLASS

    names = list(BLIND)
    audit(ROOT / NATIVE, {case: (case == names[13], case == names[12]) for case in names[7:]})
    audit(ROOT / CUTLASS, {'cutlass': (False, False)})
    with tempfile.TemporaryDirectory() as temp:
        for kernel, types in ((blind12_06_triton_fused_rope, ['*fp16']*2+['*fp32']*2+['*fp16']*2),
                              (blind12_07_triton_fused_swiglu, ['*fp16']*3)):
            source = ASTSource(kernel, dict(zip(kernel.arg_names, types)),
                               attrs={(idx,): [['tt.divisibility', 16]] for idx in range(len(types))})
            obj = triton.compile(source, target=GPUTarget('cuda', 89, 32), options={'enable_fp_fusion': False})
            binary = Path(temp) / (kernel.__name__+'.cubin')
            binary.write_bytes(obj.asm['cubin'])
            audit(binary, {kernel.__name__: (False, False)})
    print('01-04: runtime library dispatch; actual launch-0 CFG checked by --stage predict.')


if __name__ == '__main__':
    main()
