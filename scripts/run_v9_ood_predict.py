"""Step 1: make one complete prediction freeze, without invoking Nsight Compute."""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import ood_v9_protocol as protocol

sys.dont_write_bytecode = True
sys.path.insert(0, str(protocol.ROOT))
PINS = {
    'fast_profiler/isa_sm89.py': '1e0c870a08e4765bd36ed539496ba808f2e5a3920b311702fbe355c42d86346f',
    'fast_profiler/stage1_summary.py': 'abe9efea92ae9c753823009c42032cc22d83c9ee18320aebbd4c4f1f44f5808b',
    'fast_profiler/_v9_calibration.py': '24ab791d519a17c86aa30fb6316d846964132b3e0601209f019be29cdbe261e7',
    'fast_profiler/_v9_schedule.py': '542fe87354da29a336fc1bbee609ee2461165dd3b017998a2bb02b2340863d24',
    'fast_profiler/vprof_v9.py': '9f2ee95d7c5492ed5f0d54b6b7f7fdcfd9bdfa4fe4efc60f7ecac346d6e2b51e',
    'nvbit_summary/build/nvbit_summary.so': '71fc1ddd4d69446cd0b3544ef74acd9e00893682e37a527386caf2b94fea8a65',
    'results/hw_params_4090_v9.json': '5c386e1f55dc983781a219e9e92f63a2f718be9a53797cdea65a54855a31eb65',
}


def audit_sass():
    from fast_profiler import isa_sm89

    def dump(path):
        text = subprocess.check_output(['/usr/local/cuda/bin/cuobjdump', '-sass', '-res-usage', protocol.ROOT / path], text=True)
        fields = re.split(r'^\s*Function : (\S+)\s*$', text, flags=re.M)
        return dict(zip(fields[1::2], fields[2::2])), isa_sm89.parse_resource_usage(text)

    suite, resources = dump(protocol.INPUTS[0])
    cutlass, _ = dump(protocol.INPUTS[1])
    names = list(protocol.CASES)
    for number, patterns in {4: ['ATOMS', 'ATOMG'], 5: ['ATOMG'], 10: ['DFMA'], 11: ['MUFU'],
                             12: [r'IDP\.4A'], 13: [r'HMMA\.\S*BF16'], 14: ['LDL', 'STL']}.items():
        for pattern in patterns:
            if not re.search(r'\b' + pattern + r'\b', suite[names[number-1]]):
                raise ValueError(f'{names[number-1]} lacks {pattern}')
    if 'LDGSTS' in suite[names[12]] or resources[names[13]]['stack_frame_bytes'] < 256:
        raise ValueError('asynchronous BF16 load or insufficient spill frame')
    if not any('IMMA.16832' in code for symbol, code in cutlass.items() if 'cutlass' in symbol):
        raise ValueError('CUTLASS IMMA.16832 missing')
    if not isa_sm89.build_cfg_and_deps(suite[names[-1]])['persistent_queue_loops']:
        raise ValueError('queue not recognized by frozen CFG')
    print('PASS: native SASS, spill frame and persistent queue CFG', flush=True)


def baseline(case, sass, launch, resources, hardware, kernel_count):
    from fast_profiler import vprof
    # Source-derived, predeclared semantic anchors; never use BB counts or hardware observations.
    elements = 16*128*112*112
    anchors = {'ood_01_stencil2d': (18*2048**2, 8*2048**2, 4),
               'ood_02_dw_conv2d': (18*elements, 8*elements+4*128*9, 4),
               'ood_03_implicit_gemm_conv2d': (2*8*3136*128*576, 4*(8*3136*192+576*128), 4),
               'ood_09_random_gather_l2spill': (0, 12*(8<<20), 4)}
    number = int(case[4:6])
    if number in (18, 19) and kernel_count == 1 and 'HMMA.16816' in sass:
        rows, cols, depth, batch = (1536,4096,2048,1) if number == 18 else (512,512,512,32)
        anchors[case] = (2*batch*rows*cols*depth, batch*(2*(rows+cols)*depth+4*rows*cols), 2)
    if case not in anchors:
        return dict(status='unavailable', predicted_cycles=None, reason='No compatible predeclared v8.1 semantic/dynamic manifest for this kernel/ISA.')
    operations, logical, width = anchors[case]
    section = vprof.parse_sass('Function : ood\n' + sass)['ood']
    if not section['instructions']:
        raise ValueError('v8.1 did not parse kernel SASS')
    spec = dict(kernel_key='ood', semantic_compute_ops=operations, logical_bytes=logical, memory_instruction_bytes=width,
                serialized_memory_ops=0, grid_ctas=math.prod(launch['grid_dim']), threads_per_cta=math.prod(launch['block_dim']))
    spec['active_threads'] = spec['grid_ctas']*spec['threads_per_cta']
    if number in (18, 19):
        spec['warp_hmma_count'] = operations // 4096
    row = vprof.model(case, 'static', hardware, spec, section, dict(registers_per_thread=resources['num_regs'],
                      shared_bytes=resources['static_shared_bytes']+launch['dynamic_shared_bytes']))
    return dict(status='ok', predicted_cycles=row['predicted_cycles'], spec=spec)


def predict(case, document, hw, legacy_hw):
    from fast_profiler.stage1_summary import summarize_static_fallback
    from fast_profiler.vprof_v9 import predict_kernel

    kernels = document['kernels']
    number = int(case[4:6])
    if not kernels or (number not in (18, 19, 20) and len(kernels) != 1):
        raise ValueError(f'{case}: unexpected ROI launch count {len(kernels)}')
    kernel = kernels[0]
    if number <= 16 or number == 23:
        if case != kernel['name'].split('(')[0].removeprefix('void '):
            raise ValueError(f'{case}: unexpected native kernel {kernel["name"]}')
    launch, resources = kernel['launch'], kernel['resources']
    sass = '\n'.join(document['functions'][str(kernel['func_id'])]['sass'])
    if not kernel['dynamic_summary']['total_warp_insts'] or not kernel['dynamic_summary']['dynamic_data_available']:
        raise ValueError(f'{case}: missing Stage 1 counts')
    dynamic = predict_kernel(kernel, hw, l2_state='warm')
    loops = kernel['cfg_analysis']['persistent_queue_loops']
    if number == 23:
        if not loops or dynamic['status'] != 'unsupported' or dynamic['predicted_cycles'] is not None:
            raise ValueError('queue must be refused by the frozen predictor from SASS CFG')
    elif dynamic['status'] != 'ok' or not dynamic['predicted_cycles'] > 0:
        raise ValueError(f'{case}: unexpected result: {dynamic}')
    static = summarize_static_fallback(sass, dict(registers=resources['num_regs'], static_shared_bytes=resources['static_shared_bytes']),
                                       launch['grid_dim'], launch['block_dim'], launch['dynamic_shared_bytes'])
    return dict(domain=protocol.CASES[case], kernel_index=0, kernel_count=len(kernels), kernel_name=kernel['name'],
                window_kernels=[item['name'] for item in kernels], launch=launch, persistent_queue_loops=loops, v9=dynamic,
                v9_static=predict_kernel(static, hw, l2_state='warm'), v8_1=baseline(case,sass,launch,resources,legacy_hw,len(kernels)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true', help='verify pins and native SASS without using a GPU')
    args = parser.parse_args()
    started = time.monotonic()
    protocol.verify({**PINS, **protocol.LEGACY})
    audit_sass()
    if args.audit_only:
        return
    from fast_profiler._v9_calibration import load_hw_v9
    from fast_profiler.stage1_summary import run_stage1

    protocol.require_absent([protocol.MANIFEST, protocol.PREDICTIONS, protocol.GROUND, protocol.COMPARISON, protocol.REPORT])
    inputs, device = protocol.hashes(protocol.INPUTS), protocol.device()
    hw = load_hw_v9()
    legacy_hw = json.loads((protocol.ROOT / 'results/hw_params_4090_v7.json').read_text())
    env = protocol.environment(device['uuid'])
    rows = {}
    with tempfile.TemporaryDirectory() as temp:
        for case in protocol.CASES:
            print(f'Stage 1: {case}', flush=True)
            doc = run_stage1(protocol.command(case), Path(temp) / 'summary.json', profile_from_start=False, env=env)
            rows[case] = predict(case, doc, hw, legacy_hw)
    protocol.verify({**PINS, **protocol.LEGACY, **inputs})
    protocol.publish(protocol.PREDICTIONS, protocol.json_text(rows))
    manifest = dict(schema=1, frozen_commit='b5a7d4b', utc=datetime.now(timezone.utc).isoformat(), device=device,
                    frozen_files=PINS, legacy_files=protocol.LEGACY, workload_and_harness=inputs,
                    prediction_sha256=protocol.digest(protocol.PREDICTIONS), launch_policy='first_in_window',
                    prediction_wall_s=time.monotonic()-started)
    protocol.publish(protocol.MANIFEST, protocol.json_text(manifest))
    print(f'Freeze complete. Archive manifest SHA-256 independently: {protocol.digest(protocol.MANIFEST)}')


if __name__ == '__main__':
    main()
