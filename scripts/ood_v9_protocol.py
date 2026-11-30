"""Shared workload registry and file protocol. Contains no predictor or NCU code."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v9_0'
PREDICTIONS = OUT / 'ood_frozen_predictions.json'
MANIFEST = OUT / 'ood_freeze_manifest.json'
GROUND = OUT / 'ood_ncu_ground_truth.csv'
COMPARISON = OUT / 'ood_v9_vs_v8_1_results.csv'
REPORT = OUT / 'V9_GENERALIZATION_REPORT.md'
PYTHON = '/home/syy/miniconda3/envs/flash-attn/bin/python'
LEGACY = {'fast_profiler/vprof.py': '99c727cef789539e176145072fff8f745bd9d6d8c7a11bfbdc4397a03df5e82c',
          'results/hw_params_4090_v7.json': '5bc2a48237c5eb0e9f6fa8541fbfd85c6218745eb49260a228185193ea1ff030'}
INPUTS = ('workloads/ood_v9_suite', 'workloads/ood_v9_cutlass_imma', 'workloads/ood_v9_common.cuh',
          'workloads/ood_v9_suite.cu', 'workloads/ood_v9_cutlass_imma.cu', 'workloads/ood_v9_triton.py',
          'scripts/ood_v9_protocol.py', 'scripts/run_v9_ood_predict.py', 'scripts/run_v9_ood_ncu.py')
NAMES = ('stencil2d dw_conv2d implicit_gemm_conv2d hist_shared hist_global_hotspot blelloch_scan bitonic_sort '
         'csr_spmv_powerlaw random_gather_l2spill fp64_nbody sfu_blackscholes dp4a_gemm bf16_wmma_tallskinny '
         'reg_spill_local mandelbrot_div small_grid_latency cutlass_imma_rect cublas_rect_gemm cublas_batched_gemm '
         'cufft_1d triton_fused_adamw triton_fused_ce persistent_queue').split()
CASES = {f'ood_{number:02}_{name}': ('refusal' if number == 23 else 'closed_modern' if number >= 17 else
         'hard_irregular' if number in (5, 8, 9, 10, 14, 15, 16) else 'mainstream') for number, name in enumerate(NAMES, 1)}


def command(case):
    if case.startswith('ood_17_'):
        return [str(ROOT / INPUTS[1])]
    if case.startswith(('ood_21_', 'ood_22_')):
        return [PYTHON, str(ROOT / 'workloads/ood_v9_triton.py'), case]
    return [str(ROOT / INPUTS[0]), case]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(paths):
    return {path: digest(ROOT / path) for path in paths}


def verify(pins):
    for path, expected in pins.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f'freeze mismatch: {path}')


def gpu(field):
    return subprocess.check_output(['nvidia-smi', '-i', '0', f'--query-gpu={field}',
                                    '--format=csv,noheader,nounits'], text=True).strip()


def device():
    name, uuid, driver = gpu('name,uuid,driver_version').split(', ')
    if name != 'NVIDIA GeForce RTX 4090' or not uuid.startswith('GPU-'):
        raise ValueError(f'expected RTX 4090 on GPU 0: {name}, {uuid}')
    return dict(name=name, uuid=uuid, driver=driver)


def environment(uuid):
    if any(os.environ.get(key) for key in ('CUDA_INJECTION64_PATH', 'LD_PRELOAD')):
        raise ValueError('unset inherited CUDA_INJECTION64_PATH and LD_PRELOAD before starting')
    return dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE='1', LC_ALL='C',
                CUBLAS_WORKSPACE_CONFIG=':4096:8', PATH='/usr/local/cuda/bin:' + os.environ['PATH'])


def publish(path, text):
    """Publish complete file once. Hard link creation is atomic and cannot overwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8') as temporary:
        temporary.write(text)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)


def json_text(value):
    return json.dumps(value, indent=2, allow_nan=False) + '\n'


def require_absent(paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(f'refusing to replace blind-test evidence: {path}')
