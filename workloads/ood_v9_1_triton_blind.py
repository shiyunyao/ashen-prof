"""One warmup, one measured row-wise kernel, then a full PyTorch reference check."""

import argparse
import hashlib
import json

import torch
import torch.nn.functional as functional
import triton
import triton.language as tl


@triton.jit
def blind_04_triton_layernorm(source, weight, bias, output, COLS: tl.constexpr):
    lanes = tl.arange(0, COLS)
    offsets = tl.program_id(0) * COLS + lanes
    values = tl.load(source + offsets)
    centered = values - tl.sum(values, 0) / COLS
    normalized = centered * tl.rsqrt(tl.sum(centered * centered, 0) / COLS + 1e-5)
    tl.store(output + offsets, normalized * tl.load(weight + lanes) + tl.load(bias + lanes))


@triton.jit
def blind_05_triton_softmax(source, output, COLS: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * COLS + tl.arange(0, TILE)
    maximum = -float('inf')
    total = 0.0
    for base in tl.static_range(0, COLS, TILE):
        values = tl.load(source + offsets + base)
        updated = tl.maximum(maximum, tl.max(values, 0))
        total = total * tl.exp(maximum - updated) + tl.sum(tl.exp(values - updated), 0)
        maximum = updated
    for base in tl.static_range(0, COLS, TILE):
        values = tl.load(source + offsets + base)
        tl.store(output + offsets + base, tl.exp(values - maximum) / total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=['blind_04_triton_layernorm', 'blind_05_triton_softmax'])
    case = parser.parse_args().case
    if triton.__version__ != '3.6.0':
        raise RuntimeError(f'expected Triton 3.6.0, found {triton.__version__}')
    rows, cols = 8192, 2048
    torch.manual_seed(9108)
    source = torch.randn((rows, cols), device='cuda')
    output = torch.empty_like(source)
    if case.endswith('layernorm'):
        weight, bias = (torch.randn(cols, device='cuda') for _ in range(2))
        def launch():
            blind_04_triton_layernorm[(rows,)](source, weight, bias, output, cols)
        def reference():
            return functional.layer_norm(source, (cols,), weight, bias)
    else:
        def launch():
            blind_05_triton_softmax[(rows,)](source, output, cols, 256)
        def reference():
            return torch.softmax(source, dim=1)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    launch()
    output.fill_(float('nan'))
    torch.cuda.synchronize()
    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        begin.record()
        launch()
        end.record()
        end.synchronize()
    finally:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    torch.testing.assert_close(output, reference(), rtol=2e-5, atol=2e-6)
    print(json.dumps(dict(case=case, domain='closed_modern', validated=True,
                          checksum_hex=hashlib.sha256(output.cpu().numpy().tobytes()).hexdigest(),
                          kernel_ms=begin.elapsed_time(end)), allow_nan=False))


if __name__ == '__main__':
    main()
