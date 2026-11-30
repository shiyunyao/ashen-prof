"""Single-window Triton workloads for sm_89; no autotuning in the window."""

import argparse
import hashlib
import json

import torch
import torch.nn.functional as functional
import triton
import triton.language as tl


@triton.jit
def ood_21_triton_fused_adamw(param, grad, moment, variance, new_param, new_moment, new_variance,
                             BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    gradient = tl.load(grad + offsets)
    first = 0.9 * tl.load(moment + offsets) + 0.1 * gradient
    second = 0.999 * tl.load(variance + offsets) + 0.001 * gradient * gradient
    update = (first / (1 - 0.9**8)) / (tl.sqrt(second / (1 - 0.999**8)) + 1e-8)
    tl.store(new_param + offsets, tl.load(param + offsets) * (1 - 0.001 * 0.01) - 0.001 * update)
    tl.store(new_moment + offsets, first)
    tl.store(new_variance + offsets, second)


@triton.jit
def ood_22_triton_fused_ce(logits, targets, losses, COLS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, TILE)
    maximum = -float('inf')
    total = 0.0
    for base in tl.static_range(0, COLS, TILE):
        values = tl.load(logits + row * COLS + base + lanes)
        next_max = tl.maximum(maximum, tl.max(values, 0))
        total = total * tl.exp(maximum - next_max) + tl.sum(tl.exp(values - next_max), 0)
        maximum = next_max
    target = tl.load(targets + row)
    tl.store(losses + row, tl.log(total) + maximum - tl.load(logits + row * COLS + target))


def adamw():
    size = 8 << 20
    param, grad, moment = (torch.randn(size, device='cuda') for _ in range(3))
    variance = torch.rand_like(param) + 0.01
    outputs = tuple(torch.empty_like(param) for _ in range(3))

    def launch():
        ood_21_triton_fused_adamw[(size // 1024,)](param, grad, moment, variance, *outputs, BLOCK_SIZE=1024)

    def reference():
        first = moment.mul(0.9).add(grad, alpha=0.1)
        second = variance.mul(0.999).addcmul(grad, grad, value=0.001)
        denom = (second / (1 - 0.999**8)).sqrt() + 1e-8
        updated = param.mul(1 - 0.001 * 0.01).addcdiv(first, denom, value=-0.001 / (1 - 0.9**8))
        return updated, first, second

    return launch, outputs, reference


def cross_entropy():
    rows, cols = 8192, 4096
    logits = torch.randn((rows, cols), device='cuda')
    targets = torch.randint(cols, (rows,), device='cuda')
    losses = torch.empty(rows, device='cuda')

    def launch():
        ood_22_triton_fused_ce[(rows,)](logits, targets, losses, cols, 1024)

    return launch, (losses,), lambda: (functional.cross_entropy(logits, targets, reduction='none'),)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=['ood_21_triton_fused_adamw', 'ood_22_triton_fused_ce'])
    case = parser.parse_args().case
    torch.manual_seed(8904)
    launch, outputs, reference = adamw() if case.endswith('adamw') else cross_entropy()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    launch()
    for output in outputs:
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
    digest = hashlib.sha256()
    for output, expected in zip(outputs, reference()):
        if not torch.allclose(output, expected, atol=2e-6, rtol=2e-5):
            raise ValueError(f'{case} differs from PyTorch reference')
        digest.update(output.cpu().numpy().tobytes())
    print(json.dumps(dict(case=case, domain='closed_modern', validated=True,
                          checksum_hex=digest.hexdigest(), kernel_ms=begin.elapsed_time(end))))


if __name__ == '__main__':
    main()
