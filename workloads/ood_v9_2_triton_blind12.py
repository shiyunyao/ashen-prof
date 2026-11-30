"""Single-launch FP16 workloads; references run only after the profiling window."""

import argparse
import hashlib
import json

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rotate(src, dst, offset, cosval, sinval):
    first = tl.load(src + offset).to(tl.float32)
    second = tl.load(src + offset + 64).to(tl.float32)
    tl.store(dst + offset, first * cosval - second * sinval)
    tl.store(dst + offset + 64, second * cosval + first * sinval)


@triton.jit
def blind12_06_triton_fused_rope(query, key, cosine, sine, query_out, key_out):
    pair = tl.program_id(0) * 512 + tl.arange(0, 512)
    offset = pair // 64 * 128 + pair % 64
    table = pair % (1024 * 64)
    cosval, sinval = tl.load(cosine + table), tl.load(sine + table)
    _rotate(query, query_out, offset, cosval, sinval)
    _rotate(key, key_out, offset, cosval, sinval)


@triton.jit
def blind12_07_triton_fused_swiglu(gate, up, output):
    offset = tl.program_id(0) * 512 + tl.arange(0, 512)
    value = tl.load(gate + offset).to(tl.float32)
    sigmoid = tl.div_rn(1., 1. + libdevice.exp(-value))
    tl.store(output + offset, (value * sigmoid) * tl.load(up + offset).to(tl.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=[blind12_06_triton_fused_rope.__name__, blind12_07_triton_fused_swiglu.__name__])
    case = parser.parse_args().case
    if triton.__version__ != '3.6.0':
        raise RuntimeError('expected Triton 3.6.0')
    torch.manual_seed(9212)
    rope = case.endswith('rope')
    shape = (32, 32, 1024, 128) if rope else (4096, 8192)
    first, second = (torch.randn(shape, dtype=torch.float16, device='cuda') for _ in range(2))
    outputs = [torch.empty_like(first) for _ in range(2 if rope else 1)]
    if rope:
        angles = torch.outer(torch.arange(1024, device='cuda'), 10000. ** (-torch.arange(64, device='cuda') / 64))
        cosine, sine = angles.cos(), angles.sin()

        def launch():
            blind12_06_triton_fused_rope[(first.numel() // 1024,)](first, second, cosine, sine, *outputs, enable_fp_fusion=False)

        def validate():
            for src, dst in zip((first, second), outputs):
                left, right = src.float().chunk(2, dim=-1)
                expected = torch.cat((left*cosine - right*sine, right*cosine + left*sine), dim=-1)
                torch.testing.assert_close(dst, expected.half(), rtol=0, atol=0)
    else:
        def launch():
            blind12_07_triton_fused_swiglu[(first.numel() // 512,)](first, second, outputs[0], enable_fp_fusion=False)

        def validate():
            gate = first.float()
            expected = (gate * (1 + (-gate).exp()).reciprocal()) * second.float()
            torch.testing.assert_close(outputs[0], expected.half(), rtol=0, atol=0)

    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    launch()
    for dst in outputs:
        dst.fill_(float('nan'))
    torch.cuda.synchronize()
    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        begin.record()
        launch()
        end.record()
        end.synchronize()
    finally:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    validate()
    checksum = hashlib.sha256()
    for dst in outputs:
        checksum.update(memoryview(dst.cpu().numpy()).cast('B'))
    print(json.dumps(dict(case=case, domain='closed_modern', validated=True,
                          checksum_hex=checksum.hexdigest(), kernel_ms=begin.elapsed_time(end)), allow_nan=False))


if __name__ == '__main__':
    main()
