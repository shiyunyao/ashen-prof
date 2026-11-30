import argparse
import hashlib
import json

import torch
import triton
import triton.language as tl


@triton.jit
def fused(left, right, bias, output, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(output + offsets, tl.load(left + offsets) * tl.load(right + offsets)
             + tl.maximum(tl.load(bias + offsets), 0.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['triton', 'torch_cublas'], required=True)
    mode = parser.parse_args().mode
    rng = torch.Generator().manual_seed(89)

    def tensor(shape, dtype):
        return torch.randn(shape, generator=rng, dtype=dtype, device='cpu').cuda()

    if mode == 'triton':
        size = 1 << 20
        left, right, bias = (tensor(size, torch.float32) for _ in range(3))
        output = torch.empty_like(left)

        def launch():
            fused[(size // 256,)](left, right, bias, output, 256)
    else:
        left, right = (tensor((1024, 1024), torch.float16) for _ in range(2))
        output = torch.empty_like(left)

        def launch():
            torch.matmul(left, right, out=output)

    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    launch()
    torch.cuda.synchronize()
    start.record()
    launch()
    stop.record()
    stop.synchronize()
    print(json.dumps(dict(mode=mode, kernel_ms=start.elapsed_time(stop),
                          checksum_hex=hashlib.sha256(output.cpu().numpy().tobytes()).hexdigest())))


if __name__ == '__main__':
    main()
