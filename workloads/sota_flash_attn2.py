#!/home/syy/miniconda3/envs/flash-attn/bin/python
import argparse

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    parser = argparse.ArgumentParser()
    shapes = {"s1024": (2, 1024), "s4096": (1, 4096), "s2048": (2, 2048)}
    parser.add_argument("shape", choices=shapes)
    parser.add_argument("mode", nargs="?", choices=("profile",))
    args = parser.parse_args()
    batch, length = shapes[args.shape]
    heads, width = 32, 128
    torch.manual_seed(90210)
    q = torch.randn(batch, heads, length, width, device="cuda", dtype=torch.float16) * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn_like(q) * 0.1

    def run(backend):
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    output = run(SDPBackend.FLASH_ATTENTION)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, reference, rtol=0.015, atol=0.003)
    checksum = output.float().sum().item()
    print(f"validated={output.numel()} checksum={checksum:.9g} shape={args.shape}", flush=True)
    for _ in range(3):
        run(SDPBackend.FLASH_ATTENTION)
    torch.cuda.synchronize()
    if args.mode == "profile":
        torch.cuda.cudart().cudaProfilerStart()
    run(SDPBackend.FLASH_ATTENTION)
    if args.mode == "profile":
        torch.cuda.cudart().cudaProfilerStop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
