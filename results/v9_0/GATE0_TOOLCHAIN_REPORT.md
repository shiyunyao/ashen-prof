# Gate 0: NVBit 1.8.2 / CUDA 13.4 / sm_89

PASS

Ratios are instrumented / baseline. Wall time includes startup and JIT/cache effects.
CUTLASS compares its 16-sample checksum and does not expose CUDA event time.

| Target | Tool | Result | Kernels | Instructions | Wall ratio | Kernel ratio |
|---|---|---|---:|---:|---:|---:|
| custom | baseline | PASS | N/A | N/A | N/A | N/A |
| custom | instr_count_bb | PASS | 2 | 363008 | 1.7480 | 249.7500 |
| custom | opcode_hist | PASS | 2 | 342528 | 1.4754 | 328.8750 |
| cublas | baseline | PASS | N/A | N/A | N/A | N/A |
| cublas | instr_count_bb | PASS | 2 | 4042752 | 1.3988 | 54.3319 |
| cublas | opcode_hist | PASS | 2 | 4042752 | 1.4818 | 454.8630 |
| cutlass | baseline | PASS | N/A | N/A | N/A | N/A |
| cutlass | instr_count_bb | PASS | 5 | 7662080 | 2.2068 | N/A |
| cutlass | opcode_hist | PASS | 5 | 7662080 | 2.0786 | N/A |
| triton | baseline | PASS | N/A | N/A | N/A | N/A |
| triton | instr_count_bb | PASS | 2 | 688128 | 0.8281 | 17.6356 |
| triton | opcode_hist | PASS | 2 | 688128 | 0.7858 | 27.7957 |
| torch_cublas | baseline | PASS | N/A | N/A | N/A | N/A |
| torch_cublas | instr_count_bb | PASS | 2 | 4075520 | 1.1746 | 13.1453 |
| torch_cublas | opcode_hist | PASS | 2 | 4075520 | 1.1517 | 129.0076 |
