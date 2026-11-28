
Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit
identifier = workloads/vaai_workloads.cu 

Resource usage:
 Common:
  GLOBAL:0

Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit
identifier = workloads/vaai_workloads.cu

Resource usage:
 Common:
  GLOBAL:0
 Function paged_kv_optimized:
  REG:40 STACK:0 SHARED:21408 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function paged_kv_naive:
  REG:40 STACK:0 SHARED:21408 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function moe_routing_optimized:
  REG:38 STACK:0 SHARED:8200 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function moe_routing_naive:
  REG:38 STACK:0 SHARED:8200 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function l2_residency_optimized:
  REG:38 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:368 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function l2_residency_naive:
  REG:38 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:368 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function prefill_gemm_optimized:
  REG:48 STACK:0 SHARED:3072 LOCAL:0 CONSTANT[0]:376 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function prefill_gemm_naive:
  REG:40 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:376 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin ptx code:
================
arch = sm_89
code version = [9,4]
host = linux
compile_size = 64bit
compressed
identifier = workloads/vaai_workloads.cu
ptxasOptions = -v  --generate-line-info 
