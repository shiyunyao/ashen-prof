
Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit
identifier = workloads/workloads.cu 

Resource usage:
 Common:
  GLOBAL:0

Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit
identifier = workloads/workloads.cu

Resource usage:
 Common:
  GLOBAL:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main14gemm_optimizedILi16EEEvPKfS2_PfiPy:
  REG:40 STACK:0 SHARED:2048 LOCAL:0 CONSTANT[0]:392 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main17softmax_optimizedEPKfPfiiPy:
  REG:39 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main13softmax_naiveEPKfPfiiPy:
  REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main19transpose_optimizedEPKfPfiPy:
  REG:18 STACK:0 SHARED:1088 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main15transpose_naiveEPKfPfiPy:
  REG:12 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main17rmsnorm_optimizedEPKfPfiifPy:
  REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:392 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main13rmsnorm_naiveEPKfPfiifPy:
  REG:39 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:392 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main10gemm_naiveEPKfS1_PfiPy:
  REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:392 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main14gemv_optimizedEPKfS1_PfiiPy:
  REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:392 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main10gemv_naiveEPKfS1_PfiiPy:
  REG:36 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:392 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main17vec_add_optimizedEPK6float4PS0_iPy:
  REG:14 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN41_GLOBAL__N__9fa6e59c_12_workloads_cu_main13vec_add_naiveEPKfPfiiPy:
  REG:12 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin ptx code:
================
arch = sm_89
code version = [9,4]
host = linux
compile_size = 64bit
compressed
identifier = workloads/workloads.cu
ptxasOptions =  --generate-line-info 
