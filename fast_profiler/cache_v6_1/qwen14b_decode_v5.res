
Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit
identifier = workloads/qwen14b_decode.cu 

Resource usage:
 Common:
  GLOBAL:0

Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit
identifier = workloads/qwen14b_decode.cu

Resource usage:
 Common:
  GLOBAL:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main30decode_attention_reduce_kernelEPKfS1_S1_Pfi:
  REG:38 STACK:0 SHARED:16 LOCAL:0 CONSTANT[0]:388 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main30decode_attention_splitk_kernelEPKfPK6__halfS4_PfS5_S5_ii:
  REG:35 STACK:0 SHARED:16 LOCAL:0 CONSTANT[0]:408 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main15silu_mul_kernelEPKfPf:
  REG:18 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:368 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main18rmsnorm_mlp_kernelEPKfPfPK6__half:
  REG:13 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:376 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main19rmsnorm_attn_kernelEPKfPfPK6__half:
  REG:13 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:376 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main14lm_head_kernelENS_12DeviceMatrixEPKfPf:
  REG:33 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main16down_proj_kernelENS_12DeviceMatrixEPKfPf:
  REG:33 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main19gate_up_proj_kernelENS_12DeviceMatrixEPKfPf:
  REG:33 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main13o_proj_kernelENS_12DeviceMatrixEPKfPf:
  REG:33 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main15qkv_proj_kernelENS_12DeviceMatrixEPKfPf:
  REG:33 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main18cache_flush_kernelEPKjmPy:
  REG:14 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:376 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__591ab55c_17_qwen14b_decode_cu_main16fill_half_kernelEP6__halfmS0_:
  REG:10 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:370 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin ptx code:
================
arch = sm_89
code version = [9,4]
host = linux
compile_size = 64bit
compressed
identifier = workloads/qwen14b_decode.cu
ptxasOptions =  --generate-line-info 
