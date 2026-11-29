#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

build_only=false
if [[ ${1:-} == --build-only ]]; then build_only=true; elif [[ $# -ne 0 ]]; then
  printf 'usage: %s [--build-only]\n' "$0" >&2; exit 2
fi

cuda=/usr/local/cuda-13.4/bin
python=/home/syy/miniconda3/envs/flash-attn/bin/python
torch_lib=/home/syy/miniconda3/envs/flash-attn/lib/python3.10/site-packages/torch/lib/libtorch_cuda.so
cache=fast_profiler/cache_sota_blind
verify_source() {
  local repo=$1 expected=$2 actual changes
  actual=$(git -C "$repo" rev-parse HEAD) || return 1
  if [[ $actual != "$expected" ]]; then
    printf '%s: expected HEAD %s, found %s\n' "$repo" "$expected" "$actual" >&2
    return 1
  fi
  changes=$(git -C "$repo" status --porcelain --untracked-files=all --ignore-submodules=none) || return 1
  if [[ -n $changes ]]; then
    printf '%s: dirty source tree:\n%s\n' "$repo" "$changes" >&2
    return 1
  fi
  printf '%s\n' "$actual"
}
cutlass_sha=$(verify_source .sota_src/cutlass bf9da7b76c766d7ee7d536afc77880a4ef1f1156)
marlin_sha=$(verify_source .sota_src/marlin 1f25790bdd49fba53106164a24666dade68d7c90)
mkdir -p "$cache"
if ! "$cuda/nvcc" -O3 -std=c++17 -arch=sm_89 -lineinfo -I.sota_src/cutlass/include \
  workloads/sota_cutlass_gemm.cu -o workloads/sota_cutlass_gemm > "$cache/cutlass_build.log" 2>&1; then
  cat "$cache/cutlass_build.log" >&2; exit 1
fi
if ! "$cuda/nvcc" -O3 -std=c++17 -arch=sm_89 -lineinfo --expt-relaxed-constexpr \
  workloads/sota_marlin_w4a16.cu -o workloads/sota_marlin_w4a16 > "$cache/marlin_build.log" 2>&1; then
  cat "$cache/marlin_build.log" >&2; exit 1
fi

"$cuda/cuobjdump" --dump-sass workloads/sota_cutlass_gemm > "$cache/cutlass.sass"
"$cuda/cuobjdump" --dump-resource-usage workloads/sota_cutlass_gemm > "$cache/cutlass.res"
"$cuda/cuobjdump" --dump-sass workloads/sota_marlin_w4a16 > "$cache/marlin.sass"
"$cuda/cuobjdump" --dump-resource-usage workloads/sota_marlin_w4a16 > "$cache/marlin.res"
for name in cutlass marlin; do
  grep -q 'HMMA' "$cache/$name.sass" || { echo "$name SASS has no HMMA" >&2; exit 1; }
  grep -q 'LDGSTS' "$cache/$name.sass" || { echo "$name SASS has no LDGSTS" >&2; exit 1; }
done

"$python" -c 'import torch; print("PyTorch", torch.__version__)' > "$cache/provenance.txt"
printf 'CUTLASS_SHA=%s\nCUTLASS_TREE_CLEAN=true\n' "$cutlass_sha" >> "$cache/provenance.txt"
printf 'MARLIN_SHA=%s\nMARLIN_TREE_CLEAN=true\n' "$marlin_sha" >> "$cache/provenance.txt"

extract_flash() {
  local arch=sm_86 prefix="$cache/flash_attn2" selected kernel
  local traits='_ZN13pytorch_flash16flash_fwd_kernelI23Flash_fwd_kernel_traitsILi128ELi64ELi64ELi4ELb0ELb0EN7cutlass6half_tE'
  local flags='ELb0ELb1ELb0ELb0ELb1ELb1ELb0ELb0EEEvNS_16Flash_fwd_paramsE'
  selected=$("$cuda/cuobjdump" --list-text "$torch_lib" | sed -nE \
    "s/^SASS text section [0-9]+ : x-(${traits}[^.]*${flags})\\.${arch}\\.elf\\.bin$/\\1/p")
  if [[ -z $selected || $selected == *$'\n'* ]]; then
    echo "expected exactly one $arch FP16 causal FlashAttention dispatch symbol" >&2; return 1
  fi
  kernel=$(c++filt "$selected")
  printf 'kernel=%s\nsymbol=%s\nsass_arch=%s\n' "$kernel" "$selected" "$arch" > "$prefix.symbol"
  "$cuda/cuobjdump" --dump-sass --gpu-architecture "$arch" --function "$selected" "$torch_lib" > "$prefix.sass" 2> "$prefix.cuobjdump.log"
  "$cuda/cuobjdump" --dump-resource-usage --gpu-architecture "$arch" --function "$selected" "$torch_lib" > "$prefix.res" 2>> "$prefix.cuobjdump.log"
  [[ $(grep -c 'Function :' "$prefix.sass") -eq 1 ]] || { echo 'Flash SASS cache is not one exact kernel' >&2; return 1; }
  [[ $(grep -c '^ Function ' "$prefix.res") -eq 1 ]] || { echo 'Flash resource cache is not one exact kernel' >&2; return 1; }
}

extract_flash
if [[ $build_only == true ]]; then
  echo 'Build-only passed: CUTLASS/Marlin compile, HMMA+LDGSTS verified, FlashAttention symbol extracted.'
  exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LC_ALL=C
root=results/evidence/sota_blind_ncu_raw
mkdir -p "$root"
run="$root/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run"
cp "$cache/provenance.txt" "$run/provenance.txt"
"$cuda/nvcc" --version > "$run/toolchain.txt"
"$cuda/ncu" --version >> "$run/toolchain.txt"
"$python" -c 'import torch; print("PyTorch", torch.__version__)' >> "$run/provenance.txt"

metrics=gpc__cycles_elapsed.max,gpu__time_duration.sum,sm__inst_executed_pipe_tensor.sum,sm__inst_executed.sum,smsp__thread_inst_executed.sum,dram__bytes.sum,lts__t_bytes.sum,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct
collect_binary() {
  local case=$1 binary=$2 shape=$3
  "$cuda/ncu" --config-file 0 --profile-from-start off --replay-mode application \
    --cache-control none --clock-control none --page raw --csv --print-units base \
    --metrics "$metrics" --log-file "$run/$case.csv" "$binary" "$shape" profile
}
collect_binary cutlass_m1024 workloads/sota_cutlass_gemm m1024
collect_binary cutlass_m2048 workloads/sota_cutlass_gemm m2048
collect_binary marlin_b1 workloads/sota_marlin_w4a16 b1
collect_binary marlin_b16 workloads/sota_marlin_w4a16 b16
for shape in s1024 s4096; do
  case="flash_attn2_$shape"
  "$cuda/ncu" --config-file 0 --profile-from-start off --replay-mode application \
    --cache-control none --clock-control none --page raw --csv --print-units base \
    --metrics "$metrics" --log-file "$run/$case.csv" "$python" workloads/sota_flash_attn2.py "$shape" profile
  for extension in sass res symbol; do
    cp "$cache/flash_attn2.$extension" "$cache/$case.$extension"
  done
done
"$python" scripts/parse_sota_ncu.py "$run"
printf 'Raw NCU evidence: %s\n' "$run"
