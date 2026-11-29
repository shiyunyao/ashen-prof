#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LC_ALL=C

cutlass=workloads/sota_cutlass_gemm
marlin=workloads/sota_marlin_w4a16
flash_python=/home/syy/miniconda3/envs/flash-attn/bin/python
if [[ ! -x $cutlass || ! -x $marlin ]]; then
  bash scripts/run_sota_blind_collection.sh --build-only
fi
metrics=$(python3 scripts/parse_sota_deep_profile.py --metrics)
root=results/evidence/sota_deep_ncu_raw
mkdir -p "$root"
run="$root/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run"
collect() {
  local name=$1
  shift
  printf 'Profiling %s -> %s/%s.csv\n' "$name" "$run" "$name"
  /usr/local/cuda-13.4/bin/ncu --config-file 0 --profile-from-start off --replay-mode application \
    --cache-control none --clock-control none --page raw --csv --print-units base \
    --metrics "$metrics" --log-file "$run/$name.csv" "$@" profile
}
for shape in m1024 m2048; do collect "cutlass_$shape" "$cutlass" "$shape"; done
for shape in b1 b16; do collect "marlin_$shape" "$marlin" "$shape"; done
for shape in s1024 s4096; do
  collect "flash_attn2_$shape" "$flash_python" workloads/sota_flash_attn2.py "$shape"
done
python3 scripts/parse_sota_deep_profile.py "$run"
