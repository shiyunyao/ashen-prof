#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# > 1 )) || [[ $# == 1 && $1 != --build-only ]]; then
  printf 'usage: %s [--build-only]\n' "$0" >&2; exit 2
fi

bash scripts/run_sota_blind_collection.sh --build-only
cache=fast_profiler/cache_sota_blind
symbol='_Z6MarlinILi256ELi4ELi8ELi8ELi4ELi8EEvPK4int4S2_PS0_S2_iiiPi'
grep -Eq "Function : ${symbol}$" "$cache/marlin.sass" || {
  echo 'Missing Marlin<256, 4, 8, 8, 4, 8> in sm_89 SASS' >&2; exit 1;
}
echo 'Verified held-out Marlin<256, 4, 8, 8, 4, 8>.'
if [[ ${1:-} == --build-only ]]; then exit 0; fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LC_ALL=C
flash_python=/home/syy/miniconda3/envs/flash-attn/bin/python
"$flash_python" -c 'import torch; assert torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 4090", "CUDA device 0 must be RTX 4090"'
python3 workloads/generate_v8_heldout_manifest.py --check
root=results/evidence/v8_heldout_ncu_raw
mkdir -p "$root"
run="$root/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run"
cp "$cache/provenance.txt" "$run/"
python3 scripts/run_v8_heldout_eval.py --dry-run | tee "$run/predictions.txt"
metrics=$(python3 scripts/parse_v8_heldout_ncu.py --metrics)
collect() {
  local name=$1
  shift
  /usr/local/cuda-13.4/bin/ncu --config-file 0 --profile-from-start off --replay-mode application \
    --cache-control none --clock-control none --page raw --csv --print-units base --print-kernel-base mangled \
    --metrics "$metrics" --log-file "$run/$name.csv" "$@" profile
}
collect cutlass_m4096 workloads/sota_cutlass_gemm m4096
collect marlin_b64 workloads/sota_marlin_w4a16 b64
collect flash_attn2_s2048 "$flash_python" workloads/sota_flash_attn2.py s2048
python3 scripts/parse_v8_heldout_ncu.py "$run"
python3 scripts/run_v8_heldout_eval.py
