#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LC_ALL=C
tools=/usr/local/cuda-13.4/bin
binary=microbench/v7_hw_bench
root=results/evidence/v7_microbench
mkdir -p "$root"
run=$(mktemp -d "$root/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Raw evidence: %s\n' "$run"
"$tools/nvcc" --version > "$run/toolchain.txt"
"$tools/ncu" --version >> "$run/toolchain.txt"
"$tools/nvcc" -O3 -arch=sm_89 -lineinfo -Xptxas=-v microbench/v7_hw_bench.cu -o "$binary" 2> "$run/build.log"
"$tools/cuobjdump" -sass "$binary" > "$run/sm89.sass"
grep -q 'HMMA\.16816\.F32' "$run/sm89.sass"
if command -v nvidia-smi >/dev/null; then nvidia-smi -i 0 -q > "$run/device.txt"; fi

collect() {
    local mode=$1 mib=$2 tag=$1 metrics=gpc__cycles_elapsed.max,gpu__time_duration.sum
    if [[ $mode == tensor || $mode == latency ]]; then
        metrics+=,sm__inst_executed_pipe_tensor.sum
    else
        tag+=_$mib
        metrics+=,dram__bytes.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct
    fi
    printf 'Measuring %s\n' "$tag"
    "$binary" "$mode" "$mib" > "$run/$tag.jsonl"
    "$tools/ncu" --config-file 0 --profile-from-start off --replay-mode application \
        --cache-control none --clock-control none --metrics "$metrics" --page raw \
        --csv --print-units base --log-file "$run/$tag.csv" "$binary" "$mode" "$mib" profile
}

collect tensor 0
collect latency 0
for mib in $(python3 scripts/parse_v7_hw_params.py --list-sizes); do
    collect read "$mib"
    collect rmw "$mib"
done
python3 scripts/parse_v7_hw_params.py "$run"
