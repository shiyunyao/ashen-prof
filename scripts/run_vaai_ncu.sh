#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || (${1:-} != '' && ${1:-} != --build-only) ]]; then
    echo "usage: $0 [--build-only]" >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LC_ALL=C
tools=${CUDA_HOME:-/usr/local/cuda-13.4}/bin
binary=workloads/vaai_workloads
cache=fast_profiler/cache_v7/vaai_workloads
mkdir -p "$(dirname "$cache")"
"$tools/nvcc" -O3 -std=c++17 -arch=sm_89 -lineinfo -Xptxas=-v "$binary.cu" -o "$binary"
"$tools/cuobjdump" -sass "$binary" > "$cache.sass"
"$tools/cuobjdump" -res-usage "$binary" > "$cache.res"
python3 workloads/generate_vaai_manifest.py --check
python3 scripts/parse_vaai_ncu.py --dry-run
if [[ ${1:-} == --build-only ]]; then exit 0; fi

root=results/evidence/vaai_ncu_raw
mkdir -p "$root"
run=$(mktemp -d "$root/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Raw evidence: %s\n' "$run"
nvidia-smi -q -i 0 > "$run/device.txt"
"$tools/nvcc" --version > "$run/toolchain.txt"
"$tools/ncu" --version >> "$run/toolchain.txt"
sha256sum "$binary" "$binary.cu" "$cache.sass" "$cache.res" workloads/vaai_manifest.json > "$run/sha256.txt"
metrics=$(python3 scripts/parse_vaai_ncu.py --metrics)
for workload in prefill_gemm l2_residency moe_routing paged_kv; do
    for variant in naive optimized; do
        key=${workload}_${variant}
        unset VAAI_OUTPUT_FILE
        if [[ $workload == paged_kv ]]; then export VAAI_OUTPUT_FILE="$PWD/$run/$key.f32"; fi
        printf 'Profiling %s\n' "$key"
        "$tools/ncu" --config-file 0 --profile-from-start off --replay-mode application \
            --cache-control none --clock-control none --metrics "$metrics" \
            --page raw --csv --print-units base --log-file "$run/$key.csv" \
            "$binary" "$workload" "$variant" profile | tee "$run/$key.stdout"
        grep -q '^validated=.* checksum=' "$run/$key.stdout"
    done
done
cmp "$run/paged_kv_naive.f32" "$run/paged_kv_optimized.f32"
python3 scripts/parse_vaai_ncu.py "$run"
