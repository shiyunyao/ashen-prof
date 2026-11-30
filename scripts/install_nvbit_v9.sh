#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/usr/local/cuda/bin:$PATH"
dest="$PWD/.sota_src/nvbit_1.8.2"
if [[ ! -d "$dest" ]]; then
    mkdir -p .sota_src
    stage=$(mktemp -d .sota_src/.nvbit.XXXXXX)
    trap 'rm -rf -- "$stage"' EXIT
    curl -fL --retry 3 https://github.com/NVlabs/NVBit/releases/download/v1.8.2/nvbit-Linux-x86_64-1.8.2.tar.bz2 -o "$stage/archive"
    mkdir "$stage/src"
    printf '%s  %s\n' fa2728c8921fdcb8e761fd62b2173a2492b47da3605f9ab9510e006772e48eee "$stage/archive" | sha256sum -c -
    tar -xjf "$stage/archive" --strip-components=1 -C "$stage/src"
    test -f "$stage/src/tools/CMakeLists.txt"
    mv "$stage/src" "$dest"
fi
cmake -S "$dest/tools" -B "$dest/build" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DNVBIT_TOOL_CUDA_ARCHITECTURES=89
cmake --build "$dest/build" --target instr_count_bb opcode_hist --parallel
