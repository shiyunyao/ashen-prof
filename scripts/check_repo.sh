#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 -m py_compile fast_profiler/vprof.py fast_profiler/vaai_dse.py scripts/reproduce_v6_1.py scripts/reproduce_v7_0.py \
  scripts/parse_v7_hw_params.py scripts/parse_vaai_ncu.py workloads/generate_vaai_manifest.py
python3 workloads/generate_vaai_manifest.py --check
python3 scripts/check_qwen_dse.py
for script in scripts/*.sh; do bash -n "$script"; done

if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git diff --check
fi

echo "repository checks passed"
