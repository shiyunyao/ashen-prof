#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 -m py_compile fast_profiler/*.py scripts/*.py workloads/*.py
python3 workloads/generate_vaai_manifest.py --check
python3 scripts/check_qwen_dse.py
python3 scripts/parse_sota_deep_profile.py --check results/evidence/sota_deep_ncu_raw/20261129T144335Z
python3 workloads/generate_v8_sota_manifest.py --check
python3 workloads/generate_v8_heldout_manifest.py --check
python3 scripts/check_v8_model.py
python3 scripts/v8_upgrade_report.py --check
python3 scripts/analyze_v8_residual.py --check
python3 scripts/v8_1_upgrade_report.py --check
python3 scripts/check_isa_sm89.py
python3 scripts/audit_sm89_isa.py --check
python3 scripts/check_stage1_offline.py
python3 scripts/check_v9_model.py
python3 scripts/check_v9_ood_protocol.py
sampler_bin="$(mktemp /tmp/check_v9_sampler_ci.XXXXXX)"
trap 'rm -f "$sampler_bin"' EXIT
g++ -O2 -std=c++17 -Invbit_summary -I.sota_src/nvbit_1.8.2/core -I/usr/include scripts/check_v9_sampler.cpp -o "$sampler_bin"
"$sampler_bin"
rm -f "$sampler_bin"
trap - EXIT
for script in scripts/*.sh; do bash -n "$script"; done

if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git diff --check
fi

echo "repository checks passed"
