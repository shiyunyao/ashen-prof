# Evidence Layout

This directory contains provenance for the checked-in regression dataset.

- `ncu_raw_v2/`, `qwen14b_ncu_raw_v5/`, and `qwen7b_ncu_raw/` are the raw NCU
  captures referenced by the canonical `results/v6_1/*_ground_truth_ncu.csv`
  files.
- `latency_bench.log` is the pointer-chasing measurement log referenced by
  `results/hw_params_4090.json`.
- `accelsim_results_v2.csv` summarizes the reduced Tier 1 runs. Its original
  simulator logs and trace payloads are not included in this release.

Large NVBit traces are intentionally not included in the repository. Their
inventory is retained in `trace_inventory_v5.log`; the trace payloads and
original simulator logs are intentionally outside this release.
