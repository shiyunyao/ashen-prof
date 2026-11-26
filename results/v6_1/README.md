# Frozen v6.1 Dataset

This directory is the only active v6.1 data source for the Tier 2 offline
regression. The CSVs are split into measured inputs and derived predictions;
historical intermediate outputs are intentionally omitted from this release and
are not inputs to the frozen workflow:

- `qwen14b_ground_truth_ncu.csv`: measured Qwen2.5-14B Layer 0/LM-head truth.
- `qwen7b_ground_truth_ncu.csv`: measured Qwen2.5-7B Layer 0/LM-head truth.
- `ground_truth_ncu.csv`: measured six-workload basic-set truth.
- `qwen14b_fast_model.csv`, `qwen7b_fast_model.csv`, `fast_model_results.csv`:
  predictions regenerated from the frozen `vprof.py` and manifests.
- `offline_summary.csv`: Qwen end-to-end extrapolation summary.
- `manifest.json`: SHA-256 inventory and run metadata.

The measured CSVs retain links to the immutable raw evidence directories
`results/evidence/qwen14b_ncu_raw_v5/`, `results/evidence/qwen7b_ncu_raw/`, and
`results/evidence/ncu_raw_v2/`. These directories are retained outside this dataset
only because their paths are embedded in the original NCU CSV provenance.

Timing fields are deliberately excluded from regenerated CSVs because host
runtime measurements are nondeterministic. The model cycles and gate results
are deterministic; use the command's wall-clock time separately when
benchmarking the implementation.

Reproduce the dataset from the repository root with:

```bash
./scripts/reproduce_v6_1.sh
```

The script is intentionally offline: it does not invoke CUDA kernels, NCU,
Accel-Sim, external model downloads, or weight downloads. SASS/resource caches
are stored in `fast_profiler/cache_v6_1/`.
