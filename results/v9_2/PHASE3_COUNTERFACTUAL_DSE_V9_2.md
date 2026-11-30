# Phase 3 Counterfactual DSE v9.2

Stage 1 runs once per family base; predictions are offline and NCU metrics are measured on GPU 0.

## Carveout

Base Stage 1 summary: `mem_carveout_0`.

| Variant | Pred cycles | NCU cycles | Signed Err % | Pred Δcyc | NCU Δcyc | Dir Match | Pred DRAM B | NCU DRAM B | Pred L2 B | NCU L2 B | Bottleneck |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|
| 0% | 100323.9 | 180250.4 | -44.34% | +0.0 | +0.0 | base | 0 | 0 | 12718144 | 12856000 | latency_exposed |
| 50% | 473043.4 | 516781.3 | -8.46% | +372719.5 | +336530.9 | yes | 0 | 0 | 201461824 | 201610944 | latency_exposed |
| 100% | 473043.4 | 517116.9 | -8.52% | +372719.5 | +336866.5 | yes | 0 | 0 | 201461824 | 201684832 | latency_exposed |

## Occupancy

Base Stage 1 summary: `occ_8cta`.

| Variant | Pred cycles | NCU cycles | Signed Err % | Pred Δcyc | NCU Δcyc | Dir Match | Pred DRAM B | NCU DRAM B | Pred L2 B | NCU L2 B | Bottleneck |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|
| 8 CTAs/SM | 37165.6 | 44011.5 | -15.55% | +0.0 | +0.0 | base | 0 | 128 | 557056 | 700224 | compute |
| 4 CTAs/SM | 37650.7 | 45094.0 | -16.51% | +485.1 | +1082.5 | yes | 0 | 128 | 557056 | 695648 | compute |
| 2 CTAs/SM | 45434.2 | 50323.8 | -9.72% | +8268.5 | +6312.3 | yes | 0 | 128 | 557056 | 664512 | compute |
| 1 CTAs/SM | 71504.3 | 82932.1 | -13.78% | +34338.6 | +38920.6 | yes | 0 | 128 | 557056 | 736736 | compute |

## Partial Wave

Base Stage 1 summary: `wave_256`.

| Variant | Pred cycles | NCU cycles | Signed Err % | Pred Δcyc | NCU Δcyc | Dir Match | Pred DRAM B | NCU DRAM B | Pred L2 B | NCU L2 B | Bottleneck |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|
| grid 255 | 11358.5 | 14634.6 | -22.39% | +0.0 | +0.0 | base | 0 | 128 | 138720 | 240640 | compute |
| grid 256 | 11358.5 | 14669.3 | -22.57% | +0.0 | +34.7 | flat | 0 | 128 | 139264 | 241760 | compute |
| grid 257 | 20296.6 | 24184.2 | -16.08% | +8938.0 | +9549.6 | yes | 0 | 128 | 139808 | 228096 | compute |

## L2 State

Base Stage 1 summary: `state_l2_warm_32m`.

| Variant | Pred cycles | NCU cycles | Signed Err % | Pred Δcyc | NCU Δcyc | Dir Match | Pred DRAM B | NCU DRAM B | Pred L2 B | NCU L2 B | Bottleneck |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|
| warm | 19565.8 | 26766.2 | -26.90% | +0.0 | +0.0 | base | 0 | 560000 | 34095104 | 34252352 | l2_bw |
| cold | 90538.4 | 121249.1 | -25.33% | +70972.6 | +94482.9 | yes | 33554432 | 39617920 | 34095104 | 34275328 | dram_bw |

## Summary

| Check | Prediction | NCU |
|---|---:|---:|
| Variant direction match | 8/8 (7 strict + 1 flat <1%; 4/4 families) | 8/8 |
| Carveout DRAM delta | 0 B | 0 B |
| Occupancy absolute cycle delta vs 8 CTAs/SM | Predicted | NCU |
| 8→4 CTAs/SM | 485.1 cyc | 1082.5 cyc |
| 8→2 CTAs/SM | 8268.5 cyc | 6312.3 cyc |
| 8→1 CTAs/SM | 34338.6 cyc | 38920.6 cyc |
