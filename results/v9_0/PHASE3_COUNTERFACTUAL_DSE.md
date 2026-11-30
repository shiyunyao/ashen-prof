# Phase 3 Counterfactual DSE

NCU cycles and physical DRAM/L2 metrics on GPU 0; Stage 1 is run once per family base.

## Carveout

Base Stage 1 summary: `mem_carveout_0`.

| Variant | Predicted cycles | Predicted DRAM bytes | NCU cycles | NCU DRAM bytes | L2 hit |
|---|---:|---:|---:|---:|---:|
| 0% | 50867.5 | 3819 | 180012.3 | 0 | 99.61% |
| 50% | 538418.8 | 60442 | 516890.4 | 0 | 100.00% |
| 100% | 538418.8 | 60442 | 517215.1 | 0 | 100.00% |

## Occupancy

Base Stage 1 summary: `occ_8cta`.

| Variant | Predicted cycles | Predicted DRAM bytes | NCU cycles | NCU DRAM bytes | L2 hit |
|---|---:|---:|---:|---:|---:|
| 8 CTAs/SM | 37196.0 | 178 | 44032.0 | 128 | 99.70% |
| 4 CTAs/SM | 37237.4 | 178 | 45279.9 | 128 | 100.01% |
| 2 CTAs/SM | 37320.3 | 178 | 50282.6 | 128 | 96.55% |
| 1 CTAs/SM | 71532.4 | 178 | 83018.2 | 128 | 99.99% |

## Partial Wave

Base Stage 1 summary: `wave_256`.

| Variant | Predicted cycles | Predicted DRAM bytes | NCU cycles | NCU DRAM bytes | L2 hit |
|---|---:|---:|---:|---:|---:|
| grid 255 | 9330.1 | 42 | 14630.2 | 128 | 99.07% |
| grid 256 | 9330.1 | 42 | 14704.9 | 128 | 99.94% |
| grid 257 | 18267.9 | 42 | 24160.8 | 128 | 103.63% |

## L2 State

Base Stage 1 summary: `state_l2_warm_32m`.

| Variant | Predicted cycles | Predicted DRAM bytes | NCU cycles | NCU DRAM bytes | L2 hit |
|---|---:|---:|---:|---:|---:|
| warm | 42847.7 | 10233 | 27055.0 | 530560 | 100.00% |
| cold | 113312.2 | 34095104 | 117851.7 | 39661312 | 2.11% |
