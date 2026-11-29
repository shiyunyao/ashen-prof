# VAAI offline cycle model

Run `./scripts/reproduce_v7_0.sh` with Python 3.10+. The workload and variant identify rows, not model parameters. NCU counters are comparison outputs only. New model diagnostics are available as Python/CLI JSON and in the v7 comparison CSV; the legacy CLI CSV schema is unchanged.

`./scripts/run_v7_dse.sh` runs the offline multi-regime architecture sweeps and writes `dse_sensitivity.csv`, `dse_pareto.csv`, and `versatility_tax.csv`. DSE latency overrides are expressed in cycles and applied to the measured pointer-chase inputs; `l2_cache_mib` is converted to `l2_cache_bytes`. The normalized Pareto resource budget is an analytical proxy, not implementation PPA. See `results/V7_VAAI_REPORT.md` for generated results and limitations.

## Compute

Counts are warp instructions. Scale the MMA-containing loop by dynamic warp MMAs divided by the static MMAs in that loop. Count its prologue and epilogue once per launched warp. For peeled and unrolled scalar staging loops, `staged_loads_per_lane` specifies the tile payload per lane in each copy loop. The bulk and remainder path counts come from division by the SASS unroll factor. Without that descriptor the static body is an approximation. An `HMMA.16816` accounts for 4096 FLOPs, not 4096 SIMT instructions. Explicit counts for other MMA shapes still use the FP16/FP32 rate as a proxy, not a separate measurement.

For SIMT MAC loops, scale the shortest MAC loop by `FLOPs / (32 * 2 * static_MACs)` and, if it has no global accesses, estimate the enclosing staging work separately from payload bytes per warp request. This is an instruction-mix estimate, not a dynamic trace. Tax is `1 - (FP32 + MMA) / all_warp_instructions`.

Let `S = min(grid, SMs)`, `U = grid / (S * ceil(grid/S))`, and `W` be active warps per occupied SM, capped by registers, shared memory, warp slots and grid size. All bandwidths below are bytes/GPC cycle. Define `overlap(a,b) = max(a,b) + 0.25 * min(a,b)`, using the existing partial-overlap assumption, not a fitted coefficient.

- `T_tensor = H / (S * U * min(15.95172234 * tensor_throughput_scale / 128, W / 33.03222656))`. Both rate and dependent latency are read from the hardware profile.
- `A = max(INT/2, half_to_float, 2*SFU, FP32/4)`; `L = shared*bank_conflict + global`. `T_simt = max(non_tensor/4, overlap(A,L)) / (S*U)`. These are structural issue assumptions, not measured instruction-class throughputs.
- `C = overlap(T_simt,T_tensor)`. Compute regimes identify the longer pipe, not the presence of an opcode.

## Memory and CTA tails

- Evaluate the measured read spill curve at `72 * working_set_bytes / l2_cache_bytes` (reference MiB). Linearly interpolate the clamped DRAM/payload fractions; `h = 1 - spill`. This is warm repeated-access residency, not compulsory-miss or replacement simulation.
- `sector_bytes = payload * sector_amplification`. With temporal sector fill `q`, `L2_bytes = min(sector_bytes, payload/q)` and `DRAM_bytes = (1-h)*L2_bytes`. The default assumes no recovery of unused sector bytes. The tiled KV gather consumes all halves in each fetched sector before eviction, hence `q=1` even when the lanes of one instruction gather distinct sectors.
- `T_L2 = max(L2_bytes/B_L2, I)`, `I = L2_bytes/(S * B_L2/128)` (per-SM injection); `T_DRAM = DRAM_bytes/B_DRAM`. `B_L2` and `B_DRAM` are the resident and spilling read medians scaled by `device.l2_bandwidth_scale` and `device.theoretical_memory_bandwidth_gb_per_s/1008` respectively.
- `T_LSU = max(sectors/l1_sector_throughput, line_tags)/S`. By default four 32-byte sectors or one 128-byte line tag issue per SM cycle. Compute tag demand from the distinct lines in each weighted lane-address pattern. This is a wavefront approximation, not DRAM traffic.
- `lat = h*295.622 + (1-h)*613.634`; `raw = serialized_ops*lat`; `E = raw/max(1,W/4)`. For barrier-synchronized staging, the CTA-side drain bound is `D = cta_staged_load_rounds * lat * waves`; the rounds count synchronized global producers, not their individual loads.
- With `M = max(T_L2,T_DRAM,T_LSU)`, balanced service `B = max(C+D,T_L2,T_DRAM,T_LSU+E,critical_path) + 0.25*min(C,M)`.
- Skew is maximum work divided by mean work. For `Hc` hot CTAs, `s = min(SMs,Hc)`, `f = Hc*(skew-1)/grid` is their extra fraction of **total** work. Bulk service is `(1-f)*B`. Tail service is `max(f*max(L2_bytes/B_L2,T_DRAM), f*S/s*max(I,C,T_LSU), (skew-1)*ceil(Hc/s)*raw/max(1,warps_per_CTA/4))`. Thus the tail can use the released chip bandwidth but cannot inherit inactive SMs' injection capacity, compute or latency hiding. The explicit routing has `f = 56/256`, not `8/256` and not eight extra full waves.
- Add launch and wave switch overhead once: `4000 + 200*(waves-1)`. The gate checks order, not absolute error. In particular the sustained median L2 read roof need not be achieved uniformly by every kernel or launch.

## v8 concurrent tiles, async copies and barriers

The optional `concurrent_working_set_bytes` describes unique bytes across a wave on the reference device. Let `miss(size)` be one minus the measured warm-read hit curve. The DRAM estimate is the larger of `L2_bytes * miss(concurrent_bytes)` and `working_set_bytes * miss(working_set_bytes)`, capped at `L2_bytes`. The second term is the **warm-cache cross-launch spill floor**: it accounts for the full footprint spilling between repeated launches even when a concurrent wave fits. If the full footprint has a 100% warm L2 hit rate, the floor is zero; it does not charge a cold-cache compulsory miss. Without the descriptor, the original footprint calculation is unchanged. The generated wave geometry is fixed during single-knob hardware sweeps; a different CTA tile placement calls for a new descriptor.

Only a dynamic `LDGSTS` enables async overlap: the overlap coefficient is `0.25 / max(2, pipeline_stages)`. The same coefficient is used at each existing overlap site. Explicit synchronized load rounds retain precedence. Otherwise, for multi-warp CTAs with async copies or a nested strong wait, each dynamic `BAR` per launched warp costs `4 * (warps_per_cta - 1) / 4` cycles per wave. A nested non-tensor loop with a strong load, atomic or fence adds one L2 round trip per wave when a CTA barrier is present. This estimates one handoff, not the number of actual spin polls.

The v8.0 evaluation artifacts under `results/v8_0/` are frozen. Signed cycle and warp errors use the blind launch; signed DRAM byte errors and measured sector hit percentages use the deep launch. The modeled hit percentage is byte-derived. With instruction count `N` and cycles per instruction `s`, work is `delta(N) * mean(s)` and service is `delta(s) * mean(N)`. Their signed sum is the cycle residual; `cancelled_cycles` is the smaller absolute term when signs oppose and zero otherwise.

## v8.1 CFG tensor timing

Only the MMA-anchored CFG path changes. The scalar staged-copy descriptor continues to select the legacy estimator, including for the v7 prefill GEMM. For `K = S*U`, measure each term in elapsed GPC cycles:

- `issue = all_warp_instructions/(4*K)` at nominal hardware. HMMA and LDGSTS each consume one issue slot. The existing DSE overhead override scales integer, uniform and control work as before. Issue is a floor, not an additive cost.
- `scalar = (FP32_class/4 + 2*SFU + 16*FP64)/K`. These nominal service intervals divide the 32 warp lanes by 128, 16 and 2 lanes per SM respectively. The FMA bucket includes packed half instructions and conversions as proxies. `math = T_tensor + scalar` uses the existing measured HMMA rate and dependency cap.
- `LSU = (shared_only*bank_conflict + global + LDGSTS)/K`. The SASS pipe counter `shared` **already includes** LDGSTS. Split it into disjoint dynamic buckets before summing instructions; do not apply the ordinary shared-access conflict factor to async copies. No new memory traffic is implied.
- `independent = overlap((INT+uniform)*overhead/(2*K), LSU)` and `C = max(issue, overlap(math, independent))`, with the inherited on-chip overlap coefficient 0.25. Only the final compute/memory overlap uses `0.25/stages`. Stage depth leaves compute and barrier service unchanged.

**Evidence boundary.** NVIDIA's *Nsight Compute Profiling Guide*, section “Metrics Decoder / Physically-Allocated Units”, describes an SM subpartition as owning a warp scheduler and multiple execution units. Shared issue does not by itself establish that those units cannot execute previously issued instructions concurrently. Full addition of tensor and scalar service is the requested conservative contention scenario, not a measured AD102 mixed-pipe throughput. Neither the pure HMMA benchmark nor aggregate NCU pipe-active percentages identify that overlap. The existing 0.25 overlap rule is also a structural assumption; no coefficient was fit to these six cases.

Run `python3 scripts/run_v8_1_sota_eval.py` and `python3 -B scripts/check_v8_model.py`. The evaluator reads frozen v7/v8 predictions and writes only `results/v8_1/`. The comparison uses blind elapsed cycles (not Phase 1's deep-launch elapsed cycles) and decimal MB. For the two original CUTLASS shapes the modeled scalar service is 641 / 2,564 cycles; for the two Marlin shapes it is 3,268 / 3,268; for attention it is 46,080 / 321,024 (rounded). Marlin's barrier drain remains about 502 cycles per launch. The observed 9.77% / 10.31% barrier stalls are warp-sampling fractions, not additive elapsed time. No stall percentage enters the predictor.
