# Phase 4: frozen v9 out-of-distribution evaluation

Use the same checkout, CUDA libraries, Python environment and physical GPU for both steps. Do not rebuild, edit inputs or inspect OOD NCU observations between steps. A freeze is write-once; keep its manifest digest outside the experiment directory so replacing both JSON files can be detected. The SHA is an integrity check, not a trusted timestamp or signature.

From the repository root, build and run the GPU-independent checks:

```bash
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -lineinfo workloads/ood_v9_suite.cu -lcublas -lcufft -o workloads/ood_v9_suite
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -lineinfo --expt-relaxed-constexpr -diag-suppress=1444 -Xcompiler=-Wno-deprecated-declarations -I.sota_src/cutlass/include workloads/ood_v9_cutlass_imma.cu -o workloads/ood_v9_cutlass_imma
python3 scripts/run_v9_ood_predict.py --audit-only
python3 scripts/check_v9_ood_protocol.py
```

On GPU 0 (RTX 4090, NVBit and NCU counters enabled), run:

```bash
python3 scripts/run_v9_ood_predict.py
# Archive the printed manifest digest independently before continuing.
python3 scripts/run_v9_ood_ncu.py --manifest-sha256 <archived-64-hex-digest>
```

Step 1 verifies the frozen model and tool before importing them. Native and Triton targets warm up once, then execute one target operation inside the profiler window. Stage 1 must exit successfully for every case. For a library operation launching multiple kernels, the freeze records the ordered names and selects index zero. The frozen static v9 prediction uses only SASS, resources and launch dimensions. v8.1 uses predeclared source-level semantic anchors where available; missing cases have a reason and a null estimate. Coverage is reported rather than filling these gaps with Stage 1 counts.

Step 2 verifies both JSONs and the exact binaries, workload sources and harness before starting NCU. It records clean CUDA event timing and numerical validation independently of NCU. It uses application replay, warm caches, uncontrolled clocks and only launch zero, checking the symbol and dimensions against Stage 1. A missing/duplicate counter, numerical failure or changed freeze aborts the run; no partial run is scored. Outputs are under `results/v9_0/`. SMI snapshots are not in-kernel clocks. Multiple-kernel event durations cover the entire operation and must not be compared to first-kernel NCU duration.

The three disjoint accuracy domains are the nine custom mainstream workloads, seven hard/irregular workloads, and six library/compiler workloads (17–22). Case 23 is a separate refusal test. Native validation uses deterministic CPU spot references, full histogram counts and full queue verification; Triton checks complete tensors. The requested runtime budget is a GPU-host measurement, not an assumption about NCU replay or NVBit overhead.
