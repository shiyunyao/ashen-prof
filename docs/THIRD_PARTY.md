# Third-Party Components

## Accel-Sim

`accel-sim/` is a vendored Accel-Sim/GPGPU-Sim source snapshot. The source was
originally based on upstream commit `7ba54de` and contains the following local
changes for this project:

- recognize binary version `89` as an Ada/RTX 4090 trace;
- route `sm_89` trace instructions through the existing Ampere opcode map;
- add `gpu-simulator/configs/tested-cfgs/SM89_RTX4090/`.

This is a compatibility shim, not a complete Ada microarchitecture model.
Generated Accel-Sim builds, NVBit downloads, profiler counters, and simulator
logs are intentionally excluded from the repository.
