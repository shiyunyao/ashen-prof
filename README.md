# RTX 4090 多保真度性能建模底座

面向 AI 体系结构探索的 **NVIDIA GeForce RTX 4090 (`sm_89`)** 双层性能建模与校准仓库。项目坚持**白盒物理机理建模**，拒绝黑盒拟合与算子特判，旨在为硬件-软件协同设计提供一套毫秒级粗筛 + 周期级精验的实验底座：

* **Tier 1（周期级仿真）：** 基于 NVBit Trace 与改造后的 Accel-Sim / GPGPU-Sim（含 `sm_89` 兼容层），用于局部微架构机理验证。
* **Tier 2（快速虚拟 Profiler）：** 位于 `fast_profiler/vprof.py` 的纯 CPU、无数值静态 SASS 机理模型。结合 Occupancy、128-SM 波次量化、单 Warp 32B Sector 访存合并度、32-Bank 冲突、Soft-Max 计算-访存重叠及 SASS 内循环关键路径，单模型全网 Profile 耗时 `< 25 ms`。

本仓库仅包含源码、实测真值证据以及冻结的 **v6.1** 离线回归数据集，**不包含**大体积模型权重、编译产物或 GB 级 NVBit Trace。

---

## 快速开始

### 1. 离线复现 v6.1 冻结回归（推荐）
离线回归不依赖 GPU、CUDA、NCU 或任何外部模型权重，仅需 **Python 3.10+**：

```bash
./scripts/reproduce_v6_1.sh

```

脚本会直接读取本地固化的真值表、硬件参数、SASS/资源缓存与 Manifest，重新生成 `results/v6_1/` 下的预测结果，并自动校验基础算子排序与 CPU 耗时门禁。

### 2. 离线复现 v7.0 VAAI

运行 `./scripts/reproduce_v7_0.sh`，可在 CPU 上复现四对 VAAI 内核的预测、NCU 误差与排序门禁，并生成敏感性、预算 Pareto 和 versatility-tax DSE 表；完整结果见 `results/v7_0/` 与 `results/V7_VAAI_REPORT.md`。独立运行 `./scripts/run_v7_dse.sh` 可重建三份 DSE CSV。该流程仅使用 Python 3.10+、硬件参数、Manifest 与固化 SASS/资源缓存，不调用 GPU、CUDA 或 NCU；`results/v6_1/` 仍由独立冻结回归维护。

### 3. 在 RTX 4090 真机编译 CUDA Harness

如需在本地 4090 宿主机上重新编译微基准与大语言模型 Decode Harness（需具备 `nvcc`）：

```bash
./scripts/build_cuda_artifacts.sh

```

脚本仅在源码同级目录生成被 `.gitignore` 忽略的可执行文件，不会自动运行负载，也不会改动任何系统级 CUDA 配置。

---

## 验证状态与能力边界

本仓库如实保留所有实测数据与已知局限，不通过修饰配置或隐藏失败用例换取“全绿”结果（完整实验记录见 `results/CALIBRATION_REPORT.md`）：

| 验证维度 | 当前状态 | 说明 |
| --- | --- | --- |
| **Tier 2 基础与盲测集排序** | **6 / 6 通过** | 覆盖 `vec_add`、`gemv`、`gemm_simt`、`rmsnorm` 及盲测算子 `transpose`、`softmax` |
| **Tier 2 大模型 Decode 端到端** | **误差 7.5% – 10.6%** | 零调参跨模型验证 Qwen2.5-7B / 14B（W4A16, Batch=1, SeqLen 512 & 4096），批量耗时 ~19 ms |
| **Tier 1 Accel-Sim 周期仿真** | **8 / 8 缩配跑通** | 在高并发访存/反量化算子上误差 `< 10%`，但受限于冷缓存与 `sm_89` 兼容层，**未宣称完全通过 Gate 2 全量门禁** |
| **真机采集环境约束** | **CUDA 13.4 / 未锁频** | 无 `sudo` 锁频权限，Boost 抖动与实测指针追逐延迟（DRAM ~613.6 cycles）均已记录于 `results/hw_params_4090.json` |

### 适用与不适用边界

* **当前舒适区：** Dense LLM 小 Batch Decode（W4A16 GEMV、FlashDecoding Split-K、RMSNorm）、访存合并度/Bank Conflict 敏感算子，以及动态 Shape 下的波次尾效应与硬件配比敏感性扫描。
* **版本边界：** v6.1 不含 Tensor Core 或 L2 容量模型。v7.0 使用实测 FP16/FP32 HMMA 吞吐与热读溢出曲线，不等价于任意精度 Tensor Core 或逐地址缓存仿真。

---

## 仓库结构

```text
fast_profiler/       通用 Tier 2 静态 Profiler (vprof.py) 与固化的 SASS/资源缓存
microbench/          L1/L2/DRAM/SMEM 指针追逐延迟微基准 CUDA 源码
workloads/           基础校准算子、Qwen2.5-7B/14B Decode Harness 与 Manifest
accel-sim/           Vendored Accel-Sim 源码及 SM89 配置与兼容层
results/v6_1/        冻结的基准真值输入与离线复现输出
results/v7_0/        VAAI 基准真值、预测与校验和
results/evidence/    原始 NCU 采集证据与历史迭代审计记录（仅供溯源，不参与回归）
scripts/             离线复现、CUDA 编译与校验入口脚本
docs/                实验协议与第三方代码修改说明

```

---

## 复现策略与第三方说明

* **产物隔离：** 编译生成的二进制文件、构建树、Python 字节码、运行日志及 NVBit Trace 均被忽略，保持仓库轻量。
* **离线独立性：** `fast_profiler/cache_v6_1/` 中固化了 `cuobjdump` 提取的 SASS 与寄存器/SMEM 资源文件，使离线回归完全解耦于 CUDA 工具链；仅在修改 CUDA Harness 或切换编译器版本时才需重新生成缓存。
* **Accel-Sim 快照：** `accel-sim/` 为本地修改后的源码快照，针对 Ada (`sm_89`) 所做的兼容层改动均已记录在 `docs/THIRD_PARTY.md` 中。
