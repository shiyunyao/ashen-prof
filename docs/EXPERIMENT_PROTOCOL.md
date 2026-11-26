
# 实验协议（历史记录）

> 本文记录实验设计、采集约束和验收门禁，不是当前发布目录的完整文件清单。
> 当前可复现入口、目录结构和发布边界以仓库根目录 `README.md` 及
> `results/v6_1/README.md` 为准；历史中间产物和原始 Trace 不随当前发布同步。

# 自主 Agent 执行指南：RTX 4090 多保真度微架构建模与校准

## 0. 任务目标与角色设定
你是一名资深的计算机体系结构与 GPU 系统工程师。你的任务是在本地的 **NVIDIA RTX 4090（Ada Lovelace 架构，`sm_89`）** 服务器上，构建并校准一套**双层微架构建模与分析流水线**：
1. **Tier 1（周期精确模型）：** 基于 NVBit SASS Tracer + Accel-Sim（GPGPU-Sim 4.x），并与真实 RTX 4090 硬件计数器（`ncu`）完成误差校准。
2. **Tier 2（快速虚拟 Profile 模型）：** 基于 Python/C++ 构建轻量级、去数值化（Value-less）的解析/区间虚拟 Profiler，无需运行真实 GPU 即可在毫秒级预测算子周期数与瓶颈，并与 Tier 1 及真实硬件完成交叉校准。

---

## 1. 全局护栏与操作红线（必须严格遵守）
1. **单卡隔离：** 执行前先运行 `nvidia-smi`，挑选一张显存占用 `< 500 MiB` 的空闲 RTX 4090，全程绑定该卡（如 `export CUDA_VISIBLE_DEVICES=0`），严禁干扰服务器上其他正在运行的进程。
2. **磁盘空间保护：** NVBit 录制的 SASS Trace 极易膨胀至数十 GB。录制前必须检查 `df -h`，严格控制测试算子的输入规模，并设置 `KERNEL_END=5`（或指定特定 Kernel ID），确保所有 Trace 文件总大小 **小于 2 GB**。
3. **非破坏性环境：** 严禁修改系统级 CUDA 安装。所有代码、编译产物和日志必须隔离在专用目录 `./rtx4090_modeling/` 下；如需 Python 依赖，请使用独立虚拟环境。
4. **严禁编造数据：** 最终报告中的每一个延迟、周期数、命中率和误差指标，都必须来自 `./rtx4090_modeling/results/` 下真实命令的输出日志。
5. **权限不足平滑降级：** 如果当前环境没有 `sudo` 权限，或 `ncu` 报 `ERR_NVGPUCTRPERM` 错误，**不要卡死或反复重试**。记录权限状态，立即降级使用 `cudaEvent` + Kernel 内部 `clock64()` 采集物理真值周期，继续后续流程。

---

## 2. 目标工作目录结构
请在 `./rtx4090_modeling/` 下创建并维护以下目录结构：
```text
rtx4090_modeling/
├── env_check.log               # Phase 0：软硬件环境审计日志
├── microbench/                 # Phase 1：指针追逐延迟与吞吐 CUDA 微基准
├── workloads/                  # Phase 1：4 类代表性算子（含 Naive/Optimized 双版本）
├── accel-sim/                  # Phase 2：NVBit + Accel-Sim 源码编译与 SM89_RTX4090 配置
├── traces/                     # Phase 2：受限大小的 SASS Trace（总大小 < 2 GB）
├── fast_profiler/              # Phase 3：去数值化快速虚拟 Profiler
└── results/
    ├── hw_params_4090.json     # 实测 4090 物理参数（延迟、频率、L2/GDDR6X 规格）
    ├── ground_truth_ncu.csv    # 4090 真机性能指标
    ├── accelsim_results.csv    # Tier 1 周期精确模型输出
    ├── fast_model_results.csv  # Tier 2 快速虚拟模型输出
    └── CALIBRATION_REPORT.md   # 最终三方对比、误差分析与排序一致性报告
```
---

## 3. 分阶段执行步骤

### Phase 0：环境审计

**任务：**

1. 检查并将以下信息记录到 `env_check.log`：
* `nvidia-smi`（确认 RTX 4090 型号、驱动版本及空闲 GPU 编号）
* `nvcc --version`、`gcc --version`、`g++ --version`、`ncu --version`
* `df -h .`（确认剩余磁盘空间 >= 20 GB）
* 测试 `sudo -n true` 是否可用（用于后续锁频与 `ncu` 采样）。


2. 检查 `gcc/g++` 版本（GPGPU-Sim 推荐 9~11 版本）。若系统为 `g++ >= 12`，提前记录并在后续编译出错时切换兼容版本或调整编译参数。

**验收门禁（Gate 0）：** 生成 `env_check.log`，确认存在空闲 RTX 4090 且 CUDA 12.x 可用。

---

### Phase 1（第一步）：硬件微基准测试与物理真值采集

**目标：** 实测 RTX 4090 的精确微架构物理参数，并收集一组校准算子的真机性能基准。

**任务：**

1. **微基准测试（`microbench/`）：**
* 编写并编译（`nvcc -O3 -arch=sm_89`）**指针追逐（Pointer-Chasing）CUDA 微基准** `latency_bench.cu`，利用单线程/单 Warp 和 `clock64()` 精确测量以下存储层次的访问周期数：
* **L1 Cache**（测试数组大小：32 KB）
* **L2 Cache**（测试数组大小：8 MB，完全落入 4090 的 72 MB 大 L2 内）
* **GDDR6X 显存**（测试数组大小：256 MB，大步长绕过 L2）
* **Shared Memory**（无 Bank Conflict 访问延迟）


* 将实测延迟与硬件规格（128 SM、72 MB L2、384-bit 位宽、1008 GB/s 峰值带宽）写入 `results/hw_params_4090.json`。


2. **构建校准算子集（`workloads/`）：**
* 实现 4 个小型确定性 CUDA 算子（编译参数 `-O3 -arch=sm_89 -lineinfo`），每个算子提供 **2 个版本（Naive 朴素版 vs. Optimized 优化版）**，用于验证模拟器的**性能排序准确性**：
1. `vec_add`（访存受限：非合并跨步访存 vs. 合并向量化访存）
2. `gemv`（类 Decode 访存受限：朴素版 vs. `float4` 向量化 + Warp Shuffle 归约）
3. `gemm_simt`（计算/SMEM 受限：朴素版 vs. Shared Memory 分块版，矩阵维度控制在如 `256×256×256` 以保证模拟速度）
4. `rmsnorm`（LLM 典型算子：两遍扫描朴素版 vs. 融合 Warp 归约版）


* 确保每个算子在 4090 上的单次执行时间在 **5 µs ~ 200 µs** 之间，避免周期模拟耗时过长。


3. **真机物理真值采集：**
* 若有 `sudo` 权限：先锁定核心频率（`sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 2520,2520`），运行 `ncu` 采集以下指标：
* `gpc__cycles_elapsed.max`（总周期数）
* `sm__inst_executed.sum`（总执行指令数）
* `l1tex__t_sector_hit_rate.pct`（L1 命中率）
* `lts__t_sector_hit_rate.pct`（L2 命中率）
* `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`（长记分牌阻塞）
* `smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct`（计算流水线阻塞）


* 采集完毕立即解锁频率（`sudo nvidia-smi -rgc`）。
* 同时对所有算子记录 `cudaEvent` 耗时与 `clock64()` 周期数作为交叉验证/无权限降级备份。
* 将结果汇总至 `results/ground_truth_ncu.csv`。



**验收门禁（Gate 1）：** `hw_params_4090.json` 与 `ground_truth_ncu.csv` 数据完整且物理合理（例如：L1 约 30~40 cycles，L2 约 200~300 cycles，GDDR6X 约 400~600 cycles；4 组算子的优化版均明显快于朴素版）。

---

### Phase 2（第二步）：Tier 1 周期精确模型搭建与校准（NVBit + Accel-Sim）

**目标：** 编译 Accel-Sim，录制 4090 的 SASS Trace，配置 `SM89_RTX4090` 并与 Phase 1 的物理真值对齐。

**任务：**

1. **编译 NVBit Tracer 与 Accel-Sim：**
* 克隆 `https://github.com/accel-sim/accel-sim-framework.git` 到 `accel-sim/`。
* 编译 `util/tracer_nvbit`（若默认脚本拉取的 NVBit 版本过旧不支持 CUDA 12/`sm_89`，请从 GitHub `NVlabs/NVBit` 获取最新 Release 替换后再编译 `tracer_tool.so`）。
* 编译 `gpu-simulator`（`source setup_environment.sh && make -j$(nproc)`）。


2. **录制受限大小的 SASS Trace：**
* 使用 `LD_PRELOAD=.../tracer_tool.so` 配合 `KERNEL_END=2` 运行 4 个算子程序。
* 将生成的 Trace 归档至 `traces/<workload_name>/`，检查确认总磁盘占用 `< 2 GB`。


3. **编写 `SM89_RTX4090` 配置文件：**
* 复制 `gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070` 为 `SM89_RTX4090`。
* 根据 4090 真实规格与 Phase 1 实测数据修改 `gpgpusim.config`：
* **核心规模：** 128 SM（`-gpgpu_n_clusters 64`，`-gpgpu_n_cores_per_cluster 2`）
* **时钟域：** 与锁频值对齐（如 `2520.0:2520.0:2520.0:1313.0`）
* **显存与 72 MB 大 L2：** 12 个显存控制器（`-gpgpu_n_mem 12`），24 个 L2 Sub-partition，调整 Set/Assoc 参数使 L2 总容量精确等于 **72 MB**
* **延迟注入：** 将 `hw_params_4090.json` 中实测的 L1、SMEM、L2 和 DRAM 延迟填入对应参数。




4. **运行模拟并处理 `sm_89` 指令兼容：**
* 使用 `accel-sim.out` 跑通全部 8 个算子变体的 Trace。
* 若遇到未识别的 Ada（`sm_89`）SASS 操作码报错，定位 `gpu-simulator/ISA_Def/` 下对应的指令映射头文件，将该操作码映射到对应的功能单元后重新编译运行。


5. **校准与记录：**
* 提取 `gpu_tot_sim_cycle`、`gpu_tot_sim_insn`、`L1D_total_cache_miss_rate`、`L2_total_cache_miss_rate` 保存至 `results/accelsim_results.csv`。
* 若周期误差超过 15%，微调 L2 地址映射策略（`-gpgpu_mem_addr_mapping`）和访存延迟参数进行迭代校准。



**验收门禁（Gate 2）：**

* 全部 8 个算子变体模拟运行无崩溃。
* 模拟指令数与 `ncu` 实测指令数误差在 **±5%** 以内。
* **100% 性能排序一致**（4 组算子均正确预测 Optimized 周期数 < Naive 周期数）。
* 相对 4090 真机的几何平均周期误差 **< 15%**（若个别算子误差略高，需在报告中说明具体微架构原因）。

---

### Phase 3（第三步）：Tier 2 快速虚拟 Profile 模型搭建（去数值化代理模型）

**目标：** 构建一个纯 CPU 运行的快速虚拟 Profiler（`fast_profiler/vprof.py`），无需运行 GPU 或逐周期模拟，在 **单算子 < 100 ms** 内预测 RTX 4090 的周期数与瓶颈。

**设计规范：**

1. **输入：**
* 编译产物的 SASS 反汇编（`cuobjdump -sass <binary>`）或 PTX，配合启动配置 `(gridDim, blockDim, regs_per_thread, smem_per_block)`。
* `results/hw_params_4090.json`（Phase 1 校准后的硬件参数）。


2. **核心建模逻辑（去数值化区间/解析模型）：**
* **占用率与 Wave 量化（Occupancy & Wave Quantization）：** 根据每 SM 寄存器数（64K 32-bit regs）、SMEM 容量（100 KB）和最大 Warp 数（48/SM）计算单 SM 驻留 CTA 数，并计算 128 SM 上的执行波次：`ceil(num_CTAs / (128 * CTAs_per_SM))`。
* **静态 SASS 指令解析：** 解析基本块/循环中的 SASS 指令，分类统计计算指令（FP32/INT/SFU/Tensor）、共享内存访存（`LDS`/`STS`）、全局访存（`LDG`/`STG`）和同步指令（`BAR`）。
* **区间周期估算（Roofline + 延迟隐藏模型）：**
* 计算周期 = `总计算指令数 / (发射宽度 × 活跃 SM 利用率)`
* 访存周期 = `max(总访存字节数 / 有效带宽, 暴露的访存延迟周期 / Warp 延迟隐藏系数)`
* 结合校准后的计算-访存重叠系数（Overlap Factor）合成单 Wave 周期与总周期，并输出主导瓶颈判定（Compute-bound / Memory-bound / Latency-bound）。




3. **验证与记录：**
* 在全部 8 个算子变体上运行 `vprof.py`。
* 记录 `vprof.py` 自身的 CPU 运行耗时（毫秒）。
* 将预测结果保存至 `results/fast_model_results.csv`。



**验收门禁（Gate 3）：**

* `vprof.py` 在 CPU 上单算子分析耗时 **< 100 ms**。
* 在 4 组 Naive vs. Optimized 对比中实现 **100% 性能排序一致**。
* 预测的优化加速比与 RTX 4090 真机实测加速比误差在 **±20%** 以内。

---

### Phase 4：生成最终校准报告

生成 `results/CALIBRATION_REPORT.md`，必须包含以下内容：

1. **硬件参数汇总表：** RTX 4090 理论规格 vs. Phase 1 实测微架构参数。
2. **三方核心对比表：** 真实 4090（`ncu`） vs. Tier 1（`Accel-Sim`） vs. Tier 2（`Fast Profiler`）——列出每个算子的周期数、优化加速比（Naive → Opt）、相对误差（%）以及各自的 Profile 耗时。
3. **瓶颈与 Stall 归因对比：** 对比 `ncu` 实测的主要 Stall 原因与 Tier 1 / Tier 2 预测的瓶颈是否一致。
4. **已知局限与后续扩展：** 明确记录修补过的 `sm_89` 操作码、是否触发了 `ncu` 权限降级，以及将 Tier 2 扩展到动态/稀疏负载（如 MoE、PagedAttention）的接口建议。

---

## 4. 执行协议

* 严格按照 **Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4** 顺序执行。
* 每完成一个 Phase，输出简明的状态摘要，明确列出该阶段 **验收门禁（Gate）** 的通过情况后再进入下一阶段。
* 如遇硬性阻塞（如缺少 root 权限无法安装某个系统依赖），记录完整报错信息，启用预案降级并尽可能推进后续可完成的步骤，不要静默中止。
