# Gemm/Kernel 模板概览

## 开发指导

新 Kernel 开发请参阅：[Kernel 层编写指导](./kernel_developer_guide.md)

## API 清单

| 组件名 | 说明 |
| :--- | :---: |
| [kernel_wqgmm_mix_antiquant](./kernel_wqgmm_mix_antiquant.md) | Grouped per-channel 权重反量化，AIV 前处理与 AIC MMAD |
| [kernel_confidence_head_fused_mix](./kernel_confidence_head_fused_mix.md) | ConfidenceHeadFused GEMV，Cube bias、可选 markov 与 FP32 温度/clamp/sigmoid 后处理 |
| [kernel_matmul_basic](./kernel_matmul_basic.md) | 基础矩阵乘 Kernel，仅 AIC 计算，无 workspace |
| [kernel_matmul_bl1_full_load](./kernel_matmul_bl1_full_load.md) | B 矩阵 L1 全载 Kernel，支持 ON_THE_FLY（AIC 直销）和 Fixpipe（AIC+AIV 双核）两种输出 |
| [kernel_matmul_fixpipe_opti](./kernel_matmul_fixpipe_opti.md) | Fixpipe 非全载 Kernel，AIC+AIV 双核，根据 FULL_LOAD_MODE 自动选择非全载/B全载 calc BlockMmad |
| [kernel_qbmm_cube](./kernel_qbmm_cube.md) | 支持多 Batch 的量化 Matmul，通过 Fixpipe 搬出结果并按需反量化 |
| [kernel_qbmm_cube_without_batch](./kernel_qbmm_cube_without_batch.md) | Batch 固定为 1 的量化 Matmul，通过 Fixpipe 搬出结果并按需反量化 |
| [kernel_qgmm_cube](./kernel_qgmm_cube.md) | Fixpipe 量化 Grouped Matmul，支持 group list、per-tensor/per-channel scale 与尾块切分 |
| [kernel_qbmm_mx](./kernel_qbmm_mx.md) | 支持多 Batch 的 MX 量化 Matmul，支持 MxFP4/MxFP8 |
| [kernel_qbmm_mx_without_batch](./kernel_qbmm_mx_without_batch.md) | Batch 固定为 1 的 MX 量化 Matmul，不处理多 Batch 广播 |
| [kernel_qbmm_mx_activation_quant](./kernel_qbmm_mx_activation_quant.md) | 支持多 Batch 的 MX 量化 Matmul，融合 GELU/SwiGLU/Swish 激活和动态 MX 量化 |
| [kernel_rotate_dual_level_quant](./kernel_rotate_dual_level_quant.md) | 普通及 M 轴分组旋转，融合可选 clamp、FP32 一级归一化和 FP4/FP8 MX 量化 |
| [kernel_qbmm_mix](./kernel_qbmm_mix.md) | 支持多 Batch 的 A8W8 MIX Matmul，AIC 计算、AIV 反量化 |
| [kernel_qbmm_mix_without_batch](./kernel_qbmm_mix_without_batch.md) | Batch 固定为 1 的 A8W8 MIX Matmul，不处理多 Batch 广播 |
| [kernel_qgmm_mx_basic](./kernel_qgmm_mx_basic.md) | MX/HiF4 量化 Grouped Matmul，覆盖输出支持 HiF4×HiF4 / MxA8HiF4，支持 group list、tail split 和按 K 分组的 FP32 原地累加（MX A8W8、MX A4W4 或 FP8 × FP4/HiFloat4） |
| [grouped_matmul_finalize_routing](./grouped_matmul_finalize_routing.md) | GMMFR 三数据流的接口、存储、初始化及调用约束 |
| [kernel_qgmm_mix_pertoken_finalize_routing](./kernel_qgmm_mix_pertoken_finalize_routing.md) | pertoken 全量化 GMMFR，支持可选 token scale 和确定性 workspace |
| [kernel_wqgmm_mx_mix_finalize_routing](./kernel_wqgmm_mx_mix_finalize_routing.md) | MX A8W4 混合核，复用权重转换和 MX 矩阵乘，支持 FP32 路由累加或 GELU 和 MX 输出量化 |
| [kernel_qgmm_mx_mix_finalize_routing](./kernel_qgmm_mx_mix_finalize_routing.md) | GroupedMatmulFinalizeRouting MX TensorAPI Kernel，支持 shared input、logit 融合和 rowIndex 原子写回 |
| [kernel_qgmm_swiglu_mix](./kernel_qgmm_swiglu_mix.md) | INT8 Grouped Matmul + 逐 K 组反量化累加 + SwiGLU + 整行动态 INT8 量化，支持 NZ weight |
| [kernel_qgmm_swiglu_mx](./kernel_qgmm_swiglu_mx.md) | MXFP8 Grouped Matmul + SwiGLU mode 2 + MX 输出量化，支持 ND/DN/NZ/ZN weight |
| [kernel_qgmm_mix_fixpipe_quant](./kernel_qgmm_mix_fixpipe_quant.md) | 支持 S8S4/S4S4 按 M 分组的perchannel Fixpipe 反量化与pergroup反量化，以及 HiFloat8 T-C 按 K 分组的 FP32 原地累加 |
| [kernel_matmul_streamk](./kernel_matmul_streamk.md) | StreamK 矩阵乘 Kernel，AIC+AIV 双核计算，支持 workspace |
| [kernel_qbmm_streamk](./kernel_qbmm_streamk.md) | MX 量化 StreamK Kernel，支持单 Batch MxFP4/MxFP8 workspace 归约 |
| [kernel_qbmm_pertensor_streamk](./kernel_qbmm_pertensor_streamk.md) | QBMM per-tensor StreamK Kernel，AIC 输出分块累加结果，AIV 统一归约并反量化 |
| [kernel_matmul_mix_weight_prologue](./kernel_matmul_mix_weight_prologue.md) | AIV 权重前处理 + AIC MX MMAD 的 Mix Kernel |
| [kernel_wqmm_mix_pergroup](./kernel_wqmm_mix_pergroup.md) | AIV per-group 权重反量化 + AIC MMAD 的 T-CG A8W4 Mix Kernel，Fixpipe 乘 yScale 量化输出 |
| [kernel_wqgmm_mix_weight_prologue](./kernel_wqgmm_mix_weight_prologue.md) | Grouped MX A8W4 Mix Kernel，支持 E2M1/E1M2、FP16/BF16 输出、可选 Bias 和单/多 Weight |
| [kernel_wqmm_mix_antiquant](./kernel_wqmm_mix_antiquant.md) | 8 位权重反量化矩阵乘：AIV 前处理与 AIC 计算的 `GemmUniversal` 偏特化 |
| [kernel_matmul_with_scale_add](./kernel_matmul_with_scale_add.md) | FusedMatMul scale_add Kernel，AIC 矩阵乘 + AIV 缩放相加后处理 |
| [kernel_matmul_with_epilogue](./kernel_matmul_with_epilogue.md) | 公共 Matmul Kernel，AIC 矩阵乘 + 可替换 AIV epilogue，支持 sigmoid、scale_add 等后处理 |
| [kernel_matmul_iterbatch](./kernel_matmul_iterbatch.md) | IterBatch MatMul Kernel，多 batch 驻留 L1 流水计算，支持 ON_THE_FLY（AIC 直出）和 ND_FIXPIPE_1_2（AIC+AIV）两种输出 |
| [kernel_grouped_matmul](./kernel_grouped_matmul.md) | 非量化 Grouped Matmul Kernel，支持 M/K 轴分组、不分组、cumsum/count/sparse groupList、ND/NZ weight |
| [kernel_matmul_syrk](./kernel_matmul_syrk.md) | 对称秩 k 更新 `C = alpha*(A@A^T) + beta*C`，只遍历上三角槽位，`full` 镜像 tile 转置写出、`up`/`low` 单图像 split-M，每个槽位单条 Mmad 链 |
| [kernel_matmul_symm](./kernel_matmul_symm.md) | 对称矩阵乘 Kernel（对标 cublas symm side=L）：`BlockSchedulerMatmulSymm` 调度；AIV prologue 合成对角块对称 D 写入 core-local workspace，延迟 Flag 8 到首次对角读取；双 AIV split-M epilogue |
| [kernel_tbmm_basic](./kernel_tbmm_basic.md) | TBMM 基础 Kernel，在 MatmulBasic 上扩展 Batch 维度调度、batchSplitFactor 切分与 A 矩阵 Batch 维转置（PERM_X1 非连续） |
| [kernel_tqbmm](./kernel_tqbmm.md) | TQBMM 三个 GemmUniversal 特化（MX / FP8 Mix / HIFP8 Fixpipe Quant），共享 3D batch 循环与 `perm_x1=[1,0,2]` 非连续遍历 |
| [kernel_matmul_fp32_emu_bf16](./kernel_matmul_fp32_emu_bf16.md) | FP32 仿真 BF16x9 Kernel，AIV 拆分 + AIC 9-mmad + AIV 精确合并，用于 FP32 高精度矩阵乘 |

## 公共框架

多数 Kernel 组件基于 [kernel.md](./kernel.md) 公共框架实现，统一包含：
- 模板参数
- 数据结构，如 `Params`、`Arguments`
- 核心方法，如 `Init`、`operator()`

详见：[kernel.md](./kernel.md)

## 核心组件关系

```text
KernelMatmul
    -> BlockScheduler
    -> BlockMmad
    -> BlockEpilogue
```

## 实现差异

| Kernel 类型 | 计算模式 | 量化支持 | Scale 支持 | BlockEpilogue | Workspace | Batch 支持 | BlockScheduler | AIC-AIV 同步 | 适用场景 |
|------------|---------|---------|-----------|---------------|-----------|-----------|---------------|-------------|---------|
| KernelMatmulBasic | 仅 AIC | 不支持 | 不支持 | BlockEpilogueEmpty | 不需要 | 单 batch | MatmulBasic | 无 | 通用 Matmul |
| KernelMatmulBL1FullLoad | 仅 AIC / AIC+AIV | 不支持 | 不支持 | BlockEpilogueEmpty / BlockEpilogueFixpipe | 不需要 | 单 batch | MatmulBasic | 有（Fixpipe） | B 全载 Matmul，大 K/N 场景 |
| KernelMatmulFixpipeOpti | AIC+AIV 双核 | 不支持 | 不支持 | BlockEpilogueFixpipe | 不需要 | 单 batch | MatmulBasic | 有 | 非全载 Fixpipe，小 K 场景 |
| KernelQbmmCube | 仅 AIC | int8/HiFloat8/FP8 | X2 scale + Fixpipe | 无 | 不需要 | 多 batch | BlockSchedulerQuantBatchMatmulV3 | 无 | 量化 Matmul（支持多 Batch） |
| KernelQbmmMx | 仅 AIC | MX FP4/MX FP8 | ScaleA + ScaleB | 无 | 不需要 | 多 batch | BlockSchedulerQbmm | 无 | MX 量化 Matmul（支持多 Batch） |
| KernelQbmmMxActivationQuant | AIC + AIV | GELU: MX FP4/FP8；SwiGLU/Swish: MX FP8 | ScaleA + ScaleB | GELU/SwiGLU/Swish MX Quant | 不需要 | 多 batch | BlockSchedulerQuantBatchMatmulV3 | 有 | 量化 Matmul + 激活 + 动态 MX 量化 |
| KernelQbmmMxWithoutBatch | 仅 AIC | MX FP4/MX FP8 | ScaleA + ScaleB | 无 | 不需要 | 单 batch | BlockSchedulerQbmm | 无 | MX 量化 Matmul（Batch = 1） |
| KernelQbmmMix | AIC + AIV 双核 | int8/HiFloat8/FP8 | x2Scale + x1Scale(可选) | BlockEpilogueDequant | 不需要 | 多 batch | BlockSchedulerQuantBatchMatmulV3 | 有 | 量化 Matmul（支持多 Batch，ND/WeightNz） |
| KernelQbmmMixWithoutBatch | AIC + AIV 双核 | int8/HiFloat8/FP8 | x2Scale + x1Scale(可选) | BlockEpilogueDequant | 不需要 | 单 batch | BlockSchedulerQuantBatchMatmulV3 | 有 | 量化 Matmul（Batch = 1，ND/WeightNz） |
| KernelQgmmMx | 仅 AIC | MX FP4/MX FP8 | ScaleA + ScaleB | 无 | 不需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 无 | 量化 Grouped Matmul |
| KernelGmmSwiGluMix | AIC + AIV 双核 | INT8 (A8W8) | xScale + per-channel/per-group wScale + 输出 FP32 yScale | tuple<BlockEpilogueDequantSwiglu, BlockEpiloguePerTokenQuant> | 需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 有 | Grouped Matmul + SwiGLU + per-token INT8 动态量化 |
| KernelQgmmSwiGluMx | AIC + AIV 双核 | MXFP8 | ScaleA + ScaleB + 输出 E8M0 scale | BlockEpilogueSwigluMxQuant | 不需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 有 | Grouped Matmul + SwiGLU mode 2 + MX 量化 |
| KernelQgmmCube | 仅 AIC | int8/HiFloat8/FP8 | ScaleA + ScaleB | 无 | 不需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 无 | 量化 Grouped Matmul |
| KernelMatmulStreamK | AIC + AIV 双核 | 不支持 | 不支持 | BlockEpilogueMatmulStreamK | 需要 | 单 batch | StreamK Scheduler | 有 | 切 K 场景 Matmul |
| KernelQbmmStreamK | AIC + AIV 双核 | MX FP4/MX FP8 | ScaleA + ScaleB | BlockEpilogueMatmulStreamK（复用） | 需要 | 单 batch | StreamK Scheduler（复用） | 有 | 量化切 K 场景 Matmul |
| KernelQbmmPertensorStreamK | AIC + AIV 双核 | int8/FP8/HiFloat8 | X2 per-tensor + 可选 X1 scale | BlockEpilogueQbmmPertensorStreamK | 需要 | 单 batch | StreamK Scheduler | 有 | QBMM per-tensor StreamK |
| GemmUniversal (Weight Prologue) | AIC + AIV 双核 | FP8 激活 + packed FP4 权重 | ScaleA + ScaleB | `void` | 不需要 | 单 batch | Matmul SWAT | 有（ready/free 标志） | MXA8W4 Weight ND/NZ |
| GmmWeightQuantMxKernel | AIC + AIV 双核 | FP8 激活 + packed FP4 E2M1/E1M2 权重 | ScaleA + ScaleB | `void` | 不需要 | group list | BlockSchedulerWqgmmNResplit | 有（ready/free 标志） | MX A8W4 Grouped Matmul |
| KernelMatmulWithScaleAdd | AIC + AIV 双核 | 不支持 | alpha + beta | BlockEpilogueFmmWithScaleAdd | 不需要 | 多 batch | MatmulBasic | 有 | FusedMatMul scale_add |
| GemmUniversal（KernelMmadWithEpilogue / sigmoid） | AIC + AIV 双核 | 不支持 | 不支持 | BlockEpilogueMatmulWithSigmoid | 不需要 | 单 batch | MatmulBasic | 有 | FusedMatMul sigmoid |
| KernelMatmulIterbatch | 仅 AIC / AIC+AIV | 不支持 | 不支持 | BlockEpilogueIterbatch | 不需要 | 多 batch | MatmulIterBatch | 有（Fixpipe） | IterBatch Matmul |
| GemmUniversal（MatmulFp32EmuBf16Policy） | AIC + AIV 双核 | 不支持（FP32 输入拆成 BF16） | 不支持 | `BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>` | 需要 | 单 batch | BlockSchedulerMatmulFp32EmuBf16 | 有（SyncAll） | FP32 仿真 BF16x9 Matmul |

## 使用流程

1. **查看公共框架**：了解模板参数和核心接口 → [kernel.md](./kernel.md)
2. **选择具体实现**：根据场景选择 Basic、TBMM、QBMM Cube、QBMM MX、QBMM MIX、Weight Prologue、QGMM MX 或 StreamK
3. **查看特殊约束**：了解各实现的特有约束和方法
4. **组装组件**：定义 ProblemShape、BlockMmad、BlockEpilogue、BlockScheduler
5. **准备参数**：构造 Params 结构体
6. **执行 Kernel**：实例化并调用 operator()
