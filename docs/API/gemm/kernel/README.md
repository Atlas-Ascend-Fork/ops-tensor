# Gemm/Kernel模板概览

## 开发指导

新Kernel开发请参阅：[Kernel层编写指导](./kernel_developer_guide.md)

## API清单

| 组件名 | 说明 |
| :--- | :---: |
| [kernel_wqgmm_mix_antiquant](./kernel_wqgmm_mix_antiquant.md) | Grouped per-channel权重反量化，AIV前处理与AIC MMAD |
| [kernel_confidence_head_fused_mix](./kernel_confidence_head_fused_mix.md) | ConfidenceHeadFused GEMV，Cube bias、可选markov与FP32温度/clamp/sigmoid后处理 |
| [kernel_matmul_basic](./kernel_matmul_basic.md) | 基础矩阵乘Kernel，仅AIC计算，无workspace |
| [kernel_matmul_bl1_full_load](./kernel_matmul_bl1_full_load.md) | B矩阵L1全载Kernel，支持ON_THE_FLY（AIC直销）和Fixpipe（AIC+AIV双核）两种输出 |
| [kernel_matmul_fixpipe_opti](./kernel_matmul_fixpipe_opti.md) | Fixpipe非全载Kernel，AIC+AIV双核，根据FULL_LOAD_MODE自动选择非全载/B全载calc BlockMmad |
| [kernel_qbmm_cube](./kernel_qbmm_cube.md) | 支持多Batch的量化Matmul，通过Fixpipe搬出结果并按需反量化 |
| [kernel_qbmm_cube_without_batch](./kernel_qbmm_cube_without_batch.md) | Batch固定为1的量化Matmul，通过Fixpipe搬出结果并按需反量化 |
| [kernel_qgmm_cube](./kernel_qgmm_cube.md) | Fixpipe量化Grouped Matmul，支持group list、per-tensor/per-channel scale与尾块切分 |
| [kernel_qbmm_mx](./kernel_qbmm_mx.md) | 支持多Batch的MX量化Matmul，支持MxFP4/MxFP8 |
| [kernel_qbmm_mx_without_batch](./kernel_qbmm_mx_without_batch.md) | Batch固定为1的MX量化Matmul，不处理多Batch广播 |
| [kernel_qbmm_mx_activation_quant](./kernel_qbmm_mx_activation_quant.md) | 支持多Batch的MX量化Matmul，融合GELU/SwiGLU/Swish激活和动态MX量化 |
| [kernel_rotate_dual_level_quant](./kernel_rotate_dual_level_quant.md) | 普通及M轴分组旋转，融合可选clamp、FP32一级归一化和FP4/FP8 MX量化 |
| [kernel_qbmm_mix](./kernel_qbmm_mix.md) | 支持多Batch的A8W8 MIX Matmul，AIC计算、AIV反量化 |
| [kernel_qbmm_mix_without_batch](./kernel_qbmm_mix_without_batch.md) | Batch固定为1的A8W8 MIX Matmul，不处理多Batch广播 |
| [kernel_qgmm_mx_basic](./kernel_qgmm_mx_basic.md) | MX/HiF4量化Grouped Matmul，覆盖输出支持HiF4×HiF4 / MxA8HiF4，支持group list、tail split和按K分组的FP32原地累加（MX A8W8、MX A4W4或FP8 × FP4/HiFloat4） |
| [grouped_matmul_finalize_routing](./grouped_matmul_finalize_routing.md) | GMMFR三数据流的接口、存储、初始化及调用约束 |
| [kernel_qgmm_mix_pertoken_finalize_routing](./kernel_qgmm_mix_pertoken_finalize_routing.md) | pertoken全量化GMMFR，支持可选token scale和确定性workspace |
| [kernel_wqgmm_mx_mix_finalize_routing](./kernel_wqgmm_mx_mix_finalize_routing.md) | MX A8W4混合核，复用权重转换和MX矩阵乘，支持FP32路由累加或GELU和MX输出量化 |
| [kernel_qgmm_mx_mix_finalize_routing](./kernel_qgmm_mx_mix_finalize_routing.md) | GroupedMatmulFinalizeRouting MX TensorAPI Kernel，支持shared input、logit融合和rowIndex原子写回 |
| [kernel_qgmm_swiglu_mix](./kernel_qgmm_swiglu_mix.md) | INT8 Grouped Matmul + 逐K组反量化累加 + SwiGLU + 整行动态INT8量化，支持NZ weight |
| [kernel_qgmm_swiglu_mx](./kernel_qgmm_swiglu_mx.md) | MXFP8 Grouped Matmul + SwiGLU mode 2 + MX输出量化，支持ND/DN/NZ/ZN weight |
| [kernel_qgmm_mix_fixpipe_quant](./kernel_qgmm_mix_fixpipe_quant.md) | 支持S8S4/S4S4按M分组的perchannel Fixpipe反量化与pergroup反量化，以及HiFloat8 T-C按K分组的FP32原地累加 |
| [kernel_matmul_streamk](./kernel_matmul_streamk.md) | StreamK矩阵乘Kernel，AIC+AIV双核计算，支持workspace |
| [kernel_qbmm_streamk](./kernel_qbmm_streamk.md) | MX量化StreamK Kernel，支持单Batch MxFP4/MxFP8 workspace归约 |
| [kernel_qbmm_pertensor_streamk](./kernel_qbmm_pertensor_streamk.md) | QBMM per-tensor StreamK Kernel，AIC输出分块累加结果，AIV统一归约并反量化 |
| [kernel_matmul_mix_weight_prologue](./kernel_matmul_mix_weight_prologue.md) | AIV权重前处理 + AIC MX MMAD的Mix Kernel |
| [kernel_wqmm_mix_pergroup](./kernel_wqmm_mix_pergroup.md) | AIV per-group权重反量化 + AIC MMAD的T-CG A8W4 Mix Kernel，Fixpipe乘yScale量化输出 |
| [kernel_wqgmm_mix_weight_prologue](./kernel_wqgmm_mix_weight_prologue.md) | Grouped MX A8W4 Mix Kernel，支持E2M1/E1M2、FP16/BF16输出、可选Bias和单/多Weight |
| [kernel_wqmm_mix_antiquant](./kernel_wqmm_mix_antiquant.md) | 8位权重反量化矩阵乘：AIV前处理与AIC计算的`GemmUniversal`偏特化 |
| [kernel_matmul_with_scale_add](./kernel_matmul_with_scale_add.md) | FusedMatMul scale_add Kernel，AIC矩阵乘 + AIV缩放相加后处理 |
| [kernel_matmul_with_epilogue](./kernel_matmul_with_epilogue.md) | 公共Matmul Kernel，AIC矩阵乘 + 可替换AIV epilogue，支持sigmoid、scale_add等后处理 |
| [kernel_matmul_iterbatch](./kernel_matmul_iterbatch.md) | IterBatch MatMul Kernel，多batch驻留L1流水计算，支持ON_THE_FLY（AIC直出）和ND_FIXPIPE_1_2（AIC+AIV）两种输出 |
| [kernel_grouped_matmul](./kernel_grouped_matmul.md) | 非量化Grouped Matmul Kernel，支持M/K轴分组、不分组、cumsum/count/sparse groupList、ND/NZ weight |
| [kernel_matmul_syrk](./kernel_matmul_syrk.md) | 对称秩k更新`C = alpha*(A@A^T) + beta*C`，只遍历上三角槽位，`full`镜像tile转置写出、`up`/`low`单图像split-M，每个槽位单条Mmad链 |
| [kernel_matmul_symm](./kernel_matmul_symm.md) | 对称矩阵乘Kernel（对标cublas symm side = L）：`BlockSchedulerMatmulSymm`调度；AIV prologue合成对角块对称D写入core-local workspace，延迟Flag 8到首次对角读取；双AIV split-M epilogue |
| [kernel_tbmm_basic](./kernel_tbmm_basic.md) | TBMM基础Kernel，在MatmulBasic上扩展Batch维度调度、batchSplitFactor切分与A矩阵Batch维转置（PERM_X1非连续） |
| [kernel_tqbmm](./kernel_tqbmm.md) | TQBMM三个GemmUniversal特化（MX / FP8 Mix / HIFP8 Fixpipe Quant），共享3D batch循环与`perm_x1=[1,0,2]`非连续遍历 |
| [kernel_matmul_fp32_emu_bf16](./kernel_matmul_fp32_emu_bf16.md) | FP32仿真BF16x9 Kernel，AIV拆分 + AIC 9-mmad + AIV精确合并，用于FP32高精度矩阵乘 |

## 公共框架

多数Kernel组件基于[kernel.md](./kernel.md)公共框架实现，统一包含：

- 模板参数
- 数据结构，如`Params`、`Arguments`
- 核心方法，如`Init`、`operator()`

详见：[kernel.md](./kernel.md)

## 核心组件关系

```text
KernelMatmul
    -> BlockScheduler
    -> BlockMmad
    -> BlockEpilogue
```

## 实现差异

| Kernel类型 | 计算模式 | 量化支持 | Scale支持 | BlockEpilogue |
| --- | --- | --- | --- | --- |
| KernelMatmulBasic | 仅AIC | 不支持 | 不支持 | BlockEpilogueEmpty |
| KernelMatmulBL1FullLoad | 仅AIC / AIC+AIV | 不支持 | 不支持 | BlockEpilogueEmpty / BlockEpilogueFixpipe |
| KernelMatmulFixpipeOpti | AIC+AIV双核 | 不支持 | 不支持 | BlockEpilogueFixpipe |
| KernelQbmmCube | 仅AIC | int8/HiFloat8/FP8 | X2 scale + Fixpipe | 无 |
| KernelQbmmMx | 仅AIC | MX FP4/MX FP8 | ScaleA + ScaleB | 无 |
| KernelQbmmMxActivationQuant | AIC + AIV | GELU: MX FP4/FP8；SwiGLU/Swish: MX FP8 | ScaleA + ScaleB | GELU/SwiGLU/Swish MX Quant |
| KernelQbmmMxWithoutBatch | 仅AIC | MX FP4/MX FP8 | ScaleA + ScaleB | 无 |
| KernelQbmmMix | AIC + AIV双核 | int8/HiFloat8/FP8 | x2Scale + x1Scale(可选) | BlockEpilogueDequant |
| KernelQbmmMixWithoutBatch | AIC + AIV双核 | int8/HiFloat8/FP8 | x2Scale + x1Scale(可选) | BlockEpilogueDequant |
| KernelQgmmMx | 仅AIC | MX FP4/MX FP8 | ScaleA + ScaleB | 无 |
| KernelGmmSwiGluMix | AIC + AIV双核 | INT8 (A8W8) | xScale + per-channel/per-group wScale + 输出FP32 yScale | tuple<BlockEpilogueDequantSwiglu, BlockEpiloguePerTokenQuant> |
| KernelQgmmSwiGluMx | AIC + AIV双核 | MXFP8 | ScaleA + ScaleB + 输出E8M0 scale | BlockEpilogueSwigluMxQuant |
| KernelQgmmCube | 仅AIC | int8/HiFloat8/FP8 | ScaleA + ScaleB | 无 |
| KernelMatmulStreamK | AIC + AIV双核 | 不支持 | 不支持 | BlockEpilogueMatmulStreamK |
| KernelQbmmStreamK | AIC + AIV双核 | MX FP4/MX FP8 | ScaleA + ScaleB | BlockEpilogueMatmulStreamK（复用） |
| KernelQbmmPertensorStreamK | AIC + AIV双核 | int8/FP8/HiFloat8 | X2 per-tensor + 可选X1 scale | BlockEpilogueQbmmPertensorStreamK |
| GemmUniversal (Weight Prologue) | AIC + AIV双核 | FP8激活 + packed FP4权重 | ScaleA + ScaleB | `void` |
| GmmWeightQuantMxKernel | AIC + AIV双核 | FP8激活 + packed FP4 E2M1/E1M2权重 | ScaleA + ScaleB | `void` |
| KernelMatmulWithScaleAdd | AIC + AIV双核 | 不支持 | alpha + beta | BlockEpilogueFmmWithScaleAdd |
| GemmUniversal（KernelMmadWithEpilogue / sigmoid） | AIC + AIV双核 | 不支持 | 不支持 | BlockEpilogueMatmulWithSigmoid |
| KernelMatmulIterbatch | 仅AIC / AIC+AIV | 不支持 | 不支持 | BlockEpilogueIterbatch |
| GemmUniversal（MatmulFp32EmuBf16Policy） | AIC + AIV双核 | 不支持（FP32输入拆成BF16） | 不支持 | `BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>` |

| Kernel类型 | Workspace | Batch支持 | BlockScheduler | AIC-AIV同步 | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| KernelMatmulBasic | 不需要 | 单batch | MatmulBasic | 无 | 通用Matmul |
| KernelMatmulBL1FullLoad | 不需要 | 单batch | MatmulBasic | 有（Fixpipe） | B全载Matmul，大K/N场景 |
| KernelMatmulFixpipeOpti | 不需要 | 单batch | MatmulBasic | 有 | 非全载Fixpipe，小K场景 |
| KernelQbmmCube | 不需要 | 多batch | BlockSchedulerQuantBatchMatmulV3 | 无 | 量化Matmul（支持多Batch） |
| KernelQbmmMx | 不需要 | 多batch | BlockSchedulerQbmm | 无 | MX量化Matmul（支持多Batch） |
| KernelQbmmMxActivationQuant | 不需要 | 多batch | BlockSchedulerQuantBatchMatmulV3 | 有 | 量化Matmul + 激活 + 动态MX量化 |
| KernelQbmmMxWithoutBatch | 不需要 | 单batch | BlockSchedulerQbmm | 无 | MX量化Matmul（Batch = 1） |
| KernelQbmmMix | 不需要 | 多batch | BlockSchedulerQuantBatchMatmulV3 | 有 | 量化Matmul（支持多Batch，ND/WeightNz） |
| KernelQbmmMixWithoutBatch | 不需要 | 单batch | BlockSchedulerQuantBatchMatmulV3 | 有 | 量化Matmul（Batch = 1，ND/WeightNz） |
| KernelQgmmMx | 不需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 无 | 量化Grouped Matmul |
| KernelGmmSwiGluMix | 需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 有 | Grouped Matmul + SwiGLU + per-token INT8动态量化 |
| KernelQgmmSwiGluMx | 不需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 有 | Grouped Matmul + SwiGLU mode 2 + MX量化 |
| KernelQgmmCube | 不需要 | group list | BlockSchedulerGmmSwatWithTailSplit | 无 | 量化Grouped Matmul |
| KernelMatmulStreamK | 需要 | 单batch | StreamK Scheduler | 有 | 切K场景Matmul |
| KernelQbmmStreamK | 需要 | 单batch | StreamK Scheduler（复用） | 有 | 量化切K场景Matmul |
| KernelQbmmPertensorStreamK | 需要 | 单batch | StreamK Scheduler | 有 | QBMM per-tensor StreamK |
| GemmUniversal (Weight Prologue) | 不需要 | 单batch | Matmul SWAT | 有（ready/free标志） | MXA8W4 Weight ND/NZ |
| GmmWeightQuantMxKernel | 不需要 | group list | BlockSchedulerWqgmmNResplit | 有（ready/free标志） | MX A8W4 Grouped Matmul |
| KernelMatmulWithScaleAdd | 不需要 | 多batch | MatmulBasic | 有 | FusedMatMul scale_add |
| GemmUniversal（KernelMmadWithEpilogue / sigmoid） | 不需要 | 单batch | MatmulBasic | 有 | FusedMatMul sigmoid |
| KernelMatmulIterbatch | 不需要 | 多batch | MatmulIterBatch | 有（Fixpipe） | IterBatch Matmul |
| GemmUniversal（MatmulFp32EmuBf16Policy） | 需要 | 单batch | BlockSchedulerMatmulFp32EmuBf16 | 有（SyncAll） | FP32仿真BF16x9 Matmul |

## 使用流程

1. **查看公共框架**：了解模板参数和核心接口 → [kernel.md](./kernel.md)
2. **选择具体实现**：根据场景选择Basic、TBMM、QBMM Cube、QBMM MX、QBMM MIX、Weight Prologue、QGMM MX或StreamK
3. **查看特殊约束**：了解各实现的特有约束和方法
4. **组装组件**：定义ProblemShape、BlockMmad、BlockEpilogue、BlockScheduler
5. **准备参数**：构造Params结构体
6. **执行Kernel**：实例化并调用operator()
