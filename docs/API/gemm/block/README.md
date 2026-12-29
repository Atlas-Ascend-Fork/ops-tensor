# Gemm/Block类模板概述

## 开发指导

新组件开发请参阅：[Block层编写指导](./block_developer_guide.md)

## API清单

### BlockMmad（矩阵乘计算）

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [block_mmad_confidence_head_fused](./block_mmad_confidence_head_fused.md) | M = 1 GEMV Cube Block，权重全载、K分段及首轮BiasTable累加 |
| [block_mmad_matmul_basic](./block_mmad_matmul_basic.md) | 基础矩阵乘Block，基于Tensor API，支持L1/L0双缓冲 |
| [block_mmad_matmul_bl1_full_load](./block_mmad_matmul_bl1_full_load.md) | B L1全载矩阵乘Block，B常驻L1，支持ON_THE_FLY直销和Fixpipe（L0C→UB）两种输出 |
| [block_mmad_matmul_fixpipe_opti](./block_mmad_matmul_fixpipe_opti.md) | Fixpipe非全载矩阵乘Block，A/B均流水，输出固定L0C→UB，用于Fixpipe1v1/fixpipe1v2场景 |
| [block_mmad_a8w8_fixpipe_quant](./block_mmad_a8w8_fixpipe_quant.md) | 量化矩阵乘Block，支持int8/HiFloat8/FP8输入，并通过Fixpipe按需反量化 |
| [block_mmad_qbmm_mx](./block_mmad_qbmm_mx.md) | MX量化矩阵乘Block，支持Scale因子、MxFP4/MxFP8量化 |
| [block_mmad_a8w8_mix](./block_mmad_a8w8_mix.md) | MIX量化矩阵乘Block，使用Fixpipe（NoQuant）将int32/fp32累加结果从L0C搬到UB |
| [block_mmad_qgmm_mx](./block_mmad_qgmm_mx.md) | MX/HiF4量化Grouped Matmul Block，支持两侧独立Scale类型及SwiGLU的左右N半区拼接、NZ/ZN双源输入 |
| [block_mmad_qbmm_mx_l0c_pingpong](./block_mmad_qbmm_mx_l0c_pingpong.md) | MX量化矩阵乘L0C PingPong Block，支持N方向拆分、Scale复用和SplitK写回控制 |
| [block_mmad_matmul_streamk](./block_mmad_matmul_streamk.md) | StreamK矩阵乘Block，支持workspace输出、K轴切分 |
| [block_mmad_weight_prologue_mx](./block_mmad_weight_prologue_mx.md) | QBMM/GMM共用的MX AIC BlockMmad，策略区分固定/动态K及ScaleB来源，Kernel确定K分块 |
| [block_mmad_wqmm_mix_prologue_fixpipe_quant](./block_mmad_wqmm_mix_prologue_fixpipe_quant.md) | AIV反量化B写入L1后的T-CG per-group A8W4 AIC BlockMmad，Fixpipe乘yScale输出 |
| [block_mmad_wqmm_mix_weight_prologue](./block_mmad_wqmm_mix_weight_prologue.md) | 权重反量化矩阵乘的AIC计算、L1空间划分及缓冲同步 |
| [block_mmad_matmul_iterbatch](./block_mmad_matmul_iterbatch.md) | IterBatch矩阵乘Block，多batch驻留L1、跨tile预取流水，ON_THE_FLY / ND_FIXPIPE_1_2两种输出 |
| [block_mmad_matmul_fp32_emu_bf16x9](./block_mmad_matmul_fp32_emu_bf16x9.md) | FP32仿真BF16x9矩阵乘Block，从workspace读取3+3 BF16分量，9个mmad累加到3个尺度桶 |
| [block_mmad_matmul_symm](./block_mmad_matmul_symm.md) | 对称矩阵乘Block：三角感知取数（NZ/ZN对偶转置零拷贝），镜像三角不读；对角q读取AIV prologue写入workspace的对称D，首次对角读取前等待Flag 8 |

### BlockScheduler（任务调度）

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [block_scheduler](./block_scheduler.md) | 公共框架：tile切分、Z型扫描、尾块处理 |
| [block_scheduler_matmul_basic](./block_scheduler_matmul_basic.md) | Basic调度器：尾块切分、L2Cache配置 |
| [block_scheduler_matmul_symm](./block_scheduler_matmul_symm.md) | Symm调度器：`(行面板 i, N 块 nc)`矩形网格（`baseM`/`baseN`独立）、蛇形扫描复用A行面板与B列块 |
| [block_scheduler_matmul_streamk](./block_scheduler_matmul_streamk.md) | StreamK调度器：DP+SK混合策略、K轴切分 |
| [block_scheduler_wqmm](./block_scheduler_wqmm.md) | WQMM的M/N分核与三段N区间调度，提供分块坐标和有效长度 |
| [block_scheduler_qbmm_mx](./block_scheduler_qbmm_mx.md) | QBMM调度器：Batch维度切分、量化对齐 |
| [block_scheduler_gmm_swat_with_tail_split](./block_scheduler_gmm_swat_with_tail_split.md) | QGMM调度器：group间连续分核、SWAT扫描、末组tail split，以及SwiGLU左右半区和输出offset |
| [block_scheduler_grouped_matmul](./block_scheduler_grouped_matmul.md) | 非量化GMM调度器：组间偏移管理（含sparse直接定位）、SWAT扫描、跨组延续起始核、tail split |
| [block_scheduler_matmul_swat_with_tail_split](./block_scheduler_matmul_swat_with_tail_split.md) | 通用M/N SWAT扫描、尾块合并和compact tail split |
| [block_scheduler_wqmm_block_split](./block_scheduler_wqmm_block_split.md) | 固定核分核调度器：每核一个M/N责任矩形，核内ORDER_M/ORDER_N swizzle遍历 |
| [block_scheduler_matmul_iterbatch](./block_scheduler_matmul_iterbatch.md) | IterBatch调度器：batch分组tile映射、尾组余数分配（跨核步进由kernel承担） |
| [block_scheduler_matmul_fp32_emu_bf16](./block_scheduler_matmul_fp32_emu_bf16.md) | FP32仿真BF16x9调度器：按host预计算的布局量解码split / gemm / merge三相位的work unit |

## 公共框架

### BlockMmad公共框架

所有BlockMmad组件基于[block_mmad.md](./block_mmad.md)公共框架实现，包含统一的：

- 模板参数
- 数据结构（Params）
- 核心方法（Init、operator）

详见：[block_mmad.md](./block_mmad.md)

### BlockScheduler公共框架

所有BlockScheduler组件基于[block_scheduler.md](./block_scheduler.md)公共框架实现，包含统一的：

- 模板参数（ProblemShape）
- 类型别名（BlockShape、BlockCoord）
- Z型扫描策略
- 尾块处理

详见：[block_scheduler.md](./block_scheduler.md)

## 核心组件关系

```text
BlockMmad
    ├── DispatchPolicy (调度策略)
    │       ├── MatmulMultiBlockBasic (Basic)
    │       ├── MatmulMultiBlockBFullLoad (B L1 全载)
    │       ├── MatmulMultiBlockFixpipeOpti (Fixpipe 非全载)
    │       ├── MatmulMultiBlockWithStreamK (StreamK)
    │       ├── MatmulWithScaleFixpipeQuant (Fixpipe 反量化输出)
    │       ├── MatmulWithScaleMx (QBMM MX 量化)
    │       ├── MatmulWithScaleMix (QBMM MIX A8W8 量化)
    │       ├── MatmulWithWeightQuantMx (QBMM MXA8W4 固定 K、AIC ScaleB)
    │       ├── GroupedMatmulWithWeightQuantMx (GMM MXA8W4 动态 K、AIV ScaleB)
    │       ├── MatmulWithScaleMxL0CPingpong (QBMM MX L0C PingPong)
    │       ├── GroupedMatmulWithScaleMx (QGMM MX 量化)
    │       └── MatmulEmuBf16 (FP32 仿真 BF16x9)
    ├── 数据类型 (AType, BType, CType, BiasType)
    ├── 布局类型 (LayoutA, LayoutB, LayoutC, LayoutBias)
    └── 计算流程
            ├── GM → L1 → L0 数据搬运
            ├── Mmad 计算
            └── L0C → GM/workspace 结果搬出
```

## 实现差异对比

| Block类型 | 调度策略 | 输出目标 | 量化支持 | Scale支持 |
| --- | --- | --- | --- | --- |
| BlockMmadBasic | MatmulMultiBlockBasic | GM | 不支持 | 不支持 |
| BlockMmadBL1FullLoad | MatmulMultiBlockBFullLoad | GM或UB | 不支持 | 不支持 |
| BlockMmadFixpipeOpti | MatmulMultiBlockFixpipeOpti | UB | 不支持 | 不支持 |
| BlockMmadStreamK | MatmulMultiBlockWithStreamK | GM或workspace | 不支持 | 不支持 |
| BlockMmadA8W8FixpipeQuant（StreamK调度） | MatmulWithScaleFixpipeQuant + KernelQbmmPertensorMultiBlockStreamK | C GM（DP）或workspace分块累加结果（SK） | int8/FP8/HiFloat8 | DP使用Fixpipe，SK由AIV epilogue处理 |
| BlockMmadA8W8FixpipeQuant | MatmulWithScaleFixpipeQuant | GM | int8/HiFloat8/FP8 | X2 scale + Fixpipe |
| BlockMmadMx | MatmulWithScaleMx | GM | MxFP4/MxFP8 | ScaleA + ScaleB |
| BlockMmadA8W8Mix | MatmulWithScaleMix | UB (L0C→UB) | int8/HiFloat8/FP8 | 不在本层（由epilogue处理） |
| BlockMmadQGmmMx | GroupedMatmulWithScaleMx | GM或拼接UB | MxFP4/MxFP8；SwiGLU路径为MXFP8 | ScaleA + ScaleB |
| BlockMmadMxL0CPingpong | MatmulWithScaleMxL0CPingpong | GM | MxFP4/MxFP8/HiF4 | ScaleA + ScaleB |
| BlockMmad（MX权重前处理） | MatmulWithWeightQuantMx / GroupedMatmulWithWeightQuantMx | GM | FP8 + packed FP4 | ScaleA + ScaleB |
| BlockMmadMatmulIterbatch | MatmulIterBatch | GM或UB | 不支持 | 不支持 |
| BlockMmad（MatmulFp32EmuBf16Policy） | MatmulEmuBf16 | GM workspace（3个尺度桶） | 不支持（FP32输入已拆成BF16） | 不支持 |

| Block类型 | L1双缓冲 | L0C双缓冲 | Bias支持 | AIC-AIV同步 | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| BlockMmadBasic | 可配置 (1或2) | 可配置 | 支持 | 无 | Basic Kernel |
| BlockMmadBL1FullLoad | A可配置，B固定1 | 可配置 | 支持 | 有（Fixpipe模式） | B全载，ON_THE_FLY / Fixpipe |
| BlockMmadFixpipeOpti | A/B均l1Stages | 可配置 | 支持 | 有 | 非全载Fixpipe，小K场景 |
| BlockMmadStreamK | 固定双缓冲 | 固定单缓冲 | 支持 | 无（Kernel层处理） | StreamK Kernel |
| BlockMmadA8W8FixpipeQuant（StreamK调度） | 2或4 | 固定单缓冲 | 支持反量化前bias | 有（Kernel层处理） | QBMM per-tensor StreamK |
| BlockMmadA8W8FixpipeQuant | 可配置 (2、3或4) | 可配置 | 支持 | 无 | QBMM Cube Kernel / GMM Cube Kernel |
| BlockMmadMx | 可配置 (2、3或4) | 可配置 | 支持 | 无 | QBMM MX Kernel |
| BlockMmadA8W8Mix | 可配置 (2或4) | 可配置 | int32（int8输入） | 无（Kernel层处理） | QBMM MIX Kernel |
| BlockMmadQGmmMx | 可配置双/三缓冲 | 可配置 | 支持；SwiGLU路径无Bias | Kernel层同步 | QGMM MX / SwiGLU MX Kernel |
| BlockMmadMxL0CPingpong | 可配置 (2、3或4) | 固定双缓冲 | 支持 | 无 | QBMM MX L0C PingPong Kernel |
| BlockMmad（MX权重前处理） | 2或4 | 固定单缓冲 | AIV提供 | 有（Kernel层ready/free标志） | QBMM Weight ND/NZ；GMM Weight NZ、A跨B块复用 |
| BlockMmadMatmulIterbatch | 整组双缓冲 | 可配置 | 支持 | 有（Fixpipe模式） | IterBatch Matmul |
| BlockMmad（MatmulFp32EmuBf16Policy） | 固定双缓冲 | 固定单缓冲（3桶区） | 支持（fp32） | 无（Kernel层SyncAll） | FP32仿真BF16x9 Kernel |

## 使用流程

1. **查看公共框架**：了解模板参数和核心接口 → [block_mmad.md](./block_mmad.md)
2. **选择具体实现**：根据Kernel类型选择Basic、StreamK、FixpipeQuant、MX、Weight Prologue或L0C PingPong MX
3. **定义调度策略**：选择DispatchPolicy（TensorApi、StreamK、FixpipeQuant、ScaleMx、WeightQuantMx或ScaleMxL0CPingpong）
4. **组装组件**：定义数据类型、布局类型
5. **初始化**：调用Init设置tile形状、缓冲策略
6. **执行计算**：调用operator执行矩阵乘
