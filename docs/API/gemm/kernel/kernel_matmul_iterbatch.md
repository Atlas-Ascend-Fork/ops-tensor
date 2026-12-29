# Kernel Matmul IterBatch

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_iterbatch.h)

## 功能说明

IterBatch MatMul Kernel，支持ON_THE_FLY（仅AIC）和ND_FIXPIPE_1_2（AIC+AIV）两种输出模式。集成BlockSchedulerMatmulIterBatch调度、BlockMmad矩阵乘和BlockEpilogueEmpty / BlockEpilogueIterbatch后处理组件，适用于批量矩阵乘场景。

**继承自**：GemmUniversal基础模板（按`MatmulIterBatch<FixpOpt>`调度策略特化）

## 关联组件

| 组件 | 路径 |
|------|------|
| BlockMmad | [block_mmad_matmul_iterbatch.h](../../../../include/blaze/gemm/block/block_mmad_matmul_iterbatch.h)（[文档](../block/block_mmad_matmul_iterbatch.md)） |
| BlockScheduler | [block_scheduler_matmul_iterbatch.h](../../../../include/blaze/gemm/block/block_scheduler_matmul_iterbatch.h)（[文档](../block/block_scheduler_matmul_iterbatch.md)） |
| BlockEpilogue | [block_epilogue_iterbatch.h](../../../../include/blaze/epilogue/block/block_epilogue_iterbatch.h)（[文档](../../epilogue/block/block_epilogue_iterbatch.md)，仅ND_FIXPIPE_1_2） |
| 示例 | `examples/acl/batch_mat_mul/mat_mul_iterbatch/` |

## Params参数结构

| 字段 | 类型 | 说明 |
|------|------|------|
| problemShape | ProblemShape | 问题规模`(m, n, k, batch)`，BMM与TBMM共用，A/B/C的batch维一致 |
| mmadParams | BlockMmadParams | GM地址（a/b/c/bias，bias为nullptr表示无bias）与m/n/k、baseM/baseN/baseK、iterBatchL1/iterBatchL0 |
| epilogueParams | BlockEpilogueParams | 仅ND_FIXPIPE_1_2需要设置`cGmAddr`（ON_THE_FLY使用BlockEpilogueEmpty，无需设置） |
| schedulerParams | BlockSchedulerParams | 见[BlockSchedulerMatmulIterBatch Params](../block/block_scheduler_matmul_iterbatch.md#params参数结构)，含isHf32/l2CacheDisable |

## 支持范围

- 数据类型：float16, bfloat16, float32（FP32可选HF32模式，`schedulerParams.isHf32`）
- A/B/C batch维一致；bias广播至所有batch
- 输出模式：ON_THE_FLY（AIC_ONLY）/ ND_FIXPIPE_1_2（MIX_AIC_1_2）
- 多核调度：`tileNum = CeilDiv(batch, iterBatchL1)`，每个核从自身`blockIdx`起以`blockNum`为步长处理tile，尾组batch为余数
- TBMM的iterbatch准入和tiling计算继承BMM，补充MBK A布局；支持ND的普通矩阵内轴转置、MBK A、B单非连续和AB双非连续，NZ由basic承接。
- `NonContiguousType`复用NONE、PERM_X1、AB_TRANSPOSE和B_TRANSPOSE选择输入布局；LayoutA/LayoutB独立表示矩阵内轴转置。BMN使用输入类型，MBN显式选择`C/AC/BC/ABC_TRANSPOSE`；TBMM的scale/batch拆分沿用basic路径，不进入iterbatch。
- A的MBK布局GM逻辑stride为`(K,B*K,1)`；B的GM逻辑stride：NBK为`(K,1,B*K)`，KBN为`(N,B*N,1)`。
- L1/L0 batch数、基础块和Fixpipe选择沿用BMM；TBMM只补充非连续B的batch边界适配。
