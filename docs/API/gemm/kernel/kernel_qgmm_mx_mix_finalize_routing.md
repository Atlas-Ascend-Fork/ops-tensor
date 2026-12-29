# KernelQgmmMxMixFinalizeRouting

## 功能说明

`KernelQgmmMxMixFinalizeRouting`是`GroupedMatmulFinalizeRouting`的MX全量化TensorAPI Kernel。组件以分组矩阵乘的FP32累加结果为输入，在AIV侧完成logit乘法、输出类型转换和基于`rowIndex`的原子累加写回。

Kernel使用`BlockSchedulerGmmSwatWithTailSplit`在group内调度M/N tile，并通过AIC/AIV跨核flag约束MMAD、L0C到UB搬运和向量后处理的执行顺序。

## 模板约束

| 项目 | 约束 |
| --- | --- |
| A/B数据类型 | 同为MXFP8（E4M3或E5M2）或同为MXFP4（E2M1或E1M2）类型族 |
| WeightNZ | B布局为NZ/ZN时，仅允许E4M3/E4M3或E2M1/E2M1 |
| A布局 | ND |
| B布局 | ND、DN、NZ或ZN |
| MMAD输出 | FP32 |
| 最终输出 | FP32或BF16 |
| Bias | BF16；由`hasBias`指示是否参与MMAD |

以上为组件层模板约束。算子接口还会基于格式、架构和dtype施加更严格的校验。

## 参数

`Params`包含以下部分：

| 字段 | 说明 |
| --- | --- |
| `problemShape` | 初始M/N/K问题规模 |
| `blockMmadParams` | x、weight、scale、bias的GM地址及MMAD参数 |
| `prologueParams` | shared input、输出地址和shared input缩放参数 |
| `epilogueParams` | y、logit、rowIndex和epilogue参数 |
| `groupListGmAddr` | 分组列表GM地址 |
| `gmmParams` | group数、batch、shared input范围、基础tile、L1分块、scale分块、bias和L0C DB配置 |

`groupListType`为累计长度时，Kernel取相邻元素之差获得当前group的M；为长度列表时直接读取当前元素。

## 执行流程

1. AIV初始化并执行Prologue；当存在shared input时，将其按`residualScale`写入y的对应行。
2. AIC/AIV通过跨核flag建立首轮同步，AIV初始化Epilogue。
3. Kernel遍历groupList，调度当前group的M/N tile；WeightNZ场景按NZ存储规则计算weight和scale的组偏移。
4. AIC等待前一tile的AIV后处理完成，执行`BlockMmad`。MMAD结果保持FP32，并搬运至Epilogue提供的L0C-to-UB缓冲区。
5. AIC通知AIV。AIV等待该通知后执行Epilogue：乘logit、按输出类型完成转换，并按照`rowIndex`对y做原子加。
6. AIV通知AIC复用下一tile的L0C-to-UB缓冲；尾部等待确保最后一块后处理完成。

## 依赖组件

| 组件 | 作用 |
| --- | --- |
| `BlockMmadQGmmMx` | MX量化MMAD和scale处理 |
| Kernel内部Prologue | shared input预处理 |
| `BlockEpilogueFinalizeRouting` | logit融合、输出转换和原子写回 |
| `BlockSchedulerGmmSwatWithTailSplit` | group内SWAT调度和尾块切分 |

## 相关文件

- 实现：[kernel_qgmm_mx_mix_finalize_routing.h](../../../../include/blaze/gemm/kernel/kernel_qgmm_mx_mix_finalize_routing.h)
- Epilogue：[block_epilogue_finalize_routing.h](../../epilogue/block/block_epilogue_finalize_routing.md)
