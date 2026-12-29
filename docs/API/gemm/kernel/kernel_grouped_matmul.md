# Kernel Grouped Matmul（非量化Grouped Matmul）

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_grouped_matmul.h)

## 功能说明

`GemmUniversal`针对`KernelGroupedMmadNoQuant`调度策略的特化实现，是**非量化Grouped Matmul**（x/weight/out均为FLOAT16/BFLOAT16/FLOAT32）的Tensor API Kernel。每个group执行`y = x @ weight (+ bias)`，group间按groupType切分M轴或K轴，或各自独立（不分组）。

支持的核心能力：

| 能力 | 说明 |
|------|------|
| groupType = -1（不分组） | x/weight/y均为多tensor，各组独立matmul，groupList不参与形状与寻址 |
| groupType = 0（M轴分组） | s-s-s / s-m-s / m-m-s三种tensor组合；M分布由groupList给出 |
| groupType = 2（K轴分组） | s-s-s（y为`[G, M, N]`）/ s-m-m（y为多tensor）；x必须转置为`[K, M]` |
| groupListType = 0/1/2 | 累积和 / 各组大小 / 稀疏`[E, 2]`对（仅M轴分组） |
| weight ND / NZ | NZ权重按`[n/c0, k/16, 16, c0]`帧排布，偏移走NZ对齐尺寸 |
| AIC+AIV协同 | 普通GMM在K轴分组时由AIV对空K组（k = 0）补零。融合SwiGLU时，AIV处理每个有效输出块 |
| 非量化SwiGLU | M轴分组，单X、单Weight、单Y，三者同为FP16或同为BF16，输出形状为`[M, N/2]`。见[N方向配对分块](#非量化swiglu的n方向配对分块) |

**框架参考**：[Kernel基础框架](./kernel.md)

## 模板参数

| 参数 | 说明 |
|------|------|
| `ProblemShape_` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>`，即 (m, n, k, batch) |
| `BlockMmad_` | 计算组件，DispatchPolicy的ScheduleType必须为`KernelGroupedMmadNoQuant` |
| `BlockEpilogue_` | 普通GMM可用`BlockEpilogueEmpty`。非量化SwiGLU使用[直出后处理](#非量化swiglu的后处理组装) |
| `BlockScheduler_` | 调度组件，固定为[BlockSchedulerGmmNoQuant](../block/block_scheduler_grouped_matmul.md) |

由`BlockMmad_`派生的编译期常量：

| 常量 | 说明 |
|------|------|
| `TRANS_A` | x转置（K轴分组时为true，x数据排布为`[K, M]`） |
| `TRANS_B` | weight转置 |
| `WEIGHT_NZ` | weight为FRACTAL_NZ格式 |
| `ENABLE_SWIGLU` | DispatchPolicy的`FUSED_OP_TYPE`为`OP_TYPE_SWIGLU`时启用非量化SwiGLU |
| `ENABLE_INPLACE_ADD` | DispatchPolicy的OUTPUT_MODE为INPLACE_ADD时启用FP32原子加输出（本特化当前由OVERWRITE路径使用） |

## 数据结构

### GMMTiling

```cpp
struct GMMTiling {
    uint32_t groupNum;        // matmul 组数
    int32_t  groupType;       // -1 不分组 / 0 M 轴分组 / 2 K 轴分组
    uint32_t groupListType;   // 0 累积和 / 1 各组大小 / 2 稀疏对
    uint64_t singleX;         // x 是否单 tensor（1 单 / 0 多）
    uint64_t singleWeight;    // weight 是否单 tensor
    uint64_t singleY;         // y 是否单 tensor
    uint32_t hasBias;         // 是否携带 bias
    uint32_t weightNoL2Cache; // weight 是否禁用 L2 缓存
};
```

### Params

| 字段 | 说明 |
|------|------|
| `problemShape` | 初始问题规模；单tensor场景的N/K基准值（M或K每组按groupType被splitValue覆盖） |
| `mmParams` | `BlockMmad::Params`，包含输入输出地址和L1/L0分块。多张量列表通过`ListTensorDesc`解析。非量化SwiGLU使用X、Weight和groupList的数据地址，Y由`epilogueParams.yGmAddr`指定 |
| `epilogueParams` | 后处理参数 |
| `schedulerParams` | 调度器参数，见[BlockSchedulerGmmNoQuant](../block/block_scheduler_grouped_matmul.md) |
| `gmmParams` | `GMMTiling` |

### 非量化SwiGLU的N方向配对分块

以下约束仅适用于`OP_TYPE_SWIGLU`。使用`groupType = 0`、`groupListType = 0/1`、单X、单Weight、单Y、无矩阵乘偏置和单UB槽（`mmParams.ubDB = 1`）。单AIV和双AIV使用相同的N方向分块规则。

`problemShape`中的N是矩阵乘的完整列数。调度器按输出宽度`N/2`分块。若一个任务输出`w`列，Cube需要计算左、右分支各`w`列，并通过一次Fixpipe迭代交付这`2w`列。各字段的单位均为元素。

| 字段 | 含义 | 合法示例 |
|---|---|---:|
| `schedulerParams.baseN` | 一个调度块的最大输出列数，必须大于0 | 128 |
| `mmParams.nL1` | 两个分支的完整块宽，等于`2 * schedulerParams.baseN` | 256 |
| `mmParams.nL0` | 必须等于`mmParams.nL1`，避免在块内再次沿N拆分 | 256 |

校验针对配置的块宽。若上例中尾块仅剩64个输出列，Cube实际交付128列，两个分支仍在同一次迭代内完成。调用方无需为尾块修改上述参数。

[BlockMmad](../block/block_mmad_matmul_fixpipe_opti.md)每轮N迭代等待一次ACK，写入UB后发送一次READY。每个参与的AIV对一个调度任务只等待一次READY，处理完成后归还一次ACK。例如将上表的`nL0`改为128，满块会触发两轮Fixpipe，而AIV只消费一次，可能读到不完整的左右分支并导致后续等待无法结束。

`IsValidGroupParams`在初始化调度器和发送首次ACK前检查上述三项宽度。若不满足约束，AIC和AIV均直接返回，不计算或写回Y。Kernel的`operator()`无返回状态，调用方应在构造参数时保证分块合法。普通GMM和量化路径沿用各自的分块规则。

### 非量化SwiGLU的后处理组装

对于`KernelGroupedMmadNoQuant`和`OP_TYPE_SWIGLU`的组合，X、Weight、Y的元素类型`T`同为`half`或同为`bfloat16_t`。Fixpipe传入FP32，后处理直接输出T。**第三个模板参数必须显式传`void`**。即使第四个参数为`true`，使用`fp8_e8m0_t`也会触发编译期断言。QGMM的直出组合仍可保留其原有Scale类型。

下例假设`mm`为外层已有的合法分块，`y`为输出GM地址。当前GroupedMatmulActivation入口要求完整的N、K均按128对齐，tiling将配对块宽`nL1`按32对齐。组装前应确保`mL1`、`nL1`为正且可用对应字段的类型表示。

```cpp
using Epilogue = Blaze::Epilogue::Block::BlockEpilogueSwigluMxQuant<T, float, void, true>;
const typename Epilogue::Params epilogueParams{
    y, nullptr, static_cast<uint32_t>(mm.mL1), static_cast<uint32_t>(mm.nL1),
    0U, 2U, clampLimit, gluAlpha, gluBias};  // scaleAlg = 0, swigluMode = 2
```

最后三个参数使用有限的`float`，且`clampLimit > 0`。将上述结构体传给`Kernel::Params::epilogueParams`。调用方还须使实际启动的AIV数与下表所选策略一致。

| 字段 | 单AIV | 双AIV |
|---|---|---|
| Fixpipe策略及`mmParams.splitM` | `ND_ALIG_1V1_FIXPIPE`，0 | `ND_ALIG_1V2_FIXPIPE`，1 |
| `schedulerParams.baseM`和`epilogueParams.baseM` | 均为`mmParams.mL1` | 均为`mmParams.mL1`，无需预先平分 |
| `epilogueParams.baseN` | `mmParams.nL1` | `mmParams.nL1` |
| `schedulerParams.baseN` | `mmParams.nL1 / 2` | `mmParams.nL1 / 2` |

例如`mL1=192, nL1=nL0=256`时，调度器填写`(192, 128)`，后处理填写`(192, 256)`。单AIV的FP32输入占192KiB。若把后处理宽度误填为128或沿用默认零值，原本从128 KiB开始的输出会与输入重叠。Kernel在首次同步前同时校验两种模式的尺寸，发现不一致即返回。调用方还需按[后处理UB容量要求](../../epilogue/block/block_epilogue_swiglu_mx_quant.md#非量化直出的ub容量)核对平台可用空间。

## 场景矩阵与寻址语义

> 下表描述普通GMM。“单/多”指aclTensorList的元素个数。tiling层可能将部分组合归一化（见下表备注）。

| groupType | x | weight | y | groupList | 寻址语义 |
|:---:|:---:|:---:|:---:|:---|:---|
| -1 | 多 | 多 | 多 | 不消费 | 各组独立：`x_i @ weight_i → y_i`，M/N/K全部来自各tensor描述符 |
| 0 | 单 | 单 | 单 | 必传 | y单tensor按`Σm_g×n`顺序堆叠；weight单tensor `[G, K, N]`按组偏移（sparse时按实际组索引直接定位） |
| 0 | 单 | 多 | 单 | 必传 | weight tensor list按组索引（sparse时按实际组索引）选tensor |
| 0 | 多 | 多 | 单 | 可选 | **tiling归一化为groupType = -1**：groupList不参与形状与寻址，M取自各x描述符，dense寻址 |
| 2 | 单(转置) | 单 | 单`[G,M,N]` | 必传 | weight `[K, N]`按K行段偏移；y按组连续 |
| 2 | 单(转置) | 多 | 多 | 可选 | 各weight只存本组K段`[k_g, N]`；y各组独立 |

### 稀疏groupList（groupListType = 2）语义

- 形状`[E, 2]`，每行`[实际组索引, 组大小]`，**非零组前置**，空组（size = 0）后置
- 仅M轴分组（attr层groupType = 0）支持；m-m-s归一化为-1后按dense语义处理（groupList不参与形状与寻址）
- 主循环逐条目解析，**两个索引分离**：
  - `loopIdx`（条目位置）——读取第二列作为该组M大小（splitValue）
  - `groupIdx`（实际组索引）——被第一列**覆写**，用于s-m-s的weight/bias tensor list **选tensor**，并经`SetGroupIdx`喂调度器完成s-s-s的weight/bias单tensor存储**直接定位**
- x/y与weight/bias寻址基准不同：x/y单tensor只含非空组数据、按条目出现顺序堆叠，偏移走**条目序累加**（dense/sparse一致）
- 遇到首个空组（M ≤ 0）即break——非零组前置契约保证后续全空
- 支持域（attr层）：详见算子对外接口文档（aclnnGroupedMatmulV5，Ascend 950非量化约束）

## 执行流程

下图描述普通GMM的执行流程。融合SwiGLU时，AIC和AIV共同遍历有效块，按上文的配对规则传递结果。

```text
operator()
    ├─ 参数校验（IsValidGroupParams）
    ├─ 按 groupListType 展开 groupList GM 布局（sparse 为 [2E]）
    ├─ AIV: ProcessEmptyGroups —— 仅 split-K，对 k=0 组并发清零 y 输出段
    └─ AIC: 逐条目循环（loopIdx）
         ├─ sparse + M 分组：读 groupList 第一列实际组索引覆写 groupIdx，
         │    并 SetGroupIdx 喂调度器（单 weight 存储直接定位）
         ├─ GetSplitValueFromGroupList(gmGroupList, loopIdx) —— 按条目位置读取
         │    （cumsum 差分 / count 直读 / sparse 第二列）
         ├─ PrepareGroup(groupIdx, splitValue)
         │    ├─ SetProblemShape: 组内问题规模（M/K 轴被 splitValue 覆盖）
         │    └─ scheduler.UpdateNextGroup: 组偏移 + 组内块调度状态推进
         ├─ M/N/K 任一 ≤ 0 → continue（sparse+M分组 且 M≤0 → break）
         └─ ProcessSingleGroup
              ├─ 组内 shape 逐块切片（ND/NZ 布局）
              ├─ weight L2 hint（weightNoL2Cache && mL1 > m 时禁用）
              └─ blockMmad_(blockA, blockB, blockBias, blockC, blockShape) 逐 tile 计算
```

### SetProblemShape的shape来源

| 条件 | M来源 | N/K来源 |
|------|--------|----------|
| 非single-tensor（任一x/weight为多tensor） | x描述符第一维（TRANS_A时第二维） | weight描述符（sparse时按实际组索引选取） |
| single-tensor + split-K且groupIdx == 0 | x描述符（覆盖tiling初值） | tiling |
| 其他single-tensor | 上一组值 → 被splitValue覆盖（M或K） | tiling |

### ProcessEmptyGroups（AIV补零）

仅当`groupType == SPLIT_K`且groupList非空时工作：MIX_AIC_1_2下按`logicalCore × taskRatio`将空组（k = 0）的`M×N`输出区间切给各AIV子核并发写零，保证输出完整。

## 特殊约束

- **普通GMM校验规则**（IsValidGroupParams，OVERWRITE路径）：groupType ∈ {-1, 0, 2}；groupListType ∈ {0, 1, 2}；groupType ≠ -1时必须携带groupList。tiling层负责attr层契约（sparse仅M轴分组）与m-m-s归一化，kernel对归一化后的 (-1, 2) 组合按dense语义放行
- **实现注记（groupList读取）**：主循环对每个条目调用`GetSplitValueFromGroupList`读取groupList；因此groupNum > 0时host须提供合法groupList GM buffer
- **INPLACE_ADD路径**仅接受dense groupListType {0, 1} + split-K + 单tensor + 无bias
- **NZ weight**：要求`k % 16 == 0`且`n % c0 == 0`（c0 = 32/元素大小）；组偏移按`CeilAlign(n, c0) × CeilAlign(k, 16)`对齐
- **x转置**（TRANS_A）仅用于K轴分组，数据排布`[K, M]`

## 使用示例

完整CSV驱动的端到端样例（数据生成/tiling构造/ACL启动/精度验证）见
`examples/acl/grouped_matmul/grouped_matmul_no_quant/`，覆盖普通GMM场景。
