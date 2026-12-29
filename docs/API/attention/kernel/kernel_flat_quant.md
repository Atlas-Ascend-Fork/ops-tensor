# Kernel Flat Quant

> [代码位置](../../../../include/blaze/attention/kernel/kernel_flat_quant.h)

## 功能说明

FlatQuant双矩阵乘 + AIV MX量化Kernel，AIC+AIV双核协同计算。AIC侧完成两阶段矩阵乘（A×P2→L1中间结果，P1×中间结果→L0C→UB），AIV侧从UB读取bf16中间结果执行MX FP4量化（eMax→scale→quant），输出量化后的FP4数据和E8M0 scale到GM。通过块内同步标志（`Gemm::Sync`）实现AIC-AIV跨核同步。

**继承自**：[AttentionUniversal基础框架](./kernel_universal.md)（SFINAE特化实现，匹配`KernelFlatQuant`）

## 特殊约束

### 双核协同模式

AIC和AIV必须同时参与计算：

- **AIC**：执行双矩阵乘（Phase 1: A×P2, Phase 2: P1×temp），通过Fixpipe将L0C结果写入UB
- **AIV**：从UB读取bf16数据，执行MX FP4量化，输出int8（FP4 packed）和scale到GM

### 跨核同步

使用`Gemm::Sync::NotifyVector` / `WaitForVector`（AIC侧）和`Gemm::Sync::NotifyCube` / `WaitForCube`（AIV侧）实现AIC↔AIV同步：

- 同步模式：`FLAT_QUANT_SYNC_MODE = 4`
- AIC→AIV标志：`FLAT_QUANT_SYNC_AIC_AIV_FLAG = 9`（偶数轮）
- AIC→AIV标志：`FLAT_QUANT_SYNC_AIC_AIV_FLAG + FLAT_QUANT_FLAG_ID_MAX = 25`（奇数轮）
- AIV→AIC标志：`FLAT_QUANT_SYNC_AIV_AIC_FLAG = 8`

轮次交替使用两组Flag ID，避免连续轮次之间的Flag覆盖。

### BlockMmad限制

仅支持调度策略为`BlockFlatQuant`的`BlockMmad`，即`BlockMmad::DispatchPolicy::ScheduleType`必须为`KernelFlatQuant`。

### BlockScheduler限制

使用`BlockSchedulerFlatQuant`调度器，按Batch维度切分任务。

### 输入矩阵语义

ProblemShape `(m, n, k, b)`在FlatQuant中的语义（四元素依次位于`MNK_M`/`MNK_N`/`MNK_K`/`MNK_B`位置）：

- **m**：M轴尺寸（A矩阵行数）
- **n**：N轴尺寸（P2矩阵尺寸，P1为`(m, m)`）
- **k**（K位置）：矩阵乘K维（A矩阵列数），FlatQuant中k == n（P2为n×n矩阵）
- **b**（B位置）：Batch数量，BlockSchedulerFlatQuant按此维度切分

GM地址映射：

- `aGmAddr`：A矩阵，形状`(m * b, k)`，NDExt布局
- `bGmAddr`（P1）：P1矩阵，形状`(m, m)`，NDExt布局
- `cGmAddr`（P2）：P2矩阵，形状`(n, n)`，NDExt布局

## 特殊常量

| 常量 | 值 | 说明 |
|------|------|------|
| FLAT_QUANT_SYNC_MODE | 4 | 块内AIC-AIV同步模式（SYNC_MODE_INTRA） |
| FLAT_QUANT_SYNC_AIV_AIC_FLAG | 8 | AIV→AIC同步标志ID |
| FLAT_QUANT_SYNC_AIC_AIV_FLAG | 9 | AIC→AIV同步标志ID |
| FLAT_QUANT_FLAG_ID_MAX | 16 | Flag ID偏移量上限（奇偶轮交替） |

## 类型别名

| 类型 | 说明 |
|------|------|
| BlockMmad | BlockMmad类型（继承自模板参数） |
| BlockScheduler | BlockScheduler类型（继承自模板参数） |
| BlockEpilogue | BlockEpilogue类型（继承自模板参数） |
| ProblemShape | 问题形状类型（继承自模板参数） |
| AType / BType / CType / OutType | 数据类型（继承自BlockMmad） |
| A_T / B_T | 底层数据类型（`AType::T` / `BType::T`） |
| L0CType | L0C累加类型，固定为`float` |
| TupleShape | `Shape<int64_t, int64_t, int64_t, int64_t>` |
| TupleL1L0Shape | `Shape<int64_t, int64_t, int64_t, int64_t>` |
| MakeLayoutA | A矩阵Layout构建器（nd_ext_layout_ptn） |
| MakeLayoutB | P1/P2矩阵Layout构建器（nd_ext_layout_ptn） |

## Params参数结构

### 结构定义

```cpp
struct Params {
    ProblemShape problemShape;          // 问题规模 (m, n, k, b)，FlatQuant 中 k == n
    BlockMmadParams mmadParams;         // BlockMmad 参数
    BlockEpilogueParams epilogueParams; // BlockEpilogue 参数
    BlockSchedulerParams schParams;     // BlockScheduler 参数
};
```

### 参数详解

#### ProblemShape参数

| 参数 | 类型 | 说明 | 示例 |
|------|------|------|------|
| m | int64_t | M轴尺寸 | 128 |
| n | int64_t | N轴尺寸（P2矩阵尺寸，P1为`(m, m)`） | 128 |
| k（K位置） | int64_t | 矩阵乘K维（A矩阵列数），FlatQuant中k == n | 128 |
| b | int64_t | Batch数量（B位置，调度维度） | 64 |

#### BlockMmad参数

详见[BlockMmadFlatQuant Params](../block/block_mmad_flat_quant.md#params参数结构)

#### BlockScheduler参数

详见[BlockSchedulerFlatQuant Params](../block/block_scheduler_flat_quant.md#params参数结构)

#### BlockEpilogue参数

详见[BlockEpilogueFlatQuant Params](../../epilogue/block/block_epilogue_flat_quant.md#params参数结构)

## 公共成员方法（Public API）

### 构造函数

```cpp
__aicore__ inline AttentionUniversal()
```

功能：构造AttentionUniversal（KernelFlatQuant）对象。

### 析构函数

```cpp
__aicore__ inline ~AttentionUniversal()
```

功能：析构AttentionUniversal（KernelFlatQuant）对象。

### operator函数

```cpp
__aicore__ inline void operator()(Params& params)
```

功能：执行FlatQuant Kernel计算。

执行流程：

```text
Init：设置问题规模、GM 地址
    ↓
BlockScheduler 初始化（Batch 迭代切分）
    ↓
Block 索引检查：超出实际核数则返回
    ↓
BlockMmad 初始化（L1/L0/L0C 缓冲管理）
    ↓
BlockEpilogue 初始化（UB Tensor、GM GlobalTensor）
    ↓
创建 GM Tensor (A, P1, P2)
    ↓
Tile 循环遍历：
    ├── AIC 路径：
    │   ├── 等待 AIV→AIC Flag（非首轮）
    │   ├── Slice A 矩阵（按 batch 偏移）
    │   ├── BlockMmad 执行双矩阵乘（A×P2→L1, P1×temp→UB）
    │   └── 设置 AIC→AIV Flag
    └── AIV 路径：
        ├── 等待 AIC→AIV Flag
        ├── BlockEpilogue 执行 MX FP4 量化
        └── 设置 AIV→AIC Flag（非末轮）
```

## Tile循环策略

### FlatQuant特有的循环策略

```cpp
for (int64_t tileIdx = curBlockIdx; tileIdx < blockNums; tileIdx += coreNums) {
    // roundIdx = tileIdx / coreNums  —— 当前迭代轮次
    // iterBatch = 当前 tile 的 batch 迭代数
    // batchOffset = 当前 tile 的 batch 起始偏移

    if ASCEND_IS_AIC {
        // 非首轮等待 AIV 完成上一轮的量化
        if (roundIdx > 0) {
            Gemm::Sync::WaitForVector<SYNC_MODE, PIPE_FIX>(AIV_AIC_FLAG [+ FLAG_ID_MAX if even round]);
        }
        // AIC 双矩阵乘
        blockMmadOp(gmBlockA, gmP1, gmP2, blockShape, isFirstRound);
        // 通知 AIV 数据已准备好
        Gemm::Sync::NotifyVector<SYNC_MODE, PIPE_FIX>(AIC_AIV_FLAG [+ FLAG_ID_MAX if odd round]);
    }
    if ASCEND_IS_AIV {
        // AIV 等待 AIC 完成
        Gemm::Sync::WaitForCube<SYNC_MODE, PIPE_V>(AIC_AIV_FLAG);
        // AIV MX 量化
        epilogueOp(batchOffset, iterBatch);
        // 非末轮通知 AIC 可以继续
        if (tileIdx + coreNums < CeilAlign(blockNums, coreNums)) {
            Gemm::Sync::NotifyCube<SYNC_MODE, PIPE_MTE3>(AIV_AIC_FLAG);
        }
    }
}
```

说明：

- **stride策略**：block按`coreNums` stride遍历tile
- **轮次交替Flag**：偶数轮用`AIC_AIV_FLAG`，奇数轮用`AIC_AIV_FLAG + FLAG_ID_MAX`，避免Flag覆盖
- **AIV subBlock分发**：`roundIdx & 1 == GetSubBlockIdx()`控制子块处理
- **isFirstRound**：`tileIdx < coreNums`时为true，控制P1/P2首次加载到L1

## 调用示例

### Kernel组装与调用

```cpp
// ============== 1. 类型定义 ==============
using AType = bfloat16_t;
using BType = bfloat16_t;
using CType = bfloat16_t;
using OutType = bfloat16_t;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutOut = LayoutC;

// ============== 2. ProblemShape 定义 ==============
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

// ============== 3. DispatchPolicy 组装 ==============
using DispatchPolicy = Blaze::Attention::BlockFlatQuant<>;

// ============== 4. BlockScheduler 组装 ==============
using BlockScheduler = Blaze::Attention::Block::BlockSchedulerFlatQuant<ProblemShape>;

// ============== 5. BlockMmad 组装 ==============
using BlockMmad = Blaze::Attention::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA,
    BType, LayoutB, OutType, LayoutC, CType, LayoutOut>;

// ============== 6. BlockEpilogue 组装 ==============
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFlatQuant<
    bfloat16_t, fp4x2_e2m1_t, uint8_t>;

// ============== 7. Kernel 组装 ==============
using FlatQuantKernel = Blaze::Attention::Kernel::AttentionUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

// ============== 8. Params 构造 ==============
using Params = typename FlatQuantKernel::Params;
Params params;

// --- ProblemShape 参数 ---
params.problemShape = {m, n, k, batch};   // FlatQuant 中 k == n（P2 为 n×n 矩阵）

// --- BlockMmad 参数 ---
params.mmadParams.aGmAddr = aGM;       // A 矩阵 GM 地址
params.mmadParams.bGmAddr = p1GM;      // P1 矩阵 GM 地址
params.mmadParams.cGmAddr = p2GM;      // P2 矩阵 GM 地址
params.mmadParams.problemShape = {m, n, k, batch};   // FlatQuant 中 k == n
params.mmadParams.tileL1 = {m * iterBatch, n, n, iterBatch};
params.mmadParams.tileL0 = {0, 0, baseK, 0};
params.mmadParams.hasP2 = true;

// --- BlockScheduler 参数 ---
params.schParams.iterBatch = iterBatch;
params.schParams.dstTypeMax = 6.0f;       // 预留字段，调度器当前不读取（可省略）
params.schParams.invDstTypeMax = 1.0f / 6.0f;  // 预留字段，调度器当前不读取（可省略）

// --- BlockEpilogue 参数 ---
params.epilogueParams.outGmAddr = outGM;    // 量化输出 GM 地址
params.epilogueParams.scaleGmAddr = scaleGM; // Scale 输出 GM 地址
params.epilogueParams.problemShape = {m, n, k, batch};   // FlatQuant 中 k == n
params.epilogueParams.dstTypeMax = 6.0f;
params.epilogueParams.invDstTypeMax = 1.0f / 6.0f;

// ============== 9. Kernel 调用 ==============
FlatQuantKernel kernel;
kernel(params);
```

## 数据流

### 存储层次

```text
GM (A, P1, P2) → L1 (AIC Phase1: A×P2) → L0C → L1 (temp)
                                                         ↓
                       L1 (P1, temp) → L0 (AIC Phase2: P1×temp) → L0C → UB
                                                                          ↓
                                              Gemm::Sync (AIC→AIV)
                                                                          ↓
                                              AIV: UB → MX FP4 Quant → GM (Output + Scale)
```

### AIC-AIV同步时序

```text
Round 0:
  AIC: 双矩阵乘 → SetFlag(AIC_AIV_FLAG=9)
  AIV: WaitFlag(AIC_AIV_FLAG=9) → MX量化 → SetFlag(AIV_AIC_FLAG=8)

Round 1:
  AIC: WaitFlag(AIV_AIC_FLAG=8) → 双矩阵乘 → SetFlag(AIC_AIV_FLAG + FLAG_ID_MAX=25)
  AIV: WaitFlag(AIC_AIV_FLAG=9) → MX量化 → SetFlag(AIV_AIC_FLAG=8)

Round 2:
  AIC: WaitFlag(AIV_AIC_FLAG + FLAG_ID_MAX=24) → 双矩阵乘 → SetFlag(AIC_AIV_FLAG=9)
  ...
```

说明：AIC侧`NotifyVector(id)`会同时置位`id`与`id + FLAG_ID_MAX`两个标志（见`Gemm::Sync`封装），AIV侧固定调用`WaitForCube(AIC_AIV_FLAG)`等待；AIC等待侧按轮次奇偶交替`AIV_AIC_FLAG` / `AIV_AIC_FLAG + FLAG_ID_MAX`。

## 性能优化建议

### iterBatch配置

- `iterBatch`控制每个tile处理的batch迭代数，影响L1空间占用和并行度
- 较大的`iterBatch`减少调度开销但增加L1压力
- 建议`iterBatch`使`m * iterBatch`对齐到`BLOCK_CUBE`（16）

### baseK配置

- `baseK`控制L0 K轴切分粒度，影响L0A/L0B双缓冲效率
- 建议`kL1 / baseK`为整数，减少尾块开销

### AIC-AIV流水线

- 偶数/奇数轮交替Flag确保AIC和AIV流水线并行
- 首轮P1/P2加载到L1后复用，避免重复搬运

### 适用场景

- Attention场景中的双矩阵乘 + 在线量化
- 需要AIC矩阵乘与AIV向量量化融合的场景
