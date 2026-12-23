# Kernel Qbmm Mix
> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_mix.h)

## 功能说明
该 Kernel 支持多 Batch 广播和尾块切分。AIC 在 L0C 中完成矩阵乘累加，通过 Fixpipe（NoQuant）将 int32 或 fp32 累加结果搬到 UB。
AIV 以 fp32 执行反量化，加上可选的浮点 bias，转换为 `BlockEpilogue::OutType` 后写回 GM。

**继承自**：[Kernel Matmul 基础框架](./kernel.md)
**配套组件**：[block_mmad_a8w8_mix](../block/block_mmad_a8w8_mix.md)（AIC 矩阵乘）+ [block_epilogue_dequant](../../epilogue/block/block_epilogue_dequant.md)（AIV 反量化）

## 特殊约束

### 调度策略限制
仅匹配 `BlockMmad::DispatchPolicy::ScheduleType == KernelMmadWithScaleMix` 的特化（见 [dispatch_policy](../../../../include/blaze/gemm/policy/dispatch_policy.h) 的 `MatmulWithScaleMix`）。该 Kernel 通过模板 SFINAE（`enable_if_t<is_same_v<KernelMmadWithScaleMix, ScheduleType>>`）与其它 `GemmUniversal` 特化区分。

### 计算模式
AIC + AIV 双核：

- `ASCEND_IS_AIC` 在 int8 输入时可用 int32 bias 初始化累加器，HiF8 和 FP8 输入使用 fp32 累加。
- `ASCEND_IS_AIV`：执行 dequant 向量后处理，写最终结果到 GM。

### 量化格式支持

Kernel 在模板实例化时通过 `static_assert` 校验以下组合：

- A/B 支持 `int8_t` 同型、`hifloat8_t` 同型，以及 `fp8_e4m3fn_t` / `fp8_e5m2_t` 的 FP8 组合。
- `BlockEpilogue::OutType` 独立于 A/B 类型进行校验，可取 `half`、`bfloat16_t`、`float` 或 `hifloat8_t`。
- `LayoutA` 支持 ND/DN，`LayoutB` 支持 ND/DN/NZ/ZN。
- `BlockEpilogue::L0CType` 必须与 `BlockMmad::L0CType` 一致。int8 输入对应 `int32_t`，HiF8 和 FP8 输入对应 `float`。

使用 `BlockEpilogueDequant` 时，实际的浮点 bias 类型由 `epilogueParams.biasDtype` 指定。算子可以进一步限制输入、输出、bias 和 scale 的组合。

`BlockMmad` 的 `LayoutC` 和 `LayoutBias` 是占位标签。L0C 到 UB 的搬运和 epilogue 写回均使用 ND 布局。

x2Scale 支持 per-channel / per-tensor，x1Scale 支持 per-token / per-tensor，也可以省略。各模式的类型要求见
[Block Epilogue Dequant](../../epilogue/block/block_epilogue_dequant.md)。

### BlockScheduler 限制
`BlockSchedulerQuantBatchMatmulV3` 支持尾块切分（mTailTile / nTailTile）。

### Batch 维度限制
支持 4 维 Batch 广播。每一维的 `batchA` 和 `batchB` 分别为 1 或等于对应的 `batchC`。`batchC1` 到 `batchC4` 均须大于 0，任一为 0 时 `ProcessWithBatch` 直接返回。

## 特殊成员方法

### 构造/析构函数
```
__aicore__ inline GemmUniversal()
__aicore__ inline ~GemmUniversal()
```

### 特殊模板参数
```
template <
    class ProblemShape,      // 问题形状类型 (m, n, k, batch)
    class BlockMmad,         // BlockMmad（A8W8 MIX），ScheduleType 必须为 KernelMmadWithScaleMix
    class BlockEpilogue,     // BlockEpilogueDequant（AIV 反量化后处理）
    class BlockScheduler>    // BlockSchedulerQuantBatchMatmulV3 调度器
```

### 模板参数说明
| 参数 | 说明 |
|------|------|
| ProblemShape | 问题形状类型，包含 m、n、k、b（batch） |
| BlockMmad | A8W8 MIX BlockMmad，基于 `MatmulWithScaleMix` 调度策略 |
| BlockEpilogue | `BlockEpilogueDequant`，AIV 侧反量化后处理 |
| BlockScheduler | BlockSchedulerQuantBatchMatmulV3 调度器 |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| WEIGHT_NZ | B 矩阵是否为 NZ 格式（继承自 BlockMmad） |
| TRANS_A / TRANS_B | A/B 是否转置（继承自 BlockMmad） |
| IS_ATOMIC_ADD | 是否启用 Atomic Add（继承自 BlockMmad::DispatchPolicy） |
| C0_SIZE | 由 `asc::te::c0_element<AType>` 决定 |
| MakeLayoutA / MakeLayoutB | A/B 的 FrameLayout 构建器 |

## 特殊数据结构

### Params
```
struct Params {
    ProblemShape problemShape;       // 问题 shape (m, n, k, batch)
    BlockMmadParams mmadParams;        // A/B 地址、可选的 int32 bias 和切分参数
    BlockSchedulerParams schParams;  // scheduler 参数（含 mTailTile / nTailTile）
    QBMMTiling qbmmParams;           // QBMM 特有 tiling
    EpilogueParams epilogueParams;   // dequant epilogue 参数
};
```

### QBMMTiling
```
struct QBMMTiling {
    uint32_t batchA1, batchA2, batchA3, batchA4;
    uint32_t batchB1, batchB2, batchB3, batchB4;
    uint32_t batchC1, batchC2, batchC3, batchC4;
    uint32_t biasThreeDim;     // bias 是否为 3 维（按 batch 偏移）
    uint32_t x1QuantMode;      // x1（per-token / per-tensor）量化模式
    uint32_t x2QuantMode;      // x2（per-channel / per-tensor）量化模式
    uint32_t kAL1, kBL1;       // A/B 的 L1 K 轴切分
    uint32_t nBufferNum;       // L1 缓冲数量
    uint32_t baseM, baseN, baseK;  // L0 tile 形状
    uint32_t isBias;           // 是否启用 bias
    uint32_t dbL0C;            // L0C 双缓冲标志（>1 启用 ping-pong）
    uint32_t bMustHitL2 = 1U;  // B 是否必须保留在 L2 Cache
};
```

`bMustHitL2` 为 1 时，B 矩阵的 `L2CacheHint` 设置为 `NORMAL`；为 0 时，Kernel 根据当前 tile 动态设置为 `NORMAL` 或 `DISABLE`。仅当当前 M tile 覆盖完整 M，且 B 已转置或当前 N tile 按 128 Bytes 对齐时，设置为 `DISABLE`。

## 特殊成员方法

### Init函数
```
__aicore__ inline void Init(const Params& params)
```
功能：设置 bias 三维标志；AIC 侧记录 A/B 的 GM 基址。

### Run函数
```
__aicore__ inline void Run(const Params& params)
```
执行流程：
1. `Init(params)` 设置标志与 GM 基址。
2. 构造 BlockScheduler。
3. AIC：用 `{baseM, baseN, baseK}` 与 `kAL1/kBL1/nBufferNum/dbL0C` 初始化 BlockMmad。
4. AIV：用 `epilogueParams` 初始化 BlockEpilogueDequant。
5. 单 Batch（`b == 1`）直接调用 `ProcessSingleBatch`。多 Batch 由 `ProcessWithBatch` 逐批更新地址后调用 `ProcessSingleBatch`。

### ProcessWithBatch函数
```
__aicore__ inline void ProcessWithBatch(const Params& params, BlockScheduler& bs)
```
功能：4 维 Batch 循环，逐 Batch 更新 A/B/C 偏移并调用 `ProcessSingleBatch`。
说明：进入除法前对 `batchC1..C4 == 0` 做防御（除零即返回）；尾块更新状态
`needUpdateTail_` 会跨 Batch 保持，并计入剩余 Batch 的 tile 数（`restBatch * GetTotalCnt()`），
保证多 Batch + tail-split 不会错位。

### ProcessSingleBatch函数
```
__aicore__ inline void ProcessSingleBatch(
    const Params& params, BlockScheduler& bs, uint64_t restBatch, bool isTailRound)
```
执行流程（每个 tile）：
1. 取 tile 坐标 (mPos, nPos) 与形状 (curM, curN)。
2. **AIC**：必要时 `WaitForVector()`；Slice A/B 到当前 tile；按 `CeilAlign(curN, L0C_ALIGN)` 对齐 UB 行距（与 AIV 读取行距一致，避免 N-tail 错位）；调用 BlockMmad 写 L0C→UB；`NotifyVector()`。
3. **AIV**：`WaitForCube()`；计算 scale/ptScale/bias/C 偏移（bias 三维时叠加 `batchCOffset_ * n`）；调用 BlockEpilogueDequant；`NotifyCube()`。

### AIC<->AIV 同步
| 方法 | 作用 |
|------|------|
| NotifyVector / WaitForVector | AIC 通知 / 等待 AIV（PIPE_FIX，flag 0 与 0+16） |
| NotifyCube / WaitForCube | AIV 通知 / 等待 AIC（PIPE_V，flag 0） |

## 调用示例

可运行的 [quant_batch_matmul_mix 样例](../../../../examples/acl/quant_batch_matmul/quant_batch_matmul_mix/README.md) 中，CSV 用例 `qbmm_mix` 使用 int8 输入、fp16 输出。

以下组装示例使用 `int8_t` 输入、`bfloat16_t` 输出和可选的浮点 bias。GM 地址和切分参数由调用方传入。

### 组件组装

```cpp
using AType = int8_t;
using BType = int8_t;
using OutType = bfloat16_t;
using BiasType = int32_t;
using X2ScaleType = float;
using X1ScaleType = float;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using BTypeTuple = AscendC::Std::tuple<BType, X2ScaleType>;

constexpr uint64_t FULL_LOAD_MODE = Blaze::Gemm::NONE_FULL_LOAD_MODE;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMix<FULL_LOAD_MODE, false>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BTypeTuple, LayoutB,
    OutType, LayoutC, BiasType, LayoutBias>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueDequant<
    OutType, BiasType, X2ScaleType, X1ScaleType, typename BlockMmad::L0CType>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, FULL_LOAD_MODE, LayoutA, LayoutB, AType>;
using QBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

### 参数准备与 Kernel 执行

```cpp
QBMMKernel::Params params{};
params.problemShape = {m, n, k, batch};

params.mmadParams.aGmAddr = x1GM;
params.mmadParams.bGmAddr = x2GM;
params.mmadParams.problemShape = params.problemShape;
params.mmadParams.l0TileShape = {baseM, baseN, baseK, 0};
params.mmadParams.kAL1 = kAL1;
params.mmadParams.kBL1 = kBL1;
params.mmadParams.l1BufferNum = nBufferNum;
params.mmadParams.enableL0CPingPong = dbL0C > 1U;

params.schParams = {baseM, baseN, mTailTile, nTailTile,
                    mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain};

params.qbmmParams.batchA1 = batchA1;
params.qbmmParams.batchA2 = batchA2;
params.qbmmParams.batchA3 = batchA3;
params.qbmmParams.batchA4 = batchA4;
params.qbmmParams.batchB1 = batchB1;
params.qbmmParams.batchB2 = batchB2;
params.qbmmParams.batchB3 = batchB3;
params.qbmmParams.batchB4 = batchB4;
params.qbmmParams.batchC1 = batchC1;
params.qbmmParams.batchC2 = batchC2;
params.qbmmParams.batchC3 = batchC3;
params.qbmmParams.batchC4 = batchC4;
params.qbmmParams.biasThreeDim = biasThreeDim;
params.qbmmParams.x1QuantMode = x1QuantMode;
params.qbmmParams.x2QuantMode = x2QuantMode;
params.qbmmParams.kAL1 = kAL1;
params.qbmmParams.kBL1 = kBL1;
params.qbmmParams.nBufferNum = nBufferNum;
params.qbmmParams.baseM = baseM;
params.qbmmParams.baseN = baseN;
params.qbmmParams.baseK = baseK;
params.qbmmParams.isBias = isBias;
params.qbmmParams.dbL0C = dbL0C;
params.qbmmParams.bMustHitL2 = bMustHitL2;

params.epilogueParams.x2ScaleGmAddr = scaleGM;
params.epilogueParams.x1ScaleGmAddr = perTokenScaleGM;
params.epilogueParams.biasGmAddr = biasGM;
params.epilogueParams.outGmAddr = yGM;
params.epilogueParams.m = m;
params.epilogueParams.n = n;
params.epilogueParams.baseM = baseM;
params.epilogueParams.baseN = baseN;
params.epilogueParams.x1QuantMode = x1QuantMode;
params.epilogueParams.x2QuantMode = x2QuantMode;
params.epilogueParams.isBias = isBias != 0U;
params.epilogueParams.biasDtype = biasDtype;

QBMMKernel kernel;
kernel(params);
```

## 数据流
```
AIC:  GM(A/B) → L1 → L0A/L0B → L0C(int32/fp32) --Fixpipe NoQuant--> UB
                                   │  (Sync::NotifyVector)
AIV:  UB(int32/fp32) → fp32 × x2Scale [× x1Scale] [+ bias] → Cast → GM(OutType)
```

## 性能优化建议
- `nBufferNum`：2 或 4，平衡 L1 容量与流水线并行度。
- `dbL0C > 1`：启用 L0C ping-pong，重叠 AIC 计算与 AIV 后处理。
- A 全载模式（`A_FULL_LOAD_MODE`）：A 常驻 L1，适用于大 K、小 M。
- 多 Batch 与尾块场景由 `needUpdateTail_` 和 `restBatch` 共同维护调度状态；修改其中一条
  处理路径时，需要同步检查另一条路径的状态更新逻辑。

## 适用场景

- 多 Batch 的 int8、HiF8 或 FP8 量化 Matmul。
- WeightNz（FRACTAL_NZ）权重布局下的量化 MatMul。
- 带 bias（bf16/fp16/fp32）的量化推理。
