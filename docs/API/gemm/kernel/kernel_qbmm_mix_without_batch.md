# Kernel Qbmm Mix Without Batch

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_mix_without_batch.h)

## 功能说明

该Kernel面向Batch为1的量化矩阵乘场景，省去多Batch广播和地址换算。
AIC通过Fixpipe（NoQuant）将int32或fp32累加结果搬到UB。AIV完成反量化、可选的浮点bias加法和输出转换。
数据类型和布局约束见[Kernel Qbmm Mix](./kernel_qbmm_mix.md#量化格式支持)。

**继承自**：[Kernel Matmul基础框架](./kernel.md)
**配套组件**：[block_mmad_a8w8_mix](../block/block_mmad_a8w8_mix.md) + [block_epilogue_dequant](../../epilogue/block/block_epilogue_dequant.md)

## 与带Batch版本的差异

| 维度 | kernel_qbmm_mix | kernel_qbmm_mix_without_batch |
|------|-----------------|-------------------------------|
| 类名 | `GemmUniversal<...>`（SFINAE特化） | `GemmUniversal<...>`（`KernelMmadWithScaleMixWithoutBatch`特化） |
| Batch | 4维Batch广播并跨Batch维护尾块状态 | 仅单Batch，无Batch偏移逻辑 |
| 尾块切分 | 通过`needUpdateTail_`和`restBatch`跨Batch更新 | 单轮判断即可 |
| QBMMTiling | 包含A/B/C的12个Batch维度、量化模式和切分参数等 | 仅包含B的L2 Cache控制字段 |
| 偏移计算 | 含`batchCOffset_` | `mPos * n + nPos` |

## 特殊约束

- AIC + AIV双核（同带Batch版本）。
- 使用`BlockSchedulerQuantBatchMatmulV3`，支持尾块切分（mTailTile / nTailTile）。

## 特殊数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;       // (m, n, k, 1)
    BlockMmadParams mmParams;        // A/B 地址、可选的 int32 bias 和切分参数
    BlockSchedulerParams schParams;  // scheduler 参数（含 mTailTile / nTailTile）
    EpilogueParams epilogueParams;   // dequant epilogue 参数
    QBMMTiling qbmmParams;           // QBMM 特有 tiling
};
```

### QBMMTiling

```cpp
struct QBMMTiling {
    uint32_t bMustHitL2 = 1U; // B 是否必须保留在 L2 Cache
};
```

`bMustHitL2`为1时，B矩阵的`L2CacheHint`设置为`NORMAL`；为0时，Kernel根据当前tile动态设置为`NORMAL`或`DISABLE`。仅当当前M tile覆盖完整M，且B已转置或当前N tile按128 Bytes对齐时，设置为`DISABLE`。

## 特殊成员方法

### operator函数

```cpp
__aicore__ inline void operator()(const Params& params)
```

执行流程：

1. 构造BlockScheduler。
2. AIC：用`{baseM, baseN, baseK}`与`kAL1/kBL1/nBufferNum/dbL0C`初始化BlockMmad。
3. AIV：用`epilogueParams`初始化BlockEpilogueDequant。
4. 调用`Run(params, bs)`。

### Run函数

```cpp
__aicore__ inline void Run(const Params& params, BlockScheduler& bs)
```

执行流程：

1. 构建A/B的GM Tensor。
2. 尾块判断：`(GetEndBlockIdx()+1) * mTailTile * nTailTile <= GetBlockNum()`时`UpdateTailTile`。
3. Tile循环：
   - **AIC**：必要时`WaitForVector()`；Slice A/B；按`CeilAlign(curN, L0C_ALIGN)`对齐UB行距；BlockMmad写L0C→UB；`NotifyVector()`。
   - **AIV**：`WaitForCube()`；调用epilogue（偏移`scale=nPos, ptScale=mPos, bias=nPos, C=mPos*n+nPos`）；`NotifyCube()`。
4. 收尾：AIC若有tile，`WaitForVector()`。

### AIC <-> AIV同步

同[kernel_qbmm_mix](./kernel_qbmm_mix.md)：NotifyVector / WaitForVector（PIPE_FIX，flag 0与0+16），NotifyCube / WaitForCube（PIPE_V，flag 0）。

## 调用示例

可运行的[quant_batch_matmul_mix样例](../../../../examples/acl/quant_batch_matmul/quant_batch_matmul_mix/README.md)中，CSV用例`qbmm_mix_without_batch`使用int8输入、fp16输出。

下面的组装示例使用HiF8输入和输出。`x1ScaleGM`和`x2ScaleGM`分别指向一个fp32标量，
`biasGM`指向长度为N的fp32向量。AIV依次乘以x2Scale和x1Scale，再加bias并转换为HiF8。

```cpp
using AType = hifloat8_t;
using BType = hifloat8_t;
using OutType = hifloat8_t;
using BiasType = float;
using X2ScaleType = float;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using BTypeTuple = AscendC::Std::tuple<BType, X2ScaleType>;

constexpr uint64_t FULL_LOAD_MODE = Blaze::Gemm::NONE_FULL_LOAD_MODE;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMix<
    FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleMixWithoutBatch>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BTypeTuple, LayoutB,
    OutType, LayoutC, BiasType, LayoutBias>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueDequant<
    OutType, BiasType, X2ScaleType, float, typename BlockMmad::L0CType>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, FULL_LOAD_MODE, LayoutA, LayoutB, AType>;
using QBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

QBMMKernel::Params params{};
params.problemShape = {m, n, k, 1};

params.mmParams.aGmAddr = x1GM;
params.mmParams.bGmAddr = x2GM;
params.mmParams.problemShape = params.problemShape;
params.mmParams.l0TileShape = {baseM, baseN, baseK, 0};
params.mmParams.kAL1 = kAL1;
params.mmParams.kBL1 = kBL1;
params.mmParams.l1BufferNum = nBufferNum;
params.mmParams.enableL0CPingPong = dbL0C > 1U;

params.schParams = {baseM, baseN, mTailTile, nTailTile,
                    mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain};
params.qbmmParams.bMustHitL2 = bMustHitL2;

params.epilogueParams.x2ScaleGmAddr = x2ScaleGM;
params.epilogueParams.x1ScaleGmAddr = x1ScaleGM;
params.epilogueParams.biasGmAddr = biasGM;
params.epilogueParams.outGmAddr = yGM;
params.epilogueParams.m = m;
params.epilogueParams.n = n;
params.epilogueParams.baseM = baseM;
params.epilogueParams.baseN = baseN;
constexpr auto perTensor = static_cast<uint32_t>(BlockEpilogue::QuantMode::PERTENSOR_MODE);
params.epilogueParams.x1QuantMode = perTensor;
params.epilogueParams.x2QuantMode = perTensor;
params.epilogueParams.isBias = true;
params.epilogueParams.biasDtype = DT_FLOAT;

QBMMKernel kernel;
kernel(params);
```

## 适用场景

- 单Batch的int8、HiF8或FP8量化Matmul。
- 无需Batch广播、追求更轻调度路径的量化推理与WeightNz场景。
