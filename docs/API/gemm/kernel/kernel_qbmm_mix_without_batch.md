# Kernel Qbmm Mix Without Batch
> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_mix_without_batch.h)

## 功能说明
该 Kernel 面向 Batch 为 1 的量化矩阵乘场景，省去多 Batch 广播和地址换算。
AIC 通过 Fixpipe（NoQuant）将 int32 或 fp32 累加结果搬到 UB。AIV 完成反量化、可选的浮点 bias 加法和输出转换。
数据类型和布局约束见 [Kernel Qbmm Mix](./kernel_qbmm_mix.md#量化格式支持)。

**继承自**：[Kernel Matmul 基础框架](./kernel.md)
**配套组件**：[block_mmad_a8w8_mix](../block/block_mmad_a8w8_mix.md) + [block_epilogue_dequant](../../epilogue/block/block_epilogue_dequant.md)

## 与带 Batch 版本的差异
| 维度 | kernel_qbmm_mix | kernel_qbmm_mix_without_batch |
|------|-----------------|-------------------------------|
| 类名 | `GemmUniversal<...>`（SFINAE 特化） | `GemmUniversal<...>`（`KernelMmadWithScaleMixWithoutBatch` 特化） |
| Batch | 4 维 Batch 广播并跨 Batch 维护尾块状态 | 仅单 Batch，无 Batch 偏移逻辑 |
| 尾块切分 | 通过 `needUpdateTail_` 和 `restBatch` 跨 Batch 更新 | 单轮判断即可 |
| QBMMTiling | 包含 A/B/C 的 12 个 Batch 维度、量化模式和切分参数等 | 仅包含 B 的 L2 Cache 控制字段 |
| 偏移计算 | 含 `batchCOffset_` | `mPos * n + nPos` |

## 特殊约束
- AIC + AIV 双核（同带 Batch 版本）。
- 使用 `BlockSchedulerQuantBatchMatmulV3`，支持尾块切分（mTailTile / nTailTile）。

## 特殊数据结构

### Params
```
struct Params {
    ProblemShape problemShape;       // (m, n, k, 1)
    BlockMmadParams mmParams;        // A/B 地址、可选的 int32 bias 和切分参数
    BlockSchedulerParams schParams;  // scheduler 参数（含 mTailTile / nTailTile）
    EpilogueParams epilogueParams;   // dequant epilogue 参数
    QBMMTiling qbmmParams;           // QBMM 特有 tiling
};
```

### QBMMTiling

```
struct QBMMTiling {
    uint32_t bMustHitL2 = 1U; // B 是否必须保留在 L2 Cache
};
```

`bMustHitL2` 为 1 时，B 矩阵的 `L2CacheHint` 设置为 `NORMAL`；为 0 时，Kernel 根据当前 tile 动态设置为 `NORMAL` 或 `DISABLE`。仅当当前 M tile 覆盖完整 M，且 B 已转置或当前 N tile 按 128 Bytes 对齐时，设置为 `DISABLE`。

## 特殊成员方法

### operator函数
```
__aicore__ inline void operator()(const Params& params)
```
执行流程：
1. 构造 BlockScheduler。
2. AIC：用 `{baseM, baseN, baseK}` 与 `kAL1/kBL1/nBufferNum/dbL0C` 初始化 BlockMmad。
3. AIV：用 `epilogueParams` 初始化 BlockEpilogueDequant。
4. 调用 `Run(params, bs)`。

### Run函数
```
__aicore__ inline void Run(const Params& params, BlockScheduler& bs)
```
执行流程：
1. 构建 A/B 的 GM Tensor。
2. 尾块判断：`(GetEndBlockIdx()+1) * mTailTile * nTailTile <= GetBlockNum()` 时 `UpdateTailTile`。
3. Tile 循环：
   - **AIC**：必要时 `WaitForVector()`；Slice A/B；按 `CeilAlign(curN, L0C_ALIGN)` 对齐 UB 行距；BlockMmad 写 L0C→UB；`NotifyVector()`。
   - **AIV**：`WaitForCube()`；调用 epilogue（偏移 `scale=nPos, ptScale=mPos, bias=nPos, C=mPos*n+nPos`）；`NotifyCube()`。
4. 收尾：AIC 若有 tile，`WaitForVector()`。

### AIC<->AIV 同步
同 [kernel_qbmm_mix](./kernel_qbmm_mix.md)：NotifyVector / WaitForVector（PIPE_FIX，flag 0 与 0+16），NotifyCube / WaitForCube（PIPE_V，flag 0）。

## 调用示例

可运行的 [quant_batch_matmul_mix 样例](../../../../examples/acl/quant_batch_matmul/quant_batch_matmul_mix/README.md) 中，CSV 用例 `qbmm_mix_without_batch` 使用 int8 输入、fp16 输出。

下面的组装示例使用 HiF8 输入和输出。`x1ScaleGM` 和 `x2ScaleGM` 分别指向一个 fp32 标量，
`biasGM` 指向长度为 N 的 fp32 向量。AIV 依次乘以 x2Scale 和 x1Scale，再加 bias 并转换为 HiF8。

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

- 单 Batch 的 int8、HiF8 或 FP8 量化 Matmul。
- 无需 Batch 广播、追求更轻调度路径的量化推理与 WeightNz 场景。
