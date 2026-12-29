# BlockAttnResPrepare新增接口说明

本文说明ops-tensor为`BlockAttnResPrepare` Phase 1 AIC+AIV模板新增的公开接口。算子原型、Host
Tiling与Kernel入口属于ops-transformer；ops-transformer负责把私有TilingData显式转换为下述组件参数。

## 组件组合

```cpp
using BlockAttnResPrepareProblemShape =
    asc::te::shape<int64_t, int64_t, int64_t, int64_t>; // [S, N, D, T]
using BlockAttnResPrepareMmadTuple =
    AscendC::Std::tuple<BlockAttnResPrepareMm1, BlockAttnResPrepareMm2>;
using KernelBlockAttnResPrepare = AttentionUniversal<
    BlockAttnResPrepareProblemShape,
    BlockAttnResPrepareMmadTuple,
    BlockAttnResPrepareBlockEpilogue,
    BlockAttnResPrepareBlockScheduler>;
```

`BlockAttnResPreparePolicy::ScheduleType`为`KernelBlockAttnResPrepareSchedule`。该类型只用于编译期选择
`AttentionUniversal`特化和校验组件组合，不携带运行时状态。

MM1使用`BlockAttnResPrepareMm1MmadPolicy`，通过
`NoContiguousType::NON_CONTIGUOUS_TYPE_BATCHED_B`显式启用batched-DN B Tensor沿BL1 N方向拼接；MM2使用
默认的`BlockAttnResPrepareMm2MmadPolicy`。因此新增搬运不会根据Tensor维数隐式改变普通`BlockMmad`通路。

## Kernel参数

`KernelBlockAttnResPrepare::Params`与仓内`GemmUniversal`的组合方式一致：顶层只组合问题形状和各组件的
`Params`，不再维护一份算子专用的扁平Tiling参数。

```cpp
struct Params {
    ProblemShape problemShape;              // [S, N, D, T]
    Mm1Params mm1Params;                    // Q * V^T
    Mm2Params mm2Params;                    // E * V
    BlockEpilogueParams epilogueParams;     // RMS、softmax、空输入和 workspace
    BlockSchedulerParams schedulerParams;   // T/S 切分和逻辑核分配
};
```

调用接口为：

```cpp
__aicore__ inline void operator()(const Params& params);
```

Kernel不校验Host已经保证的容量和形状约束，也不从其他组件参数中重新推导MMAD参数。

## MM1/MM2参数

MM1和MM2直接复用`Gemm::Block::BlockMmad::Params`。ops-transformer必须显式填写地址、L1/L0
切分和stage。

| 参数组 | A / B / C | 矩阵含义 | 关键切分 |
| --- | --- | --- | --- |
| `mm1Params` | `pseudoQuery` / `blockResidual` / dot workspace | `[blockS,D] * [D,blockT*validN]` | `mL1=sAlign`、`nL1=mm1NAlign`、`kL1=baseDAlign` |
| `mm2Params` | E workspace / `blockResidual` / `numerator` | `[blockS,validN] * [validN,validD]` | `mL1=sAlign`、`nL1=baseDAlign`、`kL1=nAlign` |

两组参数的`biasGmAddr`保持空指针。MM2通过Fixpipe直接写最终GM输出。

## BlockEpilogue参数与接口

```cpp
struct BlockEpilogueBlockAttnResPrepare::Params {
    GM_ADDR validBlocksGmAddr;
    GM_ADDR softmaxMaxGmAddr;
    GM_ADDR weightedOutputGmAddr;
    GM_ADDR softmaxSumGmAddr;
    GM_ADDR workspaceGmAddr;
    uint64_t totalD;
    uint32_t baseD;
    uint32_t baseDAlign;
    uint32_t dTileNum;
    uint32_t sAlign;
    uint8_t vUbBufferNum;
    uint64_t eWorkspaceElems;
    uint64_t vUbElems;
    uint64_t dotUbElems;
    uint64_t reduceUbElems;
    uint64_t softmaxUbElems;
    uint64_t workspacePerCoreElems;
    float epsilon; // 默认 1.0e-6F
};
```

公开阶段接口：

| 接口 | 作用 |
| --- | --- |
| `Init(params)` | 保存Epilogue参数，建立UB区域布局并计算`1 / D` |
| `ReduceV(vTensor)` | 分D tile搬入`V[validN,D]`，累计每个N行的平方和 |
| `FinalizeSoftmax(dotTensor, eWorkspaceTensor, maxTensor, sumTensor)` | RMS归一化dot，计算softmax，并写E/max/sum |
| `ProcessEmptyInput(outputTensor, maxTensor, sumTensor)` | `validN == 0`时把numerator/max/sum全部写0 |

这些接口只接收带Layout的Tensor；调用方不传UB offset、长度或stride标量。

## BlockScheduler参数与接口

```cpp
struct BlockSchedulerBlockAttnResPrepare::Params {
    uint32_t totalWorkUnits;
    uint32_t usedCoreNum;
    uint32_t baseT;
    uint32_t baseS;
    uint32_t sTileNum;
    uint32_t mm1NAlign;
};
```

构造接口：

```cpp
BlockSchedulerBlockAttnResPrepare(
    const ProblemShape& problemShape,
    const Params& params,
    uint32_t validN,
    uint32_t logicalCoreIndex);
```

Kernel负责运行时token合并，并把物理AIC/AIV index映射为共享workspace的`logicalCoreIndex`；
Scheduler只负责block分配、`BlockInfo`生成和AIV行切分。

| 接口 | 返回值 |
| --- | --- |
| `GetCoreNums()` | Host选择的逻辑核数 |
| `GetBlockNums()` | Kernel传入的运行时block总数 |
| `GetNextBlock(BlockInfo&)` | 当前逻辑核的下一个`[S,N,D,T]` block |
| `GetAivRowRange(blockShape)` | 当前AIV的`{rowStart,rowCount}` |

## Tile接口

新增后处理Tile头位于`include/blaze/epilogue/tile/`，通过arch分发机制调用arch35实现：

- `ReduceSquare<FirstTile>::Run(vTensor, sumSquareTensor)`：按行累计平方和；
- `RmsSoftmax::Run(sumSquareTensor, dotTensor, maxTensor, sumTensor, reciprocalD, epsilon)`：RMS归一化和softmax；
- `InitializeEmptySoftmax::Run(maxTensor, sumTensor)`将空输入的max初始化为FP32最小有限值，将sum初始化为1。
- `FillUb<float>::FillWithValue(tensor, 0.0F)`：复用通用Tile，把空输入输出Tensor的有效区域置0。

Tile API均以Tensor为参数，不暴露UB地址布局。

## 输入输出契约

- `blockResidual`、`pseudoQuery`、`numerator`、`logitMax`、`expSum`均为FP32；
- `validBlocks`为UINT64，并裁剪到`[0,N]`；
- `0 < N <= asc::te::get_vf_len() / sizeof(float)`，当前Ascend 950为`N <= 64`；
- `D > 0`、`baseD > 0`、`dTileNum > 0`，且`vUbBufferNum`必须为2；
- `validBlocks == 0`时跳过Cube，`numerator`输出全0，`logitMax`输出FP32最小有限值，`expSum`输出全1。
- 非空输入执行`Q * V^T -> RMS/softmax -> E * V`。
