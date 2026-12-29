# Kernel层开发指导

> Kernel层是Blaze三层架构的最外层入口，负责多核调度、GM Tensor创建、Tile遍历，组合BlockMmad + BlockScheduler + BlockEpilogue完成完整算子。

## 核心架构

### SFINAE分发

所有Kernel通过`GemmUniversal`主模板 + SFINAE特化实现编译期分发：

```cpp
// 主模板（kernel_universal.h）— 故意 static_assert
template <class PS, class BM, class BE, class BS, class Enable = void>
class GemmUniversal {
    static_assert(always_false_v<BM>, "Not implemented");
};

// 特化：通过 ScheduleType 标签匹配
template <class PS, class BM, class BE, class BS>
class GemmUniversal<PS, BM, BE, BS,
    enable_if_t<is_same_v<KernelMmadMultiBlockBasic,
                          typename BM::DispatchPolicy::ScheduleType>>> {
    // 实现
};
```

Attention算子使用对应的`AttentionUniversal`主模板。

### 文件组织与Include约定

主模板（`GemmUniversal` / `AttentionUniversal`）的声明独立放在`kernel_universal_decl.h`中；
`kernel_universal.h`是聚合头，包含`kernel_universal_decl.h`和**全部** `kernel_xx.h`特化片段。
Include约定：

- **特化片段**（`kernel_xx.h`）：自身include `kernel_universal_decl.h`获得主模板声明，保持自包含；
  **不得** include `kernel_universal.h`（避免循环包含）。使用方推荐只include
  `kernel_universal.h`，直接include单个片段亦可编译。新增Kernel时，将新文件追加到聚合列表中。
- 仅两个头文件不参与聚合：`kernel_wqgmm_mix_weight_prologue.h`定义独立的
  `GmmWeightQuantMxKernel`类、不是`GemmUniversal`特化；`kernel_gmm_fixpipe_quant.h`是
  `kernel_qgmm_mix_fixpipe_quant.h`的废弃改名兼容头。两者的使用方直接include对应头文件。

### Params聚合

每个Kernel定义嵌套`Params`，聚合所有子组件参数：

```cpp
struct Params {
    ProblemShape problemShape;              // (m, n, k, batch)
    typename BlockMmad::Params mmadParams;   // GM 地址 + L1/L0 尺寸
    typename BlockEpilogue::Params epiParams; // workspace、scale 等
    typename BlockScheduler::Params schParams; // tiling 参数
};
```

## 标准执行流程

### 纯AIC路径（无Epilogue）

适用于Basic、FullLoad、QBMM MX等不需要AIV后处理的场景：

```cpp
__aicore__ inline void operator()(Params& params) {
    if ASCEND_IS_AIV { return; }  // AIC-only

    Init(params);
    BlockScheduler bs(problemShape, schParams);
    BlockMmad mmad; mmad.Init(mmadParams);

    for (int64_t i = curBlockIdx; i < bs.GetBlockNums(); i += coreNums) {
        auto shape = bs.GetBlockShape(i);
        auto coord = bs.GetBlockCoord(i);
        // Slice GM tensors at (coordM, coordN)
        mmad(gmBlockA, gmBlockB, gmBlockBias, gmBlockC, shape);
    }
}
```

### AIC+AIV双路径（有Epilogue）

适用于StreamK、Fixpipe、MX量化+激活等场景：

```cpp
__aicore__ inline void operator()(Params& params) {
    Init(params);
    BlockScheduler bs(problemShape, schParams);

    if ASCEND_IS_AIC {
        BlockMmad mmad; mmad.Init(mmadParams);
        for (tiles) {
            mmad(gmBlockA, gmBlockB, ..., shape);
        }
        Gemm::Sync::NotifyVector(AIC_SYNC_AIV_FLAG);  // 通知 AIV
    }

    if ASCEND_IS_AIV {
        Gemm::Sync::WaitForCube(AIC_SYNC_AIV_FLAG);  // 等 AIC 完成
        BlockEpilogue epi; epi.Init(epiParams);
        epi();  // 后处理 + 写 GM
    }
}
```

## GM Tensor创建

```cpp
// 1. 定义 Layout
using LayoutA = FrameLayoutFormat<NDExtLayoutPtn, C0_ELEMENT<half>>;

// 2. 创建 Tensor
auto gmA = MakeTensor(MakeMemPtr<Location::GM>(aGmAddr), LayoutA{}(m, k));

// 3. Slice 到当前 tile
auto gmBlockA = gmA.Slice(MakeCoord(coordM, 0), MakeShape(curM, curK));
```

**Layout选择规则**：

- A矩阵（激活）：通常`NDExtLayoutPtn`
- B矩阵（权重）：通常`NZLayoutPtn`或`NDExtLayoutPtn`
- C矩阵（输出）：通常`NDExtLayoutPtn`
- Scale矩阵：`ScaleANDLayoutPtn` / `ScaleBNDLayoutPtn`

## Kernel Entry函数

每个算子的`__global__`入口遵循固定模式：

```cpp
template <class AType, class BType, class CType, class BiasType>
__global__ __aicore__ void matmul_kernel_entry(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR tilingGM)
{
    // 1. 读 tiling 数据
    auto tiling = *reinterpret_cast<const TilingData*>(tilingGM);

    // 2. 组装类型栈
    using DispatchPolicy = MatmulMultiBlockBasic<...>;
    using BlockMmad = BlockMmad<DispatchPolicy, AType, LayoutA, ...>;
    using BlockEpilogue = BlockEpilogueEmpty;
    using BlockScheduler = BlockSchedulerMatmulBasic<ProblemShape>;
    using Kernel = GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    // 3. 填充 Params 并执行
    typename Kernel::Params params;
    params.problemShape = {tiling.m, tiling.n, tiling.k, tiling.batch};
    params.mmadParams.aGmAddr = aGM;
    // ...
    Kernel{}(params);
}
```

## 特殊场景

### StreamK（DP+SK混合）

SK block输出到workspace，AIV归约后写C：

```cpp
// AIC: SK block 写 workspace
auto workspace = MakeTensor(MakeMemPtr<Location::GM>(workspaceAddr + offset), layout);
mmad(gmA, gmB, bias, gmC, workspace, shape, kCntIdx, isSkBlock);

// AIV: 归约 workspace → C
epilogue.Init(epiParams, blockShape, tileL1Shape, coord, usedCoreNum, isSkScene);
epilogue();
```

### 分组Matmul（GMM）

每组独立M/N/K，需动态更新ProblemShape：

```cpp
for (int g = 0; g < groupNum; ++g) {
    SetMNK(groupList[g]);           // 更新 m/n/k
    scheduler.UpdateNextProblem();   // 刷新调度器
    ProcessSingleGroup();            // 遍历该组的 tile
}
```

### Weight Prologue（AIV预处理权重）

AIV做W4→W8转换写入L1，AIC消费：

```cpp
if ASCEND_IS_AIC {
    mmad();  // 读 L1 中已转换的权重
}
if ASCEND_IS_AIV {
    blockPrologue();  // FP4→FP8 转换，写 L1
}
// 通过块内同步 Flag（Gemm::Sync）交替同步（ready/free 协议）
```

## 常用辅助操作

| 操作 | API |
|------|-----|
| HF32模式 | `SetHF32(isHf32)` / `UnsetHF32(isHf32)` |
| L2 Cache | `SetL2Cache(gmA, gmB, mode)` |
| 原子加 | `AscendC::SetAtomicAdd<float>()` / `SetAtomicNone()` |
| 跨核同步 | `Gemm::Sync::NotifyVector/WaitForVector`（AIC侧）、`Gemm::Sync::NotifyCube/WaitForCube`（AIV侧）；部分组件直接使用`AscendC::CrossCoreSetFlag/WaitFlag` |

## 检查清单

- [ ] `GemmUniversal`特化的SFINAE条件匹配`ScheduleType`
- [ ] `Params`聚合ProblemShape + BlockMmad::Params + BlockEpilogue::Params + BlockScheduler::Params
- [ ] AIC-only路径加`if ASCEND_IS_AIV { return; }`
- [ ] AIC+AIV路径用`Gemm::Sync`块内同步Flag
- [ ] GM Tensor用正确的LayoutPattern创建
- [ ] Tile循环用`blockIdx += coreNums`步进
- [ ] Kernel entry函数签名：`__global__ __aicore__ void xxx_kernel_entry(GM_ADDR..., GM_ADDR tilingGM)`
