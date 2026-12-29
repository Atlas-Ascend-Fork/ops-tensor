# Kernel Tqbmm (Mx / Mix / Fixpipe Quant)

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_tqbmm.h)

## 功能说明

`kernel_tqbmm.h`提供TQBMM（Transpose Quant Batch MatMul）Tensor API的三个`GemmUniversal`特化，
共享TQBMM 3D batch循环 + `perm_x1=[1,0,2]`非连续遍历，仅BlockMmad / BlockEpilogue / ScheduleType不同：

| 特化 | ScheduleType | 量化格式 | 计算模式 |
|------|--------------|----------|----------|
| MX | `KernelMmadMultiBlockTQBMM` | MxFP4 / MxFP8 | 仅AIC |
| FP8 Mix | `KernelMmadMultiBlockTQBMMMx` | FP8（`fp8_e4m3fn_t` / `fp8_e5m2_t`） | AIC + AIV（L0C→UB，AIV反量化） |
| HIFP8 Fixpipe Quant | `KernelMmadMultiBlockTQBMMFixpipeQuant` | HIFP8（`hifloat8_t`） | 仅AIC（fixpipe反量化） |

> [!CAUTION]注意
> TQBMM与QBMM的核心区别在于输入/输出布局。TQBMM使用`perm_x1=[1,0,2]`（A物理布局`[m, batch, k]`），C输出物理布局为`[m, batch, n]`（即`[batch, m, n]`累加器经`perm_y=[1,0,2]`后存储）。

## 布局约定（与Kernel实现一致）

- **A（x1）**：`perm_x1=[1,0,2]`时物理存储`[M, B, K]`（M轴非连续）。
  - M步长`aMStride = batch * k`，Batch步长`aBatchStride = k`。
  - MxFP4时stride由Te布局直接按fp4元素（packed `fp4x2`）解释，**不得再额外右移**（历史bug曾对fp4多一次`>>1`造成M >= 1错行）。
- **C（y）**：物理存储`[M, B, N]`（`perm_y=[1,0,2]`）。
  - Batch（B）嵌在M平面内：B步长`= N`，M步长`= B * N`。
  - 历史bug曾按`[B,M,N]`布局（B步长`= M*N`）写C，导致B >= 2时输出m↔2m交错。
  - Mix特化epilogue写回offset：`offsetC = mPos * batch * n + batchIdx * n + nPos`；UB→GM的row pitch同样必须用`n * batch`（历史bug少乘batch导致B > 1输出分块交错）。
- **x1Scale**：
  - MX：物理布局`[M, B, scaleKLen]`（M步长`= B * scaleKLen`，Batch步长`= scaleKLen`；`scaleKLen = ceil(k/64)*2`）。
  - Mix（per-token，float）：物理布局`[M]`（跨batch共享）。
- **x2Scale**：
  - MX：物理布局`[B, scaleKLen, N]`。
  - Mix（per-channel，float）：物理布局`[1, N]`（跨batch共享）。
  - Fixpipe Quant：per-channel模式`[1, N]`（uint64编码，跨batch共享）；per-tensor模式为标量。

## 公共约定

- **BlockScheduler**：三个特化均使用`BlockSchedulerQuantBatchMatmulV3`，支持多Batch维度切分（3D batch循环 + tail round）。
- **公共helper**（`TqbmmDetail`命名空间）：`MakeBatchLayout`（A/C/Scale的batch布局）、`SetBL2Cache`（L2 Cache hint动态配置）。

**参考**：[Kernel Matmul基础框架](./kernel.md)、[Kernel Qbmm Mx](./kernel_qbmm_mx.md)、[Kernel Qbmm Mix](./kernel_qbmm_mix.md)、[Kernel Qbmm Cube](./kernel_qbmm_cube.md)

## MX特化

### 功能说明

TQBMM MX量化Kernel，仅支持AIC计算，支持MxFP4/MxFP8量化格式。集成Scale因子（x1Scale、x2Scale）处理、多Batch维度支持、L2 Cache动态配置。

### 特殊约束

- **量化格式**：MxFP4（`fp4x2_e2m1_t`）、MxFP8（`fp8_e4m3fn_t`）。
- **Scale因子**：必须提供两个Scale因子，均为`fp8_e8m0_t`类型：
  - `scaleAGmAddr`：A矩阵缩放因子，物理布局`[M, B, scaleKLen]`
  - `scaleBGmAddr`：B矩阵缩放因子，物理布局`[B, scaleKLen, N]`
- **计算模式**：仅支持AIC模式，不支持AIV计算（AIV核直接返回）。
- **Batch维度**：支持4维Batch（batchC1/C2/C3/C4），需满足广播规则。x1Scale/x2Scale的Batch维度须分别与A矩阵/B矩阵一致。

### 类型定义

```cpp
// BlockMmad::DispatchPolicy::ScheduleType 为 KernelMmadMultiBlockTQBMM 时的特化
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class GemmUniversal;

struct TQBMMTiling {
    uint32_t batchA1, batchA2, batchA3, batchA4;
    uint32_t batchB1, batchB2, batchB3, batchB4;
    uint32_t batchC1, batchC2, batchC3, batchC4;
    uint32_t biasThreeDim;
    uint32_t baseM, baseN, baseK;
    uint32_t isBias;
    uint32_t dbL0C;
    uint32_t bMustHitL2 = 1U;
};

struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    L1Params l1Params;
    BlockSchedulerParams schParams;
    TQBMMTiling tqbmmParams;
};
```

### 调用示例

```cpp
using AType = fp4x2_e2m1_t;
using BType = fp4x2_e2m1_t;
using CType = half;
using BiasType = float;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;

using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<
    0, false, Blaze::Gemm::KernelMmadMultiBlockTQBMM>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, 0, LayoutA, LayoutB, AType>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutC>;
using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;
using TQBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

TQBMMKernel kernel;
kernel(params);
```

### 与Kernel Qbmm Mx的区别

| 项目 | QBMM MX | TQBMM MX |
|------|---------|----------|
| A布局（permX1） | 无（`[batch, m, k]`连续） | `[m, batch, k]`（M轴非连续） |
| C输出布局 | `[batch, m, n]` | `[m, batch, n]`（B内嵌M平面，B步长 = N, M步长 = B*N） |
| x1Scale布局 | `[batch, m, scaleKLen]` | `[m, batch, scaleKLen]`（B内嵌M平面） |
| Kernel类名 | `GemmUniversal` | `GemmUniversal`（不同特化） |
| ScheduleType | `KernelMmadWithScaleMx` | `KernelMmadMultiBlockTQBMM` |
| Tiling结构 | `QBMMTiling` | `TQBMMTiling` |
| BlockMmad | block_mmad_qbmm_mx.h | block_mmad_qbmm_mx.h（复用） |

## FP8 Mix特化

### 功能说明

TQBMM MIX量化Kernel，支持AIC+AIV协同计算，支持FP8（`fp8_e4m3fn_t` / `fp8_e5m2_t`）量化格式。AIC侧完成Cube矩阵乘并输出L0C→UB，AIV侧完成反量化（per-token scale + per-channel scale）并写回GM。

### 特殊约束

- **量化格式**：FP8（`fp8_e4m3fn_t` / `fp8_e5m2_t`）。
- **Scale因子**（float类型）：
  - `x2ScaleGmAddr`：per-channel权重scale，布局`[1, N]`
  - `x1ScaleGmAddr`：per-token激活scale，布局`[M]`
- **计算模式**：支持AIC+AIV（MIX）模式。AIC侧完成矩阵乘并通过L0C→UB输出；AIV侧从UB读取中间结果，完成反量化后写回GM。
- **AIC-AIV同步**：使用`common_utils.h`中的`NotifyVector`/`WaitForVector`/`NotifyCube`/`WaitForCube`进行AIC-AIV核间同步。

### 类型定义

```cpp
// BlockMmad::DispatchPolicy::ScheduleType 为 KernelMmadMultiBlockTQBMMMx 时的特化
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class GemmUniversal;

struct TQBMMParams {
    uint32_t kAL1, kBL1, nBufferNum;
    uint32_t baseM, baseN, baseK;
    uint32_t dbL0C;
    uint32_t bMustHitL2 = 1U;
};

struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    BlockSchedulerParams schParams;
    TQBMMParams tqbmmParams;
    EpilogueParams epilogueParams;
};
```

### 调用示例

```cpp
using AType = fp8_e4m3fn_t;
using BType = fp8_e4m3fn_t;
using OutType = half;
using X2ScaleType = float;
using X1ScaleType = float;
using BiasType = float;

using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMix<
    0, false, Blaze::Gemm::KernelMmadMultiBlockTQBMMMx, NON_CONTIGUOUS_TYPE>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, AscendC::Std::tuple<BType, uint64_t>, LayoutB,
    int32_t, LayoutC, BiasType, LayoutBias>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueDequant<
    OutType, BiasType, X2ScaleType, X1ScaleType, float>;
using TQBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

TQBMMKernel kernel;
kernel(params);
```

### 与Kernel Qbmm Mix的区别

| 项目 | QBMM Mix | TQBMM Mix |
|------|----------|-----------|
| A布局（permX1） | 无（`[batch, m, k]`连续） | `[m, batch, k]`（M轴非连续） |
| C输出布局 | `[batch, m, n]` | `[m, batch, n]` |
| offsetC计算 | `batchCOffset * m * n + mPos * n + nPos` | `mPos * batch * n + batchIdx * n + nPos` |
| ScheduleType | `KernelMmadWithScaleMix` | `KernelMmadMultiBlockTQBMMMx` |
| Tiling结构 | `QBMMTiling` | `TQBMMParams` |
| Batch处理 | 4维广播（batchA/B/C 1-4） | 3D batch循环 + tail round |
| 同步函数 | common_utils.h公共函数 | common_utils.h公共函数（复用） |

## HIFP8 Fixpipe Quant特化

### 功能说明

TQBMM fixpipe quant量化Kernel，仅支持AIC计算，支持HIFP8（`hifloat8_t`）量化格式。通过fixpipe在Cube侧完成反量化（per-channel/per-tensor scale）。

### 特殊约束

- **量化格式**：HIFP8（`hifloat8_t`）。
- **Scale因子**：
  - per-channel模式：`scaleBGmAddr`提供`[1, N]`的uint64编码scale
  - per-tensor模式：从`scaleAGmAddr`和`scaleBGmAddr`读取标量并计算`deqScale = scaleA * scaleB`
- **计算模式**：仅支持AIC模式，不支持AIV计算（AIV核直接返回）。

### 类型定义

```cpp
// BlockMmad::DispatchPolicy::ScheduleType 为 KernelMmadMultiBlockTQBMMFixpipeQuant 时的特化
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class GemmUniversal;

struct TQBMMParams {
    uint32_t x1QuantMode;
    uint32_t x2QuantMode;
    uint32_t kAL1, kBL1, nBufferNum;
    uint32_t baseM, baseN, baseK;
    uint32_t isBias;
    uint32_t dbL0C;
    uint32_t bMustHitL2 = 1U;
};

struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    BlockSchedulerParams schParams;
    TQBMMParams tqbmmParams;
};
```

### 调用示例

```cpp
using AType = hifloat8_t;
using BType = hifloat8_t;
using X2ScaleType = uint64_t;
using CType = half;
using BiasType = float;

using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<
    0, false, Blaze::Gemm::KernelMmadMultiBlockTQBMMFixpipeQuant, __gm__ int32_t*, NON_CONTIGUOUS_TYPE>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, AscendC::Std::tuple<BType, X2ScaleType>, LayoutB,
    CType, LayoutC, BiasType, LayoutBias>;
using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;
using TQBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

TQBMMKernel kernel;
kernel(params);
```

### 与Kernel Qbmm Cube的区别

| 项目 | QBMM Cube | TQBMM Fixpipe Quant |
|------|-----------|---------------------|
| A布局（permX1） | 无（`[batch, m, k]`连续） | `[m, batch, k]`（M轴非连续） |
| C输出布局 | `[batch, m, n]` | `[m, batch, n]` |
| ScheduleType | `KernelMmadWithScaleFixpipeQuant` | `KernelMmadMultiBlockTQBMMFixpipeQuant` |
| Tiling结构 | `QBMMTiling` | `TQBMMParams` |
| Batch处理 | 4维广播（batchA/B/C 1-4） | 3D batch循环 + tail round |
