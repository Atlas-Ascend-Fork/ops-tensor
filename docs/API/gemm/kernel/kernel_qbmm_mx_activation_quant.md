# Kernel Qbmm MX Activation Quant

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_mx_activation_quant.h)

## 功能说明

该Kernel是MX量化Batch Matmul的AIC+AIV融合实现：AIC执行MX MMAD，并通过
DualDst Fixpipe将L0C的FP32结果写入UB；AIV执行GELU、SwiGLU、Swish，或sigmoid激活后与BF16输入逐元素相乘，再进行动态
MX量化，输出`y`和`yScale`。

本实现支持最多4维Batch、A/B Batch广播和Batch地址换算；单Batch（无广播）场景
复用同一Kernel，由调用方将`qbmmParams`中的batch维度填为默认值1。

使用`KernelMmadWithScaleMxActivationQuant`调度策略，由`MatmulWithScaleMx`的`ConcatN`参数与BlockEpilogue配合选择激活：

- `ConcatN=false`：保留完整N，由BlockEpilogue选择GELU、Swish或SigmoidMul。
- `ConcatN=true`：拼接gate/linear两个半区，由SwiGLU Epilogue输出N/2列。

## 特殊约束

### GELU路径

- A/B支持同bit-width的MXFP4或MXFP8组合。
- `LayoutA`支持ND/DN，`LayoutB`支持ND/DN/NZ/ZN。
- 后处理使用`BlockEpilogueGeluMxQuant`，可输出MXFP4或MXFP8。

### SwiGLU路径

- A/B仅支持MXFP8；ND权重支持A不转置或转置，WeightNZ产品接口要求A不转置。
- B支持不转置和转置，对应ND/DN或WeightNZ的NZ/ZN布局。
- 原始`N`必须为正数且是64的倍数；矩阵乘结果按`C=[gate | linear]`等分，gate和linear各占
  `N/2`，并计算`SiLU(gate) * linear`；输出`y`宽度为`N/2`。
- qbmmswigluquant的WeightNZ产品组合中，B使用`fp8_e4m3fn_t`；A和输出可为
  `fp8_e4m3fn_t`或`fp8_e5m2_t`。
- `scaleAlg=0`使用OCP scale，`scaleAlg=1`使用cuBLAS/BLAS scale。
- 后处理使用
  [`BlockEpilogueSwigluMxQuant`](../../epilogue/block/block_epilogue_swiglu_mx_quant.md)，
  输出MXFP8。

`N/2`是32的倍数。WeightNZ的gate/linear半区和每个输出tile均从完整的
NZ/ZN分形边界开始，Cube分别搬运两个半区到连续的L1/L0C列。

### Swish路径

标量 β 由Epilogue Params指定，默认1（SiLU）。

- 使用`ConcatN=false`，后处理替换为
  [BlockEpilogueSwishMxQuant](../../epilogue/block/block_epilogue_swish_mx_quant.md)。
- 完整FP32矩阵乘结果加bias后逐元素计算`Swish(x, β)`，以BF16 RINT舍入后执行MXFP8 RINT量化。
- ND路径中，A、B可分别选用`fp8_e4m3fn_t`或`fp8_e5m2_t`，并分别设置是否转置。
- WeightNZ路径中，A可选上述两种FP8类型且不转置；B为`fp8_e4m3fn_t`，可设置是否转置。
- 输出dtype由Epilogue指定；example使用与A相同的类型。
- `scaleAlg`仅支持0（OCP）或1（BLAS），输出保留完整N，N无64对齐要求。
- `epilogueParams.baseN`传入完整tile宽度；单batch、多batch、A全载及非全载均使用同一Epilogue。

### Sigmoid激活与逐元素乘法路径

- 使用`ConcatN=false`和[BlockEpilogueSigmoidMulMxQuant](../../epilogue/block/block_epilogue_sigmoid_mul_mx_quant.md)。
- 输入矩阵的dtype、ND/NZ与转置组合沿用上述Swish路径；额外的乘法输入张量为BF16 ND，shape必须为完整输出`[batch...,M,N]`，不支持广播。
- `epilogueParams={yGm,yScaleGm,mulInputGm,scaleAlg}`，其中`mulInputGm`与权重B地址独立；无beta、baseM/baseN参数。
- FP32矩阵乘结果先做sigmoid，再与升为FP32的乘法输入张量逐元素相乘；乘积RINT转BF16后复用MXFP8量化。输出保留完整N。
- 每个batch的乘法输入偏移与Y使用相同的元素偏移；`UpdateGlobalAddr`将该偏移按BF16元素寻址，scale仍使用字节偏移。
- 该路径在epilogue消费完FP32 UB输入后通知Cube；233KiB UB中的BF16乘法输入/乘积原地复用，GM输入只读。

### Scale与DualDst

- `scaleAGmAddr`、`scaleBGmAddr`的数据类型均为`fp8_e8m0_t`。
- 令`H=N`（GELU/Swish/SigmoidMul）或`H=N/2`（SwiGLU），输出形状为
  `y=[batch..., M, H]`、`yScale=[batch..., M, ceil(H/64), 2]`。
- `scaleAlg=0/1`分别选择OCP和cuBLAS/BLAS；两者在FP8表示边界附近的差异与选择建议见
  [`MxQuant`](../../epilogue/tile/arch35/mx_quant.md#ocp与cublas算法选择)。
- `BlockMmad`的`DispatchPolicy::L0C2UB_MODE`必须为
  `L0C2UB_MODE_DUAL_DST_SPLIT_M`。
- AIC写入UB的M维按2对齐；AIC与AIV通过Cube/Vector flag逐tile同步。

### Batch

- 支持4维Batch：`batchA1..4`、`batchB1..4`、`batchC1..4`。
- A/B的每个Batch维度必须与C对应维相等或可广播。
- x1Scale/x2Scale的Batch维度分别跟随A/B。
- Bias支持一维N，或由`biasThreeDim`指定的Batch形式。SwiGLU的bias长度仍为原始N，
  在gate/linear split之前加到完整矩阵乘结果上，不能按`N/2`传入。

## 模板参数

```cpp
template <
    class ProblemShape,
    class BlockMmad,
    class BlockEpilogue,
    class BlockScheduler>
class GemmUniversal<...>;
```

| 参数 | 说明 |
|---|---|
| `ProblemShape` | 问题形状`(M, N, K, Batch)` |
| `BlockMmad` | MX MMAD组件，ScheduleType为`KernelMmadWithScaleMxActivationQuant` |
| `BlockEpilogue` | GELU/SwiGLU/Swish/SigmoidMul动态MX量化组件，须与`ConcatN`匹配；同步约定见下文 |
| `BlockScheduler` | QBMM分块调度器 |

## 数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    BlockEpilogueParams epilogueParams;
    L1Params l1Params;
    BlockSchedulerParams schParams;
    QBMMTiling qbmmParams;
};
```

### QBMMTiling

```cpp
struct QBMMTiling {
    uint32_t batchA1, batchA2, batchA3, batchA4;
    uint32_t batchB1, batchB2, batchB3, batchB4;
    uint32_t batchC1, batchC2, batchC3, batchC4;
    uint32_t biasThreeDim;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t isBias;
    uint32_t dbL0C;
    uint32_t bMustHitL2;
};
```

`bMustHitL2`非0时保持B的默认L2 Cache策略；为0时，Kernel可根据当前M/N tile
和B的布局关闭B的L2 Cache。

## 公共接口

### operator()

```cpp
__aicore__ inline void operator()(const Params& params)
```

公开调用入口，内部执行以下流程：

1. 初始化输入地址、Batch元数据、BlockMmad和BlockEpilogue。
2. SwiGLU路径把逻辑调度宽度设置为原始`N/2`，并把调度`baseN`同步减半。
3. Batch为1时直接处理；Batch大于1时计算各输入步长并执行4维广播循环。
4. 对每个tile，AIC完成MX MMAD和Fixpipe写入后通知AIV；AIV等待数据就绪，再调用epilogue。
5. GELU/Swish/SigmoidMul由Epilogue通知输入UB可复用，SwiGLU由Kernel通知；AIC在下一tile及退出前等待。

## 内部流程

### Batch地址换算

`CalcBatchStrides`根据逻辑M/N/K、数据类型和B布局计算：

- A/B、ScaleA/ScaleB和Bias的Batch步长。
- C/y/yScale的Batch步长。
- A/B每个Batch维度相对C的广播倍数。

`ProcessBatchLoop`迭代`batchC1..4`，通过`AddBatchOffset`更新当前Batch的A/B、
Scale、Bias和epilogue输出地址。

### 单tile处理

```text
AIC: WaitForVector（除首 tile）
     -> slice A/B/Scale/Bias
     -> BlockMmad
     -> DualDst Fixpipe 到 UB
     -> NotifyVector

AIV（GELU/Swish/SigmoidMul）:
     WaitForCube（Kernel）
     -> 激活结果写入独立 BF16 区（Epilogue）
     -> NotifyCube：释放输入 UB（Epilogue）
     -> 动态 MX 量化、提交 y/yScale 写回（Epilogue）

AIV（SwiGLU）:
     WaitForCube（Kernel）
     -> Epilogue：激活、量化、提交 y/yScale 写回
     -> NotifyCube：释放输入 UB（Kernel）
```

SwiGLU使用逻辑输出坐标`(M, H)`，其中`H=N/2`；Batch输出偏移和`yScale`
步长也按H计算。

### 输入UB复用通知的所有权

`NotifyCube()`的职责按`BlockMmad::CONCAT_N`约定：

| `ConcatN` | Epilogue | 通知执行者与时机 |
| --- | --- | --- |
| `false` | GELU/Swish/SigmoidMul | Epilogue完成输入区的最后一次读取后通知 |
| `true` | SwiGLU | Kernel在Epilogue的`operator()`返回后通知 |

自定义Epilogue须遵循同一约定：`ConcatN=false`时自行通知，`ConcatN=true`时由Kernel通知。
每个参与tile的AIV须恰好通知一次。GELU/Swish/SigmoidMul的零行分支在返回前通知；SwiGLU的零行分支返回后由Kernel通知。

GELU/Swish/SigmoidMul在激活结果写入BF16区后、MX量化前通知，允许Fixpipe复用每个AIV的FP32输入区`[0, 131072)`字节。
输出与scale的搬出及复用由Epilogue的`V_MTE3` / `MTE3_V`保护，析构时等待最后一次搬出完成。

Kernel负责`NotifyVector()` / `WaitForCube()`数据就绪同步。AIC首tile无需等待输入释放，
后续tile（包括跨batch）及退出前通过`WaitForVector(..., true)`等待两个AIV的通知。

## SwiGLU WeightNZ组件组装示例

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using AType = fp8_e4m3fn_t;
using BType = fp8_e4m3fn_t;
using OutType = fp8_e5m2_t;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nz_layout_ptn; // B 转置时使用 zn_layout_ptn
using LayoutC = asc::te::nd_ext_layout_ptn;

constexpr uint64_t FullLoadMode = Blaze::Gemm::NONE_FULL_LOAD_MODE;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<
    FullLoadMode,
    false,
    Blaze::Gemm::KernelMmadWithScaleMxActivationQuant,
    Blaze::Gemm::L0C2UB_MODE_DUAL_DST_SPLIT_M,
    0,
    true>; // ConcatN=true：SwiGLU 拼接 N 布局，epilogue 输出宽 N/2
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB,
    float, LayoutC, float, LayoutC>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueSwigluMxQuant<
    OutType, float, fp8_e8m0_t>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, FullLoadMode, LayoutA, LayoutB, AType>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

WeightNZ的epilogue参数按字段赋值：

```cpp
typename BlockEpilogue::Params epilogueParams{};
epilogueParams.yGmAddr = y;
epilogueParams.yScaleGmAddr = yScale;
epilogueParams.scaleAlg = scaleAlg;
```

## 性能建议

- `kL1`按`MXFP_DIVISOR_SIZE`（64）对齐。
- `l1BufNum`可按L1容量选择2、3或4。
- 大K、小M场景可选择A全载模式。
- SwiGLU的host tiling将matmul `baseN`按128对齐；主半区tile按64对齐，
  32列尾块仍满足搬运对齐。

## 适用场景

- 多Batch或需要A/B Batch广播的QuantMatmulActivationQuant。
- MXFP4/MXFP8 GELU融合输出量化。
- MXFP8 SwiGLU的ND或WeightNZ权重输入。
- MXFP8 Swish的ND或WeightNZ权重输入，输出保留完整N。
