# Block Epilogue GELU(tanh) MX Quant

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_gelu_tanh_mx_quant.h)

## 功能说明

`BlockEpilogueGeluTanhMxQuant`在AIV上读取UB中的FP32矩阵乘结果，执行
GELU（tanh）和动态MX量化，将FP8/FP4输出`y`与E8M0 scale写回GM。

本组件的计算流程为：

```text
L0C(float) → UB(float) → GELU(tanh, fp32) → bf16
           → MX quantization → y(FP8/FP4) + yScale(E8M0)
```

GELU的tanh近似公式为：

$$
\operatorname{GELU}(x)=0.5x\left(1+\tanh\left(\sqrt{2/\pi}\left(x+0.044715x^3\right)\right)\right)
$$

实现采用以下指数形式计算：

$$
\operatorname{GELU}(x)=\frac{x}{1+\exp\left(-\sqrt{8/\pi}\left(x+0.044715x^3\right)\right)}
$$

激活计算以fp32完成，结果存储为bf16，后续MX scale计算和FP8/FP4
量化均基于该bf16激活结果进行。

### MX A8W4权重转换流水

`BlockEpilogueGeluTanhMxQuant<OutputType, float>` 通过 `Params` 接收权重转换流水的 UB 输入偏移和缩放系数。
MX A8W4 Kernel 将输入偏移设为 80 KiB，并在 GELU 前乘以 64 恢复权重转换的数值比例。
该路径使用普通除法计算 GELU，沿用 BF16 舍入和 MX 量化组件，支持两种 FP8 输出。
共享 UB 时，输出 DMA 使用独立的事件编号。Epilogue 在返回前等待当前 tile 的输出搬运完成，随后权重转换可复用 UB。

## 支持范围

- 输入累加类型：仅支持`float`。
- 输出类型：`fp8_e4m3fn_t`、`fp8_e5m2_t`、`fp4x2_e2m1_t`、`fp4x2_e1m2_t`。
- 激活函数：仅支持 GELU（tanh），不支持 GELU（erf）。
- yScale 类型：`fp8_e8m0_t`，以 E8M0 shared exponent 表示。
- 执行位置：AIV，配合 AIC:AIV=1:2 的 MIX Kernel。
- 上游 Kernel 为普通 GMMAQ 的 `KernelGroupedMmadWithScaleMxActivationQuant`
  和带权重转换的 `GmmWeightQuantMxEpilogueKernel`。

## 动态MX量化

量化沿N轴进行，每32个元素计算一个shared exponent。对一组激活值
`{v_i}`，OCP量化的概念流程为：

$$
shared\_exp=\left\lfloor\log_2\left(\max_i |v_i|\right)\right\rfloor-e_{max}
$$

$$
scale=2^{shared\_exp},\qquad q_i=\operatorname{cast\_to\_dst\_type}(v_i/scale)
$$

其中`e_max`由目标输出类型决定。`scale`写入E8M0 yScale，`q_i`写入
目标FP8/FP4输出。

### 量化算法

| `scaleAlg` | 算法 | 支持范围与说明 |
|------|------|------|
| `0` | OCP | 支持FP8、`FLOAT4_E2M1`和`FLOAT4_E1M2`输出，按MX shared exponent规则量化 |
| `1` | cuBLAS | 仅支持FP8输出；根据每个量化块的最大绝对值计算E8M0 scale |
| `2` | FP4动态dtype range | 仅支持`FLOAT4_E2M1`；使用`dstTypeMax`调整目标dtype范围，必要时回退到通用cuBLAS scale计算 |

cuBLAS类路径先计算量化块的最大绝对值，再按目标dtype的最大可表示值
得到浮点scale，并向上取整到E8M0可表示的scale，保证量化结果不溢出。

### `dstTypeMax`

`dstTypeMax`主要用于`scaleAlg=2`：

- `0.0`：使用默认目标范围。
- `[6.0, 12.0]`：使用指定的FP4 E2M1目标最大值。
- `0.0`、`6.0`和`7.0`使用动态范围优化路径；其他合法值使用通用
  cuBLAS scale计算。

## 输出scale布局

每32个N元素参与一次shared exponent归约，但yScale按每64个N
元素存放两个E8M0值。对于一个完整问题，单行scale的元素数为：

```text
scaleN = ceil(N / 64) * 2
```

因此yScale的逻辑布局等价于：

```text
(M, ceil(N / 64), 2)
```

实际存储按行连续排列。FP4输出为两个元素打包一个字节，因此FP4的y
地址偏移、拷贝长度和行间stride均按2个元素/字节进行换算；yScale
仍按E8M0字节存储。

FP4 的 UB 输出槽按打包后的字节数分配。当前 tile 的量化视图按
`ceil(mSize * Align32(singleN) / 2)` 字节计算，每个槽的容量按该 AIV
可处理的最大 tile 计算并向上对齐到 32 字节。

## 模板参数

~~~cpp
template <typename DataTypeOut_, typename DataTypeIn_ = float>
class BlockEpilogueGeluTanhMxQuant;
~~~

| 参数 | 说明 |
|------|------|
| `DataTypeOut_` | 量化输出类型 |
| `DataTypeIn_` | FP32 累加类型，默认 `float` |

普通 GMMAQ 的输出 `MTE3_V` 事件从 0 开始。共享 UB 时，权重 prologue
使用事件 0–3，epilogue 的输出事件从 4 开始，事件 ID 为基址加输出槽号。

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| `DataTypeOut` | 输出类型，必须为FP8或FP4类型 |
| `DataTypeIn` | 输入类型，固定为`float` |
| `BlockShape` | 当前AIC/AIV tile的形状`(M, N, K, batch)` |
| `ProblemShape` | 当前group的问题形状`(M, N, K, batch)` |
| `OutputOffsets` | 当前group的y和yScale输出偏移 |

## 参数结构

### `OutputOffsets`

```cpp
struct OutputOffsets {
    int64_t yOffset;
    int64_t yScaleOffset;
};
```

`OutputOffsets`由QGMM scheduler为当前group和当前block计算。`yOffset`
按输出元素计数，`yScaleOffset`按E8M0 scale元素计数；FP4的y偏移由
epilogue内部转换为打包后的字节偏移。

### `Params`

```cpp
struct Params {
    GM_ADDR yGmAddr;
    GM_ADDR yScaleGmAddr;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t scaleAlg;
    float dstTypeMax;
    uint32_t inputUbOffset{0};
    float inputScale{1.0F};
    bool shareOutputUb{false};
    uint8_t outputUbBufferCount{1};
};
```

| 参数 | 说明 |
|------|------|
| `yGmAddr` | 量化输出 y 的 GM 地址 |
| `yScaleGmAddr` | E8M0 yScale 的 GM 地址 |
| `baseM`、`baseN` | 基础 tile 大小，用于 UB 临时空间规划 |
| `scaleAlg` | MX scale 算法，支持 OCP、cuBLAS 和 FP4 动态范围路径 |
| `dstTypeMax` | FP4 动态范围路径使用的目标 dtype 最大值 |
| `inputUbOffset` | FP32 累加结果的 UB 字节偏移 |
| `inputScale` | GELU 前施加到 FP32 累加结果的缩放系数 |
| `shareOutputUb` | 普通 GMMAQ 默认使用 `false`。A8W4 权重转换 kernel 初始化 epilogue 时设为 `true` |
| `outputUbBufferCount` | 输出 UB 槽数，由调用方根据 UB 容量设置 |

## 接口

### `Init`

```cpp
__aicore__ inline void Init(const Params& params)
```

两侧都保存参数引用，AIV 另外执行以下初始化：

1. 根据`DataTypeOut`设置目标类型的最大指数和默认最大值。
2. 按最大tile规模规划输入、激活、scale、量化输出和临时UB空间。
3. 保存y/yScale的GM基地址。

AIC侧不分配和初始化epilogue的vector临时资源。

### `GetAccumulatorTensor`

返回 Fixpipe 写入的 FP32 UB 视图。地址由 `inputUbOffset` 指定，M 向上对齐
到 2，N 行跨度向上对齐到 32 个元素。

### `UpdateNextProblem`

```cpp
__aicore__ inline void UpdateNextProblem(const ProblemShape& problemShape)
```

切换到下一个group时更新当前group的N维度和yScale行跨度：

```text
n_      = problemShape.N
scaleN_ = ceil(N / 64) * 2
```

### `UpdateGlobalAddr`

```cpp
__aicore__ inline void UpdateGlobalAddr(const OutputOffsets& baseOutputOffsets)
```

根据当前group的输出偏移刷新y/yScale的GM地址。对于FP4输出，y的
元素偏移会在内部右移一位，以匹配两个FP4元素共用一个字节的存储格式。

### `operator()`

```cpp
__aicore__ inline void operator()(const BlockShape& blockShape, const OutputOffsets& outputOffsets)
```

根据当前`blockShape`和`outputOffsets`处理一个tile。

处理一个AIC/AIV tile：

1. 两个 AIV 按 M 维拆分当前 tile。普通 GMMAQ 中，没有分到有效行的 AIV 在返回前仍会向 AIC 发一次 ACK。
2. 从 `inputUbOffset` 读取 AIC 写入 UB 的 FP32 结果。普通 GMMAQ 默认使用 0，A8W4 权重转换流水使用 80 KiB 偏移。
3. 计算 GELU（tanh），并将激活结果转换为 bf16。
4. 按 32 个元素计算 MX shared exponent 和 reciprocal scale。
5. 将激活结果量化为 FP8 或 FP4。
6. 转换 yScale 的行布局，并将 y 与 yScale 写回 GM。

## GMMAQ/QGMM 组合方式

典型组合如下：

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

using DispatchPolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<
    0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMxActivationQuant>;

using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB,
    float, LayoutC, float, LayoutC>;

using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueGeluTanhMxQuant<
    OutputType, float>;

using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;

using GmmaqKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

QGMM Kernel按group list逐组更新问题形状和GM偏移：

1. scheduler 计算当前 group 的 A/B/Scale/Bias 输入偏移和 y/yScale 输出偏移。
2. AIC 使用 `BlockMmad` 完成 MX Grouped Matmul，并通过 DualDst fixpipe
   将 float L0C 结果写到 UB。
3. AIC 调用 `NotifyVector()`，AIV 调用 `WaitForCube()` 后执行本 epilogue。
4. 每个负责当前 tile 的 AIV 在 GELU 结束、FP32 输入 UB 已读完后调用一次
   `NotifyCube()`。AIC 等到两个 AIV 的 ACK 后，下一块 Fixpipe 可复用该输入区。
5. AIV 在 Quant 前等待所选输出槽的上一轮 MTE3 搬运完成，再执行 Quant 和
   y/yScale 写回。Quant 从独立的 BF16 激活区读取，可以和下一块 Fixpipe 重叠。

对应的上游实现为：

- [Kernel QGMM MX](../../gemm/kernel/kernel_qgmm_mx_basic.md)
- [BlockMmad QGMM MX](../../gemm/block/block_mmad_qgmm_mx.md)
- [QGMM MX ActivationQuant代码](../../../../include/blaze/gemm/kernel/kernel_qgmm_mx_activation_quant.h)

## 特殊约束

### 类型约束

- `DataTypeIn`必须为`float`。
- `DataTypeOut`必须为`fp8_e4m3fn_t`、`fp8_e5m2_t`、`fp4x2_e2m1_t`
  或`fp4x2_e1m2_t`。
- yScale固定使用E8M0表示。

### Tile与UB约束

- 一个AIC对应两个AIV；每个AIV处理当前tile的一个M子块。
- Host tiling需要满足：

  ```text
  ceil(baseM / 2) * baseN <= 128 * 256
  ```

- `Init()` 检查 `baseN` 的对齐要求。FP8 输出时，`baseN` 须为 32 的正整数倍；FP4 输出时，须为 64 的正整数倍。
- AIC 写入 UB 的 FP32 行跨度按 `Align32(singleN)`，M 方向按 2 对齐。
- 当前 FP4 直接搬出要求调用方保证输出 tile 的起始列按 64 个元素对齐，
  `singleN`（含尾块）为 64 的倍数，使打包后的 UB 行距按 32 字节对齐。
- N 维量化以 32 个元素为基本归约粒度，yScale 以 64 个 N 元素为地址
  粒度。

### Group与tail约束

- `UpdateNextProblem`和`UpdateGlobalAddr`必须在切换group时同步更新。
- QGMM ActivationQuant路径不能把最后一个group的N tail拆成小于
  64元素scale粒度且跨越scale group边界的子块，否则相邻子块可能
  覆盖同一个yScale group。
- 当前融合路径对最后一个group保持不拆分tail的调度语义。

### AIC/AIV同步约束

- AIV 必须在读取 UB 前等待 AIC 完成 L0C→UB。
- 普通 GMMAQ 依赖每个 AIV 在读完 FP32 累加器后发一次 ACK。下一块 Fixpipe
  只复用 FP32 输入区域，BF16 激活区、量化输出槽和 Scale 临时区须与该区域分开。
- A8W4 共享路径由上游 kernel 负责共享区握手。Epilogue 在 GELU 前等待所选
  输出槽可用，并在返回前等待当前 y/yScale 的 MTE3 搬运完成，随后权重
  prologue 才能复用共享 UB。该路径使用自己的握手事件。
- Kernel 的 `BlockMmad` 必须使用支持 DualDst 的 ActivationQuant
  dispatch policy。

## 与QBMMAQ Epilogue的关系

本组件与[Block Epilogue GELU MX Quant](./block_epilogue_gelu_mx_quant.md)
共享AIC+AIV融合、GELU后bf16中间结果和动态MX量化的基本数据流，但接口
和适用Kernel不同：

- QBMMAQ epilogue支持GELU（tanh）/GELU（erf）、float/bf16输入，以及
  `geluAlg`、`quantAlg`、`fp4RoundMode`参数。
- GMMAQ/QGMM epilogue仅支持float输入和GELU（tanh），使用
  `scaleAlg`、`dstTypeMax`参数。
- QBMMAQ处理Batch Matmul的batch偏移；GMMAQ/QGMM处理group list、
  group shape和每个group的y/yScale偏移。

因此，两者的文档结构和量化原理可以复用，但不能直接复用对方的参数、调度
和输入类型说明。

## 适用场景

- Ascend950上的GMMAQ/QGMM MX Grouped Matmul融合后处理。
- 需要在单个MIX Kernel中完成Grouped Matmul、GELU（tanh）和MXFP8/MXFP4
  activation quant的推理场景。
- 通过AIC计算与AIV向量后处理流水重叠，降低独立activation quant
  Kernel的额外访存和调度开销。
