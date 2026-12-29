# Block Mmad Qgmm Mx

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_qgmm_mx.h)

## 功能说明

MX量化Grouped Matmul的Block组件，基于Tensor API实现。普通MX由AIC计算；双级量化使用AIC/AIV协同执行。
组件负责单核block内的A/B、ScaleA/ScaleB搬运与L0 tile级MX Mmad计算，并处理bias；
融合SwiGLU路径还可同时计算权重左右两个N半区，并将两个结果拼接写入UB。

**继承思路参考**：[Block Mmad公共框架](./block_mmad.md)

## 特殊约束

### 调度策略限制

仅支持`GroupedMatmulWithScaleMx`调度策略，不用于Basic、QBMM或StreamK路径。

### 量化数据类型支持

支持以下典型MX量化输入类型：

- `fp4x2_e2m1_t`
- `fp4x2_e1m2_t`
- `fp8_e5m2_t`
- `fp8_e4m3fn_t`
- `hifloat4x2_t`

A/B支持同位宽的MXFP4、MXFP8或HiF4×HiF4组合，以及`AType=fp8_e4m3fn_t`、
`BType=fp4x2_e2m1_t`或`hifloat4x2_t`的MXA8W4 / MxA8HiF4组合。
其中，ND A / ZN B / DN ScaleB的原生混合输入覆盖路径仅支持9201/9202架构。

MXA8W4 / MxA8HiF4的A/B按各自数据类型执行MX Mmad，L1缓冲区大小和L1/L0的C0分别按A/B类型计算；
FP8的C0为32，FP4/HiF4为64。Bias支持`half`、`bfloat16_t`、`float`，
其中`half`、`bfloat16_t`在从L1搬入BiasTable时转换为`float`。

### Scale类型

ScaleA/ScaleB分别由A/B类型决定：MXFP4/MXFP8使用`fp8_e8m0_t`，每K64使用两个scale；
HiF4使用32位`AscendC::hif4_scale`，每K64使用一个scale。

### MTE2预分配

ND A / ZN B的MXA8W4 / MxA8HiF4路径中，A、B、ScaleA、ScaleB和bias从GM搬入L1时，根据当前tile的A/B
搬运量和K维大小选择MTE2预分配模式：

```cpp
aBytes = curM * min(K, kAL1)
bBytes = curN * min(K, kBL1) / 2
enable = (aBytes + bBytes < 128 KiB) || (K <= 1024)
```

`curM`、`curN`为当前tile的M/N维大小，`K`为当前group的K维大小；
`aBytes`、`bBytes`分别为A/B单轮搬运的字节数。
`enable`为`true`时，使用`Tile::CopyGM2L1TraitPreAllocation`启用预分配；
为`false`时使用默认搬运模式。

普通同位宽MXFP8/MXFP4在A6 GroupedMatmul中沿用公共K对齐策略，
A、B、ScaleA、ScaleB和bias直接选择预分配搬运，无需计算上述动态门槛。
双级量化、DN A / ND B混合位宽InplaceAdd和SwiGLU拼接路径保留默认搬运模式。

HiF4×HiF4的非拼接计算路径按L1配置的K长度计算A/B字节数，并使用独立的预分配条件：

```cpp
aBytes = ElementsToBytes<AType>(curM * kAL1)
bBytes = ElementsToBytes<BType>(curN * kBL1)
enable = aBytes + bBytes <= 128 KiB
```

HiF4的`ElementsToBytes`按每字节两个元素向上取整。此分支直接使用`kAL1`、`kBL1`，
不与`K`取最小值；字节数之和等于128 KiB时仍启用预分配，且没有`K <= 1024`时直接启用的条件。

### 计算模式

普通MX的MMAD在AIC执行；双级量化策略下，AIC生成分段partial，AIV通过epilogue完成外层scale、FP32累加、bias和输出。

### 输出目标

默认将结果直接输出到GM；当`TensorC`位于UB时，使用MIX Split-M copy trait将float
L0C结果写到双AIV可见的UB，供融合Epilogue消费。

### N拆分输出

`GroupedMatmulWithScaleMx`的第五个模板参数`SplitOutput_`默认为`false`。设为`true`时，
普通MX GMM可在满足以下条件时将当前N tile的256列拆为两个128列面板：

- 输出位于GM，不启用原子累加、bias或L0C双缓冲。
- `kAL1 >= kBL1`，且当前N tile的实际宽度为256。
- 当前M tile为正数、16对齐，且`curM * 256 * sizeof(float)`不超过L0C容量。
- `baseK > 0`，且当前group的K能被`baseK`整除。

两个面板共享每个K-L0 tile的A和ScaleA搬运，在最后一个K-L0 tile中分别完成MMAD后立即通过Fixpipe写回对应的GM面板。
任一条件不满足时，使用原有整块计算和输出路径。

### SwiGLU双源拼接

- `LayoutB_`可直接传入B布局，也可传入`tuple<LayoutB, LayoutScaleB>`。当B为NZ/ZN时，
  `LayoutScaleB`仍分别使用`scaleb_nd_layout_ptn` / `scaleb_dn_layout_ptn`。
- 融合路径把完整N维平均拆成左右两个半区。`gmBLeft/gmBRight`与
  `gmScaleBLeft/gmScaleBRight`必须分别指向两个半区的同一M/K窗口。
- 普通NZ/ZN Tensor使用双源overload；该overload通过编译期校验拒绝其他B布局。
  ND/DN可使用单源overload，由`CopyConcatGM2L1`按完整N的stride取得右半区。
- 提供自定义`CopyConcatGM2L1`搬运重载的Tensor view（例如MegaMoe的
  `Gmm1NzWeightView`）继续使用单源overload；编译期`HasDualSource`门控保留
  其自定义搬运，不将该view转交普通NZ/ZN双源Tensor Copy。
- `singleShape`的N是单个半区宽度；拼接后的L1B、ScaleB和UB C的N宽度均为其2倍，
  即UB输出逻辑形状为`[blockM, 2 * blockN]`。
- 普通NZ/ZN双源Tensor在按需补零后，通过tensor_api NZ2NZ/ZN2ZN分别搬运左右半区。
  单源view始终使用`CopyConcatGM2L1`通用拼接。

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| `TRANS_A` | A是否转置 |
| `TRANS_B` | B是否转置 |
| `C0_SIZE_A` / `C0_SIZE_B` | A/B各自的C0对齐大小，FP4/HiF4为64，FP8为32 |
| `IS_MX_A8W4` | 当A为ND布局的FP8 E4M3、B为ZN布局的FP4 E2M1或HiF4，且ScaleB为DN布局时取`true` |
| `SCALE_C0` | MXFP4/MXFP8 Scale的C0对齐大小，为2 |
| `SCALE_BUFFER_NUM` | Scale双缓冲数量 |
| `HALF_L0_SIZE` | L0A/L0B半缓冲大小 |
| `HALF_L0C_SIZE` | L0C半缓冲大小 |

## 特殊类型别名

| 别名 | 含义 |
|------|------|
| `ProblemShape` | 当前group的问题规模 |
| `BlockShape` | 单核block形状 |
| `MxL0AType` | A在L0中的数据类型 |
| `MxL0BType` | B在L0中的数据类型 |
| `LayoutB` | `LayoutB_`的B数据布局；tuple形式取第0项 |
| `LayoutScaleB` | ScaleB的GM布局；tuple形式取第1项，否则按B是否转置推导 |

## 特殊数据结构

### Params

```cpp
struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR bGmAddr;
    GM_ADDR cGmAddr;
    GM_ADDR biasGmAddr;
    GM_ADDR scaleAGmAddr;
    GM_ADDR scaleBGmAddr;
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `aGmAddr` | A的GM地址 |
| `bGmAddr` | B的GM地址 |
| `cGmAddr` | C的GM地址 |
| `biasGmAddr` | bias的GM地址，可为空 |
| `scaleAGmAddr` | A对应的per-token scale地址 |
| `scaleBGmAddr` | B对应的per-group scale地址 |

### L1Params

```cpp
struct L1Params {
    uint64_t kAL1;
    uint64_t kBL1;
    uint64_t scaleKL1;
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `kAL1` | A的L1 K轴切分 |
| `kBL1` | B的L1 K轴切分 |
| `scaleKL1` | ScaleA/ScaleB共享的L1 K轴切分 |

参数约束：

- `kAL1`、`kBL1`、`scaleKL1`均需大于0。
- `kAL1`、`kBL1`建议按`MXFP_DIVISOR_SIZE`（64）对齐；末尾K tail由实现内部padding处理。
- 当`kAL1 >= kBL1`时，外层按`kAL1`复用A，要求`kAL1`是`kBL1`的整数倍。
- 当`kBL1 > kAL1`时，外层按`kBL1`复用B，要求`kBL1`是`kAL1`的整数倍。
- `scaleKL1`必须不小于外层L1 K窗口`max(kAL1, kBL1)`，且应为该外层窗口的整数倍；Scale只在`scaleKL1`边界搬运一次，并在窗口内复用。

### MmadParams

```cpp
struct MmadParams {
    BlockShape tileShapeL0;
    L1Params l1Params;
    bool isBias;
    bool enableL0cPingPong;
    uint8_t l1BufferStage{DOUBLE_BUFFER_COUNT};
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `tileShapeL0` | L0 tile形状 |
| `l1Params` | A、B和Scale的L1 K轴切分参数 |
| `isBias` | 是否计算bias |
| `enableL0cPingPong` | 是否启用L0C ping-pong |
| `l1BufferStage` | A/B的L1缓冲级数，默认值为`DOUBLE_BUFFER_COUNT` |

`l1BufferStage`取值说明：

- `DOUBLE_BUFFER_COUNT`：使用双缓冲，L1占用较小，也是默认配置。
- `TRIPLE_BUFFER_COUNT`：使用三缓冲，增加A/B搬运与计算的流水重叠，以提升性能。
- 仅值为`TRIPLE_BUFFER_COUNT`时启用三缓冲；其他值均按双缓冲处理。
- 该字段只控制A/B的L1缓冲级数，ScaleA/ScaleB仍使用`SCALE_BUFFER_NUM`指定的双缓冲。
- 启用三缓冲前，调用方应通过tiling确认L1空间可以容纳对应布局；空间不足时应设置为`DOUBLE_BUFFER_COUNT`。

## 特殊成员方法

### Init函数

```cpp
__aicore__ inline void Init(
    const ProblemShape& problemShape,
    const MmadParams& params)
```

功能：

- 初始化当前group的`m/n/k`
- 设置L0 tile和L1切分参数
- 根据`l1BufferStage`初始化并重置组内双缓冲或三缓冲状态

### UpdateParamsForNextProblem函数

```cpp
__aicore__ inline void UpdateParamsForNextProblem(const ProblemShape& problemShape)
```

功能：

- 在grouped matmul切换到下一个group时刷新`m/n/k`
- 保持同一个block组件在不同group间复用

### operator() 函数

```cpp
template <typename TensorA, typename TensorB, typename TensorScaleA,
          typename TensorScaleB, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(
    const TensorA& gmA, const TensorB& gmB,
    const TensorScaleA& gmScaleA, const TensorScaleB& gmScaleB,
    const TensorBias& gmBias, const TensorC& gmC,
    const BlockShape& blockShape);
```

普通MX使用原有接口处理一个单核block；输入tensor由kernel完成slice。普通MX的bias、最终输出与面板输出行为保持不变。

### operator() 重载（双级MX）

```cpp
template <class PartialTiles_, class TensorA_, class TensorB_, class TensorScaleA_, class TensorScaleB_,
          class TensorPartial_, uint32_t BufferCount, class Channel_>
__aicore__ inline void operator()(
    const TensorA_& gmA, const TensorB_& gmB,
    const TensorScaleA_& gmScaleA, const TensorScaleB_& gmScaleB,
    const TensorPartial_ (&partialBuffers)[BufferCount],
    const BlockShape& blockShape, uint64_t totalK, uint64_t segmentK, Channel_& channel);
```

`PartialTiles_`由Kernel显式指定，要求支持`(rows,cols)`构造、嵌套`Tile`类型和`Next(Tile&)`；`Tile`提供`m/n/rows/cols`。Kernel将同一个私有遍历器类型传给生产端和消费端，保证微块顺序一致。BlockMmad不依赖BlockScheduler或具体Kernel类型。

`Channel_`通过模板推导，要求提供`BufferIndex/Acquire/Publish`。`Publish`发出ready后推进本地通道序号。`partialBuffers`是Kernel从Epilogue获取的FP32 UB Tensor视图数组，包含128×128微块和split-M所需的行对齐。BlockMmad按缓冲区编号选择视图，并按微块行数切片，UB地址及列pitch由Epilogue确定。

仅由双级策略的AIC调用。接口复用`RunL1AOuter`的L1循环、搬运和scale缓存，使用Kernel下发的`totalK`和`segmentK`决定K范围及A/B条带长度。每段按N/M顺序生成最多128×128的FP32 partial，跨段归约由Epilogue完成。

通道维护两个UB部分和缓冲区的credit和ready/ack。BlockMmad用自身计数器轮转三路L0C。两个计数各自跨输出块和专家延续。Kernel在AIV初始化通道credit，在AIC完成后回收credit。Epilogue管理partial布局、level0 scale、FP32跨段归约、最终bias和cast。

初始化、scale与同步接口见[BlockEpilogueDualLevelScale](../../epilogue/block/block_epilogue_dual_level_scale.md)。

### SwiGLU拼接operator() 函数

```cpp
template <typename TensorA, typename TensorB, typename TensorScaleA,
          typename TensorScaleB, typename TensorUbC>
__aicore__ inline void operator()(
    TensorA gmA, TensorB gmBLeft, TensorScaleA gmScaleA,
    TensorScaleB gmScaleBLeft, TensorUbC& ubC,
    const BlockShape& singleShape);

template <typename TensorA, typename TensorB, typename TensorScaleA,
          typename TensorScaleB, typename TensorUbC>
__aicore__ inline void operator()(
    TensorA gmA, TensorB gmBLeft, TensorB gmBRight,
    TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft,
    TensorScaleB gmScaleBRight, TensorUbC& ubC,
    const BlockShape& singleShape);
```

功能：

- 第一个overload供ND/DN单源拼接路径及提供自定义搬运重载的Tensor view使用。
- 第二个overload供NZ/ZN双源路径使用，左右B和ScaleB slice均由Kernel/Scheduler显式传入。
- 按拼接后的N宽度执行MMAD，结果按`[left, right]`顺序写入同一UB，供SwiGLU Epilogue使用。

## 调用示例

### 组件组装

```cpp
using AType = fp8_e4m3fn_t;
using BType = fp8_e4m3fn_t;
using CType = float;
using BiasType = float;

using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nz_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;

using DispatchPolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<0>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
```

### 组件初始化

```cpp
BlockMmad blockMmad;

BlockMmad::ProblemShape problemShape{m, n, k, 0};
BlockMmad::BlockShape tileShapeL0{baseM, baseN, baseK, 0};
BlockMmad::L1Params l1Params{kAL1, kBL1, scaleKL1};
uint8_t l1BufferStage = TRIPLE_BUFFER_COUNT;
BlockMmad::MmadParams params{tileShapeL0, l1Params, isBias, enableL0cPingPong, l1BufferStage};

blockMmad.Init(problemShape, params);
```

### 组件执行

```cpp
auto gmBlockA = gmA.slice(...);
auto gmBlockB = gmB.slice(...);
auto gmBlockScaleA = gmScaleA.slice(...);
auto gmBlockScaleB = gmScaleB.slice(...);
auto gmBlockBias = gmBias.slice(...);
auto gmBlockC = gmC.slice(...);

const int64_t blockK = problemK;
BlockMmad::BlockShape blockShape{blockM, blockN, blockK, 0};
blockMmad(gmBlockA, gmBlockB, gmBlockScaleA, gmBlockScaleB, gmBlockBias, gmBlockC, blockShape);
```

## 数据流

```text
GM(A/B) + GM(ScaleA/ScaleB) + GM(Bias)
    -> L1
    -> L0A/L0B + Scale Buffer
    -> MmadTraitMX
    -> L0C
    -> GM(C) 或 UB(C，MIX Epilogue)

SwiGLU NZ/ZN：
GM(A) + GM(B-left/B-right) + GM(ScaleA/ScaleB-left/ScaleB-right)
    -> 拼接 L1 B/ScaleB
    -> 按拼接后的 N 宽度执行 Mmad
    -> UB([blockM, 2 * blockN])
```

## 适用场景

- MX量化grouped matmul的tensor_api kernel
- group间`m/n/k`动态变化的场景
- 同时处理输入scale与权重scale的grouped matmul场景
