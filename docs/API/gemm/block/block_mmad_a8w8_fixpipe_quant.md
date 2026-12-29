# Block Mmad A8W8 Fixpipe Quant

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_a8w8_fixpipe_quant.h)

## 功能说明

量化矩阵乘Block，基于Tensor API实现，仅支持AIC计算。该组件执行由`AType/BType`指定的量化A/B Cube Mmad累加，并根据调度策略选择L0C输出方式：普通QBMM和StreamK的Data Parallel（DP）block通过Fixpipe反量化写入C GM，StreamK（SK）block将当前K分片的累加结果写入workspace，等待AIV归约后统一反量化。文件名沿用A8W8路径命名，但实际输入类型不限定为`int8_t`。

**继承自**：[Block Mmad基础框架](./block_mmad.md)

## 特殊约束

### 调度策略限制

仅支持以下调度策略：

- `MatmulWithScaleFixpipeQuant<>`（非全载模式）
- `MatmulWithScaleFixpipeQuant<A_FULL_LOAD_MODE>`（A矩阵全载模式）
- `MatmulWithScaleFixpipeQuant<0, true>`（Atomic Add非全载模式）
- `MatmulWithScaleFixpipeQuant<A_FULL_LOAD_MODE, true>`（Atomic Add A矩阵全载模式）
- `MatmulWithScaleFixpipeQuant<FullLoadMode, AtomicAdd, KernelMmadWithScaleFixpipeQuantWithoutBatch>`
  （Batch固定为1；`FullLoadMode`支持非全载/A全载，`AtomicAdd`支持开启或关闭）
- `MatmulWithScaleFixpipeQuant<0, false, KernelQbmmPertensorMultiBlockStreamK>`（QBMM per-tensor StreamK，DP/SK混合输出）
- `MatmulWithScaleFixpipeQuant<0, false, KernelGroupedMmadWithScaleFixpipeQuant>`（GMM Fixpipe per-channel/per-group，S8S4等路径）
- `MatmulWithScaleFixpipeQuant<0, false, KernelGroupedMmadFixpipeQuant>`（GMM Cube Kernel，A8W8 fixpipe GMM）

`MatmulWithScaleFixpipeQuant`的`ScheduleType`默认为`KernelMmadWithScaleFixpipeQuant`（QBMM Cube Kernel使用），可通过第3个模板参数`ScheduleType_`覆盖为：

- `KernelMmadWithScaleFixpipeQuantWithoutBatch`：仅处理Batch为1的场景，Block的计算与输出逻辑不变，不执行多Batch广播和地址换算；
- `KernelQbmmPertensorMultiBlockStreamK`：QBMM per-tensor StreamK，Block通过`ScheduleType`编译期判断开启raw workspace输出能力；
- `KernelGroupedMmadWithScaleFixpipeQuant`：GMM/S8S4 Fixpipe per-channel/per-group；
- `KernelGroupedMmadFixpipeQuant`：GMM Cube Kernel（A8W8 fixpipe GMM）。

除`KernelQbmmPertensorMultiBlockStreamK`外的调度都将结果写入C GM、不启用workspace输出；只有它会在编译期启用原始累加结果的workspace输出路径。

不支持`MatmulWithScaleMx`、`GroupedMatmulWithScaleMx`或`MatmulMultiBlockBasic`。

### Grouped Matmul扩展

当`ScheduleType`为`KernelGroupedMmadWithScaleFixpipeQuant`时，本Block新增GMM Fixpipe能力：

- per-channel：完成完整K轴Mmad后，使用当前N分片的scale执行一次Fixpipe反量化。
- per-group：`ProcessPerGroup()`按`quantGroupSize`切分K轴；每个K-group使用独立scale完成Mmad和Fixpipe，首个group初始化输出，后续group累加到同一结果。
- per-group循环结束后恢复完整K轴循环状态，保证同一BlockMmad实例可以继续处理后续基本块。

该扩展只处理算子侧已经准备好的Cube输入，不包含INT4到INT8的展开逻辑。

### 量化数据类型支持

| 数据类型 | 说明 | C0_SIZE |
|---------|------|---------|
| int8_t | A8W8量化输入 | 由`c0_element<AType>`决定，通常为32 |
| hifloat8_t | HiFloat8量化输入 | 由`c0_element<AType>`决定，通常为32 |
| fp8_e5m2_t | FP8 E5M2量化输入 | 由`c0_element<AType>`决定，通常为32 |
| fp8_e4m3fn_t | FP8 E4M3FN量化输入 | 由`c0_element<AType>`决定，通常为32 |

说明：

- A矩阵类型由`AType`指定。
- B矩阵模板参数为`BTypeTuple`，其中第0个类型为B数据类型，第1个类型为X2 scale GM类型。
- 典型A/B组合包括`int8_t/int8_t`、`hifloat8_t/hifloat8_t`、`fp8_e4m3fn_t/fp8_e4m3fn_t`、`fp8_e4m3fn_t/fp8_e5m2_t`、`fp8_e5m2_t/fp8_e4m3fn_t`和`fp8_e5m2_t/fp8_e5m2_t`，最终以Tensor API Mmad静态检查为准。
- L0C累加类型使用显式条件映射：`int8_t`输入映射为`int32_t`，其他受支持输入映射为`float`。

### Scale因子类型

Fixpipe反量化使用X2 scale，支持两类输入方式：

- **Scalar scale**：`operator()`的`scaleGlobal`为`uint64_t`，Fixpipe搬出时使用标量scale。
- **Per-channel scale**：`scaleGlobal`为Tensor，Block将当前N分片的scale搬入L1，并在Fixpipe搬出时使用L1 scale Tensor。
- **Per-group scale**：仅用于GMM调度；`scaleGlobal`为`[quantGroupNum, N]`视图，每个K-group选择对应的一行scale。

当`CType`为`int32_t`时，结果直接以累加值搬出，不使用scale反量化。

### 计算模式

仅支持AIC模式，不支持AIV计算。

### 输出目标

普通QBMM和StreamK的DP block将结果写入C GM。

- [QBMM Cube](../kernel/kernel_qbmm_cube.md)的`CType`为`int32_t`时直接写出累加值。其余类型由Fixpipe应用标量或per-channel scale并转换为`CType`。HiF8和FP8输入可选`hifloat8_t`输出，启用bias时在缩放前加入fp32 bias。
- [per-tensor StreamK](../kernel/kernel_qbmm_pertensor_streamk.md)的DP block使用标量scale，输出类型限于`half`、`bfloat16_t`和`float`。

StreamK SK block输出到workspace GM：

- workspace类型与`L0CType`相同；
- 搬出时不传入scale，不执行反量化；
- 当前K分片的累加结果由`BlockEpilogueQbmmPertensorStreamK`归约后统一反量化。

### L1切分要求

- `kAL1`：A矩阵L1 K轴切分大小。
- `kBL1`：B矩阵L1 K轴切分大小。
- `l1BufNum`支持2、3或4缓冲。
- 非全载模式下，当`l1BufNum == 2`时支持`kAL1`与`kBL1`不同，并按A/B的K-L1大小选择复用策略。
- A全载模式下，A常驻L1，`kAL1`跟随`kBL1`，适用于A分片复用收益明显的场景。
- 注意：kAL1与kBL1不相等时必须满足整数倍关系。

### Mmad计算模式

使用默认Mmad trait，执行量化A/B Cube Mmad：

```cpp
using MmadAtomT = asc::te::mmad_atom<
    asc::te::mmad_traits<
        asc::te::mmad_operation,
        asc::te::mmad_trait_default>>;

asc::te::mmad(MmadAtomT{}.with(mmadParams), c1Local, l0aLocal, l0bLocal);
```

Bias仅在首个K-L1/L0迭代搬入BT并参与Mmad。StreamK SK block还要求`kCntIndex == 0`，确保反量化前bias在多个K分片中只累加一次。需要在反量化后处理的bias不应传给本Block；包含DP block的上层通路应在tiling阶段拒绝此类组合。

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| WEIGHT_NZ | B矩阵是否为NZ格式 |
| TRANS_A | A矩阵是否转置 |
| TRANS_B | B矩阵是否转置 |
| C0_SIZE | A/B C0对齐大小，由`asc::te::c0_element<AType>`推导 |
| C0_SIZE_L0C | L0C C0对齐大小，固定为16，定义于`common_utils.h` |
| SCALE_BUFFER_NUM | X2 scale L1缓冲数量，固定为2，定义于`common_utils.h` |
| DOUBLE_BUFFER_COUNT | A/B L1双缓冲数量，固定为2，定义于`common_utils.h` |
| STREAMK_BIAS_IN_MMAD | 当前StreamK数据类型和scale组合是否支持在Mmad阶段处理Bias。 |
| BIAS_IN_MMAD | Bias是否由BlockMmad处理；非StreamK调度恒为`true`，StreamK调度由`STREAMK_BIAS_IN_MMAD`决定。 |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| BType | `BTypeTuple`的第0个类型，表示B矩阵数据类型 |
| X2ScaleType | `BTypeTuple`的第1个类型，表示scale GM类型 |
| L0CType | Mmad累加输出类型，由`AType`推导 |
| MakeLayoutAL1 | A矩阵L1 Layout构建器（根据TRANS_A选择ZN/NZ） |
| MakeLayoutBL1 | B矩阵L1 Layout构建器（根据TRANS_B选择ZN/NZ） |

## 特殊数据结构

### Params

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};      // A 矩阵 GM 地址
    GM_ADDR bGmAddr{nullptr};      // B 矩阵 GM 地址
    GM_ADDR cGmAddr{nullptr};      // C 矩阵 GM 地址
    GM_ADDR biasGmAddr{nullptr};   // Bias GM 地址
    GM_ADDR scaleAGmAddr{nullptr}; // A 矩阵 Scale GM 地址
    GM_ADDR scaleBGmAddr{nullptr}; // B 矩阵 Scale GM 地址
    uint64_t oriK{0};              // 原始 K
    uint64_t kAL1{0};
    uint64_t kBL1{0};
    uint64_t l1BufNum{0};
    uint32_t mL0{0};
    uint32_t nL0{0};
    uint32_t kL0{0};
    QuantMode quantMode{QuantMode::DEFAULT};
    bool isBias{false};
    bool enableL0cPingPong{false};
};
```

说明：

- `scaleAGmAddr`由Kernel层用于per-tensor scale融合，Block主要消费传入的scalar scale或`scaleBGmAddr`对应的per-channel scale Tensor。
- `isBias`显式控制Block是否处理bias，不通过`biasGmAddr`是否为空推导。
- `Init()`对外接口入参为`const Params&`。

## 对外接口

### Init函数

```cpp
__aicore__ inline void Init(const Params& params);
```

功能：初始化BlockMmad的问题规模、L0/L1切分、scale模式、Bias标志及L0C双缓冲状态。新代码应优先使用该接口。

参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| params | `const Params&` | BlockMmad初始化参数。当前初始化过程使用`oriK`、`kAL1`、`kBL1`、`l1BufNum`、`mL0/nL0/kL0`、`quantMode`、`isBias`和`enableL0cPingPong`。 |

返回值：无。

非全载模式下，`l1BufNum == 2`时可分别使用`kAL1/kBL1`；`l1BufNum`为3或4时使用统一K-L1窗口。A全载模式下，A常驻L1，适用于A分片复用收益明显的场景。

### 兼容Init函数

```cpp
__aicore__ inline void Init(
    const ProblemShape& problemShape,
    const BlockShape& l0TileShape,
    const uint64_t& kAL1,
    const uint64_t& kBL1,
    const uint64_t& l1BufNum,
    QuantMode quantMode,
    bool isBias,
    bool enableL0cPingPong);
```

功能：保留原多参数初始化方式的源码兼容性。该接口在内部将参数转换为`Params`后调用`Init(const Params&)`，仅用于现有调用方迁移过渡，后续版本将废弃。新代码应直接构造`Params`，现有调用方也应逐步迁移到`Init(const Params&)`。

| 参数 | 说明 |
|------|------|
| problemShape | 原问题形状，K维用于初始化完整K轴循环。 |
| l0TileShape | L0 tile的M/N/K形状。 |
| kAL1/kBL1 | A/B的L1 K轴切分大小。 |
| l1BufNum | L1 Buffer数量。 |
| quantMode | X2 scale量化模式。 |
| isBias | 是否在Block中处理Bias。 |
| enableL0cPingPong | 是否启用L0C ping-pong。 |

返回值：无。

### 普通operator函数

```cpp
template <typename TensorA, typename TensorB, typename TScale, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(
    TensorA gmA,
    TensorB gmB,
    TScale scaleGlobal,
    TensorBias gmBias,
    TensorC gmC,
    BlockShape singleShape);
```

功能：计算一个M/N block。Block将A/B搬入L1/L0，在首次K累加中按需加入Bias，并将L0C结果通过Fixpipe写入C。

| 参数 | 说明 |
|------|------|
| gmA | 当前block的A GM Tensor。 |
| gmB | 当前block的B GM Tensor。 |
| scaleGlobal | Scalar `uint64_t` scale，或当前N分片对应的per-channel scale Tensor。 |
| gmBias | 当前N分片对应的Bias GM Tensor；仅在`Params::isBias`为`true`时读取。 |
| gmC | 当前block的C GM Tensor。 |
| singleShape | 当前block的形状；普通QBMM路径使用其中的有效M/N，K轴循环由`Init()`初始化。 |

返回值：无。

### StreamK operator函数

```cpp
template <typename TensorA, typename TensorB, typename TScale, typename TensorBias, typename TensorC,
          typename TensorWorkspace>
__aicore__ inline void operator()(
    TensorA gmA,
    TensorB gmB,
    TScale scaleGlobal,
    TensorBias gmBias,
    TensorC gmC,
    TensorWorkspace gmWorkspace,
    BlockShape singleShape,
    int64_t kCntIndex,
    bool isSkBlock);
```

功能：处理per-tensor StreamK的DP/SK block。DP block通过Fixpipe输出C；SK block将原始累加结果写入workspace，交由后续AIV epilogue归约。

| 参数 | 说明 |
|------|------|
| gmA/gmB | 当前K分片的A/B GM Tensor。 |
| scaleGlobal | 当前计算使用的per-tensor scale。 |
| gmBias | Bias GM Tensor；是否由该Block读取由`BIAS_IN_MMAD`决定。 |
| gmC | DP block的C GM输出Tensor。 |
| gmWorkspace | SK block的原始累加结果输出Tensor。 |
| singleShape | 当前block的M/N/K分片形状。 |
| kCntIndex | 当前K分片索引。 |
| isSkBlock | 当前block是否为SK block。 |

约束：仅当调度类型为`KernelQbmmPertensorMultiBlockStreamK`时可用。`kCntIndex`表示当前K分片索引，`isSkBlock`表示当前是否为SK block；Mmad Bias仅在需要处理Bias且`kCntIndex == 0`时加入。

返回值：无。

### UpdateParamsForKSlice函数

```cpp
__aicore__ inline void UpdateParamsForKSlice(uint64_t curK);
```

功能：Kernel切换到新的GM K分片时，刷新BlockMmad中依赖K的L1循环状态。A全载模式下同时
重置A的L1缓存复用计数，避免跨per-group A分片复用缓存数据。

| 参数 | 说明 |
|------|------|
| curK | 当前GM K分片的有效K长度。 |

约束：仅当调度类型为`KernelGroupedMmadWithScaleFixpipeQuant`时可用。每次处理K分片前调用；
全部分片处理完成后，调用方应传入完整K以恢复后续block的循环状态。

返回值：无。

## 事件同步

| 事件 | 用途 |
|------|------|
| MTE1_MTE2 (0-3) | A/B数据L1缓冲同步 |
| MTE1_MTE2 (4-5) | Bias L1双缓冲同步 |
| FIX_MTE2 (0-1) | X2 scale L1双缓冲同步 |
| MTE2_FIX (0-1) | scale GM到L1后通知Fixpipe |
| MTE2_MTE1 | GM到L1搬运完成后触发L1到L0 |
| MTE1_M | L1到L0搬运完成后触发Mmad |
| M_MTE1 | Mmad与下一轮L0搬运同步 |

## 调用示例

### 组件组装

```cpp
// 以下以 int8_t A/B 为例，可按 Tensor API 支持组合替换为其他类型。
using AType = int8_t;
using BType = int8_t;
using CType = bfloat16_t;
using BiasType = int32_t;
using X2ScaleType = uint64_t;

using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;

using BTypeTuple = AscendC::Std::tuple<BType, X2ScaleType>;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<0, false>;

using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BTypeTuple, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
```

Grouped Matmul（GMM Cube Kernel）场景只需替换`ScheduleType_`，Block实现完全复用：

```cpp
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<
    0, false, Blaze::Gemm::KernelGroupedMmadFixpipeQuant>;
```

### 组件初始化

```text
BlockMmad blockMmad;
BlockMmad::Params params{};
params.oriK = k;
params.kAL1 = kAL1;
params.kBL1 = kBL1;
params.l1BufNum = l1BufNum;
params.mL0 = baseM;
params.nL0 = baseN;
params.kL0 = baseK;
params.quantMode = QuantMode::PERTENSOR_MODE;
params.isBias = isBias;
params.enableL0cPingPong = dbL0C;

blockMmad.Init(params);
```

### 组件执行

```text
auto gmBlockA = gmA.slice(...);
auto gmBlockB = gmB.slice(...);
auto gmBlockBias = gmBias.slice(...);
auto gmBlockC = gmC.slice(...);

uint64_t scalarScale = ...;
BlockMmad::BlockShape singleShape{curM, curN, k, 0};

blockMmad(gmBlockA, gmBlockB, scalarScale, gmBlockBias, gmBlockC, singleShape);
```

## 数据流

### 存储层次

```text
GM (量化 A/B) + GM (scale/bias)
    ↓
L1 (A/B 数据缓冲 + X2 scale + Bias)
    ↓
L0A/L0B (量化数据) + BT (Bias)
    ↓
L0C (由 L0CType 决定的累加类型)
    ↓
Fixpipe (scale 反量化)
    ↓
GM (C 输出)
```

### L1缓冲布局

```text
非全载：
A0|B0|A1|B1|...|Scale0|Bias0|Scale1|Bias1

A 全载：
B0|Scale0|Bias0|A|...|B1|Scale1|Bias1
```

### 执行流程

```text
初始化 L1/L0 tile 和 scale/bias 缓冲
    ↓
搬运 scalar 或 per-channel scale
    ↓
搬运 Bias 到 L1（可选）
    ↓
根据 kAL1/kBL1 选择 K-L1 主循环
    ↓
K-L0 循环执行量化 Mmad
    ↓
Fixpipe 搬出并完成反量化
```

## 性能优化建议

### L1 K轴配置

- `kAL1 == kBL1`：A/B同步推进，控制逻辑最简单。
- `kAL1 > kBL1`：复用A，适合A搬运压力较大或A全载收益明显的场景。
- `kBL1 > kAL1`：复用B，适合B搬运压力较大或B数据复用较高的场景。

### L1 buffer数量

- `l1BufNum = 2`：支持A/B不同K-L1窗口。
- `l1BufNum = 3`：使用三个L1 buffer，相比四缓冲减少L1占用；K-L1窗口统一为
  `min(kAL1, kBL1)`。
- `l1BufNum = 4`：使用四个L1 buffer，提高数据搬运流水并行度；K-L1窗口统一为
  `min(kAL1, kBL1)`。

### Scale模式选择

- per-tensor scale使用scalar传入，搬运开销最低。
- per-channel scale需要将当前N分片scale搬入L1，适合精度要求更高的场景。

### L0C双缓冲

- `dbL0C > 1`时启用L0C ping-pong，可提升连续block搬出效率。
- `CType = int32_t`时无反量化scale搬出，适合调试或保留累加结果的场景。
