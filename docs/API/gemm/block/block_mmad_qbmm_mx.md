# Block Mmad Mx

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_qbmm_mx.h)

## 功能说明

MX量化矩阵乘Block，基于Tensor API实现，仅在AIC上计算。支持MxFP4/MxFP8，
并在Ascend960上支持HiF4（`hifloat4x2_t`）量化，同时支持ScaleA/ScaleB、L1/L0双缓冲以及GELU/SwiGLU ActivationQuant的
L0C→UB DualDst路径。SwiGLU路径可在一次MMAD中拼接gate/linear两个N半区，
并支持ND与WeightNZ权重。

**继承自**：[Block Mmad基础框架](./block_mmad.md)

### ScaleB独立布局

`LayoutB`参数保留原有矩阵布局写法，也接受`tuple<WeightLayout, ScaleLayout>`。
前者沿用由B转置决定的ND scale布局；后者分别指定B与ScaleB布局。
ScaleNZ使用`nn_layout_ptn`，不随B转置改变。模板形参和调用接口不变。

E8M0 ScaleNZ的逻辑shape为`[batch_B..., ceil(K/64), N, 2]`，storage shape为
`[batch_B..., ceil(N/16), ceil(K/64), 16, 2]`。应在format cast前交换真实轴和数据；
不能以reshape代替换轴，也不能在打包后转置ScaleNZ。

此布局约定独立于矩阵类型；QBMM的接口集成仍遵守WeightNZ的既有类型和转置限制。
shape校验不能恢复历史转置操作，`N == ceil(K/64)`时也无法区分同形状的错误轴含义。

## 模板参数

### 模板参数列表

```cpp
template <
    typename DispatchPolicy,    // 调度策略
    typename AType,             // A 矩阵数据类型（量化类型）
    typename LayoutA,           // A 矩阵布局
    typename BType,             // B 矩阵数据类型（量化类型）
    typename LayoutB,           // B 布局或 tuple<B 布局, ScaleB 布局>
    typename CType,             // C 矩阵计算类型（输出类型）
    typename LayoutC,           // C 矩阵布局
    typename BiasType,          // Bias 数据类型
    typename LayoutBias         // Bias 布局
>
class BlockMmad;
```

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| WEIGHT_NZ | B矩阵是否为NZ格式 |
| TRANS_A | A矩阵是否转置 |
| TRANS_B | B矩阵是否转置 |
| CONCAT_N | 是否使用SwiGLU gate/linear concat-N路径 |
| C0（`c0_element`） | A/B的C0对齐大小（FP4/HiF4: 64，FP8: 32） |
| SCALE_C0 / HIF4_SCALE_C0 | Scale C0对齐大小（MX量化：2，HiF4量化：1） |
| DOUBLE_BUFFER_COUNT | Scale缓冲数量（固定为2，定义于`common_utils.h`） |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| MakeLayoutScaleA | ScaleA Layout构建器（根据TRANS_A选择ScaleADN/ScaleAND） |
| MakeLayoutScaleB | ScaleB Layout构建器（独立布局优先；原调用仍根据TRANS_B选择ND布局） |

## 特殊数据结构

### Params

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};     // A 矩阵 GM 地址
    GM_ADDR bGmAddr{nullptr};     // B 矩阵 GM 地址
    GM_ADDR cGmAddr{nullptr};     // C 矩阵 GM 地址
    GM_ADDR biasGmAddr{nullptr};  // Bias GM 地址
    GM_ADDR scaleAGmAddr{nullptr}; // A 矩阵 Scale GM 地址
    GM_ADDR scaleBGmAddr{nullptr}; // B 矩阵 Scale GM 地址
};
```

### L1Params

```cpp
struct L1Params {
    uint64_t kL1;        // L1 K 轴切分大小
    uint64_t scaleKL1;   // Scale K 轴切分大小
    uint64_t l1BufNum;   // L1 缓冲数量
};
```

### TileL1L0Param

```cpp
struct TileL1L0Param {
    uint64_t curM = 0;        // 当前 M 维大小
    uint64_t curN = 0;        // 当前 N 维大小
    uint64_t gmN = 0;         // concat-N 单个半区的有效列数
    uint64_t curGmKL1 = 0;    // A/B 矩阵当前 GM K 维大小
    uint64_t curPadKL1 = 0;   // pad to 64 align
};
```

## 特殊约束

### 调度策略限制

仅支持以下调度策略：

- `MatmulWithScaleMx<>`（Batch路径非全载模式）
- `MatmulWithScaleMx<A_FULL_LOAD_MODE>`（Batch路径A矩阵全载模式）
- `MatmulWithScaleMx<0, false, KernelMmadWithScaleMxWithoutBatch>`（单Batch标量路径）
- `MatmulWithScaleMx<A_FULL_LOAD_MODE, false, KernelMmadWithScaleMxWithoutBatch>`（单Batch A矩阵全载模式）
- `KernelMmadWithScaleMxActivationQuant`（SwiGLU拼接N布局通过`MatmulWithScaleMx`的`ConcatN=true`模板参数开启）
  （GELU + 动态MX量化）
  （SwiGLU concat-N + 动态MX量化）

`MatmulWithScaleMx`第三个模板参数为`ScheduleType`，默认`KernelMmadWithScaleMx`；单Batch标量路径需显式传`KernelMmadWithScaleMxWithoutBatch`。

不支持`MatmulMultiBlockBasic`或`MatmulMultiBlockWithStreamK`。

### 量化数据类型支持

| 数据类型 | 说明 | C0元素数（`c0_element`） |
|---------|------|---------|
| fp4x2_e2m1_t | MxFP4 E2M1格式 | 64 |
| fp4x2_e1m2_t | MxFP4 E1M2格式 | 64 |
| fp8_e5m2_t | MxFP8 E5M2格式 | 32 |
| fp8_e4m3fn_t | MxFP8 E4M3FN格式 | 32 |
| hifloat4x2_t | HiF4格式（仅Ascend960） | 64 |

说明：C0对齐由`asc::te::c0_element<AType/BType>`推导，用于L1/L0 layout，FP4/HiF4需要更大的对齐。

### Scale因子类型

Scale因子元素类型分别由`MxScaleType<AType>` / `MxScaleType<BType>`决定：MxFP4/MxFP8为`AscendC::fp8_e8m0_t`（E8M0浮点格式），
HiF4为`AscendC::hif4_scale`（4字节），用于量化数据的反量化。

### 计算模式

仅支持AIC模式，不支持AIV计算。

### 输出目标

普通QBMM路径将结果直接输出到GM；ActivationQuant路径使用
`L0C2UB_MODE_DUAL_DST_SPLIT_M`将结果写入UB，供AIV epilogue消费。不使用workspace。

### MXFP对齐处理

- 逻辑K支持非64倍数的尾块；组件在L1/L0内部将当前K tile自动补零到
  `MXFP_DIVISOR_SIZE`（64），补零不改变计算结果。
- `scaleKL1`按原始K元素计数；内部Scale K长度统一由`MxScaleKLen<AType>`换算：
  MxFP4/MxFP8为`ceil(scaleKL1/64) * 2`个E8M0元素，HiF4为`ceil(scaleKL1/64)`个`AscendC::hif4_scale`元素。
- L0C布局固定使用nz_layout_ptn

### SwiGLU concat-N与WeightNZ

SwiGLU的原始N按`C=[gate | linear]`由两个逻辑半区组成，计算
`SiLU(gate) * linear`；要求A不转置且A/B均为MXFP8。原始N必须是64的倍数，
每个半区tile宽度按32对齐。BlockMmad对同一个输出tile分别搬运gate与linear，
并在L1/L0C中打包为：

```text
[gate: gmN][linear: gmN]
```

WeightNZ的两个半区都从完整的NZ/ZN分形边界开始。B、ScaleB和Bias使用相同的
gate/linear打包位置；B/ScaleB/Bias L1缓冲及L0B/L0C均按matmul `baseN`预算。

### Mmad计算模式

使用`MmadTraitMX` trait，支持量化数据的自动反量化：

```text
asc::te::mmad(
    asc::te::mmad_atom<
        asc::te::mmad_traits<
            asc::te::mmad_operation,
            Blaze::Gemm::Tile::MmadTraitMX>>{},
    tensorL0C, tensorAL0, tensorBL0);
```

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockMmad()
```

功能：构造BlockMmad对象，初始化硬件事件标志。

### 析构函数

```cpp
__aicore__ inline ~BlockMmad()
```

功能：析构BlockMmad对象，等待硬件事件完成。

### Init函数

```cpp
__aicore__ inline void Init(
    const TupleShape& problemShape,   // 问题规模 (m, n, k)
    const BlockShape& l0TileShape,    // L0 tile 形状 (baseM, baseN, baseK)
    const L1Params& l1Params,         // L1 参数 (kL1, scaleKL1, l1BufNum)
    bool isBias,                      // 是否启用 bias
    bool dbL0C,                       // 是否启用 L0C 双缓冲
    uint64_t splitKNum = 1)           // K 轴切分核数（默认 1）
```

功能：初始化BlockMmadMX组件。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| problemShape | TupleShape | 问题规模 |
| l0TileShape | BlockShape | L0 tile形状 |
| l1Params | L1Params | L1参数（kL1、scaleKL1、l1BufNum） |
| isBias | bool | 是否包含bias计算 |
| dbL0C | bool | 是否启用L0C双缓冲 |
| splitKNum | uint64_t | K轴切分核数（默认1） |

说明：

- `l1BufNum`支持2、3或4缓冲
- `scaleKL1`应为`kL1`的整数倍（建议2×kL1）
- `kL1`建议按MXFP_DIVISOR_SIZE（64）对齐；逻辑K尾块由组件自动补零处理

### CopyScalesInL1函数

```cpp
template <typename TensorScaleA, typename TensorScaleB>
__aicore__ inline void CopyScalesInL1(
    TensorScaleA const& gmScaleA,    // ScaleA GM Tensor
    TensorScaleB const& gmScaleB,    // ScaleB GM Tensor
    const TileL1L0Param& tileL1L0Param, // Tile 参数
    uint64_t scaleL1BufId,           // Scale L1 缓冲 ID
    uint64_t kL1Offset,              // 当前 K 轴 GM 偏移
    uint64_t scaleGmOffset,          // 当前 Scale GM 偏移
    bool needCopyScale)              // 是否需要重新搬运 Scale
```

功能：搬运ScaleA和ScaleB到L1。
说明：

- Scale仅在`iter0 % (scaleKL1 / kL1) == 0`时搬运（复用）
- A全载模式：ScaleA仅首次搬运，常驻L1

### CopyAInL1函数

```cpp
template <typename TensorA>
__aicore__ inline void CopyAInL1(
    TensorA const& gmA,              // A 矩阵 GM Tensor
    const TileL1L0Param& tileL1L0Param, // Tile 参数
    uint64_t l1BufId,                // L1 缓冲 ID
    uint64_t kL1Offset)              // 当前 K 轴 GM 偏移
```

功能：搬运A矩阵到L1，包含MXFP K轴Padding。
说明：

- 使用`PadMxKAL1::PadZero`进行K轴Padding（对齐到64）
- A全载模式：A仅首次搬运，常驻L1

### Iterate函数

```cpp
__aicore__ inline void Iterate(
    const TileL1L0Param& tileL1L0Param, // Tile 参数
    uint64_t iter0,                  // K 轴迭代索引
    uint64_t scaleKL1Len,            // 当前 Scale L1 窗口长度
    uint64_t scaleKOffset,           // ScaleB L1 窗口偏移
    uint64_t scaleAKOffset,          // ScaleA L1 窗口偏移
    uint64_t biasBtOffset)           // Bias BT 偏移
```

功能：执行K轴内层循环，搬运数据到L0并执行Mmad。
执行流程：

1. K轴内层循环（按baseK切分）
2. 搬运A、ScaleA、B、ScaleB、Bias到L0
3. 执行MX Mmad计算（MmadTraitMX）
4. 事件同步（M_MTE1）

### operator函数

```cpp
template <
    typename TensorA, typename TensorB, typename TensorScaleA,
    typename TensorScaleB, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(
    TensorA const& gmA,              // A 矩阵 GM Tensor
    TensorB const& gmB,              // B 矩阵 GM Tensor
    TensorScaleA const& gmScaleA,    // ScaleA GM Tensor
    TensorScaleB const& gmScaleB,    // ScaleB GM Tensor
    TensorBias const& gmBias,        // Bias GM Tensor
    TensorC const& gmC,              // C 矩阵输出 GM Tensor
    BlockShape const& singleShape,   // Tile 形状
    uint64_t splitKIdx = 0)          // K 轴切分索引（默认 0）
```

功能：执行单个block的量化矩阵乘计算。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| gmA | TensorA | A矩阵输入Tensor（量化数据） |
| gmB | TensorB | B矩阵输入Tensor（量化数据） |
| gmScaleA | TensorScaleA | A矩阵Scale Tensor（MxFP4/MxFP8: AscendC::fp8_e8m0_t；HiF4: AscendC::hif4_scale） |
| gmScaleB | TensorScaleB | B矩阵Scale Tensor（MxFP4/MxFP8: AscendC::fp8_e8m0_t；HiF4: AscendC::hif4_scale） |
| gmBias | TensorBias | Bias输入Tensor |
| gmC | TensorC | C矩阵输出Tensor（float） |
| singleShape | BlockShape | Tile形状 |
| splitKIdx | uint64_t | K轴切分索引（默认0） |

## 事件同步（MX特有）

| 事件 | 用途 |
|------|------|
| MTE1_MTE2 (0-3) | 数据缓冲双缓冲同步（4个标志） |
| MTE1_MTE2 (4-5) | Scale缓冲双缓冲同步（2个标志） |
| M_MTE1 | L0双缓冲同步 |

说明：

- Scale使用独立的缓冲区（SCALE_BUFFER_FLAG_0、SCALE_BUFFER_FLAG_1）
- 数据和Scale分别管理双缓冲

## 调用示例

### 组件组装

```cpp
// 定义量化数据类型
using AType = fp4x2_e2m1_t;  // 或 fp8_e5m2_t
using BType = fp4x2_e2m1_t;  // 或 fp8_e5m2_t
using CType = float;
using BiasType = float;
using ScaleType = MxScaleType<AType>; // MxFP4/MxFP8: AscendC::fp8_e8m0_t；HiF4: AscendC::hif4_scale

// 定义 Layout
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nz_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;

// 定义调度策略
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<A_FULL_LOAD_MODE>;

// 定义 BlockMmadMX
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
```

### 组件初始化

```text
BlockMmad blockMmad;
TupleShape problemShape{m, n, k};
BlockShape l0TileShape{baseM, baseN, baseK, 0};
BlockMmad::L1Params l1Params{kL1, scaleKL1, l1BufNum};
bool isBias = true;
bool dbL0C = true;
blockMmad.Init(problemShape, l0TileShape, l1Params, isBias, dbL0C);
```

### 组件执行

```text
// 准备 GM Tensor（量化数据）
auto gmA = asc::te::make_tensor(...);      // 量化数据
auto gmB = asc::te::make_tensor(...);      // 量化数据
auto gmScaleA = asc::te::make_tensor(...); // ScaleType
auto gmScaleB = asc::te::make_tensor(...); // ScaleType
auto gmBias = asc::te::make_tensor(...);
auto gmC = asc::te::make_tensor(...);      // float 输出

// Slice 到当前 tile
auto gmBlockA = gmA.slice(...);
auto gmBlockB = gmB.slice(...);
auto gmBlockScaleA = gmScaleA.slice(...);
auto gmBlockScaleB = gmScaleB.slice(...);
auto gmBlockBias = gmBias.slice(...);
auto gmBlockC = gmC.slice(...);

// 执行量化矩阵乘
BlockShape singleShape{shapeM, shapeN, shapeK, 0};
blockMmad(gmBlockA, gmBlockB, gmBlockScaleA, gmBlockScaleB, gmBlockBias, gmBlockC, singleShape);
```

## 数据流

### 存储层次（MX特有）

```text
GM (量化A/B) + GM (ScaleA/ScaleB)
    ↓
L1 (量化数据缓冲 + Scale 缓冲)
    ↓
L0A/L0B (量化数据) + L0A/L0B (Scale)
    ↓
L0C (float 结果)
    ├── 普通 QBMM → GM
    └── ActivationQuant → UB → AIV 激活与动态 MX 量化 → GM
```

### L1缓冲布局（2 buffer）

```text
非全载：A0|B0|ScaleA0|ScaleB0|Bias0|...|A1|B1|ScaleA1|ScaleB1|Bias1|
A全载：B0|ScaleB0|Bias0|A|ScaleA|...|B1|ScaleB1|Bias1|
```

### 执行流程

```text
K 轴外层循环：按 kL1 切分
    ↓
搬运 ScaleA/ScaleB 到 L1（复用策略）
    ↓
搬运 A/B/Bias 到 L1（MXFP Padding）
    ↓
K 轴内层循环：按 baseK 切分（Iterate）
    ↓
搬运 A/B/ScaleA/ScaleB 到 L0
    ↓
Mmad 计算（MX 模式：自动反量化）
    ↓
结果搬出：L0C → GM
```

## 性能优化建议（MX特有）

### Scale KL1配置

- `scaleKL1`建议为`kL1`的2-4倍
- Scale复用：减少Scale搬运次数，提升性能

### L1缓冲数量

- `l1BufNum = 4`：最大化流水线并行度（推荐）
- `l1BufNum = 3`：在L1容量不足以放下4缓冲时保留三缓冲流水
- `l1BufNum = 2`：减少L1占用（小矩阵场景）

### K轴Padding

- K轴自动Padding到MXFP_DIVISOR_SIZE（64）
- Padding数据为0，不影响计算结果

### 全载模式选择

- **非全载模式**：每次迭代重新加载A/B块
- **A全载模式**：A矩阵常驻L1，ScaleA常驻L1，适用于大K、小M场景

### Scale复用策略

- Scale在`iter0 % (scaleKL1 / kL1) == 0`时搬运
- 每`scaleKL1 / kL1`次迭代复用同一Scale数据

### 适用场景

- **量化推理**：MxFP4/MxFP8/HiF4量化矩阵乘
- **Batch Matmul**：多Batch维度支持（在Kernel层处理）
- **Scale因子处理**：per-token和per-group scale
- **融合激活量化**：GELU，或MXFP8 SwiGLU的ND/WeightNZ concat-N路径
- **高性能场景**：L1缓冲优化、Scale复用、全载模式
