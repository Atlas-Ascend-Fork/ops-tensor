# Block Mmad Basic

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_basic.h)

## 功能说明

基础矩阵乘Block，基于Tensor API实现，仅支持AIC计算。支持L1/L0C可配置缓冲、**自适应L0C双缓冲乒乓**、Bias加法，适用于Basic Kernel场景。

**继承自**：BlockMmad基础模板（特化实现）

## 特殊约束

### 调度策略限制

仅支持以下调度策略：

- `MatmulMultiBlockBasic<>`（非全载模式）
- `MatmulMultiBlockBasic<B_FULL_LOAD_MODE>`（B矩阵全载）
- `MatmulMultiBlockBasic<A_FULL_LOAD_MODE>`（A矩阵全载）
- `MatmulMultiBlockBasic<FULL_LOAD_MODE_, FUSED_OP_TYPE_, KernelSchedule_, NON_CONTIGUOUS_TYPE_SLICE>`（A矩阵ND slice非连续场景）

不支持`MatmulMultiBlockWithStreamK`等其他调度策略。

### 计算模式

仅支持AIC模式，不支持AIV计算。

### 输出目标

结果直接输出到GM，不支持workspace。

### 输出模式（MatmulOutputMode）

通过模板参数`OutputMode_`控制L0C → GM搬出行为：

- `MatmulOutputMode::OVERWRITE`（默认）：覆盖写GM，普通矩阵乘输出。
- `MatmulOutputMode::INPLACE_ADD`：原地累加输出。L0C → GM搬出时使能fixpipe atomic add
  （`AscendC::SetAtomicAdd<float>()`），结果累加到GM上已存在的值（GM = 原值 + A@B），
  适用于GemmV3等`out = C + A@B`的C原地累加场景。约束：
  - 输出`CType`仅支持FP32（编译期`static_assert`）；
  - 需保证输出GM初始值即C（或与C共用内存），否则累加结果语义不成立；
  - atomic add读改写会增加输出搬出开销，仅在确实需要原地累加时使用。

### Layout Trait

使用`IsTrans`和`IsWeightNz` traits判断Layout：

- `IsTrans<LayoutA>::value`：判断A矩阵是否转置
- `IsTrans<LayoutB>::value`：判断B矩阵是否转置
- `IsWeightNz<LayoutB>::value`：判断B矩阵是否为NZ格式

### L1缓冲布局

```text
L1 空间布局（2 buffer）：
AL1Ping|BL1Ping|BiasPing|AL1Pong|BL1Pong|BiasPong

L1 空间布局（4 buffer）：
AL1Buf0|BL1Buf0|BiasBuf0|AL1Buf1|BL1Buf1|BiasBuf1|AL1Buf2|BL1Buf2|BiasBuf2|AL1Buf3|BL1Buf3|BiasBuf3
```

### MM Layout Transform

构造函数和析构函数中设置MM Layout Transform：

```text
// 构造函数（ASCEND_IS_NOT_AIV）
SetMMLayoutTransform(true);  // 适配 Fixpipe 输出

// 析构函数（ASCEND_IS_NOT_AIV）
SetMMLayoutTransform(false); // 关闭
```

## 模板参数

| 参数 | 类型 | 说明 |
|------|------|------|
| FULL_LOAD_MODE_ | uint64_t | 全载模式：0 = 非全载，1 = A全载，2 = B全载 |
| FUSED_OP_TYPE_ | uint64_t | 融合操作类型 |
| KernelSchedule_ | class | Kernel调度类型 |
| NON_CONTIGUOUS_TYPE_ | uint64_t | 非连续类型：0 = 连续路径，`NoContiguousType::NON_CONTIGUOUS_TYPE_SLICE`= A矩阵ND slice非连续路径 |
| OutputMode_ | MatmulOutputMode | 输出模式：`MatmulOutputMode::OVERWRITE`= 覆盖写（默认），`MatmulOutputMode::INPLACE_ADD`= 原地累加输出 |
| AType_ | class | A矩阵数据类型 |
| LayoutA_ | class | A矩阵布局类型 |
| BType_ | class | B矩阵数据类型 |
| LayoutB_ | class | B矩阵布局类型 |
| CType_ | class | C矩阵输出类型 |
| LayoutC_ | class | C矩阵布局类型 |
| BiasType_ | class | Bias数据类型 |
| LayoutBias_ | class | Bias布局类型 |

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| TRANS_A | A矩阵是否转置（通过IsTrans trait判断） |
| TRANS_B | B矩阵是否转置（通过IsTrans trait判断） |
| WEIGHT_NZ_FORMAT | B矩阵是否为NZ格式（通过IsWeightNz trait判断） |
| NON_CONTIGUOUS_TYPE | 非连续类型，来自`DispatchPolicy` |

## Params参数结构

### 结构定义

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};         // A 矩阵 GM 地址
    GM_ADDR bGmAddr{nullptr};         // B 矩阵 GM 地址
    GM_ADDR cGmAddr{nullptr};         // C 矩阵 GM 地址
    GM_ADDR biasGmAddr{nullptr};      // Bias GM 地址
    GM_ADDR groupListGmAddr{nullptr}; // GroupList 地址（预留扩展）
    GM_ADDR workspaceGmAddr{nullptr}; // Workspace 地址（预留扩展）
    uint64_t mL1{0};                  // L1 M 维度尺寸
    uint64_t nL1{0};                  // L1 N 维度尺寸
    uint64_t kL1{0};                  // L1 K 维度尺寸
    uint32_t mL0{0};                  // L0 M 维度尺寸
    uint32_t nL0{0};                  // L0 N 维度尺寸
    uint32_t kL0{0};                  // L0 K 维度尺寸
    uint32_t l1Stages{1};             // L1 缓冲数量
    uint16_t l0cStages{1};            // L0C 缓冲数量
    GM_ADDR scaleGmAddr{nullptr};     // Scale GM 地址
    uint64_t rowStride{0};            // 行步长
};
```

### 参数详解

#### GM地址参数

| 参数 | 类型 | 说明 |
|------|------|------|
| aGmAddr | GM_ADDR | A矩阵GM地址 |
| bGmAddr | GM_ADDR | B矩阵GM地址 |
| cGmAddr | GM_ADDR | C矩阵GM地址 |
| biasGmAddr | GM_ADDR | Bias GM地址（nullptr表示无bias） |

#### L1/L0形状参数

| 参数 | 类型 | 说明 | 建议值 |
|------|------|------|--------|
| ml1 | uint64_t | L1 M维度尺寸 | 128 ~ 256 |
| nl1 | uint64_t | L1 N维度尺寸 | 128 ~ 256 |
| kl1 | uint64_t | L1 K维度尺寸 | 64 ~ 128 |
| ml0 | uint32_t | L0 M维度尺寸 | 64 ~ 128 |
| nl0 | uint32_t | L0 N维度尺寸 | 64 ~ 128 |
| kl0 | uint32_t | L0 K维度尺寸 | 32 ~ 64 |

#### 缓冲配置参数

| 参数 | 类型 | 说明 | 建议值 |
|------|------|------|--------|
| l1Stages | uint32_t | L1缓冲数量 | 1、2或4（默认1） |
| l0cStages | uint16_t | L0C缓冲数量 | 1或2（默认1） |

## 公共成员方法（Public API）

### 构造函数

```cpp
__aicore__ inline BlockMmad()
```

功能：构造BlockMmad对象，初始化硬件事件标志和MM Layout Transform。
执行流程：

1. ASCEND_IS_NOT_AIV时设置4个MTE1_MTE2标志、2个FIX_M标志、2个M_MTE1标志
2. ASCEND_IS_NOT_AIV时调用`SetMMLayoutTransform(true)`（适配Fixpipe）

### 析构函数

```cpp
__aicore__ inline ~BlockMmad()
```

功能：析构BlockMmad对象，等待硬件事件完成并关闭MM Layout Transform。
执行流程：

1. ASCEND_IS_NOT_AIV时等待4个MTE1_MTE2标志、2个FIX_M标志、2个M_MTE1标志
2. ASCEND_IS_NOT_AIV时调用`SetMMLayoutTransform(false)`（关闭）

### Init函数

```cpp
__aicore__ inline void Init(
    const Params& params)        // BlockMmad 参数
```

功能：初始化BlockMmad组件。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| params | Params | BlockMmad参数 |

执行流程：

1. 设置L1/L0形状：mL1_, nL1_, kL1_, baseM_, baseN_, baseK_
2. 判断Bias：`isBias_ = params.biasGmAddr != nullptr`
3. 设置缓冲策略：l1Stages_, enableL0cPingPong_
4. 计算缓冲偏移：aL1Buffer_[i], bL1Buffer_[i], biasL1Buffer_[i]

### operator函数

```cpp
template <typename TensorA, typename TensorB, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(
    TensorA& gmA,                // A 矩阵 GM Tensor
    TensorB& gmB,                // B 矩阵 GM Tensor
    TensorBias& gmBias,          // Bias GM Tensor
    TensorC& gmC,                // C 矩阵 GM Tensor
    TupleShape& blockShape,      // Block 形状
    __gm__ uint64_t* gmScalePtr = nullptr,  // Scale GM 指针（可选）
    uint64_t splitKIdx = 0)                 // split-K 段索引（可选）
```

功能：执行单个block的矩阵乘计算。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| gmA | TensorA | A矩阵输入Tensor（已Slice到当前block） |
| gmB | TensorB | B矩阵输入Tensor（已Slice到当前block） |
| gmBias | TensorBias | Bias输入Tensor（已Slice） |
| gmC | TensorC | C矩阵输出Tensor（已Slice到当前block） |
| blockShape | TupleShape | Block形状`(m, n, k, batch)` |
| gmScalePtr | `__gm__ uint64_t*` | Scale GM指针（可选，默认nullptr） |
| splitKIdx | uint64_t | split-K段索引：0为首段（清零L0C、累加Bias），splitKNum-1为末段（触发fixpipe搬出）；单段时传默认值0 |

执行流程（l0cdb使能时，段内结构）：

1. **K轴外层循环**：按kL1切分
2. **搬运A/B/Bias到L1**：根据l1Stages决定缓冲数量；slice非连续A使用原有
   `CopySliceGM2L1`；仅当策略显式指定`NON_CONTIGUOUS_TYPE_BATCHED_B`时，batch Layout B构造与二维BL1
   共用地址的batch视图，并调用一次标准batched `CopyGM2L1`沿N拼接；默认策略和普通二维B保持原连续搬运
3. **M/N段双循环**：L1 tile按baseM×baseN切分为mL0Iter×nL0Iter段，段间L0C半区乒乓
4. **K轴内层循环**：每段按baseK切分
5. **搬运A/B到L0**：双缓冲模式；Bias按段N偏移切片加载
6. **Mmad计算**：每段独立半区累积，Bias仅首拍累加；split-K场景首段清零L0C、末段统一搬出
7. **结果搬出**：每段L0C → GM（通过Fixpipe），末段完成后更新乒乓相位

## 事件同步

| 事件 | 用途 |
|------|------|
| MTE1_MTE2 (0-3) | L1缓冲同步（4个标志） |
| FIX_M (0-1) | L0C双缓冲同步（2个标志） |
| M_MTE1 (6-7) | L0双缓冲同步（2个标志） |
| MTE2_MTE1 | GM→L1完成同步 |
| MTE1_M | L1→L0完成同步 |

## 调用示例

### 组件组装

```cpp
using AType = half;
using BType = half;
using CType = float;
using BiasType = float;
using LayoutA = asc::te::nz_layout_ptn;
using LayoutB = asc::te::nz_layout_ptn;
using LayoutC = asc::te::nd_layout_ptn;
using LayoutBias = LayoutC;

using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0>;  // 非全载
// A 矩阵 ND slice 非连续场景可使用：
// using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<
//     0, 0, Blaze::Gemm::KernelMmadMultiBlockBasic,
//     static_cast<uint64_t>(Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_SLICE)>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
```

### 参数准备

```cpp
BlockMmad::Params params = {
    .aGmAddr = aGM,
    .bGmAddr = bGM,
    .cGmAddr = cGM,
    .biasGmAddr = biasGM,  // nullptr 表示无 bias
    .mL1 = 256,
    .nL1 = 256,
    .kL1 = 128,
    .mL0 = 128,
    .nL0 = 128,
    .kL0 = 64,
    .l1Stages = 2,           // L1 双缓冲
    .l0cStages = 1,          // L0C 单缓冲
    .scaleGmAddr = nullptr,  // Scale GM 地址（可选）
    .rowStride = 0           // 行步长（可选）
};
```

### 组件实例化

```cpp
BlockMmad blockMmad;
```

### 组件初始化

```cpp
blockMmad.Init(params);
```

### 组件执行

```cpp
// 准备 GM Tensor（已在 kernel 层创建）
auto gmA = asc::te::make_tensor(...);
auto gmB = asc::te::make_tensor(...);
auto gmC = asc::te::make_tensor(...);
auto gmBias = asc::te::make_tensor(...);

// Slice 到当前 block
auto gmBlockA = gmA.slice(AscendC::MakeCoord(coordM, 0), AscendC::MakeShape(shapeM, shapeK));
auto gmBlockB = gmB.slice(AscendC::MakeCoord(0, coordN), AscendC::MakeShape(shapeK, shapeN));
auto gmBlockC = gmC.slice(AscendC::MakeCoord(coordM, coordN), AscendC::MakeShape(shapeM, shapeN));
auto gmBlockBias = gmBias.slice(AscendC::MakeCoord(0, coordN), AscendC::MakeShape(1, shapeN));

// 执行矩阵乘
TupleShape blockShape{shapeM, shapeN, shapeK, batch};
blockMmad(gmBlockA, gmBlockB, gmBlockBias, gmBlockC, blockShape);
```

## 数据流

### 存储层次

```text
GM (A/B/Bias) → L1 (多缓冲) → L0A/L0B (双缓冲) → L0C (单缓冲或双缓冲) → GM (C)
```

### 执行流程

```text
K 轴外层循环：按 kL1 切分
    ↓
搬运 A、B、Bias 到 L1（多缓冲）
    ↓
M/N 段双循环：L1 tile 按 baseM×baseN 切分，段间 L0C 半区乒乓
    ↓
K 轴内层循环：每段按 baseK 切分
    ↓
搬运 A、B 到 L0（双缓冲）；Bias 按段 N 偏移切片
    ↓
Mmad 计算：每段独立半区累积，Bias 仅首拍累加；split-K 首段清零 L0C
    ↓
结果搬出：每段 L0C → GM（Fixpipe），末段更新乒乓相位
```

## 性能优化建议

### L1缓冲配置

- **单缓冲（l1Stages = 1）**：小矩阵场景，减少缓冲开销
- **双缓冲（l1Stages = 2）**：中等矩阵场景，平衡并行度和开销
- **四缓冲（l1Stages = 4）**：大矩阵场景，最大化流水线并行度

### L0C双缓冲

- **单缓冲（l0cStages = 1）**：小矩阵场景，默认配置
- **双缓冲（l0cStages = 2）**：大矩阵场景，隐藏搬出延迟

### L1/L0形状配置

- **mL1/baseM成倍数关系**：减少尾块开销
- **nL1/baseN成倍数关系**：减少尾块开销
- **kL1/baseK成倍数关系**：减少尾块开销

### NZ格式优化

- **权重矩阵（B）**：优先使用NZ格式，提升L1/L0搬运效率
- **激活矩阵（A）**：使用ND格式即可

### 适用场景

- Basic Kernel的BlockMmad实现
- 不需要workspace中间结果
- 不需要AIC-AIV跨核同步
