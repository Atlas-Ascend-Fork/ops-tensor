# Kernel Qbmm Cube

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_cube.h)

## 功能说明

该Kernel面向支持Batch广播的量化矩阵乘场景，仅在AIC上执行。Kernel由
`BlockMmadA8W8FixpipeQuant`与`BlockSchedulerQuantBatchMatmulV3`组装，完成量化A/B矩阵乘、
Batch广播和Bias处理，并通过Fixpipe搬出结果、按需执行scale反量化。
`BlockMmadA8W8FixpipeQuant`沿用A8W8路径命名，实际输入类型由`AType/BType`决定。

**继承自**：[Kernel Matmul基础框架](./kernel.md)

## 特殊约束

### 量化格式支持

Kernel通过`static_assert`校验下表中的模板类型组合。具体算子支持的输入输出组合由调用方进一步限定。

| AType | BType | CType | BiasType | L0C累加类型 |
|-------|-------|-------|----------|---------------|
| `int8_t` | `int8_t` | `half` / `bfloat16_t` / `int8_t` / `int32_t` | `int32_t` | `int32_t` |
| `hifloat8_t` | `hifloat8_t` | `half` / `bfloat16_t` / `float` / `hifloat8_t` | `float` | `float` |
| `fp8_e4m3fn_t` / `fp8_e5m2_t` | `fp8_e4m3fn_t` / `fp8_e5m2_t` | `half` / `bfloat16_t` / `float` / `hifloat8_t` | `float` | `float` |

FP8 A/B支持E4M3FN、E5M2的同型或混合组合。Bias为可选输入，但`BiasType`是BlockMmad的模板参数；即使运行时不启用Bias，也需要使用表中与输入类型匹配的`BiasType`实例化模板。

### 数据排布格式支持

| Layout | Kernel编译期约束 |
|--------|-------------------|
| `LayoutA` | 支持`nd_ext_layout_ptn`和`dn_ext_layout_ptn` |
| `LayoutB` | 支持`nd_ext_layout_ptn`、`dn_ext_layout_ptn`、`nz_layout_ptn`和`zn_layout_ptn` |
| `LayoutC` | 仅支持`nd_ext_layout_ptn` |

`LayoutA`的ND/DN分别用于表达A矩阵不转置/转置的数据排布。以上不支持的dtype或layout
组合会在Kernel模板实例化时通过`static_assert`给出明确的编译错误。

### Scale因子要求

Scale模式由`x1QuantMode`和`x2QuantMode`决定，取值来自`QuantMode`：

Kernel保留原有的`ScaleGmType`编译期类型校验，支持`uint64_t`、`int64_t`、`bfloat16_t`和`float`。该校验只覆盖所有模式允许类型的并集；调用方仍须根据下表中的量化模式传入匹配的Scale数据类型和数据布局。

| 枚举值 | 取值 | 说明 |
|--------|------|------|
| `DEFAULT` | `0x0` | 不启用对应scale |
| `PERTENSOR_MODE` | `0x1` | per-tensor scalar scale |
| `PERCHANNEL_MODE` | `0x2` | per-channel scale |
| `PERTOKEN_MODE` | `0x4` | per-token scale |
| `MX_PERGROUP_MODE` | `0x8` | MX per-group scale |
| `PERBLOCK_MODE` | `0x10` | per-block scale |
| `PERGROUP_MODE` | `0x20` | per-group scale |

`x1QuantMode`描述A矩阵的scale模式，`x2QuantMode`描述B矩阵的scale模式。当前Kernel支持以下组合：

| A矩阵模式 (`x1QuantMode`) | B矩阵模式 (`x2QuantMode`) | 适用场景与Scale处理 |
|----------------------------|----------------------------|-----------------------|
| `DEFAULT` | `DEFAULT` | A、B均不提供反量化scale。用于`CType = int32_t`的场景，Block将L0C累加结果直接写入GM。 |
| `DEFAULT` | `PERCHANNEL_MODE` | A不提供scale，B的每个N通道分别使用一个scale。`scaleBGmAddr`指向按`uint64_t`位模式编码的per-channel scale数组；Kernel根据当前block负责的N范围截取对应scale Tensor并传给Block，Block将scale搬入L1，Fixpipe搬出结果时按通道完成反量化。`int64_t`使用相同的64-bit位模式。 |
| `DEFAULT` | `PERTENSOR_MODE` | A不提供scale，整个B矩阵共用一个scalar scale。Kernel从`scaleBGmAddr`读取该值，将其转换并封装为Fixpipe使用的`uint64_t scaleScalar_`，再传给Block。支持的scale存储类型为`uint64_t/int64_t`、`bfloat16_t`或`float`。Block在Fixpipe搬出结果时使用该scalar scale完成反量化。 |
| `PERTENSOR_MODE` | `PERTENSOR_MODE` | A、B各自提供一个per-tensor scalar scale，二者的存储类型均为`float`。Kernel分别从`scaleAGmAddr`和`scaleBGmAddr`读取scale，计算两者乘积，将乘积转换并封装为Fixpipe使用的`uint64_t scaleScalar_`，再传给Block。Block在Fixpipe搬出结果时使用该乘积scale完成反量化。 |

其他组合当前模板未提供对应scale数据流。

当输出`CType = int32_t`时，无论传入Block的是scalar scale还是per-channel scale，Block都不会使用scale，也不会执行Fixpipe反量化，而是将L0C中的`int32_t`累加结果直接写入GM。

### 计算模式

仅支持AIC模式，不支持AIV计算（AIV核在`Init`中直接返回）。

### BlockMmad限制

仅支持调度策略为`MatmulWithScaleFixpipeQuant`的`BlockMmad`，即`BlockMmad::DispatchPolicy::ScheduleType`必须为`KernelMmadWithScaleFixpipeQuant`。

### BlockScheduler限制

使用`BlockSchedulerQuantBatchMatmulV3`调度器，支持block切分、尾块切分和多Batch维度遍历。

### Batch维度限制

支持4维Batch（`batchA1/A2/A3/A4`、`batchB1/B2/B3/B4`、`batchC1/C2/C3/C4`）。多Batch路径按C的Batch空间遍历，并根据A/B到C的广播倍数计算GM地址偏移。

### Atomic Add模式

启用`IS_ATOMIC_ADD`时，Kernel调用`SetAtomicAdd<float>()`，计算结束时恢复atomic none。HiF8输出使用`IS_ATOMIC_ADD = false`。

## 模板参数

### 模板定义

```cpp
template <
    class ProblemShape,      // 问题形状类型
    class BlockMmad,         // Fixpipe Quant BlockMmad
    class BlockEpilogue,     // 后处理组件（通常为空）
    class BlockScheduler>    // BlockSchedulerQuantBatchMatmulV3 调度器
```

### 模板参数说明

| 参数 | 说明 |
|------|------|
| ProblemShape | 问题形状类型，包含m、n、k、b |
| BlockMmad | Fixpipe Quant BlockMmad，基于`MatmulWithScaleFixpipeQuant` |
| BlockEpilogue | 后处理组件，当前路径通常使用`BlockEpilogueEmpty` |
| BlockScheduler | QBMM V3调度器 |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| BlockMmadParams | BlockMmad参数类型，包含GM地址 |
| AType/BType/CType/BiasType | 继承自BlockMmad的数据类型 |
| X2ScaleType | Kernel内部使用的scalar scale类型，固定为`uint64_t` |
| ScaleGmType | BlockMmad中`BTypeTuple`的第1个类型；支持`uint64_t`、`int64_t`、`bfloat16_t`和`float` |
| WEIGHT_NZ | B矩阵是否为NZ格式（继承自BlockMmad） |
| TRANS_A | A矩阵是否转置（继承自BlockMmad） |
| TRANS_B | B矩阵是否转置（继承自BlockMmad） |
| IS_ATOMIC_ADD | 是否启用Atomic Add模式（继承自BlockMmad::DispatchPolicy） |
| C0_SIZE | A/B C0对齐大小 |
| MakeLayoutA/MakeLayoutB/MakeLayoutC | A/B/C GM Tensor Layout构建器 |

## 特殊数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;      // 问题 shape (m, n, k, batch)
    BlockMmadParams mmadParams;     // BlockMmad 参数（包含 GM 地址）
    BlockSchedulerParams schParams; // scheduler 参数
    QBMMTiling qbmmParams;          // QBMM Cube 参数
};
```

### QBMMTiling

```cpp
struct QBMMTiling {
    uint32_t batchA1, batchA2, batchA3, batchA4; // A 矩阵 Batch 维度
    uint32_t batchB1, batchB2, batchB3, batchB4; // B 矩阵 Batch 维度
    uint32_t batchC1, batchC2, batchC3, batchC4; // C 矩阵 Batch 维度
    uint32_t biasThreeDim;                       // Bias 是否按 Batch 展开
    uint32_t x1QuantMode;                        // x1 scale 量化模式
    uint32_t x2QuantMode;                        // x2 scale 量化模式
    uint32_t kAL1;                               // A 的 L1 K 轴切分
    uint32_t kBL1;                               // B 的 L1 K 轴切分
    uint32_t nBufferNum;                         // A/B L1 缓冲数量
    uint32_t baseM, baseN, baseK;                // L0 tile 形状
    uint32_t isBias;                             // 是否启用 bias
    uint32_t dbL0C;                              // L0C 双缓冲标志
    uint32_t bMustHitL2 = 1U;                    // B 是否必须保留在 L2 Cache
};
```

`bMustHitL2`为1时，B矩阵的`L2CacheHint`设置为`NORMAL`；为0时，Kernel根据当前tile动态设置为`NORMAL`或`DISABLE`。仅当当前M tile覆盖完整M，且B已转置或当前N tile按128 Bytes对齐时，设置为`DISABLE`。

### BlockMmadParams

```cpp
struct Params {
    GM_ADDR aGmAddr;      // A 矩阵 GM 地址
    GM_ADDR bGmAddr;      // B 矩阵 GM 地址
    GM_ADDR cGmAddr;      // C 矩阵 GM 地址
    GM_ADDR biasGmAddr;   // Bias GM 地址（可选）
    GM_ADDR scaleAGmAddr; // x1 scale GM 地址
    GM_ADDR scaleBGmAddr; // x2 scale GM 地址
    uint64_t oriK;
    uint64_t kAL1;
    uint64_t kBL1;
    uint64_t l1BufNum;
    uint32_t mL0;
    uint32_t nL0;
    uint32_t kL0;
    QuantMode quantMode;
    bool isBias;
    bool enableL0cPingPong;
};
```

## 对外接口

### 构造函数

```cpp
__aicore__ inline GemmUniversal();
```

功能：构造QBMM Cube Kernel对象。

### 析构函数

```cpp
__aicore__ inline ~GemmUniversal();
```

功能：析构QBMM Cube Kernel对象。

### operator函数

```cpp
__aicore__ inline void operator()(const Params& params);
```

功能：执行完整的QBMM Cube Kernel计算。该方法是Kernel唯一对外开放的执行接口，内部完成组件初始化、Batch广播、Block调度、Tensor切片及BlockMmad调用。

参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| params | `const Params&` | Kernel参数，包含问题规模、BlockMmad参数、BlockScheduler参数和QBMM tiling参数。 |

返回值：无。

约束：

- `qbmmParams.isBias`为非零值时启用Bias，`mmadParams.biasGmAddr`必须指向有效的Bias数据。

## 执行流程

Kernel对外通过`operator()`执行完整QBMM Cube计算，内部流程概括如下：

1. 解析`Params`，设置A/B/C/Bias/Scale的GM地址和scale模式。
2. 按`baseM/baseN/baseK/kAL1/kBL1/nBufferNum/x2QuantMode/isBias/dbL0C`初始化BlockMmad。
3. 由`BlockSchedulerQuantBatchMatmulV3`负责block坐标、尾块和Batch遍历。
4. 单Batch场景直接遍历block；多Batch场景按C的4维Batch空间遍历，并根据广播关系更新A/B/C地址偏移。
5. per-channel scale场景向BlockMmad传入当前N分片scale Tensor；per-tensor scale场景传入折算后的scalar scale。
6. Atomic Add模式下，Kernel在计算前后分别配置和恢复atomic状态。

## 调用示例

### 组件组装

```cpp
// 以下以 int8_t A/B 为例；替换为 hifloat8_t 或 fp8 类型时，CType/BiasType 也必须使用支持表中的组合。
using AType = int8_t;
using BType = int8_t;
using CType = bfloat16_t;
using BiasType = int32_t;
using X2ScaleType = uint64_t;

using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

using BTypeTuple = AscendC::Std::tuple<BType, X2ScaleType>;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<0, false>;

using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BTypeTuple, LayoutB, CType, LayoutC, BiasType, LayoutBias>;

using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, 0, LayoutA, LayoutB, AType>;

using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;

using QBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

### 参数准备

```cpp
using Params = typename QBMMKernel::Params;
Params params;

params.problemShape = {m, n, k, batch};
params.mmadParams.aGmAddr = aGM;
params.mmadParams.bGmAddr = bGM;
params.mmadParams.cGmAddr = cGM;
params.mmadParams.biasGmAddr = biasGM;
params.mmadParams.scaleAGmAddr = pertokenScaleGM;
params.mmadParams.scaleBGmAddr = scaleGM;

params.schParams = {
    baseM, baseN,
    mTailTile, nTailTile,
    mBaseTailSplitCnt, nBaseTailSplitCnt,
    mTailMain, nTailMain
};

params.qbmmParams = {
    batchA1, batchA2, batchA3, batchA4,
    batchB1, batchB2, batchB3, batchB4,
    batchC1, batchC2, batchC3, batchC4,
    biasThreeDim,
    x1QuantMode, x2QuantMode,
    kAL1, kBL1, nBufferNum,
    baseM, baseN, baseK,
    isBias, dbL0C, bMustHitL2
};
```

### Kernel执行

```text
QBMMKernel kernel;
kernel(params);
```

## 数据流

### 单Batch流程

```text
Params
    ↓
解析 GM 地址和 scale
    ↓
BlockScheduler 获取 block
    ↓
Slice A/B/C/Bias/Scale
    ↓
BlockMmadA8W8FixpipeQuant
    ↓
GM 输出
```

### 多Batch流程

```text
4 维 Batch C 空间遍历
    ↓
按广播倍数计算 A/B Batch 偏移
    ↓
更新 A/B/C GM 地址偏移
    ↓
进入单 Batch block 处理流程
```

### Scale处理流程

Scale的处理分为Kernel准备和Block搬出两个阶段。Kernel根据`x1QuantMode/x2QuantMode`确定scale的来源和形态，并将scalar scale或当前N分片的per-channel scale Tensor传给Block。Mmad计算始终先在L0C中完成累加；仅当输出类型不是`int32_t`时，Block才在结果搬出阶段使用scale进行Fixpipe反量化。

- `CType = int32_t`：Mmad完成后，Block将L0C中的`int32_t`累加结果直接写入GM。该路径不使用传入Block的scale，不执行Fixpipe反量化，也不把累加结果转换为浮点类型。
- 对支持表中的非`int32_t`输出类型，且B使用per-channel scale：Kernel根据当前block的N方向起始位置和长度，从`scaleBGmAddr`中取得对应通道的scale Tensor。Block将该Tensor从GM搬入L1，Fixpipe搬出L0C结果时对每个N通道应用各自的scale，并转换为`CType`后写入GM。
- 对支持表中的非`int32_t`输出类型，且仅B使用per-tensor scale：Kernel从`scaleBGmAddr`读取整个B矩阵共用的scalar scale，将其转换并封装为`uint64_t scaleScalar_`后传给Block。Fixpipe搬出L0C结果时对所有元素使用同一个scale，并转换为`CType`后写入GM。
- 对支持表中的非`int32_t`输出类型，且A、B均使用per-tensor scale：Kernel从`scaleAGmAddr`和`scaleBGmAddr`分别读取A、B的`float` scalar scale，先计算二者的乘积，再将乘积转换并封装为`uint64_t scaleScalar_`后传给Block。Fixpipe使用该乘积scale完成反量化和输出类型转换，然后将结果写入GM。

## 性能优化建议

### Block与L1配置

- `baseM/baseN/baseK`应与BlockMmad的L0/L1切分匹配。
- `kAL1/kBL1`可根据A/B复用关系配置；详见[Block Mmad A8W8 Fixpipe Quant](../block/block_mmad_a8w8_fixpipe_quant.md)。
- `nBufferNum = 4`侧重提高搬运流水并行度，`nBufferNum = 3`相比四缓冲减少L1占用，
  `nBufferNum = 2`支持A/B使用不同的K-L1窗口。

### Batch广播

- 多Batch场景下，A/B/C的4维Batch参数需满足广播关系。
- `biasThreeDim = 1`时，Bias随C Batch偏移；否则所有Batch复用同一Bias。

### 尾块切分

- 尾轮由scheduler更新尾块切分，用于提升尾块场景下的核利用率。
- `mTailTile/nTailTile`应与scheduler参数保持一致。
