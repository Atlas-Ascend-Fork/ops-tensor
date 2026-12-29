# Kernel Qbmm Mx

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_mx.h)

## 功能说明

MX量化Batch Matmul Kernel，仅支持AIC计算，支持MxFP4/MxFP8量化格式，并在Ascend960上支持HiF4（`hifloat4x2_t`）量化格式。集成Scale因子（x1Scale、x2Scale）处理、多Batch维度支持、L2 Cache动态配置，适用于量化推理场景。

**继承自**：[Kernel Matmul基础框架](./kernel.md)

## 特殊约束

### 量化格式支持

支持以下量化数据类型：

- **MxFP4**：`fp4x2_e2m1_t`、`fp4x2_e1m2_t`（4-bit浮点）
- **MxFP8**：`fp8_e5m2_t`、`fp8_e4m3fn_t`（8-bit浮点）
- **HiF4**：`hifloat4x2_t`（4-bit浮点，仅Ascend960）

Kernel通过`static_assert`要求A/B为同bit-width的MxFP4、MxFP8或HiF4组合（A/B同为MxFP4、
同为MxFP8或同为HiF4），C为`half`、`bfloat16_t`或`float`，并保留原有`BiasType = float`约束。
`LayoutA`支持ND/DN，`LayoutB`支持ND/DN/NZ/ZN，`LayoutC`支持`nd_ext_layout_ptn` / `dn_ext_layout_ptn`；
本次不增加`LayoutBias`或scale校验。

ND/DN白名单保留L0C搬运路径支持的C Tensor布局；自定义BlockEpilogue必须与输出布局一致。
模板校验通过不等同于任意后处理组件均支持DN输出。

### Scale因子要求

ScaleB布局来自`BlockMmad::LayoutScaleB`。原有非tuple的B布局调用仍使用ND scale；
ScaleNZ调用使用独立`nn_layout_ptn`。具体shape和转换约定见
[MX BlockMmad的ScaleB独立布局](../block/block_mmad_qbmm_mx.md#scaleb独立布局)。

ScaleNZ的batch stride包含N轴补齐，N对齐使用`SCALE_N_ALIGN`；ND scale的N对齐为1。

ScaleNZ的动态N尾块起点按`SCALE_N_ALIGN`对齐，避免从NZ的N0分组中间搬运。

HiF4的scale位置按布局折叠：ScaleA的M坐标仅在`scalea_dn_layout_ptn`下、ScaleB的N坐标仅在
`scaleb_nd_layout_ptn`下折半；`scalea_nd_layout_ptn`、`scaleb_dn_layout_ptn`及独立ScaleNZ
（`nn_layout_ptn`）保留逻辑坐标。

必须提供两个Scale因子，元素类型由`MxScaleType<AType/BType>`决定：

- `scaleAGmAddr`：A矩阵的缩放因子（MxFP4/MxFP8为`AscendC::fp8_e8m0_t`，HiF4为`AscendC::hif4_scale`）
- `scaleBGmAddr`：B矩阵的缩放因子（MxFP4/MxFP8为`AscendC::fp8_e8m0_t`，HiF4为`AscendC::hif4_scale`）

### 计算模式

仅支持AIC模式，不支持AIV计算（AIV核直接返回）。

### BlockScheduler限制

仅支持`BlockSchedulerQbmm`调度器，支持多Batch维度切分。

### L2 Cache动态配置

根据tile形状动态启用/禁用L2 Cache：

- 大tile（`curBaseM >= problemShape.m`）：禁用L2 Cache
- 小tile：启用L2 Cache

### Batch维度限制

支持4维Batch（batchA1/A2/A3/A4、batchB1/B2/B3/B4、batchC1/C2/C3/C4），需满足广播规则。x1Scale/x2Scale的Batch维度须分别与A矩阵/B矩阵一致。

### Atomic Add模式

可选Atomic Add模式（`IS_ATOMIC_ADD = true`），用于多核并行累加场景。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline GemmUniversal()
```

功能：构造GemmUniversal对象。

### 析构函数

```cpp
__aicore__ inline ~GemmUniversal()
```

功能：析构GemmUniversal对象。

### 特殊模板参数

```cpp
template <
    class ProblemShape,      // 问题形状类型
    class BlockMmad,         // BlockMmadMX 组件
    class BlockEpilogue,     // 后处理组件（通常为 void）
    class BlockScheduler>    // BlockSchedulerQbmm 调度器
```

### 模板参数说明

| 参数 | 说明 |
|------|------|
| ProblemShape | 问题形状类型，包含m、n、k、b（batch） |
| BlockMmad | BlockMmadMX组件，基于`MatmulWithScaleMx`调度策略 |
| BlockEpilogue | 后处理组件（通常不使用，传void） |
| BlockScheduler | BlockSchedulerQbmm调度器 |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| WEIGHT_NZ | B矩阵是否为NZ格式（由LayoutB判断） |
| TRANS_A | A矩阵是否转置（由LayoutA判断） |
| TRANS_B | B矩阵是否转置（由LayoutB判断） |
| IS_ATOMIC_ADD | 是否启用Atomic Add模式（继承自BlockMmad::DispatchPolicy） |
| A_C0_SIZE / B_C0_SIZE | A/B的C0对齐大小，分别由`asc::te::c0_element<AType/BType>`推导（FP4/HiF4: 64，FP8: 32） |
| Scale C0（`GetScaleC0`） | Scale layout的C0对齐大小，由`GetScaleC0<AType/BType>()`推导（MxFP4/MxFP8: 2，HiF4: 1） |
| MakeLayoutScaleA | ScaleA Layout构建器（根据TRANS_A选择） |
| MakeLayoutScaleB | ScaleB Layout构建器（根据TRANS_B选择） |

## 特殊数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;      // 问题 shape (m, n, k, batch)
    BlockMmadParams mmadParams;     // mmad 参数（包含 GM 地址）
    L1Params l1Params;              // L1 参数（kL1, scaleKL1, l1BufNum）
    BlockSchedulerParams schParams; // scheduler 参数
    QBMMTiling qbmmParams;          // QBMM 特有参数
};
```

### QBMMTiling

```cpp
struct QBMMTiling {
    uint32_t batchA1, batchA2, batchA3, batchA4;  // A 矩阵/x1Scale 的 Batch 维度
    uint32_t batchB1, batchB2, batchB3, batchB4;  // B 矩阵/x2Scale 的 Batch 维度
    uint32_t batchC1, batchC2, batchC3, batchC4;  // C 矩阵 Batch 维度
    uint32_t biasThreeDim;                        // Bias 是否为 3 维
    uint32_t baseM, baseN, baseK;                 // L0 tile 形状
    uint32_t isBias;                              // 是否启用 bias
    uint32_t dbL0C;                               // L0C 双缓冲标志
    uint32_t bMustHitL2 = 1U;                     // B 是否必须保留在 L2 Cache
};
```

`bMustHitL2`为1时，B矩阵的`L2CacheHint`设置为`NORMAL`；为0时，Kernel根据当前tile动态设置为`NORMAL`或`DISABLE`。仅当当前M tile覆盖完整M，且B已转置或当前N tile按128 Bytes对齐时，设置为`DISABLE`。

### BlockMmadParams（MX特有）

```cpp
struct Params {
    GM_ADDR aGmAddr;             // A 矩阵 GM 地址
    GM_ADDR bGmAddr;             // B 矩阵 GM 地址
    GM_ADDR cGmAddr;             // C 矩阵 GM 地址
    GM_ADDR biasGmAddr;          // Bias GM 地址（可选）
    GM_ADDR scaleAGmAddr;        // A 矩阵 Scale GM 地址
    GM_ADDR scaleBGmAddr;        // B 矩阵 Scale GM 地址
};
```

以上是常规MX Block的地址参数。L0C PingPong Block在这些地址字段后追加初始化和子块计划字段，见[显式L0子块计划](#显式l0子块计划)。

## 特殊成员方法

### Init函数

```cpp
__aicore__ inline void Init(const Params& params)
```

功能：初始化Kernel，提取问题规模、GM地址、Batch参数。
执行流程：

1. AIV检查：如果是AIV核则直接返回
2. 设置Bias标志：根据`qbmmParams.isBias`判断
3. 设置BiasThreeDim标志：根据`qbmmParams.biasThreeDim`判断
4. 调用`ResetGmAddr`设置GM地址

### Run函数

```cpp
__aicore__ inline void Run(const Params& params)
```

功能：执行量化Batch Matmul Kernel计算。
执行流程：

1. Atomic Add配置：如果`IS_ATOMIC_ADD = true`，调用`SetAtomicAdd<float>`
2. 调用`Init(params)`设置参数
3. 创建BlockScheduler实例
4. 初始化BlockMmadMX组件
5. 判断Batch数量：
   - 单Batch（`b == 1`）：调用`ProcessSingleBatch`
   - 多Batch：调用`ProcessWithBatch`
6. 清理Atomic Add：如果启用，调用`SetAtomicNone`

### ProcessSingleBatch函数

```cpp
__aicore__ inline void ProcessSingleBatch(
    const Params& params, BlockScheduler& bs,
    uint64_t batchCnt, bool isTailRound)
```

功能：处理单个Batch的矩阵乘计算。
执行流程：

1. 构建Layout：A、B、ScaleA、ScaleB、Bias、C
2. 创建GM Tensor
3. 动态配置L2 Cache
4. Tile循环处理：
   - 获取tile坐标和形状
   - Slice GM Tensor到当前tile
   - 调用BlockMmadMX执行量化矩阵乘

### ProcessWithBatch函数

```cpp
__aicore__ inline void ProcessWithBatch(const Params& params, BlockScheduler& bs)
```

功能：处理多Batch的矩阵乘计算。
执行流程：

1. 计算Batch广播倍数：multiA1C1、multiB1C1等
2. 4维Batch循环（batchC1/C2/C3/C4）：
   - 更新Batch偏移：`batchCOffset_`、`batchAOffset_`、`batchBOffset_`，x1Scale/x2Scale分别复用`batchAOffset_`/`batchBOffset_`
   - 调用`AddBatchOffset`更新GM地址
   - 调用`ProcessSingleBatch`处理当前Batch

### SetL2Cache函数

```cpp
template <typename TensorB, typename TensorC>
__aicore__ inline void SetL2Cache(
    const ProblemShape& problemShape,
    uint64_t baseM, uint64_t baseN,
    TensorB& gmB, TensorC& gmC)
```

功能：动态配置L2 Cache。
说明：

- 同Batch且M tile覆盖完整M维时，根据B的布局和对齐情况配置B的L2 Cache
- 当前实现不再配置ScaleB的L2 Cache hint，ScaleB使用Tensor API默认Cache策略
- Atomic Add模式：禁用C的L2 Cache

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

// 定义 BlockScheduler
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQbmm<ProblemShape>;

// 定义 Kernel
using QBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, void, BlockScheduler>;
```

### 参数准备

```cpp
using Params = typename QBMMKernel::Params;
Params params = {
    {m, n, k, batch},               // problem shape
    {aGM, bGM, cGM, biasGM, scaleAGM, scaleBGM}, // mmad params
    {kL1, scaleKL1, l1BufNum},       // L1 params
    {baseM, baseN, baseK, mTailTile, nTailTile, ...}, // scheduler params
    {batchA1, batchA2, ... batchC4, biasThreeDim, baseM, baseN, baseK, isBias, dbL0C,
     bMustHitL2} // QBMM tiling
};
```

### Kernel执行

```text
QBMMKernel qbmm;
qbmm(params);  // 或 qbmm.Run(params);
```

### 显式L0子块计划

带batch的MXFP8/MXFP4/HiF4调用方可以选用`MatmulWithScaleMxL0CPingpong`，将Host选择的计算子块写入`mmadParams`。以下示例沿用上节的数据类型和布局。

```cpp
using PingpongPolicy = Blaze::Gemm::MatmulWithScaleMxL0CPingpong<Blaze::Gemm::NONE_FULL_LOAD_MODE, false>;
using PingpongBlock = Blaze::Gemm::Block::BlockMmad<
    PingpongPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
using PingpongScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, Blaze::Gemm::NONE_FULL_LOAD_MODE, LayoutA, LayoutB, AType>;
using PingpongKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, PingpongBlock, Blaze::Epilogue::Block::BlockEpilogueEmpty, PingpongScheduler>;

// params 的类型为 PingpongKernel::Params。按上节填好问题规模、GM 地址、L1、调度和 batch tiling 参数。
auto& plan = params.mmadParams;
plan.problemShape = params.problemShape;
plan.l1TileShape = {params.qbmmParams.baseM, params.qbmmParams.baseN,
                    static_cast<int64_t>(params.l1Params.kL1), 0};
plan.mL0 = mL0;  // Host 选定的计算子块 M
plan.nL0 = nL0;  // Host 选定的计算子块 N
plan.kL0 = params.qbmmParams.baseK;
plan.l1Params = params.l1Params;
plan.isBias = params.qbmmParams.isBias == 1;
plan.dbL0C = params.qbmmParams.dbL0C > 1;

PingpongKernel kernel;
kernel(params);
```

`l1TileShape`表示GM到L1的搬运块，其中`baseM/baseN`同时用于调度，K取`kL1`。
`mL0/nL0/kL0`表示MMAD的计算子块，其中计算K取Host tiling的`baseK`。Batch维度、广播和Bias的batch配置继续通过`qbmmParams`传递。

当策略的`IS_L0C_PINGPONG`为`true`且`mmadParams.kL0`非零时，Kernel调用`BlockMmad::Init(mmadParams)`。传入非零`mL0/nL0`时，所有K-L1段按同一M/N计划计算。旧调用保留默认零的`kL0`，沿用原多参数`Init`。普通策略及未定义该标记的旧策略也沿用原入口。

容量、对齐和旧接口说明见[L0C PingPong BlockMmad](../block/block_mmad_qbmm_mx_l0c_pingpong.md)。

## 数据流

### 存储层次

```text
GM (A/B/ScaleA/ScaleB/Bias) → L1 (量化数据 + Scale) → L0A/L0B → L0C → GM (C)
```

### Batch处理流程

```text
Batch 循环（4 维）
    ↓
更新 Batch 偏移（batchA/B/COffset）
    ↓
重置 GM 地址（AddBatchOffset）
    ↓
处理单个 Batch（ProcessSingleBatch）
    ↓
Tile 循环 → BlockMmadMX 执行
```

### 量化计算流程

```text
加载量化数据 (A/B) + Scale (ScaleA/ScaleB)
    ↓
Dequantize（自动在 Mmad 中完成）
    ↓
Mmad 计算（MX 模式：MmadTraitMX）
    ↓
输出 float 结果
```

## 性能优化建议

### L1缓冲配置

- `l1BufNum`：建议2、3或4，平衡L1容量和流水线并行度
- `kL1`：建议对齐到`MXFP_DIVISOR_SIZE`（64）

### Scale KL1配置

- `scaleKL1`：建议为`kL1`的整数倍（如2×kL1）
- Scale数据复用：Scale常驻L1，减少搬运开销

### 全载模式选择

- **非全载模式**：每次迭代重新加载A/B块
- **A全载模式**：A矩阵常驻L1，适用于大K、小M场景

### Batch维度设计

- Batch维度需满足广播规则：`batchA = batchC × multiA`、`batchB = batchC × multiB`
- 4维Batch灵活支持多种广播场景

### L2 Cache配置

- 大tile场景自动禁用L2 Cache，避免缓存污染
- Atomic Add模式自动禁用C的L2 Cache

## 适用场景

- **量化推理**：MxFP4/MxFP8/HiF4量化矩阵乘
- **Batch Matmul**：多Batch维度支持
- **Scale因子处理**：per-token和per-group scale
- **广播Batch**：A/B/C不同Batch维度的广播计算
