# Kernel Qbmm StreamK

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_streamk.h)

## 功能说明

QBMM MX StreamK Kernel是面向MxFP4/MxFP8量化矩阵乘的`GemmUniversal`特化实现。该Kernel复用MX量化场景的`BlockMmad`，复用非量化Matmul StreamK的调度器和后处理组件，通过AIC + AIV协同完成K轴切分后的中间结果归约。

**继承自**：[Kernel Matmul基础框架](./kernel.md)

## 特殊约束

### 量化格式支持

支持MX量化输入，A/B矩阵可使用MxFP4或MxFP8数据类型，Scale张量使用`fp8_e8m0_t`类型。

Kernel通过`static_assert`要求A/B为同bit-width的MxFP4或MxFP8组合，C为`half`、
`bfloat16_t`或`float`；BlockEpilogue输出必须与C一致，workspace必须为`float`。
`LayoutA`支持ND/DN，`LayoutB`支持ND/DN/NZ/ZN，`LayoutC`支持`nd_ext_layout_ptn` / `dn_ext_layout_ptn`。
Kernel不额外校验bias类型、`LayoutBias`或scale。

ND/DN白名单保留L0C搬运路径支持的C Tensor布局；自定义BlockEpilogue必须与输出布局一致。
模板校验通过不等同于任意后处理组件均支持DN输出。

### Scale因子要求

ScaleB布局来自`BlockMmad::LayoutScaleB`。原有非tuple的B布局调用仍使用ND scale；
ScaleNZ调用使用独立`nn_layout_ptn`。具体shape和转换约定见
[MX BlockMmad的ScaleB独立布局](../block/block_mmad_qbmm_mx.md#scaleb独立布局)。

必须提供两个Scale因子：

- `scaleAGmAddr`：A矩阵的per-token scale，对应算子输入`perTokenScale`
- `scaleBGmAddr`：B矩阵的per-group scale，对应算子输入`scale`

### 计算模式

支持AIC + AIV双核协同：

- **AIC核**：执行MX量化矩阵乘计算，DP tile直接写C，SK tile写workspace
- **AIV核**：执行StreamK后处理，从workspace读取多个K切分结果，累加后写回C

### Batch限制

当前StreamK特化仅支持`batch == 1`。多Batch、Batch广播和Batch偏移不在该Kernel中处理。

### Workspace必需

必须提供workspace用于存储StreamK的K轴切分中间结果：

- AIC在SK模式下把partial sum写入workspace
- AIV从workspace读取partial sum并执行Add归约
- AIV将最终结果写回输出GM

### BlockScheduler限制

仅支持`BlockSchedulerMatmulStreamK`调度器，调度策略与非量化StreamK保持一致，支持DP+SK混合模式。

### BlockEpilogue限制

复用非量化`BlockEpilogueMatmulStreamK`。workspace写入和读取必须使用同一套stride约定，尤其在`ND_FIXPIPE_1_2`模式下，workspace的N维stride需要按epilogue的Fixpipe策略对齐。

### L0C2Out模式

支持两种Fixpipe输出模式：

- **ON_THE_FLY**：workspace按紧凑N stride写入和读取
- **ND_FIXPIPE_1_2**：workspace的N stride按32B对齐，保证AIC写入和AIV读取约定一致

## 特殊模板组件

| 组件 | 要求 |
|------|------|
| ProblemShape | `Shape<m, n, k, batch>`，其中`batch == 1` |
| BlockMmad | `BlockMmad<MatmulWithScaleMx<..., KernelQbmmMultiBlockStreamK>, ...>` |
| BlockEpilogue | `BlockEpilogueMatmulStreamK<WorkspaceType, OutType, MatmulMultiBlockWithStreamK<...>>` |
| BlockScheduler | `BlockSchedulerMatmulStreamK<ProblemShape>` |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| ProblemShape | 问题形状类型，包含m、n、k、batch |
| BlockMmadOp | MX量化BlockMmad组件 |
| BlockEpilogue | StreamK后处理组件 |
| BlockScheduler | StreamK调度器 |
| BlockMmadParams | `BlockMmadOp::Params`，包含A/B/C/Bias/Scale地址 |
| BlockEpilogueParams | `BlockEpilogue::Params`，包含C和workspace地址 |
| BlockSchedulerParams | `BlockScheduler::Params`，包含usedCoreNum、baseM/baseN/baseK、singleCoreK、kL1等调度参数 |

## 特殊数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;          // 问题 shape (m, n, k, batch)
    BlockMmadParams mmadParams;         // MX BlockMmad 参数
    BlockEpilogueParams epilogueParams; // StreamK epilogue 参数
    BlockSchedulerParams schParams;     // StreamK scheduler 参数
    QBMMStreamKParams qbmmParams;       // QBMM StreamK 特有参数
};
```

### QBMMStreamKParams

```cpp
struct QBMMStreamKParams {
    uint32_t scaleKL1; // Scale 在 L1 上的 K 方向长度
    uint32_t dbL0C;    // L0C 双缓冲标志
    uint32_t bMustHitL2 = 1U; // B 是否必须保留在 L2 Cache
};
```

`bMustHitL2`为1时，B矩阵的`L2CacheHint`设置为`NORMAL`；为0时，Kernel根据当前tile动态设置为`NORMAL`或`DISABLE`。仅当当前M tile覆盖完整M，且B已转置或当前N tile按128 Bytes对齐时，设置为`DISABLE`。

Scale L1约束：

- `scaleKL1 >= schParams.kL1`
- `scaleKL1 % schParams.kL1 == 0`
- `scaleKL1`与`schParams.kL1`均以原始K轴元素数计量，不使用压缩后的scale元素数计量

约束原因：`BlockMmad`使用`scaleKL1 / kL1`计算一个Scale L1 buffer可覆盖的K window数，并据此控制scale buffer复用与释放。如果`scaleKL1 < kL1`，或`scaleKL1`不是`kL1`的整数倍，scale搬运和同步节奏可能与A/B的K window节奏不一致。

K轴切分与Scale group对齐约束：

- `schParams.singleCoreK`必须按MX scale group对齐，即`schParams.singleCoreK % 64 == 0`
- 非尾部K split不允许从一个MX scale group中间开始；每个非尾split的真实K起点应落在64的整数倍上
- 尾部K split可以小于`singleCoreK`，但其起点仍必须满足64对齐，scale读取长度按尾部真实K长度`ceil(curK / 64) * 2`计算
- 该约束由host tiling保证；如果外部直接实例化该kernel，也必须提供满足上述条件的`singleCoreK`

约束原因：MxFP4/MxFP8的scale以每64个K元素为一个group，并在scale tensor上以`ceil(K / 64) * 2`存储。StreamK沿K轴切分时，scale offset必须由真实K起点对应的scale group推导；若`singleCoreK`不是64对齐，后续split可能切在scale group中间，导致A/B数据与scale group错位。

### BlockMmadParams（QBMM MX StreamK特有）

```cpp
struct Params {
    GM_ADDR aGmAddr;      // A 矩阵 GM 地址
    GM_ADDR bGmAddr;      // B 矩阵 GM 地址
    GM_ADDR cGmAddr;      // C 矩阵 GM 地址
    GM_ADDR biasGmAddr;   // Bias GM 地址，可选
    GM_ADDR scaleAGmAddr; // A 矩阵 Scale GM 地址
    GM_ADDR scaleBGmAddr; // B 矩阵 Scale GM 地址
};
```

说明：是否启用Bias由`biasGmAddr != nullptr`判断，不额外传递bias标志。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline GemmUniversal()
```

功能：构造QBMM MX StreamK Kernel对象。

### 析构函数

```cpp
__aicore__ inline ~GemmUniversal()
```

功能：析构QBMM MX StreamK Kernel对象。

### Init函数

```cpp
__aicore__ inline void Init(Params const& params)
```

功能：初始化Kernel，提取问题规模、GM地址、workspace地址和QBMM参数。

执行流程：

1. 保存`problemShape`和`usedCoreNum`
2. 设置A/B/C/Bias/ScaleA/ScaleB的GM地址
3. 设置workspace GM地址
4. 根据`biasGmAddr`判断是否启用Bias

### operator函数

```cpp
__aicore__ inline void operator()(Params const& params)
```

功能：执行QBMM MX StreamK Kernel。

公共流程：

1. 调用`Init(params)`初始化参数
2. 检查`usedCoreNum`和batch，batch不为1时直接返回
3. 创建`BlockSchedulerMatmulStreamK`
4. 获取L1/L0 tile形状、MN tile数量和K切分数量

AIC核执行流程：

1. 根据blockIdx判断是否参与实际计算
2. 初始化MX `BlockMmad`
3. 构建A/B/C/Bias/ScaleA/ScaleB的Tensor API Layout
4. 根据当前tile坐标slice GM Tensor
5. DP模式下直接写C
6. SK模式下写workspace，并在需要时预取下一轮SK tile
7. 计算完成后通过跨核同步标志通知AIV

AIV核执行流程：

1. 等待AIC同步标志
2. 初始化`BlockEpilogueMatmulStreamK`
3. 从workspace读取K轴切分的partial sum
4. 执行Add归约和类型转换
5. 将最终结果写回C GM

## Workspace布局

### 写入约定

AIC在SK tile上把partial sum写入workspace。workspace的基地址按core、tile和K切分编号组织，保证每个K切分结果互不覆盖。

### stride约定

workspace的N维stride需要和epilogue保持一致：

```cpp
auto workspaceStrideColumn0 =
    BlockEpilogue::DispatchPolicy::fixpOpti == MatMulL0C2Out::ND_FIXPIPE_1_2 ?
        CeilAlign(Get<MNK_N>(singleCoreShape), BLOCK_BYTE_SIZE) :
        Get<MNK_N>(singleCoreShape);
```

说明：

- `ON_THE_FLY`模式使用紧凑N stride
- `ND_FIXPIPE_1_2`模式使用32B对齐后的N stride
- AIC写workspace和AIV读workspace必须使用同一个stride，否则非32对齐N场景会出现读写错位

## DP+SK混合策略

调度策略复用非量化StreamK：

```cpp
tailMNTileNum = (mTileNum * nTileNum) % usedCoreNum;
tileNum = (mTileNum * nTileNum - tailMNTileNum) + tailMNTileNum * skKTileNum;
```

说明：

- **DP（Data Parallel）模式**：前`mTileNum * nTileNum - tailMNTileNum`个MN tile完整计算，结果直接写C
- **SK（StreamK）模式**：尾部`tailMNTileNum`个MN tile沿K轴拆成多个tile，partial sum写workspace
- **AIV归约**：对SK模式的多个K切分结果执行Add，输出最终C

## 调用示例

完整可编译、可运行并带golden校验的示例见
[quant_batch_matmul_mx](../../../../examples/acl/quant_batch_matmul/quant_batch_matmul_mx/README.md)，
对应CSV场景为`qbmm_mx_streamk`。

### 组件组装

```cpp
using AType = fp8_e4m3fn_t;
using BType = fp8_e5m2_t;
using OutType = half;
using BiasType = float;
using WorkspaceType = float;

using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<0, false, Blaze::Gemm::KernelQbmmMultiBlockStreamK>;
using EpilogueDispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<>;

using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC, BiasType, LayoutC>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueMatmulStreamK<
    WorkspaceType, OutType, EpilogueDispatchPolicy>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;
using QbmmStreamKKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

### 参数准备

```cpp
QbmmStreamKKernel::Params params{};
params.problemShape = {m, n, k, 1};
params.mmadParams = {x1GM, x2GM, yGM, biasGM, perTokenScaleGM, scaleGM};
params.epilogueParams = {yGM, workspaceGM};
params.schParams.usedCoreNum = usedCoreNum;
params.schParams.baseM = baseM;
params.schParams.baseN = baseN;
params.schParams.baseK = baseK;
params.schParams.singleCoreK = singleCoreK;
params.schParams.kL1 = kL1;
params.schParams.isHf32 = isHf32;
params.schParams.l2CacheMode = l2CacheMode;
params.qbmmParams = {scaleKL1, dbL0C, bMustHitL2};
```

`scaleKL1`必须满足`scaleKL1 >= kL1`且`scaleKL1 % kL1 == 0`；
`singleCoreK`必须按64个原始K元素对齐。`perTokenScaleGM`和`scaleGM`分别指向
A per-token scale与B per-group scale。

### Kernel执行

```cpp
QbmmStreamKKernel qbmm;
qbmm(params);
```

## 数据流

### 存储层次

```text
GM(A/B/ScaleA/ScaleB/Bias)
    ↓
Tensor API Layout + BlockSchedulerMatmulStreamK
    ↓
BlockMmad<MatmulWithScaleMx<..., KernelQbmmMultiBlockStreamK>>
    ↓
DP tile: L0C → GM(C)
SK tile: L0C → Workspace(float partial sum)
    ↓
BlockEpilogueMatmulStreamK(AIV)
    ↓
GM(C)
```

### AIC/AIV协同流程

```text
AIC: 计算 DP tile → 直接写 C
AIC: 计算 SK tile → 写 workspace
AIC: CrossCoreSetFlag 通知 AIV
    ↓
AIV: CrossCoreWaitFlag 等待 AIC 完成
AIV: 从 workspace 读取多个 K 分片
AIV: Add 归约 + Cast/ReLU 等后处理
AIV: 写回 C
```
