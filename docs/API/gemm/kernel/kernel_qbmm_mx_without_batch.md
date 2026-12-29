# Kernel Qbmm Mx Without Batch

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_mx_without_batch.h)

## 功能说明

该Kernel面向Batch为1的MX量化矩阵乘场景，仅在AIC上执行，支持MxFP4/MxFP8
量化格式，并在Ascend960上支持HiF4（`hifloat4x2_t`）量化格式。Kernel由`BlockMmadMX`和
`BlockSchedulerQbmm`组装；由于Batch固定为1，调度过程不执行多Batch地址换算和广播循环。

**相关实现**：[Kernel Qbmm Mx](./kernel_qbmm_mx.md)

## 特殊约束

### 量化格式支持

支持以下量化数据类型：

- **MxFP4**：`fp4x2_e2m1_t`、`fp4x2_e1m2_t`
- **MxFP8**：`fp8_e5m2_t`、`fp8_e4m3fn_t`
- **HiF4**：`hifloat4x2_t`（仅Ascend960）

A/B、C dtype和A/B/C layout的编译期`static_assert`约束为：A/B必须为
同bit-width的MxFP4、MxFP8或HiF4组合（Ascend960上另支持`fp8_e4m3fn_t` × `fp4x2_e2m1_t`/`hifloat4x2_t`的非对称A8W4组合），C支持`half` / `bfloat16_t` / `float`；
`LayoutA`支持ND/DN，`LayoutB`支持ND/DN/NZ/ZN，`LayoutC`支持`nd_ext_layout_ptn` / `dn_ext_layout_ptn`。
Kernel不额外校验bias类型、`LayoutBias`或scale。

ND/DN白名单保留L0C搬运路径支持的C Tensor布局；自定义BlockEpilogue必须与输出布局一致。
模板校验通过不等同于任意后处理组件均支持DN输出。

### Scale因子要求

ScaleB布局来自`BlockMmad::LayoutScaleB`。原有非tuple的B布局调用仍使用ND scale；
ScaleNZ调用使用独立`nn_layout_ptn`。具体shape和转换约定见
[MX BlockMmad的ScaleB独立布局](../block/block_mmad_qbmm_mx.md#scaleb独立布局)。

ScaleNZ的动态N尾块起点按`SCALE_N_ALIGN`对齐，避免从NZ的N0分组中间搬运。

HiF4的scale位置按布局折叠：ScaleA的M坐标仅在`scalea_dn_layout_ptn`下、ScaleB的N坐标仅在
`scaleb_nd_layout_ptn`下折半；`scalea_nd_layout_ptn`、`scaleb_dn_layout_ptn`及独立ScaleNZ
（`nn_layout_ptn`）保留逻辑坐标。

必须提供两个Scale因子，元素类型由`MxScaleType<AType/BType>`决定：

- `scaleAGmAddr`：A矩阵的per-token scale（MxFP4/MxFP8为`AscendC::fp8_e8m0_t`，HiF4为`AscendC::hif4_scale`）
- `scaleBGmAddr`：B矩阵的per-group scale（MxFP4/MxFP8为`AscendC::fp8_e8m0_t`，HiF4为`AscendC::hif4_scale`）

### Batch限制

该类只处理单Batch输入，不包含`batchA1`、`batchB1`、`batchC1`等Batch广播参数。需要多Batch或广播场景时使用`kernel_qbmm_mx.h`中的QBMM MX Kernel。

### 计算模式

仅支持AIC模式，不支持AIV计算（AIV核直接返回）。

## 特殊数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;      // 问题 shape (m, n, k, batch)
    BlockMmadParams mmadParams;     // BlockMmad 参数（包含 GM 地址）
    L1Params l1Params;              // L1 参数（kL1, scaleKL1, l1BufNum）
    BlockSchedulerParams schParams; // scheduler 参数
    QBMMTiling qbmmParams;          // Without Batch QBMM 特有参数
};
```

### QBMMTiling

```cpp
struct QBMMTiling {
    uint32_t baseM;   // L0 tile M 维度
    uint32_t baseN;   // L0 tile N 维度
    uint32_t baseK;   // L0 tile K 维度
    uint32_t isBias;  // 是否启用 bias
    uint32_t dbL0C;   // L0C 双缓冲标志
    uint32_t bMustHitL2 = 1U; // B 是否必须保留在 L2 Cache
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
    GM_ADDR scaleAGmAddr; // A 矩阵 Scale GM 地址
    GM_ADDR scaleBGmAddr; // B 矩阵 Scale GM 地址
};
```

## 公共接口

### operator() 函数

```cpp
__aicore__ inline void operator()(const Params& params)
```

该方法是Kernel的公开调用入口，内部调用私有的`Run(params)`。外部代码应通过`kernel(params)`执行计算。

## 内部实现

### Run函数

```cpp
__aicore__ inline void Run(const Params& params)
```

`Run`是私有方法，用于执行单Batch MX量化矩阵乘，仅供`operator()`内部调用。

执行流程：

1. AIV核直接返回
2. 配置Atomic Add，并在该模式下禁用C的L2 Cache（可选）
3. 绑定GM地址并创建BlockScheduler
4. 初始化BlockMmadMX
5. 调用`Process`创建GM Tensor，并按tile通过`ProcessOneBlock`调用BlockMmadMX
6. 清理Atomic Add（可选）

### SetBL2Cache函数

```cpp
template <typename TensorB>
__aicore__ inline void SetBL2Cache(
    const ProblemShape& problemShape,
    uint64_t currentBasicBlockM,
    uint64_t currentBasicBlockN,
    uint32_t bMustHitL2,
    TensorB& gmB)
```

`SetBL2Cache`是私有方法，用于动态配置B矩阵的L2 Cache hint。

说明：

- `bMustHitL2`非0时，B的L2 Cache hint保持为`NORMAL`
- `bMustHitL2`为0、M tile覆盖完整M维，且B已转置或当前N tile满足相应量化格式的对齐要求时，将B的L2 Cache hint设置为`DISABLE`
- 当前实现不配置ScaleB的L2 Cache hint，ScaleB使用Tensor API默认Cache策略

## 调用示例

完整可编译、可运行并带golden校验的示例见
[quant_batch_matmul_mx](../../../../examples/acl/quant_batch_matmul/quant_batch_matmul_mx/README.md)，
对应CSV场景为`qbmm_mx_without_batch`。

```cpp
using AType = fp8_e4m3fn_t;
using BType = fp8_e5m2_t;
using CType = float;
using BiasType = float;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

constexpr uint64_t FULL_LOAD_MODE = Blaze::Gemm::NONE_FULL_LOAD_MODE;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<
    FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleMxWithoutBatch>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, FULL_LOAD_MODE, LayoutA, LayoutB, AType>;
using QBMMKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

QBMMKernel::Params params{};
params.problemShape = {m, n, k, 1};
params.mmadParams = {x1GM, x2GM, yGM, biasGM, perTokenScaleGM, scaleGM};
params.l1Params = {kL1, scaleKL1, l1BufNum};
params.schParams = {baseM, baseN, mTailTile, nTailTile,
                    mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain};
params.qbmmParams = {baseM, baseN, baseK, isBias, dbL0C, bMustHitL2};

QBMMKernel kernel;
kernel(params);
```

其中`problemShape`的Batch必须为1；`perTokenScaleGM`和`scaleGM`分别指向
`MxScaleType<AType>` / `MxScaleType<BType>`的A per-token scale与B per-group scale。

## 适用场景

- Batch固定为1且无需广播的MX量化推理
- 希望减少多Batch分支和地址偏移开销的QBMM MX场景

## 通过原Params传入Host L0子块计划

使用L0C PingPong BlockMmad时，调用方根据tiling填好`mmadParams`的计算子块和初始化字段，然后调用普通入口：

```cpp
params.mmadParams.mL0 = mL0;
params.mmadParams.nL0 = nL0;
params.qbmmParams.baseK = baseK; // 使用已有的计算 K 字段
params.mmadParams.problemShape = params.problemShape;
params.mmadParams.l1TileShape = {params.qbmmParams.baseM, params.qbmmParams.baseN,
                                 static_cast<int64_t>(params.l1Params.kL1), 0};
params.mmadParams.kL0 = params.qbmmParams.baseK;
params.mmadParams.l1Params = params.l1Params;
params.mmadParams.isBias = params.qbmmParams.isBias == 1;
params.mmadParams.dbL0C = params.qbmmParams.dbL0C > 1;
MatmulKernel kernel;
kernel(params);
```

`l1TileShape`表示L1搬运块，`mL0/nL0/kL0`表示MMAD计算子块。NN使用原tiling的`kBL1`填写搬运K，使用`baseK`填写`kL0`。
`qbmmParams.baseM/baseN`保留原搬运和调度块含义，不能替换成切分后的M/N。

编译期检查Block Policy的可选标记`IS_L0C_PINGPONG`。省略或设为`false`时调用原多参数
`Init`。标记为`true`且`mmadParams.kL0`非零时，Tensor直接调用`blockMmad.Init(mmadParams)`。旧调用保留默认零的`kL0`，继续走原多参数`Init`。仓内Pingpong Policy启用该标记，包括AtomicAdd特化。无batch原生MXFP8/MXFP4的计划约束见下方Block说明。

L0C PingPong特化的`BlockMmad::Params`追加了默认初始化字段，外层`Params`因嵌入该类型也会变大。
普通旧聚合初始化和`kernel(params)`写法仍受支持；不承诺固定布局、结构化绑定或新旧二进制混用兼容。
`QBMMTiling`、`L1Params`自身布局保持不变。约束与Block入口详见
[BlockMmad参数说明](../block/block_mmad_qbmm_mx_l0c_pingpong.md)。
