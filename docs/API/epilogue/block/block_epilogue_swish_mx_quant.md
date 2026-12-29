# Block Epilogue Swish MX Quant

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_swish_mx_quant.h)

## 功能与精度

`BlockEpilogueSwishMxQuant`在AIV上读取AIC经DualDst Fixpipe写入UB的FP32矩阵乘结果，逐元素计算`Swish(x, β) = x / (1 + exp(-β*x))`，输出形状为M×N。bias由矩阵乘阶段加入。

[Tile::Swish](../tile/arch35/swish.md)完成FP32激活计算和BF16 RINT转换；[Tile::MxQuant](../tile/arch35/mx_quant.md)根据BF16结果生成scale，并执行MXFP8 RINT量化。

`scaleAlg`支持0（OCP）和1（BLAS/cuBLAS）。

## 模板参数与Params

```cpp
enum class SwishBetaMode { Scalar, PerChannel };

template <typename DataTypeOut_, typename DataTypeIn_ = float, SwishBetaMode Mode = SwishBetaMode::Scalar>
class BlockEpilogueSwishMxQuant;

struct Params {
    GM_ADDR yGmAddr{nullptr};
    GM_ADDR yScaleGmAddr{nullptr};
    uint32_t baseM{0};
    uint32_t baseN{0};
    uint32_t scaleAlg{0};
    float beta{1.0F};
};
```

`Mode`当前仅支持`Scalar`；`PerChannel`保留枚举值，实例化时编译报错。`beta`为所有元素共用的有限FP32标量，默认1（SiLU）。

`DataTypeIn_`为`float`，`DataTypeOut_`为`fp8_e4m3fn_t`或`fp8_e5m2_t`，scale以E8M0字节存储。
`baseM/baseN`与上层tiling一致，当前tile的实际尺寸由`operator()`的`blockShape`入参传入。
`Init`保存Params引用，其生命周期须覆盖所有tile。

## Shape与尾块

| 数据 | 逻辑shape / 存储约定 |
| --- | --- |
| FP32 UB输入 | 当前AIV的`[mVec, singleN]`，行距`Align32(singleN)`，起始UB偏移为0 |
| BF16激活结果 | 同一行距；尾部Cast使用ZEROING，写回时补零到32元素分组边界 |
| y | `[batch..., M, N]`，仅写有效M/N元素 |
| yScale | `[batch..., M, ceil(N/64), 2]`，N方向每32个元素一个scale |
| scale UB搬运布局 | 需要配对补零时使用32字节行距，否则按有效scale列数紧凑存放 |

N可以是任意正数。非末尾N tile的起点和宽度须按32个元素对齐。有效scale列数为奇数时，最后一个N tile额外写入一个配对补零字节。全零组的E8M0原始字节也为0。

两个AIV沿M分工。激活计算调用`Tile::Swish::Run`；需要scale配对补零时调用`Tile::MxQuant::PadScaleRows`。Block负责缓冲、同步和GM写回。

## 公共接口

| 接口 | 作用 |
| --- | --- |
| `Init(const Params&)` | 保存Params引用并缓存scale算法和 β，初始化输出地址；AIC侧直接返回 |
| `UpdateNextProblem(const ProblemShape&)` | 读取完整N，计算`yScale`每行跨度 |
| `UpdateGlobalAddr(const BlockCoord&)` | 按`{yOffset, yScaleOffset}`更新batch输出基址 |
| `operator()(const BlockShape&, const BlockCoord&)` | 读取当前M/N和tile偏移，计算激活与MX量化并写回 |

## Kernel集成与资源边界

配合[QBMM MX Activation Quant Kernel](../../gemm/kernel/kernel_qbmm_mx_activation_quant.md)，使用`KernelMmadWithScaleMxActivationQuant`和`L0C2UB_MODE_DUAL_DST_SPLIT_M`，`ConcatN=false`。单batch与多batch均保留完整N；A全载和非全载共用本组件。

```cpp
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueSwishMxQuant<OutType, float>;
typename BlockEpilogue::Params epilogueParams{y, yScale, baseM, baseN, scaleAlg, beta};
```

ND/NZ、A/B dtype和转置由Cube组件及上层Host校验；本Epilogue的UB输入统一为FP32 ND。

每个AIV固定使用233KiB UB，最多处理128×256个元素。调用方须保证`baseM/baseN <= 256`，并满足上述对齐约束。

本组件在Swish结果写入BF16区后执行`NotifyCube()`，允许下一tile的Fixpipe覆盖FP32输入区`[0, 131072)`字节。每个AIV/tile通知一次，包括零行分支；Kernel负责数据就绪通知及输入复用等待，详见[Kernel同步约定](../../gemm/kernel/kernel_qbmm_mx_activation_quant.md#输入ub复用通知的所有权)。

该通知仅允许复用输入区。量化输出和scale的搬出及复用由`V_MTE3` / `MTE3_V`保护，析构时等待最后一次搬出完成。

## Example与测试

- [CSV Example](../../../../examples/acl/quant_matmul_activation_quant/quant_matmul_activation_quant/README.md)
- [Kernel UT](../../../../tests/ut/op_kernel/quant_matmul_activation_quant/test_quant_matmul_activation_quant.cpp)
