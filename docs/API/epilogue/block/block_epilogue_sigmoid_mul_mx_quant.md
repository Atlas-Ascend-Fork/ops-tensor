# Block Epilogue Sigmoid Mul MX Quant

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_sigmoid_mul_mx_quant.h)

## 功能与精度

`BlockEpilogueSigmoidMulMxQuant`在Ascend 950的AIV上读取Fixpipe写入UB的FP32矩阵乘结果G，并加载BF16乘法输入B，计算以下流程。B与输出的逻辑shape均为`[M, N]`，不支持B广播。

```text
S = sigmoid(G)                         // FP32
C = RINT_BF16(S * FP32(B))              // BF16
(Y, YScale) = DynamicMxQuant(C)         // FP8 + E8M0
```

sigmoid与乘法在同一个VF中使用FP32；仅乘积转换一次BF16。该精度路径与逐个执行BF16 sigmoid、mul的中间舍入边界不同。bias由矩阵乘阶段处理。

MX量化复用[Tile::MxQuant](../tile/arch35/mx_quant.md)，支持`scaleAlg=0`（OCP）和`scaleAlg=1`（BLAS/cuBLAS），FP8量化使用RINT。

## 模板参数与Params

```cpp
template <typename DataTypeOut_, typename DataTypeIn_ = float, typename DataTypeMul_ = bfloat16_t>
class BlockEpilogueSigmoidMulMxQuant;

struct Params {
    GM_ADDR yGmAddr{nullptr};
    GM_ADDR yScaleGmAddr{nullptr};
    GM_ADDR mulGmAddr{nullptr};
    uint32_t scaleAlg{0};
};
```

| 模板参数 | 含义 | 当前支持类型 |
| --- | --- | --- |
| `DataTypeOut_` | 量化输出Y | `fp8_e4m3fn_t`、`fp8_e5m2_t` |
| `DataTypeIn_` | Fixpipe写入UB的门控矩阵G | `float`（默认值） |
| `DataTypeMul_` | 从GM加载的乘法输入B | `bfloat16_t`（默认值） |

类内分别公开`DataTypeOut`、`DataTypeIn`和`DataTypeMul`类型别名。省略第三个参数时，原有`<OutType, MatmulOutType>`调用仍使用BF16乘法输入。

sigmoid与乘法的内部计算固定使用`float`，量化前的乘积固定使用`bfloat16_t`。乘法输入`DataTypeMul`当前仅支持BF16，与乘积复用同一UB区域；其他输入类型由编译期断言拒绝。

`mulGmAddr`指向BF16 ND乘法输入张量；输出scale使用E8M0字节存储。`Init`保存Params引用，调用方必须保证其生命周期覆盖所有tile。

## Shape、资源与同步

| 数据 | 逻辑shape / 存储约定 |
| --- | --- |
| FP32 UB输入 | 当前AIV的`[mVec, singleN]`，行距`Align32(singleN)`，UB偏移为0 |
| BF16B / C | 共享同一UB区域；每个向量读取B后再写入C，不改写GM中的B |
| Y | `[batch..., M, N]`，只写有效元素 |
| YScale | `[batch..., M, ceil(N/64), 2]`，每32个N元素一个scale |

两个AIV沿M分工，每个AIV固定使用233KiB UB，最多处理128×256个元素。调用方须保证`baseM/baseN <= 256`；非末尾N tile的起点和宽度须按32个元素对齐。末尾不足32元素的量化组由BF16 ZEROING cast补零，奇数scale列由最后一个N tile补齐配对字节。

`V_MTE2` / `MTE2_V`保护B/C区的搬入与复用。乘积写入BF16区后通知Cube，允许下一次Fixpipe覆盖FP32输入区；量化输出和scale的搬出复用由`V_MTE3` / `MTE3_V`保护。

## 公共接口与集成

| 接口 | 作用 |
| --- | --- |
| `Init(const Params&)` | 保存参数引用、scale算法和当前AIV编号，初始化GM地址 |
| `UpdateNextProblem(const ProblemShape&)` | 根据完整N计算乘法输入B的行距、scale行跨度及配对补齐列数 |
| `UpdateGlobalAddr(const BlockCoord&)` | 按`{outputElementOffset, scaleByteOffset}`更新B、Y和YScale的batch基址 |
| `operator()(const BlockShape&, const BlockCoord&)` | 加载当前B tile，执行sigmoid、乘法、量化与输出搬运 |

配合[QBMM MX Activation Quant Kernel](../../gemm/kernel/kernel_qbmm_mx_activation_quant.md)的`KernelMmadWithScaleMxActivationQuant`使用，采用`L0C2UB_MODE_DUAL_DST_SPLIT_M`、`ConcatN=false`。矩阵输入dtype、ND/NZ、转置、batch广播及可选bias由上层Host和Cube组件处理；B必须覆盖完整输出shape。

乘法输入B的GM→UB搬运采用保守的L2策略：仅当实际GM起点和行跨度`N * sizeof(DataTypeMul)`均按128B对齐，且本次单行搬运长度`nSize * sizeof(DataTypeMul)`按512B对齐时，使用`cache_mode::disable`开启bypass；其余使用`cache_mode::normal`。尾块和尾块重切分按实际`nSize`判断，不以`baseN`或补齐后的UB行跨度代替。

该条件依据不启用HBM复用的性能数据选取，用于减少窄块和非对齐场景的退化，不是硬件对bypass的使用限制，也不保证所有shape最优；不设置乘法输入B的总大小阈值。

## 集成示例

保留已有`BlockMmad`、scheduler和`KernelMmadWithScaleMxActivationQuant`策略，将epilogue类型和参数替换为：

```cpp
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueSigmoidMulMxQuant<fp8_e4m3fn_t, float, bfloat16_t>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
typename Kernel::Params params{};
params.problemShape = {m, n, k, 1};
params.epilogueParams = {yGm, yScaleGm, mulInputGm, 1U}; // BLAS; mulInputGm: BF16 [M,N]
// 按上述 Kernel 的契约填写 mmadParams / scale 地址、l1Params、schParams 和 qbmmParams。
Kernel kernel;
kernel(params);
```

完整可运行入口见[CSV example](../../../../examples/acl/quant_matmul_activation_quant/quant_matmul_activation_quant/README.md#sigmoid激活与逐元素乘法用例)。`mulInputGm`是独立乘法输入张量地址，与矩阵乘的权重B区分；不得将它与y/yScale的GM存储重叠。

## 验证入口

- [Kernel UT](../../../../tests/ut/op_kernel/quant_matmul_activation_quant/test_quant_matmul_activation_quant.cpp)检查默认/显式模板参数的一致性、新epilogue与通用Kernel的类型/参数契约，以及CPU-debug下初始化、batch地址更新和重复构造析构。该测试不执行VF数值计算。
- [CSV用例](../../../../examples/acl/quant_matmul_activation_quant/quant_matmul_activation_quant/quant_matmul_activation_quant.csv)中的`sigmoid_*`在真实设备执行融合计算，与独立CPU golden比较Y/scale；覆盖ND/NZ、FP8组合、转置、OCP/BLAS、bias、全载、尾块以及不同乘法输入矩阵大小和对齐组合。
- example对Y/scale预填`0xFF`，逐字节检查scale配对补零，验证GM乘法输入不变，并在相同输入分配上再次启动后比较输出/scale。重复启动用于正确性验证，不作为性能测量。
- 生产头文件登记在`classify_rule.yaml`的`matmul-quant@ops-tensor/src/release/style`；UT、example和文档由已有`tests/`、`examples/`、`docs/`的`unrelease/test_code`目录规则覆盖。
