# Gelu（Tile级GELU激活）

> [代码位置](../../../../../include/blaze/epilogue/tile/arch35/gelu.h)

## 功能说明

Tile级GELU激活组件，提供两种算法，供多个Block Epilogue复用：

- **GeluTanh**：tanh近似，`0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`，
  等价sigmoid形式`x / (1 + exp(-√(8/π)·(x + 0.044715·x³)))`，纯寄存器指令实现
- **GeluErf**：erf精确形式，`0.5·x·(1 + erf(x/√2))`，`ErfCallee`分段多项式
  近似（寄存器级移植自erf_3510_impl.h）+ 寄存器组装，同样纯寄存器实现

采用两层设计：

- **公共接口（`__aicore__`）**：接收`make_tensor`构造的UB张量，内部经
  `.data().get()`提取`__ubuf__`指针后委托Vf；入口含static_assert
  类型/排布门禁与`if ASCEND_IS_AIC`早退；`nSize % sizePerRepeat == 0`时
  以`FULL_REPEAT`形式启动Vf，省去逐repeat的`UpdateMask`
- **私有实现（`__simd_vf__` / `__simd_callee__`）**：Reg API寄存器级计算。
  两种算法各有一个模板化Vf入口——`GeluTanhVf` / `GeluErfVf`，加载头由
  共享的`GeluImplBase::GeluLoadCallee`（fp32直接加载 / 16F unpack+加宽，
  `if constexpr`按输入类型选择）+ 各自的`GeluTanhCoreCallee` /
  `GeluErfCoreCallee`数学链 + 共享的`GeluImplBase::GeluStoreCallee`缩窄尾段
  组成。整块tile一次`asc_vf_call`完成，无temp buffer、无高层API调用

## 特殊约束

### 架构

仅dav-3510（`__NPU_ARCH__ == 3510`），经
[compute.h](../compute.md)派发引入，Block层禁止直接include本头文件。

### 数据类型

输入/输出元素类型**从张量推导**（`get_attribute_element_type`），各自支持
`float`、`bfloat16_t`、`half`，**任意3×3组合**。类型转换策略：

| 输入 | 计算 | 输出 | 缩窄策略 |
|------|------|------|---------|
| float | fp32 | float | 直接存储，无缩窄 |
| float | fp32 | bfloat16_t | `CT_32F_TO_16F`（NO_SAT，bf16与fp32指数域相同不会溢出） |
| float | fp32 | half | `CT_32F_TO_16F_SAT`（SAT，超过65504钳位而非inf） |
| bfloat16_t / half | 先`CT_16F_TO_32F`加宽到fp32 | 同上 | 同上 |

缩窄舍入模式均为`CAST_RINT`（就近舍入），由按输出类型选择的
`GeluImplBase::GeluOutCastTrait`编译期决定。

### 张量契约（static_assert门禁）

- **元素类型**：src/dst元素各自须为`float` / `bfloat16_t` / `half`
  （类型即计算类型，无需显式模板参数）
- **形状**：`mSize` / `nSize`从srcTensor的layout shape读取
  （`((1, rows), (1, cols))`），不作为`Run`参数传递
- **内存位置**：所有张量必须为UB
- **排布**：所有张量必须为`nd_ext_layout_ptn`（仅支持ND）
- **行距**：src/dst的rowPitch均须为`Gemm::Align32(n)`元素
  （Vf内按`mIdx * nAligned`计算行偏移）

### MX尾组补零（kPadToMxGroup）

MX量化epilogue要求最后一个MX组（32元素）的尾段是确定的零值而非
UB残留数据。两个特化的`Run`均提供`kPadToMxGroup`模板参数：
为true时16F输出的store mask从`nSize`加宽到`nAligned`，配合缩窄
cast的ZEROING合并模式把尾段写成0。**仅允许`bfloat16_t`输出**
（fp32直存路径没有ZEROING cast，static_assert拦截）。
调用侧若多行在行距下天然连续（`nSize == nAligned`），可将tile展平成
单行layout（cols = mSize × nAligned）以减少逐行循环开销——形状经
layout传入，`Run`接口不变。

## 特殊类型

### Gelu

tag分派的全特化（与dequant.h同一组织方式）：tag选择算法，
类型与排布跟随张量；主模板仅声明，不支持的tag编译期失败。
两个特化共享的内部实现（张量门禁、Vf参数打包、cast traits、
load/store callee）收敛在`GeluImplBase`基类中——成员全部
`protected`、特化私有继承，外部代码无法直接使用这些内部件。

```cpp
struct GeluTanhTag {};  // tanh 近似
struct GeluErfTag {};   // erf 精确

template <class GeluTag>
class Gelu;  // 主模板：仅声明

template <>
class Gelu<GeluTanhTag> {
public:
    // kPreciseDiv：tanh 专属的除法模式（true = 误差补偿除法）；
    // kPadToMxGroup：MX 尾组补零（仅 bf16 输出）；
    // tile 形状 [mSize, nSize] 从 srcTensor 的 layout 读取
    template <bool kPreciseDiv = false, bool kPadToMxGroup = false,
              typename SrcTensor, typename DstTensor>
    __aicore__ inline static void Run(const SrcTensor& srcTensor, const DstTensor& dstTensor);
};

template <>
class Gelu<GeluErfTag> {
public:
    template <bool kPadToMxGroup = false, typename SrcTensor, typename DstTensor>
    __aicore__ inline static void Run(const SrcTensor& srcTensor, const DstTensor& dstTensor);
};
```

### Gelu\<GeluTanhTag\>::Run

| 参数 | 类型 | 说明 |
|------|------|------|
| srcTensor | SrcTensor | 输入UB Tensor，形状 [mSize, nSize] 编码在layout中，rowPitch = Align32(n) |
| dstTensor | DstTensor | 输出UB Tensor，与src同形同行距 |

执行流程：fp32输入直接`DataCopy`加载；16F输入`DIST_UNPACK_B16`加载 +
`CT_16F_TO_32F`加宽 → `GeluTanhCoreCallee`（Mul→Mul→Axpy→Muls→Exp→Adds→Div
七指令数学链 → 按输出类型缩窄 → store）。

### Gelu\<GeluErfTag\>::Run

| 参数 | 类型 | 说明 |
|------|------|------|
| srcTensor | SrcTensor | 输入UB Tensor，形状 [mSize, nSize] 编码在layout中 |
| dstTensor | DstTensor | 输出UB Tensor，与src同形同行距 |

执行流程（单次Vf启动，逐行逐repeat）：加载x →（16F输入先unpack+加宽）→
`GeluErfCoreCallee`（`Muls(x, 1/√2)` → `ErfCallee`分段多项式近似 →
`(1+erf)·(0.5·x)`组装 → 缩窄store）。

## 使用示例

```cpp
#include "blaze/epilogue/tile/compute.h"

// Block 层持有 UB 字节偏移（geluResUbOffset_ ...）
const uint32_t nAligned = Gemm::Align32(static_cast<uint32_t>(nSize));
auto layout = Gemm::MakeNDExtLayout(static_cast<int64_t>(mSize),
                                    static_cast<int64_t>(nSize),
                                    static_cast<int64_t>(nAligned));
auto srcTensor = asc::te::make_tensor(
    asc::te::make_mem_ptr<asc::te::location::ub, float>(0), layout);
auto dstTensor = asc::te::make_tensor(
    asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(geluResUbOffset_), layout);

namespace Tile = Blaze::Epilogue::Tile;

Tile::Gelu<Tile::GeluTanhTag>::Run(srcTensor, dstTensor);   // tanh 近似
// 或 erf 精确形式（无需 temp buffer）：
// Tile::Gelu<Tile::GeluErfTag>::Run(srcTensor, dstTensor);
// tanh 误差补偿除法（GELU (tanh) MX 血缘）：
// Tile::Gelu<Tile::GeluTanhTag>::Run</*kPreciseDiv=*/true>(srcTensor, dstTensor);
// MX 尾组补零（MX 量化 epilogue，bf16 输出）：
// Tile::Gelu<Tile::GeluTanhTag>::Run</*kPreciseDiv=*/false, /*kPadToMxGroup=*/true>(srcTensor, dstTensor);
// Tile::Gelu<Tile::GeluErfTag>::Run</*kPadToMxGroup=*/true>(srcTensor, dstTensor);
```

## 数据流

```text
UB（src, rowPitch=Align32(n)）
    ↓ [16F] unpack + CT_16F_TO_32F 加宽        ↓ [fp32] 直接加载
    └──────────────┬───────────────────────────┘
                   ↓
    GeluTanhCoreCallee / GeluErfCoreCallee（fp32 寄存器计算）
                   ↓
    CT_32F_TO_OUT 缩窄（half→SAT / bf16→NO_SAT / float→直存，
    由 GeluImplBase::GeluOutCastTrait<DataTypeOut> 选择）
                   ↓
UB（dst, rowPitch=Align32(n)；kPadToMxGroup 时末组尾段写 0）
```

## 与Block层的关系

`Gelu`是首个从Block内联实现抽取的Epilogue Tile，当前被三个Block复用：

- [BlockEpilogueGeluMxQuant](../../block/block_epilogue_gelu_mx_quant.md)：
  `Gelu<GeluErfTag>::Run</*kPadToMxGroup=*/true>` /
  `Gelu<GeluTanhTag>::Run<false, true>`按`geluAlg`运行时选择；
  行连续时把tile展平成单行layout传入
- [BlockEpilogueGeluTanhMxQuant](../../block/block_epilogue_gelu_tanh_mx_quant.md)：
  固定`Gelu<GeluTanhTag>::Run</*kPreciseDiv=*/true>`，输出bfloat16激活结果供MX量化
- BlockEpilogueGeluFixpipe：fixpipe场景，固定`Gelu<GeluTanhTag>`默认除法模式

Block层负责UB偏移管理、AIC/AIV跨核同步与slot双缓冲，Tile层只做纯计算。
