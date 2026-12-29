# Dequant（Tile级反量化）

> [代码位置](../../../../../include/blaze/epilogue/tile/arch35/dequant.h)

## 功能说明

Tile级反量化组件，在**两个轴**上完成编译期分发：

1. **类模板参数（量化对象tag）**——选择反量化的对象与流水线阶段：
   - `Fp4ToFp8Tag`：prologue，packed FP4权重 × per-group scale → FP8，MMAD **前**，喂L1分形布局；
   - `B32ToFpTag`在epilogue中对int32/fp32数据应用x2Scale、可选的x1Scale和bias，输出fp32/bf16/fp16/HiF8。输入可以来自MMAD或其他计算。
2. **Run模板参数（量化粒度`DequantMode`）**——每个家族支持一个子集，由Run入口的
   static_assert强制；dtype与layout差异由Run的张量参数推导，不由tag决定。

各家族流水线位置与guard约定**互不相同，不要跨家族统一**：W4由AIV侧权重
prologue发起（无AIC guard）；B32为AIV-only（保留AIC早退guard）。

## 特殊约束

### 架构

定义`__NPU_ARCH__`时，[compute.h](../compute.md)引入`arch35/dequant.h`。
上层组件统一包含`blaze/epilogue/tile/compute.h`。

### 接口形态

`Dequant<DequantTag>`的主模板只有声明。两个显式特化分别提供静态成员函数模板`Run`。

- 量化对象和流水线阶段由`DequantTag`选择。
- 量化粒度（`DequantMode`）→ `Run`的模板参数，家族内不支持的组合由入口static_assert拦截
- dtype/layout/存储位置 → 从`Run`的张量参数类型经`static_assert` + `if constexpr`门禁与分派

### 数据类型和布局门禁（static_assert）

**W4家族**（`Dequant<Fp4ToFp8Tag>`）：

- 仅支持`Gran == DequantMode::PER_GROUP`，且`GroupSize == 32`；
- 三个Tensor均须为**UB** tensor；
- 输出`fp8_e4m3fn_t`，输入packed FP4，scale `half` / `bfloat16_t`；
- 输入layout仅支持`dn_ext_layout_ptn`（ND-trans路径）与`nz_layout_ptn`（NZ路径）。

**B32家族**（`Dequant<B32ToFpTag>`）：

- `x2Gran`仅PER_TENSOR / PER_CHANNEL；`x1Gran`仅NONE / PER_TENSOR / PER_TOKEN；
- 输入`int32_t` / `float`，输出`float` / `bfloat16_t` / `half` / `hifloat8_t`。
- x2Scale `float` / `bfloat16_t` / `half`；bias `float` / `bfloat16_t` / `half`；
- x1Scale张量固定fp32（per-token的`DIST_BRC_B32`广播加载按fp32寄存器相乘）；
- 五个Tensor均须为**UB** tensor且均为`nd_ext_layout_ptn`。

## 特殊数据结构

### `DequantMode`

```cpp
enum class DequantMode : uint8_t {
    NONE = 0,        // 该轴不带 scale（仅 B32 x1 轴）
    PER_TENSOR = 1,  // 全局标量
    PER_CHANNEL = 2, // N 轴向量 scale（B32 x2 轴 / 权重 N 维）
    PER_TOKEN = 3,   // M/行轴向量 scale（Acc x1 轴）
    PER_GROUP = 4,   // K 组轴 scale（W4 权重；group size 走 Run 的 GroupSize）
};
```

### 量化对象tag

```cpp
struct Fp4ToFp8Tag {}; // prologue: packed FP4 weight -> FP8, MMAD 前
struct B32ToFpTag {};  // int32/fp32 -> fp32/bf16/fp16/HiF8
```

### `A8W4TcgDequantParams`

```cpp
struct A8W4TcgDequantParams {
    uint32_t validK{0};
    __ubuf__ uint8_t* scaleMaskAddr{nullptr};
};
```

| 字段            | 说明                                                                                                                                                                  |
| :-------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `validK`        | 运行时K有效长度。NZ路径按`validK / GROUP_SIZE` **floor**取组数：`k % 32 != 0`时尾组不转换——这是任何layout都无法表达的floor语义，故放在运行时参数                |
| `scaleMaskAddr` | NZ路径的VF scale掩码（一个完整VF掩码寄存器，每64bit字重复32bit-on/32bit-off模式），由调用方的UB storage持有；VF调用边界不保持寄存器，故每次经参数重装        |

## 特殊成员方法

### `Dequant<Fp4ToFp8Tag>::Run`

```cpp
template <DequantMode Gran, uint32_t GroupSize, class InputTensor, class ScaleTensor, class OutTensor>
__aicore__ inline static void Run(const InputTensor& input, const ScaleTensor& scale,
                                  const OutTensor& output, const A8W4TcgDequantParams& params);
```

按输入layout分派到两条路径，三Tensor的布局契约如下：

| 路径     | 输入（packed FP4）                                                     | scale                                                        | 输出（FP8）                                                    |
| :------- | :--------------------------------------------------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------- |
| ND-trans | `dn_ext_layout_ptn` (k, n)，物理n行pitch 64对齐后Slice            | `dn_ext_layout_ptn` (kGroup, n)，n行pitch 32B对齐后Slice | `Weight8BitDnToZnUbLayoutPtn`                                  |
| NZ       | `nz_layout_ptn` (k, n) 显式stride（紧凑pitch，n1间距 = 32 × kLen） | `nd_ext_layout_ptn` (kGroup, n)，行pitch为32对齐的N     | `NzRowPaddingLayoutPtn`（256元素chunk + BL1 ping-pong交织） |

scale/输出的布局族见
[layout_struct.h](../../../../../include/blaze/gemm/utils/layout_struct.h)；
两条输出布局同时是UB→L1搬运（[CopyPaddedUBToL1](../../../gemm/tile/copy_ub_to_l1.md)转换权重族）
的源契约，VF输出布局与UB→L1搬运共用同一个layout定义（单一事实源）。

### `Dequant<B32ToFpTag>::Run`

```cpp
template <DequantMode x2Gran, DequantMode x1Gran, bool hasBias,
          class AccTensor, class DstTensor, class X2ScaleTensor, class X1ScaleTensor, class BiasTensor>
__aicore__ inline static void Run(const AccTensor& accTensor, const DstTensor& dstTensor,
                                  const X2ScaleTensor& x2ScaleTensor, const X1ScaleTensor& x1ScaleTensor,
                                  const BiasTensor& biasTensor, float x2ScaleScalar, float x1ScaleScalar,
                                  uint16_t mSize, uint16_t nSize, uint32_t nSrcAligned, uint32_t nDstAligned);
```

单次VF launch、寄存器驻留全流程；行距（`nSrcAligned` / `nDstAligned`）保持显式参数——
它们是Block侧的buffer布局关注点（L0C 32B对齐与workspace GetVecLen对齐并存）。
参数语义：

| 参数            | 说明                                                                                                                              |
| :-------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| `accTensor`     | 累加器（int32/fp32），UB，行距 = nSrcAligned（Block侧布局）                                                                       |
| `dstTensor`     | 输出（fp32/bf16/fp16/HiF8），UB ping-pong，行距 = nDstAligned                                                                      |
| `x2ScaleTensor` | `PER_CHANNEL` → 单行向量（跨行复用，按vfBlock偏移索引）；`PER_TENSOR` → 占位张量（不解引用），数值走`x2ScaleScalar`                 |
| `x1ScaleTensor` | `PER_TOKEN` → fp32线性mSize项（Block已套用行偏移）；否则占位张量                                                                |
| `biasTensor`    | `hasBias`为true时传入fp32/bf16/fp16单行向量，跨行复用。bf16/fp16先转为fp32再相加。其余情况传入占位张量。                  |
| 标量槽          | 未启用的stage不读取；`PER_TENSOR`的值经对应scalar传入，禁用槽传`1.0f`                                                          |

**StreamK无bias的「x2*x1预合并 + 0xFFFFE000尾数掩码」属于Block侧Init关注点**：
Block把（可能已合并的）标量经`x2ScaleScalar`传入并调用`Run<PER_TENSOR, NONE, false>`，
Tile本身不感知。

## 计算流程

### W4家族

两条路径共用同一条VF数学链，差别在加载排布与store模式：

1. `DIST_UNPACK4_B8`从相距64字节（128个packed FP4元素）的两列加载并unpack；
2. `CastWeightF4ToF16`：F4 → F16（scale为bf16时经bf16中转再转F16）；
3. `Mul` per-group scale（ND路径scale经`Interleave`交织成两列；NZ路径从相距
   `BLOCK_CUBE`(16) 元素的两个scale bank做相同分布的块加载，用`scaleMaskAddr`掩码
   `Select`逐lane选bank）；
4. F16 → F32 → FP8两轮`Cast`（RegLayout 0/2交错），`Select` + `DeInterleave`（ND）
   或`Select`（NZ）重排lane；
5. store：ND路径`DATA_BLOCK_COPY`按`Weight8BitDnToZnUbLayoutPtn`的slab推进；
   NZ路径`DIST_PACK_B16`按`NzRowPaddingLayoutPtn`的chunk/vl/n1三层stride推进。

### B32家族

五段stage与Block侧传入的编译期参数一一对应（`if constexpr`消歧）：

1. **加载 + 累加器cast**：`int32 → fp32`（fp32累加器为寄存器直拷）；
2. **× x2Scale**：`PER_TENSOR`单条`Muls` / `PER_CHANNEL`加载 + 展宽（bf16/fp16经
   ZERO/ONE寄存器对 + `Interleave` 1:2展宽）+ `Mul`；
3. **× x1Scale**：`PER_TENSOR`单条`Muls` / `PER_TOKEN` `DIST_BRC_B32`广播 + `Mul` /
   `NONE`寄存器直拷；
4. **+ bias**：fp32直加 / 16F展宽后加 / 无bias直拷；
5. **输出转换与存储**按`dstTensor`的元素类型选择。

| 输出类型 | fp32转换方式 | 存储方式 |
|----------|---------------|----------|
| `float` | 直接写出 | `DIST_NORM_B32` |
| `bfloat16_t` / `half` | `CAST_RINT`，`NO_SAT` | `DIST_PACK_B32` |
| `hifloat8_t` | `CAST_ROUND`，`NO_SAT` | `DIST_PACK4_B32` |

## 与Block层的关系

`Dequant`只做纯计算：一次`Run`处理调用方传入的一个tile，Tensor准备、UB slot生命周期
和多tile编排由上层负责。当前调用方：

| 家族                  | 调用方                                                                                                                     |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------- |
| `Dequant<Fp4ToFp8Tag>` | [Kernel Wqmm Mix Pergroup](../../../gemm/kernel/kernel_wqmm_mix_pergroup.md)的AIV权重prologue（`KernelPergroupWeightPrologue`）：prologue构造好满足上表契约的UB tensor view后委托本组件，转换结果随后由UB→L1搬运读走 |
| `Dequant<B32ToFpTag>`      | [BlockEpilogueDequant](../../block/block_epilogue_dequant.md)（MIX dequant后处理）与[BlockEpilogueQbmmPertensorStreamK](../../block/block_epilogue_qbmm_pertensor_streamk.md)（StreamK归约后处理）：Block负责GM→UB staging、runtime模式分发与张量构造（禁用槽位传占位张量），计算链委托本组件 |

## 使用示例

### W4权重反量化（prologue）

```cpp
#include "blaze/epilogue/tile/compute.h"

using A8W4Dequant = Blaze::Epilogue::Tile::Dequant<Blaze::Epilogue::Tile::Fp4ToFp8Tag>;
using W4Gran = Blaze::Epilogue::Tile::DequantMode;
Blaze::Epilogue::Tile::A8W4TcgDequantParams params;
params.validK = static_cast<uint32_t>(bubKLen);
params.scaleMaskAddr = scaleMaskUb;   // 调用方 UB storage 持有的掩码

A8W4Dequant::Run<W4Gran::PER_GROUP, 32>(weightInUb, scaleUb, weightOutUb, params);
```

### int32/fp32反量化（epilogue）

```cpp
#include "blaze/epilogue/tile/compute.h"

using B32ToFpDequant = Blaze::Epilogue::Tile::Dequant<Blaze::Epilogue::Tile::B32ToFpTag>;
using DequantMode = Blaze::Epilogue::Tile::DequantMode;

// accTensor: int32 UB (m, n, nSrcAligned)；dstTensor: bf16 UB ping-pong；
// x2ScaleTensor: per-channel 单行向量；x1ScaleTensor: fp32 per-token 向量；
// biasTensor: bf16 单行向量；禁用槽位传同 dtype 占位张量、标量传 1.0f。
B32ToFpDequant::Run<DequantMode::PER_CHANNEL, DequantMode::PER_TOKEN, true>(
    accTensor, dstTensor, x2ScaleTensor, x1ScaleTensor, biasTensor,
    1.0f, 1.0f, mSize, nSize, nSrcAligned, nDstAligned);
```
