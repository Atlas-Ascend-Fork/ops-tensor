# Kernel QGMM SwiGLU MIX

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qgmm_swiglu_mix.h)

## 功能说明

`KernelGmmSwiGluMix`对应的`GemmUniversal`特化在Ascend 950（`MIX_AIC_1_2`）上完成INT8分组矩阵乘、逐K组反量化累加、SwiGLU激活与整行动态INT8量化。矩阵乘完整输出宽度为`N`，分为前后两个等宽半区（单分支宽度`H = N / 2`）：前`H`列为激活分支（`act`），后`H`列为门控分支（`gate`）。

Kernel分两阶段执行，阶段一全部完成并同步后进入阶段二：

1. **阶段一（分组矩阵乘与SwiGLU）**：跳过空专家，对每个非空专家按K量化组顺序计算`act`与`gate`两路矩阵乘，并读取权重scale做FP32反量化累加；末组乘以token scale后计算`(act * sigmoid(act)) * gate`，将FP32中间结果`S`写入GM workspace。
2. **阶段二（整行动态量化）**：读取已覆盖行区间内的完整`S`行，逐行计算`absmax`并动态量化为INT8输出`y`与FP32缩放因子`yScale`。

配套组件：

- [BlockMmad A8W8 Mix](../block/block_mmad_a8w8_mix.md)
- [BlockScheduler GMM SWAT](../block/block_scheduler_gmm_swat_with_tail_split.md)
- [BlockEpilogueDequantSwiglu](../../epilogue/block/block_epilogue_dequant_swiglu.md)
- [BlockEpiloguePerTokenQuant](../../epilogue/block/block_epilogue_per_token_quant.md)

## 支持范围与类型约束

下文统一使用以下符号：`M, N, K`为完整问题规模（`H = N / 2`为单分支宽度），`E`为权重提供的专家总数，`T = groupNum`为`groupList`长度及本次实际遍历的前`T`个专家数（`1 <= T <= E`），`G = scaleGroups`为K轴量化组数，`groupK = K / G`为每组K宽。

### 编译期模板约束

`GemmUniversal`特化通过SFINAE与`static_assert`限定以下模板组合：

- **调度策略**：`BlockMmad::DispatchPolicy::ScheduleType`必须为`KernelGmmSwiGluMix`，且`FULL_LOAD_MODE`必须为`NONE_FULL_LOAD_MODE`（按K量化组切片搬运A，不支持全载）。
- **数据类型**：`AType`与`BType`必须为`int8_t`，`L0CType`必须为`int32_t`。
- **张量布局**：`LayoutA`必须为`asc::te::nd_ext_layout_ptn`（ND），`LayoutB`必须为`asc::te::nz_layout_ptn`（非转置NZ）。
- **两阶段Epilogue**：编译期限定`BlockEpilogueTuple_`为长度为2的元组，两个成员须分别满足阶段一与阶段二的调用接口（正式A8W4组合依次使用`BlockEpilogueDequantSwiglu`与`BlockEpiloguePerTokenQuant`）。

### 运行期与调用方约束

- **分块参数正值与对齐**：`baseM`、`baseH`、`baseK`、`kAL1`、`kBL1`与`epilogue2Params.rowsPerPass`均须大于0（`rowsPerPass == 0`会触发除零）。单分支基本块宽`baseH`须为32的正整数倍，`baseM`须为16的正整数倍（以保证按16行对齐后的实际分块不超过Cube与阶段一容量）；`mmParams.l0TileShape`的M、N维须分别与`epilogue1Params.baseM`、`epilogue1Params.baseN`一致。若块宽来自运行时配置，调用方须在Host发射前校验。
- 对每个有效分块，单分支列起点`hOffset`和实际宽度`curN`都须按32列对齐，且`0 < curN <= baseH`、`hOffset + curN <= H`，以保证act/gate的NZ权重切片按对齐列起始，且按32列粒度解码权重scale时完整覆盖当前块（含尾块）。
- **量化分组与对齐**：per-channel固定`G = 1`。per-group要求`G >= 1`且`K % G == 0`，允许只有一个K组。组宽`groupK = K / G`可以为奇数或非32对齐值。`H = N / 2`须为`32`的正整数倍（即`N % 64 == 0`），以满足阶段一权重scale解码的32元素粒度与阶段二行宽对齐；由于专家步长按`K * N`字节计算且`int8_t` NZ分形为`[16, 32]`，须保证`K % 16 == 0`。
- **64位分组表与行覆盖**：`M`、`groupList`元素和行偏移均为64位整数，`groupList`长度为`T = groupNum`（`1 <= T <= E`），Kernel按序遍历前`T`个专家。`groupListType == 0`表示累计结束行偏移（cumsum，每项均须落在`[0, M]`且单调非降），非`0`按逐组行数（count，每项非负且总和不超过`M`）处理（上层正式入口仅接受`0`或`1`）。超出总覆盖行数`coveredRows`的尾部行`[coveredRows, M)`在阶段二不会被写入，`y`与`yScale`保持原值。
- **权重展开与`singleWeight`**：Kernel直接消费展开后的INT8 NZ权重`W8`（若上层为W4权重，须预先展开）。无论`singleWeight`为`true`或`false`，`mmParams.bGmAddr`都必须指向连续存放全部专家的`[E, K, N]` NZ缓冲区；`singleWeight`仅控制`weightScaleGmAddr`的寻址方式（单Tensor或TensorList）。
- **无Cube Bias**：本路径不使用Cube INT32 bias，调用方须设置`mmParams.isBias = false`、`mmParams.biasGmAddr = nullptr`。
- **典型A8W4集成范围**：在常规Ascend 950 A8W4正式算子入口中，上层Host通常约束`M >= 1`、`16 <= K < 20000`（`K % 16 == 0`）、`64 <= N <= 10240`（`N % 64 == 0`）、`1 <= T <= E <= 1024`，以及`dequantMode ∈ {0, 1}`、`groupListType ∈ {0, 1}`、`swigluMode = 0`、`transposeWeight = false`、不使用`smoothScale`、输出采用per-token INT8量化，并在下发前校验形状、空指针与缓冲区容量。

## 参数与输入布局

### Params结构

| 字段 | 说明 |
| --- | --- |
| `problemShape` | 完整问题规模`{M, N, K, E}`；Kernel实际仅读取其中的`N`与`K`以推导`H = N / 2`、`groupK = K / G`及全局步长（第四维不参与计算，正式入口填`0`亦成立） |
| `mmParams` | `BlockMmad::Params`。`problemShape`填单分支单组规模`{M, H, groupK, 1}`（用于初始化单组`groupK`循环），`l0TileShape`填`{baseM, baseH, baseK, 1}`（A8W4典型配置为`{128, 128, 256, 1}`）；`l1BufferNum = 2`、`enableL0CPingPong = true`、`isBias = false`、`biasGmAddr = nullptr`。`kAL1`、`kBL1`通常取相同值并按`CeilAlign(groupK, 32)`分档选取 |
| `epilogue1Params` | 阶段一参数：`xScaleGmAddr`、`sGmAddr`、`sRowStride`（须满足`sRowStride >= H`，正式入口取`H`）、`baseM`、`baseN`（单分支基本块宽`baseH`）。其中`baseM`、`baseN`同时用于构造`BlockScheduler`与均衡每专家M分块 |
| `epilogue2Params` | 阶段二参数：`sGmAddr`（须与阶段一共享同一`S`地址）、`yGmAddr`、`yScaleGmAddr`、`n = H`、`sRowStride`（须与`epilogue1Params.sRowStride`一致且`>= H`）、`yRowStride`（须`>= H`，正式入口取`H`）、`rowsPerPass`（Host按DMA搬运上限与UB容量给定的正整数行数上界，具体约束见[阶段二UB容量要求](../../epilogue/block/block_epilogue_per_token_quant.md#ub容量要求)） |
| `groupListGmAddr` | INT64分组列表地址，长度`T = groupNum` |
| `weightScaleGmAddr` | `UINT64`权重scale地址，仅低32位携带FP32位模式 |
| `groupNum` | 本次实际遍历的专家数`T`（须满足`1 <= T <= E`，与`groupList`长度一致） |
| `scaleGroups` | K轴量化组数`G` |
| `groupListType` | `0`表示累计行偏移（cumsum），非`0`表示逐组行数（count）；正式入口仅传入`0`或`1` |
| `singleWeight` | `true`时`weightScaleGmAddr`为连续数组（per-channel为`[E, N]`，per-group为`[E, G, N]`）；`false`时为长度不少于`T`（通常为`E`）的`ListTensorDesc`描述符（每项per-channel为`[N]`，per-group为`[G, N]`） |

### 张量形状与布局

| 张量 | 逻辑shape | 数据类型 / 布局 | 说明 |
| --- | --- | --- | --- |
| `X`（`mmParams.aGmAddr`） | `[M, K]` | `int8_t` / ND | 行距固定为`K`个元素，各K组切片沿用该行距 |
| `W8`（`mmParams.bGmAddr`） | `[E, K, N]` | `int8_t` / NZ | 每专家物理存储为`[N/32, K/16, 16, 32]`，按`expert * K * N`字节连续排布 |
| `xScale`（`epilogue1Params.xScaleGmAddr`） | `[M]` | `float` / ND | 每个输入token对应一个FP32 scale |
| `weightScale`（`weightScaleGmAddr`） | 连续：`[E, N]`（per-channel）或`[E, G, N]`（per-group）；TensorList每项：`[N]`或`[G, N]` | `uint64_t` / ND | 低32位为FP32位模式；`singleWeight = false`时通过`ListTensorDesc::GetDataPtr<uint64_t>(expert)`定位，Kernel统一按每专家`G * N`个连续元素索引 |
| `groupList`（`groupListGmAddr`） | `[T]` | `int64_t` / ND | `T = groupNum`（`1 <= T <= E`）；`groupListType = 0`为cumsum，非`0`为count |
| `S`（`sGmAddr`） | `[M, H]` | `float` / ND | 阶段一写出、阶段二读取的GM中间工作区，行距由两阶段一致的`sRowStride`（`>= H`）指定，正式入口取`H` |
| `y`（`epilogue2Params.yGmAddr`） | `[M, H]` | `int8_t` / ND | 动态量化输出，行距由`yRowStride`（`>= H`）指定，正式入口取`H` |
| `yScale`（`epilogue2Params.yScaleGmAddr`） | `[M]` | `float` / ND | 每行一个FP32动态量化系数 |

Kernel为当前专家的`G * N`个`uint64_t`权重scale构造一维TensorAPI GM视图。对于连续输入（per-channel `[E, N]`或per-group `[E, G, N]`），专家视图从第`expert * G * N`个元素开始；对于TensorList（每项`[N]`或`[G, N]`），专家视图从该项的首地址开始。Kernel用`slice`取出两段长度为`curN`的视图传给Epilogue，act起点为`kGroupIdx * N + hOffset`，gate起点为`kGroupIdx * N + hOffset + H`。

## 调用与资源要求

- **启动配置**：入口须声明`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`，Grid按可用AIC核数配置。
- **分块与容量边界**：`baseM`、`baseH`、`baseK`、`kAL1`、`kBL1`与`epilogue2Params.rowsPerPass`均须大于0，且`mmParams.l0TileShape`（`{baseM, baseH, baseK, 1}`）与`kAL1`/`kBL1`须满足目标芯片L1、L0与阶段一UB容量上限（含按16行对齐后的实际分块；Ascend 950 A8W4典型分块为`{128, 128, 256, 1}`）。阶段二设备侧最低仅将`rowsPerPass`收紧到`1`，调用方须保证按单行配置时（两槽加尾垫）可容纳于目标芯片UB。
- **GM Workspace `S`与输出跨度**：两阶段须共享同一`sGmAddr`与`sRowStride`（`sRowStride >= H`），且`yRowStride >= H`。当`S`紧凑存放（`sRowStride == H`）时，至少须分配`M * H * sizeof(float)`字节（建议向512字节对齐）；若带行尾填充且按完整`M`行分配，`S`与`y`的最小元素跨度分别为`(M - 1) * sRowStride + H`与`(M - 1) * yRowStride + H`。
- **`W8`尾部零填充**：`mmParams.bGmAddr`缓冲区尾部须额外预留至少`512`字节零填充，以防止`K % 32 == 16`时预取越界。

## 调用示例

以下代码展示在设备入口中组装并调用`KernelGmmSwiGluMix`特化（完整主机侧调度与编译运行方法见[A8W4 WeightNZ样例](../../../../examples/acl/grouped_matmul/quant_grouped_matmul_swiglu_quant_a8w4_wnz/README.md)）：

```cpp
#include "kernel_basic_intf.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_dequant_swiglu.h"
#include "blaze/epilogue/block/block_epilogue_per_token_quant.h"

__schedmode__(1)
__global__ __aicore__ void IntegerSwigluW8Example(
    GM_ADDR x, GM_ADDR w8, GM_ADDR xScale, GM_ADDR weightScale,
    GM_ADDR groupList, GM_ADDR s, GM_ADDR y, GM_ADDR yScale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using NdLayout = asc::te::nd_ext_layout_ptn;
    using Policy = Blaze::Gemm::MatmulWithScaleMix<
        Blaze::Gemm::NONE_FULL_LOAD_MODE, false, Blaze::Gemm::KernelGmmSwiGluMix, 0>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<
        Policy, int8_t, NdLayout, AscendC::Std::tuple<int8_t, uint64_t>,
        asc::te::nz_layout_ptn, int32_t, NdLayout, int32_t, NdLayout>;
    using Epilogue = Blaze::Epilogue::Block::BlockEpilogueDequantSwiglu;
    using Quant = Blaze::Epilogue::Block::BlockEpiloguePerTokenQuant;
    using Shape = Mmad::ProblemShape;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
        Shape, Mmad, AscendC::Std::tuple<Epilogue, Quant>,
        Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>;

    Kernel::Params params{};
    params.problemShape = Shape{33, 192, 320, 3};
    params.mmParams.aGmAddr = x;
    params.mmParams.bGmAddr = w8;
    params.mmParams.problemShape = Shape{33, 96, 160, 1};
    params.mmParams.l0TileShape = Shape{128, 128, 256, 1};
    params.mmParams.kAL1 = 128;
    params.mmParams.kBL1 = 128;
    params.mmParams.l1BufferNum = 2;
    params.mmParams.enableL0CPingPong = true;
    params.mmParams.biasGmAddr = nullptr;
    params.mmParams.isBias = false;
    params.epilogue1Params = Epilogue::Params{xScale, s, 96, 128, 128};
    params.epilogue2Params = Quant::Params{s, y, yScale, 96, 96, 96, 1};
    params.groupListGmAddr = groupList;
    params.weightScaleGmAddr = weightScale;
    params.groupNum = 3;
    params.scaleGroups = 2;
    params.groupListType = 0;
    params.singleWeight = true;

    Kernel kernel;
    kernel(params);
}
```

示例参数为`M = 33`、`N = 192`（单分支`H = 96`）、`K = 320`、`E = 3`、`G = 2`（`groupK = 160`），`groupList = [1, 1, 33]`（cumsum，覆盖单行尾块`curM = 1`与空专家跳过）。使用TensorList权重scale时，`mmParams.bGmAddr`仍传入外部展开后的连续`W8`（不要传入原始W4 TensorList描述符），仅将`weightScaleGmAddr`设为`ListTensorDesc`并置`singleWeight = false`。
