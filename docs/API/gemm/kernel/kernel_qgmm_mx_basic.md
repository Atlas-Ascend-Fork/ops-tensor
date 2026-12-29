# Kernel Qgmm Mx

> 基础QGMM [代码位置](../../../../include/blaze/gemm/kernel/kernel_qgmm_mx.h)；
> ActivationQuant [代码位置](../../../../include/blaze/gemm/kernel/kernel_qgmm_mx_activation_quant.h)

## 功能说明

MX量化Grouped Matmul的Kernel组件，基于Tensor API实现。普通QGMM与GMMAQ
ActivationQuant分别由`kernel_qgmm_mx.h`和`kernel_qgmm_mx_activation_quant.h`
独立实现，不通过共享Kernel基类耦合。普通QGMM的默认覆盖模式仅使用AIC；
`KernelGroupedMmadWithScaleMxActivationQuant`启用AIC:AIV = 1:2的融合后处理路径。
普通QGMM通过`BlockEpilogue`类型选择覆盖输出或FP32原地累加，
两种模式共用group list解析、Group偏移、Tensor组装和BlockMmad调用。
普通QGMM Kernel自己完成group list解析、Group偏移和Tensor组装；GMMAQ路径额外使用
Scheduler的MX group/block偏移接口完成AIC/AIV协同。

**实现框架参考**：[Kernel公共框架](./kernel.md)

## 特殊约束

### 计算模式

普通QGMM的覆盖模式和`AtomicAdd_=true`模式仅使用AIC，`BlockEpilogueInplaceAdd`模式使用AIC:AIV = 1:1。
ActivationQuant标签由AIC将float L0C写入UB，两个AIV执行GeluTanh与MXFP8/MXFP4
在线量化，并通过跨核flag串行复用UB。

### Block依赖

通常与`BlockMmad<GroupedMatmulWithScaleMx<...>, ...>`搭配使用。

### 调度器限制

使用`BlockSchedulerGmmSwatWithTailSplit`负责grouped matmul的单核block分发和tail split。
ActivationQuant标签保持原融合核语义，不对最后一组启用tail split，避免64元素MX scale
组被更小N子块重叠写入。

### Scale类型

ScaleA/ScaleB分别由A/B类型决定：MXFP4/MXFP8使用`fp8_e8m0_t`，每K64使用两个scale；
HiF4使用32位`AscendC::hif4_scale`，每K64使用一个scale。

### Dtype / Format静态校验

Kernel编译期通过`static_assert`校验模板组合：

- 默认覆盖模式下，`AType` / `BType`支持同位宽的MXFP8组合（`fp8_e4m3fn_t`、`fp8_e5m2_t`）、MXFP4组合（`fp4x2_e2m1_t`、`fp4x2_e1m2_t`）、HiF4×HiF4组合，以及`AType=fp8_e4m3fn_t`、`BType=fp4x2_e2m1_t`或`hifloat4x2_t`的MXA8W4 / MxA8HiF4组合。
- `CType`支持`half`、`bfloat16_t`、`float`；同位宽MXFP8/MXFP4、HiF4×HiF4组合及原地累加模式的`BiasType`为`float`，覆盖模式MXA8W4 / MxA8HiF4组合的`BiasType`支持`half`、`bfloat16_t`、`float`。
- `LayoutA`仅支持`nd_ext_layout_ptn`、`dn_ext_layout_ptn`。
- `LayoutB`仅支持`nd_ext_layout_ptn`、`dn_ext_layout_ptn`、`nz_layout_ptn`、`zn_layout_ptn`。
- `LayoutC` / `LayoutBias`支持ND类布局，不支持`nz_layout_ptn`、`zn_layout_ptn`。

HiF4类型及原生MXA8W4覆盖路径仅支持9201/9202架构。MXA8W4 / MxA8HiF4覆盖路径要求以下布局：

- `LayoutA`为`nd_ext_layout_ptn`，对应非转置ND A。
- `LayoutB`为`zn_layout_ptn`，对应转置FRACTAL_NZ B。
- `LayoutScaleB`为`scaleb_dn_layout_ptn`，对应DN ScaleB；MXA8W4使用E8M0，MxA8HiF4使用`hif4_scale`。

NZ权重的组间偏移按B的位宽与C0计算，FP4/HiF4按每字节两个元素换算地址偏移。

### 原地累加模式

`BlockEpilogueEmpty`搭配默认的`AtomicAdd_=false`选择覆盖输出，搭配`AtomicAdd_=true`选择Fixpipe原子累加。
`Blaze::Epilogue::Block::BlockEpilogueInplaceAdd`用于FP8 × FP4/HiFloat4，并按组K长度选择累加路径。
`GroupedMatmulWithScaleMx`的第五个模板参数`SplitOutput_`默认为`false`，用于选择普通MX GMM的N拆分输出优化。
启用时仅在非原子覆盖输出且满足[BlockMmad的N拆分输出约束](../block/block_mmad_qgmm_mx.md#n拆分输出)的情况下，
将当前256列N tile拆为两个128列面板。其他情况沿用原有计算和输出路径。
BlockMmad根据输出Tensor的GM/UB位置和单输出/双UB输出接口选择搬运路径。

#### FP8 × FP4/HiFloat4

原地累加执行`C[g] += MatmulMx(A[g], B[g], ScaleA[g], ScaleB[g])`，约束如下：

- A为`fp8_e4m3fn_t`，B为`fp4x2_e2m1_t`或`hifloat4x2_t`，C为`float`。
- A/B/C布局分别为`dn_ext_layout_ptn` / `nd_ext_layout_ptn` / `nd_ext_layout_ptn`。
- `BlockEpilogue`使用`BlockEpilogueInplaceAdd`，`isBias=0`，`singleW=1`。
- 沿K轴分组，各组共享M/N；`groupListType`只使用OFFSET（0）或LENGTH（1）。
- N和`baseN`为64的整数倍；M、总K和各组K长度可以带尾部。
- C按`[groupNum, M, N]`连续存储，调用前包含待累加的初值，零长度组不修改输出。
- 地址有效性、group list和tiling合法性由调用方保证；Kernel不集中检查参数。

输入连续存储的形状为：

| 数据 | 类型 | GM形状 |
|------|------|------|
| A | FP8 E4M3 | `[K, M]`，逻辑形状为`[M, K]` |
| B | FP4 E2M1 / HiFloat4 | `[K, N]`，每字节打包两个4-bit元素 |
| ScaleA | `fp8_e8m0_t` | `[K / 64 + groupNum, M, 2]` |
| ScaleB（FP4 E2M1） | `fp8_e8m0_t` | `[K / 64 + groupNum, N, 2]` |
| ScaleB（HiFloat4） | `AscendC::hif4_scale` | `[K / 64 + groupNum, N, 1]`，每项为32位 |

表中`K / 64`为整数除法，第`g`组的scale起始行为`floor(groupStartK / 64) + g`。
HiFloat4的GM、L1和L0ScaleB Tensor元素类型均为`hif4_scale`，GM布局的C0为1，
GM K长度和切片偏移按`MxScaleKLen<BType>`的原生scale元素口径计算。
HiFloat4的L1/L0ScaleB使用带`c0_element_half` trait的NN布局，
布局K长度按`MxScaleKLen<BType>`的原生scale元素口径计算，即`ceil(kSpan / 64)`；
其中`kSpan`为对应L1 scale窗口或L0 K分块的长度。
Tensor API根据half-element布局语义，将底层搬运参数换算为E8M0单位，
调用方不应再将布局K长度乘4。普通MXFP4/MXFP8的L1/L0ScaleB仍使用C0为2的NN布局。
L1缓冲字节数仍按原生scale数量乘`sizeof(hif4_scale)`计算。
Scale搬运统一使用`asc::te::copy`，不做FP16数值转换。

选择`BlockEpilogueInplaceAdd`时，`AtomicAdd_`设为`false`。每组按实际K长度选择路径：
`2048 <= groupK <= 16384`使用`L0C -> UB -> Vector Add -> GM`，其余非空组使用
Fixpipe AtomicAdd直接累加到GM；空组保持C不变。UB READY/ACK面板序号仅随UB路径推进。
该Epilogue仅支持9201/9202架构的1:1 MIX，不能以1:2 MIX方式启动。

接口与同步细节见[BlockEpilogueInplaceAdd](../../epilogue/block/block_epilogue_inplace_add.md)。
入口使用`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1)`，在9201上由一个AIC配对一个AIV。
AIC/AIV执行相同的group和tile调度；完整tile仅执行一次MMAD，再沿M轴分面板搬出，
由AIV读取旧C、完成FP32累加并写回。结果面板与旧C使用独立的UB缓冲；
Epilogue析构时由AIC等待结果槽位的最终ACK，最后的GM写回由正常kernel结束机制保证。

`epilogueParams.ubPanelM`指定结果面板行数；默认0时根据`AscendC::TOTAL_UB_SIZE`和
`epilogueParams.baseM/baseN`自动计算，这两个尺寸应与`gmmParams.baseM/baseN`一致。
显式值不得超过`baseM`，且须为旧C暂存缓冲预留空间。Kernel将两个结果UB Tensor
通过`GetAccumulatorTensor({rows, cols, slot})`获取并显式传入BlockMmad和epilogue。
对齐和UB偏移封装在epilogue内；固定使用双缓冲，面板行数取自Tensor shape，
BlockMmad只额外接收起始面板序号。READY/ACK同步跨tile连续。
UB暂存块大小根据剩余容量计算，
调用方需保证两个结果面板和两个旧C暂存块均能装入UB，每块至少一行；
行跨度为`baseN`向上对齐到64个FP32元素。
M/N尾部对齐为`1/64`，不启用最后一组的额外tail split。
共享scale窗口向下对齐为`max(kAL1, kBL1)`的整数倍，至少取一个外层窗口，并以总K为上限；
调用方需按实际窗口预算L1空间。普通覆盖模式保留现有scale窗口和调度行为。

#### MX A8W8和MX A4W4原子累加

- A/B支持MX A8W8或MX A4W4。A为DN，B为ND，Epilogue使用`BlockEpilogueEmpty`。
- 按K分组，组表支持`groupListType = 0`（累计K）和`groupListType = 1`（每组K长度）。ScaleA/ScaleB沿用按K分组的存储约定，scale padding仍按原始组号计算，包含空组。
- 输出为连续FP32 ND `[G, M, N]`，其中`G`为组数，每组更新独立的`[M, N]`切片。调用者必须在启动Kernel前初始化输出，K长度为零的组保留原值。

### SwiGLU MX融合路径约束

`KernelGmmSwiGluMixMx`路径复用QGMM MX的Cube计算并在AIV侧完成SwiGLU与MX输出量化。当前该路径仅支持MXFP8输入：

- `AType` / `BType`仅支持MXFP8（`fp8_e4m3fn_t`、`fp8_e5m2_t`）。
- `CType` / `BiasType`仅支持`float`。
- `LayoutA`仅支持`nd_ext_layout_ptn`。
- `LayoutB`支持`nd_ext_layout_ptn`、`dn_ext_layout_ptn`、`nz_layout_ptn`、`zn_layout_ptn`。
- `LayoutC` / `LayoutBias`支持ND类布局，不支持`nz_layout_ptn`、`zn_layout_ptn`。

完整的双N半区、NZ/ZN双源搬运、shape、mode和空指针契约见
[Kernel QGMM SwiGLU MX](./kernel_qgmm_swiglu_mx.md)。

## 特殊类型别名

| 别名 | 含义 |
|------|------|
| `ProblemShape` | 整体问题规模 |
| `SchedulerProblemShape` | scheduler使用的当前group问题规模 |
| `BlockShape` | 单核block形状 |
| `SchedulerBlockShape` | scheduler返回的单核基本块大小与tail split偏移 |
| `BlockCoord` | block坐标 |

## 特殊数据结构

### GMMTiling

```cpp
struct GMMTiling {
    uint32_t groupNum;
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t kAL1;
    uint32_t kBL1;
    uint32_t scaleKAL1;
    uint32_t scaleKBL1;
    uint8_t isBias;
    uint8_t dbL0C;
    uint8_t l1BufferStage;
    int8_t groupType;
    uint8_t groupListType;
    uint8_t singleW;
    uint8_t singleBias{1};
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `groupNum` | group数量 |
| `m/n/k` | 初始问题规模 |
| `baseM/baseN/baseK` | 基础block/L0 tile大小 |
| `kAL1/kBL1` | A/B的L1 K轴切分 |
| `scaleKAL1/scaleKBL1` | ScaleA/ScaleB的L1 K轴切分tiling字段；在MX量化中两者必须一致，并作为BlockMmad的共享`scaleKL1` |
| `isBias` | 是否启用bias；原地累加模式必须为0 |
| `dbL0C` | L0C双缓冲模式；当前仅值`2`启用，其余值均视为禁用 |
| `l1BufferStage` | A/B的L1缓冲级数；`3`启用三缓冲，其他值按双缓冲处理 |
| `groupType` | GMM tiling兼容保留字段；当前kernel未读取该字段，split方向由`LayoutA`对应的`TRANS_A`编译期路径决定（`!TRANS_A`按M，`TRANS_A`按K） |
| `groupListType` | offset、length或sparse |
| `singleW` | `1`表示权重/权重scale是单个连续Tensor；`0`表示按TensorList逐group解引用 |
| `singleBias` | 标准MX路径中，默认`1`表示连续bias；`0`表示`biasGmAddr`是按expert索引读取的TensorList描述符。二级量化路径使用连续bias |

`kAL1/kBL1/scaleKAL1/scaleKBL1`需满足BlockMmad的L1参数约束：`kAL1`与`kBL1`的较大值作为外层K窗口，较大值需为较小值的整数倍；tiling需传入一致的`scaleKAL1`和`scaleKBL1`。普通覆盖模式要求该值不小于外层窗口且为其整数倍，并直接用作`scaleKL1`；原地累加模式按前述规则对齐共享窗口。

A/B、ScaleA/ScaleB和bias的L1缓冲区需满足容量要求，且各区域互不重叠。
当单个tile占用完整L0C容量时，`dbL0C`应设置为`1`，使用单缓冲。

### Params

```cpp
struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    BlockEpilogueParams epilogueParams;
    GM_ADDR groupListGmAddr;
    GMMTiling gmmParams;
};
```

## 特殊成员方法

### operator() 函数

```cpp
__aicore__ inline void operator()(const Params& params)
```

功能：

- 作为kernel入口，内部调用`Run(params)`

### Init函数

```cpp
__aicore__ inline void Init(const Params& params)
```

功能：

- 初始化GM基地址
- 读取grouped matmul tiling参数
- 构造首个group的`problemShape_`

### Run函数

```cpp
__aicore__ inline void Run(const Params& params)
```

功能：

- 遍历所有group
- 逐group更新`m/n/k`
- 逐group更新地址偏移
- 调用scheduler和BlockMmad完成单核block级计算

### SetMNK函数

```cpp
__aicore__ inline void SetMNK(uint32_t groupIdx)
```

功能：

- 从group list中提取当前组切分值
- 当前QGMM MX scalar路径按`LayoutA`对应的`TRANS_A`编译期路径更新当前组的`problemShape_`；`groupType`在当前kernel中未参与该判断

### Scheduler的UpdateMxGroup/GetNextMxBlock接口

```cpp
__aicore__ inline void UpdateMxGroup(const MxGroupParams& params)
__aicore__ inline bool GetNextMxBlock(MxBlockInfo& blockInfo)
```

功能：

- 仅供GMMAQ ActivationQuant Kernel使用
- 调度器根据当前group形状计算A/B/ScaleA/ScaleB/Bias/输出基础偏移
- 调度器返回block形状、输入slice坐标及输出/输出scale偏移

### ProcessSingleGroup函数

```cpp
template <bool isLastGroupAndNeedSplit>
__aicore__ inline void ProcessSingleGroup(BlockScheduler& scheduler, uint32_t groupIdx)
```

功能：

- 普通QGMM：Kernel根据Scheduler的通用block坐标和自身计算的Group偏移构造GM Tensor，直接交给`BlockMmad`
- GMMAQ：Kernel使用Scheduler的MX group/block信息，AIC将结果写UB，AIV执行Epilogue

## 调用示例

### 组件组装

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
// 默认覆盖模式；原有调用无需添加输出模式参数。
using DispatchPolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<0>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;

using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using QgmmKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

原地累加使用以下组件组合：

```cpp
#include "blaze/epilogue/block/block_epilogue_inplace_add.h"

using InplacePolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<0>;
using InplaceBlockMmad = Blaze::Gemm::Block::BlockMmad<
    InplacePolicy, fp8_e4m3fn_t, asc::te::dn_ext_layout_ptn,
    fp4x2_e2m1_t, asc::te::nd_ext_layout_ptn, float, asc::te::nd_ext_layout_ptn,
    float, asc::te::nd_ext_layout_ptn>;
using InplaceKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, InplaceBlockMmad, Blaze::Epilogue::Block::BlockEpilogueInplaceAdd, BlockScheduler>;

InplaceKernel::Params inplaceParams = {
    {m, n, k, 0},
    {aGmAddr, bGmAddr, cGmAddr, nullptr, scaleAGmAddr, scaleBGmAddr},
    {},
    groupListGmAddr,
    {groupNum, m, n, k, baseM, baseN, baseK, kAL1, kBL1,
     scaleKAL1, scaleKBL1, 0, dbL0C, l1BufferStage, 2, groupListType, 1}
};
inplaceParams.epilogueParams = {baseM, baseN, 64}; // 面板行数设为 0 时自动规划。
// 在 __global__ __aicore__ 入口中声明混合任务类型。
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
InplaceKernel inplaceKernel;
inplaceKernel(inplaceParams);
```

HiFloat4输入将B类型替换为`hifloat4x2_t`，同时提供对应的`hif4_scale`数据。
`groupType=2`表达K分组，实际split方向仍由DN A的布局路径选择。

### 参数准备

```cpp
using Params = typename QgmmKernel::Params;

Params params = {
    {m, n, k, 0},
    {aGmAddr, bGmAddr, cGmAddr, biasGmAddr, scaleAGmAddr, scaleBGmAddr},
    {},
    groupListGmAddr,
    {groupNum, m, n, k, baseM, baseN, baseK, kAL1, kBL1, scaleKAL1, scaleKBL1,
     isBias, dbL0C, l1BufferStage, groupType, groupListType, singleW}
};
```

### Kernel执行

```cpp
QgmmKernel kernel;
kernel(params);
```

### MX A8W8原子累加示例

以下示例使用MXFP8 E4M3输入、连续存放的B和ScaleB，以及按组长度编码的INT64组表。调用前将初始YRef写入`yRefGmAddr`指向的FP32 GM缓冲区。

```cpp
using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using LayoutA = asc::te::dn_ext_layout_ptn;
using LayoutND = asc::te::nd_ext_layout_ptn;
using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<Blaze::Gemm::NONE_FULL_LOAD_MODE, true>;
using Mmad = Blaze::Gemm::Block::BlockMmad<
    Policy, fp8_e4m3fn_t, LayoutA, fp8_e4m3fn_t, LayoutND, float, LayoutND, float, LayoutND>;
using Epilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Epilogue, Scheduler>;

constexpr uint8_t NO_BIAS = 0;
constexpr uint8_t DOUBLE_BUFFER = Blaze::Gemm::DOUBLE_BUFFER_COUNT;
constexpr int8_t GROUP_TYPE_K = 2;
constexpr uint8_t GROUP_LIST_LENGTH = 1;
constexpr uint8_t SINGLE_WEIGHT = 1;
Kernel::Params params{};
params.problemShape = {m, n, k, 0};
params.mmadParams.aGmAddr = aGmAddr;
params.mmadParams.bGmAddr = bGmAddr;
params.mmadParams.cGmAddr = yRefGmAddr;
params.mmadParams.scaleAGmAddr = scaleAGmAddr;
params.mmadParams.scaleBGmAddr = scaleBGmAddr;
params.groupListGmAddr = groupListGmAddr;
params.gmmParams = {groupNum, m, n, k, baseM, baseN, baseK, kAL1, kBL1,
                    scaleKL1, scaleKL1, NO_BIAS, DOUBLE_BUFFER, DOUBLE_BUFFER,
                    GROUP_TYPE_K, GROUP_LIST_LENGTH, SINGLE_WEIGHT};

Kernel kernel;
kernel(params);
```

## 调度流程

```text
读取首组 tiling
    -> 初始化 block scheduler
    -> 遍历 group
    -> 更新当前组的 m/n/k
    -> 更新 A/B/Scale/Bias/C 偏移（普通 QGMM 在 Kernel 内完成；GMMAQ 由 MX Scheduler 辅助完成）
    -> scheduler 分发单核 block
    -> BlockMmad 在单核 block 内执行 L0 tile 计算
    -> 普通覆盖模式的末组按调度条件执行 tail split，原地累加模式沿用基础 tile 分配
    -> 原地累加模式按所选路径使用 Fixpipe 原子写回或 AIV UB 加法及 GM 写回
```

使用`AtomicAdd_=true`时，AIC在遍历组表前调用`SetAtomicAdd<float>()`，全部组处理结束后调用`SetAtomicNone()`。

## 适用场景

- MX量化grouped matmul
- group间`m`或`k`动态变化
- 需要sparse group list / tail split的grouped matmul场景
- 需要将各K分组的结果累加到FP32 YRef的场景

## 双级MXFP4策略

`GroupedMatmulWithScaleMx<0,false,KernelGroupedMmadWithDualLevelScaleMx>`使用同一个
`GemmUniversal`，与`BlockEpilogueDualLevelScale`组合执行。该策略要求X为E2M1 ND，
weight为E2M1 NZ/ZN，沿M分组，level1 scale为ND，输出为FP16/BF16。
Host在生成tiling前校验逻辑K和level0段长。调用方须保证K大于2且为偶数，并将`baseK`、`kAL1`和`kBL1`都设为level0段长，将`scaleKAL1`和`scaleKBL1`设为同一个level1 scale L1 K窗口。Kernel在初始化跨核同步前校验L1条带等于level0段长、段长满足MX对齐及L0缓冲区容量约束，且scale窗口长度是段长的正整数倍。
Kernel由`gmmParams.k`和`gmmParams.baseK`计算包含尾段的段数，用于level0 scale偏移和AIV侧的Epilogue初始化。在AIC侧向BlockMmad传入逻辑K长度和完整K段长度。二级量化调用方在`epilogueParams`中提供两路level0 scale地址，在`mmadParams`中提供bias和输出地址。Kernel使用这四个地址、基本块配置和段数构造Epilogue的初始化参数。
Kernel将BlockMmad的L0基本块行列上限和行对齐作为Epilogue `Init`的模板参数，使AIC的UB写入视图和AIV的读取布局使用同一份定义。
Kernel将`DOUBLE_BUFFER_COUNT`传给Epilogue初始化，并用同一数量校验UB视图数组。私有嵌套类`DualLevelPartialChannel`按该数量管理连续序号、初始credit与最终drain。
在AIC从Epilogue的`GetAccumulatorTensor`获取UB接收Tensor视图数组并传给MMAD的`operator()`，
在AIV调用Epilogue的`operator()`。BlockMmad和Epilogue通过模板参数使用通道，不包含Kernel头文件。
单块内的微块遍历器`DualLevelPartialTiles`同样为Kernel私有嵌套类。Kernel在
BlockMmad和Epilogue的`operator()<PartialTiles_>`中显式指定相同类型，统一生产与消费顺序，
不将单块内部的微块遍历纳入BlockScheduler的多核任务分配职责。
两侧共享partial微块遍历规则；AIV不经过MMAD的L1/L0循环。
Kernel将专家与全局输出坐标转换为当前块的两侧level0 scale、bias和输出偏移。
Epilogue管理partial布局，通道管理ready/credit。

level1 E8M0 scale每32 K生效。每个level0 K段产生的FP32 partial在epilogue中应用两侧
level0 FP32 scale后跨段累加，最后加可选bias并转换输出。
`groupListType`支持0（结束位置）、1（行数）和2（专家编号/行数）；type = 2的
输入形状为`(E,2)`。调用方须保证专家编号有效、各组行数非负且总和等于M。
非零行组在前，零行组在后，两类分组内部均按专家编号递增排列。
普通MX策略保持AIC执行和原有调用接口。
完整组件约束见[双级epilogue](../../epilogue/block/block_epilogue_dual_level_scale.md)，
组装示例见[dual_level_grouped_matmul](../../../../examples/acl/grouped_matmul/dual_level_grouped_matmul/README.md)。
