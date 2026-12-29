# kernel_wqgmm_mix_weight_prologue

## 功能说明

[kernel_wqgmm_mix_weight_prologue.h](../../../../include/blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h)
提供arch35 MX A8W4 Grouped Matmul的通用Kernel编排。AIV将packed FP4 Weight
转换并搬入共享L1，AIC使用FP8 E4M3激活和E8M0 ScaleA/ScaleB完成MX MMAD，
并将结果写为FP16或BF16。

Kernel层拥有group/block调度、AIV Prologue、AIC MMAD调用和同步生命周期；算子侧负责
选择具体数据类型、Layout、BlockMmad、BlockScheduler、BlockPrologue，并把host tiling
映射到各级Params。ops-tensor不提供算子专用tiling DTO或一键运行适配函数。

该Kernel支持：

- Weight为packed FP4 E2M1或E1M2；
- 输出和可选Bias为FP16或BF16；
- groupListType为0（累计Offset）、1（当前组Count）或2（Sparse）；
- 连续多expert Weight或每expert一个Tensor的TensorList；
- N方向main、first-tail、second-tail三段调度。

## MX Pipeline策略约束

优化路径通过`Blaze::Gemm::Kernel::GemmUniversal`特化进入，复用现有
`KernelWqgmmMxMix`调度标记。第三个模板参数只表示Epilogue；权重Prologue
由BlockMmad推导，Scheduler由调用方包含对应头文件并显式传入。

`GroupedMatmulWithWeightQuantMxPipeline<Mode, SMS>`
继承已有权重前处理策略，提供模式、TensorList语义、权重槽数、scale槽数和scale K窗口。
权重槽数、scale槽数和窗口大小由Mode推导，不再提供额外模板参数。
BlockMmad与Prologue共用同一DispatchPolicy，物理地址由Block层内部配置管理。
Prologue通过BlockMmad模板入参取得`BlockMmad::PipelineConfig`中的BL1地址与步长，
不再在Kernel层维护另一套分区，也不增加运行时地址数组的构造或传递。

N-resplit调度实现位于`blaze/gemm/block/block_scheduler_wqgmm_n_resplit.h`，
旧Kernel限定名的兼容别名也放在该文件。Kernel不包含或绑定具体调度器。

L1Storage统一管理权重、bias、激活和scale，不再维护单独的WeightL1Storage。
存量实现和流水特化共用的存储与scale搬运保留在已有BlockMmad头文件内部，
删除独立的common头文件；`block_mmad.h`统一包含各个特化，文件末尾不追加include。
Tensor构造直接使用TensorAPI的make_tensor、make_mem_ptr和布局接口，不新增仅本组件使用的公共封装。
计算和搬运处直接调用TensorAPI，不额外封装只转调一次的MMAD、copy和参数赋值函数。

优化入口的类型组合为：

```cpp
#include "blaze/gemm/block/block_scheduler_wqgmm_n_resplit.h"
#include "blaze/gemm/kernel/kernel_universal.h"
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, Blaze::Epilogue::Block::BlockEpilogueEmpty, BlockScheduler>;
```

## 公共接口

```cpp
#include "blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h"

using KernelImpl = Blaze::Gemm::Kernel::GmmWeightQuantMxKernel<
    ProblemShape, BlockMmad, BlockScheduler, void, BlockPrologue,
    IsSingleMultiSingle>;

KernelImpl kernel;
kernel(params);
```

模板参数：

| 参数 | 说明 |
| :--- | :--- |
| ProblemShape | 四维shape，依次保存占位M、K、N、groupNum |
| BlockMmad | `GroupedMatmulWithWeightQuantMx`策略下的共享MX Weight-Prologue Block MMAD特化 |
| BlockScheduler | Kernel层N-resplit调度器 |
| BlockEpilogue | 当前路径保留为void |
| BlockPrologue | Kernel层FP4→FP8、ScaleB、Bias前处理 |
| IsSingleMultiSingle | false表示连续Weight；true表示TensorList |

Kernel Params包含ProblemShape、BlockMmad/BlockScheduler/BlockPrologue Params、groupList地址、
groupListType、hasBias和bias地址。具体Params的值必须由算子仓根据自己的tiling contract组装。

注意：GroupedMatmul算子侧singleWeight与模板布尔值语义相反。singleWeight = true使用连续存储并
实例化IsSingleMultiSingle = false；singleWeight = false使用TensorList并实例化
IsSingleMultiSingle = true。

## 输入、输出与布局

| 参数 | 类型与布局 | 逻辑shape | 地址语义 |
| :--- | :--- | :--- | :--- |
| x | fp8_e4m3fn_t，ND | [totalM, K] | 所有expert沿M连续拼接 |
| weight | packed FP4，ZN | 每expert [K, N] | 连续数据首地址或TensorList描述符 |
| xScale | fp8_e8m0_t，ScaleA ND | [totalM, ceil(K/64)*2] | 与x的M顺序一致 |
| weightScale | fp8_e8m0_t，ScaleB DN | 每expert [ceil(K/64)*2, N] | 连续数据首地址或TensorList描述符 |
| bias | FP16/BF16，ND | 每expert [N] | hasBias = 0时可为空；否则与Weight使用相同存储模式 |
| groupList | int64_t，ND | grouplisttype 0/1：[groupNum]；grouplisttype 2：[groupNum, 2] | 原始数组地址，不是TensorList |
| y | FP16/BF16，ND | [totalM, N] | 所有expert沿M连续拼接 |

每个字节承载两个FP4元素。连续存储模式下，双AIV的相邻expert Weight字节步长为
`K*N/2`。单AIV使用紧凑NZ C0 = 32权重，字节步长为`Align16(N)*Align32(K)/2`。
两种路径的ScaleB元素步长均为`N*ceil(K/64)*2`，Bias元素步长均为`N`。

TensorList描述符须覆盖groupNum项。Weight、ScaleB和非空Bias使用相同的expert顺序。

## groupList与调度约束

groupListType = 0时，第i项为前i+1个expert的累计M；序列须非递减，最后一项等于
totalM。groupListType = 1时，第i项为该expert的M count；所有值之和等于totalM。
两种模式都允许值为0的空expert。

当groupListType为2时，groupList的shape为`[E, 2]`，E为分组数（groupNum），
数据排布为`[[groupIdx0, groupSize0], [groupIdx1, groupSize1], ...]`。
其中，groupIdx表示分组索引，groupSize表示M轴上每组的大小，groupList中所有数值均须非负。
groupSize非零的分组按groupIdx升序排列在前，groupSize为零的分组按groupIdx升序排列在后。
例如，`[[1, 7], [3, 10], [0, 0], [2, 0]]`。

N三段block必须无遗漏覆盖N。Kernel对每个expert按baseM继续切M，并在逻辑Cube core
间轮转起始block，保持跨expert的负载均衡。AIC和AIV使用同一调度器实例语义。

## 调用约束

- Ascend 950（DAV_3510）的双AIV路径使用`KERNEL_TYPE_MIX_AIC_1_2`。
- Ascend 960（DAV_9201）的紧凑NZ C0 = 32单AIV路径使用`KERNEL_TYPE_MIX_AIC_1_1`。
- 所有expert共用K、N、WeightType和输出类型；
- hasBias必须与bias地址是否有效一致；
- packed FP4和FP8 UB布局必须按Align16(N) 建立物理尾块，不能按N/8独立分裂；
- BlockMmad和BlockPrologue必须使用同一编译期grouped schedule policy和ready/free协议。

## BlockMmad参数和K流水

BlockMmad的接口见[MX Weight-Prologue文档](../block/block_mmad_weight_prologue_mx.md)。
算子或example通过以下字段指定A、ScaleA、ScaleB、Bias和C的地址：

```cpp
typename BlockMmad::Params mmParams{};
mmParams.aGmAddr = xAddr;
mmParams.scaleAGmAddr = perTokenScale;
mmParams.scaleBGmAddr = scaleBAddr;
mmParams.biasGmAddr = biasAddr;
mmParams.cGmAddr = yAddr;
```

Kernel负责BlockMmad的完整构造参数，包括GM地址、L1分区、缓冲容量及同步配置。
AIC计算实例通过带参构造函数初始化；每个tile的ka/kb/k0由Kernel根据实际M/N和缓冲容量确定。
AIC使用ka/kb/k0执行计算，AIV prologue使用相同分块规则确定的kb转换Weight和ScaleB并写入L1。
AIC在ka窗口内跨kb块复用A，每个kb块完成后释放B槽位，
并在ka窗口结束后切换A槽位。
AIC与AIV使用同一份L1地址配置，动态K的物理容量约束取自该配置中的A缓冲容量。
地址配置的生命周期覆盖AIV prologue的执行过程；ready/free标志遵循配套协作协议。

### 动态K分块选择

Kernel私有方法`CalcDynamicKBlock`根据当前tile的M/N和缓冲容量选择ka/kb/k0，
BlockMmad根据传入的分块执行计算。以下为Kernel内部调用示意：

```cpp
uint64_t kaL1Size = 0;
uint64_t kbL1Size = 0;
uint64_t l0KSize = 0;
CalcDynamicKBlock(mL1Size, nL1Size, kaL1Size, kbL1Size, l0KSize);
blockMmad(tensorBlockAGm, tensorBlockScaleAGm, tensorScaleBGm, tensorBlockCGm,
          kaL1Size, kbL1Size, l0KSize);
```

GMM以当前scheduler tile的实际M/N选择K分块：M ≤ 160且N ≤ 128时kb = 512，否则kb = 256；
M ≤ 128且N ≤ 128时k0 = 256，否则k0 = 128。ka是kb的整数倍，按N与Align16(M) 的比例选择复用深度，
同时按`sizeof(AType)`将模型容量与实际A buffer容量换算为元素数，取两者允许的最小复用深度；
模型容量为80KiB，实际容量为128 KiB减去可选bias的4KiB。
A的槽位独立于B槽位，在同一ka窗口内跨多个kb块复用。
ScaleA使用独立的Scale窗口，窗口长度为4096个K元素，不随ka窗口切换。
AIV使用同一辅助函数计算kb，确保producer和consumer的K序列一致。

复用深度按如下公式计算，其中M/N是当前非空tile的实际尺寸，配套scheduler保证M/N ≤ 256：

```text
alignedM = Align16(M)
depth = max(1, CeilDiv(N, 2 * alignedM))
modelMaxDepth = (80 * 1024 / sizeof(AType)) / (alignedM * kb)
actualMaxDepth = ((128 * 1024 - (hasBias ? 4 * 1024 : 0)) / sizeof(AType)) / (alignedM * kb)
maxDepth = max(1, min(modelMaxDepth, actualMaxDepth))  // 整数除法
ka = min(depth, maxDepth) * kb
```

例如M = 16、N = 256时，kb = 256、k0 = 128、ka = 2048；同一A窗口可供8个B块使用。
每个B块完成后释放自己的槽位，A槽位在ka窗口结束后切换。Scale窗口独立推进，GMM的窗口长度为4096。

## 仓内验证

[grouped_matmul_mx_a8w4 example](../../../../examples/acl/grouped_matmul/grouped_matmul_mx_a8w4/README.md)
使用example-local适配代码直接实例化通用Kernel，保留确定性数据生成、NPU执行和原精度阈值。
Transformer的生产适配和host tiling映射位于ops-transformer的
`gmm_weight_quant_tensor_api_mx_kernel.h`。

## V3 A8W4 SwiGLU后处理分支

### 融合计算与入口

`GmmWeightQuantMxKernel`在同一个模板类内，根据是否配置Epilogue，通过`if constexpr`选择`RunGm`或`RunEpilogue`，不再单独定义后处理类特化。非空Epilogue分支将MX A8W4 Grouped Matmul、mode 2 SwiGLU、可选expert smooth和MXFP8量化组装为TensorAPI Kernel，Ascend 950的AIC:AIV = 1:2，DAV9201使用1:1。中间矩阵结果由Fixpipe从L0C写入UB，不落GM。

`Params`按编译期配置选择原GM参数或UB后处理参数，调用方仍通过`Kernel::Params`和`operator()`传入参数；分支专用成员也按编译期配置选择。

原GM入口按参数准备、Cube/Vector分组和tile执行拆分，专家输入地址共用`GetGmExpertAddress`处理TensorList与连续存储两种形式。Prologue构造和阶段恢复共用`ResumeVectorState`初始化事件，事件顺序不变。

```cpp
using Prologue = Blaze::Gemm::Kernel::GroupedWeightPrologueMx<
    fp8_e4m3fn_t, fp4x2_e2m1_t, bfloat16_t, true>;
using Epilogue = Blaze::Epilogue::Block::BlockEpilogueSwigluMxQuant<
    fp8_e4m3fn_t, float, fp8_e8m0_t, false, true, true>;
using Kernel = Blaze::Gemm::Kernel::GmmWeightQuantMxKernel<asc::te::shape<int64_t, int64_t, int64_t, int64_t>, BlockMmad, Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit, Epilogue, Prologue, true>;
```

`BlockMmad`采用专用的`GroupedMatmulSwigluWithWeightQuantMx`策略，提供`ComputeContinuousToL0c`和`CopyContinuousResultToUb`。Prologue的第四个模板参数`V3A8w4Fast`开启V3 A8W4路径，默认构造函数复用同一套L1参数和事件初始化。旧GMM调用仍使用三个模板参数，并通过MMAD参数构造Prologue。Epilogue的最后一个模板参数继续显式开启V3 A8W4路径。

ScaleA/ScaleB的L1→L0搬运和MMAD参数更新复用`gemm/tile/compute.h`中的公共实现，纯GMM/QBMM与融合块共用这部分代码。融合分支保留成对权重同步、持续L0C结果和延迟Fixpipe输出；原GM输出入口继续保留在同一个Block类中，由GM策略使用。

当前进一步共用A/B描述符、矩阵切片搬运、scale读取和MMAD发射。L1物理分区统一引用
`MxWeightQuantGmmL1Layout`。`ReadMxGroupRows`为原GMM与融合路径共用的groupList解析，
保留累计偏移、逐专家计数及原GMM的稀疏分组语义；融合入口仍只接受type 0/1。
两处Prologue到Epilogue的阶段交接统一由`ConsumePrevious`执行。
`RunContinuousPairRange`只接收实际使用的weight和分块参数，不再构造或传递未使用的scale/bias描述符。

复用`BlockSchedulerGmmSwatWithTailSplit`分配任务，并按expert的实际M进行BalanceM。基本分块上限为M = 256、半宽N = 128，半宽N尾块为64。

### 支持范围

- X为FP8 E4M3 ND，Weight为FP4 E2M1 FRACTAL_NZ；X不转置，Weight仅支持转置ZN视图，ScaleB为ScaleB-DN。
- FP4源存储C0 = 64，转换后按FP8计算布局使用C0 = 32。所有expert权重在一个连续缓冲中。
- K和完整N按128对齐；M支持非对齐及零token expert。
- `groupListType=0/1`分别表示累计偏移和逐expert计数。
- mode 2，`scaleAlg=0/1`；无GMM bias，`gluBias`为激活公式的标量偏置。
- 输出为FP8 E4M3，输出scale为E8M0；可选smooth为FP32 `[E,N/2]`。

### 调用顺序

调用方填充`Kernel::Params`的输入地址、M/N/K、expert数量、groupList类型、scheduler及epilogue参数，然后调用`kernel(params)`。

1. AIC创建MMAD对象，AIV创建Prologue和Epilogue对象；这些对象在整次Kernel调用期间复用。
2. Scheduler依次分配expert和tile，按当前expert的M调整M分块。
3. `RunContinuousPairRange`分别读取激活分支与gate分支权重，一个VF调用内完成两段FP4→FP8转换，再写入配套L1区域；不再保留旧concat拼接搬运的分支和状态。
4. AIC直接将weightScale搬入L1，复用A/xScale的K遍历，执行MMAD，结果保留在L0C。
5. AIC等待输入UB可复用，随后Fixpipe输出到AIV的UB；AIV处理SwiGLU、smooth及MX量化。

前一tile的输出处理与下一tile的权重阶段按显式握手交接，不能删除`FinalizeVectorCompute → epilogue → ResumeVectorState`顺序。

### 数值顺序

```text
left  = converted_left_result  * inputScale
right = converted_right_result * inputScale
a     = min(left, clampLimit)
out   = a / (1 + exp(-gluAlpha * a))
out   = out * (clip(right, -clampLimit, clampLimit) + gluBias)
out   = out * smoothScale[expert, channel]  // smooth为空时略过
v     = BF16_RNE(out)
y, yScale = MxQuant(v, scaleAlg)
```

Kernel把局部epilogue参数的`inputScale`设为64，恢复FP4转换的数值比例。smooth乘法在FP32激活之后、BF16舍入之前。调用方的原始参数不会被改写。

### 缓冲与同步

950的权重输入区为64KiB、转换输出区为128KiB，Epilogue的FP32输入从64 KiB开始，按阶段复用权重暂存区。量化输出和打包scale使用独立双缓冲，smooth行位于246KiB，总地址范围不超过248KiB。DAV9201的fast后处理使用256行整tile布局，FP32输入从0开始，FP8输出从325KiB、打包scale从357KiB、smooth从365 KiB开始，单输出缓冲容量上限为376KiB。完整区域划分见[SwiGLU MX Epilogue](../../epilogue/block/block_epilogue_swiglu_mx_quant.md#资源与校验边界)。

- K循环内使用L1双缓冲和AIC/AIV生产消费通知。
- SwiGLU结果就绪通知使用`Sync::SYNC_MODE_INTRA`(mode 4) 的`Sync::MIX_AIC_SYNC_AIV_FLAG`(0)；输入UB可复用通知使用`Sync::MIX_AIV_SYNC_AIC_FLAG`(1)；仅`MIX_CV_RATIO > 1`（如950 1:2）时镜像发送`+16`。
- Epilogue fast路径在950双输出槽使用本地事件5/6，在DAV9201单输出槽仅使用本地事件5（普通MX双输出槽使用事件0/1）。
- 模式和第二颗AIV的flag偏移复用公共sync常量；保留原pipe和等待顺序。

同一expert、同一通道tile的smooth行会被缓存；切换expert或通道后重新搬入。关闭smooth时不搬运该输入。

### 兼容性边界

主线GMM/QBMM的公共MMAD和默认Epilogue路径不因此切换到新快速实现。参数合法性由上层ACLNN/Tiling校验；Kernel为设备侧`void`模板，不返回ACLNN错误码。

### 参数与物理分区职责

优化策略的Params不再传递L1 offsets数组。BlockMmad::MakeL1Offsets根据bias生成内部布局，Prologue获取同一布局规则并持有配置。BlockMmad::MakeParams负责参数驱动模式的切块和容量初始化，Kernel仅传递输入地址与属性。

旧Kernel暂留以兼容V2/V3和路由融合调用，完成调用方迁移后再移除。GemmUniversal特化由kernel_universal.h聚合注册，调用方无需自行寻找特化文件。
