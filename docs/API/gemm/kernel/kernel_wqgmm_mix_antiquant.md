# Kernel WQGMM Mix Antiquant

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_wqgmm_mix_antiquant.h)

## 功能说明

该Kernel完成按行分组的权重反量化矩阵乘：将输入`x`的行分给不同专家，每个专家使用自己的量化权重、反量化参数和可选bias，结果按原来的行顺序写入`y`。

在Ascend 960上，每个矩阵计算核AIC配对一个向量计算核AIV。AIV将权重反量化为FP16或BF16，AIC执行矩阵乘加（MMAD）并写出结果。

本文中，“单单单”指`singleTensor=true`，x、weight、y各由一个Tensor承载；
“多多多”指`singleTensor=false`，x、weight、y各使用包含E个条目的TensorList，每个条目对应一组。

### 维度与计算公式

| 符号 | 含义 |
| --- | --- |
| `E` | 专家数，即分组数 |
| `M` | 输入的总行数，也是输出的总行数 |
| `M_e` | 第e个专家处理的行数，所有`M_e`之和为M |
| `K` | 输入通道数，也是矩阵乘的累加维度。单单单各专家相同，多多多使用各组的K_e |
| `N` | 输出通道数。单单单各专家相同，多多多使用各组的N_e |

令`A`为x的数据类型，`Round_A`表示舍入到该类型。对第e个专家：

```text
w0[k,n] = Cast_A(weight[e,k,n])
w1[k,n] = Round_A(w0[k,n] + offset[e,n])    // 无 offset 时 w1 = w0
w2[k,n] = Round_A(w1[k,n] * scale[e,n])
y_e     = Cast_A(Matmul_FP32(x_e, w2) + bias[e,:])
```

`Matmul_FP32`表示使用FP32累加；bias在该输出块的第一次矩阵乘累加时参与，之后沿K继续累加。无bias时省略bias加法。

## 输入与输出

输入和输出均使用ND格式，即按下表维度顺序连续存储的普通数组。`singleTensor=true`时，x、weight、y各由一个Tensor承载，weight的专家维包含在这个Tensor内。
`singleTensor=false`时，各TensorList包含E个条目，每组x/y为二维`[M_e,K_e]`、`[M_e,N_e]`，
weight为`[K_e,N_e]`或`[N_e,K_e]`，scale/offset/bias为`[N_e]`。各组M/K/N可以不同。
两种模式共用任务调度、反量化和矩阵乘流程。多多多从x/y描述符读取各组逻辑尺寸。

| 参数 | 类型 | 连续存储形状 | 含义 |
| --- | --- | --- | --- |
| x | FP16 / BF16 | `[M,K]` | 各专家的输入行连续拼接 |
| weight | INT4 / INT8 / FP8 E4M3FN / FP8 E5M2 / HiFloat8 | `[E,K,N]`或`[E,N,K]` | 每个专家一份权重，方向见下表 |
| scale | 与x相同 | `[E,N]` | 每专家、每输出通道一个缩放系数 |
| offset | 与x相同 | `[E,N]` | 可选，INT4/INT8权重使用，先加偏移再乘scale |
| bias | FP16 x配FP16；BF16 x配BF16或FP32 | `[E,N]` | 可选，沿该专家的输入行广播 |
| groupList | INT64 | `[E]` | 描述各专家的输入行数 |
| y | 与x相同 | `[M,N]` | 按输入行顺序拼接的输出 |

### 权重方向与存储方式

两个字母依次描述x和weight的矩阵方向：`N`表示不转置，`T`表示转置。本Kernel的x始终不转置，因此有两种权重存储方式：

| 方向 | 每个专家的计算表达式 | weight的连续存储 | 最内层连续维度 | 示例的`trans` |
| --- | --- | --- | --- | --- |
| NN | `x_e × weight_e` | `[E,K,N]` | N | 0 |
| NT | `x_e × weight_eᵀ` | `[E,N,K]` | K | 1 |

反量化参数始终按输出通道n选取。两种方向在数学上都对应一个`[K,N]`逻辑权重矩阵。
例如`K=2,N=3`，逻辑权重为`[[1,2,3],[4,5,6]]`：NN的存储序列为`1,2,3,4,5,6`；NT为`1,4,2,5,3,6`。

BlockMmad的`LayoutB`以`(N,K)`坐标描述权重，与上述数学坐标的顺序不同。组装模板时使用以下映射：

| 方向 | BlockMmad的`LayoutB` | Kernel按`(E,K,N)`构造的Tensor layout |
| --- | --- | --- |
| NN | `dn_ext_layout_ptn` | `nd_ext_layout_ptn` |
| NT | `nd_ext_layout_ptn` | `dn_ext_layout_ptn` |

layout决定对已有存储的访问方式，Kernel不另做一次GM权重转置。

INT4每字节打包两个有符号权重，第一个元素占低4位，第二个占高4位。
例如`0xE3`解包得到`[3,-2]`。NN沿N打包，物理字节形状为`[E,K,N/2]`，N必须为偶数。
NT沿K打包，物理字节形状为`[E,N,K/2]`，K必须为偶数。描述符中的形状使用逻辑元素数。
多多多的每个条目按同一约定独立打包。

### groupList的两种表示

`groupListType=1`使用每组行数（count）；`groupListType=0`使用累计行数（cumsum）。例如三个专家分别处理2、0、3行：

| groupListType | groupList | 输入行分配 |
| --- | --- | --- |
| 1：count | `[2,0,3]` | 专家0处理行0–1；专家1为空；专家2处理行2–4 |
| 0：cumsum | `[2,2,5]` | 与上一行相同 |

上述groupList约定用于`singleTensor=true`。
多多多使用各条目描述符中的M，`groupList`可以为nullptr，`groupListType`不参与分段计算。

count的和、cumsum的最后一项均等于M。cumsum非递减，count非负。空专家不产生计算任务，后续专家仍使用自己的weight、scale和bias。

## 模板组装与参数

Kernel是`GemmUniversal`在`KernelWqgmmMixAntiquant`调度类型下的特化。

| 模板参数 | 本数据流的配置 |
| --- | --- |
| `ProblemShape_` | `BlockSchedulerGmmSwatWithTailSplit::ProblemShape`，保存`(M,N,K,1)` |
| `BlockMmad_` | `MatmulWithWeightAntiquant`对应的[BlockMmad](../block/block_mmad_wqmm_mix_weight_prologue.md) |
| `BlockEpilogue_` | `BlockEpilogueEmpty`；结果转换和写回在BlockMmad中完成 |
| `BlockScheduler_` | [BlockSchedulerGmmSwatWithTailSplit](../block/block_scheduler_gmm_swat_with_tail_split.md)，负责专家内的M/N分块和跨专家任务分配 |

在组装处直接声明`MatmulWithWeightAntiquant<1,256,2,QuantMode::PERCHANNEL_MODE,HasAntiquantOffset_,KernelWqgmmMixAntiquant>`，选择本Kernel的调度类型和单AIV配置。offset布尔参数决定是否执行加法。UB输入/输出槽数统一取`UB_MTE2_BUFFER_NUM=2`，各自独立轮转；BL1使用双槽，AIC复用WQMM的BlockMmad。

### Params

调用接口为`__aicore__ inline void operator()(const Params& params)`。

| 字段 | 类型 | 填写方法 |
| --- | --- | --- |
| problemShape | `ProblemShape` | `(M,N,K,1)`，第四项固定为1；专家数由groupNum单独传入 |
| mmParams | `BlockMmad::Params` | 完整K、bias开关，以及L1/L0的分块尺寸，详见BlockMmad文档 |
| schedulerParams | `BlockScheduler::Params` | `{baseM,baseN}`，与mmParams的M/N基本块一致 |
| x、weight、scale、y | `GM_ADDR` | 单单单为单元素TensorList描述符，多多多为E条目描述符。条目指向对应的数据区 |
| offset、bias | `GM_ADDR` | 启用时列表结构与当前模式一致，未启用时填nullptr |
| groupList | `GM_ADDR` | 单单单使用INT64数组的直接地址，多多多可填nullptr |
| groupNum | `uint32_t` | 专家数E |
| groupListType | `uint32_t` | 单单单使用，0为累计行数，1为每组行数 |
| singleTensor | `bool` | 默认true，使用单单单布局。false使用E条目TensorList，多多多共用同一执行流程 |

单单单模式下TensorList的长度为1，和专家数E是两个不同概念。例如weight的一个列表元素指向完整`[E,K,N]`或`[E,N,K]`数组。Kernel解析描述符后立即构造Tensor，专家和矩阵子块通过`slice`切片选取，随后用`squeeze`移除长度为1的专家维。

### 调用契约

多多多要求所有必需列表及启用的可选列表至少包含E个条目，x/y描述符的公共rank均为2。
Kernel在`GetDesc`读取形状之前检查x/y描述符非空且rank为2；列表实际覆盖E个条目由调用方保证。
各组M应非负，N、K应为正数。M = 0的空组不发出任务；N <= 0或K <= 0仅作为防御路径跳过，不属于受支持的输入配置，输出保持原值。
多多多的`mmParams`和调度基本块按各组最大尺寸配置，每组执行前更新当前K的分块参数。

调用方在启动Kernel前完成参数构造与合法性检查。非空计算的`M、N、K、E`均为正，`problemShape`为`(M,N,K,1)`。分块参数描述最大基本块，尾块的有效尺寸由调度器和K循环取得。

| 项目 | 调用要求 |
| --- | --- |
| K维度 | `mmParams.kSize == problemShape.K`，AIC矩阵乘与AIV反量化使用同一完整K。 |
| L0基本块 | `l0TileShape=(baseM,baseN,kL0)`，无bias时baseM = 256，有bias时baseM = 240。默认`baseN=min(256,Align16(N))`，转置W8和packed INT4单张量路径也可统一下发N128。`kL0=min(64,Align16(K))`。Align16表示向上补齐为16的倍数。 |
| L1分段 | `l1TileShape=(baseM,baseN,kL1,kL1)`，其中`kL1=4*kL0`，Ka与Kb相等。kL0、kL1均非零，kL1最大256；该配置使用共享BlockMmad的分段加载路径。 |
| 调度参数 | `schedulerParams=(baseM,baseN)`，与L1/L0基本块的M/N一致。转置W8和packed INT4单张量路径对超过baseM的组保留原块数`p=ceil(groupM/baseM)`，将调度步长改为`Align16(ceil(groupM/p))`。L1/L0分配和末组尾拆条件不变。 |
| 必需地址 | 单单单的x、weight、scale、y为有效的单元素TensorList描述符地址，描述符中的元素地址有效；groupList为至少E个INT64的直接设备地址。各数据区覆盖“输入与输出”表所列shape/dtype，地址满足对应类型和搬运接口的对齐要求。 |
| 可选参数 | `mmParams.hasBias=true`时bias的描述符及数据有效；`Policy::HAS_ANTIQUANT_OFFSET=true`时offset的描述符及数据有效。未启用时相应地址可为nullptr。 |
| 分组内容 | `groupListType`只能为0或1；count非负且总和为M，cumsum非负、非递减且最后一项为M。空专家占用一个列表位置，对应weight/scale/bias的专家索引保持不变。 |
| 启动与资源 | 使用`KERNEL_TYPE_MIX_AIC_1_1`、`AIV_NUM=1`，在入口初始化SoC状态；启动核数不超过平台可用AIC数。当前目标为`NPU_ARCH=9201`，每AIV可用UB为376KiB，W8前处理分区占265216字节，W4占199680字节。L1为512KiB，L0A/L0B各64KiB，L0C为256KiB；同一次调用中的其他组件不得覆盖已分配区域。 |
| 存储生命周期 | 输入、TensorList描述符、groupList和输出存储保持有效，直至承载本次Kernel的stream执行完成。 |

K一致性保证两侧产生相同数量、相同有效K范围的BL1段，使READY/FREE通知一一对应。正的kL0/kL1保证BlockMmad的分块除法及循环步长有效；baseN、kL1的上限使一个L1权重段能够放入256×256的UB输入槽。Kernel直接使用这些参数，不为非法Params或device groupList内容生成运行时诊断。

### 调用示意

以下类型组装使用FP16输入、INT8权重、不转置权重、无offset和无bias：

```cpp
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "blaze/gemm/kernel/kernel_universal.h"

using NdLayout = asc::te::nd_ext_layout_ptn;
using DnLayout = asc::te::dn_ext_layout_ptn;
using Policy = Blaze::Gemm::MatmulWithWeightAntiquant<
    1, 256, 2, Blaze::Gemm::QuantMode::PERCHANNEL_MODE, false, Blaze::Gemm::KernelWqgmmMixAntiquant>;
using Mmad = Blaze::Gemm::Block::BlockMmad<
    Policy, half, NdLayout, AscendC::Std::tuple<int8_t, half>,
    AscendC::Std::tuple<DnLayout, NdLayout>, half, NdLayout, half, NdLayout>;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
    Scheduler::ProblemShape, Mmad,
    Blaze::Epilogue::Block::BlockEpilogueEmpty, Scheduler>;
```

在声明`KERNEL_TYPE_MIX_AIC_1_1`并调用`AscendC::InitSocState()`的设备入口内填充参数。例如E = 3、M = 5、K = 17、N = 19，groupList使用`[2,0,3]`：

```cpp
Kernel::Params params{};
params.problemShape = {5, 19, 17, 1};
params.mmParams.kSize = 17;
params.mmParams.hasBias = false;
params.mmParams.l1TileShape = {256, 32, 128, 128};
params.mmParams.l0TileShape = {256, 32, 32};
params.schedulerParams = {256, 32};
params.x = xList;
params.weight = weightList;
params.scale = scaleList;
params.y = yList;
params.groupList = groupListAddr;
params.groupNum = 3;
params.groupListType = 1;
Kernel{}(params);
```

`xList/weightList/scaleList/yList`为调用方准备的列表描述符地址，`groupListAddr`指向三个INT64元素。实际启动的AIC数由launch的block数指定。完整的内存分配、描述符构造与启动代码见[调用示例](../../../../examples/acl/grouped_matmul/grouped_matmul_weight_antiquant/README.md)。

## 计算流程与缓冲区

Kernel按专家顺序分配M/N输出块。普通专家沿M分成`ceil(groupM/baseM)`块，下一专家从上一专家结束核的下一核开始。只有列表末组有效且最后一波的结束核号加一不超过发核数的一半时，才尝试额外拆分尾块。FP8、INT8、HiF8和packed INT4的NN/NT共用此策略。每对AIC/AIV使用相同的任务顺序，AIV为该输出块逐段转换权重，AIC逐段累加同一个输出块。

```mermaid
flowchart LR
    W["GM：量化权重"] -->|MTE2| U["UB：权重输入"]
    P["GM：scale / offset"] -->|MTE2| PU["UB：scale / offset"]
    PU --> V["Vector：Cast → Add → Mul"]
    U --> V --> O["UB：反量化输出"]
    O -->|MTE3| B["BL1：转换后的权重"]
    B -->|MTE1| L["L0B"]
    X["x：GM → AL1 → L0A"] --> MM["MMAD：FP32 累加"]
    L --> MM -->|Fixpipe| Y["GM：y"]
    B -.->|READY：数据可读| L
    L -.->|FREE：缓冲区可复用| B
```

GM为片外存储；UB为Vector使用的片上缓冲区；AL1、BL1分别是L1中保存x和转换后weight的区域。MTE2负责GM→UB/L1，MTE3负责UB→L1，MTE1负责L1→L0，Fixpipe将累加结果转换并写回GM。图中的虚线表示核间同步。

### 前处理配置与参数视图

入口通过具名常量设置`AIV_COUNT=1`、`UB_BUFFER_COUNT=2`和`POLICY_UB_INNER_BYTES=256`。`POLICY_UB_INNER_BYTES`作为共享Policy的接口兼容参数；GMM的实际UB几何由`GroupedWeightAntiquantConfig`定义。

`MatmulWithWeightAntiquant`的第四、第五、第六个参数分别为量化模式、offset开关和Kernel调度类型。GMM显式选择`PERCHANNEL_MODE`、`KernelWqgmmMixAntiquant`，并设置`AIV_NUM=1`。Kernel、前处理和BlockMmad检查单AIV约束，设备入口使用`KERNEL_TYPE_MIX_AIC_1_1`。

`GroupedWeightAntiquantConfig`根据量化模式和weight类型选择前处理配置，集中描述GM/UB weight布局、输入容量、转换块尺寸、输出布局和参数空间。当前特化处理INT4、INT8、FP8 E4M3/E5M2、HiFloat8的逐通道反量化，并将输入连续维跨度与外层尺寸显式传给`Antiquant` Tile。配置复用Tile层的`IS_ANTIQUANT_W8`类型判断并兼容INT4，计算各区域大小，并检查32 B对齐和转换子块的C0对齐。UT根据输出区起点、槽数和输出槽大小计算UB总占用，核对W8的265,216B（259KiB）和W4的199,680B（195KiB）预算。

`ANTIQUANT_DEFAULT_OUTER_SIZE`定义默认VF外层长度128，由Tile模板默认参数和GMM配置共同引用；它与表示寄存器容量的`F16_LANES`分别定义。

`AntiquantTileConfig<TransB,OuterSize,Mode,WeightType>`同时供Kernel和Tile使用，按量化模式、weight类型和方向选择转换块及输出布局参数。`AntiquantTileBase`直接按量化模式和weight类型在编译期分派，配置与分派共用W8类型判断`IS_ANTIQUANT_W8`；W8逐通道适配`RunW8PerChannel`将完整Tensor视图转换为VF指令参数，输入第二寄存器起点与输出寄存器起点分别由配置描述。`AntiquantImplBase`保存Cast、可选Add、Mul和写回函数。W4同样使用`AscendC::Reg`，
VF内沿用`VECTOR_REG_SIZE<T>`获取向量元素数，NdNk/NdKn分别处理权重转置和不转置的布局。
`F16_LANES`沿用固定值128，`INNER_SIZE`由`REG_COUNT * F16_LANES`得到256；设备侧校验该布局与实际VF宽度一致。

W4/W8共用`GroupedWeightAntiquantConfig`、生产消费流水线及输出布局。
Config沿用`BType`表示逻辑权重类型；INT4的Tensor视图使用uint8_t表示压缩字节。
`WEIGHT_ELEMENTS_PER_BYTE`用于把逻辑K/N和切片坐标转换成压缩字节坐标。
W4与W8复用NdNk/NdKn VF，按输入类型选择加载与Cast；W4使用`int4x2_t`和`DIST_UNPACK4_B8`，由调用处传入压缩行跨度及两个输入起点。scale/offset、Add/Mul和写回逻辑共用，原VF签名不变。
W4与W8的VF均接收有效外层长度，NN为K行，NT为N行，行内按完整寄存器宽度反量化。
UB分配覆盖完整寄存器访问及padding布局。`CopyPaddedUBToL1`按有效K/N选择子视图后进行分块搬运，
矩阵乘使用各段有效K长度，结果搬出使用有效输出尺寸。
其他量化模式在编译期拒绝。

`GroupedAntiquantParameterViews`管理scale/offset的Tensor视图：从`[E,N]`中选择当前专家和输出通道，再选取输入段及转换子块所需参数。逐通道参数沿K不变；bias独立使用`[E,N]`布局。专家和子块通过Tensor slice表达，物理地址仅在入口解析及缓冲区分配时使用。

`GroupedWeightAntiquant`负责预取、输入/输出槽轮转、转换调用与BL1通信。一个BL1段对应一个UB输入块，单次weight MTE2搬入该段有效权重。每个输出任务的第0、1个K段分别向当前输入槽装入scale/offset；后续K段复用本槽参数，单段任务只装入一份。任务内段序号从0开始，全局输入槽计数跨任务和专家延续。下一任务重新加载其使用的参数槽。当前Tile执行独立Cast、可选Add和Mul。

前处理以`Policy::ANTIQUANT_TYPE == QuantMode::PERCHANNEL_MODE`选择任务内参数复用，其他量化模式按段搬入参数。weight和所需参数的搬运都在输入槽MTE2锁内，Vector持有输入槽锁直至该块全部转换完成。参数复用不跳过weight copy、锁或BL1握手；不维护缓存键和有效标记，同一权重类型的UB布局和预算保持一致。

### 分块与UB布局

`baseM/baseN`为输出基本块的行数和列数，`kL0`为一次矩阵乘的K长度，`kL1`为一次L1权重块的K长度。当前配置为无bias时baseM = 256、有bias时baseM = 240；baseN最大256，kL0最大64，kL1 = 4×kL0，最大256。小N/K向上按16元素对齐。

| 缓冲区 | 单份容量 | 份数 | 保存内容 |
| --- | ---: | ---: | --- |
| UB输入 | 66,560B | 2 | 最大256×256个8-bit权重，以及各256个scale/offset |
| UB输出 | 66,048B | 2 | 一次Vector函数（VF）的FP16/BF16结果及布局间隔 |
| 合计 | 265,216B，即259KiB | — | 输入和输出各自轮转 |

一个完整256×256权重块分两次VF处理：NN沿K分成两个128×256子块；NT沿N分成两个256×128子块，最终拼到同一个BL1块。
输出按每组16元素组织，每组跨度为`129×16`个元素，包含额外一行布局间隔。尾块使用有效区域的Tensor slice搬运；搬运所需的16元素补齐区域包含在本次VF的写入区域内。

### 核间同步

BL1使用两份缓冲区，按全局段序号模2交替使用，两个槽共用mode 4的READY = 9、FREE = 8计数信号。AIV完成一段全部UB→L1搬运后，在MTE3上发送READY；AIC在MTE1上等待READY，再读取该段权重。该段最后一次L1→L0B读取完成后，AIC在MTE1上发送FREE。首次两段免等FREE，后续每段生产前顺序消费一个FREE，退出时再消费最后实际存在的一或两个FREE。空任务不产生握手，每个方向最多有两个未消费通知。

AIV通过`utils/sync.h`的`NotifyCube/WaitForCube`在MTE3上握手；AIC沿用WQMM的`CrossCoreWaitFlag/CrossCoreSetFlag`，在MTE1上按`AivNum_`判断是否处理第二个AIV。

## 配套资料

- [BlockMmad](../block/block_mmad_wqmm_mix_weight_prologue.md)：AIC接口、L1/L0分区、bias和尾块处理。
- [调用示例](../../../../examples/acl/grouped_matmul/grouped_matmul_weight_antiquant/README.md)：CSV配置、编译运行及精度校验。
- [调度与布局UT](../../../../tests/ut/op_kernel/weight_quant_grouped_matmul/README.md)：测试结构和运行入口。
