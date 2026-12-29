# Block Mmad Weight Prologue MX

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_weight_prologue_mx.h)

## 功能说明

本组件是QBMM、GMM和GMMFR共用的arch35 BlockMmad，负责AIC（Cube）侧的单tile
MX MMAD。B和bias由Kernel内的AIV（Vector）前处理写入共享L1，因此本BlockMmad不接收
B/Bias Tensor，也不执行B GM→L1搬运。

**模板接口**：[BlockMmad基础框架](./block_mmad.md)

**配套组件**：[QBMM Kernel](../kernel/kernel_matmul_mix_weight_prologue.md)、
[GMM Kernel](../kernel/kernel_wqgmm_mix_weight_prologue.md)和
[Weight Quant MX前处理Tile](../tile/tile_weight_quant_mx_preprocess.md)

## 特殊约束

### 架构和policy

本文接口面向DAV_3510（arch35）。`DispatchPolicy`指定K分块方式和ScaleB来源：

- `MatmulWithWeightQuantMx`：固定K分块，AIC从GM搬运ScaleB。
- `GroupedMatmulWithWeightQuantMx`：执行GMM Kernel根据当前M/N选择的ka/kb/k0，A在ka窗口内跨B块复用；
  ScaleB由AIV转换并写入L1，AIC只消费其L1视图。

- `GroupedMatmulFinalizeRoutingWithWeightQuantMx`：动态K分块，由AIC搬运ScaleB，结果写入split-M UB。

GMM/GMMFR的构造参数包含L1分区、缓冲容量、ready/free标志和初始B槽位写入许可，
由配套Kernel提供；ka/kb/k0随每个tile的四个Tensor传入计算接口。
三种策略共用L0搬运、bias累加、K64补零和MMAD。QBMM/GMM写回GM，GMMFR写回UB，由后续epilogue完成路由。

### 模板类型约束

- `ATypeTuple`、`LayoutATuple`、`BTypeTuple`、`LayoutBTuple`必须都是二元tuple。
- Block的静态约束要求A类型占1字节；当前配套prologue/算子组装固定为`fp8_e4m3fn_t`。
- B类型必须为packed FP4，ScaleA/ScaleB必须为`fp8_e8m0_t`。
- 配套GMM Kernel的A输入使用`nd_ext_layout_ptn`布局。
- `LayoutB`必须是转置布局：NZ使用`zn_layout_ptn`，ND使用`dn_ext_layout_ptn`。
- 当前算子组装中`LayoutC`/`LayoutBias`均为`nd_ext_layout_ptn`；bias可选，有bias时
  QBMM/GMM的`BiasType`与`CType`一致；GMMFR的`CType=float`、`BiasType=bfloat16_t`。

### 缓冲和同步

- QBMM调用方必须传入2或4个L1 buffer；GMM Kernel固定使用2个。
  缓冲数量应与配套host tiling及AIV prologue的配置一致。
- AIV是B/bias L1的生产者，AIC等待ready标志；AIC完成当前K window后发送free标志。
- A、ScaleA的GM→L1和全部操作数的L1→L0搬运由本组件负责；QBMM还搬运ScaleB到L1。
  B/bias的L1地址和槽位所有权来自
  `L1Storage`协作契约。

## 模板类型和别名

```cpp
template <
    class DispatchPolicy,
    class ATypeTuple, class LayoutATuple, class BTypeTuple, class LayoutBTuple,
    class CType, class LayoutC, class BiasType, class LayoutBias>
class BlockMmad;
// DispatchPolicy 为 QBMM、GMM 或 GMMFR 的 WeightQuantMxPolicy 别名。
```

`dispatch_policy.h`中的策略只声明调度类型和两类行为，不包含K分块算法：

- QBMM：`K_SCHEDULE=WeightPrologueMxKSchedule::FIXED`，`SCALE_B_SOURCE=WeightPrologueMxScaleBSource::AIC`。
- GMM：`K_SCHEDULE=WeightPrologueMxKSchedule::DYNAMIC`，`SCALE_B_SOURCE=WeightPrologueMxScaleBSource::AIV`。
- GMMFR：`K_SCHEDULE=WeightPrologueMxKSchedule::DYNAMIC`，`SCALE_B_SOURCE=WeightPrologueMxScaleBSource::AIC`。

公共实现按上述枚举选择入口和ScaleB搬运分支。动态K的选择属于
[GMM Kernel](../kernel/kernel_wqgmm_mix_weight_prologue.md#动态k分块选择)：
AIC、AIV共用Kernel内的`CalcDynamicKBlock`，Block只按传入的ka/kb/k0执行。
GMM的L1布局与握手配置由Kernel配置；GMMFR的对应参数由其Kernel私有方法配置。

| 模板参数 | 公开类型别名 |
| :--- | :--- |
| `ATypeTuple` | `AType`、`ScaleAType` |
| `LayoutATuple` | `LayoutA`、`LayoutScaleA` |
| `BTypeTuple` | `BType`、`ScaleBType` |
| `LayoutBTuple` | `LayoutB`、`LayoutScaleB` |
| 独立类型/layout参数 | `CType`、`LayoutC`、`BiasType`、`LayoutBias` |

## 特殊数据结构

### `Params`

```cpp
// QBMM uses host tiling; the GMM kernel supplies storage geometry and synchronization parameters.
struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR scaleAGmAddr;
    GM_ADDR scaleBGmAddr;
    GM_ADDR cGmAddr;
    L1TileShape l1TileShape;
    L0TileShape l0TileShape;
    uint64_t l1BufferNum;
    bool hasBias;
    uint64_t aBufferBytes;
    uint64_t bBufferBytes;
    GM_ADDR biasGmAddr;
    bool explicitL1Offsets;
    uint64_t weightOffsets[4];
    uint64_t biasOffsets[4];
    uint64_t aOffsets[4];
    uint64_t scaleAOffsets[2];
    uint64_t scaleBOffsets[2];
    uint16_t readyFlag;
    uint16_t freeFlag;
    bool seedWeightCredits;
};
```

| 字段 | 说明 |
| :--- | :--- |
| `aGmAddr` | A矩阵GM地址 |
| `scaleAGmAddr` / `scaleBGmAddr` | ScaleA/ScaleB GM地址 |
| `cGmAddr` | QBMM/GMM输出C GM地址；GMMFR的结果由传入的UB Tensor接收 |
| `biasGmAddr` | Bias GM地址，由配套Kernel的AIV分支使用 |
| `l1TileShape` | `(baseM, baseN, kL1, scaleKL1)` |
| `l0TileShape` | `(baseM, baseN, baseK)` |
| `l1BufferNum` | QBMM为2或4；GMM为2 |
| `hasBias` | 是否消费AIV写入的bias |
| `aBufferBytes` / `bBufferBytes` | 非零时覆盖A/B物理槽位容量，零时由tile shape推导 |
| `explicitL1Offsets` / `*Offsets` | 使用调用方指定的L1分区，保证与AIV producer的分区一致 |
| `readyFlag` / `freeFlag` | AIV ready / AIC free的跨核标志编号 |
| `seedWeightCredits` | 是否由AIC构造时发出初始weight buffer credit |

### GMM参数配置

```cpp
__aicore__ inline explicit BlockMmad(const Params& params);
```

构造函数根据`Params`初始化缓冲区和同步资源，构造参数应包含有效的tile尺寸、缓冲容量、L1偏移及同步配置。
GMM Kernel的`params.mmad`提供A、ScaleA、ScaleB、C和Bias的GM地址，完整的BlockMmad构造参数由Kernel配置。
AIC和AIV prologue使用相同的L1分区约定；AIV只读引用的地址配置在其执行期间必须有效。
动态K的容量约束与AIC的A缓冲容量一致。
GMM使用2个B槽位，ready/free标志为1/0，`seedWeightCredits=false`。
QBMM按host tiling设置固定K尺寸，并使用默认的ready/free标志6/8和初始credit。

### 协作接口

`SyncProtocol`提供QBMM默认ready/free标志的模式和编号；GMM使用Params中的编号。
跨核握手通过`sync.h`的CV同步接口执行，AIC使用`PIPE_MTE1`，AIV使用`PIPE_MTE3`。
`L1Storage`提供`Init`、
`MakeWeightTensor`、`MakeBiasTensor`、`WeightBufferSize`、`BiasBufferSize`和`BuffersPerHalf`。
它们是Kernel prologue与BlockMmad之间的内部协作契约，调用方通常通过Kernel使用，不应自行创建
第二套L1地址或同步协议。

## 特殊成员方法

### 构造函数和析构函数

```cpp
__aicore__ inline explicit BlockMmad(const Params& params);
__aicore__ inline ~BlockMmad();
```

构造函数初始化L1存储规划和各级缓冲槽位；析构函数关闭MM layout transform。

### `operator()`函数

```cpp
template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorC>
__aicore__ inline void operator()(
    const TensorA& tensorA, const TensorScaleA& tensorScaleA,
    const TensorScaleB& tensorScaleB, const TensorC& tensorC);

// GMM：Kernel 为当前 tile 显式提供 K 分块。
template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorC>
__aicore__ inline void operator()(
    const TensorA& tensorA, const TensorScaleA& tensorScaleA,
    const TensorScaleB& tensorScaleB, const TensorC& tensorC,
    uint64_t kaL1Size, uint64_t kbL1Size, uint64_t l0KSize);
```

A、ScaleA Tensor为当前scheduler tile的GM slice；QBMM/GMM的C为GM slice，GMMFR的C为split-M UB Tensor。QBMM/GMMFR的ScaleB传当前tile的GM slice；
GMM的入口额外接收ka/kb/k0；AIC不解引用或切分传入的ScaleB GM Tensor，直接消费AIV写入的L1 ScaleB。
B/bias不作为参数传入，而由AIV通过共享L1提供。
QBMM的固定K来自构造时的tiling参数；GMM的ka/kb/k0必须由Kernel随当前tile传入。
两个入口在编译期限制对应的policy，避免GMM误用固定K入口。

### 动态K参数约束

GMM Kernel的`CalcDynamicKBlock`根据当前tile的M/N尺寸生成ka/kb/k0，
分别表示A的L1驻留窗口、B的L1分块尺寸和L0分块尺寸。该组参数用于Kernel与
BlockMmad之间的内部调用，其约束如下：

- ka、kb、k0均非零；ka为kb的整数倍，kb为k0的整数倍，k0按64元素对齐。
- kb整除Scale K窗口大小。GMM的Scale K窗口为4096，ka与该窗口无整除要求，
  例如`ka=768、kb=256、k0=128`。
- 令`M16=Align16(tileM)`、`N16=Align16(tileN)`，A、B各自单个L1缓冲区的容量分别为`ABytes`、`BBytes`，
  则`M16*ka*sizeof(AType) <= ABytes`，`N16*kb*sizeof(ConvertedBType) <= BBytes`。
  B的L1缓冲区容量按AIV转换后的元素类型计算。
- `M16*k0*sizeof(AType) <= TOTAL_L0A_SIZE/2`，
  `N16*k0*sizeof(ConvertedBType) <= TOTAL_L0B_SIZE/2`，满足L0双缓冲容量要求。

L1分区、缓冲容量和ready/free标志编号由GMM Kernel配置，AIC与AIV使用相同的地址及握手约定。

## 计算流程

1. Scale窗口开始时，AIC在对应L1槽位锁保护下搬运ScaleA；QBMM/GMMFR还由AIC搬运ScaleB，GMM的ScaleB由AIV转换后写入L1。
2. A窗口开始时，AIC在对应L1槽位锁保护下搬运A，随后清理当前B块的`[Align32(K), Align64(K))`物理尾部。
3. 等待AIV为当前L1 weight buffer设置ready标志。
4. QBMM按固定`baseK`、GMM按动态`k0`将A、B、ScaleA、ScaleB搬入L0，
   使用`MmadTraitMX`累加到L0C。GMMFR同样消费Kernel提供的动态K分块。
5. 首个K tile消费AIV已按`1/64`缩放的bias。QBMM/GMM经Fixpipe写回GM，GMMFR经Fixpipe写入UB后由epilogue乘64并执行路由。
6. 释放weight buffer，允许AIV继续生产下一tile。

GMM的A槽位按ka窗口切换，Scale槽位按独立的4096元素K窗口切换；两者均可跨多个kb块复用。
GM窗口偏移及切片坐标使用`int64_t`，缓冲容量和缓冲索引仍使用无符号整数。

## Kernel内部调用

该Block不能脱离AIV producer独立调用。QBMM构造时向AIV释放初始weight buffer credit，GMM使用配套prologue的初始协议；执行时会等待AIV
按相同tile序列写入B/bias并发送ready标志。完整类型组装和参数构造见
[Kernel Matmul Mix Weight Prologue](../kernel/kernel_matmul_mix_weight_prologue.md#调用示例)。

```cpp
BlockMmad blockMmad(params.mmadParams);
// AIV prologue and AIC must consume the same scheduler tile before this call completes.
blockMmad(gmBlockA, gmBlockScaleA, gmBlockScaleB, gmBlockC);
```

[GMM Kernel](../kernel/kernel_wqgmm_mix_weight_prologue.md)内部调用示意：

```cpp
// MMAD parameters and K blocking belong to the GMM kernel.
BlockMmad blockMmad(mmadParams_);
uint64_t kaL1Size = 0;
uint64_t kbL1Size = 0;
uint64_t l0KSize = 0;
CalcDynamicKBlock(mL1Size, nL1Size, kaL1Size, kbL1Size, l0KSize);
// ScaleB is provided by the paired AIV prologue in L1.
blockMmad(gmBlockA, gmBlockScaleA, tensorScaleBGm, gmBlockC, kaL1Size, kbL1Size, l0KSize);
```

两条路径均通过构造参数中的`hasBias`设置Bias开关。

## 适用场景

- `GemmUniversal` Weight Prologue特化的AIC计算侧。
- 配套Kernel支持arch35 MXA8W4 Weight ND/NZ输入，并由AIV负责packed FP4→FP8和bias前处理。
- 不适合单独调用；没有对应AIV producer时，B/bias L1数据和ready标志不存在。

## 延迟UB输出策略

`WeightQuantMxPolicy`增加输出策略，默认`WeightPrologueMxOutput::GM`，原GMM/QBMM
调用保持原来的构造、缓冲和同步协议。`GroupedMatmulSwigluWithWeightQuantMx`使用
`DYNAMIC + AIC ScaleB + DEFERRED_UB`，在同一个`BlockMmad`模板类中使用延迟UB输出流程，
不再单独定义处理类特化。构造和析构保留各自的缓冲协议；分支专用成员通过编译期配置选择，
GM输出路径不会构造UB路径的Tensor描述符。

- `ComputeContinuousToL0c`计算两路权重对应的FP32结果并留在L0C。
- `CopyContinuousResultToUb`按调用方的交接时机通过Fixpipe搬到UB。
- `CalcWeightQuantMxKBlock`与原GMM共用K分块算式；各调用方传入原有容量模型和复用系数，
  原GMM仍用80 KiB模型，融合路径仍用128 KiB模型，选块策略不变。
- A/B的L0描述符、矩阵切片搬运、scale读取及MMAD发射共用`gemm/tile/compute.h`的
  `MakeMxL0Operand`、`CopyMxOperandTile`、`CopyMxScalesToL1`和`IssueMxMmad`；
  scale L1→L0和MMAD参数设置也继续共用已有实现。
- `MxWeightQuantGmmL1Layout`统一原GMM Kernel、融合Block和Prologue相同的物理L1分区。
  原GMM的bias占位和K尾块补零仍在原分支处理；融合路径删除不会执行的bias代码。

融合分支仍保留自己的两路权重许可、L0C区域轮转和结果交接；不能将其同步协议直接套给
写GM的原路径。它由现有`GmmWeightQuantMxKernel`的后处理特化组装，不需要独立的Block头文件。

## GMMFR输出与缓冲约定

`GroupedMatmulFinalizeRoutingWithWeightQuantMx`使用公共特化的动态K入口，由AIC从GM搬运ScaleB。配套Kernel提供有效的L1分区和AIV权重生产端。

GMMFR的结果目标为split-M UB。公共BlockMmad在完成MMAD后、Fixpipe写UB前等待两个AIV子核交还W8/输出区域，使用跨核事件3及其双AIV对应编号。UB输出不在Fixpipe中乘64；公共routing epilogue执行该乘法，再乘logit。QBMM/GMM的GM输出在Fixpipe写回时乘64。

调用方应使用[GMMFR A8W4 Kernel](../kernel/kernel_wqgmm_mx_mix_finalize_routing.md)配套组装，不得省略AIV producer、结果缓冲释放或最终消费通知。
