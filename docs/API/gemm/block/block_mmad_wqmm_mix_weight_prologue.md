# Block Mmad WQMM Mix Weight Prologue

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_wqmm_mix_weight_prologue.h)

## 功能说明

该组件是`BlockMmad<MatmulWithWeightAntiquant<...>, ...>`的偏特化，负责AIC侧的权重反量化矩阵乘。
AIV Prologue将量化权重`weight`转换为输入`x`的类型并写入共享L1；BlockMmad装载`x`和可选的
`bias`，执行矩阵乘并通过Fixpipe将输出`y`写回GM。

每次调用处理一个M/N分块，内部完成完整K轴的FP32累加。计算接口不接收weight Tensor，
而是等待Prologue提供对应的L1权重分块，并在读取完成后通知AIV可以复用缓冲区。

本文中，GroupedMatmul“多多多”指配套Kernel的`singleTensor=false`模式，
x、weight、y各使用包含E个条目的TensorList，每个条目对应一组。

## 使用限制

- 使用`MatmulWithWeightAntiquant`策略。默认调度类型服务于DAV_3510的WQMM；
  GroupedMatmul在组装处直接指定`KernelWqgmmMixAntiquant`调度类型和单AIV配置，面向DAV_9201。
- 矩阵乘计算由AIC执行；AIV可初始化组件并查询共享权重缓冲区地址。
- 输入`x`和输出`y`的类型支持FP16、BF16；量化权重支持INT8、FP8 E4M3、HiFloat8。
  反量化参数类型必须与`x`相同。配套Kernel的类型组合及布局限制见
  [WQMM Kernel支持范围](../kernel/kernel_wqmm_mix_antiquant.md#支持范围)。
  GroupedMatmul另支持INT4、FP8 E5M2，x/y同类型且为不转置ND，bias为x的类型或BF16 x配FP32 bias；
  完整组合见[GroupedMatmul Kernel](../kernel/kernel_wqgmm_mix_antiquant.md#输入与输出)。
- 必须配合AIV Prologue使用，双方按相同的M/N分块顺序及K分块配置处理数据。
  缺少对应的权重就绪信号时，AIC无法完成计算。
- 输出写回GM。分块配置须满足L1、L0和偏置缓冲区的容量及对齐要求；尾块计算使用真实有效长度。

数学上的权重为`(K,N)`，而模板参数`LayoutB`的坐标约定为`(N,K)`。
`nd_ext_layout_ptn`对应GM `(N,K)`存储及L1 ZN布局；
`dn_ext_layout_ptn`对应GM `(K,N)`存储及L1 NZ布局。L1布局均按`(K,N)`描述。

## 外部接口

### Params

```cpp
using L1TileShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using L0TileShape = asc::te::shape<int64_t, int64_t, int64_t>;

struct Params {
    GM_ADDR aGmAddr{nullptr};
    GM_ADDR cGmAddr{nullptr};
    GM_ADDR biasGmAddr{nullptr};
    L1TileShape l1TileShape;
    L0TileShape l0TileShape;
    bool hasBias{false};
    uint64_t kSize{0};
};
```

| 成员 | 含义 |
| --- | --- |
| `aGmAddr` | 输入`x`的GM起始地址，由配套Kernel用于构造`(M,K)` Tensor |
| `cGmAddr` | 输出`y`的GM起始地址，由配套Kernel用于构造`(M,N)` Tensor |
| `biasGmAddr` | 可选`bias`的GM起始地址，由配套Kernel用于构造`(1,N)` Tensor；未启用时可为`nullptr` |
| `l1TileShape` | `(baseM,baseN,KaL1,KbL1)`，后两项分别为输入和权重的L1 K分块配置，单位为元素 |
| `l0TileShape` | `(baseM,baseN,baseK)`，L0分块配置，单位为元素 |
| `hasBias` | 是否读取并叠加`bias`，默认`false` |
| `kSize` | 初始化K轴长度，单位为元素；GroupedMatmul多多多在每组调用时按当前A切片的K更新分块 |

BlockMmad本身不读取上述三个GM地址字段，实际搬运地址来自`operator()`传入的Tensor。
通过配套Kernel调用时，由Kernel读取这些字段并构造、切分Tensor。
`KaL1`与`KbL1`的大小关系决定输入装载方式，见[输入装载方式](#输入装载方式)。

### 构造函数和析构函数

```cpp
__aicore__ inline BlockMmad();
__aicore__ inline ~BlockMmad();
```

默认构造后，由Kernel调用`Init`完成初始化；析构函数在AIC上关闭矩阵布局转换。

### Init

```cpp
__aicore__ inline void Init(const Params& params);
```

根据`params`配置片上缓冲区，在AIC上启用矩阵布局转换。
Kernel在AIC/AIV分支之前调用一次，完成后才能调用`GetShareMemPtr`或`operator()`。

### GetShareMemPtr

```cpp
template <typename MemoryLocation, typename DType>
__aicore__ inline auto GetShareMemPtr(uint32_t bufferId) const;
```

返回指定共享权重缓冲区的类型化内存指针，供AIV Prologue构造L1 Tensor。

| 参数 | 约束 |
| --- | --- |
| `MemoryLocation` | 必须为`asc::te::location::l1` |
| `DType` | 必须与输入`x`的类型`AType`一致，即反量化后的权重类型 |
| `bufferId` | 取0或1，指定两份共享权重缓冲区之一 |

该接口只提供地址，不执行搬运或核间同步。调用方通过配套Prologue管理权重写入及缓冲区复用。

### GetWeightL1Tensor

```cpp
__aicore__ inline auto GetWeightL1Tensor(uint32_t bufferId, int64_t k, int64_t n) const;
```

返回指定权重槽中逻辑形状为`(k,n)`的L1 Tensor。GroupedMatmul的AIV前处理通过此接口写入反量化权重；
`bufferId`为0或1。布局由`LayoutB`决定，与AIC读取同一段权重时的布局一致。

### operator()

```cpp
template <class TensorA, class TensorBias, class TensorC, class Shape>
__aicore__ inline void operator()(
    const TensorA& tensorA,
    const TensorBias& tensorBias,
    TensorC& tensorC,
    const Shape& actualShape);
```

在AIC上执行当前M/N分块的矩阵乘，遍历完整K轴后写回输出。

| 参数 | 含义 |
| --- | --- |
| `tensorA` | 当前输入`x`的GM切片，形状为`(tileM,K)`，包含完整K轴 |
| `tensorBias` | 当前N分块的`bias` GM切片，形状为`(1,tileN)`；`hasBias=false`时不读取 |
| `tensorC` | 当前输出`y`的GM切片，形状为`(tileM,tileN)` |
| `actualShape` | `(tileM,tileN)`，表示当前分块的真实有效长度，单位为元素 |

Tensor的M/N切片范围必须与`actualShape`一致。K分块按当前A切片的完整K长度计算，GroupedMatmul多多多各组可使用不同K；其余固定K调用应与初始化`kSize`一致。
未启用偏置时仍需传入符合接口类型要求的`tensorBias`。

## 调用流程

1. 配置`Params`，在AIC/AIV分支之前默认构造BlockMmad并调用`Init`。
2. AIV通过`GetShareMemPtr`获取共享L1地址，由Prologue搬运并反量化当前分块的权重。
3. AIC根据Scheduler的结果准备`x`、`bias`、`y`的GM切片，调用`operator()`。
4. BlockMmad装载输入和偏置，逐个K分块等待权重就绪，将数据搬入L0并执行MMAD。
   对应权重读取完成后，通知AIV可以复用缓冲区。
5. 完成当前M/N分块的K轴累加后，通过Fixpipe写回`y`。

AIC和AIV并行执行，通过核间信号协调上述数据读写。输入预取由Kernel负责。
以下为Kernel内的调用片段，`params`、GM Tensor和分块坐标均由Kernel准备。

初始化组件并构造共享地址提供者：

```cpp
BlockMmad blockMmad;
blockMmad.Init(params.mmadParams);
auto getSharedWeightMem = [&blockMmad](uint32_t bufferId) __aicore__ {
    return blockMmad.template GetShareMemPtr<asc::te::location::l1, AType>(bufferId);
};
```

Kernel将`getSharedWeightMem`传给AIV Prologue。在AIC侧，每个M/N分块执行：

```cpp
auto blockX = gmX.slice(
    asc::te::make_coord(coordM, 0UL), asc::te::make_shape(tileM, kSize));
auto blockBias = gmBias.slice(
    asc::te::make_coord(0UL, params.mmadParams.hasBias ? coordN : 0UL),
    asc::te::make_shape(1UL, tileN));
auto blockY = gmY.slice(
    asc::te::make_coord(coordM, coordN), asc::te::make_shape(tileM, tileN));
blockMmad(blockX, blockBias, blockY, asc::te::make_shape(tileM, tileN));
```

以上片段依赖配套AIV Prologue，完整组件组装和参数准备见
[Kernel调用示例](../kernel/kernel_wqmm_mix_antiquant.md#调用示例)。

## L1空间划分

缓冲区是为分块数据预留的片上空间。以下地址和容量均以**字节**计：

- `l1Bytes`：L1总容量。
- `weightBytes = baseN*KbL1*sizeof(AType)`：每份反量化权重容量，`AType`为输入`x`的类型。
- `biasBytes = hasBias ? 4096 : 0`：每份`bias`预留容量。

| 区域 | 地址范围，左闭右开 |
| --- | --- |
| 权重缓冲区0 | `[0, weightBytes)` |
| `bias`缓冲区0 | `[weightBytes, weightBytes+biasBytes)` |
| 输入`x`缓冲区0 | `[weightBytes+biasBytes, l1Bytes/2)` |
| 输入`x`缓冲区1 | `[l1Bytes/2, l1Bytes-weightBytes-biasBytes)` |
| `bias`缓冲区1 | `[l1Bytes-weightBytes-biasBytes, l1Bytes-weightBytes)` |
| 权重缓冲区1 | `[l1Bytes-weightBytes, l1Bytes)` |

每份`x`缓冲区容量为`xHalfBytes = l1Bytes/2-weightBytes-biasBytes`，
两份相邻缓冲区的总容量为`2*xHalfBytes`。调用方须保证容量为正且足以容纳所选布局。
未启用`bias`时，其预留区域为空；启用时实际搬入`tileN*sizeof(BiasType)`字节，不能超过4096字节。

权重缓冲区基址由配置的`baseN`和`KbL1`决定，尾块不能改变其基址。
布局填充指为满足对齐而占用的额外元素；检查容量时需包含这些元素，不能只比较逻辑有效长度。

## 输入装载方式

| 方式 | 选择条件与存储内容 |
| --- | --- |
| 普通双缓冲 | `KaL1 <= KbL1`。逐K分块装载`x`，交替使用两份缓冲区。 |
| 奇偶分散全载 | `KaL1 > KbL1`，输入不转置，`K % KbL1 == 0`，且较多的一半K分块能放入一份`x`缓冲区。当前M分块的全部输入按K分块交替存入两份缓冲区。 |
| 连续全载 | `KaL1 > KbL1`且不满足奇偶分散条件。将完整`(tileM,K)`输入以NZ布局存入相邻的两份`x`缓冲区，再按K切片读取。 |

奇偶分散方式的容量条件为
`ceil((K/KbL1)/2)*KbL1*AlignUp(tileM,16)*sizeof(AType) <= xHalfBytes`。

连续全载要求完整NZ布局的物理大小不超过`2*xHalfBytes`。
每次处理M/N分块时按真实`tileM`构造布局；尾块的搬运包含对齐填充，MMAD使用真实有效K长度。

## 缓冲与同步

`BufferSlot`管理片上缓冲区地址及本地流水同步。普通双缓冲按K分块保护输入的读写；
全载方式同时保护两份输入缓冲区，直到当前M/N分块的全部L0读取结束。
L0、偏置转换缓冲区和累加缓冲区使用各自的同步作用域。

AIC/AIV使用`blaze/gemm/utils/sync.h`的公共同步接口协调共享权重缓冲区：

1. 两份权重缓冲区初始空闲，AIV写入后发送就绪信号。
2. AIC等待对应信号，将权重搬入L0后通知AIV该缓冲区可以复用。
3. AIV复用缓冲区前等待空闲信号，结束时等待最后写入的权重被读取。

AIC通过`Sync::WaitForVector/Sync::NotifyVector`显式选择`Sync::SYNC_MODE_INTRA`、MTE1。
权重就绪使用`Sync::MIX_AIV_SYNC_AIC_FLAG`（AIV → AIC），缓冲区空闲使用
`Sync::MIX_AIC_SYNC_AIV_FLAG`（AIC → AIV）。通过`isMixCV1V2`传入同步配置，
具体通道处理由公共接口按目标平台实现。AIC等待权重就绪后才读取权重，搬运完成后通知AIV复用缓冲区。
两个BL1槽按段序号模2轮转，共用同一组同步信号。
输入`x`的装载方式不改变每个K分块所需的权重同步次数。

## GroupedMatmul组装与bias

`MatmulWithWeightAntiquant`的第六个模板参数`KernelSchedule_`默认为原WQMM调度类型；
原有五参数组装、Params字段及`operator()`四参数调用保持不变。
GroupedMatmul在使用处声明`MatmulWithWeightAntiquant<1,256,2,QuantMode::PERCHANNEL_MODE,HasOffset,KernelWqgmmMixAntiquant>`。
专家选择由Kernel通过Tensor slice完成，BlockMmad不接收专家索引或N起点。
GroupedMatmul设置`KaL1=KbL1`，使用普通双缓冲装载x。

每个输出块只在首K段搬入一次bias，首K片由L1搬入BT并初始化累加结果。
GM/L1 bias视图为`[1,tileN]`，BT视图为`[1,Align16(tileN)]`。L1→BT接口按16元素粒度向上取整搬运，实际读取范围包含补齐列并位于预留的bias槽内。
补齐列不清零，MMAD和Fixpipe使用有效N，补齐列不参与有效列的计算。
bias搬运与读取分别受对应AL1槽的MTE2/MTE1锁保护。

GroupedMatmul的主块配置和UB前处理见[Kernel的分块与UB布局](../kernel/kernel_wqgmm_mix_antiquant.md#分块与ub布局)。
