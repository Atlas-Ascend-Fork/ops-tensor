# Kernel Qgmm Cube

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qgmm_cube.h)

## 功能说明

Fixpipe量化Grouped Matmul Kernel，仅支持AIC计算。该Kernel组合`BlockMmadA8W8FixpipeQuant`与`BlockSchedulerGmmSwatWithTailSplit`，按group list逐group完成量化A/B矩阵乘、Bias处理、scale反量化与GM输出。输出覆盖模式支持SPLIT_M（groupType = 0）和NO_SPLIT（groupType =-1），HiFloat8 per-tensor输出原子累加使用SPLIT_K（groupType = 2）。SPLIT_M时每个group的M尺寸由group list动态给出，group间通过SWAT调度器保持核负载均衡与双缓冲相位连续。

**继承自**：[Kernel Matmul基础框架](./kernel.md)

## 特殊约束

### 量化格式支持

支持Tensor API Cube Mmad/Fixpipe路径可处理的量化输入类型，典型包括：

- `int8_t`：A8W8输入，L0C通常累加为`int32_t`
- `hifloat8_t`：HiFloat8输入，L0C通常累加为`float`
- `fp8_e4m3fn_t`、`fp8_e5m2_t`：FP8输入，支持E4M3FN/E5M2同型或混合组合，L0C通常累加为`float`
- C输出由`CType`指定，支持`half`、`bfloat16_t`、`float`或`int32_t`，最终以Tensor API Fixpipe静态检查为准

### Scale因子要求

Scale模式由`x1QuantMode`和`x2QuantMode`决定，取值来自`QuantMode`（见[Kernel Qbmm Cube](./kernel_qbmm_cube.md)的枚举表）。

`x1QuantMode`描述A矩阵的scale模式，`x2QuantMode`描述B矩阵的scale模式。当前Kernel支持以下组合：

| A矩阵模式 (`x1QuantMode`) | B矩阵模式 (`x2QuantMode`) | 适用场景与Scale处理 |
|----------------------------|----------------------------|-----------------------|
| `DEFAULT` | `PERCHANNEL_MODE` | A不提供scale，B的每个N通道分别使用一个scale（每个group拥有`n`个uint64）。`scaleBGmAddr`指向B的per-channel scale数组；Kernel按group偏移`groupIdx * n`、按当前block的N范围截取对应scale Tensor并传给Block，Block将scale搬入L1，Fixpipe搬出结果时按通道完成反量化。 |
| `DEFAULT` | `PERTENSOR_MODE` | A不提供scale，每个group各自共用一个B侧scalar scale。Kernel在`ProcessSingleGroup`中按group从`scaleBGmAddr + groupIdx`读取该值，将其转换并封装为Fixpipe使用的`uint64_t scaleScalar_`，再传给Block。支持的scale存储类型为`uint64_t/int64_t`、`bfloat16_t`或`uint32_t`。 |
| `PERTENSOR_MODE` | `PERTENSOR_MODE` | A、B每个group各自提供一个per-tensor scalar scale，A侧存储类型为`float`（来自`perTokenScale`输入，即`scaleAGmAddr`），B侧支持`float`或`bfloat16_t`，bf16先转换为float。Kernel分别读取`scaleBGmAddr + groupIdx`与`scaleAGmAddr + groupIdx`，计算两者乘积，封装为`uint64_t scaleScalar_`后传给Block。 |

其他组合当前模板未提供对应scale数据流。

当输出`CType = int32_t`时，无论传入Block的是scalar scale还是per-channel scale，Block都不会使用scale，也不会执行Fixpipe反量化，而是将L0C中的`int32_t`累加结果直接写入GM。

### 计算模式

仅支持AIC模式，不支持AIV计算（AIV核在`Run`/`Init`中直接返回）。

### BlockMmad限制

仅支持调度策略为`MatmulWithScaleFixpipeQuant`的`BlockMmad`，即`BlockMmad::DispatchPolicy::ScheduleType`必须为`KernelGroupedMmadFixpipeQuant`。该标签通过`MatmulWithScaleFixpipeQuant`的第3个模板参数`ScheduleType_`指定。

### BlockScheduler限制

使用`BlockSchedulerGmmSwatWithTailSplit`调度器按group连续串接block，并按SWAT窗口分块。覆盖模式和原子累加模式的末组均按调度条件调用`UpdateTailTile`，在M/N方向切分尾块。

### groupList布局

NO_SPLIT允许`groupListGmAddr`为空。SPLIT_M和SPLIT_K使用INT64组表，OFFSET和LENGTH的长度均为`groupNum`。SPARSE只用于SPLIT_M，长度为`2 * groupNum`。

- `0`（OFFSET）：第i个元素为该group的累计offset，split值为差分；
- `1`（LENGTH）：第i个元素为该group的split长度；
- `2`（SPARSE）：每2个int64一项，`[tensorIdx, splitValue]`。

## 模板参数

| 参数 | 类型 | 说明 |
|------|------|------|
| `ProblemShape` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>` | 全局M/N/K形状，split轴在group循环中按group list刷新 |
| `BlockMmad` | `Blaze::Gemm::Block::BlockMmad<...>` | 计算块，`DispatchPolicy::ScheduleType`必须为`KernelGroupedMmadFixpipeQuant` |
| `BlockEpilogue` | `Blaze::Epilogue::Block::BlockEpilogueEmpty` | 后处理（AIC_ONLY场景为空） |
| `BlockScheduler` | `Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit` | 调度器 |

调用方通过`MatmulWithScaleFixpipeQuant`的第4个模板参数指定GMMArray指针类型。普通GM输入可省略该参数；常量Tiling输入需传入`const int32_t*`，也可以使用`decltype(gmmArrayAddr)`保留实际指针类型。Kernel不判断算子侧的Tiling宏，也不转换地址空间。

第6个模板参数`IsTensorList_`决定调用方如何传入A、B、C（对应`aGmAddr`、`bGmAddr`、`cGmAddr`）。

| 参数值 | 调用方传入的地址 | Kernel取址方式 |
| --- | --- | --- |
| `true`（默认） | 各自的TensorList描述符地址 | 通过`GetDataPtr(0)`取得列表中第一个Tensor的数据地址 |
| `false` | 每个Tensor的GM数据首地址 | 直接使用传入的数据地址 |

只含一个Tensor的TensorList也按描述符传入，使用`true`。有bias时，`biasGmAddr`传TensorList描述符地址，两组scale传各自的数据地址。`AtomicAdd_`独立控制输出是否使用原子累加。

## 数据结构

### `GmmParams`

Kernel的group级参数（聚合初始化，字段顺序敏感）：

| 字段 | 类型 | 说明 |
|------|------|------|
| `groupNum` | `uint32_t` | group数 |
| `m` / `n` / `k` | `int64_t` | 全局形状 |
| `baseM` / `baseN` / `baseK` | `uint32_t` | L0分块大小 |
| `kAL1` / `kBL1` | `uint32_t` | A/B的K方向L1窗口（分别为`stepKa * baseK`、`stepKb * baseK`） |
| `x1QuantMode` / `x2QuantMode` | `uint32_t` | A/B侧QuantMode |
| `isBias` | `uint8_t` | 是否带bias |
| `dbL0C` | `uint8_t` | L0C双缓冲使能（> 1启用） |
| `groupType` | `int8_t` | 覆盖模式使用-1（NO_SPLIT）或0（SPLIT_M），HiFloat8 per-tensor原子累加使用2（SPLIT_K） |
| `groupListType` | `uint8_t` | 0 = OFFSET，1 = LENGTH，2 = SPARSE（仅SPLIT_M） |
| `singleW` / `singleX` / `singleY` | `uint8_t` | 保留兼容字段；singleW参与尺寸选择，不表示支持独立多tensor寻址 |

### `Params`

| 字段 | 说明 |
|------|------|
| `problemShape` | 全局ProblemShape |
| `mmadParams` | `BlockMmad::Params`，6个GM_ADDR（a/b/c/bias/scaleA/scaleB） |
| `epilogueParams` | `BlockEpilogueEmpty::Params`，空 |
| `groupListGmAddr` | group list地址 |
| `gmmArrayGmAddr` | GMMArray的mList/kList/nList地址；类型由`DispatchPolicy::GmmArrayPtr`指定，默认是`__gm__ int32_t*` |
| `gmmParams` | `GmmParams` |

### HiFloat8 T-T原子累加

使用`MatmulWithScaleFixpipeQuant`和`BlockEpilogueEmpty`。策略的第2个模板参数`AtomicAdd_`设为`true`，第3个参数使用`KernelGroupedMmadFixpipeQuant`，第6个参数`IsTensorList_`设为`false`。A（HiFloat8 DN）、B（HiFloat8 ND）和输出`YRef[G, M, N]`（FP32 ND）各传单个Tensor的GM数据首地址，两组FP32 per-tensor scale各传数据地址。设置`groupType = 2`，A/B的量化模式均为`PERTENSOR_MODE`，`isBias = 0`，`gmmArrayGmAddr = nullptr`。调用前初始化YRef，零长度K组保留对应输出切片的原值。

## 执行流程

1. `Init`保存调用方传入的A/B/C、bias、GMMArray和scale地址，并调用Block初始化。L1缓冲数量固定为`DOUBLE_BUFFER_COUNT`。
2. `Run`：构造groupList Tensor和Scheduler，遍历列表，解析专家号及M/N/K。
3. 每组先更新地址偏移，再判断空组和调度任务；SPARSE的X/Y按遍历顺序累计，weight/bias/scale按专家号定位。
4. `ProcessSingleGroup`解析scalar scale，取得A/B/C的数据首地址并叠加组偏移，然后构造Tensor、遍历block并调用BlockMmad。最后一组按调度条件进行尾块切分。

## 调用示例

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using AType = int8_t;
using BTypeTuple = AscendC::Std::tuple<int8_t, uint64_t>;   // <weight, scale>
using BiasType = int32_t;
using YType = half;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;

using BlockMmadPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<
    0, false, Blaze::Gemm::KernelGroupedMmadFixpipeQuant>;
using GmmBlockMmad = Blaze::Gemm::Block::BlockMmad<BlockMmadPolicy, AType, LayoutA,
                                                   BTypeTuple, LayoutB, YType, LayoutC,
                                                   BiasType, LayoutC>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using GmmKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, GmmBlockMmad,
                                                     BlockEpilogue, BlockScheduler>;

typename GmmKernel::GmmParams gmmParams{...};
typename GmmKernel::Params params = {
    {gmmParams.m, gmmParams.n, gmmParams.k, 1},
    {aTensorListAddr, bTensorListAddr, yTensorListAddr, biasTensorListAddr, perTokenScaleAddr, scaleDataAddr},
    {}, groupListAddr, gmmArrayAddr, gmmParams};
GmmKernel gmm;
gmm(params);
```

## 性能建议

- `kAL1/kBL1`由host tiling的`stepKa/stepKb * baseK`给出，二者允许不相等（Block内按`kAL1_ == / > / < kBL1_`三分支调度）；
- `nBufferNum`固定传2（双缓冲），与host侧`depthA1 = 2 * stepKa`的L1预算保持一致，L1不溢出；
- `singleW`保持与host一致，仅保留原有N/K尺寸选择语义。
- SPLIT_M且`groupListType=2`时，`loopIdx`表示列表遍历位置，`groupIdx`表示真实专家号。X/Y按遍历的数据量累计偏移；weight按专家号乘每组物理跨度定位（NZ包含对齐），bias/per-channel scale按`groupIdx * N`定位。专家号为0时也重新赋值。
- 上层接口对多tensor的检查与旧内核地址实现存在不一致，本次迁移不修改该接口、不新增数据格式或选路。
