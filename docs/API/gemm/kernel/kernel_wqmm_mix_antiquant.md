# Kernel WQMM Mix Antiquant

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_wqmm_mix_antiquant.h)

## 功能说明

该组件将量化权重`weight`反量化为输入`x`的类型，再执行矩阵乘并写回输出`y`。
AIV负责权重搬运和反量化，AIC负责矩阵乘、可选的`bias`加法及输出写回。

逻辑矩阵维度为`x: (M,K)`、`weight: (K,N)`、`y: (M,N)`。

计算过程为：

$$
\begin{aligned}
\mathrm{weightDequant}
&= \left(\operatorname{cast}_{x}(\mathrm{weight})
   + \mathrm{antiquantOffset}\right)\odot\mathrm{antiquantScale}, \\
y &= x\,\mathrm{weightDequant} + \mathrm{bias}.
\end{aligned}
$$

其中，$\operatorname{cast}_{x}$表示转换为`x`的类型，$\odot$表示逐元素乘法，
反量化参数按下述量化模式广播；`bias`为可选的N元素向量，沿M轴广播。
未启用`antiquantOffset`或`bias`时省略对应加法。转换、反量化加法和乘法分别按`x`的类型舍入，
矩阵乘使用FP32累加，结果转换为`y`的类型。

### per-tensor量化模式

`antiquantScale`和可选的`antiquantOffset`各包含一个元素，整张权重矩阵共用同一组反量化参数。

### per-channel量化模式

`antiquantScale`和可选的`antiquantOffset`各包含N个元素，每个输出通道使用一组反量化参数，
同一通道的参数沿K轴广播。

## 支持范围

| 项目 | 支持范围 |
| --- | --- |
| 架构 | Ascend 950 / DAV_3510、DAV_9201、DAV_9202 |
| 输入`x`、输出`y` | FP16或BF16，类型相同 |
| 权重`weight` | INT8、FP8 E4M3、HiFloat8 |
| GM权重存储 | 连续的`(N,K)`或`(K,N)`数组，见下表 |
| `antiquantScale`、`antiquantOffset` | 类型与`x`相同；per-tensor或per-channel；偏移可选 |
| `bias` | 形状`(N,)`，类型为`x`类型或FP32，可选 |
| AIV配置 | DAV_3510每个AIC对应2个AIV，使用`KERNEL_TYPE_MIX_AIC_1_2`。DAV_9201和DAV_9202每个AIC对应1个AIV，使用`KERNEL_TYPE_MIX_AIC_1_1`。 |
| UB权重输入缓冲区数量 | 2或4 |

该特化不支持输入`x`转置、INT4、FP4、MX量化和GM WeightNZ格式。
`ProblemShape`只描述`(M,N,K)`，不包含batch维度。

### 权重的布局方向

数学计算中的`weight`始终为`(K,N)`。代码接口`LayoutB`以`(N,K)`为坐标描述权重，
其布局名称需要与GM实际存储顺序区分：

| `LayoutB` | GM存储顺序 | 内部`TRANS_B` | 反量化后的UB/L1布局，按`(K,N)`描述 |
| --- | --- | --- | --- |
| `nd_ext_layout_ptn` | `(N,K)`，K连续 | `true` | ZN |
| `dn_ext_layout_ptn` | `(K,N)`，N连续 | `false` | NZ |

Kernel通过`!IsTrans<LayoutB>::value`推导方向。N轴分块起点为`coordN`时，
权重地址偏移分别为`coordN*K`和`coordN`个权重元素；per-channel的反量化参数偏移为
`coordN`个参数元素，per-tensor参数不随N分块偏移。

## 模板与参数

### Kernel组装

`GemmUniversal<ProblemShape_, BlockMmad_, BlockEpilogue_, BlockScheduler_>`的该偏特化要求
`BlockEpilogue_ = void`，且`BlockMmad_::DispatchPolicy::ScheduleType`为
`KernelMmadAPrefetchBAntiquant`。

| 模板参数 | 含义 |
| --- | --- |
| `ProblemShape_` | `(M,N,K)`的Shape类型，通常为`asc::te::shape<int64_t, int64_t, int64_t>` |
| `BlockMmad_` | [WQMM BlockMmad](../block/block_mmad_wqmm_mix_weight_prologue.md)，负责AIC计算 |
| `BlockEpilogue_` | `void`；输出写回由BlockMmad完成 |
| `BlockScheduler_` | [WQMM Scheduler](../block/block_scheduler_wqmm.md)，提供M/N分块 |

调度策略为`MatmulWithWeightAntiquant<AivNum_, UbMte2InnerSize_, UbMte2BufNum_, AntiquantType_, HasAntiquantOffset_>`：

| 参数 | 含义及取值 |
| --- | --- |
| `AivNum_` | 每个AIC对应的AIV数量。DAV_3510取2，DAV_9201和DAV_9202必须显式取1。 |
| `UbMte2InnerSize_` | 权重输入UB行距，单位为字节；默认512 |
| `UbMte2BufNum_` | 输入缓冲区数量，取2或4，默认2 |
| `AntiquantType_` | `QuantMode::PERCHANNEL_MODE`或`QuantMode::PERTENSOR_MODE` |
| `HasAntiquantOffset_` | 是否使用`antiquantOffset`，默认`false` |

### Kernel Params

公开调用接口为`__aicore__ inline void operator()(const Params& params) const`。

| `Params`成员 | 类型 | 含义 |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | `(M,N,K)`，各轴长度以元素计 |
| `mmadParams` | `BlockMmadParams` | `x`、`y`、`bias`地址和L1/L0分块配置，详见BlockMmad文档 |
| `aPreloadSize` | `uint64_t` | 每核预取的`x`元素数，0表示关闭 |
| `aElementCount` | `uint64_t` | `x`的总元素数，用于限制预取范围 |
| `prologueParams` | `PrologueParams` | 权重及反量化参数地址，见下表 |
| `schedulerParams` | `BlockSchedulerParams` | M/N分核及三段N区间配置 |

公开结构`PrologueParams`：

| 成员 | 类型 | 含义 |
| --- | --- | --- |
| `bGmAddr` | `GM_ADDR` | 量化权重起始地址，共`K*N`个1字节元素 |
| `scaleGmAddr` | `GM_ADDR` | `antiquantScale`；per-tensor为1个元素，per-channel为N个元素 |
| `offsetGmAddr` | `GM_ADDR` | 可选`antiquantOffset`，形状及类型与`antiquantScale`相同；未启用时可为`nullptr` |
| `weightL2Cacheable` | `uint32_t` | 非零使用`NORMAL_FIRST_VICTIM`，0使用`NOTALLOC_KEEP`缓存模式 |

### AIV Prologue

`KernelWqmmMixAntiquantPrologue`封装权重前处理。其模板参数指定输入与权重类型、UB行距与缓冲区数量、
权重方向、反量化模式和共享L1地址提供者，`AivNum_`由调度策略传入。
`AntiquantScaleType_`必须与`XType_`相同。
核间同步通过`blaze/gemm/utils/sync.h`的`Sync::WaitForCube/Sync::NotifyCube`，
显式指定块内模式`Sync::SYNC_MODE_INTRA`和`PIPE_MTE3`，并使用接口默认的方向通道ID。

单AIV处理整个权重分块。双AIV在`TRANS_B=true`时沿N轴分工，在`TRANS_B=false`时沿每个L1权重分块的K轴分工。
两种配置均使用两个L1权重缓冲区，核间信号见[BlockMmad缓冲与同步](../block/block_mmad_wqmm_mix_weight_prologue.md#缓冲与同步)。

其`Params`为公开结构：

| 成员 | 类型 | 含义 |
| --- | --- | --- |
| `kbL1Size` | `uint64_t` | L1权重分块的K长度，单位为元素 |
| `weightStride` | `uint64_t` | GM权重物理行距，单位为权重元素；两种方向分别为K或N |
| `weightCacheMode` | `asc_load_l2_cache_mode` | GM权重读取的缓存模式 |
| `scaleValue` | `XType_` | per-tensor的`antiquantScale`标量 |
| `offsetValue` | `XType_` | per-tensor且启用偏移时使用的`antiquantOffset`标量 |

```cpp
__aicore__ inline explicit KernelWqmmMixAntiquantPrologue(
    const Params& params, const SharedMemProvider_& sharedMemProvider);

__aicore__ inline void operator()(
    __gm__ WeightType_* blockB,
    __gm__ AntiquantScaleType_* blockScale,
    __gm__ AntiquantScaleType_* blockOffset,
    uint64_t tileN, uint64_t kSize);
```

`blockB`指向当前N分块的量化权重，`blockScale`和`blockOffset`指向对应通道参数。
per-tensor使用构造参数中的标量；未启用偏移时不读取`blockOffset`。
`tileN`、`kSize`分别是当前权重分块的有效N长度和完整K长度，以元素计。
共享地址提供者返回两份L1权重缓冲区的地址。VF函数和内部容量常量为私有实现。

## 调用示例

以下为DAV_3510的组装示例，使用INT8权重、FP16输入、GM `(N,K)`权重存储和per-channel反量化，偏移关闭。

```cpp
using Policy = Blaze::Gemm::MatmulWithWeightAntiquant<
    2, 512, 2, Blaze::Gemm::QuantMode::PERCHANNEL_MODE, false>;
using Layout = asc::te::nd_ext_layout_ptn;
using Shape = asc::te::shape<int64_t, int64_t, int64_t>;
using Block = Blaze::Gemm::Block::BlockMmad<
    Policy, half, Layout, AscendC::Std::tuple<int8_t, half>,
    AscendC::Std::tuple<Layout, Layout>, half, Layout, half, Layout>;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerWqmmTailResplit<Shape>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Block, void, Scheduler>;
```

在DAV_3510上，入口声明`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`。
在DAV_9201或DAV_9202上，同一权重布局可使用
`MatmulWithWeightAntiquant<1, 512, 2, QuantMode::PERCHANNEL_MODE, false>`，入口声明
`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1)`。调用方需要按单AIV处理的完整权重分块配置UB行距及分块大小。

填充`Kernel::Params`后在混合核入口调用`Kernel{}(params)`。DAV_3510的完整参数组装和运行方式见
[权重反量化样例](../../../../examples/acl/weight_quant_batch_matmul/weight_quant_batch_matmul_antiquant/README.md)。
