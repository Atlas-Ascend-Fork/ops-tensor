# Kernel Matmul Mix Weight Prologue

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_mix_weight_prologue.h)

## 功能说明

本页介绍`GemmUniversal`的arch35 Weight Quant MX特化。该特化在AIV（Vector）侧使用
`KernelMatmulMixWeightPrologue`，在MMAD前将packed FP4权重转换为FP8，并把转换后的权重和
可选bias写入共享L1；AIC（Cube）消费相同Scheduler生成的tile，执行MX MMAD和Fixpipe输出。

该路径的bias和权重转换属于MMAD前处理，不使用`kernel_qbmm_mix`的AIV后处理协议。

**继承自**：[Kernel基础框架](./kernel.md)

**配套组件**：[BlockMmad Weight Prologue MX](../block/block_mmad_weight_prologue_mx.md)、
[Matmul SWAT Scheduler](../block/block_scheduler_matmul_swat_with_tail_split.md)和
[Weight Quant MX前处理Tile](../tile/tile_weight_quant_mx_preprocess.md)

## 特殊约束

### 架构支持

该特化仅在`__NPU_ARCH__ == 3510`（arch35）下定义，其他架构不能实例化此实现。

### 调度策略

`BlockMmad::DispatchPolicy::ScheduleType`必须为`KernelMixWithWeightPrologue`，对应
`MatmulWithWeightQuantMx`。`BlockEpilogue`固定为`void`；B/bias由AIV prologue提供，C由
`BlockMmad`内的Fixpipe直接写回。

### 数据类型和布局

| 数据 | 类型 | Layout | 说明 |
| :--- | :--- | :--- | :--- |
| A | `fp8_e4m3fn_t` | `nd_ext_layout_ptn` | 激活矩阵 |
| B | `fp4x2_e2m1_t` | `zn_layout_ptn`或`dn_ext_layout_ptn` | packed FP4转置权重 |
| ScaleA/ScaleB | `fp8_e8m0_t` | 由对应scale layout表达 | MX scale |
| C | `half`或`bfloat16_t` | `nd_ext_layout_ptn` | 输出矩阵 |
| Bias | 与C一致 | `nd_ext_layout_ptn` | 可选，首个K window参与计算 |

`LayoutB`是Weight NZ/ND的唯一来源：NZ使用`zn_layout_ptn`，ND使用`dn_ext_layout_ptn`。
输入B必须是转置布局。各输入的layout pattern由`BlockMmad`类型提供，GM Tensor shape由
`ProblemShape`派生。

### 缓冲和同步

- `l1BufferNum`由host tiling保证为2或4；B、bias的L1半区/槽位地址必须与AIC的
  `L1Storage`保持一致。
- AIV是B/bias L1的生产者，发送ready标志；AIC等待ready标志，完成MMAD后发送
  free标志。
- AIV/AIC必须使用相同的`ProblemShape`、Scheduler参数和tile序列。
- 输入合法性（包括K为8的倍数）由host tiling/API校验，device侧不重复校验。

## 模板参数

```cpp
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class GemmUniversal;
```

调用方使用以上四个模板参数组装Kernel；主模板的第五个`Enable`参数由SFINAE特化匹配自动确定。

| 参数 | 要求 |
| :--- | :--- |
| `ProblemShape` | `asc::te::shape<int64_t, int64_t, int64_t>`，维序为`(M, N, K)` |
| `BlockMmad` | `MatmulWithWeightQuantMx`特化的`BlockMmad` |
| `BlockEpilogue` | 必须为`void` |
| `BlockScheduler` | 通常为`BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>` |

## 特殊数据结构

### `PrologueParams`

```cpp
struct PrologueParams {
    GM_ADDR bGmAddr;
    GM_ADDR biasGmAddr;
    uint64_t kBubSize;
    uint64_t nBubSize;
};
```

| 字段 | 说明 |
| :--- | :--- |
| `bGmAddr` | packed FP4权重GM地址 |
| `biasGmAddr` | bias GM地址；无bias时可为空 |
| `kBubSize` | AIV单个UB权重分片的K方向容量 |
| `nBubSize` | AIV单个UB权重分片的N方向容量 |

### `Params`

```cpp
struct Params {
    ProblemShape problemShape;
    BlockMmad::Params mmadParams;
    PrologueParams prologueParams;
    BlockScheduler::Params schedulerParams;
};
```

`mmadParams.l1TileShape`的维序为`(baseM, baseN, kL1, scaleKL1)`，
`mmadParams.l0TileShape`的维序为`(baseM, baseN, baseK)`。Scheduler的八个参数及尾块split
语义见[Matmul SWAT Scheduler](../block/block_scheduler_matmul_swat_with_tail_split.md#params)。

## 特殊成员方法

### 构造函数和析构函数

```cpp
__aicore__ inline GemmUniversal();
__aicore__ inline ~GemmUniversal();
```

Kernel使用默认构造；每次调用由`operator()`将参数传给AIV/AIC路径。

### `operator()`函数

```cpp
__aicore__ inline void operator()(const Params& params);
```

执行AIV/AIC分流、Scheduler构造和tile循环。

## 执行流程

1. AIV和AIC使用相同Scheduler计算tile数、坐标和shape。
2. AIV按tile的K/N分片从GM搬运packed FP4，执行FP4→FP8转换，并将B/bias写入L1。
3. AIV为每个L1 weight window发送ready标志；没有有效数据的AIV sub-block也必须完成对应通知。
4. AIC先将当前窗口的ScaleA、ScaleB和A从GM搬入L1，并在等待ready标志前清理
   `[Align32(K), Align64(K))`的B物理K尾部。
5. AIC等待AIV ready标志，再将A、B、ScaleA、ScaleB搬入L0，执行MX MMAD和Fixpipe；完成
   MMAD后释放weight buffer，允许AIV复用。

## 格式和尾块

- **Weight NZ（`zn_layout_ptn`）**：AIV沿K方向分片，转换后UB使用标准ZN layout搭配显式stride。
- **Weight ND（`dn_ext_layout_ptn`）**：Tensor坐标为`(K, N)`，GM物理数据按`(N, K)`行主序存放。
  FP8 UB中每个K32 slab的N pitch为`(Align16(N) + 1) * 32B`，UB→L1时剥离额外gap。
- **K尾块**：AIV写入物理K32 block；AIC在MMAD前清理`[Align32(K), Align64(K))`。
- **Bias**：仅首个K window处理，按MX MMAD要求乘以`1/64`；UB backing storage至少按
  `CeilAlign(N, 256 / sizeof(BiasType))`个元素分配。

## 调用示例

以下类型组合与`examples/acl/weight_quant_batch_matmul_mx/weight_quant_batch_matmul_mx_swat`一致。`m`、`n`、`k`为
`int64_t`，tiling尺寸为`uint64_t`：

```cpp
using AType = fp8_e4m3fn_t;
using BType = fp4x2_e2m1_t;
using ScaleType = AscendC::fp8_e8m0_t;
using CType = half;
using BiasType = half;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::zn_layout_ptn;  // ND 权重时改为 dn_ext_layout_ptn
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutScaleA = asc::te::scalea_nd_layout_ptn;
using LayoutScaleB = asc::te::scaleb_dn_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t>;
using DispatchPolicy = Blaze::Gemm::MatmulWithWeightQuantMx;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AscendC::Std::tuple<AType, ScaleType>, AscendC::Std::tuple<LayoutA, LayoutScaleA>,
    AscendC::Std::tuple<BType, ScaleType>, AscendC::Std::tuple<LayoutB, LayoutScaleB>, CType, LayoutC, BiasType,
    LayoutC>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, void, BlockScheduler>;

Kernel::Params params{
    asc::te::make_shape(m, n, k),
    {aGm, scaleAGm, scaleBGm, cGm,
     asc::te::make_shape(
         static_cast<int64_t>(baseM), static_cast<int64_t>(baseN), static_cast<int64_t>(tileShapeKL1),
         static_cast<int64_t>(tileShapeScaleKL1)),
     asc::te::make_shape(
         static_cast<int64_t>(baseM), static_cast<int64_t>(baseN), static_cast<int64_t>(baseK)),
     l1BufferNum, hasBias},
    {bGm, biasGm, kBubSize, nBubSize},
    {baseM, baseN, 1U, 1U, 1U, 1U, 0U, 0U}};
Kernel kernel;
kernel(params);
```

## 适用场景

- arch35的MXA8W4（A = FP8、B = packed FP4、ScaleA/ScaleB = E8M0）矩阵乘。
- Weight NZ或Weight ND输入，输出`half`/`bfloat16_t`，可选bias。
- 当前QuantBatchMatmulV4集成中的单Batch `(M, N, K)`推理路径。
