# Block Mmad Qgmm Mx
> [代码位置](../../../../include/blaze/gemm/block/block_mmad_qgmm_mx.h)

## 功能说明
MX 量化 Grouped Matmul 的 Block 组件，基于 Tensor API 实现。普通 MX 由 AIC 计算；双级量化使用 AIC/AIV 协同执行。
组件负责单核 block 内的 A/B、ScaleA/ScaleB 搬运与 L0 tile 级 MX Mmad 计算，并处理 bias；
融合 SwiGLU 路径还可同时计算权重左右两个 N 半区，并将两个结果拼接写入 UB。

**继承思路参考**：[Block Mmad 公共框架](./block_mmad.md)

## 特殊约束

### 调度策略限制
仅支持 `GroupedMatmulWithScaleMx` 调度策略，不用于 Basic、QBMM 或 StreamK 路径。

### 量化数据类型支持
支持以下典型 MX 量化输入类型：
- `fp4x2_e2m1_t`
- `fp4x2_e1m2_t`
- `fp8_e5m2_t`
- `fp8_e4m3fn_t`
- `hifloat4x2_t`

A/B 支持同位宽的 MXFP4、MXFP8 或 HiF4×HiF4 组合，以及 `AType=fp8_e4m3fn_t`、
`BType=fp4x2_e2m1_t` 或 `hifloat4x2_t` 的 MXA8W4 / MxA8HiF4 组合。
其中，ND A / ZN B / DN ScaleB 的原生混合输入覆盖路径仅支持 9201/9202 架构。

MXA8W4 / MxA8HiF4 的 A/B 按各自数据类型执行 MX Mmad，L1 缓冲区大小和 L1/L0 的 C0 分别按A/B 类型计算；
FP8 的 C0 为 32，FP4/HiF4 为 64。Bias 支持 `half`、`bfloat16_t`、`float`，
其中 `half`、`bfloat16_t` 在从 L1 搬入 BiasTable 时转换为 `float`。

### Scale 类型
ScaleA/ScaleB 分别由 A/B 类型决定：MXFP4/MXFP8 使用 `fp8_e8m0_t`，每 K64 使用两个 scale；
HiF4 使用 32 位 `AscendC::hif4_scale`，每 K64 使用一个 scale。

### MTE2 预分配

ND A / ZN B 的 MXA8W4 / MxA8HiF4 路径中，A、B、ScaleA、ScaleB 和 bias 从 GM 搬入 L1 时，根据当前 tile 的 A/B
搬运量和 K 维大小选择 MTE2 预分配模式：

```cpp
aBytes = curM * min(K, kAL1)
bBytes = curN * min(K, kBL1) / 2
enable = (aBytes + bBytes < 128 KiB) || (K <= 1024)
```

`curM`、`curN` 为当前 tile 的 M/N 维大小，`K` 为当前 group 的 K 维大小；
`aBytes`、`bBytes` 分别为 A/B 单轮搬运的字节数。
`enable` 为 `true` 时，使用 `Tile::CopyGM2L1TraitPreAllocation` 启用预分配；
为 `false` 时使用默认搬运模式。

普通同位宽 MXFP8/MXFP4 在 A6 GroupedMatmul 中沿用公共 K 对齐策略，
A、B、ScaleA、ScaleB 和 bias 直接选择预分配搬运，无需计算上述动态门槛。
双级量化、DN A / ND B 混合位宽 InplaceAdd 和 SwiGLU 拼接路径保留默认搬运模式。

HiF4×HiF4 的非拼接计算路径按 L1 配置的 K 长度计算 A/B 字节数，并使用独立的预分配条件：

```cpp
aBytes = ElementsToBytes<AType>(curM * kAL1)
bBytes = ElementsToBytes<BType>(curN * kBL1)
enable = aBytes + bBytes <= 128 KiB
```

HiF4 的 `ElementsToBytes` 按每字节两个元素向上取整。此分支直接使用 `kAL1`、`kBL1`，
不与 `K` 取最小值；字节数之和等于 128 KiB 时仍启用预分配，且没有 `K <= 1024` 时直接启用的条件。

### 计算模式
普通 MX 的 MMAD 在 AIC 执行；双级量化策略下，AIC 生成分段 partial，AIV 通过 epilogue 完成外层 scale、FP32 累加、bias 和输出。

### 输出目标
默认将结果直接输出到 GM；当 `TensorC` 位于 UB 时，使用 MIX Split-M copy trait 将 float
L0C 结果写到双 AIV 可见的 UB，供融合 Epilogue 消费。

### N 拆分输出

`GroupedMatmulWithScaleMx` 的第五个模板参数 `SplitOutput_` 默认为 `false`。设为 `true` 时，
普通 MX GMM 可在满足以下条件时将当前 N tile 的 256 列拆为两个 128 列面板：

- 输出位于 GM，不启用原子累加、bias 或 L0C 双缓冲。
- `kAL1 >= kBL1`，且当前 N tile 的实际宽度为 256。
- 当前 M tile 为正数、16 对齐，且 `curM * 256 * sizeof(float)` 不超过 L0C 容量。
- `baseK > 0`，且当前 group 的 K 能被 `baseK` 整除。

两个面板共享每个 K-L0 tile 的 A 和 ScaleA 搬运，在最后一个 K-L0 tile 中分别完成 MMAD 后立即通过 Fixpipe 写回对应的 GM 面板。
任一条件不满足时，使用原有整块计算和输出路径。

### SwiGLU 双源拼接

- `LayoutB_` 可直接传入 B 布局，也可传入 `tuple<LayoutB, LayoutScaleB>`。当 B 为 NZ/ZN 时，
  `LayoutScaleB` 仍分别使用 `scaleb_nd_layout_ptn` / `scaleb_dn_layout_ptn`。
- 融合路径把完整 N 维平均拆成左右两个半区。`gmBLeft/gmBRight` 与
  `gmScaleBLeft/gmScaleBRight` 必须分别指向两个半区的同一 M/K 窗口。
- 普通 NZ/ZN Tensor 使用双源 overload；该 overload 通过编译期校验拒绝其他 B 布局。
  ND/DN 可使用单源 overload，由 `CopyConcatGM2L1` 按完整 N 的 stride 取得右半区。
- 提供自定义 `CopyConcatGM2L1` 搬运重载的 Tensor view（例如 MegaMoe 的
  `Gmm1NzWeightView`）继续使用单源 overload；编译期 `HasDualSource` 门控保留
  其自定义搬运，不将该 view 转交普通 NZ/ZN 双源 Tensor Copy。
- `singleShape` 的 N 是单个半区宽度；拼接后的 L1 B、ScaleB 和 UB C 的 N 宽度均为其 2 倍，
  即 UB 输出逻辑形状为 `[blockM, 2 * blockN]`。
- 普通 NZ/ZN 双源 Tensor 在按需补零后，通过 tensor_api NZ2NZ/ZN2ZN 分别搬运左右半区。
  单源 view 始终使用 `CopyConcatGM2L1` 通用拼接。

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| `TRANS_A` | A 是否转置 |
| `TRANS_B` | B 是否转置 |
| `C0_SIZE_A` / `C0_SIZE_B` | A/B 各自的 C0 对齐大小，FP4/HiF4 为 64，FP8 为 32 |
| `IS_MX_A8W4` | 当 A 为 ND 布局的 FP8 E4M3、B 为 ZN 布局的 FP4 E2M1 或 HiF4，且 ScaleB 为 DN 布局时取 `true` |
| `SCALE_C0` | MXFP4/MXFP8 Scale 的 C0 对齐大小，为 2 |
| `SCALE_BUFFER_NUM` | Scale 双缓冲数量 |
| `HALF_L0_SIZE` | L0A/L0B 半缓冲大小 |
| `HALF_L0C_SIZE` | L0C 半缓冲大小 |

## 特殊类型别名

| 别名 | 含义 |
|------|------|
| `ProblemShape` | 当前 group 的问题规模 |
| `BlockShape` | 单核 block 形状 |
| `MxL0AType` | A 在 L0 中的数据类型 |
| `MxL0BType` | B 在 L0 中的数据类型 |
| `LayoutB` | `LayoutB_` 的 B 数据布局；tuple 形式取第 0 项 |
| `LayoutScaleB` | ScaleB 的 GM 布局；tuple 形式取第 1 项，否则按 B 是否转置推导 |

## 特殊数据结构

### Params
```cpp
struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR bGmAddr;
    GM_ADDR cGmAddr;
    GM_ADDR biasGmAddr;
    GM_ADDR scaleAGmAddr;
    GM_ADDR scaleBGmAddr;
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `aGmAddr` | A 的 GM 地址 |
| `bGmAddr` | B 的 GM 地址 |
| `cGmAddr` | C 的 GM 地址 |
| `biasGmAddr` | bias 的 GM 地址，可为空 |
| `scaleAGmAddr` | A 对应的 per-token scale 地址 |
| `scaleBGmAddr` | B 对应的 per-group scale 地址 |

### L1Params
```cpp
struct L1Params {
    uint64_t kAL1;
    uint64_t kBL1;
    uint64_t scaleKL1;
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `kAL1` | A 的 L1 K 轴切分 |
| `kBL1` | B 的 L1 K 轴切分 |
| `scaleKL1` | ScaleA/ScaleB 共享的 L1 K 轴切分 |

参数约束：

- `kAL1`、`kBL1`、`scaleKL1` 均需大于 0。
- `kAL1`、`kBL1` 建议按 `MXFP_DIVISOR_SIZE`（64）对齐；末尾 K tail 由实现内部 padding 处理。
- 当 `kAL1 >= kBL1` 时，外层按 `kAL1` 复用 A，要求 `kAL1` 是 `kBL1` 的整数倍。
- 当 `kBL1 > kAL1` 时，外层按 `kBL1` 复用 B，要求 `kBL1` 是 `kAL1` 的整数倍。
- `scaleKL1` 必须不小于外层 L1 K 窗口 `max(kAL1, kBL1)`，且应为该外层窗口的整数倍；Scale 只在 `scaleKL1` 边界搬运一次，并在窗口内复用。

### MmadParams
```cpp
struct MmadParams {
    BlockShape tileShapeL0;
    L1Params l1Params;
    bool isBias;
    bool enableL0cPingPong;
    uint8_t l1BufferStage{DOUBLE_BUFFER_COUNT};
};
```

参数说明：

| 参数 | 说明 |
|------|------|
| `tileShapeL0` | L0 tile 形状 |
| `l1Params` | A、B 和 Scale 的 L1 K 轴切分参数 |
| `isBias` | 是否计算 bias |
| `enableL0cPingPong` | 是否启用 L0C ping-pong |
| `l1BufferStage` | A/B 的 L1 缓冲级数，默认值为 `DOUBLE_BUFFER_COUNT` |

`l1BufferStage` 取值说明：

- `DOUBLE_BUFFER_COUNT`：使用双缓冲，L1 占用较小，也是默认配置。
- `TRIPLE_BUFFER_COUNT`：使用三缓冲，增加 A/B 搬运与计算的流水重叠，以提升性能。
- 仅值为 `TRIPLE_BUFFER_COUNT` 时启用三缓冲；其他值均按双缓冲处理。
- 该字段只控制 A/B 的 L1 缓冲级数，ScaleA/ScaleB 仍使用 `SCALE_BUFFER_NUM` 指定的双缓冲。
- 启用三缓冲前，调用方应通过 tiling 确认 L1 空间可以容纳对应布局；空间不足时应设置为 `DOUBLE_BUFFER_COUNT`。

## 特殊成员方法

### Init 函数
```cpp
__aicore__ inline void Init(
    const ProblemShape& problemShape,
    const MmadParams& params)
```

功能：
- 初始化当前 group 的 `m/n/k`
- 设置 L0 tile 和 L1 切分参数
- 根据 `l1BufferStage` 初始化并重置组内双缓冲或三缓冲状态

### UpdateParamsForNextProblem 函数
```cpp
__aicore__ inline void UpdateParamsForNextProblem(const ProblemShape& problemShape)
```

功能：
- 在 grouped matmul 切换到下一个 group 时刷新 `m/n/k`
- 保持同一个 block 组件在不同 group 间复用

### operator() 函数

```cpp
template <typename TensorA, typename TensorB, typename TensorScaleA,
          typename TensorScaleB, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(
    const TensorA& gmA, const TensorB& gmB,
    const TensorScaleA& gmScaleA, const TensorScaleB& gmScaleB,
    const TensorBias& gmBias, const TensorC& gmC,
    const BlockShape& blockShape);
```

普通 MX 使用原有接口处理一个单核 block；输入 tensor 由 kernel 完成 slice。普通 MX 的 bias、最终输出与面板输出行为保持不变。

### operator() 重载（双级 MX）

```cpp
template <class PartialTiles_, class TensorA_, class TensorB_, class TensorScaleA_, class TensorScaleB_,
          class TensorPartial_, uint32_t BufferCount, class Channel_>
__aicore__ inline void operator()(
    const TensorA_& gmA, const TensorB_& gmB,
    const TensorScaleA_& gmScaleA, const TensorScaleB_& gmScaleB,
    const TensorPartial_ (&partialBuffers)[BufferCount],
    const BlockShape& blockShape, uint64_t totalK, uint64_t segmentK, Channel_& channel);
```

`PartialTiles_` 由 Kernel 显式指定，要求支持 `(rows,cols)` 构造、嵌套 `Tile` 类型和 `Next(Tile&)`；`Tile` 提供 `m/n/rows/cols`。Kernel 将同一个私有遍历器类型传给生产端和消费端，保证微块顺序一致。BlockMmad 不依赖 BlockScheduler 或具体 Kernel 类型。

`Channel_` 通过模板推导，要求提供 `BufferIndex/Acquire/Publish`。`Publish` 发出 ready 后推进本地通道序号。`partialBuffers` 是 Kernel 从 Epilogue 获取的 FP32 UB Tensor 视图数组，包含 128×128 微块和 split-M 所需的行对齐。BlockMmad 按缓冲区编号选择视图，并按微块行数切片，UB 地址及列 pitch 由 Epilogue 确定。

仅由双级策略的 AIC 调用。接口复用 `RunL1AOuter` 的 L1 循环、搬运和 scale 缓存，使用 Kernel 下发的 `totalK` 和 `segmentK` 决定 K 范围及 A/B 条带长度。每段按 N/M 顺序生成最多 128×128 的 FP32 partial，跨段归约由 Epilogue 完成。

通道维护两个 UB 部分和缓冲区 的 credit 和 ready/ack。BlockMmad 用自身计数器轮转三路 L0C。两个计数各自跨输出块和专家延续。Kernel 在 AIV 初始化通道 credit，在 AIC 完成后回收 credit。Epilogue 管理 partial 布局、level0 scale、FP32 跨段归约、最终 bias 和 cast。

初始化、scale 与同步接口见 [BlockEpilogueDualLevelScale](../../epilogue/block/block_epilogue_dual_level_scale.md)。

### SwiGLU 拼接 operator() 函数

```cpp
template <typename TensorA, typename TensorB, typename TensorScaleA,
          typename TensorScaleB, typename TensorUbC>
__aicore__ inline void operator()(
    TensorA gmA, TensorB gmBLeft, TensorScaleA gmScaleA,
    TensorScaleB gmScaleBLeft, TensorUbC& ubC,
    const BlockShape& singleShape);

template <typename TensorA, typename TensorB, typename TensorScaleA,
          typename TensorScaleB, typename TensorUbC>
__aicore__ inline void operator()(
    TensorA gmA, TensorB gmBLeft, TensorB gmBRight,
    TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft,
    TensorScaleB gmScaleBRight, TensorUbC& ubC,
    const BlockShape& singleShape);
```

功能：

- 第一个 overload 供 ND/DN 单源拼接路径及提供自定义搬运重载的 Tensor view 使用。
- 第二个 overload 供 NZ/ZN 双源路径使用，左右 B 和 ScaleB slice 均由 Kernel/Scheduler 显式传入。
- 按拼接后的 N 宽度执行 MMAD，结果按 `[left, right]` 顺序写入同一 UB，供 SwiGLU Epilogue 使用。

## 调用示例

### 组件组装
```cpp
using AType = fp8_e4m3fn_t;
using BType = fp8_e4m3fn_t;
using CType = float;
using BiasType = float;

using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nz_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutBias = asc::te::nd_ext_layout_ptn;

using DispatchPolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<0>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;
```

### 组件初始化
```cpp
BlockMmad blockMmad;

BlockMmad::ProblemShape problemShape{m, n, k, 0};
BlockMmad::BlockShape tileShapeL0{baseM, baseN, baseK, 0};
BlockMmad::L1Params l1Params{kAL1, kBL1, scaleKL1};
uint8_t l1BufferStage = TRIPLE_BUFFER_COUNT;
BlockMmad::MmadParams params{tileShapeL0, l1Params, isBias, enableL0cPingPong, l1BufferStage};

blockMmad.Init(problemShape, params);
```

### 组件执行
```cpp
auto gmBlockA = gmA.slice(...);
auto gmBlockB = gmB.slice(...);
auto gmBlockScaleA = gmScaleA.slice(...);
auto gmBlockScaleB = gmScaleB.slice(...);
auto gmBlockBias = gmBias.slice(...);
auto gmBlockC = gmC.slice(...);

const int64_t blockK = problemK;
BlockMmad::BlockShape blockShape{blockM, blockN, blockK, 0};
blockMmad(gmBlockA, gmBlockB, gmBlockScaleA, gmBlockScaleB, gmBlockBias, gmBlockC, blockShape);
```

## 数据流
```text
GM(A/B) + GM(ScaleA/ScaleB) + GM(Bias)
    -> L1
    -> L0A/L0B + Scale Buffer
    -> MmadTraitMX
    -> L0C
    -> GM(C) 或 UB(C，MIX Epilogue)

SwiGLU NZ/ZN：
GM(A) + GM(B-left/B-right) + GM(ScaleA/ScaleB-left/ScaleB-right)
    -> 拼接 L1 B/ScaleB
    -> 按拼接后的 N 宽度执行 Mmad
    -> UB([blockM, 2 * blockN])
```

## 适用场景
- MX 量化 grouped matmul 的 tensor_api kernel
- group 间 `m/n/k` 动态变化的场景
- 同时处理输入 scale 与权重 scale 的 grouped matmul 场景
