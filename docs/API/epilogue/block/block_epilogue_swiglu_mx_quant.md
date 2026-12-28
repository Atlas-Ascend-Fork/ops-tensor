# Block Epilogue SwiGLU MX Quant

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_swiglu_mx_quant.h)

## 功能说明

`BlockEpilogueSwigluMxQuant` 在 AIV 上读取 AIC 通过 Fixpipe 写入 UB 的两路 FP32 矩阵乘结果，执行 SwiGLU。

- 非量化 GMM 支持单 AIV 处理完整块或双 AIV 沿 M 分工。结果直接转为 FP16 或 BF16 写入 `y`，不生成 scale。
- MX 量化输出路径将激活值转为 BF16，按 N 轴每 32 个元素生成一个 E8M0 scale，输出 MXFP8 或 MXFP4 `y` 与 `yScale`。Ascend 950 使用 AIC:AIV=1:2，两个 AIV 沿 M 轴分工；DAV9201 使用 1:1，单个 AIV 处理整个 M tile。

输入 UB 的逻辑布局为 `[M, 2*N]`，前 `N` 列为激活分支 left，后 `N` 列为右分支 right；
输出布局为 `[M, N]`。可选的 expert smooth 在 FP32 SwiGLU 后、BF16RNE 前相乘。

## 模式边界

支持以下模式：

- `swigluMode=0`：
  `left / (1 + exp(-left)) * right`。
- `swigluMode=2`：
  `min(left, clampLimit) / (1 + exp(-gluAlpha * min(left, clampLimit)))`
  再乘 `clamp(right, -clampLimit, clampLimit) + gluBias`。

非量化 GroupedMatmulActivation 和 V3 接口均使用 mode 2。mode 0 供 V2 内部兼容使用。

## 模板参数

```cpp
template <typename DataTypeOut_, typename DataTypeIn_ = float,
          typename DataTypeScale_ = fp8_e8m0_t,
          bool DirectOutput_ = false, bool EnableSmoothScale_ = false,
          bool A8W4V3Fast_ = false>
class BlockEpilogueSwigluMxQuant;
```

`DataTypeOut_` 为直接输出或量化输出类型（量化支持 `fp8_e4m3fn_t`、`fp8_e5m2_t`、`fp4x2_e2m1_t` 或 `fp4x2_e1m2_t`）；`DataTypeIn_` 为 FP32 矩阵乘中间结果类型 `float`。第四参数 `DirectOutput_=true` 时跳过 MX 量化和 `yScale` 写回。第三参数还决定非量化直出的 UB 布局，组装时需区分以下场景。

| 场景 | `DataTypeOut_` | `DataTypeScale_` | `DirectOutput_` |
|---|---|---|---|
| 非量化 GMM + SwiGLU | `half` 或 `bfloat16_t`，与 X 和 Weight 一致 | **`void`** | `true` |
| 既有 QGMM BF16 直出 | `bfloat16_t` | `fp8_e8m0_t` | `true` |
| MXFP8 输出 | `fp8_e4m3fn_t` 或 `fp8_e5m2_t` | `fp8_e8m0_t` | `false` |

非量化组合需显式实例化 `BlockEpilogueSwigluMxQuant<T, float, void, true>`。沿用量化直出类型会遗漏单 AIV 大块的 UB 预留。`KernelGroupedMmadNoQuant` 的 SwiGLU 组合会在编译期拒绝该用法。

第五参数 `EnableSmoothScale_` 默认为 false。为 true 时启用激活前的 inputScale 恢复及可选 expert smooth，不能与
`DirectOutput_=true` 组合。MX A8W4 融合路径使用
`<fp8_e4m3fn_t,float,fp8_e8m0_t,false,true,true>`。
第六参数 `A8W4V3Fast_` 由 V3 A8W4 FP8 输出路径显式开启，启用独立 UB 布局、smooth 缓存及合并量化步骤。950 使用分段输出双缓冲；DAV9201 使用整 tile 单输出缓冲。DAV9201 普通 MX 量化路径使用两个输出槽位。

## 参数结构

```cpp
struct Params {
    GM_ADDR yGmAddr{nullptr};
    GM_ADDR yScaleGmAddr{nullptr};
    uint32_t baseM{0};
    uint32_t baseN{0};
    uint32_t scaleAlg{0};
    uint32_t swigluMode{0};
    float clampLimit{7.0F};
    float gluAlpha{1.702F};
    float gluBias{1.0F};
    float dstTypeMax{0.0F};
    GM_ADDR smoothScaleGmAddr{nullptr};
    float inputScale{1.0F};
    Params() = default;
};
```

| 参数 | 说明 |
| --- | --- |
| `yGmAddr` | Y 的 GM 地址，必须非空；MX 量化输出支持 FP8 或 FP4 |
| `yScaleGmAddr` | MX 量化输出必须提供 E8M0 地址；直接输出时不读取、不写回，填 `nullptr` |
| `baseM/baseN` | 非量化直出必须传完整的 `mmParams.mL1/nL1`，两者均为正。禁止使用默认零值、半宽、分给单个 AIV 的行数或尾块实际尺寸。量化组合保持原约定 |
| `swigluMode` | 非量化 GroupedMatmulActivation 和 V3 填 2；V2 兼容 mode 0 |
| `clampLimit` | mode 2 裁剪上限；V3 要求有限且大于 0 |
| `gluAlpha` | mode 2 sigmoid 输入缩放系数；V3 要求为有限 float |
| `gluBias` | mode 2 gate 偏置；V3 要求为有限 float |
| `scaleAlg` | 非量化直出填 0 占位。V3 公开 0（OCP）或 1（cuBLAS） |
| `dstTypeMax` | V3 MXFP8 固定为 0；当前 V3 计算不使用其他值 |
| `smoothScaleGmAddr` | 尾部新增，可选 FP32 `[E,NOut]` 地址；启用 smooth 模板后读取，空地址等价全 1 |
| `inputScale` | 尾部新增，默认 1；启用 smooth 模板时在激活前乘左右两分支，MX A8W4 新 Kernel 内部自动设置局部值为 64 |

`scaleAlg` 仍为第五字段，原有字段顺序和默认值不变；两个新字段追加在 Params 尾部。
`EnableSmoothScale_=false` 时忽略 smooth 地址和 inputScale。
`GmmWeightQuantMxKernel::RunEpilogue` 在AIV初始化时复制 epilogue Params，将局部
`inputScale` 设为 64 后调用 `Init`，随后跨tile复用对象，wrapper 无需手填补偿；调用方原始 Params
和共享 epilogue 的默认值 1 保持不变。
启用时即使 smooth 地址为空，仍执行 inputScale 恢复。恢复后再计算
`a=min(left,clampLimit)`，分子和 `exp(-gluAlpha*a)` 都使用裁剪后的 a。
FP32 SwiGLU 结果乘 expert/channel smooth 后才转为 BF16RNE，不可先舍入再乘 smooth。

`OutputOffsets` 的 `yOffset` 和 `yScaleOffset` 分别是对应输出中的元素偏移，
用于定位当前 group 和 tile 的写回位置。

MX 量化输出路径复用 [Tile::MxQuant](../tile/arch35/mx_quant.md) 的 `GroupMaxExp`、
`GenScale`、`Quantize` 和 `TransScaleLayout`，只选择 OCP 或 cuBLAS 算法，
没有动态 dtype range 分支。调用方必须校验 `scaleAlg=0/1` 和 `dstTypeMax=0`，
不能把共享 Tile 的 `DYN_DTYPE_RANGE` 能力作为 V3 WeightNZ 的公开能力。

## Shape 与输出布局

设当前 group 的矩阵乘完整宽度为 `NFull=2*NOut`：

| 数据 | shape / 行距 |
| --- | --- |
| L0C→UB 输入 | 逻辑 `[blockM, 2*blockN]`，两个 N 半区连续 |
| y | `[M, NOut]`，当前 tile 仅写有效 `blockM*blockN` |
| yScale（仅 MX 量化输出） | `[M, ceil(NOut/64), 2]` |
| 激活结果 | 直出使用输出类型，MX 量化前使用 BF16。UB 单行按 `Align64(blockN)` 存放 |
| 每行有效 scale（仅 MX 量化输出） | `ceil(blockN/32)`，按 32B 行块写回 |

Split-M Fixpipe 要求复制行数为偶数。组件会为奇数 M tile 创建偶数行的 UB
视图，AIV 仍按原始逻辑行数计算并忽略 padding 行。

## 公共接口

### `GetAccumulatorTensor`

```cpp
auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
```

返回供 AIC 写入的 `[ceil_align(params.rows,2), 2*params.cols]` float UB Tensor。默认路径从 UB 偏移0开始；A8W4 快速路径的 FP32 输入在950从64 KiB开始，在DAV9201从0开始。

### `Init`

```cpp
void Init(const Params& params);
```

AIV 保存输出地址和量化参数并规划 UB；AIC 直接返回。

### `UpdateNextProblem`

```cpp
void UpdateNextProblem(const ProblemShape& problemShape);
```

更新当前输出 `NOut` 和每行 `yScale` stride。

### `UpdateGlobalAddr`

```cpp
void UpdateGlobalAddr(const OutputOffsets& baseOffsets);
```

按当前 group 的基础偏移更新 `y/yScale` GM 地址。FP4 输出的逻辑行宽、group 基础偏移和 N tile 偏移须按两个 FP4 元素打包一字节的边界对齐。

### `SetSmoothScaleOffset`

```cpp
void SetSmoothScaleOffset(int64_t offset);
```

选择 smooth 的 expert 行和通道 tile，offset 按 FP32 元素计；初值为 0。
对 `[E,NOut]` smooth，调用方在执行 tile 前传入
`expert*NOut+tileNOffset`，不加 token 行偏移。`UpdateGlobalAddr` 只改变输出基址，
不会自动更新 smooth 偏移。默认smooth路径在 `operator()` 中搬入当前有效通道的一行 FP32 smooth，
等待 MTE2→V 后在每个有效 M 行广播复用；空 smooth 地址不触发搬运。
快速路径还提供`PrefetchSmoothScale(columns)`：缓存记录已加载的列数。同一expert和通道偏移下，请求宽度不超过缓存范围时直接复用；请求宽度增大时重新搬入，避免64列缓存被误用于128列计算。偏移改变时清空缓存范围。

### `operator()`

```cpp
void operator()(const BlockShape& blockShape, const OutputOffsets& outputOffsets);
```

执行当前 tile 的 SwiGLU 并写回 GM。仅 MX 量化输出执行量化与 scale 布局转换。

`operator()` 返回后，由所属 Kernel 完成输入 UB 复用通知，零行 AIV 也遵循此流程。
既有 QBMM 路径执行 `NotifyCube()`，详见 [QBMM Kernel 同步约定](../../gemm/kernel/kernel_qbmm_mx_activation_quant.md#输入-ub-复用通知的所有权)。
新 [GmmWeightQuantMxKernel 后处理分支](../../gemm/kernel/kernel_wqgmm_mix_weight_prologue.md) 则由Prologue阶段交接保护共享输入UB，并持续复用Epilogue对象；输出槽位在950 fast双槽路径使用本地事件5/6，在DAV9201 fast单槽路径仅使用本地事件5（DAV9201普通MX双槽使用事件0/1）。
输出与 scale 的搬出由本组件的流水事件保护。

## 资源与校验边界

### 非量化直出的 UB 容量

外层组装示例见 [非量化 SwiGLU 的后处理组装](../../gemm/kernel/kernel_grouped_matmul.md#非量化-swiglu-的后处理组装)。使用单 UB 槽时，上一块的输出搬运可能与下一块的 Fixpipe 输入重叠执行，两个区域必须分开。以下容量均为每个 AIV 的字节数，按最大分块预留。

| 项目 | 单 AIV | 双 AIV |
|---|---|---|
| 最大处理行数 `R` | `baseM` | `ceil(baseM/2)` |
| FP32 输入区 | `R * baseN * 4` | `R * baseN * 4`，须不超过 128 KiB |
| 输出起始偏移 | `max(128 KiB, baseM * baseN * 4)` | 128 KiB |
| FP16/BF16 输出预留 | `R * Align64(baseN/2) * 2` | `R * Align64(baseN/2) * 2` |

例如 `baseM=256, baseN=256` 时，单 AIV 输入占 256 KiB，输出占 64 KiB，共需 320 KiB。双 AIV 每个输入占 128 KiB，输出占 32 KiB，共需 160 KiB。Host 需确认输入对齐、输出起始偏移加输出预留不超过可用 UB。Kernel 的尺寸一致性检查无法代替硬件容量校验。独立调用本组件时也应在 `Init` 前完成上述检查，并保证 `Params` 在调用期间有效。

### MX 量化输出

普通 MX 路径要求每个 AIV 的单侧 `M*Align64(N)` 不超过 16384 个元素。A8W4 快速路径的资源如下：

| 区域 | Ascend 950 | DAV9201 |
| --- | --- | --- |
| AIC:AIV | 1:2 | 1:1 |
| 输入 FP32 | 从64 KiB开始，与prologue分阶段复用 | [0,256 KiB)，256行全tile |
| BF16激活结果 | 独立分段处理 | [256,320 KiB) |
| 最大指数 / raw scale / 倒数 | 192 KiB / 96 KiB / 97 KiB | 320 KiB / 322 KiB / 323 KiB |
| FP8输出 | 212 KiB开始，双槽 | [325,357 KiB)，单槽 |
| 打包scale | 196 KiB开始，双槽 | [357,365 KiB)，单槽 |
| smooth行 | 246 KiB开始，最多512 B | 365 KiB开始，最多512 B |
| UB容量上限 | 248 KiB | 376 KiB |

950 MX A8W4 prologue 使用64 KiB输入区与128 KiB转换输出区，按阶段交接共享输入。DAV9201 在后处理阶段使用独立的整 tile 布局。输出槽复用均在 MTE3 完成后进行。DAV9201 普通 MX 的双槽与 fast 路径的单槽分别管理事件。

Blaze Epilogue 是设备侧 `void`
组件，不返回 ACLNN 状态码。必选输出地址及所有属性的合法性由上层
ACLNN/tiling 校验；必选空指针由上层按接口规范返回 `161001`。

本文描述当前源码契约，不代表新增 smooth 路径已通过设备编译或 NPU 验证。

旧 `GetL0c2UbTensor` 和 `GetConcatL0c2UbTensor` 保留兼容，按主线标记废弃；新调用使用 `GetAccumulatorTensor`。OCP 使用 `zeroScaleOnZeroExp=false`。

## DAV9201调度

DAV9201调用层使用MIX_AIC_1_1；一个AIV处理整个M tile。950保留MIX_AIC_1_2及双AIV split-M。
调用层通过已有CopyL0C2UBTraitMix选择相应结果搬运，并按架构匹配同步信号，
不得在1:1路径等待不存在的第二个AIV。M方向仍保留Fixpipe所需的行数对齐，避免奇数M的UB视图不匹配。
