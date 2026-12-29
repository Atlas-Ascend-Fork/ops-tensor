# Kernel QBMM Per-tensor StreamK

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_pertensor_streamk.h)

## 功能说明

QBMM per-tensor StreamK的独立`GemmUniversal`特化，负责组装和协调：

- `BlockSchedulerMatmulStreamK`：划分M/N tile和K分片；
- 复用`block_mmad_a8w8_fixpipe_quant.h`中的QBMM BlockMmad：Data Parallel（DP）block直接反量化
  并写入C，StreamK（SK）block将当前K分片的累加结果写入workspace；
- `BlockEpilogueQbmmPertensorStreamK`：AIV归约并反量化；
- AIC→AIV跨核同步。

该Kernel与MX StreamK的scale数据流不同，因此使用独立文件和独立schedule tag，不依赖`kernel_qbmm_streamk.h`。

## 特化条件

```cpp
template <
    class ProblemShape,
    class BlockMmad,
    class BlockEpilogue,
    class BlockScheduler>
class GemmUniversal<
    ProblemShape,
    BlockMmad,
    BlockEpilogue,
    BlockScheduler,
    enable_if_t<
        is_same_v<
            KernelQbmmPertensorMultiBlockStreamK,
            typename BlockMmad::DispatchPolicy::ScheduleType> &&
        is_same_v<
            KernelQbmmPertensorMultiBlockStreamK,
            typename BlockEpilogue::DispatchPolicy::ScheduleType>>>;
```

BlockMmad和BlockEpilogue的schedule tag必须同时为`KernelQbmmPertensorMultiBlockStreamK`，防止与普通Matmul StreamK或MX StreamK错误组合。

## 模板组件

| 组件 | 要求 |
|------|------|
| `ProblemShape` | `(M, N, K, B)`四维Shape |
| `BlockMmad` | `MatmulWithScaleFixpipeQuant<FullLoadMode, false, KernelQbmmPertensorMultiBlockStreamK>`特化 |
| `BlockEpilogue` | `BlockEpilogueQbmmPertensorStreamK` |
| `BlockScheduler` | `BlockSchedulerMatmulStreamK<ProblemShape>` |

## 编译期dtype/format约束

Kernel在模板实例化入口通过`static_assert`校验：

- A/B支持`int8_t`同型、`hifloat8_t`同型，以及`fp8_e4m3fn_t` / `fp8_e5m2_t`的FP8组合；
- C支持`half`、`bfloat16_t`和`float`；
- BlockMmad与BlockEpilogue的输出和workspace类型必须一致；
- `LayoutA`支持ND/DN，`LayoutB`支持ND/DN/NZ/ZN，`LayoutC`仅支持`nd_ext_layout_ptn`。

Kernel不额外校验bias类型、`LayoutBias`、scale类型或bias/scale配对关系。scale的存储类型、
实际启用的量化模式及MMAD/Epilogue参数仍须遵循下文所述的数据流要求；通过模板校验不代表
任意bias/scale组合都具备运行时支持。

不满足上述范围的组合会在编译期返回包含具体组件和类型/格式要求的错误信息，不再进入深层模板实例化。

## Params

```cpp
struct Params {
    ProblemShape problemShape;
    BlockMmadParams blockMmadParams;
    BlockEpilogueParams epilogueParams;
    BlockSchedulerParams schParams;
};
```

### BlockMmadParams

保存A/B/C、bias和scale地址。Kernel使用scheduler参数初始化共享QBMM BlockMmad，并将per-tensor scale转换为DP Fixpipe所需的scalar scale。

### BlockEpilogueParams

保存最终输出、workspace、X2 scale、可选X1 per-tensor标量和AIV bias。

### BlockSchedulerParams

```cpp
struct Params {
    int64_t usedCoreNum;
    int64_t baseM;
    int64_t baseN;
    int64_t baseK;
    int64_t singleCoreK;
    int64_t kL1;
    uint8_t isHf32;
    uint32_t l2CacheMode;
};
```

## 核心接口

### operator()

```cpp
__aicore__ inline void operator()(Params const& params);
```

执行流程：

1. 检查`usedCoreNum > 0`且batch为1；
2. `Init()`解析问题规模和GM地址；
3. 构造StreamK scheduler；
4. AIC执行`ProcessOnAic()`；
5. AIV执行`ProcessOnAiv()`。

### AIC流程

`ProcessOnAic()`：

1. 初始化BlockMmad；
2. 计算DP block数、tail StreamK block数；
3. 使用`GetActualBlockIdx()`调整尾部StreamK block的执行顺序；
4. Slice当前A/B/C/bias tile；
5. 为SK K分片建立workspace tensor；
6. 调用共享BlockMmad：DP经Fixpipe反量化写C，SK将当前K分片的累加结果写入workspace；
7. 所有AIC完成后设置AIC→AIV flag。

### AIV流程

`ProcessOnAiv()`：

1. 根据tail M/N tile数和`skBlockNums`计算需要参与的AIV；
2. 等待AIC完成flag；
3. 初始化专用epilogue；
4. 归约workspace、应用scale/bias、写最终输出。

## Workspace布局

每个StreamK block预留一个固定的`256 × 256` tile区域：

```text
workspace block offset
    = streamKBlockIndex × 256 × 256
```

实际tensor形状为当前`singleCoreShape`，N轴stride对齐到：

```text
GetVecLen() / sizeof(WorkspaceType)
```

`WorkspaceType`由BlockMmad与BlockEpilogue共同约定：

- int8输入：int32；
- FP8/HiFloat8输入：float。

## Bias处理

Kernel wrapper根据`BlockMmad::BIAS_IN_MMAD`将bias唯一分配到MMAD或AIV epilogue：

- int8输入的int32 bias进入MMAD；
- int8输入、单路FP32/BF16 scale配合同类型bias时，bias进入AIV epilogue；
- FP8/HiFloat8输入、整数编码scale配合FP32 bias时，bias进入MMAD；
- FP8/HiFloat8输入、双FP32 per-tensor scale配合FP32 bias时，bias进入AIV epilogue；
- 无bias时两侧均传入空地址。

MMAD bias只在StreamK的第0个K分片累加一次，其余分片不重复累加。

int8单路FP32/BF16 scale的同类型bias，以及FP8/HiFloat8双FP32 scale的
FP32 bias，都在反量化后处理。全SK（all-SK）调度下，每个block都先将未反量化的累加结果
写入workspace，再由AIV统一执行：

```text
INT8: 归约(分块累加结果) × X2 scale + 同类型 bias → 类型转换并写回
FP8/HiFloat8: 归约(分块累加结果) × X2 FP32 scale × X1 FP32 scale + FP32 bias → 类型转换并写回
```

DP block通过Fixpipe直接写C，不进入AIV epilogue，因此Host对该组合增加
all-SK约束。候选调度一旦包含DP block，就回退非StreamK MIX，避免漏加bias
或在输出cast之后才加bias。

无反量化后Bias（post-dequant bias）的双FP32 scale与纯Cube通路一致：DP和SK都先合并X2/X1 scale，
再对合并结果应用一次Fixpipe掩码。因此该场景允许DP+SK混合调度。

## 组件组装示例

完整可编译、可运行并带golden校验的示例见
[quant_batch_matmul_cube](../../../../examples/acl/quant_batch_matmul/quant_batch_matmul_cube/README.md)，
对应CSV场景为`qbmm_pertensor_streamk`。

```cpp
using AType = int8_t;
using BType = int8_t;
using X2ScaleType = float;
using CType = half;
using BiasType = int32_t;
using ProblemShape =
    asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using Layout = asc::te::nd_ext_layout_ptn;
using DispatchPolicy =
    Blaze::Gemm::MatmulWithScaleFixpipeQuant<
        0, false, Blaze::Gemm::KernelQbmmPertensorMultiBlockStreamK>;
using BlockScheduler =
    Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy,
    AType,
    Layout,
    AscendC::Std::tuple<BType, X2ScaleType>,
    Layout,
    CType,
    Layout,
    BiasType,
    Layout>;
using BlockEpilogue =
    Blaze::Epilogue::Block::BlockEpilogueQbmmPertensorStreamK<
        typename BlockMmad::WorkspaceType,
        CType,
        DispatchPolicy,
        X2ScaleType,
        float>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

### 参数准备与Kernel执行

```cpp
const bool hasBias = biasGM != nullptr;
const GM_ADDR biasMmadGM = hasBias && BlockMmad::BIAS_IN_MMAD ? biasGM : nullptr;
const GM_ADDR biasEpilogueGM = hasBias && !BlockMmad::BIAS_IN_MMAD ? biasGM : nullptr;

Kernel::Params params{};
params.problemShape = {m, n, k, 1};
params.blockMmadParams = {x1GM, x2GM, yGM, biasMmadGM, perTokenScaleGM, scaleGM};
params.epilogueParams = {
    yGM, workspaceGM, scaleGM, perTokenScaleGM, biasEpilogueGM,
    biasEpilogueGM != nullptr, biasDtype};
params.schParams.usedCoreNum = usedCoreNum;
params.schParams.baseM = baseM;
params.schParams.baseN = baseN;
params.schParams.baseK = baseK;
params.schParams.singleCoreK = singleCoreK;
params.schParams.kL1 = kL1;
params.schParams.isHf32 = isHf32;
params.schParams.l2CacheMode = l2CacheMode;

Kernel kernel;
kernel(params);
```

`perTokenScaleGM == nullptr`表示仅使用X2 per-tensor scale；非空时该地址表示可选的
X1 per-tensor标量，而不是shape为`{M}`的per-token scale。Bias必须根据
`BlockMmad::BIAS_IN_MMAD`只传给MMAD或AIV Epilogue中的一侧。

## 数据流

```text
AIC:
                         ┌─ DP → Fixpipe dequant → C GM
A/B GM → L1/L0 → Mmad ──┤
                         └─ SK → 未反量化的 L0C 结果 → workspace
                                              │
                                              └─ AIC→AIV flag
AIV:
workspace → split-K 归约 → X2 scale → X1 scale → 反量化后 Bias → 类型转换 → C GM
```

## 约束

- 当前通路为单batch StreamK组装，batch合法性由上层tiling保证；
- 仅支持`KernelQbmmPertensorMultiBlockStreamK` schedule；
- workspace大小和offset必须与固定`256 × 256` block约定一致；
- post-dequant bias组合只允许all-SK调度，不能进入DP+SK；
- shape、dtype、layout和StreamK划分必须经过算子tiling校验；
- 本Kernel不应与MX StreamK BlockMmad/Epilogue混用。
