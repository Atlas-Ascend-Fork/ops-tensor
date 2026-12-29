# Block Epilogue QBMM Per-tensor StreamK

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_qbmm_pertensor_streamk.h)

## 功能说明

QBMM per-tensor StreamK的专用AIV后处理模板。它拥有完整的vector后处理流程：

1. 从workspace读取同一输出tile的多个split-K raw partial；
2. 在UB中完成K分片归约；
3. 应用X2 per-tensor scale；
4. 当可选输入地址存在时应用一个X1 per-tensor标量scale；
5. 应用需要在反量化后相加的bias；
6. 转换为输出类型并写回C GM。

该模板不复用通用Matmul StreamK epilogue，也不复用非StreamK dequant epilogue；
但scale/bias数值计算链与它们复用同一个
[`Tile::Dequant<B32ToFpTag>`](../tile/arch35/dequant.md)，本模板只额外拥有workspace归约与
标量预合并（InitDequant）逻辑。

## 模板参数

```cpp
template <
    class WorkspaceType,
    class OutType,
    class DispatchPolicy,
    class X2ScaleType = float,
    class X1ScaleType = float>
class BlockEpilogueQbmmPertensorStreamK;
```

| 参数 | 说明 |
|------|------|
| `WorkspaceType` | raw partial类型；int8通路为int32，浮点量化通路为float |
| `OutType` | 最终输出类型，如half、bfloat16_t或float |
| `DispatchPolicy` | `MatmulWithScaleFixpipeQuant<FullLoadMode, false, KernelQbmmPertensorMultiBlockStreamK>` |
| `X2ScaleType` | X2 per-tensor scale的存储类型 |
| `X1ScaleType` | 可选X1 per-tensor标量scale类型，当前通路使用float |

## Params

```cpp
struct Params {
    GM_ADDR cGmAddr{nullptr};
    GM_ADDR workspaceGmAddr{nullptr};
    GM_ADDR scaleGmAddr{nullptr};
    GM_ADDR perTokenScaleGmAddr{nullptr};
    GM_ADDR biasGmAddr{nullptr};
    bool isBias{false};
    uint32_t biasDtype{0};
};
```

| 字段 | 说明 |
|------|------|
| `cGmAddr` | 最终输出地址 |
| `workspaceGmAddr` | AIC写出的raw partial |
| `scaleGmAddr` | X2 per-tensor scale，读取第一个标量 |
| `perTokenScaleGmAddr` | 可选X1 per-tensor scale；非空时只读取第一个标量 |
| `biasGmAddr` | AIV侧bias；MMAD已处理的bias不应再次传入 |
| `isBias` | 是否在epilogue应用bias |
| `biasDtype` | bias运行时dtype |

## X1 scale判定

本模板不接收量化模式。`perTokenScaleGmAddr == nullptr`表示没有第二路scale；地址非空时读取一个
X1 per-tensor标量。X2 scale始终按per-tensor标量处理。

## X2 scale类型

| `X2ScaleType` | 读取方式 |
|---------------|----------|
| float | 读取完整fp32标量 |
| bfloat16_t | 将bf16 bits扩展到fp32位域 |
| uint64_t / int64_t | 取dequant scale编码的低32 bits并解释为fp32 |

读取后按非StreamK通路区分处理：

- 无AIV后加bias：单scale直接应用`0xFFFFE000`掩码；双scale先以fp32合并，再对合并结果应用一次掩码；
- 有AIV后加bias：保留完整scale，不应用Fixpipe掩码，按X2、X1的顺序分别相乘。

## Bias支持

AIV bias支持以下运行时类型：

- `DT_FLOAT`：float；
- `DT_FLOAT16`：half；
- 其他已由上层校验为合法的分支按bfloat16_t处理。

int32 bias属于反量化前累加，由BlockMmad处理，不应传入本模板。

以下bias属于反量化域，wrapper将它传给本模板而不是BlockMmad：

- INT8输入、单路FP32 per-tensor scale、FP32 bias；
- INT8输入、单路BF16 per-tensor scale、BF16 bias；
- FP8/HiFloat8输入、双FP32 per-tensor scale、FP32 bias。

计算顺序分别为：

```text
INT8: raw accumulator × X2 scale + same-dtype bias
FP8/HiFloat8: raw accumulator × X2 FP32 scale × X1 FP32 scale + FP32 bias
```

即bias位于全部scale之后。为避免DP block绕过AIV后处理，
host只在所有输出tile都采用SK/workspace路径时选择该StreamK模板；其他调度
继续回退非StreamK MIX。

## 核心接口

### Init

```cpp
__aicore__ inline void Init(
    Params const& params,
    BlockShape blockShapeInAiv,
    BlockShape tileL1ShapeInAiv,
    BlockCoord coordInAiv,
    uint64_t usedCoreNum,
    bool checkIsSkScene);
```

初始化问题规模、tile数量、workspace、scale/bias地址和AIC-AIV同步事件。`coordInAiv`传入`(mCnt, nCnt, kCnt, 1)`，用于描述workspace中的分片组织。

### Run / operator()

```cpp
__aicore__ inline void Run();
__aicore__ inline void operator()();
```

`operator()`调用`Run()`，完成workspace归约和`DequantAndStore()`。

### DequantAndStore

```cpp
__aicore__ inline void DequantAndStore();
```

根据当前AIV tile：

1. 建立UB workspace、bias和输出ping-pong布局；
2. 读取X2标量和可选X1标量；
3. `DequantCompute`按运行时`biasDtype_`分发到`DequantComputeTyped<BiasDtype>`，构造
   acc / dst / bias tensor及x2 / x1的fp32占位tensor（x2恒为per-tensor标量语义，
   raw scale dtype已由`ReadRawX2ScaleScalar`解析进`x2ScaleScalar_`）；
4. 无AIV bias时InitDequant已把x2*x1预合并（并`0xFFFFE000`掩码）进
   `x2ScaleScalar_`，调用`Tile::Dequant<B32ToFpTag>::Run<PER_TENSOR, NONE, false>`
   以单条Muls复现Fixpipe行为。有AIV bias时调用`Run<PER_TENSOR, PER_TENSOR, true>`
   或`Run<PER_TENSOR, NONE, true>`，先缩放，再加bias。
5. cast为`OutType`并写回GM。

## Workspace和UB对齐

- workspace行stride按`GetVecLen() / sizeof(WorkspaceType)`对齐；
- scale和bias UB区按32B对齐；
- 输出N轴按`32 / sizeof(OutType)`对齐；
- 输出使用ping-pong区，避免vector计算与MTE3写回互相阻塞。

## 数据流

```text
Workspace partial[0..kCnt)
        ↓ GM→UB
UB reduction
        ↓
WorkspaceType → fp32
        ↓
× merged-and-masked scale (no AIV bias)
或 × raw X2 scale [× raw X1 scale] (AIV bias)
        ↓
[+ fp32/fp16/bf16 bias]
        ↓
cast OutType
        ↓ UB→GM
C
```

## 使用示例

```cpp
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<
    0, false, Blaze::Gemm::KernelQbmmPertensorMultiBlockStreamK>;
using BlockEpilogue =
    Blaze::Epilogue::Block::BlockEpilogueQbmmPertensorStreamK<
        int32_t, half, DispatchPolicy, float, float>;
```

## 约束

- 必须与QBMM per-tensor StreamK BlockMmad/Kernel的workspace布局一致；
- X2只支持per-tensor标量语义；
- X1只支持shape为`{1}`的可选per-tensor标量；shape为`{M}`的per-token输入不会路由到本模板；
- bias必须由wrapper在MMAD和epilogue之间唯一分配；
- 上述post-dequant bias组合仅在all-SK调度下接入，DP+SK调度由host回退；
- 仅在AIV上执行。
