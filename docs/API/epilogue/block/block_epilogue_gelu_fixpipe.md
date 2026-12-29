# BlockEpilogueGeluFixpipe

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_gelu_fixpipe.h)

`Blaze::Epilogue::Block::BlockEpilogueGeluFixpipe`用于非量化分组矩阵乘。AIC通过Fixpipe将L0C中的FP32累加结果写入UB，AIV在UB中执行[GELU的tanh近似计算](../tile/arch35/gelu.md)，再将有效行列按ND布局写回GM。组件无需额外的GM workspace。

## 模板参数与配置

```cpp
template <typename DataTypeOut_, typename DataTypeIn_ = float>
class BlockEpilogueGeluFixpipe;
```

| 参数 | 含义 | 支持类型 |
| --- | --- | --- |
| `DataTypeOut_` | GELU输出元素类型 | `half`、`bfloat16_t`、`float` |
| `DataTypeIn_` | Fixpipe写入UB的累加元素类型 | 仅`float` |

当前非量化GMM融合激活入口仅支持FP16和BF16输出。组件本身还支持FP32原地计算。

### Params

`Params::splitM`为`uint64_t`，默认值为`1`。[分组矩阵乘Kernel](../../../../include/blaze/gemm/kernel/kernel_grouped_matmul.h)从`mmParams.splitM`设置后处理的同名字段，使Fixpipe与AIV采用相同的分行方式。

| AIC与AIV配比 | `splitM` | 行分配 |
| --- | --- | --- |
| 1:1 | `0` | AIV0处理全部`blockM`行，其他AIV不参与握手 |
| 1:2 | `1` | AIV0处理前`CeilDiv(blockM, 2)`行，AIV1处理剩余行 |

### 与BlockMmad组合使用

组装[BlockMmad Matmul Fixpipe Opti](../../gemm/block/block_mmad_matmul_fixpipe_opti.md)的参数时，**两种配比都必须从同一个后处理类型取得UB槽数和行距对齐粒度**。以下片段以FP16输出为例，假定调用方已填好`mmParams`的矩阵地址及分块参数，`splitM`来自tiling。

```cpp
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueGeluFixpipe<half, float>;
mmParams.splitM = splitM;
mmParams.ubDB = BlockEpilogue::UB_BUFFER_DEPTH;
mmParams.ubPitchGran = BlockEpilogue::ROW_PITCH_GRANULARITY;
```

`UB_BUFFER_DEPTH`固定为`1`。`ROW_PITCH_GRANULARITY`等于`asc::te::get_vf_len() / sizeof(float)`（arch35下为64），单位为FP32元素。切换为BF16输出时，将模板的第一个参数改为`bfloat16_t`，行距仍按FP32累加元素计算。

## 核心接口

```cpp
__aicore__ inline void Init(const Params& params);
__aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
__aicore__ inline void operator()(__gm__ DataTypeOut* blockCPtr, int64_t blockM, int64_t blockN,
                                 int64_t n, int64_t baseN);
```

- `Init`保存当前AIV的分行方式。分组矩阵乘Kernel负责发送初始空槽信号。
- `GetAccumulatorTensor`根据[AccumulatorTensorParams](../../../../include/blaze/epilogue/block/block_epilogue_types.h)的`rows`、`cols`、`slot`构造供AIC使用的FP32 UB视图。行距按`cols`对齐，单槽模式下`slot`取`0`。
- `operator()`在AIV上处理从`blockCPtr`开始的`blockM × blockN`输出块。`n`为GM输出矩阵的行距，单位为输出元素。`baseN`与`mmParams.nL0`一致，决定每次Fixpipe搬运的最大列数。调用时`blockM`、`blockN`和`baseN`均须大于零。

## UB行距与布局

一个调度块可以包含多个N块。对每个N块，AIC和AIV都按当前有效列数`tileN`计算物理行距`rowPitch = CeilAlign(tileN, ROW_PITCH_GRANULARITY)`。搬出时每行只写`tileN`个有效元素。

例如向量长度为256字节，`tileN = 220`，AIV按64个FP32元素对齐，行距为256。若调用方将`ubPitchGran`留为默认值`0`，Fixpipe会按FP32的C0（8个元素）对齐，行距为224。此时AIV读取第二行的起点比实际写入位置晚32个FP32元素，造成结果错位。满块`tileN = 256`时两种行距相同，单测应同时覆盖尾块。

每个AIV的FP32输入区从本地UB槽起点开始。单AIV预留`CeilAlign(blockM, 2)`行，双AIV各预留`CeilDiv(blockM, 2)`行。FP16/BF16输出区紧随输入区，其起始字节偏移为`CeilAlign(预留行数 × rowPitch × sizeof(float), AscendC::ONE_BLK_SIZE)`。FP32输出复用输入区。

### 非量化GMM的平台约束

调用方须按每个AIV的可用UB选择分块大小和`splitM`，保证同一槽内能同时容纳对齐后的输入区和输出区。下表按256 × 256满块、FP16/BF16输出计算。

| 平台 | 任务配比AIC:AIV | `splitM` | 每个AIV的FP32输入区 | 每个AIV的输出区 | 每个AIV的UB占用 |
| --- | --- | --- | ---: | ---: | ---: |
| DAV_3510 | 1:2 | `1` | 128KiB | 64KiB | 192KiB |
| DAV_9201 / DAV_9202 | 1:1 | `0` | 256KiB | 128KiB | 384KiB |

- DAV_3510每个AIV可用248KiB。非量化GMM的Host Tiling要求AIC数量大于零且AIV数量恰好为AIC的两倍。配比不符时拒绝下发GELU任务，避免单个AIV处理整个满块。
- DAV_9201和DAV_9202的单AIV满块占满可用的384KiB。即使平台上报额外的AIV，GELU任务仍按1:1执行。

调整分块大小、UB缓冲深度或增加临时缓冲区时，调用方须重新计算每个AIV的UB峰值占用。

## 同步顺序

每个参与处理的AIV对每个N块执行一次READY等待和一次ACK回传。

1. 初始化时，参与处理的AIV向AIC发送初始ACK，表示UB槽可写。
2. AIC在FIX流水线上等待ACK，将当前N块写入UB，再发送READY。
3. AIV在V流水线上等待READY，计算本地有效行的GELU，完成V到MTE3的同步后搬出有效列。
4. AIV在MTE3流水线上回传ACK。AIC复用该槽前等待ACK，并在Kernel收尾时等待最后一次ACK。

双AIV模式下，若`blockM = 1`，AIV1没有有效行。它跳过GELU和搬出，仍须等待READY、执行V到MTE3的同步并回传ACK，保证AIC能继续执行。

使用示例和多N块握手测试见[grouped_matmul Kernel UT](../../../../tests/ut/op_kernel/grouped_matmul/test_grouped_matmul.cpp)。
