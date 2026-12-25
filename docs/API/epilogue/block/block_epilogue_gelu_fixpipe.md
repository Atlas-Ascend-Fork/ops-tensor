# BlockEpilogueGeluFixpipe

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_gelu_fixpipe.h)

`Blaze::Epilogue::Block::BlockEpilogueGeluFixpipe` 用于非量化分组矩阵乘。AIC 通过 Fixpipe 将 L0C 中的 FP32 累加结果写入 UB，AIV 在 UB 中执行 [GELU 的 tanh 近似计算](../tile/arch35/gelu.md)，再将有效行列按 ND 布局写回 GM。组件无需额外的 GM workspace。

## 模板参数与配置

```cpp
template <typename DataTypeOut_, typename DataTypeIn_ = float>
class BlockEpilogueGeluFixpipe;
```

| 参数 | 含义 | 支持类型 |
| --- | --- | --- |
| `DataTypeOut_` | GELU 输出元素类型 | `half`、`bfloat16_t`、`float` |
| `DataTypeIn_` | Fixpipe 写入 UB 的累加元素类型 | 仅 `float` |

当前非量化 GMM 融合激活入口仅支持 FP16 和 BF16 输出。组件本身还支持 FP32 原地计算。

### Params

`Params::splitM` 为 `uint64_t`，默认值为 `1`。[分组矩阵乘 Kernel](../../../../include/blaze/gemm/kernel/kernel_grouped_matmul.h) 从 `mmParams.splitM` 设置后处理的同名字段，使 Fixpipe 与 AIV 采用相同的分行方式。

| AIC 与 AIV 配比 | `splitM` | 行分配 |
| --- | --- | --- |
| 1:1 | `0` | AIV0 处理全部 `blockM` 行，其他 AIV 不参与握手 |
| 1:2 | `1` | AIV0 处理前 `CeilDiv(blockM, 2)` 行，AIV1 处理剩余行 |

### 与 BlockMmad 组合使用

组装 [BlockMmad Matmul Fixpipe Opti](../../gemm/block/block_mmad_matmul_fixpipe_opti.md) 的参数时，**两种配比都必须从同一个后处理类型取得 UB 槽数和行距对齐粒度**。以下片段以 FP16 输出为例，假定调用方已填好 `mmParams` 的矩阵地址及分块参数，`splitM` 来自 tiling。

```cpp
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueGeluFixpipe<half, float>;
mmParams.splitM = splitM;
mmParams.ubDB = BlockEpilogue::UB_BUFFER_DEPTH;
mmParams.ubPitchGran = BlockEpilogue::ROW_PITCH_GRANULARITY;
```

`UB_BUFFER_DEPTH` 固定为 `1`。`ROW_PITCH_GRANULARITY` 等于 `asc::te::get_vf_len() / sizeof(float)`（arch35 下为 64），单位为 FP32 元素。切换为 BF16 输出时，将模板的第一个参数改为 `bfloat16_t`，行距仍按 FP32 累加元素计算。

## 核心接口

```cpp
__aicore__ inline void Init(const Params& params);
__aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
__aicore__ inline void operator()(__gm__ DataTypeOut* blockCPtr, int64_t blockM, int64_t blockN,
                                 int64_t n, int64_t baseN);
```

- `Init` 保存当前 AIV 的分行方式。分组矩阵乘 Kernel 负责发送初始空槽信号。
- `GetAccumulatorTensor` 根据 [AccumulatorTensorParams](../../../../include/blaze/epilogue/block/block_epilogue_types.h) 的 `rows`、`cols`、`slot` 构造供 AIC 使用的 FP32 UB 视图。行距按 `cols` 对齐，单槽模式下 `slot` 取 `0`。
- `operator()` 在 AIV 上处理从 `blockCPtr` 开始的 `blockM × blockN` 输出块。`n` 为 GM 输出矩阵的行距，单位为输出元素。`baseN` 与 `mmParams.nL0` 一致，决定每次 Fixpipe 搬运的最大列数。调用时 `blockM`、`blockN` 和 `baseN` 均须大于零。

## UB 行距与布局

一个调度块可以包含多个 N 块。对每个 N 块，AIC 和 AIV 都按当前有效列数 `tileN` 计算物理行距 `rowPitch = CeilAlign(tileN, ROW_PITCH_GRANULARITY)`。搬出时每行只写 `tileN` 个有效元素。

例如向量长度为 256 字节，`tileN = 220`，AIV 按 64 个 FP32 元素对齐，行距为 256。若调用方将 `ubPitchGran` 留为默认值 `0`，Fixpipe 会按 FP32 的 C0（8 个元素）对齐，行距为 224。此时 AIV 读取第二行的起点比实际写入位置晚 32 个 FP32 元素，造成结果错位。满块 `tileN = 256` 时两种行距相同，单测应同时覆盖尾块。

每个 AIV 的 FP32 输入区从本地 UB 槽起点开始。单 AIV 预留 `CeilAlign(blockM, 2)` 行，双 AIV 各预留 `CeilDiv(blockM, 2)` 行。FP16/BF16 输出区紧随输入区，其起始字节偏移为 `CeilAlign(预留行数 × rowPitch × sizeof(float), AscendC::ONE_BLK_SIZE)`。FP32 输出复用输入区。

### 非量化 GMM 的平台约束

调用方须按每个 AIV 的可用 UB 选择分块大小和 `splitM`，保证同一槽内能同时容纳对齐后的输入区和输出区。下表按 256 × 256 满块、FP16/BF16 输出计算。

| 平台 | 任务配比 AIC:AIV | `splitM` | 每个 AIV 的 FP32 输入区 | 每个 AIV 的输出区 | 每个 AIV 的 UB 占用 |
| --- | --- | --- | ---: | ---: | ---: |
| DAV_3510 | 1:2 | `1` | 128 KiB | 64 KiB | 192 KiB |
| DAV_9201 / DAV_9202 | 1:1 | `0` | 256 KiB | 128 KiB | 384 KiB |

- DAV_3510 每个 AIV 可用 248 KiB。非量化 GMM 的 Host Tiling 要求 AIC 数量大于零且 AIV 数量恰好为 AIC 的两倍。配比不符时拒绝下发 GELU 任务，避免单个 AIV 处理整个满块。
- DAV_9201 和 DAV_9202 的单 AIV 满块占满可用的 384 KiB。即使平台上报额外的 AIV，GELU 任务仍按 1:1 执行。

调整分块大小、UB 缓冲深度或增加临时缓冲区时，调用方须重新计算每个 AIV 的 UB 峰值占用。

## 同步顺序

每个参与处理的 AIV 对每个 N 块执行一次 READY 等待和一次 ACK 回传。

1. 初始化时，参与处理的 AIV 向 AIC 发送初始 ACK，表示 UB 槽可写。
2. AIC 在 FIX 流水线上等待 ACK，将当前 N 块写入 UB，再发送 READY。
3. AIV 在 V 流水线上等待 READY，计算本地有效行的 GELU，完成 V 到 MTE3 的同步后搬出有效列。
4. AIV 在 MTE3 流水线上回传 ACK。AIC 复用该槽前等待 ACK，并在 Kernel 收尾时等待最后一次 ACK。

双 AIV 模式下，若 `blockM = 1`，AIV1 没有有效行。它跳过 GELU 和搬出，仍须等待 READY、执行 V 到 MTE3 的同步并回传 ACK，保证 AIC 能继续执行。

使用示例和多 N 块握手测试见 [grouped_matmul Kernel UT](../../../../tests/ut/op_kernel/grouped_matmul/test_grouped_matmul.cpp)。
