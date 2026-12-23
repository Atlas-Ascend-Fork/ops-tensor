# Block Epilogue Dequant
> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_dequant.h)

## 功能说明
MIX 模板的反量化后处理在 **AIV** 上执行。AIC 通过 Fixpipe（NoQuant）将 int32/fp32 累加结果 `acc` 从 L0C 搬到 UB。AIV 从 GM 读取 scale 和可选的浮点 bias，调用
[`Tile::Dequant<B32ToFpTag>`](../tile/arch35/dequant.md) 以 fp32 完成计算，再转为 `OutType` 写回 GM。

$$ out = \operatorname{Cast}_{\mathrm{OutType}}(acc \times x2Scale \times x1Scale + bias) $$

未启用 x1Scale 或 bias 时，分别跳过对应的乘法或加法。Block 负责 GM 到 UB 的搬运、量化模式分发、双 AIV 子块切分和 ping-pong 输出。

**关联框架**：[Block Epilogue 基础框架](./block_epilogue.md)
**上游计算**：[block_mmad_a8w8_mix](../../gemm/block/block_mmad_a8w8_mix.md)（AIC 写 L0C→UB）

## 特殊约束

### 计算位置
[带 Batch](../../gemm/kernel/kernel_qbmm_mix.md) 和 [单 Batch](../../gemm/kernel/kernel_qbmm_mix_without_batch.md) 的 MIX Kernel 都在 AIC 上调用 `GetAccumulatorTensor` 构造 UB 目标张量。AIV 在 `WaitForCube()` 后调用 `operator()` 执行反量化。

### 量化模式（QuantMode）
| 模式 | 值 | 说明 |
|------|----|------|
| DEFAULT | 0x0 | 默认 |
| PERTENSOR_MODE | 0x1 | per-tensor（x1 或 x2 标量 scale） |
| PERCHANNEL_MODE | 0x2 | x2 per-channel scale（从 GM 读向量） |
| PERTOKEN_MODE | 0x4 | x1 per-token scale（从 GM 读向量） |

- `isPerChannel_`：x2Scale 为 per-channel（向量）；否则按标量读取（`ReadX2ScaleScalar`）。
- `isPerToken_`：x1Scale 为 per-token（向量）；`isX1PerTensor_`：x1Scale 为 per-tensor 标量。

### 对齐要求
- `DATA_BLOCK = 32`，需与 Kernel 侧 L0C→UB 行距 `CeilAlign(curN, L0C_ALIGN)` 一致（`L0C_ALIGN = 32 / sizeof(L0CType)`），否则 N-tail 场景 writer/reader 行距错位。
- 输出 UB 行距按 `OUT_ALIGN = 32 / sizeof(OutType)` 个元素对齐。HiF8 输出每行按 32 个元素对齐。

## 特殊静态常量
| 常量 | 说明 |
|------|------|
| DATA_BLOCK | 向量数据块大小（32 字节） |
| FLOAT_ALIGN / L0C_ALIGN / OUT_ALIGN | float / L0C / Out 类型的对齐元素数 |
| CV_RATIO | cube:vector 比（2，双子块） |
| FP32_OUTPUT_TIMES | 计算单个输出缓冲区预留行数时使用的除数，`float` 为 4，其他类型为 2 |

## 特殊类型别名
| 类型 | 说明 |
|------|------|
| OutType | 输出类型，可取 `half`、`bfloat16_t`、`float` 或 `hifloat8_t` |
| BiasType | 编译期 bias 类型，用于预留 UB 空间。实际浮点 bias 类型由 `biasDtype` 指定 |
| X2ScaleType | per-tensor 读取 `float` 或 `bfloat16_t` 标量，per-channel 还支持 `half` 向量 |
| X1ScaleType | `float` |
| L0CType | 与 `BlockMmad::L0CType` 一致，int8 输入用 `int32_t`，HiF8 和 FP8 输入用 `float` |

## 特殊数据结构

### Params
```
struct Params {
    GM_ADDR x2ScaleGmAddr{nullptr};  // x2Scale GM 地址（per-channel 向量 / 标量）
    GM_ADDR x1ScaleGmAddr{nullptr};  // x1Scale GM 地址（per-token 向量 / per-tensor 标量）
    GM_ADDR biasGmAddr{nullptr};     // bias GM 地址（可选）
    GM_ADDR outGmAddr{nullptr};      // 输出 GM 地址
    int64_t m{0}, n{0};              // 全局 M / N
    int64_t baseM{0}, baseN{0};      // tile 基准
    uint32_t x1QuantMode{0};         // x1 量化模式（per-token / per-tensor）
    uint32_t x2QuantMode{0};         // x2 量化模式（per-channel / per-tensor）
    bool isBias{false};              // 是否启用 bias
    uint32_t biasDtype{0};           // 真实 bias dtype（DT_FLOAT/DT_FLOAT16/DT_BF16）
    int64_t batch{1};
    bool disableOutL2Cache{false};   // 写回 GM 时是否禁用输出的 L2 缓存
};
```

## 特殊成员方法

### 构造/析构函数
```
__aicore__ inline BlockEpilogueDequant() {}
__aicore__ inline ~BlockEpilogueDequant()   // 等待 V_MTE2(0..2) 与 MTE3_V(0..1)
```

### Init函数
```
__aicore__ inline void Init(const Params& params)
```
功能：记录 m/n/baseM/baseN 与各量化标志；按量化模式设置 x2Scale / x1Scale（向量 GM 或标量）；`isBias_` 时记录 `biasDtype_` 与 bias 地址；`SetupUbLayout()` 规划 UB 布局；设置 V_MTE2 / MTE3_V 同步标志。

### GetAccumulatorTensor 函数

```cpp
__aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const
```

返回元素类型为 `L0CType` 的 ND 张量，起始 UB 偏移为 0。行数按 2 对齐，列数按 `L0C_ALIGN` 对齐。

### operator函数
```
__aicore__ inline void operator()(int64_t singleCoreM, int64_t singleCoreN, int64_t offsetScale,
                                  int64_t offsetPtScale, int64_t offsetBias, int64_t offsetC,
                                  int64_t l0cBaseOffset = 0)
```
执行流程：
1. 双 AIV 子块按 `CV_RATIO` 切分 M（`subBlockIdx_`），`singleMInVec <= 0` 直接返回。
2. `DequantCompute` 按运行时 `biasDtype_` 分发到 `DequantComputeTyped<BiasDtype>`（fp32 / half / bf16）。
3. 构造五路 UB tensor（`MakeNDExtLayout`）：acc（行距 nSrcAligned）、dst（行距 nDstAligned）、
   x2Scale（per-channel 单行向量，否则占位）、x1Scale（per-token fp32 向量，否则占位）、
   bias（单行向量，否则占位）；禁用模式槽位传同 dtype 占位张量（Tile 不解引用）。
4. 把 runtime 量化标志（`isPerChannel_` / `isPerToken_` / `isX1PerTensor_` / `isBias_`）翻译成
   编译期模板参数，按 12 种组合调用 `Tile::Dequant<B32ToFpTag>::Run<x2Gran, x1Gran, hasBias>`。
   `x2Gran` 可选 PER_TENSOR 或 PER_CHANNEL，`x1Gran` 可选 PER_TOKEN、PER_TENSOR 或 NONE。
   Tile 从 `dstTensor` 和 `biasTensor` 分别推导输出和 bias 的元素类型。
5. ping-pong 写回 GM。

## 数据流
```
UB(int32或fp32) ─Cast→ fp32 ─× x2Scale ─[× x1Scale] ─[+ bias(按 biasDtype)] ─Cast→ OutType ─→ GM
```

## 设计说明

- [block_mmad_a8w8_mix](../../gemm/block/block_mmad_a8w8_mix.md) 在 AIC 上完成累加和 L0C 到 UB 的搬运。AIV 在缩放后加浮点 bias。
- 与 [`Tile::Dequant<B32ToFpTag>`](../tile/arch35/dequant.md) 分工：Block 负责 GM→UB staging、
  runtime 模式/bias dtype 分发与张量构造（含占位张量约定），Tile 负责纯计算；
  同一 Tile 计算链被 StreamK 通路（[BlockEpilogueQbmmPertensorStreamK](./block_epilogue_qbmm_pertensor_streamk.md)）复用。

## 适用场景

- int8、HiF8 和 FP8 量化矩阵乘的反量化后处理，可选 bf16/fp16/fp32 bias。
