# Block Mmad A8W8 Mix
> [代码位置](../../../../include/blaze/gemm/block/block_mmad_a8w8_mix.h)

## 功能说明
该 Block 在 **AIC** 上执行量化矩阵乘，通过 Fixpipe（NoQuant）将 L0C 累加结果搬到 UB。AIV 侧的 [BlockEpilogueDequant](../../epilogue/block/block_epilogue_dequant.md) 完成反量化、浮点 bias 加法和输出转换。支持 ND / WeightNz（FRACTAL_NZ）权重布局、L1/L0 双缓冲和 A 矩阵全载。

**继承自**：[Block Mmad 基础框架](./block_mmad.md)

## 特殊约束

### 调度策略限制
QBMM 使用 `MatmulWithScaleMix` 调度策略。多 Batch 和单 Batch 分别选择 `KernelMmadWithScaleMix` 和 `KernelMmadWithScaleMixWithoutBatch`。

### 量化数据类型

- A/B 均为 `int8_t` 时，`L0CType` 为 `int32_t`。
- A/B 均为 `hifloat8_t` 或均为 FP8（`fp8_e4m3fn_t`、`fp8_e5m2_t` 可混用）时，`L0CType` 为 `float`。

### 计算模式与输出目标
- 仅 AIC 模式。
- 输出走 **L0C → UB**，最终由 AIV epilogue 写回 GM。

### Scale / Bias
int8 输入使用 int32 bias 时，设置 `Params::isBias` 并传入 `gmBias`，由 AIC 用 bias 初始化累加器。省略 `gmBias` 时执行无 bias 的矩阵乘。scale 和浮点 bias 由 AIV 处理。

## 特殊静态常量
| 常量 | 说明 |
|------|------|
| WEIGHT_NZ | B 是否为 NZ 格式（`IsWeightNz<LayoutB>`） |
| TRANS_A / TRANS_B | A/B 是否转置 |
| C0_SIZE | `asc::te::c0_element<AType>`，上述 8 位输入均为 32 |
| C0_SIZE_L0C | L0C 的 C0（16），定义于 `common_utils.h` |
| DOUBLE_BUFFER_COUNT | 双缓冲数量（2），定义于 `common_utils.h` |

## 特殊类型别名
| 类型 | 说明 |
|------|------|
| BType | 权重类型，取自 `BTypeTuple` 的第 0 元素 |
| X2ScaleType | `BTypeTuple` 的第 1 个元素，省略时为 `void` |
| L0CType | AIC 写入 UB 的累加类型，由 `AType` 决定 |
| MakeLayoutAL1 / MakeLayoutBL1 | 据 TRANS_A/TRANS_B 选择 ZN/NZ 的 L1 FrameLayout |

## 特殊数据结构

### Params
```
struct Params {
    GM_ADDR aGmAddr{nullptr};   // A 矩阵 GM 起始地址
    GM_ADDR bGmAddr{nullptr};   // B 矩阵 GM 起始地址
    ProblemShape problemShape;  // 问题规模 (m, n, k, batch)
    BlockShape l0TileShape;     // L0 tile (baseM, baseN, baseK)
    uint64_t kAL1{0};           // A 的 L1 K 轴切分
    uint64_t kBL1{0};           // B 的 L1 K 轴切分
    uint64_t l1BufferNum{0};    // L1 缓冲数量
    bool enableL0CPingPong{false}; // 是否启用 L0C 双缓冲
    GM_ADDR biasGmAddr{nullptr};   // int32 bias 的 GM 地址
    bool isBias{false};            // 是否启用 int32 bias
};
```

## 特殊成员方法

### 构造/析构函数
```
__aicore__ inline BlockMmad()    // 设置同步标志，开启 MMLayoutTransform
__aicore__ inline ~BlockMmad()   // 等待同步标志，关闭 MMLayoutTransform
```

### Init函数
```
__aicore__ inline void Init(const Params& params)
```
功能：读取问题规模与 tile，按全载模式和缓冲数量计算单个 A/B L1 Buffer 的局部大小，并调用 `GetL1BufferOffset(aL1OneBuffer, bL1OneBuffer)` 计算 L1 Buffer 偏移。
说明：
- `FULL_LOAD_MODE == A_FULL_LOAD_MODE`：A 矩阵全载，`aL1OneBuffer = CeilAlign(baseM, ...) * CeilAlign(k_, ...)`。
- `aL1OneBuffer` / `bL1OneBuffer` 是 `Init()` 内的局部变量，通过参数传给 `GetL1BufferOffset`，不作为类成员保存。

### operator函数
```
template <typename TensorA, typename TensorB, typename TensorC, typename TensorBias = decltype(nullptr)>
__aicore__ inline void operator()(const TensorA& gmA, const TensorB& gmB, TensorC ubC, BlockShape singleShape,
                                  const TensorBias& gmBias = nullptr)
```
执行流程：
1. 据 `kAL1_` / `kBL1_` 关系选择迭代策略：`IterateABL1` / `IterateAL1BL1` / `IterateBL1AL1`。
2. 在 L0C（NZLayout，`CeilAlign(curM, 2)` 对齐）完成 `L0CType` 累加。
3. 使用 `CopyL0C2UBTraitMix` 将累加结果原样搬到 `ubC`，arch35 按 M 维切分给两个 AIV 子块。
4. `enableL0cPingPong_` 时切换 L0C ping-pong。

## 数据流
```
GM(A) ─┐
GM(B) ─┴→ L1(NZ/ZN) → L0A/L0B → L0C(int32/fp32) ─Fixpipe NoQuant→ UB(int32/fp32)
```
> AIV 使用 fp32 计算 `acc × x2Scale [× x1Scale] [+ bias]`，再转换为 `BlockEpilogue::OutType`。

## 性能优化建议
- `l1BufferNum`：2 或 4，平衡 L1 占用与流水线并行度。
- A 全载模式：A 常驻 L1，适用于大 K、小 M。
- `dbL0C`：启用 L0C 双缓冲，重叠 AIC 累加与 AIV 后处理。

## 适用场景

- int8、HiF8 或 FP8 量化矩阵乘的 AIC 计算层。
- ND / WeightNz（FRACTAL_NZ）布局；配合 MIX Kernel + dequant epilogue 使用。
