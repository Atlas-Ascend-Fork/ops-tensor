# Block Epilogue Per-Token Quant

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_per_token_quant.h)

## 功能说明

在`KernelGmmSwiGluMix`的第二阶段，`BlockEpiloguePerTokenQuant`在AIV上从GM workspace逐行读取SwiGLU的`FP32`输出`S`。每行归约绝对值最大值`amax = max(abs(S))`，执行动态`INT8`量化，输出`INT8`张量`y`与每行一个`FP32`量化系数`yScale`。

## 接口与参数结构

```cpp
class BlockEpiloguePerTokenQuant {
public:
    using InType = float;
    using OutType = int8_t;

    struct Params {
        GM_ADDR sGmAddr{nullptr};
        GM_ADDR yGmAddr{nullptr};
        GM_ADDR yScaleGmAddr{nullptr};
        uint32_t n{0};
        int64_t sRowStride{0};
        int64_t yRowStride{0};
        uint32_t rowsPerPass{0};
    };

    void Init(const Params& params);
    void operator()(uint64_t rowBegin, uint64_t rowEnd);
};
```

| Params字段 | 说明 |
| --- | --- |
| `sGmAddr` | 第一阶段输出workspace `S`（`FP32`）GM地址；须与阶段一使用同一基址 |
| `yGmAddr` | 量化输出`y`（`INT8`）GM地址 |
| `yScaleGmAddr` | 每行动态量化scale `yScale`（`FP32`）GM地址，按全局行号连续存放，步长固定为`1` |
| `n` | 完整输出行宽`H = N / 2`，须为`32`的正整数倍 |
| `sRowStride` | `S`在GM中的`FP32`元素行距，须满足`sRowStride >= H`且与阶段一保持一致（正式入口取`H`）；按完整`[M, H]`（`M > 0`）分配时至少须分配`(M - 1) * sRowStride + H`个`FP32`元素 |
| `yRowStride` | `y`在GM中的`INT8`元素行距，须满足`yRowStride >= H`（正式入口取`H`）；按完整`[M, H]`（`M > 0`）分配时至少须分配`(M - 1) * yRowStride + H`个`INT8`元素 |
| `rowsPerPass` | Host指定的单批行数上界，即使当前AIV分到空区间也须大于`0`。直接调用方须按DMA搬运上限和可用UB容量选取初值，确保初始双槽布局的字节数及其对齐计算可用`uint32_t`表示。 |

## 调用约束与同步契约

- **阶段屏障与前置条件**：
  - 本组件仅在AIV上执行。调用`operator()`前，调用方须先完成AIV全核屏障以确保`S`全局就绪；分到空区间的AIV也须参与该屏障。
  - 调用方须确保`CTRL[60]`（饱和策略控制位）已清零（`0`表示按各指令自身配置生效，而非全局覆盖）；本组件内部不修改`CTRL`。
- **行区间约束**：
  - 传入行区间`[rowBegin, rowEnd)`须满足`0 <= rowBegin <= rowEnd <= M`（组件内部直接做无符号减法`rowEnd - rowBegin`，不得传入`rowEnd < rowBegin`）。
  - 在`KernelGmmSwiGluMix`中，各AIV接收互不重叠的区间且并集恰好覆盖`[0, coveredRows)`（`0 <= rowBegin <= rowEnd <= coveredRows`）；`rowBegin == rowEnd`时跳过数据搬运与计算（仍要求`rowsPerPass > 0`）。若`coveredRows < M`，尾部`[coveredRows, M)`的`y`与`yScale`保持原值。
- **输入值域与量化口径**：
  - 输入`S`须为有限`FP32`行。每行按`amax = max(abs(S))`、`yScale = amax / 127.0F`输出系数，并按`S / amax * 127.0F`经`FP32 -> half -> int8_t`最近偶数舍入量化为`y`。
  - 全零行精确输出全零`y`与`yScale = 0`；非零极小行（含次正规数）不会被误判为零，即使导出的`yScale`下溢为`0`，仍按原始`amax`归一化`y`。
- **写回完成语义**：`operator()`返回前会等待本AIV负责区间内的全部`y`与`yScale`写回GM完成。

## UB容量要求

令`A(x) = Align256(x)`、`pitch = Align64(H)`、`R`为`Init()`收紧后的每槽行容量`rowsPerPass_`（尾批实际行数可以小于`R`，槽位偏移仍按`R`计算），单槽UB需求为：

```text
B(R, H) = A(4 * R * pitch) + A(R * H) + A(4 * R)  （字节）
```

组件在每个AIV上从UB偏移`0`起独占使用双缓冲槽，总需求为`2 * B(R, H) + 256`字节。`Init()`仅在`R > 1`且超出`AscendC::TOTAL_UB_SIZE`时向下递减`R`（下界为`1`）；若单行仍放不下，`Init()`会以`R = 1`退出而不报错。调用方须保证：

```text
2 * B(1, H) + 256 <= AscendC::TOTAL_UB_SIZE
```

并在本阶段保留从UB偏移`0`开始的该段区域，避免与其他UB数据重叠（例如在Ascend 950 `TOTAL_UB_SIZE = 253,952`字节、`H = 5120`时，`R = 5`占`256,768`字节超限，`R = 4`占`205,568`字节，Host传入更大`rowsPerPass`时设备侧会自动收紧至`R = 4`）。
