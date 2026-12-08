# Block Epilogue Dequant SwiGLU

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_dequant_swiglu.h)

## 功能说明

在 `KernelGmmSwiGluMix` 的第一阶段，`BlockEpilogueDequantSwiglu` 在 AIV 上读取量化分组矩阵乘的两路 `INT32` 累加结果。每个 K 量化组使用各自的权重 scale（取打包 `UINT64` 的低 32 位作为 `FP32`）分别反量化，再按组序累加到两路 `FP32` 部分和。末组完成后，两路结果分别乘以 `FP32` token scale，执行 SwiGLU 激活 `(act * sigmoid(act)) * gate`，并将 `FP32` 张量 `S` 写入 GM workspace。

## 接口与参数结构

```cpp
class BlockEpilogueDequantSwiglu {
public:
    using L0CType = int32_t;
    using OutType = float;
    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    struct Params {
        GM_ADDR xScaleGmAddr{nullptr};
        GM_ADDR sGmAddr{nullptr};
        int64_t sRowStride{0};
        uint32_t baseM{0};
        uint32_t baseN{0};
    };

    ~BlockEpilogueDequantSwiglu();
    void Init(const Params& params);
    auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
    template <typename GmScaleTensor>
    void operator()(const GmScaleTensor& actScale, const GmScaleTensor& gateScale, uint64_t rowOffset, uint64_t hOffset,
                    uint32_t curM, uint32_t curN, bool firstKGroup, bool lastKGroup, uint32_t slot);
};
```

| Params 字段 | 说明 |
| --- | --- |
| `xScaleGmAddr` | 输入 token scale（`FP32`，`[M]`）GM 地址 |
| `sGmAddr` | 第一阶段 SwiGLU 输出 workspace `S`（`FP32`）GM 地址；阶段二须使用同一地址 |
| `sRowStride` | `S` 在 GM 中的 `FP32` 元素行距，须满足 `sRowStride >= H`（`H = N / 2` 为单分支宽度，常规连续布局取 `H`）；阶段二须使用同一 `sRowStride`。为完整 `[M, H]` 分配 `S` 时（`M > 0`），至少须分配 `(M - 1) * sRowStride + H` 个 `FP32` 元素 |
| `baseM` | 拆分子核前完整分块的 M 维高度，须满足 `floor(baseM / 2) >= ceil(curM / 2)`；Ascend 950 A8W4 场景通常设为 `128` |
| `baseN` | 单分支基本块宽 `baseH`，须为 32 的正整数倍，并与 `mmParams.l0TileShape` 的 N 维一致；Ascend 950 A8W4 场景通常设为 `128` |

## 调用约束与同步契约

- **Tile 行列边界**：
  - 行方向须满足 `0 < curM`、`rowOffset + curM <= M` 且 `ceil(curM / 2) <= floor(baseM / 2)`（允许奇数 `curM` 尾块，但 `baseM` 须保证子核 0 的向上取整行数不超过按 `floor(baseM / 2)` 分配的平面行数）。
  - 列方向须满足 `hOffset % 32 == 0`、`curN % 32 == 0`、`0 < curN <= baseN` 及 `hOffset + curN <= H`（含尾块），以匹配权重 scale 的 32 列解码粒度。
- **权重 scale 视图**：`actScale` 与 `gateScale` 分别为当前专家、当前 K 组的一维 TensorAPI GM 视图，各自包含 `curN` 个连续 `uint64_t` 元素（低 32 位携带 `FP32` 位模式）。
- **双 AIV 行拆分**：子核 0 处理前 `ceil(curM / 2)` 行（起始行 `rowOffset`），子核 1 处理剩余 `curM - ceil(curM / 2)` 行（起始行 `rowOffset + ceil(curM / 2)`）。当 `curM == 1` 时子核 1 分得 `0` 行，仍须进入 `operator()` 以向 AIC 发送槽位确认，不触发本地搬运或 `S` 写出。
- **K 组调用顺序与标志语义**：组件内部的 `act`/`gate` 部分和状态由双缓冲槽共用，因此在同一 AIV 上，单个 tile 从首组到末组期间必须连续处理，不能插入其他 tile 的累加。组件仅依据 `firstKGroup` 与 `lastKGroup` 选择执行阶段：
  - **仅一个 K 组时**（`firstKGroup = true, lastKGroup = true`）：反量化后直接乘以 `xScale`、计算 `(act * sigmoid(act)) * gate` 并写出 `S`。
  - **多个 K 组时**：首组（`true, false`）初始化两路 `FP32` 部分和；中间组（`false, false`）累加到部分和；末组（`false, true`）累加后乘以 `xScale`、计算 SwiGLU 并写出 `S`。
- **`slot` 取值与跨核同步责任**：
  - `GetAccumulatorTensor(const AccumulatorTensorParams&)` 的 `params.slot` 取**平面编号** `0..3`（按 `2 * slot + branch` 索引，`act = 0`、`gate = 1`），返回行数按 `2` 对齐、列宽按 `8` 个 `INT32` 对齐的 UB 张量供 split-M Fixpipe 写入。
  - `operator()` 的 `slot` 取**双缓冲槽编号** `0` 或 `1`，对应消费平面 `2 * slot`（`act`）与 `2 * slot + 1`（`gate`）。
  - AIV 调用方须在等待该槽位的 Cube ready 信号后再调用 `operator()`；`operator()` 消费完输入后会向 AIC 发送该槽位的 ACK（`curM == 1` 时零行子核同样发送），AIC 复用该槽位前须等待同核组两个 AIV 的 ACK。
- **写回完成与析构保证**：末组写出 `S` 为异步写出，AIV 侧在 `~BlockEpilogueDequantSwiglu()` 析构时等待挂起的 `S` 写回完成。调用方在进入阶段间全核屏障前须保证 Epilogue 对象已析构。

## UB 容量要求

令 `R = floor(baseM / 2)`、`P = 4 * R * baseN` 字节，每个 AIV 所需 UB 容量为：

```text
UB_required = 6 * P + 24 * baseN + 4 * CeilAlign(R, 8)  （字节）
```

`Init()` 仅计算平面跨度，不执行 UB 容量校验。调用方须保证 `UB_required` 不超过单个 AIV 的可用 UB 容量（例如 `baseM = 128, baseN = 128` 时，`R = 64`、`P = 32,768` 字节，合计 `199,936` 字节），并在本阶段保留从 UB 偏移 `0` 开始的该段区域，避免与其他 UB 数据重叠。
