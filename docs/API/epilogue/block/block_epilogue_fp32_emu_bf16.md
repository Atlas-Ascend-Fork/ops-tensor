# Block Epilogue Emu BF16x9
> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_fp32_emu_bf16.h)

## 功能说明

FP32 仿真 BF16x9 Matmul 的 AIV 合并组件。一次 `operator()` 调用处理一个输出 tile 的一条 `baseM / 2` 行 strip：
对 3 个尺度桶，把每个元素 `accCnt × gCnt` 条 GM 累加器链读入 UB 并用 TwoSum 精确求和，再按 2 的幂回缩把三个桶
补偿式合并，写出 FP32 结果。

```
C = acc0 + acc1 × 2^-8 + acc2 × 2^-16
```

**计算位置**：AIV 核。相位边界由 kernel 层的 SyncAll 屏障保证，本组件只使用 AIV 内部的硬事件。

## 合并流程

对 strip 内每个行块（最多 `4096` 个 fp32 元素）：

```
1. 链 (a=0, g=0) × 3 桶 ──GM→UB──→ S0..S2；C0..C2 清零
2. 其余链按固定 (a, g) 顺序（a 优先），跳过 gemm 从未写过的链（a ≥ 该组 chunk 数）：
       链 (a, g) × 3 桶 ──GM→UB──→ P0..P2
       V：TwoSum(Sj, Cj, Pj)，j = 0..2
3. 桶合并（2^-8 回缩是 2 的幂，不引入舍入）：
       (S1, C1) += (S2, C2) × 2^-8
       (S0, C0) += (S1, C1) × 2^-8
       输出 S0 + C0
4. 有效区域（行 × 有效列）UB→GM，写到 ND 输出 C
```

每一步先把源桶缩放到 P0，再 TwoSum 进目标和，最后把缩放后的源补偿项累加进目标补偿项。

strip 末尾的行块可能不满 `blkRows` 行，此时每条链只读取该块的有效行（不越过本 tile 的累加器区域）；UB slot 仍按满行块视图处理，多出的行不参与回写。

### TwoSum

```
t = s + p；v = t − s；a' = t − v；e = (s − a') + (p − v)；c += e；s = t
```

`e` 是 `s + p` 的精确舍入误差，对任意幅值精确，不需要比较和选择。

## 模板参数

```cpp
template <class DispatchPolicy_>
class BlockEpilogueFp32EmuBf16;
```

| 参数 | 说明 |
|------|------|
| `DispatchPolicy_` | 调度策略，当前为 `MatmulFp32EmuBf16Policy` |

## 工作单元 tuple

`operator()` 的入参是 scheduler 对一个 merge unit 的解码结果：

| 类型 | 定义 | 内容 |
|------|------|------|
| `EmuMergeShape` | `tuple<uint32_t, uint32_t>` | strip 的有效行数、tile 的有效列数（尾部 tile 小于 tile 边长） |
| `EmuMergeCoord` | `tuple<uint64_t, uint32_t, uint64_t>` | 输出 C 中 strip 左上角的 fp32 元素偏移、输出行宽、strip 在尺度桶内的 fp32 累加器偏移 |

## Params 参数结构

```cpp
struct Params {
    GM_ADDR wksGmAddr{nullptr};
    GM_ADDR cGmAddr{nullptr};
    uint32_t baseN{0};
    uint32_t stripRows{0};
    uint32_t gCnt{0};
    uint32_t accCnt{0};
    uint32_t chunkCount{0};
    uint32_t lastChunkCount{0};
    uint64_t gSpan{0};
    uint64_t chainSpan{0};
    uint64_t offAcc0{0};
    uint64_t offAcc1{0};
    uint64_t offAcc2{0};
};
```

| 字段 | 说明 |
|------|------|
| `wksGmAddr` | workspace GM 地址 |
| `cGmAddr` | FP32 输出 C 的 GM 地址 |
| `baseN` | 输出 tile 的 N 边长，决定行块的列数 |
| `stripRows` | 一条 strip 的行数，行块行数的上限 |
| `gCnt` / `accCnt` | K 组数、每个 (桶, 组, tile) 的交错 GM 累加器链数 |
| `chunkCount` / `lastChunkCount` | gemm 阶段在满组 / 末组实际写出的 chunk 数，即每组有效链数 |
| `gSpan` / `chainSpan` | 每 (链, 组) / 每条链的 fp32 元素数，`chainSpan = gCnt × gSpan` |
| `offAcc0` / `offAcc1` / `offAcc2` | 3 个尺度桶的区域基址（fp32 元素） |

各字段均为 host 预计算的固定量，由调用方从 tiling data 填入；每个 unit 的输出地址和累加器地址由 scheduler
解码后随 `EmuMergeCoord` 传入。推导见 [Scheduler 的 Workspace 布局](../../gemm/block/block_scheduler_matmul_fp32_emu_bf16.md#workspace-布局)。

## 核心方法

### Init

```cpp
__aicore__ inline void Init(const Params& params);
```

解包参数，并确定行块行数：在 `4096 / baseN` 以内取 8 的倍数行，不超过 strip 高度且至少 8 行。
行块元素数因此是 64 lane 向量寄存器的整数倍。

### operator()

```cpp
__aicore__ inline void operator()(const EmuMergeShape& shape, const EmuMergeCoord& coord);
```

合并输出 tile 的一条 `baseM / 2` 行 strip，`shape` 和 `coord` 是 scheduler 对该 (tile, strip) unit 的
`GetBlockShape<MERGE>` / `GetBlockCoord<MERGE>` 结果。strip 的有效行数为 0 时（最后一个 M tile 不足以分成两条 strip）
直接返回；在 AIC 上调用时直接返回。

## UB 布局

每个行块 9 个 slot，每个 slot `blkElems` 个 fp32（`blkElems ≤ 4096`），共 144KB：

```
[ S0 S1 S2 | C0 C1 C2 | P0 P1 P2 ]
  运行桶和    TwoSum 补偿项  各链的桶部分和（P0 兼作缩放后的合并操作数）
```

## 使用示例

```cpp
using Epilogue = Blaze::Epilogue::Block::BlockEpilogueFp32EmuBf16<Blaze::Gemm::MatmulFp32EmuBf16Policy>;
using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ProblemShape>;

Epilogue::Params epilogueParams{};
epilogueParams.wksGmAddr = wksGm;
epilogueParams.cGmAddr = cGm;
epilogueParams.baseN = baseN;      // stripRows / gCnt / accCnt 同样来自 tiling data
epilogueParams.chunkCount = chunkCount;   // lastChunkCount 同样来自 tiling data
epilogueParams.gSpan = gSpan;      // chainSpan / offAcc0..2 同样来自 tiling data

Epilogue epilogue;
epilogue.Init(epilogueParams);
SchedulerT scheduler(ProblemShape{m, n, k, 1}, schedulerParams);
const auto shape = scheduler.GetBlockShape<MatmulFp32EmuBf16Phase::MERGE>(unit);   // unit 为 merge 相位的 work unit 编号
const auto coord = scheduler.GetBlockCoord<MatmulFp32EmuBf16Phase::MERGE>(unit);
epilogue(shape, coord);
```

通常由 kernel 完成组装，见 [Kernel Matmul Emu BF16x9](../../gemm/kernel/kernel_matmul_fp32_emu_bf16.md)。

## 相关文档

- [Kernel Matmul Emu BF16x9](../../gemm/kernel/kernel_matmul_fp32_emu_bf16.md)
- [BlockMmad Matmul Emu BF16x9](../../gemm/block/block_mmad_matmul_fp32_emu_bf16x9.md)
- [Block Epilogue 公共框架](./block_epilogue.md)
