# Grouped Matmul Add 样例（splitM UB 累加 / GM 原子加）

## 概述

本样例在 Ascend 950/960 上执行非量化的 GroupedMatmulAdd（按 K 分组原地累加），并在同一个 FP32 Y 缓冲区上连续执行两次，verify 脚本同时校验 `y0 + 1×P` 与 `y0 + 2×P`。

## 支持场景

| `scenario` | 路径 | 说明 |
|------------|------|------|
| `ub` | splitM UB 累加 | Cube fixpipe 写 UB，AIV 读旧 Y、UB 内累加后写回 GM；每组 K 平均值落在 `[2048, 16384]` 且 `m×n ≥ 3.5M` 时生产准入走该路径 |
| `atomic` | GM 原子加 | fixpipe 直写 GM 并使能 atomic add；K 平均值低于窗口下界或 `m×n` 过小时生产准入回退到该路径 |

- X 为 `[K, M]` FP16（转置输入，`LayoutA=DN`），Weight 为 `[K, N]` FP16（`LayoutB=ND`）。
- Y 为 `[G, M, N]` FP32，每组累加至对应切片；组表支持 offset（cumsum 起点）与 length 两种编码。
- baseM=256 / baseN=256 / baseK=64，UB 场景 `buffer=1`（每 AIV 本地 UB 单结果槽）、`addChunkRows=16`。

## CSV 字段

| 字段 | 说明 |
|------|------|
| `caseName` | 用例名称 |
| `scenario` | `ub` 或 `atomic` |
| `m` / `n` / `k` | 单组 M / N 维与总 K 维 |
| `groupNum` | 组数 |
| `groupListType` | `0`（offset）或 `1`（length） |
| `groupLengths` | 分号分隔的每组 K 长度 |

## 用例设计

- `tc_ub_basic_offset`：m=2048, n=2048, k=12288, g=6（avgK=2048, mn=4.2M），UB 准入下界形态，offset 组表
- `tc_ub_mid_window_length`：m=2048, n=2048, k=16384, g=4（avgK=4096, mn=4.2M），窗口中部形态，length 组表
- `tc_ub_wide_n`：m=1024, n=4096, k=8192, g=4（avgK=2048, mn=4.2M），宽 N 形态，length 组表
- `tc_atomic_below_k_window`：avgK=1024 < 2048，生产准入判 GM 的 K 下界形态
- `tc_atomic_small_mn`：avgK=2048 但 mn≈65K < 3.5M，生产准入判 GM 的 mn 门槛形态
