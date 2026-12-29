# Grouped Matmul Add样例（splitM UB累加 / GM原子加）

## 概述

本样例在Ascend 950/960上执行非量化的GroupedMatmulAdd（按K分组原地累加），并在同一个FP32 Y缓冲区上连续执行两次，verify脚本同时校验`y0 + 1×P`与`y0 + 2×P`。

## 支持场景

| `scenario` | 路径 | 说明 |
|------------|------|------|
| `ub` | splitM UB累加 | Cube fixpipe写UB，AIV读旧Y、UB内累加后写回GM；每组K平均值落在`[2048, 16384]`且`m×n ≥ 3.5M`时生产准入走该路径 |
| `atomic` | GM原子加 | fixpipe直写GM并使能atomic add；K平均值低于窗口下界或`m×n`过小时生产准入回退到该路径 |

- X为`[K, M]` FP16（转置输入，`LayoutA=DN`），Weight为`[K, N]` FP16（`LayoutB=ND`）。
- Y为`[G, M, N]` FP32，每组累加至对应切片；组表支持offset（cumsum起点）与length两种编码。
- baseM = 256 / baseN = 256 / baseK = 64，UB场景`buffer=1`（每AIV本地UB单结果槽）、`addChunkRows=16`。

## CSV字段

| 字段 | 说明 |
|------|------|
| `caseName` | 用例名称 |
| `scenario` | `ub`或`atomic` |
| `m` / `n` / `k` | 单组M / N维与总K维 |
| `groupNum` | 组数 |
| `groupListType` | `0`（offset）或`1`（length） |
| `groupLengths` | 分号分隔的每组K长度 |

## 用例设计

- `tc_ub_basic_offset`：m = 2048, n = 2048, k = 12288, g = 6（avgK = 2048, mn = 4.2M），UB准入下界形态，offset组表
- `tc_ub_mid_window_length`：m = 2048, n = 2048, k = 16384, g = 4（avgK = 4096, mn = 4.2M），窗口中部形态，length组表
- `tc_ub_wide_n`：m = 1024, n = 4096, k = 8192, g = 4（avgK = 2048, mn = 4.2M），宽N形态，length组表
- `tc_atomic_below_k_window`：avgK = 1024 < 2048，生产准入判GM的K下界形态
- `tc_atomic_small_mn`：avgK = 2048但mn≈65K < 3.5M，生产准入判GM的mn门槛形态
