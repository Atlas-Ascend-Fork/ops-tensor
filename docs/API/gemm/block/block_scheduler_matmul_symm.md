# BlockScheduler Matmul Symm
> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_matmul_symm.h)

## 功能说明

对称矩阵乘（cublas symm side = 'L'）的行面板 × N 块网格调度器。work item 为输出
tile（行面板 i，N 块 nc）：单个 work item 内完成 A 的 M 轴全量规约，因此每个
item 的 cube 计算量一致，按连续区间分核即可负载均衡。

同一 batch 内按行主序遍历 `(i, nc)` 网格，并在 N 方向做蛇形扫描（偶数行面板从左
到右、奇数行面板从右到左），使同一 core 相邻 item 尽量复用 A 行面板或 B 列块的
L2 缓存。A 对称方阵块为 `baseM`（`baseM == mL1 == kL1`），dense 输出 N 块为独立
`baseN`（`nL1`）。

## 模板参数与类型

- 模板参数：`ProblemShape`（`shape<int64_t, int64_t, int64_t, int64_t>`）。
- `BlockShape`：`(blkM, blkN, mL1, batch)`。
- `BlockCoord`：`(mOffset, nOffset, 0, batchIdx)`。

## Params

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `baseM` | `uint32_t` | 对称方阵 A 的块边长（M 网格步长，`baseM == mL1 == kL1`） |
| `baseN` | `uint32_t` | dense 输出 N 块步长（N 网格步长，`nL1`） |
| `isHf32` | `uint8_t` | FP32 输入的 HF32 cube 模式开关，透传给 kernel 的 `Blaze::Gemm::SetHF32` |

## 接口

| 接口 | 说明 |
| --- | --- |
| `GetBlockNums()` | `mBlockNums * nBlockNums * batch` |
| `GetCoreNums()` | `min(GetBlockNums(), blockNum)`，kernel 与实际参与核数保持一致 |
| `GetBlockShape(blockIdx)` | 返回 `(blkM, blkN, mL1, batch)`；尾块取最后一个 baseM/baseN 槽位的余数 |
| `GetBlockCoord(blockIdx)` | 返回 `(mOffset, nOffset, 0, batchIdx)` |

## 尾块与边界

- 每轴只保留一个尾块：最后一个 M 槽位携带 `m - (mBlockNums - 1) * baseM`，
  最后一个 N 槽位携带 `n - (nBlockNums - 1) * baseN`。
- 非法空网格（`blockNum <= 0` 或 `mBlockNums/nBlockNums <= 0`）时构造后不再写入
  扫描状态。
