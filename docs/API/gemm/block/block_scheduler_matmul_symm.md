# BlockScheduler Matmul Symm

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_matmul_symm.h)

## 功能说明

对称矩阵乘（cublas symm side = 'L'）的行面板 × N块网格调度器。work item为输出
tile（行面板i，N块nc）：单个work item内完成A的M轴全量规约，因此每个
item的cube计算量一致，按连续区间分核即可负载均衡。

同一batch内按行主序遍历`(i, nc)`网格，并在N方向做蛇形扫描（偶数行面板从左
到右、奇数行面板从右到左），使同一core相邻item尽量复用A行面板或B列块的
L2缓存。A对称方阵块为`baseM`（`baseM == mL1 == kL1`），dense输出N块为独立
`baseN`（`nL1`）。

## 模板参数与类型

- 模板参数：`ProblemShape`（`shape<int64_t, int64_t, int64_t, int64_t>`）。
- `BlockShape`：`(blkM, blkN, mL1, batch)`。
- `BlockCoord`：`(mOffset, nOffset, 0, batchIdx)`。

## Params

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `baseM` | `uint32_t` | 对称方阵A的块边长（M网格步长，`baseM == mL1 == kL1`） |
| `baseN` | `uint32_t` | dense输出N块步长（N网格步长，`nL1`） |
| `isHf32` | `uint8_t` | FP32输入的HF32 cube模式开关，透传给kernel的`Blaze::Gemm::SetHF32` |

## 接口

| 接口 | 说明 |
| --- | --- |
| `GetBlockNums()` | `mBlockNums * nBlockNums * batch` |
| `GetCoreNums()` | `min(GetBlockNums(), blockNum)`，kernel与实际参与核数保持一致 |
| `GetBlockShape(blockIdx)` | 返回`(blkM, blkN, mL1, batch)`；尾块取最后一个baseM/baseN槽位的余数 |
| `GetBlockCoord(blockIdx)` | 返回`(mOffset, nOffset, 0, batchIdx)` |

## 尾块与边界

- 每轴只保留一个尾块：最后一个M槽位携带`m - (mBlockNums - 1) * baseM`，
  最后一个N槽位携带`n - (nBlockNums - 1) * baseN`。
- 非法空网格（`blockNum <= 0`或`mBlockNums/nBlockNums <= 0`）时构造后不再写入
  扫描状态。
