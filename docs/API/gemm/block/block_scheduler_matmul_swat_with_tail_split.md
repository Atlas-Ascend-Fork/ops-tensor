# Block Scheduler Matmul SWAT With Tail Split

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h)

## 功能说明

`BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>`是无量化语义的M/N SWAT Scheduler。
它按四行滑动窗口扫描基本tile，在奇数窗口反转N方向，并将尾块split压缩为连续tile index，
避免无效split占用核。

**配套组件**：[Kernel Matmul Mix Weight Prologue](../kernel/kernel_matmul_mix_weight_prologue.md)
和[Block Scheduler基础框架](./block_scheduler.md)

## 特殊约束

- `ProblemShape`的维序为`(M, N, K)`，Scheduler不改变K，返回的`BlockShape`为
  `(curM, curN, K, 1)`。
- `baseM`、`baseN`必须非零；调用方必须保证tile shape、split参数与AIC/AIV消费协议一致。
- Scheduler不携带量化、权重格式或bias语义；ND/NZ由Kernel的`LayoutB`处理。
- AIC和AIV必须使用同一组`Params`、同一`tileIdx`序列。

## 特殊数据结构

### `Params`

```cpp
struct Params {
    uint64_t baseM;
    uint64_t baseN;
    uint64_t mTailTile;
    uint64_t nTailTile;
    uint64_t mBaseTailSplitCnt;
    uint64_t nBaseTailSplitCnt;
    uint64_t mTailMain;
    uint64_t nTailMain;
};
```

| 字段 | 说明 |
| :--- | :--- |
| `baseM` / `baseN` | 基本M/N tile大小 |
| `mTailTile` / `nTailTile` | 最后一轮尾块的M/N split数 |
| `mBaseTailSplitCnt` / `nBaseTailSplitCnt` | 尾部合并区域包含的基本tile数 |
| `mTailMain` / `nTailMain` | split区域中非最后一块的逻辑尺寸 |

### `BlockCoord`和`BlockShape`

`BlockCoord`的字段依次为`(mOffset, nOffset, logicalTileIdx, splitIdx)`；`splitIdx == -1`
表示普通tile。`BlockShape`的字段依次为`(curM, curN, K, 1)`。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockSchedulerMatmulSwatWithTailSplit(
    const ProblemShape& problemShape, const Params& params);
```

构造函数计算基本M/N tile数、窗口信息和紧凑尾块数量。

### 获取tile信息

```cpp
__aicore__ inline uint64_t GetTileCount() const;
__aicore__ inline BlockCoord GetBlockCoord(uint64_t tileIdx) const;
__aicore__ inline BlockShape GetBlockShape(const BlockCoord& blockCoord) const;
```

`GetTileCount()`返回压缩后的有效tile数；`GetBlockCoord()`不返回零大小split；
`GetBlockShape()`根据split index计算当前tile的有效M/N。

## 调度流程

1. 根据`(M, N)`和`baseM/baseN`计算基本tile网格。
2. 使用四行窗口扫描M方向；奇数窗口反转N方向，改善相邻tile的访问连续性。
3. 对尾部基本tile解析M/N split，并过滤超出实际尺寸的split。
4. 将有效普通tile和尾块split压缩成连续的`tileIdx`，供AIC/AIV共同消费。

## 使用示例

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t>;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>;

Scheduler::Params schedulerParams{baseM, baseN, 1U, 1U, 1U, 1U, 0U, 0U};
Scheduler scheduler(asc::te::make_shape(m, n, k), schedulerParams);
for (uint64_t tileIdx = 0; tileIdx < scheduler.GetTileCount(); ++tileIdx) {
    auto coord = scheduler.GetBlockCoord(tileIdx);
    auto shape = scheduler.GetBlockShape(coord);
    // 使用 coord 和 shape 构造当前 GM Tensor slice。
}
```

## 适用场景

- `GemmUniversal` Weight Prologue特化的AIC/AIV共享tile调度。
- 需要M/N SWAT扫描和尾块split的单Batch矩阵乘。
- 不适用于携带Batch、Grouped Matmul或StreamK专用语义的Scheduler场景。
