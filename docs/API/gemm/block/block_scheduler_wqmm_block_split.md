# Block Scheduler Wqmm Block Split

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_wqmm_block_split.h)

## 功能说明

固定核分核（fixed-core）的Matmul调度器：构造时读取当前核`blockIdx`，把M/N平面按
`cubeNumBlocksM × cubeNumBlocksN`划分为责任矩形，每核固定负责一个
`singleCoreM × singleCoreN`矩形；随后三个查询接口把该矩形展开为核内局部tile序列，
并支持ORDER_M/ORDER_N两种核内swizzle遍历顺序。

与SWAT系调度器的区别在分核时机：SWAT描述全局tile、由Kernel按`blockIdx`跨核步进；
本调度器在构造期完成分核，Kernel只用局部`tileIdx ∈ [0, GetBlockNums())`驱动循环。AIC与
其配对的AIV构造出相同的tile序列，两侧逐tile对齐。

**配套组件**：[Kernel Wqmm Mix Pergroup](../kernel/kernel_wqmm_mix_pergroup.md)

## 特殊约束

### 分核与AIV折算

构造期通过`GetCurrentBlockIdx()`获取逻辑block id，内部完成AIV的taskRation折算：
AIC直接取`GetBlockIdx()`，AIV取`GetBlockIdx() / GetTaskRation()`。因此同一QUAD内
AIC和两个AIV得到相同的逻辑id、相同的责任矩形和相同的tile序列。

逻辑id越界（超过`cubeNumBlocksM * cubeNumBlocksN`）或责任矩形起点越过M/N边界时，
`GetBlockNums()`返回0，Kernel直接空转返回。

### 对齐

- M方向核间对齐粒度为`MATMUL_MNK_ALIGN`（16）。
- N方向：Weight NZ且非转置时按`c0_element<AType>`对齐（FP8为32，满足fractal寻址
  的32对齐不变式），其余按`BLOCK_CUBE`（16）。

### tiling不变式

依赖host tiling固定填`stepM == stepN == 1`（L1组 == L0 tile），两级L1/L0遍历退化为
单级；本调度器不再表达L1级步进参数。

## 模板参数

```cpp
template <class ProblemShape_, class LayoutB_, class AType_>
class BlockSchedulerWqmmBlockSplit;
```

| 参数 | 说明 |
| :--- | :--- |
| `ProblemShape_` | `asc::te::shape<int64_t, int64_t, int64_t>`，维序`(M, N, K)` |
| `LayoutB_` | B矩阵layout pattern，用于判断NZ格式与转置（决定N方向核间对齐粒度） |
| `AType_` | A矩阵数据类型，NZ对齐粒度按元素宽度选择 |

| 公开类型别名 | 说明 |
| :--- | :--- |
| `BlockCoord` | `asc::te::coord<int64_t, int64_t, int64_t, int64_t>`，`(mOffset, nOffset, 0, 0)`为tile原点的GM绝对元素坐标 |
| `BlockShape` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>`，`(validM, validN, kSize, 1)` |

## 特殊数据结构

### `Params`

```cpp
struct Params {
    uint32_t cubeNumBlocksM{0};
    uint32_t cubeNumBlocksN{0};
    uint32_t baseM{0};
    uint32_t baseN{0};
    uint32_t iterateOrder{0};
};
```

| 字段 | 说明 |
| :--- | :--- |
| `cubeNumBlocksM` / `cubeNumBlocksN` | M/N方向的责任矩形数，乘积为参与计算的核数 |
| `baseM` / `baseN` | 单tile的M/N基准大小（来自host tiling的baseM/baseN） |
| `iterateOrder` | 核内遍历顺序：`ORDER_N`（M快变）或`ORDER_M`（N快变），与ops-nn旧实现的iterateOrder语义一致 |

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockSchedulerWqmmBlockSplit(const ProblemShape& problemShape, const Params& params);
```

完成全部per-core初始化：读取问题规模与`baseM/baseN`，按逻辑block id计算
`mDimIdx/nDimIdx`，得到责任矩形起点`coreMOffset/coreNOffset`与实际大小
`singleCoreM/singleCoreN`，最后按`baseM/baseN`切出`mTileCount_ * nTileCount_`个tile。
构造之后调度器不再有可变状态。

### `GetBlockNums`

```cpp
__aicore__ inline uint64_t GetBlockNums() const;
```

返回当前核责任矩形内的tile数；越界核返回0。

### `GetBlockCoord`

```cpp
__aicore__ inline BlockCoord GetBlockCoord(uint64_t tileIdx) const;
```

`tileIdx`是当前核内的局部序号；返回tile原点的GM绝对元素坐标。`iterateOrder ==
ORDER_N` 时M快变（先走完一列M tile再进位N），否则N快变——两种顺序对应ops-nn旧
`IterMatmulOut`的两条遍历分支。

### `GetBlockShape`

```cpp
__aicore__ inline BlockShape GetBlockShape(const BlockCoord& blockCoord) const;
```

按坐标裁剪当前tile的尾块：`validM/validN`取`baseM/baseN`与责任矩形剩余量的较小值；
K维返回完整`kSize`，K方向的分段由BlockMmad内部循环负责。

## Kernel内部调用

```cpp
BlockScheduler scheduler(params.problemShape, params.schedulerParams);
const uint64_t tileCount = scheduler.GetBlockNums();
for (uint64_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
    const auto blockCoord = scheduler.GetBlockCoord(tileIdx);
    const auto blockShape = scheduler.GetBlockShape(blockCoord);
    // AIC: blockMmad(blockA, blockYScale, blockC, blockShape);
    // AIV: blockPrologue(gmBlockB, gmBlockScale, blockShape);
}
```

AIC与AIV必须使用相同的`ProblemShape`和Scheduler参数构造，保证两侧按同一个
tile序列工作。完整用法见[Kernel Wqmm Mix Pergroup](../kernel/kernel_wqmm_mix_pergroup.md#执行流程)。

## 适用场景

- T-CG per-group A8W4量化matmul（`KernelMixWithWeightPergroupPrologue`调度类型）的
  AIC/AIV混合调度，每核责任区固定为一个M/N矩形。
- 需要与ops-nn旧实现逐tile对齐（相同分核、相同遍历顺序）的迁移场景。
