# Block Scheduler Quant Batch Matmul

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_qbmm.h)

## 功能说明

量化Batch Matmul调度器，支持多Batch维度切分、尾块切分、负载均衡、Z型扫描。适用于Quant Batch Matmul MX Kernel场景，支持MxFP4/MxFP8量化数据类型。

**继承自**：[Block Scheduler公共框架](./block_scheduler.md)

## 模板参数

### 模板参数列表

```cpp
template <
    typename ProblemShape_,     // 问题规模类型
    uint64_t FullLoadMode_,     // 全载模式
    typename LayoutA_,          // A 矩阵布局类型
    typename LayoutB_,          // B 矩阵布局类型
    typename AType_>            // A 矩阵数据类型
class BlockSchedulerQuantBatchMatmulV3;
```

### 参数详解

| 参数 | 类型约束 | 默认值 | 说明 |
|------|----------|--------|------|
| ProblemShape_ | `Shape<int64_t, int64_t, int64_t>` | - | 问题规模`(m, n, k)` |
| FullLoadMode_ | `uint64_t` | 0 | 全载模式：0 = 非全载，1 = A全载 |
| LayoutA_ | Layout Pattern类型 | - | A矩阵布局类型，用于判断转置 |
| LayoutB_ | Layout Pattern类型 | - | B矩阵布局类型，用于判断转置和NZ格式 |
| AType_ | `fp4x2_e2m1_t`, `fp4x2_e1m2_t`, `fp8_e5m2_t`, `fp8_e4m3fn_t` | - | A矩阵数据类型，用于判断NZ对齐粒度 |

**转置判断**：

```cpp
// 通过 IsTrans trait 自动判断转置
bool TRANS_A = IsTrans<LayoutA>::value;  // A 矩阵是否转置
bool TRANS_B = IsTrans<LayoutB>::value;  // B 矩阵是否转置
```

**NZ格式判断**：

```cpp
// 通过 IsWeightNz trait 判断 B 矩阵是否为 NZ 格式
bool WEIGHT_NZ = IsWeightNz<LayoutB>::value;
```

### AType_ 参数详解

**支持的量化数据类型**：

| 数据类型 | 说明 | NZ对齐粒度（!TRANS_B） |
|---------|------|----------------------|
| `fp4x2_e2m1_t` | MxFP4 E2M1格式 | 64（Align64） |
| `fp4x2_e1m2_t` | MxFP4 E1M2格式 | 64（Align64） |
| `fp8_e5m2_t` | MxFP8 E5M2格式 | 32（Align32） |
| `fp8_e4m3fn_t` | MxFP8 E4M3FN格式 | 32（Align32） |

**NZ对齐粒度说明**：

- `WEIGHT_NZ = true`且`!TRANS_B`时，N轴按AType选择对齐粒度
  - **FP4类型**：调用`Align64`（对齐到64）
  - **FP8类型**：调用`Align32`（对齐到32）
- `TRANS_B = true`时，N轴按`BLOCK_CUBE`对齐（当前实现调用`Align16`）

### 转置判断

根据布局类型判断转置：

- **TRANS_A**：`IsTrans<LayoutA_>::value`
- **TRANS_B**：`IsTrans<LayoutB_>::value`

### 尾块切分

支持尾块tile切分：

- **mTailTile**：M轴尾块切分数量
- **nTailTile**：N轴尾块切分数量
- **totalTailTile**：总尾块切分数量（mTailTile × nTailTile）

### Z型扫描

使用Z型扫描策略：

- **WINDOW_LEN = 4**：扫描窗口大小
- **正向扫描**：偶数行（rowIdx % 2 == 0）
- **反向扫描**：奇数行（rowIdx & 1）

### 负载均衡

支持负载均衡配置：

- **mBaseNormCnt**：M轴正常tile数量
- **mBaseTailMain**：M轴尾块主尺寸
- **nBaseNormCnt**：N轴正常tile数量
- **nBaseTailMain**：N轴尾块主尺寸

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| WINDOW_LEN | Z型扫描窗口长度（4） |
| TRANS_A | A矩阵是否转置 |
| TRANS_B | B矩阵是否转置 |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| BlockShape | Block形状：`Shape<int64_t, int64_t, int64_t, int64_t>` |
| BlockCoord | Block坐标：`Coord<int64_t, int64_t>`，仅包含`(mTileIdx, nTileIdx)` |
| ProblemShape | 问题规模类型（模板参数） |
| AType | A矩阵数据类型（模板参数） |

## 特殊数据结构

### Params

```cpp
struct Params {
    int64_t baseM;              // L0 M 维度 base 大小
    int64_t baseN;              // L0 N 维度 base 大小
    int64_t mTailTile;          // M 轴尾块切分数量
    int64_t nTailTile;          // N 轴尾块切分数量
    int64_t mBaseTailSplitCnt;  // M 轴尾块 L1 切分数量
    int64_t nBaseTailSplitCnt;  // N 轴尾块 L1 切分数量
    int64_t mTailMain;          // M 轴尾块主尺寸
    int64_t nTailMain;          // N 轴尾块主尺寸
};
```

## 特殊成员变量

| 变量 | 说明 |
|------|------|
| baseM_, baseN_ | L0 base形状 |
| mBlockNums_, nBlockNums_, blockNums_ | M/N轴及总block数量 |
| mBaseNormCnt_, nBaseNormCnt_ | 正常block数量 |
| mBaseTailMain_, nBaseTailMain_ | 尾块主尺寸 |
| mBaseTailLast_, nBaseTailLast_ | 尾块最后尺寸 |
| mainWindow_, tailWindow_ | M轴主扫描窗口、尾扫描窗口 |
| blockIdx_, coreNums_ | 当前Block索引、总核数 |
| startBlockIdx_, endBlockIdx_ | 起始/结束Block索引 |
| roundIdx_, roundNums_ | 当前轮次、总轮次 |
| mTailTile_, nTailTile_, totalTailTile_ | 尾块切分数量 |
| mainRow_ | 主行数 |

尾块切分偏移由Scheduler成员保存；`GetBlockShape`计算当前block形状并刷新偏移，随后调用`GetTileCoord`获取包含尾块切分偏移的GM坐标。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockSchedulerQuantBatchMatmulV3(const ProblemShape& shape, const Params& params)
```

功能：初始化BlockSchedulerQuantBatchMatmulV3，计算block切分、尾块参数、轮次等。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| shape | ProblemShape | 问题规模`(m, n, k)` |
| params | Params | 调度参数 |

执行流程：

1. 读取问题规模中的`m`, `n`，设置`baseM_`, `baseN_`
2. 计算block数量：`mBlockNums_`, `nBlockNums_`, `blockNums_`
3. 计算扫描窗口：`mainWindow_`, `mainRow_`, `tailWindow_`
4. 计算轮次：`endBlockIdx_`, `roundNums_`
5. 计算尾块参数：根据`TRANS_A`和`TRANS_B`计算尾块尺寸

### UpdateTailTile

```cpp
__aicore__ inline void UpdateTailTile(uint32_t mTailTile, uint32_t nTailTile)
```

功能：更新尾块切分数量，重新计算结束Block索引和轮次。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| mTailTile | uint32_t | M轴尾块切分数量 |
| nTailTile | uint32_t | N轴尾块切分数量 |

### GetTotalCnt

```cpp
__aicore__ inline int64_t GetTotalCnt()
```

功能：返回总block数量（`blockNums_`）。为保持现有接口兼容性，函数名仍为`GetTotalCnt`。

### GetEndBlockIdx

```cpp
__aicore__ inline int64_t GetEndBlockIdx()
```

功能：返回结束Block索引（`endBlockIdx_`）。

### GetBlockShape

```cpp
template <QuantMode AQuantMode_, QuantMode BQuantMode_, bool WeightNz_ = false>
__aicore__ inline BlockShape GetBlockShape(BlockCoord blockCoord)
```

功能：返回当前Block的形状，支持量化模式和NZ格式。

说明：`CalSingleCoreShapeByCoord`为私有辅助方法，由`GetBlockShape`内部调用，不属于对外接口。

参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| AQuantMode_ | QuantMode | A矩阵量化模式（PERGROUP/PERBLOCK） |
| BQuantMode_ | QuantMode | B矩阵量化模式（PERGROUP/PERBLOCK） |
| WeightNz_ | bool | B矩阵是否为NZ格式 |
| blockCoord | BlockCoord | Block坐标 |

返回值：`BlockShape {singleCoreM, singleCoreN, mSplitAddrOffset, nSplitAddrOffset}`。
其中`mSplitAddrOffset`、`nSplitAddrOffset`为当前尾块切分的GM坐标增量，同时会记录在Scheduler内部供`GetTileCoord`使用。

特殊逻辑：

- **尾块切分判断**：`totalTailTile_ > 1 && roundIdx_ == roundNums_`
- **FP4对齐**：FP4 + `TRANS_A`时M对齐到2，FP4 + `!TRANS_B`时N对齐到2
- **PERBLOCK模式**：对齐到PER_BLOCK_SIZE或2的幂次方
- **NZ格式对齐**：`!TRANS_B`时根据AType对齐到64/32，`TRANS_B`时对齐到BLOCK_CUBE（16）

### UpdateNextBatchBlockRoundParams

```cpp
__aicore__ inline void UpdateNextBatchBlockRoundParams()
```

功能：更新下一Batch的Block轮次参数。
执行流程：

1. 更新`startBlockIdx_`和`endBlockIdx_`
2. 重置`roundIdx_ = 0`
3. 重新计算`roundNums_`

### GetTileIdx

```cpp
__aicore__ inline bool GetTileIdx(BlockCoord& blockCoord)
```

功能：获取当前轮次的block坐标。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| blockCoord | BlockCoord& | Block坐标（原地修改） |

返回值：

- **true**：当前轮次有效，返回block坐标
- **false**：当前轮次结束

执行流程：

1. 判断轮次结束：`roundIdx_ >= roundNums_`
2. 计算block索引：根据全载模式计算
3. Z型扫描：计算`blockCoordM`, `blockCoordN`
4. 反向扫描：奇数行反向（`blockCoordN = nBlockNums_ - 1 - blockCoordN`）
5. 更新`roundIdx_++`

### GetTileCoord

```cpp
__aicore__ inline void GetTileCoord(BlockCoord blockCoord, int64_t& mPos, int64_t& nPos)
```

功能：根据Block坐标和Scheduler内部记录的尾块切分偏移计算GM地址偏移。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| blockCoord | BlockCoord | Block坐标 |
| mPos | int64_t& | M轴GM偏移（原地修改） |
| nPos | int64_t& | N轴GM偏移（原地修改） |

## 调用示例

### 组件组装

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t>;
using LayoutA = asc::te::nz_layout_ptn;
using LayoutB = asc::te::nz_layout_ptn;
using AType = fp4x2_e2m1_t;
constexpr uint64_t FULL_LOAD_MODE = 0;

using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<
    ProblemShape, FULL_LOAD_MODE, LayoutA, LayoutB, AType>;
```

### 参数准备

```text
BlockScheduler::Params params = {
    baseM,              // L0 M 维度 base（如 128）
    baseN,              // L0 N 维度 base（如 128）
    mTailTile,          // M 轴尾块切分数量（如 1）
    nTailTile,          // N 轴尾块切分数量（如 1）
    mBaseTailSplitCnt,  // M 轴尾块 L1 切分数量（如 1）
    nBaseTailSplitCnt,  // N 轴尾块 L1 切分数量（如 1）
    mTailMain,          // M 轴尾块主尺寸（如 1）
    nTailMain           // N 轴尾块主尺寸（如 1）
};
```

### 组件初始化

```text
ProblemShape shape{m, n, k};
BlockScheduler scheduler(shape, params);
```

### 更新尾块切分

```text
scheduler.UpdateTailTile(mTailTile, nTailTile);
```

### 获取block数量

```text
int64_t totalCnt = scheduler.GetTotalCnt();
```

### Block循环处理

```text
BlockCoord blockCoord{0, 0};
while (scheduler.GetTileIdx(blockCoord)) {
    // 获取 Block 形状
    constexpr auto A_QUANT_MODE = QuantMode::MX_PERGROUP_MODE;
    constexpr auto B_QUANT_MODE = QuantMode::MX_PERGROUP_MODE;
    constexpr bool WEIGHT_NZ = true;
    auto blockShape = scheduler.GetBlockShape<A_QUANT_MODE, B_QUANT_MODE, WEIGHT_NZ>(blockCoord);

    int64_t singleCoreM = Get<0>(blockShape);
    int64_t singleCoreN = Get<1>(blockShape);
    int64_t mSplitOffset = Get<2>(blockShape);
    int64_t nSplitOffset = Get<3>(blockShape);

    // 获取 GM 地址偏移
    int64_t mPos, nPos;
    scheduler.GetTileCoord(blockCoord, mPos, nPos);

    // 执行 BlockMmadMX 计算
    // ...
}
```

### 更新下一Batch

```text
scheduler.UpdateNextBatchBlockRoundParams();
```

## 数据流

### Tile切分流程

```text
问题规模 (m, n, k)
    ↓
L0 tile 切分 (baseM, baseN)
    ↓
tile 数量计算 (mCnt × nCnt)
    ↓
尾块参数计算 (mBaseNormCnt, mBaseTailMain, nBaseNormCnt, nBaseTailMain)
    ↓
轮次计算 (round, startBlockIdx, endBlockIdx)
    ↓
Z 型扫描 (mCoreNum, mainRow, mTailCoreNum)
    ↓
Block 形状/坐标 (singleCoreM, singleCoreN, mPos, nPos)
```

尾块切分时，`GetBlockShape`会刷新Scheduler内部的切分偏移；调用方随后直接调用`GetTileCoord(blockCoord, mPos, nPos)`即可得到包含尾块切分偏移的GM坐标。

### 量化模式对齐流程

```text
GetBlockShape<QuantMode, QuantMode, WEIGHT_NZ>
    ↓
尾块切分判断 (totalTailTile > 1 && roundIdx == round)
    ↓
FP4 对齐：TRANS_A → M 对齐到 2，!TRANS_B → N 对齐到 2
    ↓
PERBLOCK 模式：对齐到 PER_BLOCK_SIZE 或 2 的幂次方
    ↓
NZ 格式对齐：!TRANS_B → FP4 Align64 / FP8 Align32，TRANS_B → Align16
    ↓
返回 BlockShape {singleCoreM, singleCoreN, mSplitAddrOffset, nSplitAddrOffset}
```

### Z型扫描流程

```text
blockIdx 计算
    ↓
rowIdx = blockIdx / nCnt / mCoreNum
    ↓
rowIdx < mainRow：blockCoordM = rowIdx × mCoreNum + blockIdx % mCoreNum
    ↓
rowIdx == mainRow：尾窗口计算
    ↓
rowIdx & 1：反向扫描（blockCoordN = nCnt - 1 - blockCoordN）
```

## 性能优化建议

### baseM/baseN配置

- **建议值**：根据量化数据类型选择（如128）
- **NZ对齐**：`WEIGHT_NZ`场景下，`!TRANS_B`时N轴按FP4 64 / FP8 32对齐，`TRANS_B`时按16对齐

### 尾块切分配置

- **mTailTile/nTailTile**：建议尾块切分数量不超过4
- **mBaseTailSplitCnt/nBaseTailSplitCnt**：建议L1尾块切分数量为1（不切分）

### 全载模式选择

- **非全载模式（FullLoadMode = 0）**：适用于一般场景
- **A全载模式（FullLoadMode = A_FULL_LOAD_MODE）**：适用于大K、小M场景

### 量化模式选择

- **PERGROUP_MODE**：per-group量化，适用于小规模量化
- **PERBLOCK_MODE**：per-block量化，对齐要求更高

### NZ格式优化

- **WEIGHT_NZ = true**：B矩阵NZ格式，提升L1/L0搬运效率
- 对齐要求：`!TRANS_B`时根据AType选择64/32对齐，`TRANS_B`时对齐到16

### 适用场景

- **Quant Batch Matmul MX Kernel**：量化Batch Matmul
- **MxFP4/MxFP8量化**：支持FP4 E2M1/E1M2和FP8 E5M2/E4M3FN
- **多Batch维度**：支持4维Batch（batchA/A2/A3/A4）
- **负载均衡**：动态调整tile分配
