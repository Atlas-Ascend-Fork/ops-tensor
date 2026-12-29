# Block Scheduler StreamK

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_matmul_streamk.h)

## 功能说明

StreamK调度器，支持DP+SK混合策略。将问题规模切分为DP（Data Parallel）模式和SK（StreamK）模式的tile，适用于StreamK Kernel的AIC+AIV双核协同计算场景。

**继承自**：[Block Scheduler公共框架](./block_scheduler.md)

## 模板参数

### 模板参数列表

```cpp
template <typename ProblemShape_>
class BlockSchedulerMatmulStreamK;
```

### 参数详解

| 参数 | 类型约束 | 默认值 | 说明 |
|------|----------|--------|------|
| ProblemShape_ | `Shape<int64_t, int64_t, int64_t, int64_t>` | - | 问题规模`(m, n, k, batch)` |

### ProblemShape参数详解

**类型定义**：

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
```

**参数组成**：

| 索引 | 参数 | 类型 | 说明 | 示例值 |
|------|------|------|------|--------|
| 0 | m | int64_t | M轴尺寸（矩阵A的行数） | 1024 |
| 1 | n | int64_t | N轴尺寸（矩阵B的列数） | 1024 |
| 2 | k | int64_t | K轴尺寸（矩阵A的列数 = 矩阵B的行数） | 512 |
| 3 | batch | int64_t | Batch数量（0或1表示单batch） | 1 |

**使用示例**：

```cpp
// 定义 ProblemShape 类型
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

// 创建 ProblemShape 实例
ProblemShape problemShape{1024, 1024, 512, 1};  // (M, N, K, Batch)

// 获取各维度值
int64_t m = Get<0>(problemShape);
int64_t n = Get<1>(problemShape);
int64_t k = Get<2>(problemShape);
int64_t batch = Get<3>(problemShape);
```

**参数约束**：

- `m > 0`：M轴尺寸必须大于0
- `n > 0`：N轴尺寸必须大于0
- `k > 0`：K轴尺寸必须大于0
- `batch >= 0`：Batch数量，0或1表示单batch
- `m`, `n`, `k`建议与`baseM`, `baseN`, `baseK`成倍数关系，减少尾块开销

**特殊说明**：

- **单Batch场景**：`batch = 0`或`batch = 1`，不进行Batch循环
- **多Batch场景**：`batch > 1`，Kernel层会进行Batch循环处理
- StreamK调度器会根据ProblemShape计算tile切分和DP+SK混合策略

## 准入条件

StreamK调度器的DP+SK划分依赖核心不变量：**`tailMNBlockNums != 0`（存在真实的SK块）**。
`CheckIsSkScene`以"最后一核轮 = 尾部SK块"作为判定依据，当MN块数可整除核数时该假设不成立，tiling侧必须保证不进入此场景。

| 准入条件 | 表达式 | 违反后果 |
|----------|--------|----------|
| 非整除约束（必需） | `(mBlockNums × nBlockNums) % usedCoreNum != 0`且`mBlockNums × nBlockNums >= usedCoreNum` | 整除时不存在SK块，末轮DP块被误判为SK（结果写workspace且AIV拒绝回写），输出整片全零（无兜底） |
| 多batch口径（必需） | `(mBlockNums × nBlockNums × batch) % usedCoreNum != 0`（SK块存在时） | AIV侧`lastLoopTotalCnt`按**含batch**口径计算，整除时AIV全部早退，workspace结果不被汇聚回写 |
| 尾轮长度约束（DPSK推荐） | `totalMNCnt % aicNum <= aicNum / 2` | 尾部SK轮长度超过DP轮一半，负载失衡，性能劣化 |

两个推荐准入窗口：

- **纯SK场景（MN小、K大切K）**：
  - `totalMNCnt = mBlockNums × nBlockNums <= aicNum / 2`（单轮约束，多轮直接退回非StreamK模板）
  - `kCnt = aicNum / totalMNCnt >= 2`，`singleCoreK = CeilDiv(k, kCnt)`
  - 该窗口下`usedCoreNum > totalMNCnt`恒成立，`tailMNBlockNums = totalMNCnt != 0`
- **DP+SK混合场景（MN大）**：
  - `totalMNCnt >= aicNum`
  - `totalMNCnt % aicNum != 0`且`totalMNCnt % aicNum <= aicNum / 2`
  - `kCnt = aicNum / (totalMNCnt % aicNum)`（依赖余数非零，整除会导致除零）

### DP+SK混合策略

StreamK调度器将tile分为两种模式：

- **DP（Data Parallel）模式**：完整tile，每个核独立处理完整的 (m, n) tile，结果直接输出到GM
- **SK（StreamK）模式**：K轴切分tile，多个核协同处理一个 (m, n) tile的不同K切分，结果输出到workspace

### DP模式block

- **block数量**：`totalMNBlockNumsInDP_ = mBlockNums_ × nBlockNums_ - tailMNBlockNums`
- **每个核处理**：完整的 (m, n) block，K轴不切分
- **输出目标**：GM（通过BlockMmad输出）

### SK模式block

- **block数量**：`tailMNBlockNums × skBlockNums`
- **每个核处理**：一个 (m, n) block的部分K切分
- **K切分数量**：`skBlockNums_ = CeilDiv(k_, skSingleCoreK_)`
- **输出目标**：workspace（通过BlockMmad输出）

### block索引分配

```text
blockIdx 判断：
DP 模式：CeilDiv((blockIdx + 1), usedCoreNums_) < CeilDiv(blockNums_, usedCoreNums_)
SK 模式：CeilDiv((blockIdx + 1), usedCoreNums_) == CeilDiv(blockNums_, usedCoreNums_)
```

### Z型扫描

使用Z型扫描策略：

- **正向扫描**：偶数行（rowIdx % 2 == 0）
- **反向扫描**：奇数行（rowIdx % 2 != 0）

## Params参数结构

### 结构定义

```cpp
struct Params {
    int64_t usedCoreNum{0};                                   // 使用的核数
    int64_t baseM{0};                                         // L0 M 维度 base 大小
    int64_t baseN{0};                                         // L0 N 维度 base 大小
    int64_t baseK{0};                                         // L0 K 维度 base 大小
    int64_t singleCoreK{0};                                   // SK 模式下单核处理的 K 大小
    int64_t kL1{0};                                           // L1 K 维度大小
    uint8_t isHf32{0};                                        // HF32模式标志 (0=关闭, 1=开启)
    uint32_t l2CacheMode = L2_CACHE_DEFAULT; // L2 Cache 配置
};
```

说明：

- `usedCoreNum`：参与计算的AIC核数量
- `baseM` / `baseN`：L0 M/N维度base形状，同时作为L1 M/N维度
- `baseK`：L0 K维度base形状
- `singleCoreK`：SK模式下单核处理的K维大小（用于K轴切分）
- `kL1`：L1 K维度大小
- `isHf32`：HF32模式标志（uint8_t类型，0 = 关闭，1 = 开启）
- `l2CacheMode`：L2 Cache配置模式（uint32_t类型）

## 特殊成员变量

| 变量 | 说明 |
|------|------|
| usedCoreNums_ | 使用的核数 |
| skBlockNums_ | SK模式K轴block数量 |
| blockNums_ | 总block数量（DP block + SK block） |
| totalMNBlockNumsInDP_ | DP模式block数量 |
| mBlockIdx_ | 当前M轴block索引 |
| nBlockIdx_ | 当前N轴block索引 |
| kBlockIdx_ | 当前K轴切分索引（SK模式） |
| curKBlockNums_ | 当前K轴block数量（DP = 1, SK = skBlockNums_） |
| skSingleCoreK_ | SK模式单核K大小 |

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockSchedulerMatmulStreamK(const ProblemShape& shape, const Params& params)
```

功能：初始化BlockSchedulerMatmulStreamK，计算DP+SK混合tile切分。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| shape | ProblemShape | 问题规模`(m, n, k, batch)` |
| params | Params | 调度参数（usedCoreNum, baseM, baseN, baseK, singleCoreK, kL1, isHf32, l2CacheMode） |

执行流程：

1. 设置问题规模：`m_`, `n_`, `k_`, `batch_`
2. 设置L1/L0形状：`mL1_ = baseM`, `nL1_ = baseN`, `skSingleCoreK_ = singleCoreK`, `kL1_`, `baseK_`
3. 计算block数量：`mBlockNums_ = CeilDiv(m_, mL1_)`, `nBlockNums_ = CeilDiv(n_, nL1_)`, `skBlockNums_ = CeilDiv(k_, skSingleCoreK_)`
4. 计算DP+SK block：
   - `tailMNBlockNums = (mBlockNums_ × nBlockNums_) % usedCoreNums_`（SK模式block数量）
   - `totalMNBlockNumsInDP_ = mBlockNums_ × nBlockNums_ - tailMNBlockNums`（DP模式block数量）
   - `blockNums_ = totalMNBlockNumsInDP_ + tailMNBlockNums × skBlockNums_`（总block数量）
5. 设置HF32和L2 Cache模式：`isHf32_`, `l2CacheMode_`

### GetBlockNums

```cpp
__aicore__ inline int64_t GetBlockNums()
```

功能：返回总block数量（`blockNums_ × batch_`）。

### GetCoreNums

```cpp
__aicore__ inline int64_t GetCoreNums()
```

功能：返回实际需要的核数量（不超过block总数）。

### GetBlockShape

```cpp
__aicore__ inline BlockShape GetBlockShape(int64_t blockIdx)
```

功能：返回当前block的单核形状。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| blockIdx | int64_t | block索引 |

返回值：`BlockShape {blkM, blkN, blkK, 0}`
特殊逻辑：

- **尾块判断**：`mBlockIdx_ == (mBlockNums_ - 1)`或`nBlockIdx_ == (nBlockNums_ - 1)`
- **K切分尾块**：`kBlockIdx_ == (curKBlockNums_ - 1)`
- **DP模式**：`blkK = k_`（完整K）
- **SK模式**：`blkK = skSingleCoreK_`或`tailSingleCoreK`

### GetBlockCoord

```cpp
__aicore__ inline BlockCoord GetBlockCoord(int64_t blockIdx)
```

功能：返回当前block的单核坐标。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| blockIdx | int64_t | block索引 |

返回值：`BlockCoord {mBlockIdx_, nBlockIdx_, kBlockIdx_, 0}`
说明：K轴索引`kBlockIdx_`仅在SK模式有效（DP模式为0）。

### CheckIsSkScene

```cpp
__aicore__ inline bool CheckIsSkScene(int64_t blockIdx)
```

功能：判断当前block是否为SK模式。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| blockIdx | int64_t | block索引 |

返回值：

- **true**：SK模式（K轴切分）
- **false**：DP模式（完整block）

判断逻辑：

```text
CeilDiv((blockIdx + 1), usedCoreNums_) == CeilDiv(blockNums_, usedCoreNums_)
```

## 调用示例

### 组件组装

```cpp
using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;
```

### 参数准备

```text
BlockScheduler::Params params = {
    usedCoreNum,     // 使用的核数（如 8）
    baseM,           // L0 M 维度 base（如 256）
    baseN,           // L0 N 维度 base（如 256）
    baseK,           // L0 K 维度 base（如 32）
    singleCoreK,     // SK 模式单核 K 大小（如 k_ / 4）
    kL1,             // L1 K 维度（如 baseK）
    isHf32,          // HF32 模式（uint8_t，0 或 1）
    l2CacheMode      // L2 Cache 配置
};
```

### 组件初始化

```text
ProblemShape shape{m, n, k, batch};
BlockScheduler scheduler(shape, params);
```

### 获取block数量

```text
int64_t blockNums = scheduler.GetBlockNums();
int64_t coreNums = scheduler.GetCoreNums();
for (int64_t blockIdx = GetBlockIdx(); blockIdx < blockNums; blockIdx += coreNums) {
    // 处理 block
}
```

### 判断DP/SK模式

```text
bool isSkScene = scheduler.CheckIsSkScene(blockIdx);
if (isSkScene) {
    // SK 模式：输出到 workspace
} else {
    // DP 模式：输出到 GM
}
```

### 获取单核形状

```text
auto singleCoreShape = scheduler.GetBlockShape(blockIdx);
int64_t blkM = Get<0>(singleCoreShape);
int64_t blkN = Get<1>(singleCoreShape);
int64_t blkK = Get<2>(singleCoreShape);
```

### 获取单核坐标

```text
auto singleCoreCoord = scheduler.GetBlockCoord(blockIdx);
int64_t mBlockIdx = Get<0>(singleCoreCoord);
int64_t nBlockIdx = Get<1>(singleCoreCoord);
int64_t kBlockIdx = Get<2>(singleCoreCoord);  // SK 模式有效
```

## 数据流

### DP+SK混合策略流程

```text
问题规模 (m, n, k, batch)
    ↓
tile 切分 (mBlockNums, nBlockNums, skBlockNums)
    ↓
DP block 数量 = mBlockNums × nBlockNums - tailMNBlockNums
    ↓
SK block 数量 = tailMNBlockNums × skBlockNums
    ↓
总 block 数量 = DP block + SK block
    ↓
block 索引判断 (CheckIsSkScene)
    ↓
DP 模式：完整 block，输出到 GM
SK 模式：K 轴切分，输出到 workspace
```

### DP模式流程

```text
blockIdx 判断：CeilDiv((blockIdx + 1), usedCoreNums) < CeilDiv(blockNums, usedCoreNums)
    ↓
curKBlockNums = 1（不切分 K）
    ↓
kBlockIdx = 0
    ↓
GetBlockShape：blkK = k_（完整 K）
    ↓
BlockMmad：输出到 GM
```

### SK模式流程

```text
blockIdx 判断：CeilDiv((blockIdx + 1), usedCoreNums) == CeilDiv(blockNums, usedCoreNums)
    ↓
curKBlockNums = skBlockNums（K 轴切分）
    ↓
kBlockIdx = (blockIdx % usedCoreNums) % curKBlockNums
    ↓
GetBlockShape：blkK = skSingleCoreK_ 或 tailSingleCoreK
    ↓
BlockMmad：输出到 workspace
    ↓
BlockEpilogue（AIV）：workspace 汇聚 → GM
```

### Z型扫描流程

```text
mnIdxInCurLoop（DP/SK 模式的 MN 索引）
    ↓
rowIdx = mnIdxInCurLoop / nBlockNums / mainWindow
    ↓
rowIdx < mainRow：mBlockIdx = rowIdx × mainWindow + mnIdxInCurLoop % mainWindow
    ↓
rowIdx == mainRow：尾窗口计算
    ↓
rowIdx % 2 != 0：反向扫描（nBlockIdx = nBlockNums - 1 - nBlockIdx)
```

## 性能优化建议

### usedCoreNums配置

- **建议值**：根据实际AIC核数量设置（如8、16）
- **SK模式比例**：`tailMNBlockNums = (mBlockNums × nBlockNums) % usedCoreNums`
- **准入检查**：`mBlockNums × nBlockNums`（多batch时含batch）须不能整除`usedCoreNums`，否则不满足StreamK准入条件（详见[准入条件](#准入条件)）
- **优化**：调整usedCoreNums以减少SK模式block数量

### singleCoreK配置

- **建议值**：约为`k_ / 4`，平衡K轴切分数量
- **SK block数量**：`skBlockNums = CeilDiv(k_, singleCoreK)`
- **优化**：调整singleCoreK以减少K轴切分数量

### DP+SK比例配置

- **DP模式**：`totalMNBlockNumsInDP_ = mBlockNums × nBlockNums - tailMNBlockNums`
- **SK模式**：`tailMNBlockNums × skBlockNums`
- **优化**：调整mBlockNums, nBlockNums, usedCoreNums以增加DP模式比例

### block形状配置

- **mL1 = baseM**：L1 M维度等于L0 base（如256）
- **nL1 = baseN**：L1 N维度等于L0 base（如256）
- **kL1**：L1 K维度（如baseK或更大）
- **优化**：使用性能最优的block形状

### HF32模式配置

- **isHf32 = 1**：启用HF32计算模式0 = 关闭，1 = 开启
- **适用场景**：需要高精度计算的FP32场景

### 适用场景

- **StreamK Kernel**：AIC + AIV双核协同
- **大矩阵场景**：(m × n × k) 较大，需要多核并行
- **K轴切分场景**：K维度远大于M/N
- **高并行度场景**：需要充分利用AIC和AIV双核
