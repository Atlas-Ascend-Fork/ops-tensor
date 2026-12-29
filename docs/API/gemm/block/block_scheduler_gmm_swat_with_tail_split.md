# Block Scheduler GMM SWAT With Tail Split

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h)

## 功能说明

Grouped Matmul的BlockScheduler组件，用于QGMM MX Tensor API kernel。调度器按group逐次更新问题规模，在group间延续物理核分配位置以均衡负载，并在末组计算量较小时利用空闲核拆分M/N tail block。
普通QGMM使用通用block坐标接口；GMMAQ ActivationQuant使用MX group/block偏移接口；
SwiGLU MX融合Kernel使用专用接口解析完整N的左右半区及量化输出偏移。

**框架参考**：[Block Scheduler公共框架](./block_scheduler.md)

## 特殊约束

### 适用路径

适用于grouped matmul场景，当前由`GemmUniversal`的QGMM MX特化使用，不处理split-K；K维仅作为shape字段保留。

### 扫描策略

使用SWAT扫描策略，沿M轴以`GMM_WINDOW_LEN`为窗口组织block，并在奇数行反向扫描N轴以提升局部性。

### Tail Split

Tail split由调用方在末组按需触发。`SetTailAlign`配置M/N tail的最小对齐粒度，`UpdateTailTile`根据剩余空闲核数拆分末尾M/N tail tile。

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| `GMM_WINDOW_LEN` | SWAT扫描的M轴窗口长度，当前为4 |
| `INNER_AXIS_MIN_SPLIT_VAL` | 内轴最小切分值，当前为128 |

## 特殊类型别名

| 别名 | 含义 |
|------|------|
| `ProblemShape` | 问题总规模，`Shape<int64_t, int64_t, int64_t, int64_t>` |
| `BlockShape` | 单核基本块大小与M/N tail split偏移 |
| `BlockCoord` | block坐标，`Coord<int64_t, int64_t, int64_t, int64_t>` |

## 特殊数据结构

### Params

```cpp
struct Params {
    int32_t baseM;
    int32_t baseN;
};
```

| 参数 | 说明 |
|------|------|
| `baseM` | M轴基础tile大小 |
| `baseN` | N轴基础tile大小 |

### SwiGLU数据结构

```cpp
struct SwigluGroupParams {
    uint32_t groupIdx;
    int64_t groupMEndOffset;
    ProblemShape problemShape;
    bool singleW;
};

struct SwigluGroupInfo {
    int64_t aOffset;
    int64_t bOffset;
    int64_t scaleAOffset;
    int64_t scaleBOffset;
    int64_t outputOffset;
    int64_t outputScaleOffset;
    int64_t inputScaleK;
};

struct SwigluBlockInfo {
    BlockShape blockShape;
    BlockShape epilogueBlockShape;
    int64_t aMOffset;
    int64_t bLeftNOffset;
    int64_t bRightNOffset;
    SwigluOutputOffsets outputOffsets;
};
```

- `problemShape`中的N是SwiGLU拆分前完整N；调度本身使用的N是`N / 2`。
- `groupMEndOffset`是当前group在M轴上的累计结束位置，起始前缀为
  `groupMEndOffset - problemM`。
- `singleW=true`时B/ScaleB基址按`groupIdx`在单个连续Tensor内偏移；为`false`时调用方已经
  选择当前group的Tensor，group基址偏移为0。
- `bLeftNOffset`与`bRightNOffset`分别定位完整N的左右半区，二者相差`N / 2`。
- `epilogueBlockShape`的N是单半区宽度；Y/YScale offset均按`N / 2`输出空间计算。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockSchedulerGmmSwatWithTailSplit(const Params& params)
__aicore__ inline BlockSchedulerGmmSwatWithTailSplit(int32_t baseM, int32_t baseN, int32_t baseK)
```

功能：

- 初始化M/N轴基础tile大小。
- 三参数构造函数保留`baseK`以兼容kernel侧统一构造形式，调度器内部不使用K轴切分。

### UpdateNextProblem函数

```cpp
__aicore__ inline void UpdateNextProblem(const ProblemShape& problemShape)
```

功能：

- 刷新当前group的`m/n/k`问题规模。
- 重新计算M/N tile数、tail tile大小、轮次和起止物理核。
- 从上一group的结束核后继续分配，实现group间负载均衡。

### UpdateBaseM函数

```cpp
__aicore__ inline void UpdateBaseM(uint32_t baseM)
```

功能：

- 更新M轴基础tile大小，配合kernel侧M轴均衡逻辑使用。

### SetTailAlign函数

```cpp
__aicore__ inline void SetTailAlign(uint32_t mTailAlign, uint32_t nTailAlign)
```

功能：

- 配置M/N tail split的对齐粒度。
- `UpdateTailTile`会结合该粒度与剩余空闲核数计算tail拆分数。

### UpdateTailTile函数

```cpp
__aicore__ inline void UpdateTailTile()
__aicore__ inline void UpdateTailTile(uint32_t mTailCnt, uint32_t nTailCnt)
```

功能：

- 无参版本根据当前group的tail大小和空闲核数自动计算M/N tail split。
- 有参版本按调用方指定的`mTailCnt/nTailCnt`更新tail split状态。

### GetNextBlockCoord函数

```cpp
__aicore__ inline bool GetNextBlockCoord(BlockCoord& blockCoord)
```

功能：

- 返回当前核本轮需要处理的block坐标。
- 当当前核无更多block时返回`false`。

### GetBlockShape函数

```cpp
__aicore__ inline BlockShape GetBlockShape(const BlockCoord& blockCoord)
```

功能：

- 根据block坐标返回当前单核block的实际M/N形状。
- 在tail split场景下，返回值的第3/4维携带M/N split偏移；当拆分后当前核没有有效工作量时返回`{0, 0, 0, 0}`。

### GetEndBlockIdx函数

```cpp
__aicore__ inline int64_t GetEndBlockIdx() const
```

功能：

- 返回当前group分配后的结束物理核索引。
- kernel可据此判断末组是否有空闲核可用于tail split。

### GMMAQ MX地址接口

`UpdateMxGroup`、`GetMxGroupInfo`和`GetNextMxBlock`仅服务于
`kernel_qgmm_mx_activation_quant.h`。它们不改变通用SWAT分核规则，而是在通用
Block坐标之上补充MX数据布局所需的地址信息：

- Group级的A/B/ScaleA/ScaleB/Bias/Y/YScale起始偏移。
- FP4打包数据的元素到字节偏移换算。
- 当前Block的M/N坐标以及YScale的64元素分组偏移。

普通QGMM不调用这些接口，仍使用`GetNextBlockCoord`和`GetBlockShape`。

### SwiGLU MX地址接口

```cpp
__aicore__ inline void UpdateSwigluGroup(const SwigluGroupParams& params)
__aicore__ inline const SwigluGroupInfo& GetSwigluGroupInfo() const
__aicore__ inline bool GetNextSwigluBlock(SwigluBlockInfo& blockInfo)
```

`UpdateSwigluGroup`根据group的M前缀、完整N/K和`singleW`计算A/B/ScaleA/ScaleB/Y/YScale
基址。`GetNextSwigluBlock`在通用SWAT block上补充左右权重N offset、A的M offset，以及
Epilogue使用的输出offset。YScale每64个输出元素保存两个E8M0 scale，因此其行内offset
按32个输出元素递增1字节。

## 调度流程

```text
构造 scheduler
    -> SetTailAlign
    -> 每个 group 调用 UpdateNextProblem
    -> 末组按需调用 UpdateTailTile
    -> GetNextBlockCoord 获取 block 坐标
    -> GetBlockShape 获取 block 形状和 tail split 偏移

SwiGLU MX：
UpdateNextProblem(M, N / 2, K)
    -> UpdateSwigluGroup(M, N, K)
    -> GetNextSwigluBlock
    -> 左右 B/ScaleB slice + Y/YScale offset
```

## 适用场景

- QGMM MX Tensor API kernel。
- group间M/N规模动态变化的grouped matmul。
- 末组tile数少于可用核数，需要利用空闲核拆分M/N tail的场景。
- SwiGLU MX完整N的左右半区配对调度与输出偏移计算。
