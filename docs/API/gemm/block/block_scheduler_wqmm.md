# BlockSchedulerWqmmTailResplit

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_wqmm.h)

## 功能说明

该调度器将矩阵乘的M/N区域分配给AIC及其对应的两个AIV。
Host提供N轴主块和两段尾块的数量、长度，调度器据此计算各核的分块坐标和有效长度。
分块指一次处理的矩阵子区域；尾块是轴末端不足主块大小的区域，可进一步分为两段以分配给不同核。
K轴遍历由Kernel和BlockMmad负责。

## 模板与参数

模板参数`ProblemShape_`表达`(M,N,K)`，分别对应输入`x`的行数、权重`weight`的输出通道数及归约长度。

| `Params`成员 | 类型 | 含义 |
| --- | --- | --- |
| `mL1Tile` | `int64_t` | 每次处理的最大M长度，单位为元素 |
| `mainBlockCount`、`mainBlockSize` | `uint64_t` | N0主块数量、每块N长度 |
| `firstTailBlockCount`、`firstTailBlockSize` | `uint64_t` | N1尾块数量、每块N长度 |
| `secondTailBlockCount`、`secondTailBlockSize` | `uint64_t` | N2尾块数量、每块N长度 |
| `cubeNumBlocksM`、`cubeNumBlocksN` | `uint64_t` | M/N方向的AIC分核数 |

各N长度以元素计。调用方须保证M/N、`mL1Tile`和分核数为正，
三个N区间的`count*size`之和等于N，非空区间的分块长度为正。
主块和尾块的配置均须满足所用Kernel的片上缓冲区容量要求。
`Params`成员默认值均为0，使用前需要设置合法的分块配置。

## 公开接口

| 方法 | 含义及返回值 |
| --- | --- |
| 构造函数`(const ProblemShape_& problemShape, const Params& params)` | 根据当前核号初始化负责的区间 |
| `GetCoreNums()` | AIC数量，即`cubeNumBlocksM*cubeNumBlocksN` |
| `GetBlockNums()` | 当前核的`(M,N0,N1,N2)`分块数量；可用`auto`接收 |
| `GetBlockCoordM(mIdx)` | M起始坐标，类型为`uint64_t` |
| `GetBlockShapeM(coordM)` | M有效长度，类型为`uint64_t` |
| `GetBlockCoordN<N_RANGE>(nIdx)` | N起始坐标，类型为`uint64_t` |
| `GetBlockShapeN<N_RANGE>(coordN)` | N有效长度，类型为`uint64_t` |

坐标和长度均以元素计。`N_RANGE=0/1/2`分别表示N0、N1、N2。
坐标接口接收当前核内的分块序号；长度接口接收该轴的标量坐标，返回值裁剪到对应区间的边界。
Kernel根据这些标量构造Tensor切片所需的Shape/Coord。

## 分配规则

M轴先按`ceil(M/cubeNumBlocksM)`划分核间区间，每个核再以`mL1Tile`为步长遍历自己的区间。
N0、N1、N2在N轴上顺次相接：N0起点为0，后一区间起点为前一区间终点。

N0和N1都从N方向的第0个核开始轮转分配；N2从N1最后分配位置的下一核接续。
设当前N方向核号为`nDimIdx`，其第一个N2分块序号为：

```text
(nDimIdx + cubeNumBlocksN - firstTailBlockCount % cubeNumBlocksN) % cubeNumBlocksN
```

AIV将自身核号除以子核数量，得到对应AIC的逻辑核号。
AIC与AIV按M → N0 → N1 → N2的相同顺序遍历；每个M分块均遍历其负责的全部N区间。

## 分配示例

取`M=65`、`N=159`，`cubeNumBlocksM=1`、`cubeNumBlocksN=2`、`mL1Tile=32`，
N0为2块、每块64；N1为1块、长度15；N2为1块、长度16。
两个核的N分配如下，区间左闭右开：

| 区间 | N方向核0 | N方向核1 |
| --- | --- | --- |
| N0 `[0,128)` | `[0,64)` | `[64,128)` |
| N1 `[128,143)` | `[128,143)` | 无 |
| N2 `[143,159)` | 无 | `[143,159)` |

两个核都处理M起点0、32、64，对应有效长度32、32、1。
每个M分块内，核0依次处理N0和N1，核1依次处理N0和N2。
