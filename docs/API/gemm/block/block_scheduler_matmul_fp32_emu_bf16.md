# Block Scheduler Matmul Emu BF16x9

> [代码位置](../../../../include/blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h)

## 功能说明

FP32仿真BF16x9 Matmul的调度器。它保存host预计算的固定量（tile几何、tile数与尾块、K分组、chunk调度、
workspace跨步和区域基址），并据此解码split / gemm / merge三个相位的work unit。构造时只读取problem shape的
M / N / K；workspace布局不在调度器里计算，由host tiling预计算后填入`Params`。

三个相位串行执行，每个相位都覆盖整个问题：

| 相位 | 执行核 | unit数 | unit编码 |
|------|--------|---------|-----------|
| split | AIV lane | `mCnt × kCnt + kCnt × nCnt` | 前`mCnt × kCnt`个是A tile（序号`mTile × kCnt + kSeg`），其后是B tile（序号`kSeg × nCnt + nTile`） |
| gemm | AIC core | `mCnt × nCnt × gCnt` | `t × gCnt + g`，`t`为输出tile（序号`mTile × nCnt + nTile`），`g`为K组 |
| merge | AIV lane | `mCnt × nCnt × 2` | `t × 2 + strip`，每个输出tile两条`baseM / 2`行的strip |

unit的分配也不在调度器里：kernel让每个AIC核以`blockDim`、每个AIV lane以`2 × blockDim`为步长轮询领取，
unit之间相互独立（见[Kernel Matmul Emu BF16x9](../kernel/kernel_matmul_fp32_emu_bf16.md#执行流程)）。
unit编号`u`的类型是`uint64_t`，unit数很大时中间乘积不会溢出。

该调度器独立实现，不复用[Block Scheduler公共框架](./block_scheduler.md)的Z型扫描和尾块处理。

## 模板参数

```cpp
template <class ProblemShape_>
class BlockSchedulerMatmulFp32EmuBf16;
```

| 参数 | 类型约束 | 说明 |
|------|----------|------|
| `ProblemShape_` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>` | 问题规模`(M, N, K, Batch)`，只使用前三维 |

## Params参数结构

```cpp
struct Params {
    // Tile geometry.
    uint32_t baseM{0};
    uint32_t baseN{0};
    uint32_t kL1{0};
    // Tile counts and tails.
    uint32_t mCnt{0};
    uint32_t nCnt{0};
    uint32_t kCnt{0};
    uint32_t mTail{0};
    uint32_t nTail{0};
    uint32_t kTail{0};
    // K split and the L0C chunk schedule.
    uint32_t kLen{0};
    uint32_t kLastLen{0};
    uint32_t gCnt{0};
    uint32_t accCnt{1};
    uint32_t chunkSegs{0};
    uint32_t lastChunkSegs{0};
    // Workspace strides (component region in bf16 elements, accumulator region in fp32 elements).
    uint64_t teA{0};
    uint64_t teB{0};
    uint64_t teC{0};
    uint64_t gSpan{0};
    uint64_t chainSpan{0};
    uint64_t compStrideA{0};
    uint64_t compStrideB{0};
    uint64_t stripRows{0};
    uint64_t stripElems{0};
    uint32_t lastStrip0Rows{0};
    uint32_t lastStrip1Rows{0};
    // Workspace region bases (component 0 / bucket 0).
    uint64_t offA0{0};
    uint64_t offB0{0};
    // Source storage order.
    bool transA{false};
    bool transB{false};
};
```

| 字段 | 说明 |
|------|------|
| `baseM` / `baseN` | 输出tile的M / N边长，16的倍数，由host tiling给出 |
| `kL1` | 一个K段的宽度（一次GM→L1搬运），16的倍数 |
| `mCnt` / `nCnt` / `kCnt` | 输出tile在M / N方向的个数、K段数，即`ceil(M / baseM)`、`ceil(N / baseN)`、`ceil(K / kL1)` |
| `mTail` / `nTail` / `kTail` | 末尾tile的有效行数、列数、末段的K；整除时分别等于`baseM`、`baseN`、`kL1` |
| `kLen` / `kLastLen` | 每个K组的段数、最后一个K组的段数（可能更短） |
| `gCnt` | K组数 |
| `accCnt` | 每个 (桶, 组, tile) 的交错GM累加器链数 |
| `chunkSegs` | 满组中每个L0C chunk的段数 |
| `lastChunkSegs` | 末组中每个chunk的段数 |
| `teA` / `teB` / `teC` | A / B分量tile和acc tile的元素数：`baseM × kL1`、`kL1 × baseN`、`baseM × baseN` |
| `gSpan` | 每 (链, 组) 的fp32元素数，`mCnt × nCnt × teC` |
| `chainSpan` | 每条链的fp32元素数，`gCnt × gSpan` |
| `compStrideA` / `compStrideB` | 相邻A / B分量之间的间距（bf16元素） |
| `stripRows` / `stripElems` | 一条merge strip的行数`baseM / 2`、元素数`stripRows × baseN` |
| `lastStrip0Rows` / `lastStrip1Rows` | 最后一个M tile第一条 / 第二条strip的行数，第二条在tile不足两条strip时为0 |
| `offA0` / `offB0` | A / B分量0的区域基址（bf16元素） |
| `transA` | A的存储序为`(K, M)`，split相位按存储序读取 |
| `transB` | B的存储序为`(N, K)`，split相位按存储序读取 |

所有字段都是host预计算的固定量，调度器只读取、不推导；tile几何必须满足
[BlockMmad Matmul Emu BF16x9](./block_mmad_matmul_fp32_emu_bf16x9.md#缓冲区布局)的片上预算，各量之间的关系见
[Workspace布局](#workspace布局)。

## 核心方法

### 构造函数

```cpp
__aicore__ inline BlockSchedulerMatmulFp32EmuBf16(const ProblemShape& shape, const Params& params);
```

保存`Params`，并读取problem shape的`M / N / K`（用于计算split相位的源矩阵偏移和merge相位的输出偏移）。

### 工作单元解码

```cpp
template <MatmulFp32EmuBf16Phase P>
__aicore__ inline auto GetBlockShape(uint64_t u) const;

template <MatmulFp32EmuBf16Phase P>
__aicore__ inline auto GetBlockCoord(uint64_t u, uint32_t round = 0U) const;
```

`GetBlockShape`返回unit的大小信息，`GetBlockCoord`返回unit的地址信息，返回类型是对应相位的tuple
（见[工作单元tuple](#工作单元tuple)）。`round`只在gemm相位使用，表示段在K组内的序号。

| 相位 | `GetBlockShape`内容 | `GetBlockCoord`内容 |
|------|----------------------|----------------------|
| split | 是否A tile、有效行数和列数、补零后的行数和行宽、元素数 | tile在源矩阵中的偏移和行宽、分量0在workspace中的基址、相邻分量的间距 |
| gemm | 该组的段数、每个chunk的段数（末组用`kLastLen` / `lastChunkSegs`） | 该段A / B分量0的workspace偏移、该段所属chunk的累加器偏移、bias列块的位置和长度 |
| merge | strip的有效行数和列数 | strip在输出C中的偏移和行宽、strip在尺度桶内的累加器偏移 |

## 工作单元tuple

每个相位的`shape` / `coord`类型定义在使用它的组件头文件里（split在kernel头文件，gemm在`BlockMmad`头文件，
merge在epilogue头文件）：

| 相位 | 类型 | 定义 | 内容 |
|------|------|------|------|
| split | `EmuSplitShape` | `tuple<bool, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t>` | 是否A tile、有效存储行数、每行有效元素数、补零后行数、补零后行宽、元素数（补零后行数 × 行宽） |
| split | `EmuSplitCoord` | `tuple<uint64_t, uint32_t, uint64_t, uint64_t>` | tile左上角在源矩阵中的fp32偏移、源矩阵行宽、分量0的bf16偏移、相邻分量的间距 |
| gemm | `EmuGemmShape` | `tuple<uint32_t, uint32_t>` | 该组的kL1段数、每个chunk的kL1段数 |
| gemm | `EmuGemmCoord` | `tuple<uint64_t, uint64_t, uint64_t, uint32_t, uint32_t>` | A分量0的bf16偏移、B分量0的bf16偏移、本轮所属chunk的fp32偏移（相对桶基址）、bias列块的GM偏移、需要加载的bias列数（0表示本轮不加bias） |
| merge | `EmuMergeShape` | `tuple<uint32_t, uint32_t>` | strip的有效行数、tile的有效列数 |
| merge | `EmuMergeCoord` | `tuple<uint64_t, uint32_t, uint64_t>` | strip左上角在输出C中的fp32偏移、输出行宽、strip在尺度桶内的fp32偏移 |

尾部tile的有效行列数来自`mTail` / `nTail` / `kTail`，split相位据此只读取有效区域，补零由组件完成。

## Workspace布局

各固定量由host按下面的关系预计算（`mCnt = ceil(M / baseM)`，`nCnt = ceil(N / baseN)`，`kCnt = ceil(K / kL1)`）：

```text
teA = baseM × kL1；teB = kL1 × baseN；teC = baseM × baseN
compStrideA = mCnt × kCnt × teA；compStrideB = kCnt × nCnt × teB
offA0 = 0；offB0 = 3 × compStrideA

gSpan = mCnt × nCnt × teC；chainSpan = gCnt × gSpan
offAcc0 = (3 × compStrideA + 3 × compStrideB) × 2 / 4
桶 j 基址 = offAcc0 + j × accCnt × chainSpan                    （j = 0, 1, 2）
acc[j][a][g][t] = 桶 j 基址 + a × chainSpan + g × gSpan + t × teC   （a = chunk % accCnt）
```

分量区依次是A0 / A1 / A2 / B0 / B1 / B2六个子区域，单位是bf16元素；累加器区紧跟在分量区之后，单位是fp32元素。
总workspace字节数：

```text
3 × (compStrideA + compStrideB) × 2 + accCnt × gCnt × 3 × gSpan × 4
```

其中`offAcc0`（及桶1、2的基址）、`chunkCount`、`lastChunkCount`不由调度器使用，由调用方分别经`BlockMmad`、`BlockEpilogue`的`Params`下发。

K分组和chunk调度满足以下关系：

```text
kLastLen = kCnt − (gCnt − 1) × kLen                 前 gCnt − 1 组各 kLen 段，末组 kLastLen 段
chunkCount = ceil(kLen / chunkSegs)；lastChunkCount = ceil(kLastLen / lastChunkSegs)
```

merge相位的strip：`stripRows = baseM / 2`，`stripElems = stripRows × baseN`，
`lastStrip0Rows = min(stripRows, mTail)`，`lastStrip1Rows = max(mTail − stripRows, 0)`。

## 使用示例

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ProblemShape>;

Scheduler::Params schedulerParams{};   // 各字段由 host tiling 预计算
schedulerParams.baseM = baseM;
schedulerParams.transA = transX != 0;
schedulerParams.transB = transW != 0;
Scheduler scheduler(ProblemShape{m, n, k, 1}, schedulerParams);

const uint64_t splitUnitNum = static_cast<uint64_t>(schedulerParams.mCnt) * schedulerParams.kCnt +
                              static_cast<uint64_t>(schedulerParams.kCnt) * schedulerParams.nCnt;
for (uint64_t u = lane; u < splitUnitNum; u += lanes) {   // 本 lane 轮询领取的 split unit
    const auto shape = scheduler.GetBlockShape<Blaze::Gemm::MatmulFp32EmuBf16Phase::SPLIT>(u);
    const auto coord = scheduler.GetBlockCoord<Blaze::Gemm::MatmulFp32EmuBf16Phase::SPLIT>(u);
    // 交给 split 组件处理
}
```

通常由kernel构造scheduler并完成解码（见[Kernel Matmul Emu BF16x9](../kernel/kernel_matmul_fp32_emu_bf16.md)），
使用方只需在`Params`中填入host预计算的各字段。

## 相关文档

- [BlockMmad Matmul Emu BF16x9](./block_mmad_matmul_fp32_emu_bf16x9.md)
- [Kernel Matmul Emu BF16x9](../kernel/kernel_matmul_fp32_emu_bf16.md)
- [Block Epilogue Emu BF16x9](../../epilogue/block/block_epilogue_fp32_emu_bf16.md)
