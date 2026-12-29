# BlockMmad Matmul Emu BF16x9

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_fp32_emu_bf16x9.h)

## 功能说明

FP32仿真BF16x9矩阵乘的AIC计算Block。一次`operator()`调用处理一个 (输出tile `t`, K组`g`) 单元：
A、B各3个BF16分量tile从GM workspace搬入L1双缓冲，每个K段（`kL1`宽）按`baseK`节拍装入L0A/L0B的3+3驻留槽，
执行9个BF16 mmad，累加到3个尺度一致的L0C桶；每积累`chunkSegs`个段（一个chunk）后把3个桶
fixpipe到workspace累加器链。

**特化自**：[block_mmad.md](./block_mmad.md)公共模板，按`MatmulEmuBf16`调度策略特化。

## 调度策略

```cpp
struct MatmulFp32EmuBf16Policy {
    using ScheduleType = KernelMatmulFp32EmuBf16;
};
```

## 数据类型和布局

| 数据 | 类型 | Layout | 说明 |
|------|------|--------|------|
| A | `float` | `nd_ext_layout_ptn`或`dn_ext_layout_ptn` | 决定workspace中A tile的存储序；转置源走DN，L1使用ZN帧 |
| B | `float` | `nd_ext_layout_ptn`或`dn_ext_layout_ptn` | 同上 |
| C | `float` | `nd_ext_layout_ptn` | fp32输出tile |
| Bias | `float` | `nd_ext_layout_ptn` | 可选fp32 `[N]` bias |

`AType` / `BType`固定为`float`，其他类型在prologue的`static_assert`处编译失败。

## L0C桶与9个mmad

分量A1/A2、B1/B2存放在2^8域，9个乘积按`i + j`落在3个尺度上：

```text
acc0（尺度 1）   = A0·B0
acc1（尺度 2^8） = A0·B1 + A1·B0 + A0·B2 + A2·B0
acc2（尺度 2^16）= A1·B1 + A1·B2 + A2·B1 + A2·B2
```

bias作为acc0第一个mmad的C初值，只在K组0的首chunk、首段、首拍加一次。

## 缓冲区布局

| 缓冲 | 布局 | 容量约束 |
|------|------|----------|
| L1 | A槽（3分量 × 2缓冲，基址0）、B槽（3 × 2）、bias行 | `6 × (baseM + baseN) × kL1 × 2B ≤ L1` |
| L0A / L0B | 各3个驻留槽，每拍`baseK`宽，无双缓冲 | `3 × baseM × baseK × 2B ≤ 64KB`，`3 × baseK × baseN × 2B ≤ 64KB` |
| L0C | 3个桶区，间隔87040B（256KB / 3向下对齐到512B） | `baseM × baseN × 4B ≤ 87040B` |

`baseM` / `baseN` / `kL1`为16的倍数，`baseK`为16的倍数且整除`kL1`。L0A/L0B只约束一拍的宽度，K段的宽度由L1和
split组件的UB决定：split组件一次处理整个K段的tile，其UB约束为`6 × max(teA, teB) 字节 ≤ UB`
（`teA = baseM × kL1`，`teB = kL1 × baseN`）。典型取值：`baseM`、`baseN`、`kL1` ≤ 128，`baseK` ≤ 64
（`baseM` = `baseN` = 128、`baseK` = 64时，L1约束把`kL1`限制在128）。

## 数据流

```text
GM workspace（A0..A2 / B0..B2）──MTE2──→ L1（双缓冲）──MTE1（baseK 节拍）──→ L0A/L0B（3+3 槽）
                                                                        │
                                                                     9 × mmad
                                                                        ▼
GM 累加器链（3 桶 × accCnt 链）◄──────────────── FIX（nz2nd，chunk 边界）──────── L0C（3 桶区）
```

## chunk与累加器链

K组内以`chunkSegs`个kL1段为一个chunk在L0C中累加。`chunkSegs`由host给出并按分组钳位（满组用`chunkSegs`，
末组用`lastChunkSegs`），恒不小于1；分组不足一个chunk的段数时，整组就是一个chunk。chunk边界：

```text
chunk c → 链 a = c % accCnt
c < accCnt → SetAtomicNone   （每条链的首个 chunk，纯写）
否则       → SetAtomicAdd    （同一链上顺序累加）
```

每条链只承载1/accCnt的chunk，fp32原子加的舍入次数随之下降；各链由epilogue精确求和。

## 跨核同步

本Block不含跨核同步，相位边界由kernel层的SyncAll屏障保证。AIC内部依赖使用split_weight的Lock/UnLock：

| 流水 | Lock/UnLock | 保护对象 |
|------|-------------|----------|
| MTE2 | `LockMte2(l1Stage)` | GM→L1拷贝与MTE1读取 |
| MTE1 | `LockMte1(l1Stage)` + `LockMte1(L0)` | L1→L0搬运 |
| M | `LockM(L0)` + `LockM(L0C)` | 9个mmad |
| FIX | `LockFix(L0C)` | fixpipe |

mmad和fixpipe均使用`unit_flag` disable。

## Params参数结构

```cpp
struct Params {
    GM_ADDR wksGmAddr{nullptr};
    GM_ADDR biasGmAddr{nullptr};
    uint32_t baseM{0};
    uint32_t baseN{0};
    uint32_t kL1{0};
    uint32_t baseK{0};
    uint32_t stepK{0};
    uint32_t accCnt{1};
    uint64_t teA{0};
    uint64_t teB{0};
    uint64_t compStrideA{0};
    uint64_t compStrideB{0};
    uint64_t offAcc0{0};
    uint64_t offAcc1{0};
    uint64_t offAcc2{0};
};
```

| 字段 | 说明 |
|------|------|
| `wksGmAddr` | workspace GM地址 |
| `biasGmAddr` | 可选fp32 `[N]` bias，`nullptr`表示无bias；由kernel的`Init`从`Params::biasGmAddr`回填 |
| `baseM` / `baseN` | 输出tile的M / N边长 |
| `kL1` | 一个K段的宽度（一次GM→L1搬运），16的倍数 |
| `baseK` | L0一拍的K宽度（L1→L0A/L0B），16的倍数且整除`kL1` |
| `stepK` | 每个K段的L0拍数，等于`kL1 / baseK` |
| `accCnt` | 每个 (桶, 组, tile) 的交错GM累加器链数 |
| `teA` / `teB` | A / B分量tile的元素数，`baseM × kL1` / `kL1 × baseN`（L1槽大小） |
| `compStrideA` / `compStrideB` | 相邻A / B分量之间的间距（bf16元素） |
| `offAcc0` / `offAcc1` / `offAcc2` | 3个尺度桶的区域基址（fp32元素） |

各字段均为host预计算的固定量，由调用方从tiling data填入；每一段的A/B源地址、累加器目的地址和bias位置
不在这里，由scheduler按工作单元解码后随`EmuGemmCoord`传入。
tile几何与workspace跨步的推导见[Scheduler的Params](./block_scheduler_matmul_fp32_emu_bf16.md#params参数结构)
和[Workspace布局](./block_scheduler_matmul_fp32_emu_bf16.md#workspace布局)。

## 核心方法

### 构造函数和析构函数

```cpp
__aicore__ inline BlockMmad();
__aicore__ inline ~BlockMmad();
```

构造时打开`SetMMLayoutTransform(true)`（split_weight锁模式），析构时关闭。

### Init

```cpp
__aicore__ inline void Init(const Params& params);
```

把`Params`中的地址、tile几何和workspace跨步解包到私有成员。

### operator()

```cpp
template <class Scheduler>
__aicore__ inline void operator()(const EmuGemmShape& shape, const Scheduler& scheduler, uint64_t unit);
```

处理一个 (tile `t`, K组`g`) 单元，`unit`是gemm相位的work unit编号，`shape`是scheduler对该unit的
`GetBlockShape<GEMM>`结果（该组的段数和每个chunk的段数）：

1. 向scheduler取该组首段的`GetBlockCoord<GEMM>(unit, 0)`，预取首段到L1；需要加bias时一并搬入bias行。
2. 组内逐段处理（`round`为段在组内的序号）：每段分`stepK`拍，每拍3+3个L1→L0搬运加9个mmad；
   mmad只在chunk的首段首拍初始化L0C；本段发完后预取下一段。
3. chunk边界把3个桶fixpipe到`acc[j][chunk % accCnt][g][t]`，该unit的每段地址来自
   `GetBlockCoord<GEMM>(unit, round)`。

在AIV上调用时直接返回。

## 使用示例

```cpp
using LayoutND = asc::te::nd_ext_layout_ptn;
using MmadT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulFp32EmuBf16Policy, float, LayoutND, float, LayoutND,
                                            float, LayoutND, float, LayoutND>;  // 转置源改用 dn_ext_layout_ptn
using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ProblemShape>;

MmadT::Params blockMmadParams{};
blockMmadParams.wksGmAddr = workspaceGm;
blockMmadParams.baseM = baseM;   // baseN / kL1 / baseK / stepK / accCnt 同样来自 tiling data
blockMmadParams.teA = teA;       // teB / compStrideA / compStrideB / offAcc0..2 同样来自 tiling data

MmadT blockMmad;
blockMmad.Init(blockMmadParams);
SchedulerT scheduler(ProblemShape{m, n, k, 1}, schedulerParams);
const auto shape = scheduler.GetBlockShape<MatmulFp32EmuBf16Phase::GEMM>(unit);   // unit 为 gemm 相位的 work unit 编号
blockMmad(shape, scheduler, unit);
```

## 相关文档

- [Block Scheduler Matmul Emu BF16x9](./block_scheduler_matmul_fp32_emu_bf16.md)
- [Kernel Matmul Emu BF16x9](../kernel/kernel_matmul_fp32_emu_bf16.md)
- [Block Epilogue Emu BF16x9](../../epilogue/block/block_epilogue_fp32_emu_bf16.md)
