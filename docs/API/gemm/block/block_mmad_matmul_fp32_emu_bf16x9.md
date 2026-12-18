# BlockMmad Matmul Emu BF16x9
> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_fp32_emu_bf16x9.h)

## 功能说明

FP32 仿真 BF16x9 矩阵乘的 AIC 计算 Block。一次 `operator()` 调用处理一个 (输出 tile `t`, K 组 `g`) 单元：
A、B 各 3 个 BF16 分量 tile 从 GM workspace 搬入 L1 双缓冲，每个 K 段（`kL1` 宽）按 `baseK` 节拍装入 L0A/L0B 的 3+3 驻留槽，
执行 9 个 BF16 mmad，累加到 3 个尺度一致的 L0C 桶；每积累 `chunkSegs` 个段（一个 chunk）后把 3 个桶
fixpipe 到 workspace 累加器链。

**特化自**：[block_mmad.md](./block_mmad.md) 公共模板，按 `MatmulEmuBf16` 调度策略特化。

## 调度策略

```cpp
struct MatmulFp32EmuBf16Policy {
    using ScheduleType = KernelMatmulFp32EmuBf16;
};
```

## 数据类型和布局

| 数据 | 类型 | Layout | 说明 |
|------|------|--------|------|
| A | `float` | `nd_ext_layout_ptn` 或 `dn_ext_layout_ptn` | 决定 workspace 中 A tile 的存储序；转置源走 DN，L1 使用 ZN 帧 |
| B | `float` | `nd_ext_layout_ptn` 或 `dn_ext_layout_ptn` | 同上 |
| C | `float` | `nd_ext_layout_ptn` | fp32 输出 tile |
| Bias | `float` | `nd_ext_layout_ptn` | 可选 fp32 `[N]` bias |

`AType` / `BType` 固定为 `float`，其它类型在 prologue 的 `static_assert` 处编译失败。

## L0C 桶与 9 个 mmad

分量 A1/A2、B1/B2 存放在 2^8 域，9 个乘积按 `i + j` 落在 3 个尺度上：

```
acc0（尺度 1）   = A0·B0
acc1（尺度 2^8） = A0·B1 + A1·B0 + A0·B2 + A2·B0
acc2（尺度 2^16）= A1·B1 + A1·B2 + A2·B1 + A2·B2
```

bias 作为 acc0 第一个 mmad 的 C 初值，只在 K 组 0 的首 chunk、首段、首拍加一次。

## 缓冲区布局

| 缓冲 | 布局 | 容量约束 |
|------|------|----------|
| L1 | A 槽（3 分量 × 2 缓冲，基址 0）、B 槽（3 × 2）、bias 行 | `6 × (baseM + baseN) × kL1 × 2B ≤ L1` |
| L0A / L0B | 各 3 个驻留槽，每拍 `baseK` 宽，无双缓冲 | `3 × baseM × baseK × 2B ≤ 64KB`，`3 × baseK × baseN × 2B ≤ 64KB` |
| L0C | 3 个桶区，间隔 87040B（256KB / 3 向下对齐到 512B） | `baseM × baseN × 4B ≤ 87040B` |

`baseM` / `baseN` / `kL1` 为 16 的倍数，`baseK` 为 16 的倍数且整除 `kL1`。L0A/L0B 只约束一拍的宽度，K 段的宽度由 L1 和
split 组件的 UB 决定：split 组件一次处理整个 K 段的 tile，其 UB 约束为 `6 × max(teA, teB) 字节 ≤ UB`
（`teA = baseM × kL1`，`teB = kL1 × baseN`）。典型取值：`baseM`、`baseN`、`kL1` ≤ 128，`baseK` ≤ 64
（`baseM` = `baseN` = 128、`baseK` = 64 时，L1 约束把 `kL1` 限制在 128）。

## 数据流

```
GM workspace（A0..A2 / B0..B2）──MTE2──→ L1（双缓冲）──MTE1（baseK 节拍）──→ L0A/L0B（3+3 槽）
                                                                        │
                                                                     9 × mmad
                                                                        ▼
GM 累加器链（3 桶 × accCnt 链）◄──────────────── FIX（nz2nd，chunk 边界）──────── L0C（3 桶区）
```

## chunk 与累加器链

K 组内以 `chunkSegs` 个 kL1 段为一个 chunk 在 L0C 中累加。`chunkSegs` 由 host 给出并按分组钳位（满组用 `chunkSegs`，
末组用 `lastChunkSegs`），恒不小于 1；分组不足一个 chunk 的段数时，整组就是一个 chunk。chunk 边界：

```
chunk c → 链 a = c % accCnt
c < accCnt → SetAtomicNone   （每条链的首个 chunk，纯写）
否则       → SetAtomicAdd    （同一链上顺序累加）
```

每条链只承载 1/accCnt 的 chunk，fp32 原子加的舍入次数随之下降；各链由 epilogue 精确求和。

## 跨核同步

本 Block 不含跨核同步，相位边界由 kernel 层的 SyncAll 屏障保证。AIC 内部依赖使用 split_weight 的 Lock/UnLock：

| 流水 | Lock/UnLock | 保护对象 |
|------|-------------|----------|
| MTE2 | `LockMte2(l1Stage)` | GM→L1 拷贝与 MTE1 读取 |
| MTE1 | `LockMte1(l1Stage)` + `LockMte1(L0)` | L1→L0 搬运 |
| M | `LockM(L0)` + `LockM(L0C)` | 9 个 mmad |
| FIX | `LockFix(L0C)` | fixpipe |

mmad 和 fixpipe 均使用 `unit_flag` disable。

## Params 参数结构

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
| `wksGmAddr` | workspace GM 地址 |
| `biasGmAddr` | 可选 fp32 `[N]` bias，`nullptr` 表示无 bias；由 kernel 的 `Init` 从 `Params::biasGmAddr` 回填 |
| `baseM` / `baseN` | 输出 tile 的 M / N 边长 |
| `kL1` | 一个 K 段的宽度（一次 GM→L1 搬运），16 的倍数 |
| `baseK` | L0 一拍的 K 宽度（L1→L0A/L0B），16 的倍数且整除 `kL1` |
| `stepK` | 每个 K 段的 L0 拍数，等于 `kL1 / baseK` |
| `accCnt` | 每个 (桶, 组, tile) 的交错 GM 累加器链数 |
| `teA` / `teB` | A / B 分量 tile 的元素数，`baseM × kL1` / `kL1 × baseN`（L1 槽大小） |
| `compStrideA` / `compStrideB` | 相邻 A / B 分量之间的间距（bf16 元素） |
| `offAcc0` / `offAcc1` / `offAcc2` | 3 个尺度桶的区域基址（fp32 元素） |

各字段均为 host 预计算的固定量，由调用方从 tiling data 填入；每一段的 A/B 源地址、累加器目的地址和 bias 位置
不在这里，由 scheduler 按工作单元解码后随 `EmuGemmCoord` 传入。
tile 几何与 workspace 跨步的推导见 [Scheduler 的 Params](./block_scheduler_matmul_fp32_emu_bf16.md#params-参数结构)
和 [Workspace 布局](./block_scheduler_matmul_fp32_emu_bf16.md#workspace-布局)。

## 核心方法

### 构造函数和析构函数

```cpp
__aicore__ inline BlockMmad();
__aicore__ inline ~BlockMmad();
```

构造时打开 `SetMMLayoutTransform(true)`（split_weight 锁模式），析构时关闭。

### Init

```cpp
__aicore__ inline void Init(const Params& params);
```

把 `Params` 中的地址、tile 几何和 workspace 跨步解包到私有成员。

### operator()

```cpp
template <class Scheduler>
__aicore__ inline void operator()(const EmuGemmShape& shape, const Scheduler& scheduler, uint64_t unit);
```

处理一个 (tile `t`, K 组 `g`) 单元，`unit` 是 gemm 相位的 work unit 编号，`shape` 是 scheduler 对该 unit 的
`GetBlockShape<GEMM>` 结果（该组的段数和每个 chunk 的段数）：

1. 向 scheduler 取该组首段的 `GetBlockCoord<GEMM>(unit, 0)`，预取首段到 L1；需要加 bias 时一并搬入 bias 行。
2. 组内逐段处理（`round` 为段在组内的序号）：每段分 `stepK` 拍，每拍 3+3 个 L1→L0 搬运加 9 个 mmad；
   mmad 只在 chunk 的首段首拍初始化 L0C；本段发完后预取下一段。
3. chunk 边界把 3 个桶 fixpipe 到 `acc[j][chunk % accCnt][g][t]`，该 unit 的每段地址来自
   `GetBlockCoord<GEMM>(unit, round)`。

在 AIV 上调用时直接返回。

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
