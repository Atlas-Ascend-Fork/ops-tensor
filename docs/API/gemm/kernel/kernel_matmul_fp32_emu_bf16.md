# Kernel Matmul Emu BF16x9

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_fp32_emu_bf16.h)

## 功能说明

本页介绍`GemmUniversal`的arch35 FP32仿真BF16x9特化（`MatmulFp32EmuBf16Policy`）：在只有BF16 cube的硬件上
用BF16 mmad仿真FP32精度矩阵乘。数据经GM workspace中转，分三个串行相位执行，相位之间是SyncAll全核屏障：

1. **AIV split**：`BlockPrologueMatmulFp32EmuBf16`把每个FP32操作数拆成3个BF16分量，写入workspace。
2. **AIC gemm**：`BlockMmad`从workspace读取分量，执行9个BF16 mmad，结果按尺度累加到3个L0C桶后
   fixpipe回workspace累加器链。
3. **AIV merge**：`BlockEpilogueFp32EmuBf16`精确求和各条链并合并三个尺度桶，写出FP32 C。

```text
AIV lane：[split] → SyncAll #1 → SyncAll #2 → [merge]
AIC core：SyncAll #1 → [gemm → SetAtomicNone] → SyncAll #2 → 结束
```

**继承自**：[Kernel基础框架](./kernel.md)

**配套组件**：split组件`BlockPrologueMatmulFp32EmuBf16`（同在本头文件中）、
[BlockMmad Matmul Emu BF16x9](../block/block_mmad_matmul_fp32_emu_bf16x9.md)、
[Block Scheduler Matmul Emu BF16x9](../block/block_scheduler_matmul_fp32_emu_bf16.md)和
[Block Epilogue Emu BF16x9](../../epilogue/block/block_epilogue_fp32_emu_bf16.md)

## 算法

### 拆分（无损归一化拆分）

对每个FP32元素`x`：

```text
a0 = bf16(x)；r0 = x − fp32(a0)
s1 = r0 × 2^8；a1 = bf16(s1)；r1 = s1 − fp32(a1)；a2 = bf16(r1)
```

残差先放大到2^8域再舍入，a1/a2在输入接近BF16次正规边界时仍保持完整尾数。于是
`x ≈ a0 + a1 × 2^-8 + a2 × 2^-16`，9个乘积按`i + j`落在3个尺度上：

```text
acc0 = A0·B0
acc1 = A0·B1 + A1·B0 + A0·B2 + A2·B0
acc2 = A1·B1 + A1·B2 + A2·B1 + A2·B2
```

### 合并

```text
C = acc0 + acc1 × 2^-8 + acc2 × 2^-16
```

各桶的`accCnt × gCnt`条链用TwoSum精确求和；2^-8是2的幂，回缩不引入舍入。

### 确定性

每个输出元素只有gemm阶段按chunk顺序、merge阶段按固定链序两处写入/求和，同一输入、同一tiling下结果确定。

## 特殊约束

### 架构支持

组件本身没有架构宏守卫，目前在Ascend950上验证；算子仓只在DAV_3510注册该模板。

### 调度策略

`BlockMmad::DispatchPolicy::ScheduleType`必须为`KernelMatmulFp32EmuBf16`，对应`MatmulFp32EmuBf16Policy`。
`BlockEpilogue`使用`BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>`，由kernel在AIV上初始化并驱动merge相位。

### 数据类型和布局

| 数据 | 类型 | Layout | 说明 |
|------|------|--------|------|
| A | `float` | `nd_ext_layout_ptn`或`dn_ext_layout_ptn` | 源存储序为`(M, K)`或`(K, M)` |
| B | `float` | `nd_ext_layout_ptn`或`dn_ext_layout_ptn` | 源存储序为`(K, N)`或`(N, K)` |
| C | `float` | `nd_ext_layout_ptn` | 行主序`(M, N)` |
| Bias | `float` | `nd_ext_layout_ptn` | 可选`[N]` |

A、B必须都是FP32，否则prologue的`static_assert`编译失败。

### 输入约束

- `M`、`N`、`K`为任意正数，不要求对齐；尾部tile由prologue补零。
- 输入必须是连续存储，device侧按`gmStride = K / N`计算偏移。
- tile几何由host tiling保证满足[BlockMmad片上预算](../block/block_mmad_matmul_fp32_emu_bf16x9.md#缓冲区布局)。

### 核函数要求

- kernel类型为`KERNEL_TYPE_MIX_AIC_1_2`，blockDim等于AIC核数，每个AIC核对应2个AIV lane。
- 相位同步使用`SyncAll`，核函数需按仓内约定注册`PTO_SYNCALL_MIX_AIC_KERNEL_META`。
- workspace大小见[Scheduler的布局公式](../block/block_scheduler_matmul_fp32_emu_bf16.md#workspace布局)，由host计算。

## 模板参数

```cpp
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class GemmUniversal;
```

| 参数 | 要求 |
|------|------|
| `ProblemShape` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>`，维序`(M, N, K, Batch)`，只使用前三维 |
| `BlockMmad` | `MatmulFp32EmuBf16Policy`特化的`BlockMmad` |
| `BlockEpilogue` | `BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>` |
| `BlockScheduler` | `BlockSchedulerMatmulFp32EmuBf16<ProblemShape>` |

## 特殊数据结构

### `BlockPrologue::Params`

`BlockPrologue`即split相位的组件`BlockPrologueMatmulFp32EmuBf16<BlockMmad, BlockScheduler>`，其`Params`为：

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};
    GM_ADDR bGmAddr{nullptr};
    GM_ADDR wksGmAddr{nullptr};
};
```

| 字段 | 说明 |
|------|------|
| `aGmAddr` / `bGmAddr` | FP32 A / B的GM地址 |
| `wksGmAddr` | workspace GM地址（分量区基址） |

### `Params`

```cpp
struct Params {
    ProblemShape problemShape;
    GM_ADDR biasGmAddr{nullptr};
    typename BlockScheduler::Params schedulerParams{};
    typename BlockPrologue::Params prologueParams{};
    typename BlockMmad::Params blockMmadParams{};
    typename BlockEpilogue::Params epilogueParams{};
};
```

| 字段 | 说明 |
|------|------|
| `problemShape` | 问题规模`(M, N, K, Batch)`，只使用前三维 |
| `biasGmAddr` | 可选fp32 `[N]` bias的GM地址，`nullptr`表示无bias |
| `schedulerParams` | scheduler的固定量，用于解码三个相位的work unit |
| `prologueParams` / `blockMmadParams` / `epilogueParams` | split / gemm / merge三个组件各自的`Params` |

所有固定量（tile几何、tile数与尾块、K分组、chunk调度、workspace跨步和区域基址）都由host预计算，
三个组件的`Params`由调用方从tiling data填入。kernel的`Init`只做转发：AIC上把`blockMmadParams`
（补上`biasGmAddr`）交给`BlockMmad`，AIV上把`prologueParams`和`epilogueParams`交给split和merge组件。

## 特殊成员方法

### 构造函数和析构函数

```cpp
__aicore__ inline GemmUniversal();
__aicore__ inline ~GemmUniversal();
```

### `operator()`函数

```cpp
__aicore__ inline void operator()(const Params& params);
```

构造scheduler，在AIC上初始化`BlockMmad`，在AIV上初始化split和merge组件，然后按核类型执行三个相位。

## 执行流程

每个相位的work unit由各核轮询领取：AIC以`blockDim`为步长，AIV lane以`2 × blockDim`为步长，unit之间相互独立。

1. AIV各lane领取split unit（`GetBlockShape<SPLIT>` / `GetBlockCoord<SPLIT>`解码），把A/B tile拆成3个BF16分量写入workspace。
2. AIV到达SyncAll #1；AIC在SyncAll #1等待。`SyncAll`自带全流水排空，相位内没有额外的排空操作。
3. AIC各核领取 (tile, K组) unit，逐段调用`BlockMmad`：执行9个mmad，并在chunk边界fixpipe到累加器链。
4. AIC调用`SetAtomicNone`恢复atomic模式后到达SyncAll #2；AIV在SyncAll #2等待。
5. AIV各lane领取 (tile, strip) unit（`GetBlockShape<MERGE>` / `GetBlockCoord<MERGE>`解码），精确合并后写出FP32 C。

## 调用示例

与`examples/acl/mat_mul/matmul_emu_bf16x9`一致，所有固定量由host tiling预计算：

```cpp
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using LayoutND = asc::te::nd_ext_layout_ptn;
using MmadT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulFp32EmuBf16Policy, float, LayoutND, float, LayoutND,
                                            float, LayoutND, float, LayoutND>;  // 转置源改用 dn_ext_layout_ptn
using EpilogueT = Blaze::Epilogue::Block::BlockEpilogueFp32EmuBf16<Blaze::Gemm::MatmulFp32EmuBf16Policy>;
using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ProblemShape>;
using KernelT = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, MmadT, EpilogueT, SchedulerT>;

KernelT::Params params{};
params.problemShape = ProblemShape{m, n, k, 1};
params.biasGmAddr = useBias ? biasGm : nullptr;
params.prologueParams = {aGm, bGm, wksGm};
params.blockMmadParams = {wksGm, nullptr, baseM, baseN, kL1, baseK, stepK, accCnt,
                          teA, teB, compStrideA, compStrideB, offAcc0, offAcc1, offAcc2};
params.epilogueParams = {wksGm, cGm, baseN, stripRows, gCnt, accCnt, chunkCount, lastChunkCount,
                         gSpan, chainSpan, offAcc0, offAcc1, offAcc2};
params.schedulerParams.baseM = baseM;   // 其余字段同样来自 tiling data，见 Scheduler 的 Params
params.schedulerParams.transA = transX != 0;
params.schedulerParams.transB = transW != 0;
KernelT kernel;
kernel(params);
```

## 样例与单元测试

- 样例：`examples/acl/mat_mul/matmul_emu_bf16x9/`，由`run.sh`的CSV用例驱动
  （`bash examples/acl/common/run.sh --ops=mat_mul --target=matmul_emu_bf16x9`），也支持命令行手动运行，
  见[样例说明](../../../../examples/acl/mat_mul/matmul_emu_bf16x9/README.md)。
- 单元测试：`tests/ut/op_kernel/matmul_emu_bf16x9/`，8个CPU仿真用例。

## 适用场景

- Ascend950上需要FP32精度的矩阵乘，输入A、B、输出C均为FP32。
- 不要求M/N/K对齐，支持转置源和可选fp32 bias。

## 相关文档

- [BlockMmad Matmul Emu BF16x9](../block/block_mmad_matmul_fp32_emu_bf16x9.md)
- [Block Scheduler Matmul Emu BF16x9](../block/block_scheduler_matmul_fp32_emu_bf16.md)
- [Block Epilogue Emu BF16x9](../../epilogue/block/block_epilogue_fp32_emu_bf16.md)
- [KernelMatmulMixWeightPrologue](./kernel_matmul_mix_weight_prologue.md) — 另一种带AIV前处理的Mix Kernel
