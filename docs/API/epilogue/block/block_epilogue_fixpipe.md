# Block Epilogue Fixpipe

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_fixpipe.h)

## 功能说明

Fixpipe模式矩阵乘后处理Block，运行在AIV（Vector）核。与AIC（Cube）核协同：AIC将L0C计算结果通过fixpipe搬运到UB，AIV等待UB数据就绪后，可选执行ReLU激活，再通过`DataCopyPad`将结果搬出到GM。

**继承自**：[Block Epilogue基础框架](./block_epilogue.md)

## 特殊约束

### AIV核专用

仅运行在AIV（Vector）核，与AIC（Cube）核通过块内AIC-AIV同步标志协同工作：

- **AIC核**：执行Mmad计算 → `CopyL0C2UB`（fixpipe搬运L0C→UB）→ 设置"数据就绪"标志
- **AIV核**：等待"数据就绪"标志 → （可选）ReLU → `DataCopyPad`（UB→GM）→ 设置"UB空闲"标志

### 任务类型

配套Kernel使用`KERNEL_TYPE_MIX_AIC_1_2`（AIC:AIV = 1:2）混合核任务类型。

### 数据类型约束

- `sizeof(DataTypeIn) >= sizeof(DataTypeOut)`（`Init`中`static_assert`强制校验）
- 典型组合：`DataTypeIn`与`DataTypeOut`相同（如`half`/`half`、`float`/`float`），或`DataTypeIn`为高精度类型

### ReLU融合支持

由`DispatchPolicy::FUSED_OP_TYPE`控制：

- `OP_TYPE_RELU`（5）：在搬出前对UB数据执行`AscendC::Relu`
- `OP_TYPE_EMPTY`（0）等其他值：不执行融合，直接搬出
- **bfloat16_t输出不支持ReLU**（硬件限制，编译期跳过）

### Ping-Pong双缓冲

当`ubDB > 1`时启用：

- UB分为两个slot，AIC与AIV交替使用不同slot
- 通过`cvPingPong_`计数器轮转slot（`slot = cvPingPong_ & 1`）
- `cvPingPong_`跨tile不重置，实现连续tile间的loc2ub与ub2gm并行
- 同步标志ID也随slot偏移，避免覆盖

## 特殊静态常量

| 常量 | 值 | 说明 |
|------|----|------|
| DATA_BLOCK | 32 | 数据块对齐字节数（32B） |
| OUT_ALIGN | `DATA_BLOCK / sizeof(DataTypeOut)` | 输出元素对齐个数 |
| AIC_SYNC_AIV_MODE_4 | 4 | 块内AIC-AIV同步模式（SYNC_MODE_INTRA） |
| AIV_SYNC_AIC_FLAG | 4 | AIV→AIC"UB空闲"标志基址 |
| AIC_SYNC_AIV_FLAG | 6 | AIC→AIV"数据就绪"标志基址 |
| FLAG_ID_MAX | 16 | 标志ID上限 |
| SPLIT_M_ALIGN | 2 | M切分对齐因子 |

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| DataTypeOut | 输出数据类型（模板参数`DataTypeOut_`，GM输出） |
| DataTypeIn | 输入数据类型（模板参数`DataTypeIn_`，UB输入，来自fixpipe） |
| FusionOp | 融合算子（默认`Gemm::Block::DefaultFusion`，仅拷贝） |
| DispatchPolicy | 调度策略（模板参数，需含`FUSED_OP_TYPE`静态成员） |
| BlockShape | Block形状`asc::te::shape<int64_t, int64_t, int64_t, int64_t>` |
| ProblemShape | 问题规模`asc::te::shape<int64_t, int64_t, int64_t, int64_t>` |

## 特殊数据结构

### Params

```cpp
struct Params {
    GM_ADDR outGmAddr{nullptr};   // 输出矩阵 C 的 GM 地址
    ProblemShape problemShape{};  // 完整问题规模
};
```

说明：仅包含输出GM地址，由Kernel框架在组装`Params`时填入。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline BlockEpilogueFixpipe()
```

功能：构造BlockEpilogueFixpipe对象（空实现）。

### Init函数

```cpp
__aicore__ inline void Init(Params const& params)
// 兼容既有调用方：
__aicore__ inline void Init(Params const& params, const ProblemShape& problemShape)
```

功能：初始化组件，绑定输出GM buffer并记录问题规模。单参数形式从`params.problemShape`读取问题规模；双参数形式保持既有调用方式。

旧双参`Init`接口在CANN 9.2.0版本标记废弃，将在2027年11月10日之后的版本删除，替换为`Init(const Params&)`。

参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| params | Params const& | 包含`outGmAddr`（输出GM地址）和`problemShape` |
| problemShape | const ProblemShape& | 双参数形式传入的问题规模`(m, n, k, batch)` |

执行流程：

1. `outputGlobal_.SetGlobalBuffer(outGmAddr)`绑定输出GM
2. 记录`problemShape_`
3. `static_assert(sizeof(DataTypeIn) >= sizeof(DataTypeOut))`编译期类型校验

### operator函数

```cpp
__aicore__ inline void operator()(BlockShape const& blockShape, int64_t dstOffset = 0, bool splitM = false,
                                  int64_t baseM = 0, int64_t baseN = 0, uint64_t ubDB = 1)
```

功能：执行Fixpipe后处理，将UB中的L0C结果搬出到GM。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| blockShape | BlockShape | 当前Block形状，取M、N维度 |
| dstOffset | int64_t | GM输出起始偏移（按元素计） |
| splitM | bool | true时按`GetSubBlockIdx()`将M切分给不同subBlock |
| baseM | int64_t | 非0时限制当前M |
| baseN | int64_t | 非0时控制N轴切分 |
| ubDB | uint64_t | UB双缓冲级数；`>1`时启用ping-pong |

执行流程：

1. **M维计算**：`curM = min(mL1, baseM)`；`halfBlockShapeM = CeilDiv(curM, GetTaskRation())`；`splitM`时按subBlock取奇偶半块
2. **N维切分**：`curBaseN = min(nL1, baseN)`；`nL1Iter = CeilDiv(nL1, curBaseN)`
3. **双缓冲判定**：`enablePp = (ubDB > 1)`
4. **N轴循环**（`nIdx = 0 .. nL1Iter-1`）：
   - 计算`tileN`（尾块取余量）与`blockShapeNAlign = CeilAlign(tileN, c0Size)`
   - `slot = enablePp ? (cvPingPong_ & 1) : 0`
   - **等待AIC数据就绪**：`Gemm::Sync::WaitForCube<AIC_SYNC_AIV_MODE_4, PIPE_V/MTE3>(AIC_SYNC_AIV_FLAG + slot)`
     - `FUSED_OP_TYPE == OP_TYPE_RELU`时等`PIPE_V`，否则等`PIPE_MTE3`
   - 取UB对应slot：`ubLocalTmp_ = ubLocal[slot * ubHalfElems]`
   - **ReLU融合**（可选）：`FUSED_OP_TYPE == OP_TYPE_RELU`且非`bfloat16_t`时执行`Relu` + `V_MTE3`标志同步
   - **搬出**：`DataCopyPad<DataTypeOut>(outputGlobal_[offset], ubLocalTmp_, copyParams)`
     - `offset = dstOffset + nIdx * curBaseN + halfBlockShapeM * N * (subBlockIdx & 1)`
   - **通知AIC UB空闲**：`Gemm::Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + slot)`
   - `cvPingPong_++`

说明：由Kernel框架（如`GemmUniversal`）在AIV侧传入`baseM`、`baseN`等散参。

## 事件同步

| 事件 | 方向 | 标志ID | 用途 |
|------|------|---------|------|
| AIC→AIV数据就绪 | AIC Set / AIV Wait | `AIC_SYNC_AIV_FLAG + slot`（6+slot） | 通知AIV该slot的UB数据可消费 |
| AIV→AIC UB空闲 | AIV Set / AIC Wait | `AIV_SYNC_AIC_FLAG + slot`（4+slot） | 通知AIC该slot的UB可覆写 |
| V_MTE3（ReLU时） | V → MTE3 | 0x0 | ReLU完成后再搬出 |

说明：`AIC_SYNC_AIV_MODE_4`（= `SYNC_MODE_INTRA`）为块内AIC-AIV同步模式（底层`asc_sync_intra_wait/arrive`）；等待管线下标在ReLU场景为`PIPE_V`（先算后搬），其余为`PIPE_MTE3`（直接搬）。

## 调用示例

### 组件组装

```cpp
using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<
    Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, 0>;   // L0C2OUT=1v2 fixpipe, 无融合
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFixpipe<
    half, half, DispatchPolicy>;             // DataTypeOut, DataTypeIn, DispatchPolicy
using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

### 参数准备

```cpp
using Params = typename MatmulKernel::Params;
Params params = {
    {m, n, k, 1},       // ProblemShape
    {...},              // BlockMmad::Params（aGmAddr/bGmAddr/cGmAddr/tiling 等）
    {cGM},              // BlockEpilogue::Params（outGmAddr）
    {...}               // BlockScheduler::Params
};
```

### 组件执行

```text
MatmulKernel kernel;
kernel(params);   // 框架内部在 AIV 侧调用 epilogue(blockShape, offsetC, splitM, baseM, baseN, ubDB)
```

> 完整示例参见`examples/acl/mat_mul/mat_mul_fixpipe_opti/mat_mul_fixpipe_opti.cpp`。

## 数据流

### 存储层次

```text
AIC: Mmad → L0C ─(CopyL0C2UB/fixpipe)→ UB[slot]
                                        ↓ 块内同步 数据就绪
AIV: WaitFlag ─→ (ReLU, 可选) ─→ DataCopyPad ─→ GM(C)
                                        ↓ 块内同步 UB 空闲
AIC: 复用 UB[slot] 写下一块
```

### 执行流程

```text
AIC 侧（BlockMmad）                        AIV 侧（BlockEpilogueFixpipe）
  Mmad → L0C                                  cvPingPong_ 跨 tile 不重置
    ↓                                          ↓
  WaitFlag(AIV→UB_free, slot)                N 轴循环 (nIdx)
    ↓                                          ├─ WaitFlag(AIC→数据就绪, slot)
  CopyL0C2UB → UB[slot]                        │   (PIPE_V 若 ReLU，否则 PIPE_MTE3)
    ↓                                          ├─ 取 ubLocalTmp_ = ubLocal[slot]
  SetFlag(数据就绪, slot)                      ├─ ReLU（可选）+ V_MTE3 同步
    ↓                                          ├─ DataCopyPad: UB → GM
  (写下一块...)                                └─ SetFlag(UB 空闲, slot)；cvPingPong_++
```

### GM输出布局

```text
offset = dstOffset + nIdx * curBaseN + halfBlockShapeM * N * (GetSubBlockIdx() & 1)
```

说明：N轴按`curBaseN`步进；`splitM`时不同subBlock在M方向偏移`halfBlockShapeM * N`。

## 性能优化建议

### 双缓冲配置

- `ubDB > 1`时启用ping-pong，AIC写UB[slot] 与AIV读UB[slot^1] 并行
- `cvPingPong_`跨tile不重置，使连续tile间交替使用slot 0/1，实现loc2ub与ub2gm流水并行
- `ubDB = 1`时退化为单缓冲，固定slot 0

### M切分

- `splitM = true`时按`GetTaskRation()`将M分配给多个subBlock，提升并行度
- 尾块`curM`为奇数时，subBlock 0取`halfBlockShapeM`，subBlock 1取`halfBlockShapeM - 1`

### N轴切分

- `baseN`控制N轴tile大小，影响`nL1Iter`次数与单次搬出burst长度
- `DataCopyExtParams.burstLen = tileN * sizeof(DataTypeOut)`，`dstGap = (N - tileN) * sizeof(DataTypeOut)`

### ReLU融合位置

- ReLU在UB→GM搬出前执行（`PIPE_V`），搬出在`PIPE_MTE3`
- bfloat16_t输出跳过ReLU（硬件不支持），直接搬出

## 适用场景

- **Fixpipe Kernel**：`GemmUniversal`按`KernelMmadMultiBlockFixpipeOpti` / `KernelMmadMultiBlockBFullLoad`调度策略的特化（Fixpipe模式）
- **L0C→UB→GM输出路径**：非`ON_THE_FLY`直销场景
- **AIC/AIV协同**：`MIX_AIC_1_2`混合核任务
- **可选ReLU**：`FUSED_OP_TYPE = OP_TYPE_RELU`的融合矩阵乘

## 相关文档

- [Block Epilogue基础框架](./block_epilogue.md) — Epilogue公共接口说明
- [BlockMmadMatmulFixpipeOpti](../../gemm/block/block_mmad_matmul_fixpipe_opti.md) — Fixpipe优化的BlockMmad
- [BlockMmadMatmulBL1FullLoad](../../gemm/block/block_mmad_matmul_bl1_full_load.md) — B全载BlockMmad（支持Fixpipe）
- [KernelMatmulFixpipeOpti](../../gemm/kernel/kernel_matmul_fixpipe_opti.md) — Fixpipe优化Kernel（GemmUniversal特化）
