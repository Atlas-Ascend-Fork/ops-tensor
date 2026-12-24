# BlockMmad Matmul Fixpipe Opti
> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h)

## 功能说明
Fixpipe 优化的非全载矩阵乘 Block，A 和 B 均通过 L1 流水缓冲搬入，输出固定使用 Fixpipe（L0C→UB）。与 [BlockMmadMatmulBL1FullLoad](./block_mmad_matmul_bl1_full_load.md) 的区别是 B 不做全载，A/B 各自有独立的 L1 流水缓冲。

使用 `BufferManager` 统一管理 L1、L0、BT 缓冲和事件同步。基于 Tensor API 实现 L0/L1 数据搬运和 Mmad 计算。

**特化自**：[block_mmad.md](./block_mmad.md) 公共模板，按 `MatmulMultiBlockFixpipeOpti` 调度策略特化。

## 调度策略

```cpp
template <uint64_t L0C2OUT_MODEL, uint64_t FUSED_OP_TYPE>
using DispatchPolicy = MatmulMultiBlockFixpipeOpti<L0C2OUT_MODEL, FUSED_OP_TYPE,
                                                    KernelMmadMultiBlockFixpipeOpti>;
```

### FULL_LOAD_MODE
固定为 `NONE_FULL_LOAD_MODE`（值 0），A 和 B 均不做全载。

### L0C2OUT_MODEL
| 值 | 含义 |
|----|------|
| `ND_FIXPIPE_1_1` (1) | Fixpipe1v1 fp16 场景 |
| `ND_FIXPIPE_1_2` (2) | Fixpipe1v2 fp32 场景 |

> 注意：此 Block 不支持 `ON_THE_FLY` 直销模式，输出始终为 L0C→UB→GM。ON_THE_FLY 场景应使用 `BlockMmadMatmulBasic` 或 `BlockMmadMatmulBL1FullLoad`。

## 特殊架构

### L1 缓冲区布局

```
L1 总空间 (QUADRUPLE_BUFFER_COUNT 等分)
├── slot[0]  ├─ A L1[i]  ├─ B L1[i]  └─ Bias L1[i]
├── slot[1]  ├─ A L1[i]  ├─ B L1[i]  └─ Bias L1[i]
├── slot[...] ...
└── slot[l1Stages-1]
```

每个 slot 内 A/B/Bias 按需分配。A 和 B 各有 l1Stages 个缓冲级用于流水。

### 对比 BL1 Full Load

| 特性 | BlockMmadFixpipeOpti | BlockMmadBL1FullLoad |
|------|---------------------|---------------------|
| B 矩阵 | 每 K 迭代重新搬入 L1 | 一次搬入，常驻 L1 |
| B L1 缓冲 | l1Stages 级 | 1 级 |
| A L1 缓冲 | l1Stages 级 | l1Stages 级 |
| 输出模式 | 仅 Fixpipe | ON_THE_FLY + Fixpipe |
| 适用场景 | 小 K 场景 | 大 K/N 场景 |

### 数据流

```
GM(A) ──(每K批)──→ L1(A) ──→ L0A ──┐               AIC │ AIV
GM(B) ──(每K批)──→ L1(B) ──→ L0B ──→  Mmad  ──→ L0C ──→ UB ═══→ GM(C)
                                          ↑                     ↑
                                     AIC-AIV Sync         BlockEpilogueFixpipe
```

- AIC 侧：Mmad 计算 → `WaitFlag(AIV→UB_free)` → `CopyL0C2UB` → `SetFlag(UB_data_ready)`
- AIV 侧（epilogue）：`WaitFlag(UB_data_ready)` → `DataCopyPad(UB→GM)` → `SetFlag(UB_free)`

## Params 参数结构

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};
    GM_ADDR bGmAddr{nullptr};
    GM_ADDR cGmAddr{nullptr};
    GM_ADDR biasGmAddr{nullptr};
    GM_ADDR groupListGmAddr{nullptr};
    GM_ADDR workspaceGmAddr{nullptr};
    uint64_t oriK{0};
    uint64_t mL1{0};
    uint64_t nL1{0};
    uint64_t kL1{0};
    uint32_t mL0{0};
    uint32_t nL0{0};
    uint32_t kL0{0};
    uint32_t l1Stages{1};
    uint16_t l0cStages{1};
    uint64_t splitM{0};
    uint8_t ubDB{1};
    uint64_t rowStride{0};
    uint32_t ubPitchGran{0};
};
```

通用参数见 [BlockMmadMatmulBL1FullLoad Params](./block_mmad_matmul_bl1_full_load.md#params-参数结构)。

### UB 行距约束

`ubPitchGran` 指定 UB 行距的对齐粒度，单位为 UB 元素。对每个 N 块，Fixpipe 写入和后处理读取必须使用相同的物理行距 `CeilAlign(tileN, granularity)`，其中 `tileN` 是当前块的有效列数。尾块需要按实际列数重新计算行距。本特化不使用 `rowStride` 计算 UB 行距。

- ADD 和 MUL 自行推导粒度。若 UB 元素为 FP32，取 AType 的 C0，否则取 UB 元素类型的 C0。这两条路径不读取调用方传入的粒度。
- 其他路径优先使用非零的 `ubPitchGran`。传入默认值 `0` 时，Fixpipe 按 UB 元素类型的 C0 对齐。仅当后处理按该规则读取时，调用方才可沿用默认值。

搭配 [BlockEpilogueGeluFixpipe](../../epilogue/block/block_epilogue_gelu_fixpipe.md) 时，单 AIV 和双 AIV 均须设置 `mmParams.ubPitchGran = BlockEpilogue::ROW_PITCH_GRANULARITY`。例如向量长度为 256 字节时，FP32 每行按 64 个元素对齐，220 列的尾块行距为 256 个元素。若漏传该参数，Fixpipe 按 FP32 的 C0 对齐后行距仅为 224 个元素，后处理从第二行开始就会读错数据。

## 核心方法

### Init
```cpp
__aicore__ inline void Init(const Params& params)
```
初始化 tile 尺寸、L1 缓冲区布局（A/B 各 l1Stages 级 + BT 缓冲）。使用 `QUADRUPLE_BUFFER_COUNT` 均分 L1 总空间。

### operator()
```cpp
template <typename TensorA, typename TensorB, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(TensorA& gmA, TensorB& gmB, TensorBias& gmBias,
                                  TensorC& tensorC, TupleShape& tileShape)
```
执行一轮 tile 计算：
1. 按 N 方向迭代（baseN 为单位）
2. 按 K 方向迭代，每轮同时搬入 A 和 B tile 到 L1
3. 分割 K→L0，执行 L1→L0 搬运 + Mmad 计算
4. 每轮 N 迭代结束时：`Sync::WaitForVector`（等 AIV 空闲）→ `CopyOutFromL0C2UB` → `Sync::NotifyVector`（通知 AIV 就绪）

tensorC 应为 UB tensor，AIC 写入后由 AIV epilogue 搬出。

当 `KernelGroupedMmadNoQuant` 使用 `OP_TYPE_SWIGLU` 时，每个调度块的左右分支必须在一次 N 迭代内交付。`schedulerParams.baseN` 必须为正，`nL0` 和 `nL1` 均须为其两倍。该约束由 [Grouped Matmul Kernel](../kernel/kernel_grouped_matmul.md#非量化-swiglu-的-n-方向配对分块) 在首次同步前检查。

## 跨核同步标志

与 [BlockMmadMatmulBL1FullLoad](./block_mmad_matmul_bl1_full_load.md) 使用相同的同步协议：

| 常量 | 值 | 方向 | 含义 |
|------|-----|------|------|
| `FIXPIPE_AIV_ACK_FLAG_BASE` | 4 | AIV→AIC | UB 槽位空闲 |
| `FIXPIPE_AIC_READY_FLAG_BASE` | 6 | AIC→AIV | UB 数据就绪 |
| `MIX_FLAG_ID_MAX` | 16 | splitM 偏移 | 仅在双 AIV 拆 M 时使用第二组标志 |

分组 GELU 使用单个 UB 槽，每个 AIV 一次处理当前 N 块分配给它的全部有效行。单 AIV 时，FP32 输入区按偶数行预留，FP16/BF16 输出区紧随其后。256 × 256 满块共占 384 KiB，其中输入占 256 KiB，输出占 128 KiB。双 AIV 沿 M 维平分满块，每个 AIV 占用 192 KiB。

每个 N 块只发布一次 READY。AIV 等待 READY，完成 GELU 和数据搬出后返回 ACK。即使双 AIV 中的一个分片没有有效行，也要完成 READY 等待、V 到 MTE3 的同步和 ACK 回传。

## 使用示例

```cpp
// Fixpipe1v1 fp16 场景
using DispatchPolicy = MatmulMultiBlockFixpipeOpti<ND_FIXPIPE_1_1, 0>;
using BlockMmadType = BlockMmad<DispatchPolicy, half, asc::te::nd_ext_layout_ptn, half, asc::te::nd_ext_layout_ptn,
                                 half, asc::te::nd_ext_layout_ptn, half, asc::te::nd_ext_layout_ptn>;
BlockMmadType blockMmad;
blockMmad.Init({.aGmAddr = aGM, .bGmAddr = bGM, .cGmAddr = cGM,
                .oriK = k, .mL1 = 128, .nL1 = 256, .kL1 = 512,
                .mL0 = 16, .nL0 = 16, .kL0 = 16, .l1Stages = 2,
                .splitM = 0, .ubDB = 1});
// AIC 侧：blockMmad(gmBlockA, gmBlockB, gmBlockBias, ubLocal, validBlockShape);
// AIV 侧：epilogueOp(validBlockShape, offsetC, splitM, baseM, baseN, ubDB);
```

## 相关文档

- [BlockMmadMatmulBasic](./block_mmad_matmul_basic.md) — ON_THE_FLY 直销的 BlockMmad
- [BlockMmadMatmulBL1FullLoad](./block_mmad_matmul_bl1_full_load.md) — B 全载 BlockMmad，同时支持 ON_THE_FLY 和 Fixpipe
- [BlockEpilogueFixpipe](../../epilogue/block/block_epilogue_fixpipe.md) — Fixpipe 后处理
