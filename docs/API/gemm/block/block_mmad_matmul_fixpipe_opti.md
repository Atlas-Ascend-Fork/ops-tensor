# BlockMmad Matmul Fixpipe Opti

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h)

## 功能说明

Fixpipe优化的非全载矩阵乘Block，A和B均通过L1流水缓冲搬入，输出固定使用Fixpipe（L0C→UB）。与[BlockMmadMatmulBL1FullLoad](./block_mmad_matmul_bl1_full_load.md)的区别是B不做全载，A/B各自有独立的L1流水缓冲。

使用`BufferManager`统一管理L1、L0、BT缓冲和事件同步。基于Tensor API实现L0/L1数据搬运和Mmad计算。

**特化自**：[block_mmad.md](./block_mmad.md)公共模板，按`MatmulMultiBlockFixpipeOpti`调度策略特化。

## 调度策略

```cpp
template <uint64_t L0C2OUT_MODEL, uint64_t FUSED_OP_TYPE>
using DispatchPolicy = MatmulMultiBlockFixpipeOpti<L0C2OUT_MODEL, FUSED_OP_TYPE,
                                                    KernelMmadMultiBlockFixpipeOpti>;
```

### FULL_LOAD_MODE

固定为`NONE_FULL_LOAD_MODE`（值0），A和B均不做全载。

### L0C2OUT_MODEL

| 值 | 含义 |
|----|------|
| `ND_FIXPIPE_1_1` (1) | Fixpipe1v1 fp16场景 |
| `ND_FIXPIPE_1_2` (2) | Fixpipe1v2 fp32场景 |

> [!CAUTION]注意
> 此Block不支持`ON_THE_FLY`直销模式，输出始终为L0C→UB→GM。ON_THE_FLY场景应使用`BlockMmadMatmulBasic`或`BlockMmadMatmulBL1FullLoad`。

## 特殊架构

### L1缓冲区布局

```text
L1 总空间 (QUADRUPLE_BUFFER_COUNT 等分)
├── slot[0]  ├─ A L1[i]  ├─ B L1[i]  └─ Bias L1[i]
├── slot[1]  ├─ A L1[i]  ├─ B L1[i]  └─ Bias L1[i]
├── slot[...] ...
└── slot[l1Stages-1]
```

每个slot内A/B/Bias按需分配。A和B各有l1Stages个缓冲级用于流水。

### 对比BL1 Full Load

| 特性 | BlockMmadFixpipeOpti | BlockMmadBL1FullLoad |
|------|---------------------|---------------------|
| B矩阵 | 每K迭代重新搬入L1 | 一次搬入，常驻L1 |
| B L1缓冲 | l1Stages级 | 1级 |
| A L1缓冲 | l1Stages级 | l1Stages级 |
| 输出模式 | 仅Fixpipe | ON_THE_FLY + Fixpipe |
| 适用场景 | 小K场景 | 大K/N场景 |

### 数据流

```text
GM(A) ──(每K批)──→ L1(A) ──→ L0A ──┐               AIC │ AIV
GM(B) ──(每K批)──→ L1(B) ──→ L0B ──→  Mmad  ──→ L0C ──→ UB ═══→ GM(C)
                                          ↑                     ↑
                                     AIC-AIV Sync         BlockEpilogueFixpipe
```

- AIC侧：Mmad计算 → `WaitFlag(AIV→UB_free)` → `CopyL0C2UB` → `SetFlag(UB_data_ready)`
- AIV侧（epilogue）：`WaitFlag(UB_data_ready)` → `DataCopyPad(UB→GM)` → `SetFlag(UB_free)`

## Params参数结构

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

通用参数见[BlockMmadMatmulBL1FullLoad Params](./block_mmad_matmul_bl1_full_load.md#params参数结构)。

### UB行距约束

`ubPitchGran`指定UB行距的对齐粒度，单位为UB元素。对每个N块，Fixpipe写入和后处理读取必须使用相同的物理行距`CeilAlign(tileN, granularity)`，其中`tileN`是当前块的有效列数。尾块需要按实际列数重新计算行距。本特化不使用`rowStride`计算UB行距。

- ADD和MUL自行推导粒度。若UB元素为FP32，取AType的C0，否则取UB元素类型的C0。这两条路径不读取调用方传入的粒度。
- 其他路径优先使用非零的`ubPitchGran`。传入默认值`0`时，Fixpipe按UB元素类型的C0对齐。仅当后处理按该规则读取时，调用方才可沿用默认值。

搭配[BlockEpilogueGeluFixpipe](../../epilogue/block/block_epilogue_gelu_fixpipe.md)时，单AIV和双AIV均须设置`mmParams.ubPitchGran = BlockEpilogue::ROW_PITCH_GRANULARITY`。例如向量长度为256字节时，FP32每行按64个元素对齐，220列的尾块行距为256个元素。若漏传该参数，Fixpipe按FP32的C0对齐后行距仅为224个元素，后处理从第二行开始就会读错数据。

## 核心方法

### Init

```cpp
__aicore__ inline void Init(const Params& params)
```

初始化tile尺寸、L1缓冲区布局（A/B各l1Stages级 + BT缓冲）。使用`QUADRUPLE_BUFFER_COUNT`均分L1总空间。

### operator()

```cpp
template <typename TensorA, typename TensorB, typename TensorBias, typename TensorC>
__aicore__ inline void operator()(TensorA& gmA, TensorB& gmB, TensorBias& gmBias,
                                  TensorC& tensorC, TupleShape& tileShape)
```

执行一轮tile计算：

1. 按N方向迭代（baseN为单位）
2. 按K方向迭代，每轮同时搬入A和B tile到L1
3. 分割K→L0，执行L1→L0搬运 + Mmad计算
4. 每轮N迭代结束时：`Sync::WaitForVector`（等AIV空闲）→ `CopyOutFromL0C2UB` → `Sync::NotifyVector`（通知AIV就绪）

tensorC应为UB tensor，AIC写入后由AIV epilogue搬出。

当`KernelGroupedMmadNoQuant`使用`OP_TYPE_SWIGLU`时，每个调度块的左右分支必须在一次N迭代内交付。`schedulerParams.baseN`必须为正，`nL0`和`nL1`均须为其两倍。该约束由[Grouped Matmul Kernel](../kernel/kernel_grouped_matmul.md#非量化swiglu的n方向配对分块)在首次同步前检查。

## 跨核同步标志

与[BlockMmadMatmulBL1FullLoad](./block_mmad_matmul_bl1_full_load.md)使用相同的同步协议：

| 常量 | 值 | 方向 | 含义 |
|------|-----|------|------|
| `FIXPIPE_AIV_ACK_FLAG_BASE` | 4 | AIV→AIC | UB槽位空闲 |
| `FIXPIPE_AIC_READY_FLAG_BASE` | 6 | AIC→AIV | UB数据就绪 |
| `MIX_FLAG_ID_MAX` | 16 | splitM偏移 | 仅在双AIV拆M时使用第二组标志 |

分组GELU使用单个UB槽，每个AIV一次处理当前N块分配给它的全部有效行。单AIV时，FP32输入区按偶数行预留，FP16/BF16输出区紧随其后。256 × 256满块共占384KiB，其中输入占256KiB，输出占128KiB。双AIV沿M维平分满块，每个AIV占用192KiB。

每个N块只发布一次READY。AIV等待READY，完成GELU和数据搬出后返回ACK。即使双AIV中的一个分片没有有效行，也要完成READY等待、V到MTE3的同步和ACK回传。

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

- [BlockMmadMatmulBasic](./block_mmad_matmul_basic.md) — ON_THE_FLY直销的BlockMmad
- [BlockMmadMatmulBL1FullLoad](./block_mmad_matmul_bl1_full_load.md) — B全载BlockMmad，同时支持ON_THE_FLY和Fixpipe
- [BlockEpilogueFixpipe](../../epilogue/block/block_epilogue_fixpipe.md) — Fixpipe后处理
