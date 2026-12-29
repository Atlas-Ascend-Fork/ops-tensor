# Block层开发指导

> Block层编排Tile原语，完成单个Tile的完整计算流水线：GM→L1→L0→MMAD→输出。

## 两类组件

| 组件 | 职责 |
|------|------|
| **BlockMmad** | 计算引擎：数据搬运 + MMAD计算 |
| **BlockScheduler** | 调度器：将ProblemShape切分为Tile网格 |

两者通过**DispatchPolicy**绑定。DispatchPolicy内部定义`ScheduleType`标签，供Kernel层SFINAE分发。

## BlockMmad

### 模板特化

主模板故意`static_assert`阻止误用，每个实现文件提供偏特化：

```cpp
// 主模板（block_mmad_decl.h）
template <class DispatchPolicy_, class AType_, class LayoutA_, ...>
class BlockMmad {
    static_assert(always_false_v<DispatchPolicy_>, "Not implemented");
};

// 偏特化（block_mmad_matmul_basic.h）
template <uint64_t FullLoadMode_, uint64_t FusedOpType_, ...>
class BlockMmad<MatmulMultiBlockBasic<FullLoadMode_, FusedOpType_, ...>,
                AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_, BiasType_, LayoutBias_> {
    // ...
};
```

### 文件组织与Include约定

主模板`BlockMmad`的声明独立放在`block_mmad_decl.h`中（gemm与attention各一份）；
`block_mmad.h`是聚合头，包含`block_mmad_decl.h`和**全部** `block_mmad_xx.h`特化片段。
Include约定（与Kernel层`kernel_universal.h`约定一致）：

- **特化片段**（`block_mmad_xx.h`）：自身include `block_mmad_decl.h`获得主模板声明，保持自包含；
  **不得** include `block_mmad.h`（避免循环包含）。使用方推荐只include `block_mmad.h`，
  直接include单个片段亦可编译。新增BlockMmad时，将新文件追加到聚合列表中。

BlockScheduler / BlockEpilogue各自定义独立类，没有公共主模板，因此不参与上述
decl/聚合头模式，使用方按需直接include对应头文件。

### 必须暴露的接口

```cpp
using AType = AType_;  using BType = BType_;  using CType = CType_;  // 类型别名
using DispatchPolicy = MatmulMultiBlockBasic<...>;                    // 分发键

struct Params { GM_ADDR aGmAddr, bGmAddr, cGmAddr, biasGmAddr; uint64_t mL1, nL1, kL1; ... };

void Init(const Params& params);
void operator()(TensorA& gmA, TensorB& gmB, TensorBias& gmBias, TensorC& gmC, TupleShape& blockShape);
```

### 内部流水线（K-L1/K-L0双层循环）

```text
Init(): 计算 buffer 偏移、L1 slot 布局

operator()():
  curM/curN/curK = Get<MNK_M/N/K>(blockShape)
  for kL1Iter:                          // K 轴 L1 分块
    CopyGM2L1: A/B GM→L1
    for kL0Iter:                        // K 轴 L0 分块
      CopyL12L0A/B: A/B L1→L0
      CopyL12BT: Bias L1→BIAS（仅首次）
      Mmad: L0C += AL0 × BL0
  CopyL0C2GM/UB: 输出
```

### 关键细节

**MMAD累加控制**：

```cpp
uint8_t unitFlag = lastKIter ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION;
bool initCmatrix = firstKIter && !isBias_;
```

**L1 Layout**（TRANS决定NZ/ZN）：

```cpp
using MakeLayoutAL1 = conditional_t<TRANS_A,
    FrameLayoutFormat<ZNLayoutPtn, LayoutTraitDefault<AType>>,
    FrameLayoutFormat<NZLayoutPtn, LayoutTraitDefault<AType>>>;
```

**Buffer管理**（推荐BufferManager，旧代码用裸数组 + SetFlag/WaitFlag）：

```cpp
BufferManager<4, 4, 2> bufMgr;  // 4 A-L1, 4 B-L1, 2 L0
```

**Ping-Pong**：`l1BufId = loopCnt & (stages - 1)`，`l0Offset = HALF_L0_SIZE * (pingPong & 1)`

**变体分支**（`if constexpr`）：

- `NON_CONTIGUOUS_TYPE == SLICE` → 用`CopySliceGM2L1`
- `FUSED_OP_TYPE == OP_TYPE_RELU` → 用`CopyL0C2GMTraitRelu`
- `IS_INT8_OUT` → 加载scale，量化Fixpipe

## BlockScheduler

### 标准接口

```cpp
BlockScheduler(const ProblemShape& shape, const Params& params);
int64_t GetBlockNums() const;
TupleShape GetBlockShape(int64_t blockIdx) const;   // (blkM, blkN, k, batch)
TupleCoord GetBlockCoord(int64_t blockIdx) const;   // (mOff, nOff, kOff, batchIdx)
```

### 调度策略速查

| 调度器 | 特点 |
|--------|------|
| `MatmulBasic` | 简单网格 + Z-scan，支持tail二次切分 |
| `MatmulStreamK` | DP+SK混合：DP全K→C，SK切K→workspace |
| `SwatWithTailSplit` | 紧凑tail，过滤无效切分 |
| `IterBatchBroadcast` | A/B独立广播，4D batch |
| `GroupedMatmul` | offset/length/sparse三种group list |

## 与上下层的交互

```text
Kernel: 创建 Scheduler + BlockMmad → 遍历 tile → Slice GM → 调用 mmad()
Block:  编排 Tile 原语 → CopyGM2L1 → CopyL12L0 → Mmad → CopyL0C2GM
```

## 检查清单

- [ ] DispatchPolicy定义`ScheduleType`
- [ ] 暴露类型别名 + `Params` + `Init` + `operator()`
- [ ] K-L1/K-L0双层循环，unitFlag/initCmatrix正确
- [ ] Bias仅首次K迭代加载
- [ ] `if ASCEND_IS_AIV { return; }`守卫MTE操作
- [ ] `if constexpr (CURRENT_ARCH_VERSION == ...)`守卫架构代码
