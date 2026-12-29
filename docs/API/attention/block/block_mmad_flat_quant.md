# Block Mmad Flat Quant

> [代码位置](../../../../include/blaze/attention/block/block_mmad_flat_quant.h)

## 功能说明

FlatQuant双矩阵乘Block，在AIC侧完成两阶段矩阵乘计算：

- **Phase 1**：`A × P2 → L0C → Fixpipe → L1`（中间结果暂存L1）
- **Phase 2**：`P1 × (中间结果) → L0C → Fixpipe → UB`（最终结果写入UB，供AIV消费）

使用`BufferManager`管理L1/L0/L0C缓冲，支持L0 PingPong和L0C PingPong双缓冲。P1/P2矩阵在首轮加载到L1后复用，避免重复搬运。

**继承自**：[BlockMmad基础框架](./block_mmad.md)（显式特化实现，匹配`BlockFlatQuant`）

## 特殊约束

### 双矩阵乘两阶段计算

FlatQuant BlockMmad执行两阶段矩阵乘，中间结果通过L1暂存：

1. **Phase 1**：A（GM→L1）× P2（GM→L1，首轮加载）→ L0C → Fixpipe L0C→L1（作为Phase 2的输入B）
2. **Phase 2**：P1（GM→L1，首轮加载）× Phase1结果（L1）→ L0C → Fixpipe L0C→UB

### 计算模式

仅在AIC核执行，AIV核不参与BlockMmad计算。

### 输出目标

结果通过Fixpipe写入UB，供AIV侧的BlockEpilogueFlatQuant读取并执行MX量化。

### P1/P2复用

- `isFirstRound = true`时，P1和P2从GM加载到L1
- 后续轮次复用L1中的P1/P2，不再从GM搬运

### hasP2控制

`hasP2 = true`时执行完整双矩阵乘（Phase 1 + Phase 2）；`hasP2 = false`时跳过Phase 1，仅执行Phase 2（P1直接与A计算）。

### L0C PingPong

当`alignedML0 * alignedNL0 <= HALF_L0C_SIZE`时启用L0C PingPong双缓冲，否则退化为单缓冲。

## 模板参数

| 参数 | 说明 |
|------|------|
| DispatchPolicy_ | 调度策略类型，固定为`Attention::BlockFlatQuant<>` |
| AType_ | 提供嵌套类型`T`的矩阵乘类型描述，如`MatmulType<bfloat16_t>` |
| LayoutA_ | A矩阵布局类型 |
| BType_ | B/P1/P2的矩阵乘类型描述，须提供嵌套类型`T` |
| LayoutB_ | B/P1/P2矩阵布局类型 |
| OutType_ | Out矩阵输出类型描述，须提供嵌套类型`T` |
| LayoutC_ | C矩阵布局类型 |
| CType_ | C矩阵数据类型描述，须提供嵌套类型`T` |
| LayoutOut_ | Out矩阵布局类型 |

## 类型别名

| 类型 | 说明 |
|------|------|
| AType / BType / CType / OutType | 数据类型（继承自模板参数） |
| A_T / B_T / C_T / Out_T | 底层数据类型（`::T`） |
| L0cType | L0C累加类型，固定为`float` |
| DispatchPolicy | `Attention::BlockFlatQuant<>` |
| TupleShape | `Shape<int64_t, int64_t, int64_t, int64_t>` |

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| HALF_L0C_SIZE | L0C半缓冲大小（元素数），`TOTAL_L0C_SIZE / 2 / sizeof(float)` |
| HALF_L0C_SIZE_BYTES | L0C半缓冲大小（字节），`TOTAL_L0C_SIZE / 2` |

## Params参数结构

### 结构定义

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};       // A 矩阵 GM 地址
    GM_ADDR bGmAddr{nullptr};       // P1 矩阵 GM 地址
    GM_ADDR cGmAddr{nullptr};       // P2 矩阵 GM 地址
    TupleShape problemShape{};      // 问题规模 (m, n, k, batch)，FlatQuant 中 k == n
    TupleShape tileL1{};            // L1 tile 形状 (mL1, nL1, kL1, iterBatch)
    TupleShape tileL0{};            // L0 tile 形状 (0, 0, baseK, 0)
    bool hasP2{true};               // 是否执行 Phase 1（A×P2）
};
```

### 参数详解

| 参数 | 类型 | 说明 | 示例 |
|------|------|------|------|
| aGmAddr | GM_ADDR | A矩阵GM地址 | aGM |
| bGmAddr | GM_ADDR | P1矩阵GM地址 | p1GM |
| cGmAddr | GM_ADDR | P2矩阵GM地址 | p2GM |
| problemShape | TupleShape | 问题规模 (m, n, k, batch)，FlatQuant中k == n（P2为n×n矩阵，A矩阵列数为n） | {128, 128, 128, 1} |
| tileL1 | TupleShape | L1 tile (mL1, nL1, kL1, iterBatch) | {128, 128, 128, 2} |
| tileL0 | TupleShape | L0 tile，仅baseK有效 | {0, 0, 64, 0} |
| hasP2 | bool | 是否执行Phase 1 | true |

## 公共成员方法（Public API）

### 构造函数

```cpp
__aicore__ inline BlockMmad()
```

功能：构造BlockMmadFlatQuant对象。

### 析构函数

```cpp
__aicore__ inline ~BlockMmad()
```

功能：析构BlockMmadFlatQuant对象。

### Init函数

```cpp
__aicore__ inline void Init(const Params& params)
```

功能：初始化BlockMmad组件。

执行流程：

1. 设置问题规模：m_, n_, k_
2. 设置L1/L0形状：mL1_, nL1_, kL1_, iterBatch_, baseK_
3. 计算A L1单缓冲大小和偏移
4. 计算P2 L1偏移（bl1OffsetP2_）
5. 初始化PingPong计数器和BufferManager（L0/L0C）

### operator函数

```cpp
template <typename TensorA, typename TensorP1, typename TensorP2>
__aicore__ inline void operator()(
    TensorA gmA,           // A 矩阵 GM Tensor（已 Slice 到当前 block）
    TensorP1 gmP1,         // P1 矩阵 GM Tensor
    TensorP2 gmP2,         // P2 矩阵 GM Tensor
    TupleShape tileShape,  // Tile 形状 (mL1, nL1, kL1, iterBatch)
    bool isFirstRound)     // 是否首轮（控制 P1/P2 加载）
```

功能：执行双矩阵乘计算。

执行流程：

```text
Phase 1 (hasP2=true):
  A(GM→L1) + P2(GM→L1, 首轮)
      ↓
  K 轴循环: A(L1) × P2(L1) → L0A/L0B → L0C (Mmad)
      ↓
  Fixpipe L0C → L1 (temp 结果)
      ↓
Phase 2:
  P1(GM→L1, 首轮) + temp(L1)
      ↓
  Batch 循环:
    K 轴循环: P1(L1) × temp(L1) → L0A/L0B → L0C (Mmad)
      ↓
  Fixpipe L0C → UB (bf16, 供 AIV 消费)
```

## 私有方法

### CopyGM2L1

```cpp
template <typename TensorDst, typename TensorSrc>
__aicore__ inline void CopyGM2L1(TensorDst& dst, const TensorSrc& src, const Gemm::BufferSlot& slot)
```

功能：GM→L1数据搬运，使用`CopyGM2L1` Copy操作，通过slot锁管理MTE2流水同步。

### CopyL1ToL0

```cpp
template <typename L1Tensors, typename SlotsTuple, typename L0Shape>
__aicore__ inline auto CopyL1ToL0(const L1Tensors& l1Tensors, const L0Shape& l0Shape,
                                  const Gemm::BufferSlot& l0Slot, const SlotsTuple& slotsTuple)
```

功能：L1→L0A/L0B数据搬运，A矩阵使用nz_layout_ptn，B矩阵使用zn_layout_ptn。返回L0A/L0B Tensor tuple。

参数说明：

| 参数 | 说明 |
|------|------|
| l1Tensors | (tensorAL1, tensorBL1) tuple |
| l0Shape | (curML0, curNL0, curK0, kOffset, bRowOffset) |
| l0Slot | L0缓冲slot |
| slotsTuple | (aL1Slot, bL1Slot) tuple |

### Mmad

```cpp
template <typename TensorL0C, typename L0Tensors, typename SlotsTuple, typename MnkShape>
__aicore__ inline void Mmad(TensorL0C& tensorL0C, const L0Tensors& l0Tensors, const MnkShape& mnkShape,
                            uint8_t unitFlag, bool cmatrixInitVal, const SlotsTuple& slots)
```

功能：执行Mmad矩阵乘计算`C = A × B`，通过slot锁管理M流水同步。

### FixpipeL0CToL1

```cpp
template <typename TensorsTuple, typename SlotsTuple>
__aicore__ inline void FixpipeL0CToL1(const TensorsTuple& tensors, const SlotsTuple& slots)
```

功能：L0C→L1 Fixpipe搬运（Phase 1中间结果写回L1）。

### FixpipeL0CToUB

```cpp
template <typename TensorsTuple>
__aicore__ inline void FixpipeL0CToUB(const TensorsTuple& tensors, const Gemm::BufferSlot& l0cSlot)
```

功能：L0C→UB Fixpipe搬运（Phase 2最终结果写入UB，供AIV消费），输出类型为`bfloat16_t`。

## BufferManager

使用`Gemm::BufferManager<2, 2, 2>`管理L1/L0/L0C缓冲：

- L1A：双缓冲（slot 0/1）
- L1B：单缓冲（slot 0，存放P1/P2）
- L0：双缓冲（PingPong）
- L0C：双缓冲（PingPong，条件启用）

### L1空间布局

```text
L1 空间布局：
AL1Buf0 | AL1Buf1 | BL1Buf(P1+P2)
```

## 调用示例

### 组件组装

```cpp
// 与 examples/acl/flat_quant/flat_quant/flat_quant.cpp 使用同一类型描述方式。
template <typename T_>
struct MatmulType {
    using T = T_;
};

using AType = MatmulType<bfloat16_t>;
using BType = MatmulType<bfloat16_t>;
using CType = MatmulType<bfloat16_t>;
using OutType = MatmulType<bfloat16_t>;
using LayoutA = asc::te::nd_ext_layout_ptn;
using LayoutB = asc::te::nd_ext_layout_ptn;
using LayoutC = asc::te::nd_ext_layout_ptn;
using LayoutOut = LayoutC;

using DispatchPolicy = Blaze::Attention::BlockFlatQuant<>;
using BlockMmad = Blaze::Attention::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC, CType, LayoutOut>;
```

### 参数准备

```cpp
BlockMmad::Params params = {
    .aGmAddr = aGM,
    .bGmAddr = p1GM,
    .cGmAddr = p2GM,
    .problemShape = {m, n, k, batch},   // FlatQuant 中 k == n（P2 为 n×n 矩阵）
    .tileL1 = {mL1, nL1, kL1, iterBatch},
    .tileL0 = {0, 0, baseK, 0},
    .hasP2 = true
};
```

### 组件初始化与执行

```cpp
BlockMmad blockMmad;
blockMmad.Init(params);

// GM Tensor 由 Kernel 层创建并 Slice
// isFirstRound 控制首轮 P1/P2 加载
blockMmad(gmBlockA, gmP1, gmP2, tileShape, isFirstRound);
```

## 数据流

### 存储层次

```text
Phase 1: GM(A, P2) → L1(A, P2) → L0A/L0B → L0C → Fixpipe → L1(temp)
Phase 2: GM(P1) → L1(P1) + L1(temp) → L0A/L0B → L0C → Fixpipe → UB(bf16)
```

### 流水线并行

1. **L0 PingPong**：L1→L0搬运与Mmad计算并行
2. **L0C PingPong**：Mmad计算与Fixpipe搬出并行（条件启用）
3. **P1/P2复用**：首轮加载后常驻L1，后续轮次免搬运

## 性能优化建议

### iterBatch配置

- `iterBatch`控制每轮处理的batch数量，影响L1 A缓冲大小
- `aL1OneBuffer = CeilAlign(iterBatch * m, BLOCK_CUBE) * CeilAlign(kL1, BLOCK_CUBE)`
- 较大`iterBatch`提高吞吐但增加L1压力

### baseK配置

- `baseK`控制L0 K轴切分粒度
- 建议`kL1 / baseK`为整数，减少尾块

### L0C PingPong

- 当`mL1 * nL1`较大时可能超出`HALF_L0C_SIZE`，此时退化为单缓冲
- 适当减小`mL1`或`nL1`以启用PingPong

### 适用场景

- FlatQuant Kernel的AIC侧双矩阵乘
- 需要将矩阵乘结果通过L0C→UB传递给AIV后处理的场景
