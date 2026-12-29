# Kernel QGMM MIX Fixpipe Quant

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qgmm_mix_fixpipe_quant.h)

## 功能说明

本文件的`GemmUniversal`特化支持两种Grouped Matmul路径，由`BlockMmad::DispatchPolicy::ScheduleType`在编译期选择。两条路径共用组表读取、M/N tile遍历和A/B切片。

| 场景 | `ScheduleType` | 分组轴 | 反量化与输出 |
|------|----------------|--------|--------------|
| [S8S4 / S4S4 Fixpipe量化](#fixpipe量化) | `KernelGroupedMmadWithScaleFixpipeQuant` | M | Fixpipe执行per-channel或per-group反量化并写入FP16 workspace，AIV按Epilogue的`OutType`写出最终结果 |
| [HiFloat8 T-C InplaceAdd](#hifloat8-t-c-inplaceadd) | `KernelGroupedMmadWithScaleMixInplaceAdd` | K | Fixpipe将FP32结果写入UB，AIV反量化后累加到FP32 YRef |

## Fixpipe量化

该路径使用算子侧准备的`int8_t` Cube输入，支持以下功能。

- 支持Grouped Matmul的多专家计算，并支持`groupListType` 0、1、2。
- 支持per-channel和per-group两种反量化模式。
- 复用Fixpipe完成每个输出块的scale反量化。
- 支持可选的非对称量化offset修正和per-token scale后处理。
- 对最后一个专家复用GMM tail-split调度，提高尾块的核利用率。

INT4数据展开、A4W4激活预处理和行归约不属于本组件，由算子实现侧在调用Tensor API前完成。

### 组件关系

```text
KernelGmmFixpipeQuant
    -> BlockSchedulerGmmSwatWithTailSplit
    -> BlockMmadA8W8FixpipeQuant
    -> BlockEpiloguePerTokenScale
```

### 调度策略

该Kernel由`KernelGroupedMmadWithScaleFixpipeQuant`调度标签选择。`BlockMmad`必须使用相同的`ScheduleType`，防止普通QBMM、StreamK和GMM Fixpipe组件发生错误组合。

Kernel逐专家读取M轴分组信息，为当前专家更新问题规模，并按Scheduler返回的基本块坐标调用BlockMmad。per-channel与per-group的选择由`GMMTiling::quantMode`决定。

### 量化模式

#### Per-channel

每个专家对应一个长度为N的scale向量。BlockMmad完成完整K轴累加后，通过Fixpipe应用当前N分片的scale。

#### Per-group

Kernel按`quantGroupSize`沿K轴切分当前输出块，为每段选取对应的N列scale并调用BlockMmad。第一段由Fixpipe写入FP16 workspace，后续段原子累加到同一位置。AIV在所有段完成后读取workspace。

### 主要参数

`Params`包含以下字段。

| 参数 | 说明 |
|------|------|
| `mmadParams` | A、B、scale及中间输出相关的BlockMmad参数 |
| `epilogueParams` | per-token scale、offset、row sum和最终输出相关的后处理参数 |
| `groupListGmAddr` | 专家分组信息地址 |
| `gmmParams` | GMM问题规模、基本块、量化模式及group配置 |

`GMMTiling`中与本功能直接相关的字段包括`groupNum`、`m/n/k`、`baseM/baseN/baseK`、`quantMode`、`quantGroupSize`和`groupListType`。

### 使用约束

- Kernel编译期通过`static_assert`校验模板组合。
- `AType` / `BType`仅支持`int8_t`。
- Fixpipe scale类型仅支持`uint64_t`。
- workspace的`CType`为`half`，`BiasType`为`int32_t`。最终输出由`BlockEpiloguePerTokenScale::OutType`指定，支持`half`、`bfloat16_t`和`float`。
- `LayoutA`仅支持`nd_ext_layout_ptn`。
- `LayoutB`仅支持`nd_ext_layout_ptn`、`dn_ext_layout_ptn`、`nz_layout_ptn`、`zn_layout_ptn`。
- `LayoutC` / `LayoutBias`支持ND类布局，不支持`nz_layout_ptn`、`zn_layout_ptn`。
- `BlockEpilogue::FixpipeType`需与`CType`一致。
- `quantMode`仅使用`PERCHANNEL_MODE`或`PERGROUP_MODE`。
- per-group模式下，算子侧应保证`quantGroupSize`和scale的group维度与K轴切分一致。
- 当前GMM组合不在Cube MMAD中处理API bias。

## HiFloat8 T-C InplaceAdd

Ascend 950的HiFloat8 T-C路径沿K分组。设`G`为组数、`Ki`为第`i`组的K长度。每组将反量化结果与已有的`YRef[i]`相加并写回同一位置。

```text
YRef[i] += (A_i @ B_i) * scale2[i, :] * scale1[i]
```

`A_i`和`B_i`分别为`[M, Ki]`和`[Ki, N]`，更新该组的`[M, N]`输出切片。

### 组件关系

| 组件 | 实例与职责 |
|------|------------|
| Policy | `MatmulWithScaleMix<NONE_FULL_LOAD_MODE, true, KernelGroupedMmadWithScaleMixInplaceAdd>` |
| BlockMmad | `block_mmad_a8w8_mix.h`中的`BlockMmad`特化，按组刷新K循环参数 |
| Scheduler | `BlockSchedulerGmmSwatWithTailSplit`，逐组分配M/N tile |
| Epilogue | `BlockEpilogueDequant<float, float, float, float, float>`，读取组标量和列scale，反量化并原子累加到GM |

### 调度策略

使用`KERNEL_TYPE_MIX_AIC_1_2`。AIC完成组内矩阵乘，Fixpipe按M将结果送至两个AIV的UB。AIV先乘列scale，再乘组标量，随后原子累加到YRef。两个AIV应答后，AIC可复用该结果区。Kernel在AIV上开启和关闭FP32原子累加。

### 主要参数

| 参数 | 说明 |
|------|------|
| `mmadParams.aGmAddr` | HiFloat8 A的GM地址，逻辑矩阵`[M, K]`，DN布局，按连续`[K, M]`存放 |
| `mmadParams.bGmAddr` | HiFloat8 B的GM地址，ND `[K, N]` |
| `gmmParams.m/n/k` | 问题规模，K为各组长度之和 |
| `gmmParams.baseM/baseN/baseK` | 基本块大小 |
| `mmadParams.problemShape/l0TileShape` | 与`gmmParams`一致的整体问题规模和基本块大小 |
| `mmadParams.kAL1/kBL1` | A/B各自的L1 K搬运长度。调用者按DN A / ND B对齐核算单级L1占用 |
| `mmadParams.l1BufferNum/enableL0CPingPong` | L1使用`DOUBLE_BUFFER_COUNT`，`enableL0CPingPong`控制L0C双缓冲 |
| `epilogueParams.x1ScaleGmAddr` | FP32 `[G]`，每组一个标量，`x1QuantMode = PERTENSOR_MODE` |
| `epilogueParams.x2ScaleGmAddr` | FP32 `[G, N]`，每组每列一个值，`x2QuantMode = PERCHANNEL_MODE` |
| `epilogueParams.outGmAddr` | 输入输出矩阵YRef的GM地址，FP32 ND `[G, M, N]` |
| `groupListGmAddr` | INT64 `[G]`组表的GM地址 |
| `gmmParams.groupNum/groupListType` | 组数和组表编码 |

调用者用同一份tiling填写`gmmParams`、`mmadParams`和`epilogueParams`，并设置`epilogueParams.disableOutL2Cache = true`以保持输出写回的L2 bypass。Kernel用`gmmParams`调度，直接用`mmadParams`和`epilogueParams`初始化BlockMmad和Epilogue。bias保持默认关闭。

### 使用约束

- `AtomicAdd_`必须为`true`。A和B均为`hifloat8_t`，A为DN，B为ND。BlockMmad与Epilogue的L0C类型均为`float`，Epilogue输出为FP32 ND。
- 组表按顺序描述连续存放的K切片。`groupListType = 0`时，各项为累计K，单调非降且末项等于K。`groupListType = 1`时，各项为组长度，非负且总和等于K。
- 调用者在启动Kernel前初始化YRef。K长度为零的组保留调用前的`YRef[i]`。

### 调用示例

完整的组件组装和参数赋值见[样例源码](../../../../examples/acl/grouped_matmul/quant_grouped_matmul_inplace_add/quant_grouped_matmul_inplace_add.cpp)。编译、运行和精度校验见[T-C端到端样例](../../../../examples/acl/grouped_matmul/quant_grouped_matmul_inplace_add/README.md)。
