# BlockMmad Matmul IterBatch

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_iterbatch.h)

## 功能说明

IterBatch矩阵乘Block，多个batch同时驻留L1并在L0流水线中流水处理。支持GM→L1跨组预取流水（下一组搬运与当前组MMAD重叠）、L1→L0分块MMAD、L0C→GM/UB多帧fixpipe，以及bias广播至所有batch。适用于批量矩阵乘场景。

**特化自**：[block_mmad.md](./block_mmad.md)公共模板，按`MatmulIterBatch<FixpOpt>`调度策略特化。

## 调度策略

```cpp
template <MatMulL0C2Out FixpOpt_ = MatMulL0C2Out::ON_THE_FLY, uint64_t FusedOpType_ = 0,
          uint64_t NonContiguousType_ = 0>
struct MatmulIterBatch {
    using ScheduleType = KernelIterBatch;
    static constexpr MatMulL0C2Out FIXP_OPT = FixpOpt_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;          // 预留，暂无消费者
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;  // kernel 构造 GM 非连续布局
};
```

### FixpOpt输出模式

| 值 | 含义 | 输出行为 |
|----|------|---------|
| `ON_THE_FLY` (0) | 直销GM | L0C→GM多帧fixpipe（单条`asc::te::copy_l0c_to_gm`，多帧tensor） |
| `ND_FIXPIPE_1_2` (2) | Fixpipe | L0C→UB多帧fixpipe（`set_register`多帧 + 单条`copy_l0c_to_ub`，`sub_block_id`按tile奇偶路由）+ AIC/AIV `Sync` MODE_4握手，AIV侧经[BlockEpilogueIterbatch](../../epilogue/block/block_epilogue_iterbatch.md) ND写回 |

## 数据流

```text
GM(A/B, iterBatchL1 组) ──(MTE2, 组间预取重叠)──→ L1 双半区 [bias|A|B]
L1(A: NZ/ZN, B: NZ/ZN) ──(单条多帧 load_data, MTE1)──→ L0A/L0B ──→ Mmad ──→ L0C（batch 维多帧）
L0C ──(ON_THE_FLY: 多帧 fixpipe→GM / ND_FIXPIPE_1_2: 多帧 fixpipe→UB)──→ 输出
```

## 特殊说明

- **L1→L0批量拷贝**：batch轴折叠为单条多帧load_data（`copy_l1_to_l0a/l0b`，`batchCnt == 1`退化为单帧），无逐batch回退分支。折叠拷贝要求源数据在L1中连续：多batch进L0（`iterBatchL0 > 1`）时base块须覆盖全对齐m/n/k；M/N/K需要分块时`iterBatchL0`必须为1。此约束由host tiling保证。
- **L0C多帧**：`iterBatchL0`个batch的结果以NZ(batch, m, n) 帧布局驻留L0C，一次fixpipe全部搬出。
- **GM→L1搬运模式**：host tiling通过`aCopyGM2L1Mode` / `bCopyGM2L1Mode`选择`ND2NZ`、`MERGE_ND2NZ`或`MOV_ALIGN`；`CopyGmToL1ByMode`在ND/ND_EXT布局上分发到[CopyMergeNd2nzGM2L1](../tile/copy_gm_to_l1.md#copymergend2nzgm2l1) / [CopyAlignGM2L1](../tile/copy_gm_to_l1.md#copyaligngm2l1)，其他布局回退generic copy。当前仅9201下发Merge/Align，3510固定`ND2NZ`。
- **非连续布局**：MBK A、NBK/KBN B由kernel描述GM stride，block通过现有多batch copy搬入连续的L1帧。
