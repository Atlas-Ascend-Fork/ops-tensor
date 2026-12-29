# Attention/Block类模板概述

## API清单

### BlockMmad（矩阵乘计算）

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [block_mmad](./block_mmad.md) | BlockMmad基础框架，SFINAE未匹配时编译报错 |
| [block_mmad_flat_quant](./block_mmad_flat_quant.md) | FlatQuant双矩阵乘Block，AIC侧完成A×P2→L1和P1×temp→L0C→UB两阶段计算 |

### BlockScheduler（任务调度）

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [block_scheduler_flat_quant](./block_scheduler_flat_quant.md) | FlatQuant调度器，按Batch维度切分任务、尾块处理 |
| [block_scheduler_block_attn_res_prepare](./block_scheduler_block_attn_res_prepare.md) | BlockAttnResPrepare调度器，按T/S维度生成`BlockInfo`并通过`GetAivRowRange()`按sub-block数（`asc_get_sub_block_num`）切分同组AIV的S行范围 |

## 公共框架

### BlockMmad公共框架

所有BlockMmad组件基于[block_mmad.md](./block_mmad.md)公共框架实现，通过SFINAE对`DispatchPolicy`进行特化选择。

详见：[block_mmad.md](./block_mmad.md)

## 核心组件关系

```text
BlockMmadFlatQuant (AIC)
    ├── DispatchPolicy (BlockFlatQuant)
    ├── Phase 1: A × P2 → L0C → Fixpipe → L1 (temp)
    ├── Phase 2: P1 × temp → L0C → Fixpipe → UB
    └── BufferManager (L1/L0/L0C 缓冲管理)

BlockSchedulerFlatQuant
    ├── Batch 维度切分
    ├── 尾块处理（mainTailBatch / mainTailBlock）
    └── Block 坐标计算

BlockSchedulerBlockAttnResPrepare
    ├── ProblemShape 按 [S, N, D, T] 解释
    ├── 基于 baseT / baseS / sTileNum 生成 BlockInfo
    └── GetAivRowRange() 切分同组 AIV 的 S 行区间（MM1/MM2 复用 Gemm::Block::BlockMmad）
```

## 实现差异对比

| Block类型 | 调度策略 | 计算模式 | 双矩阵乘 | L1缓冲 | L0C缓冲 | 输出目标 | 适用场景 |
|-----------|---------|---------|---------|---------|-----------|---------|---------|
| BlockMmadFlatQuant | BlockFlatQuant | AIC | 支持（Phase1 + Phase2） | 双缓冲 | PingPong | UB（供AIV消费） | FlatQuant Kernel |
| Gemm::Block::BlockMmad（tuple组合） | BlockSchedulerBlockAttnResPrepare | AIC（MM1/MM2） | 支持（MM1 + MM2） | MM1可配置stage（`l1Stages`），MM2单stage | 单缓冲（`l0cStages = 1`） | workspace / GM | BlockAttnResPrepare Kernel |

## 使用流程

1. **查看公共框架**：了解模板参数和SFINAE机制 → [block_mmad.md](./block_mmad.md)
2. **选择具体实现**：当前提供FlatQuant双矩阵乘（`BlockMmadFlatQuant`）与BlockAttnResPrepare调度（`BlockSchedulerBlockAttnResPrepare` + `Gemm::Block::BlockMmad`）实现
3. **定义调度策略**：选择`BlockFlatQuant`或搭配`BlockSchedulerBlockAttnResPrepare`
4. **组装组件**：定义数据类型、布局类型
5. **初始化**：调用Init设置tile形状、缓冲策略
6. **执行计算**：调用operator执行双矩阵乘
