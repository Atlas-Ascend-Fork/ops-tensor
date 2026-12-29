# Attention/Kernel模板概览

## API清单

| 组件名 | 说明 |
| :--- | :---: |
| [kernel_universal](./kernel_universal.md) | AttentionUniversal基础框架，SFINAE未匹配时编译报错 |
| [kernel_flat_quant](./kernel_flat_quant.md) | FlatQuant双矩阵乘 + AIV MX量化Kernel，AIC完成双阶段矩阵乘后通过L0C→UB传递给AIV执行MX FP4量化 |
| [kernel_block_attn_res_prepare](./kernel_block_attn_res_prepare.md) | BlockAttnResPrepare Phase 1 Kernel，基于共享workspace编排MM1、AIV RMSNorm/Softmax后处理与MM2加权输出 |

## 公共框架

所有Kernel组件均基于[kernel_universal.md](./kernel_universal.md)公共框架实现，统一包含：

- 模板参数
- 数据结构，如`Params`
- 核心方法，如`Init`、`operator()`

详见：[kernel_universal.md](./kernel_universal.md)

## 核心组件关系

```text
AttentionUniversal (KernelFlatQuant)
    -> BlockSchedulerFlatQuant
    -> BlockMmadFlatQuant (AIC)
    -> BlockEpilogueFlatQuant (AIV)

AttentionUniversal (KernelBlockAttnResPrepare)
    -> BlockSchedulerBlockAttnResPrepare
    -> BlockMmadTuple: MM1 + MM2 (AIC, 复用 Gemm::Block::BlockMmad)
    -> BlockEpilogueBlockAttnResPrepare (AIV)
```

## 实现差异

| Kernel类型 | 计算模式 | 双矩阵乘 | 后处理 | AIC-AIV同步 | BlockScheduler | 适用场景 |
|------------|---------|---------|--------|-------------|---------------|---------|
| KernelFlatQuant | AIC + AIV双核 | 支持（A×P2→L1, P1×temp→UB） | MX FP4量化 | 块内AIC-AIV同步（`Gemm::Sync`，PIPE_FIX/PIPE_V/PIPE_MTE3） | BlockSchedulerFlatQuant | Attention双矩阵乘 + 在线量化 |
| KernelBlockAttnResPrepare | AIC + AIV（1:2混合） | 支持（MM1: Q×V^T, MM2: E×V） | reduce(V^2) + RMSNorm + Softmax | 块内mode-4同步（dot ready / E ready / E buffer free） | BlockSchedulerBlockAttnResPrepare | BlockAttnResPrepare Phase 1融合计算 |

## 使用流程

1. **查看公共框架**：了解模板参数和核心接口 → [kernel_universal.md](./kernel_universal.md)
2. **选择具体实现**：当前提供FlatQuant与BlockAttnResPrepare路径
3. **查看特殊约束**：了解AIC-AIV同步机制和Batch迭代策略
4. **组装组件**：定义ProblemShape、BlockMmad、BlockEpilogue、BlockScheduler
5. **准备参数**：构造Params结构体
6. **执行Kernel**：实例化并调用operator()
