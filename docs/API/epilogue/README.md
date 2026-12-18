# Gemm/Epilogue 类模板概述

## 开发指导

新 Epilogue 开发请参阅：[Epilogue 层编写指导](./epilogue_developer_guide.md)

## API 清单

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [block_epilogue_dual_level_scale](./block/block_epilogue_dual_level_scale.md) | MXFP4 双级缩放、FP32 分段累加、可选 bias 与 FP16/BF16 输出 |
| [block_epilogue_empty](./block/block_epilogue_empty.md) | 空后处理组件，用于不支持后处理的 Kernel |
| [block_epilogue_streamk](./block/block_epilogue_matmul_streamk.md) | StreamK 后处理组件，支持 workspace 汇聚、类型转换、ReLU |
| [block_epilogue_dequant](./block/block_epilogue_dequant.md) | MIX 模板 dequant 向量后处理，AIV 侧 int32→fp32 × scale + bias → bf16/fp16/fp32 |
| [block_epilogue_dequant_swiglu](./block/block_epilogue_dequant_swiglu.md) | 双路 INT32 按 K 组反量化累加 + FP32 SwiGLU 激活 |
| [block_epilogue_per_token_quant](./block/block_epilogue_per_token_quant.md) | FP32 逐行 absmax 归约 + 动态 INT8 量化 |
| [block_epilogue_qbmm_pertensor_streamk](./block/block_epilogue_qbmm_pertensor_streamk.md) | QBMM per-tensor StreamK 专用后处理，归约 raw partial 后应用 scale/bias |
| [block_epilogue_per_token_scale](./block/block_epilogue_per_token_scale.md) | 应用 per-token scale 和可选 row-sum offset 修正 |
| [block_epilogue_finalize_routing](./block/block_epilogue_finalize_routing.md) | GroupedMatmulFinalizeRouting 通用后处理，支持 MX 全量化、pertoken 全量化和 MX A8W4 |
| [block_epilogue_fmm_with_scale_add](./block/block_epilogue_fmm_with_scale_add.md) | FusedMatMul scale_add 向量后处理，执行 alpha × (x1@x2) + beta × x3 |
| [block_epilogue_confidence_head_fused](./block/block_epilogue_confidence_head_fused.md) | FP32 温度/clamp/sigmoid、K=0 bias 输入及 UB ping/pong 写回 |
| [block_epilogue_matmul_with_sigmoid](./block/block_epilogue_matmul_with_sigmoid.md) | FusedMatMul sigmoid 向量后处理，执行 sigmoid(x1@x2 + bias) |
| [block_epilogue_flat_quant](./block/block_epilogue_flat_quant.md) | FlatQuant AIV 侧 MX FP4 量化后处理，bf16→eMax→E8M0 scale→FP4 量化 |
| [block_epilogue_gelu_fixpipe](./block/block_epilogue_gelu_fixpipe.md) | 非量化分组矩阵乘后处理，读取 Fixpipe 写入 UB 的 FP32 累加结果，执行 GELU（tanh）并写回 GM |
| [block_epilogue_gelu_mx_quant](./block/block_epilogue_gelu_mx_quant.md) | GELU 激活 + 动态 MXFP8/MXFP4 量化 |
| [block_epilogue_swish_mx_quant](./block/block_epilogue_swish_mx_quant.md) | Swish 激活 + 动态 MXFP8 量化 |
| [block_epilogue_sigmoid_mul_mx_quant](./block/block_epilogue_sigmoid_mul_mx_quant.md) | Sigmoid 激活后与 BF16 输入逐元素相乘，再执行动态 MXFP8 量化 |
| [block_epilogue_swiglu_mx_quant](./block/block_epilogue_swiglu_mx_quant.md) | SwiGLU 激活 + 动态 MXFP8 量化 |
| [block_epilogue_gelu_tanh_mx_quant](./block/block_epilogue_gelu_tanh_mx_quant.md) | GELU（tanh）激活 + 动态 MXFP8/MXFP4 量化 |
| [block_epilogue_block_attn_res_prepare](./block/block_epilogue_block_attn_res_prepare.md) | BlockAttnResPrepare AIV 后处理，执行 V 平方和、RMS-softmax、空输入处理和结果搬运 |
| [block_epilogue_iterbatch](./block/block_epilogue_iterbatch.md) | IterBatch AIV 后处理组件，双 sub-block 奇偶消费 AIC fixpipe 写入的 UB 帧并 ND 写回 GM（ND_FIXPIPE_1_2） |
| [block_epilogue_inplace_add](./block/block_epilogue_inplace_add.md) | QGMM MX FP32 原地累加，双结果面板与旧 C 分块预取 |
| [block_epilogue_fp32_emu_bf16](./block/block_epilogue_fp32_emu_bf16.md) | FP32 仿真 BF16x9 合并后处理，累加器链 TwoSum 精确求和 + 3 个尺度桶按 2^-8 回缩合并 |
| [tile](./tile/README.md) | Tile 级可复用计算组件（compute.h 架构派发 + arch35 实现：Gelu、Sigmoid、RmsSoftmax 等） |

## 公共框架

BlockEpilogue 组件遵循公共分层约定，通常包含：
- 类型别名
- 初始化参数 `Params`
- `Init` 和与具体后处理场景匹配的 `operator()` 接口
- 接收 L0C 输出时提供 `GetAccumulatorTensor`
- BlockAttnResPrepare 等专用多阶段后处理提供 `ReduceV`、`FinalizeSoftmax` 和 `ProcessEmptyInput`

新增后处理文件必须遵守[统一对外接口和类组织规范](./epilogue_developer_guide.md#2-统一对外接口新增文件必须遵守)。

详见：[block_epilogue.md](./block/block_epilogue.md)

## 核心组件关系

```
BlockEpilogue
    ├── BlockShape / BlockCoord
    ├── Params
    ├── Init (初始化)
    ├── GetAccumulatorTensor (接收 L0C 输出时提供)
    └── operator() (统一执行入口)
```

## 实现差异对比

| Epilogue 类型 | 计算内容 | 计算位置 | Workspace | 类型转换 | ReLU | 适用场景 |
|--------------|---------|---------|-----------|---------|-----|---------|
| BlockEpilogueEmpty | 无（空实现） | 无 | 不支持 | 无 | 不支持 | Basic Kernel |
| BlockEpilogueMatmulStreamK | workspace 汇聚、Add、Cast、ReLU | AIV 核 | 支持 | 支持 float → half/bf16 | 可选支持 | StreamK Kernel |
| BlockEpilogueDequant | dequant：int32→fp32 × x2Scale [× x1Scale] + bias | AIV 核 | 不支持 | 支持 fp32 → bf16/fp16/fp32 | 不支持 | QBMM MIX Kernel |
| BlockEpilogueDequantSwiglu | 双路 int32 逐 K 组反量化累加 + tokenScale + SwiGLU | AIV 核 | 支持（写 FP32 S） | int32 → fp32 | SwiGLU | QGMM INT SwiGLU MIX Kernel |
| BlockEpiloguePerTokenQuant | 完整行 absmax 归约 + 动态 per-token 量化 | AIV 核 | 支持（读 FP32 S） | fp32 → half → int8 + fp32 scale | 不支持 | QGMM INT SwiGLU MIX Kernel |
| BlockEpilogueQbmmPertensorStreamK | workspace 归约 + dequant + bias | AIV 核 | 支持 | 支持 int32/fp32 → bf16/fp16/fp32 | 不支持 | QBMM per-tensor StreamK |
| BlockEpilogueFmmWithScaleAdd | alpha × (x1@x2) + beta × x3 | AIV 核 | 不支持 | 支持 fp32 → bf16/fp16 | 不支持 | FusedMatMul scale_add Kernel |
| BlockEpilogueMatmulWithSigmoid | sigmoid(x1@x2 + bias) | AIV 核 | 不支持 | 支持 fp32 → bf16/fp16 | 不支持 | FusedMatMul sigmoid Kernel |
| BlockEpilogueFlatQuant | MX FP4 量化：eMax→E8M0 scale→FP4 quant | AIV 核 | 不支持 | 支持 bf16 → FP4(int8) | 不支持 | Attention FlatQuant Kernel |
| BlockEpilogueGeluFixpipe | 对 Fixpipe 输出执行 GELU（tanh） | AIV 核 | 不需要 | FP32 → FP16/BF16 或保留 FP32 | 不支持 | 非量化 GMM，单 AIV 或双 AIV 沿 M 维分工 |
| BlockEpilogueGeluMxQuant | GELU + MXFP8/MXFP4 量化 | AIV 核 | 不支持 | 支持 float → bf16 → FP8/FP4 | GELU | QBMM MX ActivationQuant Kernel |
| BlockEpilogueSwishMxQuant | Swish(x, β) + MXFP8 量化 | AIV 核 | 不支持 | float → Swish → bf16 → FP8 | Swish | QBMM MX ActivationQuant Kernel |
| BlockEpilogueSigmoidMulMxQuant | sigmoid(G) × B + MXFP8 量化 | AIV 核 | 不支持 | FP32 sigmoid/mul → BF16 → FP8 | Sigmoid | QBMM MX ActivationQuant Kernel |
| BlockEpilogueSwigluMxQuant | SwiGLU + MXFP8 量化 | AIV 核 | 不支持 | 支持 float → bf16 → FP8 | SwiGLU | QBMM/QGMM MIX Kernel |
| BlockEpilogueGeluTanhMxQuant | GELU（tanh） + OCP/cuBLAS MXFP8 或 MXFP4 量化 | AIV 核 | 不支持 | float → GELU（tanh） → FP8/FP4 | GELU（tanh） | QGMM MX ActivationQuant MIX Kernel |
| BlockEpilogueBlockAttnResPrepare | V 平方和、RMS-softmax、空输入处理和结果搬运 | AIV 核 | 支持 | FP32 | 不支持 | BlockAttnResPrepare Kernel |
| BlockEpilogueInplaceAdd | FP32 UB 结果 + GM 旧 C，写回原地址 | AIV 核 | 不支持 | 无，固定 FP32 | 不支持 | QGMM MX 1:1 MIX 原地累加 |
| BlockEpilogueIterbatch | 无融合计算，AIV 消费 AIC fixpipe 写入的 UB 帧，ND 搬出 GM | AIV 核 | 不支持 | 不支持 | 不支持 | IterBatch ND_FIXPIPE_1_2 Kernel |
| BlockEpilogueFp32EmuBf16 | 累加器链精确求和（TwoSum）+ 3 桶 2^-8 回缩合并 | AIV 核 | 支持（读 workspace 累加器区） | 无，固定 FP32 | 不支持 | FP32 仿真 BF16x9 Kernel |

## 使用流程

1. **查看公共框架**：了解类型别名和核心接口 → [block_epilogue.md](./block/block_epilogue.md)
2. **选择具体实现**：根据 Kernel 数据流选择对应的 Epilogue
3. **组装组件**：在 Kernel 模板参数中定义 BlockEpilogue 类型
4. **初始化**：通过 `Init` 设置初始化参数（两个 StreamK 实现暂保留原有散参形式）
5. **执行后处理**：通过具体组件的 `operator()` 执行（Empty 无实际效果）

## 设计说明

### 为什么需要 BlockEpilogueEmpty
1. **模板参数要求**：Kernel 模板需要 BlockEpilogue 参数
2. **接口一致性**：保持与其他 Epilogue 组件相同的接口
3. **扩展性**：未来可替换为实际的后处理组件
4. **零开销**：空实现不会引入额外计算开销

### BlockEpilogue 在 Kernel 中的作用
- **Basic Kernel**：使用 BlockEpilogueEmpty，无后处理
- **StreamK Kernel**：使用 BlockEpilogueMatmulStreamK，在 AIV 核执行后处理
  - 从 workspace 读取 AIC 计算的中间结果
  - 执行 Add 汇聚（K 轴切分）
  - 执行类型转换（float → half/bf16）
  - 执行可选的 ReLU 激活
  - 输出最终结果到 GM
