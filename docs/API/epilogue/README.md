# Gemm/Epilogue类模板概述

## 开发指导

新Epilogue开发请参阅：[Epilogue层编写指导](./epilogue_developer_guide.md)

## API清单

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [block_epilogue_dual_level_scale](./block/block_epilogue_dual_level_scale.md) | MXFP4双级缩放、FP32分段累加、可选bias与FP16/BF16输出 |
| [block_epilogue_empty](./block/block_epilogue_empty.md) | 空后处理组件，用于不支持后处理的Kernel |
| [block_epilogue_streamk](./block/block_epilogue_matmul_streamk.md) | StreamK后处理组件，支持workspace汇聚、类型转换、ReLU |
| [block_epilogue_dequant](./block/block_epilogue_dequant.md) | MIX模板的AIV反量化后处理，将int32/fp32累加结果转换为bf16/fp16/fp32/HiF8 |
| [block_epilogue_dequant_swiglu](./block/block_epilogue_dequant_swiglu.md) | 双路INT32按K组反量化累加 + FP32 SwiGLU激活 |
| [block_epilogue_per_token_quant](./block/block_epilogue_per_token_quant.md) | FP32逐行absmax归约 + 动态INT8量化 |
| [block_epilogue_qbmm_pertensor_streamk](./block/block_epilogue_qbmm_pertensor_streamk.md) | QBMM per-tensor StreamK专用后处理，归约raw partial后应用scale/bias |
| [block_epilogue_per_token_scale](./block/block_epilogue_per_token_scale.md) | 应用per-token scale和可选row-sum offset修正 |
| [block_epilogue_finalize_routing](./block/block_epilogue_finalize_routing.md) | GroupedMatmulFinalizeRouting通用后处理，支持MX全量化、pertoken全量化和MX A8W4 |
| [block_epilogue_fmm_with_scale_add](./block/block_epilogue_fmm_with_scale_add.md) | FusedMatMul scale_add向量后处理，执行alpha × (x1@x2) + beta × x3 |
| [block_epilogue_confidence_head_fused](./block/block_epilogue_confidence_head_fused.md) | FP32温度/clamp/sigmoid、K = 0 bias输入及UB ping/pong写回 |
| [block_epilogue_matmul_with_sigmoid](./block/block_epilogue_matmul_with_sigmoid.md) | FusedMatMul sigmoid向量后处理，执行sigmoid(x1@x2 + bias) |
| [block_epilogue_flat_quant](./block/block_epilogue_flat_quant.md) | FlatQuant AIV侧MX FP4量化后处理，bf16→eMax→E8M0 scale→FP4量化 |
| [block_epilogue_gelu_fixpipe](./block/block_epilogue_gelu_fixpipe.md) | 非量化分组矩阵乘后处理，读取Fixpipe写入UB的FP32累加结果，执行GELU（tanh）并写回GM |
| [block_epilogue_gelu_mx_quant](./block/block_epilogue_gelu_mx_quant.md) | GELU激活 + 动态MXFP8/MXFP4量化 |
| [block_epilogue_swish_mx_quant](./block/block_epilogue_swish_mx_quant.md) | Swish激活 + 动态MXFP8量化 |
| [block_epilogue_sigmoid_mul_mx_quant](./block/block_epilogue_sigmoid_mul_mx_quant.md) | Sigmoid激活后与BF16输入逐元素相乘，再执行动态MXFP8量化 |
| [block_epilogue_swiglu_mx_quant](./block/block_epilogue_swiglu_mx_quant.md) | SwiGLU激活 + 动态MXFP8量化 |
| [block_epilogue_gelu_tanh_mx_quant](./block/block_epilogue_gelu_tanh_mx_quant.md) | GELU（tanh）激活 + 动态MXFP8/MXFP4量化 |
| [block_epilogue_block_attn_res_prepare](./block/block_epilogue_block_attn_res_prepare.md) | BlockAttnResPrepare AIV后处理，执行V平方和、RMS-softmax、空输入处理和结果搬运 |
| [block_epilogue_iterbatch](./block/block_epilogue_iterbatch.md) | IterBatch AIV后处理组件，双sub-block奇偶消费AIC fixpipe写入的UB帧并ND写回GM（ND_FIXPIPE_1_2） |
| [block_epilogue_inplace_add](./block/block_epilogue_inplace_add.md) | QGMM MX FP32原地累加，双结果面板与旧C分块预取 |
| [block_epilogue_fp32_emu_bf16](./block/block_epilogue_fp32_emu_bf16.md) | FP32仿真BF16x9合并后处理，累加器链TwoSum精确求和 + 3个尺度桶按2^-8回缩合并 |
| [tile](./tile/README.md) | Tile级可复用计算组件（compute.h架构派发 + arch35实现：Gelu、Sigmoid、RmsSoftmax等） |

## 公共框架

BlockEpilogue组件遵循公共分层约定，通常包含：

- 类型别名
- 初始化参数`Params`
- `Init`和与具体后处理场景匹配的`operator()`接口
- 接收L0C输出时提供`GetAccumulatorTensor`
- BlockAttnResPrepare等专用多阶段后处理提供`ReduceV`、`FinalizeSoftmax`和`ProcessEmptyInput`

新增后处理文件必须遵守[统一对外接口和类组织规范](./epilogue_developer_guide.md#统一对外接口新增文件必须遵守)。

详见：[block_epilogue.md](./block/block_epilogue.md)

## 核心组件关系

```text
BlockEpilogue
    ├── BlockShape / BlockCoord
    ├── Params
    ├── Init (初始化)
    ├── GetAccumulatorTensor (接收 L0C 输出时提供)
    └── operator() (统一执行入口)
```

## 实现差异对比

| Epilogue类型 | 计算内容 | 计算位置 | Workspace | 类型转换 | ReLU | 适用场景 |
|--------------|---------|---------|-----------|---------|-----|---------|
| BlockEpilogueEmpty | 无（空实现） | 无 | 不支持 | 无 | 不支持 | Basic Kernel |
| BlockEpilogueMatmulStreamK | workspace汇聚、Add、Cast、ReLU | AIV核 | 支持 | 支持float → half/bf16 | 可选支持 | StreamK Kernel |
| BlockEpilogueDequant | int32/fp32累加值 × x2Scale [× x1Scale] [+ bias] | AIV核 | 不支持 | 支持fp32 → bf16/fp16/fp32/HiF8 | 不支持 | QBMM MIX Kernel |
| BlockEpilogueDequantSwiglu | 双路int32逐K组反量化累加 + tokenScale + SwiGLU | AIV核 | 支持（写FP32 S） | int32 → fp32 | SwiGLU | QGMM INT SwiGLU MIX Kernel |
| BlockEpiloguePerTokenQuant | 完整行absmax归约 + 动态per-token量化 | AIV核 | 支持（读FP32 S） | fp32 → half → int8 + fp32 scale | 不支持 | QGMM INT SwiGLU MIX Kernel |
| BlockEpilogueQbmmPertensorStreamK | workspace归约 + dequant + bias | AIV核 | 支持 | 支持int32/fp32 → bf16/fp16/fp32 | 不支持 | QBMM per-tensor StreamK |
| BlockEpilogueFmmWithScaleAdd | alpha × (x1@x2) + beta × x3 | AIV核 | 不支持 | 支持fp32 → bf16/fp16 | 不支持 | FusedMatMul scale_add Kernel |
| BlockEpilogueMatmulWithSigmoid | sigmoid(x1@x2 + bias) | AIV核 | 不支持 | 支持fp32 → bf16/fp16 | 不支持 | FusedMatMul sigmoid Kernel |
| BlockEpilogueFlatQuant | MX FP4量化：eMax→E8M0 scale→FP4 quant | AIV核 | 不支持 | 支持bf16 → FP4(int8) | 不支持 | Attention FlatQuant Kernel |
| BlockEpilogueGeluFixpipe | 对Fixpipe输出执行GELU（tanh） | AIV核 | 不需要 | FP32 → FP16/BF16或保留FP32 | 不支持 | 非量化GMM，单AIV或双AIV沿M维分工 |
| BlockEpilogueGeluMxQuant | GELU + MXFP8/MXFP4量化 | AIV核 | 不支持 | 支持float → bf16 → FP8/FP4 | GELU | QBMM MX ActivationQuant Kernel |
| BlockEpilogueSwishMxQuant | Swish(x, β) + MXFP8量化 | AIV核 | 不支持 | float → Swish → bf16 → FP8 | Swish | QBMM MX ActivationQuant Kernel |
| BlockEpilogueSigmoidMulMxQuant | sigmoid(G) × B + MXFP8量化 | AIV核 | 不支持 | FP32 sigmoid/mul → BF16 → FP8 | Sigmoid | QBMM MX ActivationQuant Kernel |
| BlockEpilogueSwigluMxQuant | SwiGLU + MXFP8量化 | AIV核 | 不支持 | 支持float → bf16 → FP8 | SwiGLU | QBMM/QGMM MIX Kernel |
| BlockEpilogueGeluTanhMxQuant | GELU（tanh） + OCP/cuBLAS MXFP8或MXFP4量化 | AIV核 | 不支持 | float → GELU（tanh） → FP8/FP4 | GELU（tanh） | QGMM MX ActivationQuant MIX Kernel |
| BlockEpilogueBlockAttnResPrepare | V平方和、RMS-softmax、空输入处理和结果搬运 | AIV核 | 支持 | FP32 | 不支持 | BlockAttnResPrepare Kernel |
| BlockEpilogueInplaceAdd | FP32 UB结果 + GM旧C，写回原地址 | AIV核 | 不支持 | 无，固定FP32 | 不支持 | QGMM MX 1:1 MIX原地累加 |
| BlockEpilogueIterbatch | 无融合计算，AIV消费AIC fixpipe写入的UB帧，ND搬出GM | AIV核 | 不支持 | 不支持 | 不支持 | IterBatch ND_FIXPIPE_1_2 Kernel |
| BlockEpilogueFp32EmuBf16 | 累加器链精确求和（TwoSum）+ 3桶2^-8回缩合并 | AIV核 | 支持（读workspace累加器区） | 无，固定FP32 | 不支持 | FP32仿真BF16x9 Kernel |

## 使用流程

1. **查看公共框架**：了解类型别名和核心接口 → [block_epilogue.md](./block/block_epilogue.md)
2. **选择具体实现**：根据Kernel数据流选择对应的Epilogue
3. **组装组件**：在Kernel模板参数中定义BlockEpilogue类型
4. **初始化**：通过`Init`设置初始化参数（两个StreamK实现暂保留原有散参形式）
5. **执行后处理**：通过具体组件的`operator()`执行（Empty无实际效果）

## 设计说明

### 为什么需要BlockEpilogueEmpty

1. **模板参数要求**：Kernel模板需要BlockEpilogue参数
2. **接口一致性**：保持与其他Epilogue组件相同的接口
3. **扩展性**：未来可替换为实际的后处理组件
4. **零开销**：空实现不会引入额外计算开销

### BlockEpilogue在Kernel中的作用

- **Basic Kernel**：使用BlockEpilogueEmpty，无后处理
- **StreamK Kernel**：使用BlockEpilogueMatmulStreamK，在AIV核执行后处理
  - 从workspace读取AIC计算的中间结果
  - 执行Add汇聚（K轴切分）
  - 执行类型转换（float → half/bf16）
  - 执行可选的ReLU激活
  - 输出最终结果到GM
