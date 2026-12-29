# Epilogue Tile层组件概述

## API清单

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [compute](./compute.md) | Tile计算组件的架构派发入口，Block层唯一的include路径 |
| [arch35/gelu](./arch35/gelu.md) | Tile级GELU激活，支持tanh、erf两种算法 |
| [arch35/confidence_head_fused](./arch35/confidence_head_fused.md) | FP32 logits的温度/clamp/sigmoid，仅公开静态Run |
| [arch35/sigmoid](./arch35/sigmoid.md) | Tile级sigmoid，FP32输入与float/FP16/BF16输出，源和目的可使用不同的行跨度 |
| [arch35/swish](./arch35/swish.md) | FP32 Swish → BF16 RINT，尾部补零到32元素边界 |
| [arch35/dequant](./arch35/dequant.md) | Tile级反量化。`Fp4ToFp8Tag`对FP4权重按组反量化到FP8。`B32ToFpTag`处理int32/fp32输入，输出fp32/bf16/fp16/HiF8。 |
| [arch35/mx_quant](./arch35/mx_quant.md) | Tile级MX动态量化链（eMax → scale → FP8/FP4量化 → 布局转置） |
| [arch35/process_shared_input](./arch35/process_shared_input.md) | GM→UB前处理组件：ProcessSharedInput完成BF16 shared input加权初始化，支持FP32/BF16输出 |
| `arch35/initialize_empty_softmax.h` | BlockAttnResPrepare空输入场景的softmax统计量初始化 |
| `arch35/reduce_square.h` | Tile级V平方和归约，BlockAttnResPrepare依赖 |
| `arch35/rms_softmax.h` | Tile级RMS-softmax计算，BlockAttnResPrepare依赖 |

## 核心组件关系

```text
BlockEpilogue（Block 层）
    └── #include "blaze/epilogue/tile/compute.h"（架构派发入口）
            └── arch35/（dav-3510 实现）
                    ├── Gelu                     → BlockEpilogueGeluMxQuant / BlockEpilogueGeluTanhMxQuant
                    ├── Sigmoid                  → BlockEpilogueMatmulWithSigmoid
                    ├── Swish                    → BlockEpilogueSwishMxQuant
                    ├── Dequant<Fp4ToFp8Tag> → Gemm Kernel Wqmm Mix Pergroup 的 AIV prologue
                    ├── Dequant<B32ToFpTag>      → BlockEpilogueDequant
                    │                              / BlockEpilogueQbmmPertensorStreamK
                    ├── MxQuant                  → BlockEpilogueGeluMxQuant / BlockEpilogueGeluTanhMxQuant
                    │                              / BlockEpilogueSwishMxQuant / BlockEpilogueSwigluMxQuant
                    │                              / BlockEpilogueSigmoidMulMxQuant
                    │                              / BlockEpilogueFlatQuant
                    ├── InitializeEmptySoftmax   ┐
                    ├── ReduceSquare             ├→ BlockEpilogueBlockAttnResPrepare
                    └── RmsSoftmax              ┘
```

## 使用流程

1. **选择Tile**：在`blaze/epilogue/tile/arch35/`下找到所需的计算组件（如`Gelu`）
2. **经由compute.h引入**：Block层只`#include "blaze/epilogue/tile/compute.h"`，禁止直接
   include arch35头文件
3. **构造Tensor**：使用`asc::te::make_tensor` + `Gemm::MakeNDExtLayout`构造UB侧
   NDExt张量
4. **调用Tile**：实例化Tile类并调用公共方法（`__aicore__`入口自带static_assert
   类型/排布门禁与AIC早退）

## 与Block层的关系

Tile层是Block层的可复用计算组件，职责边界：

- **Tile层**：纯粹的逐元素/逐行向量计算，不持有UB生命周期，不负责AIC/AIV跨核同步，
  也不感知slot/ping-pong等流水线状态
- **Block层**：管理UB布局与字节偏移、跨核同步、GM输出，将构造好的Tensor传给Tile

同一Tile可被多个Block复用（如`Gelu`同时服务
[BlockEpilogueGeluMxQuant](../block/block_epilogue_gelu_mx_quant.md)与
[BlockEpilogueGeluTanhMxQuant](../block/block_epilogue_gelu_tanh_mx_quant.md)）。

## 扩展规范

新增Tile时：

1. 实现放在`include/blaze/epilogue/tile/arch35/<name>.h`
2. 在`include/blaze/epilogue/tile/compute.h`的`defined(__NPU_ARCH__)`守卫内注册
   （include列表保持字母序）
3. 对外函数开头增加static_assert基础校验（数据类型、UB位置、NDExt排布）
