# mat_mul_a_fullload Example

## 概述

本示例演示基于Blaze框架的MatMul矩阵乘法算子在昇腾NPU上的AFullLoad实现。A矩阵完整加载到L1缓存中，B矩阵按K维度分块流式加载。适用于M维度较小、A矩阵可以完整放入L1缓存的场景。

- **算子**: mat_mul
- **场景**: mat_mul_a_fullload
- **算法特点**: A矩阵全量加载到L1，B矩阵流式加载，支持FP16/BF16/FP32/HF32及Weight NZ格式
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_matmul_al1_full_load.h`

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | ✅ |

## 使用约束

- 输入A shape: `[M, K]`（transA = false）或`[K, M]`（transA = true）
- 输入B shape: `[K, N]`（transB = false）或`[N, K]`（transB = true）
- 输出C shape: `[M, N]`
- 数据类型：float16, bfloat16, float32
- A矩阵需要足够小以完整放入L1缓存

## CSV驱动测试

### 执行方式

```bash
bash examples/acl/common/run.sh --ops=mat_mul --target=mat_mul_a_fullload
```

### 测试用例定义

```csv
casename,m,k,n,bias,dtype,transA,transB,hf32,layoutA,layoutB
mat_mul_a_fullload_fp16,32,512,256,256,float16,false,false,false,ND,ND
mat_mul_a_fullload_bf16,32,512,256,256,bfloat16,false,false,false,ND,ND
mat_mul_a_fullload_fp32,32,512,256,256,float32,false,false,false,ND,ND
mat_mul_a_fullload_hf32,32,512,256,256,float32,false,false,true,ND,ND
mat_mul_a_fullload_weightNz,32,512,256,0,float16,false,false,false,ND,NZ
```

## 代码结构

```text
mat_mul_a_fullload/
├── mat_mul_a_fullload.cpp          # kernel 实现
├── mat_mul_a_fullload.conf         # 参数路由配置
├── mat_mul_a_fullload.csv          # CSV 测试用例
└── README.md                       # 本文档
```

构建配置在op层`examples/acl/mat_mul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/mat_mul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

| 组件 | 头文件 | 职责 |
|------|--------|------|
| Kernel | `blaze/gemm/kernel/kernel_matmul_al1_full_load.h` | AFullLoad kernel入口 |
| Block MMAD | `blaze/gemm/block/block_mmad_matmul_al1_full_load.h` | A全量加载的Block级矩阵乘 |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_basic.h` | Basic调度器 (A_FULL_LOAD_MODE) |
| Epilogue | `blaze/epilogue/block/block_epilogue_empty.h` | 空后处理 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h` | MatmulMultiBlockAFullLoad |
