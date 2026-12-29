# transpose_batch_mat_mul_basic Example

## 概述

本示例演示基于Blaze框架的TransposeBatchMatMul算子在昇腾NPU上的实现。该算子执行批量矩阵乘法，输出C默认以转置batch方式存储（`[m, batch, n]`），也支持`bmn_output=true`输出`[batch, m, n]`，输入A可选转置batch存储（`[m, batch, k]`）。

- **算子**: transpose_batch_mat_mul
- **场景**: transpose_batch_mat_mul_basic
- **算法特点**: 支持batch维度，C默认转置batch存储，支持BMN输出及可选FP32 bias，A可选转置batch存储
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_matmul_basic.h`

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | ✅ |

## 使用约束

- 输入A shape:
  - 标准batch: `[batch, m, k]`（transBatchA = false）
  - 转置batch: `[m, batch, k]`（transBatchA = true）
- 输入B shape: `[batch, k, n]`
- 输出C shape: 默认`[m, batch, n]`；`bmn_output=true`时为`[batch, m, n]`
- 数据类型：float16, bfloat16, float32
- bias: 可选的共享列FP32 bias，shape为`(n,)`，由Block MMAD融合计算

## 数据布局说明

TransposeBatchMatMul的核心特点是C矩阵以转置batch方式存储：

```text
标准 BatchMatMul:  C[batch, m, n]  → batch 在最外层
TransposeBatchMatMul: C[m, batch, n]  → batch 在中间层（转置）
```

**A矩阵布局**:

- `transBatchA=false`: A物理存储为`[batch, m, k]`（标准batch布局）
- `transBatchA=true`: A物理存储为`[m, batch, k]`（转置batch布局）

**C矩阵布局**:

- C默认物理存储为`[m, batch, n]`；`bmn_output=true`时为`[batch, m, n]`

**计算公式**:

```text
C[m, b, n] = Σ_k A_logical[b, m, k] × B[b, k, n]
```

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=transpose_batch_mat_mul --target=transpose_batch_mat_mul_basic
```

### 测试用例定义

测试用例定义在`transpose_batch_mat_mul_basic.csv`中，格式如下：

```csv
casename,m,k,n,batch,dtype,trans_batch_a,hf32,bmn_output,bias
tbmm_basic_fp16_batch2,128,128,128,2,float16,false,false,false,false
tbmm_basic_bf16_batch4,128,128,128,4,bfloat16,false,false,false,false
tbmm_basic_fp32_batch2,128,128,128,2,float32,false,false,false,false
tbmm_basic_fp16_trans_batch_a,128,128,128,2,float16,true,false,false,false
tbmm_basic_bf16_trans_batch_a,128,128,128,4,bfloat16,true,false,false,false
tbmm_basic_fp32_trans_batch_a,128,128,128,2,float32,true,false,false,false
tbmm_basic_fp32_hf32,128,128,128,2,float32,false,true,false,false
tbmm_basic_fp16_bmn_bias,32,64,16,3,float16,true,false,true,true
tbmm_basic_bf16_mbn_fp32_bias,32,64,16,3,bfloat16,true,false,false,true
tbmm_basic_fp32_bmn_bias,17,32,16,3,float32,false,false,true,true
```

**列说明**：

| 列 | 说明 |
|----|------|
| casename | 用例名称 |
| m, k, n | 矩阵维度 |
| batch | batch维度大小 |
| dtype | 数据类型：float16 / bfloat16 / float32 |
| trans_batch_a | A矩阵是否使用转置batch布局 |
| hf32 | 是否启用HF32模式（仅float32有效） |
| bmn_output | 是否输出BMN，默认false |
| bias | 是否添加共享列FP32 bias，默认false |

### 结果输出

执行完成后结果写入`transpose_batch_mat_mul_basic_result.csv`。

## 数据与校验

### 输入数据

由`../scripts/gen_data.py`生成：

- `input/input_a.bin`: A矩阵（布局取决于transBatchA）
- `input/input_b.bin`: B矩阵`[batch, k, n]`
- `input/input_bias.bin`: 可选FP32列bias
- `output/cpu_output.bin`: CPU参考结果，布局由bmn_output决定

### 输出数据

- `output/npu_out.bin`: NPU计算结果，布局与CPU参考结果一致

### 验证标准

由`../scripts/verify_result.py`执行：

| dtype | ratio_tol |
|-------|-----------|
| float16 | 5e-3 |
| bfloat16 | 5e-3 |
| float32 | 1e-4 |
| hf32 | 1e-3 |

## 代码结构

```text
transpose_batch_mat_mul_basic/
├── transpose_batch_mat_mul_basic.cpp           # kernel 实现
├── transpose_batch_mat_mul_basic.conf          # 参数路由配置
├── transpose_batch_mat_mul_basic.csv           # CSV 测试用例
└── README.md                                   # 本文档
```

构建配置在op层`examples/acl/transpose_batch_mat_mul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/transpose_batch_mat_mul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件 | 头文件 | 职责 |
|------|--------|------|
| Kernel | `blaze/gemm/kernel/kernel_matmul_basic.h` | MatMul通用kernel入口 |
| Block MMAD | `blaze/gemm/block/block_mmad_matmul_basic.h` | Block级矩阵乘 |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_basic.h` | 基础调度器 |
| Epilogue | `blaze/epilogue/block/block_epilogue_empty.h` | 后处理（空） |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h` | 派发策略（KernelMmadMultiBlockBasic） |
