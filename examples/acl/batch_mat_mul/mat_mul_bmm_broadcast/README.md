# mat_mul_bmm_broadcast Example

## 概述

本示例演示基于Blaze框架的BatchMatmul Broadcast算子在昇腾NPU上的实现。该算子执行批量矩阵乘法，支持A和B具有不同的batch维度，通过广播机制将输入扩展到C的batch维度，适用于带广播语义的批量矩阵乘场景。

- **算子**: mat_mul
- **场景**: mat_mul_bmm_broadcast
- **算法特点**: Per-tile batch broadcast，A/B的batch维度可不同，按modulo算法广播到C batch；支持FP16/BF16/FP32/HF32
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_batch_matmul_broadcast.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[batchA, M, K]`（transA = false）或`[batchA, K, M]`（transA = true）
- 输入B shape: `[batchB, K, N]`（transB = false）或`[batchB, N, K]`（transB = true）
- 输出C shape: `[batch, M, N]`
- 数据类型：float16, bfloat16, float32
- batch广播约束：`batchA`和`batchB`可为1（触发广播）或等于`batch`；当`batchA=1`且`batch>1`时A沿batch维广播，`batchB=1`且`batch>1`时B沿batch维广播
- bias: 1D向量，大小必须等于n或0（无bias）

## Batch Broadcast说明

BatchMatmul Broadcast的核心特点是A和B的batch维度可以不同，通过取模广播对齐到C的batch维度：

```text
标准 BatchMatMul:    batchA == batchB == batch（三者必须相等）
BMM Broadcast:       batchA、batchB 可独立取 1 或 batch，按 modulo 广播
```

**广播规则**：

| batchA | batchB | batch | 行为                                              |
| ------ | ------ | ----- | ------------------------------------------------- |
| 1      | batch  | batch | A广播：每个batch复用同一份A                   |
| batch  | 1      | batch | B广播：每个batch复用同一份B                   |
| 1      | 1      | batch | A、B均广播（退化为单次matmul复制到所有batch） |
| batch  | batch  | batch | 无广播（标准BMM）                                |

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=batch_mat_mul --target=mat_mul_bmm_broadcast
```

### 测试用例定义

测试用例定义在`mat_mul_bmm_broadcast.csv`中，格式如下：

```csv
casename,m,k,n,batch,batchA,batchB,bias,dtype,transA,transB,hf32
bmm_broadcast_fp16_ab,64,128,64,4,1,4,0,float16,false,false,false
bmm_broadcast_fp16_bb,64,128,64,4,4,1,0,float16,false,false,false
bmm_broadcast_bf16,32,64,32,8,1,8,0,bfloat16,false,false,false
bmm_broadcast_fp32,32,64,32,4,4,4,0,float32,false,false,false
bmm_broadcast_hf32,32,64,32,4,4,4,0,float32,false,false,true
```

**列说明**：

| 列       | 说明                                      |
| -------- | ----------------------------------------- |
| casename | 用例名称                                  |
| m, k, n  | 矩阵维度                                  |
| batch    | C的batch维度大小                       |
| batchA   | A的batch维度大小（1表示广播）         |
| batchB   | B的batch维度大小（1表示广播）         |
| bias     | bias向量大小，必须等于n或0（无bias） |
| dtype    | 数据类型：float16 / bfloat16 / float32    |
| transA   | A矩阵是否转置                            |
| transB   | B矩阵是否转置                            |
| hf32     | 是否启用HF32模式（仅float32有效）     |

### 结果输出

执行完成后结果写入`mat_mul_bmm_broadcast_result.csv`。

## 数据与校验

### 输入数据

由`../scripts/gen_data.py`生成：

- `input/input_a.bin`: A矩阵`[batchA, M, K]`（或转置布局）
- `input/input_b.bin`: B矩阵`[batchB, K, N]`（或转置布局）
- `input/bias.bin`: bias向量（bias > 0时生成，shape为`[batch, n]`）
- `output/cpu_output.bin`: CPU参考结果`[batch, M, N]`（已包含广播计算和bias）

### 输出数据

- `output/npu_out.bin`: NPU计算结果`[batch, M, N]`

### 验证标准

由`../scripts/verify_result.py`执行，采用混合容差策略（per-element阈值 + 超差比例阈值，二者均为`ratio_tol`）：

| dtype    | ratio_tol |
| -------- | --------- |
| float16  | 5e-3      |
| bfloat16 | 5e-3      |
| float32  | 1e-4      |
| hf32     | 1e-3      |

- float16/bfloat16：per-element绝对误差阈值
- float32：per-element相对误差阈值（`|golden - npu| / max(|golden|, |npu|)`）
- 通过条件：超差元素比例`error_ratio <= ratio_tol`

## Bias支持

mat_mul_bmm_broadcast支持bias功能。bias是一个2D张量，shape为`[batch, n]`，大小必须等于n或0。

**数据流**：

1. `gen_data.py`生成`input/bias.bin`（`batch × n`个元素）
2. `gen_data.py`生成`output/cpu_output.bin`（已包含bias：`C = A @ B + bias`）
3. C++ kernel读取`input/bias.bin`，在计算时应用bias
4. `verify_result.py`比较NPU输出和CPU golden（两者都已包含bias）

**约束**：

- bias必须等于n或0（无bias）
- bias数据类型与dtype一致

## 代码结构

```text
mat_mul_bmm_broadcast/
├── mat_mul_bmm_broadcast.cpp              # kernel 实现
├── mat_mul_bmm_broadcast.conf             # 参数路由配置
├── mat_mul_bmm_broadcast.csv              # CSV 测试用例
└── README.md                              # 本文档
```

构建配置在op层`examples/acl/batch_mat_mul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/batch_mat_mul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件            | 头文件                                                | 职责                                                                         |
| --------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------- |
| Kernel          | `blaze/gemm/kernel/kernel_batch_matmul_broadcast.h` | 完整kernel入口（BMM Broadcast专用）                                       |
| Block MMAD      | `blaze/gemm/block/block_mmad_matmul_basic.h`        | Block级矩阵乘                                                               |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_basic.h`   | 基础调度器                                                                   |
| Epilogue        | `blaze/epilogue/block/block_epilogue_empty.h`       | 后处理（空）                                                                 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`               | 派发策略（`MatmulMultiBlockBasic` + `KernelMmadMultiBlockBmmBroadcast`） |
