# mat_mul_iterbatch_broadcast Example

## 概述

本示例演示基于Blaze框架的IterBatch-Broadcast MatMul算子在昇腾NPU上的实现。该算子在BatchMatmul广播语义基础上引入iterbatch流水线机制：多个batch被同时加载到L1缓存并在L0流水线中并行处理，通过L1/L0两级iterbatch深度提升batch维度的计算吞吐。适用于带广播语义且需要跨batch流水重叠的批量矩阵乘场景。

- **算子**: mat_mul
- **场景**: mat_mul_iterbatch_broadcast
- **算法特点**: 结合batch broadcast与iterbatch L1/L0流水线，A/B的batch维度可不同并按modulo广播；支持FP16/BF16/FP32/HF32
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_batch_matmul_iterbatch_broadcast.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[batchA, M, K]`（transA = false）或`[batchA, K, M]`（transA = true）
- 输入B shape: `[batchB, K, N]`（transB = false）或`[batchB, N, K]`（transB = true）
- 输出C shape: `[batch, M, N]`
- 数据类型：float16, bfloat16, float32
- batch广播约束：`batchA`和`batchB`可为1（触发广播）或等于`batch`；当`batchA=1`且`batch>1`时A沿batch维广播，`batchB=1`且`batch>1`时B沿batch维广播，A/B可同时广播
- iterBatchL1: L1缓存同时驻留的batch数（≥ 1）
- iterBatchL0: L0流水线并行处理的batch数（≥ 1）
- bias: 1D向量，大小必须等于n或0（无bias）

## IterBatch流水线与广播说明

IterBatch-Broadcast在BMM广播语义上叠加L1/L0两级batch流水线：

```text
标准 BMM Broadcast:  逐 batch 串行处理，每个 batch 独立完成 L1 加载 → L0 计算
IterBatch-Broadcast: 多个 batch 同时驻留 L1，在 L0 流水线中交错计算
```

**iterbatch参数**：

| 参数        | 层级      | 含义                                          |
| ----------- | --------- | --------------------------------------------- |
| iterBatchL1 | L1缓存   | 同时驻留L1的batch数，控制L1数据复用深度 |
| iterBatchL0 | L0流水线 | L0流水线并行batch数，控制计算重叠深度      |

**广播规则**（与mat_mul_bmm_broadcast一致）：

| batchA | batchB | batch | A_BC  | B_BC  | 行为                            |
| ------ | ------ | ----- | ----- | ----- | ------------------------------- |
| 1      | batch  | batch | true  | false | A广播：每个batch复用同一份A |
| batch  | 1      | batch | false | true  | B广播：每个batch复用同一份B |
| 1      | 1      | batch | true  | true  | A、B均广播                     |
| batch  | batch  | batch | false | false | 无广播（标准BMM）              |

> `A_BC` / `B_BC`为编译期模板参数，host侧根据`batchA`/`batchB`与`batch`的关系在4种组合中分派。

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=batch_mat_mul --target=mat_mul_iterbatch_broadcast
```

### 测试用例定义

测试用例定义在`mat_mul_iterbatch_broadcast.csv`中，格式如下：

```csv
casename,m,k,n,batch,batchA,batchB,iterBatchL1,iterBatchL0,bias,dtype,transA,transB,hf32
iterbatch_fp16_ab,32,16,32,8,1,8,4,1,0,float16,false,false,false
iterbatch_fp16_bb,32,16,32,8,8,1,4,1,0,float16,false,false,false
iterbatch_bf16,16,16,16,4,1,4,2,1,0,bfloat16,false,false,false
iterbatch_fp32,16,32,16,4,4,4,2,1,0,float32,false,false,false
iterbatch_hf32,16,32,16,4,4,4,2,1,0,float32,false,false,true
iterbatch_fp16_bb_l0,32,16,32,8,8,1,4,2,0,float16,false,false,false
iterbatch_fp16_ab_both,32,16,32,4,1,1,2,1,0,float16,false,false,false
iterbatch_fp16_both_l0,32,16,32,8,1,1,4,2,0,float16,false,false,false
iterbatch_bf16_bb_l0,16,16,16,4,4,1,2,2,0,bfloat16,false,false,false
iterbatch_fp32_bb_l0,16,32,16,4,4,1,2,2,0,float32,false,false,false
```

**列说明**：

| 列          | 说明                                      |
| ----------- | ----------------------------------------- |
| casename    | 用例名称                                  |
| m, k, n     | 矩阵维度                                  |
| batch       | C的batch维度大小                       |
| batchA      | A的batch维度大小（1表示广播）         |
| batchB      | B的batch维度大小（1表示广播）         |
| iterBatchL1 | L1缓存同时驻留的batch数                |
| iterBatchL0 | L0流水线并行batch数                    |
| bias        | bias向量大小，必须等于n或0（无bias） |
| dtype       | 数据类型：float16 / bfloat16 / float32    |
| transA      | A矩阵是否转置                            |
| transB      | B矩阵是否转置                            |
| hf32        | 是否启用HF32模式（仅float32有效）     |

**用例覆盖**：

| 用例类型       | 代表用例                   | 覆盖点                           |
| -------------- | -------------------------- | -------------------------------- |
| A广播         | `iterbatch_fp16_ab`      | batchA = 1, batchB = batch           |
| B广播         | `iterbatch_fp16_bb`      | batchA = batch, batchB = 1           |
| A/B双广播     | `iterbatch_fp16_ab_both` | batchA = 1, batchB = 1               |
| 无广播         | `iterbatch_fp32`         | batchA = batchB = batch              |
| L0流水线加深  | `iterbatch_fp16_bb_l0`   | iterBatchL0 = 2                    |
| L1/L0同时加深 | `iterbatch_fp16_both_l0` | iterBatchL1 = 4, iterBatchL0 = 2     |
| 全dtype       | fp16/bf16/fp32/hf32        | float16, bfloat16, float32, HF32 |

### 结果输出

执行完成后结果写入`mat_mul_iterbatch_broadcast_result.csv`。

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

mat_mul_iterbatch_broadcast支持bias功能。bias是一个2D张量，shape为`[batch, n]`，大小必须等于n或0。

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
mat_mul_iterbatch_broadcast/
├── mat_mul_iterbatch_broadcast.cpp         # kernel 实现
├── mat_mul_iterbatch_broadcast.conf        # 参数路由配置
├── mat_mul_iterbatch_broadcast.csv         # CSV 测试用例
└── README.md                               # 本文档
```

构建配置在op层`examples/acl/batch_mat_mul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/batch_mat_mul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件            | 头文件                                                          | 职责                                                 |
| --------------- | --------------------------------------------------------------- | ---------------------------------------------------- |
| Kernel          | `blaze/gemm/kernel/kernel_batch_matmul_iterbatch_broadcast.h` | 完整kernel入口（IterBatch Broadcast专用）         |
| Block MMAD      | `blaze/gemm/block/block_mmad_iterbatch_broadcast.h`           | Block级矩阵乘（含iterbatch流水）                  |
| Block Scheduler | `blaze/gemm/block/block_scheduler_iterbatch_broadcast.h`      | IterBatch调度器（L1/L0 batch流水）                 |
| Epilogue        | `blaze/epilogue/block/block_epilogue_empty.h`                 | 后处理（空）                                         |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`                         | 派发策略（`MatmulIterBatchBroadcast<A_BC, B_BC>`） |
