# mat_mul_streamk Example

## 概述

本示例演示基于Blaze框架的MatMul矩阵乘法算子在昇腾NPU上的实现。StreamK算法通过动态负载均衡策略，将矩阵乘计算任务智能分配到多个NPU核心，适用于各种形状的矩阵乘法场景。

- **算子**: mat_mul
- **场景**: mat_mul_streamk
- **算法特点**: StreamK动态负载均衡，支持FP16/BF16/FP32/HF32及Weight NZ格式
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_matmul_streamk.h`

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | ✅ |

## 使用约束

- 输入A shape: `[M, K]`（transA = false）或`[K, M]`（transA = true）
- 输入B shape: `[K, N]`（transB = false）或`[N, K]`（transB = true）
- 输出C shape: `[M, N]`
- 数据类型：float16, bfloat16, float32
- Weight NZ场景：B矩阵需使用NZ格式存储，仅支持float16/bfloat16

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=mat_mul --target=mat_mul_streamk
```

### 测试用例定义

测试用例定义在`mat_mul_streamk.csv`中，格式如下：

```csv
casename,m,k,n,bias,dtype,transA,transB,hf32,layoutA,layoutB
mat_mul_streamk_fp16,100,8192,100,100,float16,false,false,false,ND,ND
mat_mul_streamk_bf16,100,8192,100,100,bfloat16,false,false,false,ND,ND
mat_mul_streamk_fp32,100,8192,100,100,float32,false,false,false,ND,ND
mat_mul_streamk_hf32,100,8192,100,100,float32,false,false,true,ND,ND
mat_mul_streamk_weightNz,100,8192,100,0,float16,false,false,false,ND,NZ
```

**列说明**：

| 列 | 说明 |
|----|------|
| casename | 用例名称 |
| m, k, n | 矩阵维度 |
| bias | bias向量大小，必须等于n或0（无bias） |
| dtype | 数据类型：float16 / bfloat16 / float32 |
| transA | A矩阵是否转置 |
| transB | B矩阵是否转置 |
| hf32 | 是否启用HF32模式（仅float32有效） |
| layoutA, layoutB | 输入格式：`ND,ND`或`ND,NZ` |

### layout说明

- `layoutA=ND, layoutB=ND`：标准matmul，A和B均为ND格式
- `layoutA=ND, layoutB=NZ`：weightNz场景，A为ND格式，B为NZ格式（由C++端自动转换）

### 结果输出

执行完成后结果写入`mat_mul_streamk_result.csv`。

## 数据与校验

### 输入数据

由`../scripts/gen_data.py`生成：

- `input/input_a.bin`: A矩阵
- `input/input_b.bin`: B矩阵
- `input/bias.bin`: bias向量（bias > 0时生成）
- `output/cpu_output.bin`: CPU参考结果

### 输出数据

- `output/npu_out.bin`: NPU计算结果

### 验证标准

由`../scripts/verify_result.py`执行：

| dtype | ratio_tol | error_ratio_tol |
|-------|-----------|-----------------|
| float16 | 5e-3 | 5e-3 |
| bfloat16 | 5e-3 | 5e-3 |
| float32 | 1e-4 | 1e-4 |
| hf32 | 1e-3 | 1e-3 |

- 超差比例 < error_ratio_tol

## Bias支持

mat_mul_streamk支持bias功能。bias是一个1D向量，大小必须等于n或0。

**数据流**：

1. `gen_data.py`生成`input/bias.bin`（n个元素）
2. `gen_data.py`生成`output/cpu_output.bin`（已包含bias：`C = A @ B + bias`）
3. C++ kernel读取`input/bias.bin`，在计算时应用bias
4. `verify_result.py`比较NPU输出和CPU golden（两者都已包含bias）

**约束**：

- bias必须等于n或0（无bias）
- bias数据类型与dtype一致

## weightNz场景

weightNz场景表示weight矩阵（B矩阵）使用NZ格式存储，优化NPU内存访问模式。

**格式说明**：

- A矩阵：ND格式 [M, K]
- B矩阵：NZ格式（16x16分块存储）
- C矩阵：ND格式 [M, N]

**Layout对应关系**：

- `(ND,ND)`格式：
  - transB = true → B使用dn_ext_layout_ptn
  - transB = false → B使用nd_ext_layout_ptn
- `(ND,NZ)`格式（weightNz场景）：
  - transB = true → B使用zn_layout_ptn
  - transB = false → B使用nz_layout_ptn

**数据流**：

1. `gen_data.py`生成标准ND格式的`input_b.bin`
2. C++端读取后，自动转换为NZ格式
3. Kernel根据transB选择对应的NZ Layout（zn_layout_ptn或nz_layout_ptn）

**约束**：

- layoutB必须为`NZ`
- 仅支持float16/bfloat16

## 代码结构

```text
mat_mul_streamk/
├── mat_mul_streamk.cpp              # kernel 实现
├── mat_mul_streamk.conf             # 参数路由配置
├── mat_mul_streamk.csv              # CSV 测试用例
└── README.md                        # 本文档
```

构建配置在op层`examples/acl/mat_mul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/mat_mul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件 | 头文件 | 职责 |
|------|--------|------|
| Kernel | `blaze/gemm/kernel/kernel_matmul_streamk.h` | 完整kernel入口 |
| Block MMAD | `blaze/gemm/block/block_mmad_matmul_streamk.h` | Block级矩阵乘 |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_streamk.h` | StreamK调度器 |
| Epilogue | `blaze/epilogue/block/block_epilogue_matmul_streamk.h` | 后处理 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h` | 派发策略 |
