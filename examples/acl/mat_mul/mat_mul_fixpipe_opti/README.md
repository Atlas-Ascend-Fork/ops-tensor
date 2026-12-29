# mat_mul_fixpipe_opti Example

## 概述

本示例演示基于Blaze框架的MatMul Fixpipe优化（非全载）在昇腾NPU上的实现。Fixpipe模式将L0C输出通过fixpipe搬运到UB，再经AIV搬出到GM，支持AIC/AIV跨核同步。

- **算子**: mat_mul
- **场景**: mat_mul_fixpipe_opti
- **算法特点**: A/B均流水线加载，L0C→UB→GM的fixpipe输出路径，AIC/AIV跨核同步
- **参考实现**: 基于Blaze框架`blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[M, K]`
- 输入B shape: `[K, N]`
- 输出C shape: `[M, N]`
- 数据类型：float16, bfloat16, float32
- A和B均通过l1Stages流水线缓冲加载

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=mat_mul --target=mat_mul_fixpipe_opti
```

### 测试用例定义

测试用例定义在`mat_mul_fixpipe_opti.csv`中，格式如下：

```csv
casename,m,k,n,bias,dtype,transA,transB,hf32,layoutA,layoutB
mat_mul_fixpipe_fp16,512,256,64,64,float16,false,false,false,ND,ND
mat_mul_fixpipe_bf16,512,256,64,64,bfloat16,false,false,false,ND,ND
mat_mul_fixpipe_fp32,256,128,32,32,float32,false,false,false,ND,ND
mat_mul_fixpipe_hf32,256,128,32,32,float32,false,false,true,ND,ND
mat_mul_fixpipe_weightNz,512,256,64,0,float16,false,false,false,ND,NZ
```

**列说明**：

| 列       | 说明                                 |
| -------- | ------------------------------------ |
| casename | 用例名称                             |
| m, k, n  | 矩阵维度                             |
| dtype    | 数据类型：float16/ bfloat16/ float32 |

### 结果输出

执行完成后结果写入`mat_mul_fixpipe_opti_result.csv`。

## 数据与校验

### 输入数据

由`../scripts/gen_data.py`生成：

- `input/input_a.bin`: A矩阵
- `input/input_b.bin`: B矩阵
- `output/cpu_output.bin`: CPU参考结果

### 输出数据

- `output/npu_out.bin`: NPU计算结果

### 验证标准

由`../scripts/verify_result.py`执行：

| dtype   | ratio_tol | error_ratio_tol |
| ------- | --------- | --------------- |
| float16 | 5e-3      | 5e-3            |
| float32 | 1e-4      | 1e-4            |

- 超差比例 < error_ratio_tol

## 代码结构

```text
mat_mul_fixpipe_opti/
├── mat_mul_fixpipe_opti.cpp        # kernel 实现
├── mat_mul_fixpipe_opti.conf       # 参数路由配置
├── mat_mul_fixpipe_opti.csv        # CSV 测试用例
└── README.md                       # 本文档
```

构建配置在op层`examples/acl/mat_mul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/mat_mul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件            | 头文件                                                | 职责                      |
| --------------- | ----------------------------------------------------- | ------------------------- |
| Kernel          | `blaze/gemm/kernel/kernel_matmul_fixpipe_opti.h`    | 完整kernel入口          |
| Block MMAD      | `blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h` | Block级矩阵乘（fixpipe） |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_basic.h`   | 基础调度器                |
| Epilogue        | `blaze/epilogue/block/block_epilogue_fixpipe.h`     | Fixpipe后处理            |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`               | 派发策略                  |

## Fixpipe算法说明

Fixpipe优化模式将L0C计算结果通过fixpipe路径搬出：

- A和B均通过l1Stages流水线从GM加载到L1
- L0C结果通过`CopyL0C2UB`搬移到UB
- UB数据由AIV核通过fixpipe搬出到GM
- AIC/AIV通过CrossCore同步标志协调搬出时序
