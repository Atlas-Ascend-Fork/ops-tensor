# tqbmm_mx Example

## 概述

本示例演示基于Blaze框架的Transpose MX量化Batch MatMul算子在昇腾NPU上的实现。本样例对A、B矩阵进行MX量化（mxFP8/mxFP4激活 × mxFP8/mxFP4权重），两侧各携带独立的E8M0 MX Scale，并支持Transpose场景。

- **算子**: transpose_quant_batch_matmul
- **场景**: tqbmm_mx
- **算法特点**: A/B双侧MX量化，仅支持mxFP8（fp8_e4m3）和mxFP4（fp4_e2m1），支持Transpose Batch
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_tqbmm.h` + `blaze/gemm/block/block_mmad_qbmm_mx.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[M, Batch, K]`（transA = false）
- 输入B shape: `[Batch, K, N]`（transB = false）
- 输出C shape: `[M, Batch, N]`
- A/B dtype: fp8_e4m3, fp4_e2m1（A和B必须为相同类型）
- C dtype: float16, bfloat16
- ScaleA shape: `[M, Batch, scaleK]`，ScaleB shape: `[Batch, scaleK, N]`，`scaleK = ceil(K/64) * 2`
- 当前示例与 CSV 仅支持不转置（transA=false、transB=false）；`gen_data.py` 只按 `[M, Batch, K]` / `[Batch, K, N]` 生成输入和参考结果

## CSV驱动测试

### 执行方式

本样例目录下不包含独立的运行脚本，统一使用`examples/acl/common/run.sh`入口执行，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=transpose_quant_batch_matmul --target=tqbmm_mx
```

如需仅运行部分用例，可通过`--ti`指定用例索引：

```bash
bash examples/acl/common/run.sh --ops=transpose_quant_batch_matmul --target=tqbmm_mx --ti=0-3
```

### 测试用例定义

测试用例定义在`tqbmm_mx.csv`中，格式如下：

```csv
casename,m,k,n,batch,a_dtype,b_dtype,c_dtype,transA,transB,format,base_m,base_n,base_k,tile_k_l1,scale_k_l1,l1_buffers,db_l0c,a_full_load
tqbmm_mx_32_512_128_4_fp8_bf16,32,512,128,4,fp8_e4m3,fp8_e4m3,bfloat16,false,false,"(ND,ND)",32,128,64,128,128,2,1,false
tqbmm_mx_64_1024_256_2_fp4_f16,64,1024,256,2,fp4_e2m1,fp4_e2m1,float16,false,false,"(ND,ND)",64,256,64,256,256,2,1,false
```

**列说明**：

| 列                     | 说明                                 |
| ---------------------- | ------------------------------------ |
| casename               | 用例名称                             |
| m, k, n                | 矩阵维度                             |
| batch                  | batch维度                           |
| a_dtype, b_dtype       | A/B量化dtype（必须相同）           |
| c_dtype                | 输出dtype                           |
| transA, transB         | A/B矩阵是否转置                     |
| format                 | 输入格式：(ND,ND)                    |
| base_m, base_n, base_k | L0 tile shape                        |
| tile_k_l1              | L1 K方向tile大小                  |
| scale_k_l1             | L1 scaleK窗口（K元素单位，等于tile_k_l1，非scale元素个数） |
| l1_buffers             | L1 buffer数                         |
| db_l0c                 | L0C double buffer开关（1 = 关，2 = 开） |
| a_full_load            | A全载到L1（true/false）            |

### 结果输出

执行完成后结果写入`tqbmm_mx_result.csv`。

## 数据与校验

### 输入数据

由`examples/acl/transpose_quant_batch_matmul/scripts/gen_data.py`生成（fp8_e4m3取值`{0.5, 1, -1, 2}`，fp4_e2m1为0~15，固定随机种子20260727；E8M0 scale按指数`(i+j)%4-1`生成0.5/1/2/4非全1值，每32个K元素对应一个scale）：

- `input/input_a.bin`: A矩阵（FP8或打包FP4）
- `input/input_b.bin`: B矩阵（FP8或打包FP4）
- `input/scale_a.bin`: ScaleA（E8M0，非全1，`[M, Batch, scaleK]`）
- `input/scale_b.bin`: ScaleB（E8M0，非全1，逻辑`[Batch, scaleK, N]`，按C0=2交错排列为`[Batch, scaleK/2, N, 2]`）
- `input/initial_c.bin`: 初始化C（全零）
- `input/golden_c.bin`: 参考输出（与`c_dtype`一致）

依赖：`gen_data.py`需要`numpy`和`ml_dtypes`，hifp8分支按需导入`en_dtypes.hifloat8`。

### 输出数据

- `output/npu_out.bin`: NPU计算结果

### 验证标准

由`examples/acl/transpose_quant_batch_matmul/scripts/verify_result.py`执行：先校验输出尺寸与有限性，再读取`golden_c.bin`按容差比例比较（float16/bfloat16：`abs_diff > 1e-3`元素比例不超过`1e-3`），度量写入`verify_metrics.json`。

## 覆盖的场景

| 场景维度  | 用例                             |
| --------- | -------------------------------- |
| A/B dtype | mxFP8(fp8_e4m3), mxFP4(fp4_e2m1) |
| C dtype   | float16, bfloat16                |
| Batch     | 2, 4, 8, 16                      |
| 转置      | 仅支持 transA=false、transB=false |

## 代码结构

```text
tqbmm_mx/
├── tqbmm_mx.cpp       # kernel 实现
├── tqbmm_mx.conf      # 参数路由配置
├── tqbmm_mx.csv       # CSV 测试用例
└── README.md          # 本文档
```

构建配置在op层`examples/acl/transpose_quant_batch_matmul/CMakeLists.txt`中统一管理；运行统一通过`examples/acl/common/run.sh`调度（本目录下不含独立运行脚本）。数据生成和精度校验由`examples/acl/transpose_quant_batch_matmul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件            | 头文件                                          | 职责                            |
| --------------- | ----------------------------------------------- | ------------------------------- |
| Kernel          | `blaze/gemm/kernel/kernel_tqbmm.h`         | Transpose MX quant batch matmul |
| Block MMAD      | `blaze/gemm/block/block_mmad_qbmm_mx.h`       | Block级MX矩阵乘              |
| Block Scheduler | `blaze/gemm/block/block_scheduler_qbmm.h`     | QBMM V3调度器                  |
| Epilogue        | `blaze/epilogue/block/block_epilogue_empty.h` | 空epilogue                     |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`         | MatmulWithScaleMx派发策略      |
