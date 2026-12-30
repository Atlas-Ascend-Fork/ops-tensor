# tqbmm_fixpipe_quant Example

## 概述

本示例演示基于Blaze框架的Transpose HIFP8量化Batch MatMul算子在昇腾NPU上的实现。本样例对A、B矩阵使用HIFP8（hifloat8）量化，B侧携带uint64 per-channel Scale，通过fixpipe在Cube侧完成反量化，支持Transpose场景。

- **算子**: transpose_quant_batch_mat_mul
- **场景**: tqbmm_fixpipe_quant（HIFP8）
- **算法特点**: A/B双侧HIFP8量化（hifloat8），x2Scale为uint64 per-channel编码，AIC-only fixpipe dequant
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_tqbmm.h` + `blaze/gemm/block/block_mmad_a8w8_fixpipe_quant.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[M, Batch, K]`（perm_x1 =[1,0,2]，M轴非连续）
- 输入B shape: `[Batch, K, N]`（transB = false）
- 输出C shape: `[M, Batch, N]`
- A/B dtype: hifloat8（A和B必须为相同类型）
- C dtype: float16, bfloat16
- x2Scale shape: `[N]`，dtype为uint64（per-channel，编码格式为fixpipe 64-bit scale）
- x1Scale: 可选，per-tensor float32 scale（本示例中为None）
- 当前示例与 CSV 仅支持不转置（transA=false、transB=false）；`gen_data.py` 只按 `[M, Batch, K]` / `[Batch, K, N]` 生成输入和参考结果

## CSV驱动测试

### 执行方式

本样例目录下不包含独立的运行脚本，统一使用`examples/acl/common/run.sh`入口执行，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=transpose_quant_batch_matmul --target=tqbmm_fixpipe_quant
```

如需仅运行部分用例，可通过`--ti`指定用例索引：

```bash
bash examples/acl/common/run.sh --ops=transpose_quant_batch_matmul --target=tqbmm_fixpipe_quant --ti=0-1
```

### 测试用例定义

测试用例定义在`tqbmm_fixpipe_quant.csv`中，格式如下：

```csv
casename,m,k,n,batch,dtype,c_dtype,transB,base_m,base_n,base_k,tile_k_al1,tile_k_bl1,l1_buffers,db_l0c
tqbmm_hifp8_64_128_64_1_fp16,64,128,64,1,hifp8,float16,false,64,64,64,128,128,2,1
tqbmm_hifp8_64_128_128_2_bf16,64,128,128,2,hifp8,bfloat16,false,64,128,64,128,128,2,1
```

**列说明**：

| 列                     | 说明                                      |
| ---------------------- | ----------------------------------------- |
| casename               | 用例名称                                  |
| m, k, n                | 矩阵维度                                  |
| batch                  | batch维度                                |
| dtype                  | 量化dtype（固定为hifp8）                |
| c_dtype                | 输出dtype（float16 / bfloat16）          |
| transB                 | B矩阵是否转置                            |
| base_m, base_n, base_k | L0 tile shape                             |
| tile_k_al1             | L1 A矩阵K方向tile大小                |
| tile_k_bl1             | L1 B矩阵K方向tile大小                |
| l1_buffers             | L1 buffer数                              |
| db_l0c                 | L0C double buffer开关（1 = 关，2 = 开）      |

### 结果输出

执行完成后结果写入`tqbmm_fixpipe_quant_result.csv`。

## 数据与校验

### 输入数据

由`examples/acl/transpose_quant_batch_matmul/scripts/gen_data.py`生成（`--dtype=hifp8`，固定随机种子20260803；HIFP8输入使用`rng.integers(8, 30)`生成有限随机编码并按hifloat8解码）：

- `input/input_a.bin`: A矩阵（hifloat8，有限随机编码，每元素1字节）
- `input/input_b.bin`: B矩阵（hifloat8，有限随机编码，每元素1字节）
- `input/scale.bin`: x2Scale（uint64 per-channel，随机非1值∈[0.01, 2]；FP32 scale清除低13位后编码为`(bits & 0xFFFFE000) | (1 << 46)`）
- `input/initial_c.bin`: 初始化C（全零）
- `input/golden_c.bin`: 参考输出（与`c_dtype`一致）

依赖：`gen_data.py`需要`numpy`和`ml_dtypes`，hifp8分支按需导入`en_dtypes.hifloat8`。

### 输出数据

- `output/npu_out.bin`: NPU计算结果

### 验证标准

由`examples/acl/transpose_quant_batch_matmul/scripts/verify_result.py`执行：先校验输出尺寸与有限性，再读取`golden_c.bin`按两级标准比较（float16/bfloat16：相对误差`abs_diff / |golden| > 0.1`元素数必须为0；绝对误差`abs_diff > 1e-3`元素比例不超过`1e-3`），度量写入`verify_metrics.json`。

## 覆盖的场景

| 场景维度     | 用例                           |
| ------------ | ------------------------------ |
| A/B dtype    | hifloat8                       |
| C dtype      | float16, bfloat16             |
| Batch        | 1, 2, 4                        |
| K            | 128, 256, 512                  |
| 转置         | 仅支持 transA=false、transB=false |

## 代码结构

```text
tqbmm_fixpipe_quant/
├── tqbmm_fixpipe_quant.cpp       # kernel 实现
├── tqbmm_fixpipe_quant.conf      # 参数路由配置
├── tqbmm_fixpipe_quant.csv       # CSV 测试用例
└── README.md                     # 本文档
```

构建配置在op层`examples/acl/transpose_quant_batch_matmul/CMakeLists.txt`中统一管理；运行统一通过`examples/acl/common/run.sh`调度。数据生成和精度校验由`examples/acl/transpose_quant_batch_matmul/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件            | 头文件                                                   | 职责                              |
| --------------- | -------------------------------------------------------- | --------------------------------- |
| Kernel          | `blaze/gemm/kernel/kernel_tqbmm.h`        | Transpose HIFP8 fixpipe quant BMM |
| Block MMAD      | `blaze/gemm/block/block_mmad_a8w8_fixpipe_quant.h`      | Block级fixpipe dequant矩阵乘   |
| Block Scheduler | `blaze/gemm/block/block_scheduler_qbmm.h`               | QBMM V3调度器                    |
| Epilogue        | `blaze/epilogue/block/block_epilogue_empty.h`           | 空epilogue（dequant在fixpipe） |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`                   | MatmulWithScaleFixpipeQuant策略  |

## 与tqbmm_mx的区别

| 项目              | tqbmm_mx                         | tqbmm_fixpipe_quant             |
| ----------------- | -------------------------------- | ------------------------------- |
| A/B dtype         | fp8_e4m3 / fp4_e2m1              | hifloat8                        |
| Scale类型        | E8M0（MX分组量化）              | uint64（per-channel fixpipe）   |
| Scale shape       | [M, B, scaleK] / [B, scaleK, N]（scale_b 物理按 C0=2 交错） | [N]                             |
| 计算模式          | AIC-only                         | AIC-only                        |
| 反量化位置        | Cube MMAD内联                   | Cube fixpipe                    |
| ScheduleType      | KernelMmadMultiBlockTQBMM        | KernelMmadMultiBlockTQBMMFixpipeQuant |
| Dispatch Policy   | MatmulWithScaleMx               | MatmulWithScaleFixpipeQuant     |
