# weight_quant_batch_matmul_mx_swat Example

## 概述

本示例演示基于Blaze框架的Weight Quant Batch MatMul MX算子在昇腾NPU上的实现。该算子使用
FP8 E4M3激活、打包的FP4 E2M1权重和E8M0 MX Scale完成矩阵乘，并输出FP16结果。

- **算子**: weight_quant_batch_matmul_mx
- **场景**: weight_quant_batch_matmul_mx_swat
- **算法特点**: 支持Weight ND和Weight NZ布局、ScaleB ND/NZ，以及可选的FP16 Bias
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_matmul_mix_weight_prologue.h`

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | 支持 |

## 使用约束

- 输入A shape: `[M, K]`，数据类型为FP8 E4M3
- 输入B逻辑shape: `[K, N]`，数据类型为打包的FP4 E2M1
- 输出C shape: `[M, N]`，数据类型为FP16
- Scale A逻辑shape: `[M, align(K, 64) / 32]`，数据类型为E8M0
- Scale B逻辑shape: `[align(K, 64) / 32, N]`，数据类型为E8M0
- M、N必须为正数，K必须为8的倍数
- Weight NZ场景的N必须为8的倍数
- bias大小必须为N或0（无bias）
- 数据生成和Golden校验依赖`numpy`和`ml_dtypes`

## 数据布局说明

Weight ND场景按照逻辑`[N, K]`排列权重，并沿K方向将相邻两个FP4编码打包为一个字节。

Weight NZ场景先将K、N分别补齐到32、16的倍数，再转换为NZ分形布局并打包FP4编码：

```text
Weight ND: [N, K / 2]
Weight NZ: [align(K, 32) / 32, align(N, 16) / 16, 16, 16]
```

Scale A按M行存储；Scale B的原始字节按N优先存储，对应kernel使用的ScaleBDN布局。计算结果C
按照`[M, N]`的ND布局存储。

CSV的`layout`字段控制Weight与ScaleB的组合：

- `ND`：Weight ND + ScaleB ND
- `NZ`：Weight NZ + ScaleB ND
- `NZ:scale_nd`：Weight NZ + ScaleB ND，显式指定scale布局
- `NZ:scale_nz`：Weight NZ + ScaleB NZ

## CSV驱动测试

### 执行方式

安装Python依赖并初始化CANN环境后，通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
source /path/to/cann/set_env.sh
bash examples/acl/common/run.sh --ops=weight_quant_batch_matmul_mx --target=weight_quant_batch_matmul_mx_swat
```

仅编译或复用已有构建结果：

```bash
bash examples/acl/common/run.sh --ops=weight_quant_batch_matmul_mx --target=weight_quant_batch_matmul_mx_swat --build-only
bash examples/acl/common/run.sh --ops=weight_quant_batch_matmul_mx --target=weight_quant_batch_matmul_mx_swat --skip-build
```

### 测试用例定义

本例使用统一BlockMmad的`MatmulWithWeightQuantMx`策略：按host tiling固定K分块，ScaleB由AIC
从GM搬运。GMM使用同一实现的动态K策略与AIV ScaleB producer，见
[统一BlockMmad文档](../../../../docs/API/gemm/block/block_mmad_weight_prologue_mx.md)。

QBMM从tiling填写`l1TileShape`、`l0TileShape`、`l1BufferNum`和`hasBias`，
以`BlockMmad(params.mmadParams)`创建实例，再调用固定K的四Tensor接口
`blockMmad(tensorA, tensorScaleA, tensorScaleB, tensorC)`。
AIV转换B和可选bias后写入共享L1，AIC搬运A、ScaleA、ScaleB并执行MMAD。
固定K路径中A与B按同一个L1 K块推进；GMM由Kernel传入ka/kb/k0，用独立ka/kb窗口复用A。

测试用例定义在`weight_quant_batch_matmul_mx_swat.csv`中，格式如下：

```csv
casename,m,k,n,bias,layout,base_m,base_n,base_k,tile_k_l1,scale_k_l1,k_bub,n_bub,l1_buffers,block_num
ND_multik_tail_n,32,128,40,0,ND,32,32,64,64,64,64,32,2,1
NZ_multik_tail_n_bias,32,128,40,40,NZ,32,32,64,64,64,64,32,2,1
NZ_scale_nd,32,128,40,0,NZ:scale_nd,32,32,64,64,64,64,32,2,1
NZ_scale_nz,32,128,40,0,NZ:scale_nz,32,32,64,64,64,64,32,2,1
NZ_scale_nz_bias,32,128,40,40,NZ:scale_nz,32,32,64,64,64,64,32,2,1
NZ_scale_nz_multik,32,192,40,0,NZ:scale_nz,32,32,64,128,128,64,32,2,1
```

**列说明**：

| 列 | 说明 |
|----|------|
| casename | 用例名称 |
| m, k, n | 矩阵维度 |
| bias | bias元素数量，必须为n或0 |
| layout | 权重与ScaleB布局：ND / NZ / NZ:scale_nd / NZ:scale_nz |
| base_m, base_n, base_k | Cube基础分块大小 |
| tile_k_l1 | L1中K方向的Tile大小 |
| scale_k_l1 | L1中Scale K方向的Tile大小 |
| k_bub, n_bub | BUB中K、N方向的分块大小 |
| l1_buffers | L1 Buffer数量 |
| block_num | 启动的NPU Block数量 |

### 结果输出

执行完成后结果写入`weight_quant_batch_matmul_mx_swat_result.csv`。

## 数据与校验

### 输入数据

由`examples/acl/weight_quant_batch_matmul_mx/scripts/gen_data.py`在`data/<casename>/`下生成：

- `input_a.bin`: FP8 E4M3激活矩阵
- `input_b.bin`: 打包的FP4 E2M1权重矩阵
- `scale_a.bin`: E8M0激活Scale
- `scale_b.bin`: E8M0权重Scale
- `bias.bin`: FP16 bias，禁用bias时内容为0
- `initial_c.bin`: 初始化的FP16输出矩阵
- `golden_c.bin`: NumPy计算得到的FP16 Golden结果

### 输出数据

- `npu_out.bin`: NPU计算得到的FP16输出

### 验证标准

由`examples/acl/weight_quant_batch_matmul_mx/scripts/verify_result.py`执行校验。FP16逐点绝对误差超过`ratio_tol`时记为误差点，误差点占比
不超过`ratio_tol`时校验通过：

| dtype | ratio_tol |
|-------|-----------|
| float16 | 1e-3 |

## 代码结构

```text
weight_quant_batch_matmul_mx_swat/
├── weight_quant_batch_matmul_mx_swat.cpp      # Kernel 和 Host 侧执行代码
├── weight_quant_batch_matmul_mx_swat.conf     # 参数路由配置
├── weight_quant_batch_matmul_mx_swat.csv      # CSV 测试用例
└── README.md                                   # 本文档
```

构建配置在op层`examples/acl/weight_quant_batch_matmul_mx/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/weight_quant_batch_matmul_mx/scripts/`下的`gen_data.py`和`verify_result.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件 | 头文件 | 职责 |
|------|--------|------|
| Kernel | `blaze/gemm/kernel/kernel_matmul_mix_weight_prologue.h` | 完整kernel入口和AIV权重预处理 |
| Block MMAD | `blaze/gemm/block/block_mmad_weight_prologue_mx.h` | Block级MXA8W4矩阵乘 |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h` | M/N SWAT分核与尾块调度 |
| Tile | `blaze/gemm/tile/tile_weight_quant_mx_preprocess.h` | FP4权重和MX Scale预处理 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h` | 派发策略`MatmulWithWeightQuantMx` |
