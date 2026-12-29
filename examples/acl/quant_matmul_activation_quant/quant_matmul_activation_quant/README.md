# quant_matmul_activation_quant Example

## 概述

本示例基于Blaze融合MX量化矩阵乘、GELU/SwiGLU/Swish/SigmoidMul激活和动态MX量化。
AIC完成矩阵乘并通过DualDst Fixpipe写入UB，AIV完成激活和量化。
CSV的`batch`/`without_batch`均使用同一Kernel，本示例的batch维度固定为1。

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | ✅ |

## 使用约束

- 输入A shape: `[M, K]`（transA = false）或`[K, M]`（transA = true）
- 输入B shape: `[K, N]`（transB = false）或`[N, K]`（transB = true），支持NZ和ND两种布局
- GELU/Swish/SigmoidMul输出Y shape为`[M, N]`；Swish对完整矩阵乘结果加bias后逐元素计算`x / (1 + exp(-β*x))`。SwiGLU按`C=[gate | linear]`等分并计算`SiLU(gate) * linear`，输出Y shape为`[M, N/2]`
- 令`outputN=N`（GELU/Swish/SigmoidMul）或`outputN=N/2`（SwiGLU）。输出Y_scale在样例中的物理shape为`[M, ceil(outputN/64)*2]`，等价于产品接口的`[M, ceil(outputN/64), 2]`
- GELU/SwiGLU的FP8 A/B组合为`fp8_e4m3 × fp8_e4m3`、`fp8_e5m2 × fp8_e4m3`；GELU还支持`fp4_e2m1 × fp4_e2m1`
- Swish（含SiLU）和SigmoidMul的ND路径中，A、B可分别选用`fp8_e4m3`或`fp8_e5m2`，并分别设置是否转置
- Swish和SigmoidMul的NZ路径中，A可选`fp8_e4m3`或`fp8_e5m2`且不转置；B固定为`fp8_e4m3`，可设置是否转置
- AIC矩阵乘累加结果和epilogue输入C的dtype为`float32`
- 输出Y dtype跟随A dtype（FP4时Y为`fp4x2_e2m1`打包格式，2元素/字节）
- ScaleA/ScaleB/Y_scale dtype: `fp8_e8m0`
- Bias dtype: `float32`
- SwiGLU要求`kernel_variant=without_batch`、`transA=false`、FP8输入且原始N为64的倍数
- Swish和SigmoidMul要求`base_m`在 [16, 256] 内且为16的倍数，`base_n`在 [32, 256] 内且为32的倍数
- A全载模式要求`ceil(M/base_m)`不超过可用AIC核数。示例将启动核数向下对齐到该M分块数的整数倍，保证每个核跨N轮次复用同一块A；例如36核、5个M分块时启动35核。

`activation=swish`支持标量`beta`，默认1；`activation=silu`固定 β= 1，两者使用同一Swish组件。

### Scale算法选择

- `scale_alg=0`（OCP）：根据组内最大指数生成scale，支持FP8/FP4输出。
- `scale_alg=1`（BLAS）：根据组内最大绝对值和目标最大有限值生成scale，本示例仅支持FP8输出。

每32个BF16激活结果共用一个scale。两种算法的边界行为见[MxQuant算法说明](../../../../docs/API/epilogue/tile/arch35/mx_quant.md#ocp与cublas算法选择)。

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=quant_matmul_activation_quant --target=quant_matmul_activation_quant
```

### 测试用例定义

测试用例定义在`quant_matmul_activation_quant.csv`中，格式如下：

```csv
casename,m,k,n,bias,a_dtype,b_dtype,transA,transB,format,base_m,base_n,base_k,tile_k_l1,scale_k_l1,l1_buffers,db_l0c,a_full_load,activation,scale_alg,kernel_variant,beta,core_limit
without_batch_gelu_ocp,64,128,128,0,fp8_e4m3,fp8_e4m3,false,false,"(ND,NZ)",64,128,64,64,64,2,1,false,gelu,0,without_batch,1,0
without_batch_swiglu_ocp_mtail,1,64,128,0,fp8_e4m3,fp8_e4m3,false,false,"(ND,NZ)",64,128,64,64,64,2,1,false,swiglu,0,without_batch,1,0
without_batch_swiglu_blas_transb_bias_afl,64,128,128,128,fp8_e5m2,fp8_e4m3,false,true,"(ND,NZ)",64,128,64,64,64,2,2,true,swiglu,1,without_batch,1,0
without_batch_swiglu_ocp_nd_multitile,65,128,256,0,fp8_e4m3,fp8_e4m3,false,false,"(ND,ND)",64,128,64,64,64,2,1,false,swiglu,0,without_batch,1,0
silu_nd_e5e5_tn_n192,65,128,192,192,fp8_e5m2,fp8_e5m2,true,false,"(ND,ND)",32,96,64,128,128,2,1,false,silu,0,without_batch,1,0
silu_nz_e5e4_nn_n193,3,65,193,193,fp8_e5m2,fp8_e4m3,false,false,"(ND,NZ)",32,96,64,128,128,2,2,true,silu,1,batch,1,0
```

**列说明**：

| 列 | 说明 |
|----|------|
| casename | 用例名称 |
| m, k, n | 矩阵维度 |
| bias | bias元素数量，必须为n或0 |
| a_dtype, b_dtype | A/B量化dtype；组合与激活、ND/NZ约束见上文 |
| transA, transB | A/B矩阵是否转置 |
| format | B矩阵布局：`(ND,NZ)`或`(ND,ND)` |
| base_m, base_n, base_k | Cube基础分块大小 |
| tile_k_l1 | L1中K方向的Tile大小 |
| scale_k_l1 | L1中Scale K方向的Tile大小 |
| l1_buffers | L1 Buffer数量 |
| db_l0c | L0C double buffer开关（1 = 关，2 = 开） |
| a_full_load | A全载到L1（true/false） |
| activation | 激活类型：`gelu`、`swiglu`、`silu`、`swish`或`sigmoid`（sigmoid激活后与`mul_input`逐元素相乘） |
| core_limit | 最多使用的AIC核数，0表示平台核数；sigmoid CSV默认32，实际启动还受A全载核数对齐约束 |
| beta | 有限FP32标量，默认1；仅`swish`允许取其他值 |
| scale_alg | MX scale算法：0 = OCP，1 = BLAS |
| kernel_variant | `batch`或`without_batch`；均调用同一Kernel，batch维度固定为1；SwiGLU仅接受`without_batch` |

### Scale行重排用例

`scale_pad_{gelu,silu}_cols{1,3,5}_{rows,ntail}`共12条用例，检查有效scale列数为
1、3、5时的多行重排和尾tile补零。所有用例均使用`base_m=base_n=256`。

| 用例后缀 | M | N | 覆盖边界 |
|----------|---|---|----------|
| `rows` | 255 | 31、95、159 | 两个AIV分别处理128、127行 |
| `ntail` | 257 | 287、351、415 | N尾tile为31、95、159列，M尾tile为1行 |

输出缓冲预填`0xFF`，校验时逐字节比较有效scale和每行末尾的配对补零字节。

### Swish标量 β 用例

`swish_beta_*`共8条用例，覆盖 β= 0、0.5、1、2、-1，FP8 E4M3/E5M2、OCP/BLAS、
M = 1、奇数M、N = 1/31/32/33/65，以及M/N多tile和尾tile。校验Y、有效scale和配对补零字节。

### Sigmoid激活与逐元素乘法用例

`activation=sigmoid`表示在sigmoid激活后与`mul_input`逐元素相乘，`mul_input`和矩阵乘权重B是两个独立张量：

```text
G[M,N] = MXMatmul(A, weightB, scaleA, scaleB) + bias    # FP32
C[M,N] = BF16_RINT(sigmoid_FP32(G) * FP32(mul_input))  # BF16
Y, Y_scale = DynamicMxQuant(C, scale_alg=0/1, RINT)    # FP8 + E8M0
```

`mul_input.bin`存储BF16 ND `[M,N]`，不支持广播；generator从实际写入文件的BF16数值计算golden。
独立BF16 sigmoid/mul小算子会有额外舍入边界，不能作为此FP32融合路径的逐位参考。

CSV新增16条`sigmoid_*`用例：

| 用例组 | 覆盖内容 |
| --- | --- |
| `nd_*` | 四种A/B FP8组合、NN/NT/TN/TT、单元素/单行、奇数M、K/N尾块、scale配对补零、多tile、A全载 |
| `nz_*` | A为E4M3/E5M2、权重B为E4M3、B转置/不转置、bias、OCP/BLAS |
| `cache_*` | 不同大小的乘法输入矩阵，以及N = 1025的非128B对齐场景；`mul_input`仅在GM起点/行跨度按128B对齐且实际单行搬运长度按512B对齐时bypass，其余使用normal |
| `max_tile` | base_m = base_n = 256，M/N多tile与尾块 |

这些用例的`core_limit=32`，限制最多32 AIC / 64 AIV。可执行程序最后两个可选参数为
`[beta=1] [core_limit=0]`；旧调用省略它们仍有效。sigmoid模式要求beta = 1。
每条sigmoid用例还会检查GM中的`mul_input`未被修改，并复用同一输入分配再次启动，要求两次Y/scale逐字节一致。
这些重复启动用于正确性验证，不能用于比较未启用`--reuse-hbm`的性能。

运行命令见上文；只运行部分用例时，可生成CSV子集并传入`--case=<path>`。

### 结果输出

执行完成后结果写入`quant_matmul_activation_quant_result.csv`。

## 数据与校验

### 输入数据

由`examples/acl/quant_matmul_activation_quant/scripts/gen_data.py`在样例目录的`input/`下生成：

- `input_a.bin`: A矩阵（FP8或打包FP4）
- `input_b.bin`: B矩阵（FP8或打包FP4，布局由CSV的format决定）
- `mul_input.bin`: 逐元素乘法的输入张量（仅sigmoid模式生成，BF16 ND `[M,N]`）
- `scale_a.bin`: ScaleA（E8M0，布局随transA变化）
- `scale_b.bin`: ScaleB（E8M0，布局随transB变化）
- `bias.bin`: bias向量（FP32，bias > 0时生成）
- `golden_y.bin`: NumPy计算得到的Golden输出（dtype跟随A）
- `golden_y_scale.bin`: NumPy计算得到的E8M0 Golden Scale

### 输出数据

- `output/npu_y.bin`: NPU计算得到的量化输出
- `output/npu_y_scale.bin`: NPU计算得到的E8M0输出Scale

### 验证标准

`verify_result.py`要求实际输出与golden长度相同且非空，并检查：

- Y：所有元素均为有限值，且满足`abs(actual-golden) <= atol + rtol*abs(golden)`。
- Y_scale：E8M0原始字节完全相同，包括每行末尾的配对补零字节；不允许`0xFF`。

任一元素不满足要求即失败。

| dtype | rtol | atol |
|-------|------|------|
| fp8_e4m3 | 1e-3 | 1.0 |
| fp8_e5m2 | 1e-3 | 1.0 |
| fp4_e2m1 | 1e-3 | 1.0 |
| fp8_e8m0 (Y_scale原始字节) | 0 | 0 |

### C++ UT

```bash
bash build.sh --opkernel -u --ops=quant_matmul_activation_quant
```

CPU-debug UT检查模板装配，以及`Init`、`UpdateNextProblem`、
`UpdateGlobalAddr`的初始化执行，不调用Epilogue的`operator()`。
设备计算、输出精度与尾部写回使用上述CSV example验证。
在`test_quant_matmul_activation_quant.cpp`中覆盖sigmoid×B的ND/NZ类型装配、参数传递、地址重设及重复构造析构。

## 代码结构

```text
quant_matmul_activation_quant/
├── quant_matmul_activation_quant.cpp           # kernel 实现
├── quant_matmul_activation_quant.conf          # 参数路由配置
├── quant_matmul_activation_quant.csv           # CSV 测试用例
└── README.md                                   # 本文档
```

构建配置见上一级`CMakeLists.txt`；数据生成和校验脚本位于上一级`scripts/`目录。

## Blaze组件

| 组件 | 头文件 | 职责 |
|------|--------|------|
| Kernel | `blaze/gemm/kernel/kernel_qbmm_mx_activation_quant.h` | 统一融合kernel入口（Batch/单Batch） |
| Block MMAD | `blaze/gemm/block/block_mmad_qbmm_mx.h` | Block级MX量化矩阵乘 |
| Block Scheduler | `blaze/gemm/block/block_scheduler_qbmm.h` | QBMM调度器 |
| Epilogue | `block_epilogue_gelu_mx_quant.h`、`block_epilogue_swiglu_mx_quant.h`、`block_epilogue_swish_mx_quant.h` | GELU/SwiGLU/Swish/SigmoidMul激活 + 动态MX量化 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h` | MatmulWithScaleMx (DualDst) |
