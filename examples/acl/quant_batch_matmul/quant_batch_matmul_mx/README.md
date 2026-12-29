# quant_batch_matmul_mx Example

## 概述

本示例演示基于Blaze框架的MX量化Batch MatMul算子在昇腾NPU上的实现。本样例对A、B
矩阵进行MX量化（FP8/FP4激活 × FP8/FP4权重），两侧各携带独立的E8M0 MX Scale。
`kernel_variant`可选择`batch`、`without_batch`、`dn2nz_without_batch`、`l0c_pingpong`或`streamk`。这些变体共享
输入数据格式、CSV配置和校验脚本。

- **算子**: quant_batch_matmul
- **场景**: quant_batch_matmul_mx
- **算法特点**: A/B双侧MX量化，支持FP8×FP8、FP4×FP4，多种C dtype
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_qbmm_mx.h` + `blaze/gemm/block/block_mmad_qbmm_mx.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[M, K]`（transA = false）或`[K, M]`（transA = true）
- 输入B shape: `[K, N]`（transB = false）或`[N, K]`（transB = true）
- 输出C shape: `[M, N]`
- A/B dtype: fp8_e4m3, fp8_e5m2, fp4_e2m1（A和B可为不同FP8子类型，但FP4与FP8不可混用）
- C dtype: float16, bfloat16, float32
- Bias dtype: float32
- ScaleA shape: `[M, scaleK]`，ScaleB shape: `[scaleK, N]`，`scaleK = ceil(K/64) * 2`
- `l0c_pingpong`固定为FP8 E4M3×E4M3→FP16、ND/ND、无转置/无Bias，要求`db_l0c=2`；
- `streamk`固定为FP8 E4M3×E5M2→FP16、ND/ND、无转置/无Bias，要求K对齐64，并显式分配
  与清零StreamK workspace。

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=quant_batch_matmul --target=quant_batch_matmul_mx
```

### 测试用例定义

测试用例定义在`quant_batch_matmul_mx.csv`中，格式如下：

```csv
casename,m,k,n,bias,a_dtype,b_dtype,c_dtype,transA,transB,format,base_m,base_n,base_k,tile_k_l1,scale_k_l1,l1_buffers,db_l0c,a_full_load,kernel_variant
qbmm_mx_without_batch,16,128,16,0,fp8_e4m3,fp8_e4m3,float16,false,false,"(ND,ND)",16,32,64,64,64,2,1,false,without_batch
qbmm_mx_l0c_pingpong,64,128,128,0,fp8_e4m3,fp8_e4m3,float16,false,false,"(ND,ND)",64,128,64,64,64,2,2,false,l0c_pingpong
qbmm_mx_streamk,16,128,16,0,fp8_e4m3,fp8_e5m2,float16,false,false,"(ND,ND)",16,32,64,64,64,2,1,false,streamk
qbmm_mx_10240_1024_2624_FF_fp8e4m3_fp8e4m3_bfloat16_NZ,10240,1024,2624,0,fp8_e4m3,fp8_e4m3,bfloat16,false,false,"(ND,NZ)",256,256,128,256,1024,3,1,false,batch
```

**列说明**：

| 列                     | 说明                                      |
| ---------------------- | ----------------------------------------- |
| casename               | 用例名称                                  |
| m, k, n                | 矩阵维度                                  |
| bias                   | bias向量大小，必须等于n或0（无bias） |
| a_dtype, b_dtype       | A/B量化dtype                            |
| c_dtype                | 输出dtype                                |
| transA                 | A矩阵是否转置                            |
| transB                 | B矩阵是否转置                            |
| format                 | 输入格式：(ND,ND) 或 (ND,NZ)             |
| base_m, base_n, base_k | L0 tile shape                             |
| tile_k_l1              | L1 K方向tile大小                       |
| scale_k_l1             | L1 scaleK方向tile大小                  |
| l1_buffers             | L1 buffer数（2/3/4）                     |
| db_l0c                 | L0C double buffer开关（1 = 关，2 = 开）      |
| a_full_load            | A全载到L1（true/false）                 |
| kernel_variant         | `batch`、`without_batch`、`dn2nz_without_batch`、`l0c_pingpong`或`streamk` |

当前样例为`without_batch`和`l0c_pingpong`预编译FP8 E4M3 × FP8 E4M3、FP16输出、ND/ND、
无转置、无Bias的固定组合；`streamk`预编译FP8 E4M3 × FP8 E5M2、FP16输出、ND/ND、
无转置、无Bias的固定组合。`batch`路径覆盖下表中的完整组合。

### DN2NZ单核精度验证

`dn2nz_without_batch`使用普通MX路径，固定单个AIC连续处理同一M轴基本块的所有N轴基本块。
布局由`BlockMmad`根据当前块和GM步长选择。该变体不强制执行转换。

- 输入为FP8 E4M3 × FP8 E4M3，输出为FP32，格式为`(ND,ND)`。A可转置，B不转置，无Bias。
- `base_m >= m`，`base_n`、`base_k`和`tile_k_l1`为正数。`tile_k_l1`是`base_k`的整数倍，
  `scale_k_l1=tile_k_l1`，`l1_buffers=2`，`db_l0c=1`。选择分块时需保证矩阵和Scale能放入相应的片上缓冲区。
- `base_m`和`base_n`向上对齐到32的整数倍后必须能用`uint32_t`表示，因此两者最大为`4294967264`。
  `base_k`直接写入`uint32_t`字段，最大为`4294967295`。
- 调度器使用CSV中的逻辑块宽。L1为A、B分别按32个FP8元素向上对齐预留空间。
  例如`n=80`、`base_n=48`时，调度宽度依次为48、32，B的L1空间按64列预留。
- 对同一组输入分别设置`a_full_load=false`和`true`。前者逐块重新加载A，后者复用首块写入的A。
  两次输出都应与独立计算的Golden一致，尤其要检查最后一个N轴尾块。

使用上述CSV列定义，通过`--case`传入定向用例文件。

```bash
bash examples/acl/common/run.sh --soc=ascend950 --ops=quant_batch_matmul \
    --target=quant_batch_matmul_mx --case=/path/to/precision.csv
```

### 结果输出

执行完成后结果写入`quant_batch_matmul_mx_result.csv`。

## 数据与校验

### 输入数据

由`examples/acl/quant_batch_matmul/scripts/gen_data_mx.py`生成：

- `input/input_a.bin`: A矩阵（FP8或打包FP4）
- `input/input_b.bin`: B矩阵（FP8或打包FP4，ND或NZ格式）
- `input/scale_a.bin`: ScaleA（E8M0，布局随transA变化）
- `input/scale_b.bin`: ScaleB（E8M0，布局随transB变化）
- `input/bias.bin`: bias向量（FP32，bias > 0时生成）
- `input/initial_c.bin`: 初始化C（全零）

### 输出数据

- `output/npu_out.bin`: NPU计算结果

### 验证标准

由`examples/acl/quant_batch_matmul/scripts/verify_result_mx.py`执行，支持float16/bfloat16/float32三种输出dtype的精度比对。

## 覆盖的场景

| 场景维度             | 用例                                           |
| -------------------- | ---------------------------------------------- |
| A/B dtype            | FP8(e4m3,e5m2)×FP8(e4m3,e5m2) , FP4×FP4 |
| C dtype              | float16/float32/bfloat16                       |
| transA/transB        | FF/FT/TF/TT四种组合（F = 不转置，T = 转置）       |
| format               | (ND,ND) / (ND,NZ)                             |
| L1 Buffer数         | 2 (Double), 3 (Triple), 4 (Quad)               |
| A Full Load          | 开/关                                          |
| dbL0C (L0C PingPong) | 1/2                                            |
| K维L1多次循环     | kL1 < K                                        |
| ScaleK多次循环      | scaleKL1 > kL1                                 |
| 尾块处理             | M/N/K尾块非对齐                               |
| 多核                 | 大shape利用全部AIC core                     |
| Bias                 | 有/无                                          |
| Kernel变体          | batch（支持Batch广播）/ without-batch / DN2NZ单核 / L0C ping-pong / StreamK |

## 代码结构

```text
quant_batch_matmul_mx/
├── quant_batch_matmul_mx.cpp       # kernel 实现
├── quant_batch_matmul_mx.conf      # 参数路由配置
├── quant_batch_matmul_mx.csv       # CSV 测试用例
└── README.md                       # 本文档
```

构建配置在op层`examples/acl/quant_batch_matmul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度。数据生成和精度校验由`examples/acl/quant_batch_matmul/scripts/`下的`gen_data_mx.py`和`verify_result_mx.py`执行。

## Blaze组件

本场景使用以下Blaze组件：

| 组件            | 头文件                                          | 职责                         |
| --------------- | ----------------------------------------------- | ---------------------------- |
| Kernel          | `kernel_qbmm_mx.h`、`kernel_qbmm_mx_without_batch.h`、`kernel_qbmm_streamk.h` | MX kernel实现 |
| Block MMAD      | `block_mmad_qbmm_mx.h`、`block_mmad_qbmm_mx_l0c_pingpong.h` | Block级MX矩阵乘 |
| Block Scheduler | `block_scheduler_qbmm.h`、`block_scheduler_matmul_streamk.h` | QBMM V3 / StreamK调度器 |
| Epilogue        | `block_epilogue_empty.h`、`block_epilogue_matmul_streamk.h` | 常规路径无额外处理；StreamK路径负责归约与输出 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`         | MatmulWithScaleMx派发策略   |
