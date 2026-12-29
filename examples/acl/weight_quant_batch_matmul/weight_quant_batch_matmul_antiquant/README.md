# 权重反量化矩阵乘样例

## 概述

本样例使用WQMM `GemmUniversal`，由AIV对INT8权重`weight`反量化，
再由AIC计算输入`x`与反量化权重的矩阵乘，写回输出`y`。
可选参数包括反量化偏移`antiquantOffset`和输出偏置`bias`。

```text
weightDequant = (cast(weight) + antiquantOffset) * antiquantScale
            y = x @ weightDequant + bias
```

`x`、`weight`、`y`的逻辑形状分别为`(M,K)`、`(K,N)`、`(M,N)`。
未启用偏移或偏置时省略对应加法。转换、反量化加法和乘法分别按FP16/BF16舍入，
矩阵乘使用FP32累加，输出转换为输入类型。

## 支持架构

本样例的编译目标为Ascend 950 / DAV_3510，使用设备0。入口固定为`KERNEL_TYPE_MIX_AIC_1_2`，策略参数`AivNum_`固定为2。

WQMM Kernel在DAV_9201和DAV_9202上使用`KERNEL_TYPE_MIX_AIC_1_1`，策略参数`AivNum_`取1。
单AIV的组装方式见[Kernel调用示例](../../../../docs/API/gemm/kernel/kernel_wqmm_mix_antiquant.md#调用示例)。

## 使用约束

- 输入`x`和输出`y`为相同的FP16或BF16类型；权重固定为INT8。
  `antiquantScale`、`antiquantOffset`和`bias`与输入类型相同。
- M、K、N均为正，样例限制`M <= 256`、`K <= 4096`、`N <= 1024`。
  这些是样例的配置范围，组件的类型与容量约束见[Kernel文档](../../../../docs/API/gemm/kernel/kernel_wqmm_mix_antiquant.md)。
- 样例采用固定分块：M/N/K基本块为32/64/64，输入和权重的L1 K分块长度均为128，
  UB输入行距为512字节，配置两份输入缓冲区和两个AIC。分块是每次处理的子区域，
  缓冲区是其片上存储空间，行距是相邻物理行起点间的距离。
- 完整N轮次分配给两个AIC，剩余N拆成两段尾块。M超过32时分多轮处理，
  K超过128时交替使用两份L1权重缓冲区。样例关闭输入预取，采用普通双缓冲装载输入。
- 尾块搬运包含对齐所需的填充空间，矩阵乘使用真实有效长度。

组件还支持FP8 E4M3、HiFloat8权重及FP32 `bias`，这些类型不属于本样例的验证范围。

## 执行命令

在仓库根目录执行，先配置CANN环境，并安装[examples依赖](../../../requirements.txt)：

```bash
source /path/to/cann/set_env.sh
bash build.sh --examples --ops=weight_quant_batch_matmul
```

也可使用公共样例入口，仅运行指定样例：

```bash
bash examples/acl/common/run.sh --ops=weight_quant_batch_matmul --target=weight_quant_batch_matmul_antiquant
```

仅编译时添加`--build-only`；使用已编译的可执行文件时添加`--skip-build`。
公共入口按CSV逐条生成输入、运行Kernel并验证输出。

## CSV参数

用例配置见[weight_quant_batch_matmul_antiquant.csv](./weight_quant_batch_matmul_antiquant.csv)。

| 字段 | 含义与取值 |
| --- | --- |
| `casename` | 用例名称 |
| `m,k,n` | M、K、N逻辑长度，均以元素计 |
| `x_dtype` | `fp16`或`bf16` |
| `transpose_weight` | 1：GM权重按`(N,K)`存储；0：按`(K,N)`存储 |
| `antiquant_per_tensor` | 1：整张权重使用一个反量化缩放值和可选偏移值；0：每个N通道各使用一组参数 |
| `has_antiquant_offset` | 1：启用`antiquantOffset`；0：关闭 |
| `has_bias` | 1：启用`bias`；0：关闭 |

[weight_quant_batch_matmul_antiquant.conf](./weight_quant_batch_matmul_antiquant.conf)
为公共运行入口提供参数映射：`[gen_data]`将CSV字段映射为数据生成脚本的命名参数，
`[kernel]`指定可执行文件的位置参数顺序，`[verify]`指定预期结果、设备结果及数据类型。
`$OUTPUT_DIR`由运行入口提供，作为当前用例的数据目录。

## 输入输出文件

以下二进制文件存放在当前用例的数据目录中。表中的形状表示元素排列，无额外文件头。

| 文件 | 内容与形状 |
| --- | --- |
| `a.bin` | 输入`x`，`(M,K)` |
| `b.bin` | INT8权重`weight`，按`transpose_weight`选择`(N,K)`或`(K,N)`存储 |
| `scale.bin` | `antiquantScale`，per-tensor为1个元素，per-channel为N个元素 |
| `offset.bin` | `antiquantOffset`，形状与`antiquantScale`相同；启用偏移时读取 |
| `bias.bin` | `bias`，N个元素；启用偏置时读取 |
| `golden_c.bin` | CPU生成的预期输出`y`，`(M,N)` |
| `npu_out.bin` | 设备计算的输出`y`，`(M,N)` |

数据生成脚本固定随机种子为20260918，并生成可选参数文件；Kernel仅在对应开关启用时读取。
验证脚本在数据目录写入`verify_metrics.json`，公共入口汇总生成
`weight_quant_batch_matmul_antiquant_result.csv`。临时数据目录的保留方式由公共入口管理。

## 验证标准

CSV中的8个用例覆盖FP16/BF16、两种权重存储方向、per-channel/per-tensor、
偏移和偏置开关，以及M/N/K尾块和多轮分块。
CPU预期结果逐步模拟反量化舍入，再执行FP32矩阵乘及输出类型转换。

每个输出元素均须满足：

```text
abs(actual - golden) <= atol + rtol * abs(golden)
```

FP16的`atol`、`rtol`均为0.001；BF16均为0.008。
非有限值、空输出或长度错误均判定为失败。本样例验证数值结果，不采集性能数据。
