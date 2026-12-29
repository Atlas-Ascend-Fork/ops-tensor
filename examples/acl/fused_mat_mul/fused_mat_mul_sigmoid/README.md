# fused_mat_mul_sigmoid Example

## 概述

本示例演示基于Blaze框架的FusedMatMul sigmoid融合计算：

```text
y = sigmoid(op(A) @ op(B) + bias)
```

`op(A)`、`op(B)`的逻辑形状分别为`[M,K]`、`[K,N]`，输出形状为`[M,N]`。
不传bias时省略加法；传入时按N轴广播到所有M行。
AIC执行矩阵乘和bias累加，两个AIV分担M方向的sigmoid计算与输出搬运。
矩阵乘累加与sigmoid均使用FP32，最后转换为输入类型。

## 支持架构

| 架构 | SoC |
| --- | --- |
| dav-3510 | Ascend950 |

## 使用约束

- 输入和输出为相同的float16或bfloat16类型，采用ND格式，二维、无batch。
- 支持NN、NT、TN、TT；转置输入在文件中按转置后的物理形状存储。
- bias可省略，或为N个元素，类型为输入类型或float32。
- M、K、N均为正，使用设备0。
- 示例使用固定的基本块`baseM=64`、`baseN=64`、`baseK=32`，`mL1=nL1=64`、`kL1=64`。
  L1和L0C使用双缓冲，UB累加器使用单缓冲，开启`splitM`，采用MIX 1 AIC : 2 AIV。
  该分块用于演示组件组装，不代表各shape的最优性能配置。

## CSV驱动测试

在仓库根目录配置CANN环境后执行：

```bash
bash build.sh --examples --ops=fused_mat_mul
```

也可使用公共样例入口：

```bash
bash examples/acl/common/run.sh --ops=fused_mat_mul --target=fused_mat_mul_sigmoid
```

仅编译时添加`--build-only`；复用已编译程序时添加`--skip-build`。
公共入口按CSV逐条生成输入与CPU golden、运行kernel、校验结果。

用例见[fused_mat_mul_sigmoid.csv](./fused_mat_mul_sigmoid.csv)，参数映射见
[fused_mat_mul_sigmoid.conf](./fused_mat_mul_sigmoid.conf)。

| 字段 | 说明 |
| --- | --- |
| casename | 用例名称 |
| m,k,n | M、K、N逻辑长度 |
| transA,transB | `true`表示转置，`false`表示不转置 |
| dtype | `float16`或`bfloat16` |
| bias_dtype | `none`：无bias；`same`：与输入同类型；`float32`：FP32 bias |

6条用例覆盖两种输入类型、四种转置组合、无bias/同类型bias/FP32 bias，以及M/N/K尾块、
多轮K累加和N = 1场景。

## 代码结构

```text
fused_mat_mul/
├── CMakeLists.txt
├── scripts/
│   ├── gen_data.py
│   └── verify_result.py
└── fused_mat_mul_sigmoid/
    ├── fused_mat_mul_sigmoid.cpp
    ├── fused_mat_mul_sigmoid.conf
    ├── fused_mat_mul_sigmoid.csv
    └── README.md
```

示例直接组装`GemmUniversal`、`BlockMmad`、`BlockSchedulerMatmulBasic`和
`BlockEpilogueMatmulWithSigmoid`，复用现有组件。组件接口见
[Kernel文档](../../../../docs/API/gemm/kernel/kernel_matmul_with_epilogue.md)。

## 输入输出文件

| 文件 | 内容 |
| --- | --- |
| `input/input_a.bin` | A，未转置时为`[M,K]`，转置时为`[K,M]` |
| `input/input_b.bin` | B，未转置时为`[K,N]`，转置时为`[N,K]` |
| `input/bias.bin` | 可选bias，N个元素 |
| `output/cpu_output.bin` | CPU golden，`[M,N]`，与输入同类型 |
| `output/npu_out.bin` | NPU输出，`[M,N]`，与输入同类型 |
| `output/verify_metrics.json` | 精度校验结果，由公共入口汇总 |

数据生成固定随机种子42，先将输入与bias转为指定类型，再执行FP32矩阵乘、bias加法与sigmoid，
最后转换输出类型。BF16以原始uint16位表示保存，转换采用round-to-nearest-even。

每个输出元素须满足`abs(actual - golden) <= atol + rtol * abs(golden)`。
FP16的`atol`、`rtol`均为0.001；BF16均为0.008。非有限值或输出长度错误均判为失败。
