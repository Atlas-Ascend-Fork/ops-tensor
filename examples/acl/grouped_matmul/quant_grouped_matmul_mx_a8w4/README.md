# Grouped Matmul MXA8W4示例

本示例在Ascend 960（`dav-9201`）上调用Blaze的`GroupedMatmulWithScaleMx<0>`，按A的行分组。每组使用独立权重和缩放系数，输出按输入行顺序写入FP32矩阵。可选bias按组和输出通道广播。原生路径的类型与布局约束见[Kernel文档](../../../../docs/API/gemm/kernel/kernel_qgmm_mx_basic.md)。

## 编译与运行

加载支持Ascend 960的CANN环境。在ops-tensor仓库根目录安装数据脚本依赖。

```bash
python3 -m pip install numpy ml_dtypes
```

运行下列命令。统一runner按[conf](quant_grouped_matmul_mx_a8w4.conf)读取[CSV](quant_grouped_matmul_mx_a8w4.csv)，逐条生成输入和NumPy参考结果，在device 0启动AIC Kernel，再校验完整输出。

```bash
bash examples/acl/common/run.sh --soc=ascend960 --ops=grouped_matmul --target=quant_grouped_matmul_mx_a8w4
```

添加`--build-only`仅编译。添加`--ti=0`运行首条用例。数据与设备输出保存在本示例的`output/`目录。

## 输入与校验

E为专家数，M为输入总行数，K为累加维度，N为输出通道数。本示例要求K为[2,4096]范围内的偶数，N为[1,4096]范围内的整数，且不支持`K=2,N=1`。A和C按组拼接行。B、ScaleB、bias按专家顺序连续存储。

| 文件 | 类型 | 存储布局 |
| --- | --- | --- |
| `input_a.bin` | FP8 E4M3FN | ND `[M,K]` |
| `input_b.bin` | FP4 E2M1 | 逻辑`[E,K,N]`，每组按ZN打包，K补齐到64，N补齐到16，每字节存两个FP4 |
| `scale_a.bin` | E8M0 | `[M,S]`，每32个K元素共用一个缩放系数 |
| `scale_b.bin` | E8M0 | DN `[E,N,S]`，缩放维连续 |
| `bias.bin` | FP16、BF16或FP32 | 可选，`[E,N]` |
| `group_list.bin` | INT64 | `[E]` |
| `golden_c.bin`、`npu_out.bin` | FP32 | ND `[M,N]` |

S为`2 × ceil(K / 64)`，即缩放系数按两个一组存储。生成器用`seed`固定输入，NumPy按每32个K元素应用对应的A、B缩放系数，以FP32做分组矩阵乘并加bias。校验脚本检查文件长度、有限值和每个元素的误差`abs(actual - golden) <= atol + rtol * abs(golden)`。

`listType=1`使用分组行数，例如`3;0;9`。同一分组在`listType=0`时写作累计行数`3;3;12`。空组保留专家位置，所有组共处理M行。CSV以`biasDtype=none`省略bias，`dbL0C`选择单缓冲（1）或双缓冲（2），`cores`指定启动的AIC数，`outputDtype`固定为`float32`。

随附用例包含两种groupList、空组、三种bias、L0C单双缓冲、K = 258的尾块、K = 66/N = 71的双尾块及多核多K窗口。设备分块与参数构造见[示例源码](quant_grouped_matmul_mx_a8w4.cpp)。

`kn_tail_k66_n71_two_cores`使用两颗AIC处理K = 66、N = 71的双尾块。按`baseM=16`、`baseN=64`分块，三个专家的行数为`1;0;66`，预计每核处理6个分块。校验覆盖完整的`67×71`输出。
