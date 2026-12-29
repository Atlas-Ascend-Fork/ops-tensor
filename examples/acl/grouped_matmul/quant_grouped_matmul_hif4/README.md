# Grouped Matmul HiF4@HiF4示例

[示例程序](quant_grouped_matmul_hif4.cpp)在Ascend 960（`dav-9201`）上直接调用Blaze的`GroupedMatmulWithScaleMx<0>`，计算HiF4分组矩阵乘，输出FP16或BF16。NN、NT按M分组，TN按K分组；N表示不转置，T表示转置。两侧均每K64使用一个32位`hif4_scale`，不传bias。

## 编译与运行

加载支持Ascend 960的CANN环境，在ops-tensor根目录执行：

```bash
python3 -m pip install numpy ml_dtypes
bash examples/acl/common/run.sh --soc=ascend960 --ops=grouped_matmul --target=quant_grouped_matmul_hif4
```

统一runner按[conf](quant_grouped_matmul_hif4.conf)读取[CSV](quant_grouped_matmul_hif4.csv)，逐条生成数据、启动device 0的AIC Kernel、校验完整输出。添加`--build-only`仅编译，`--ti=0`选择首条用例，`--skip-build`使用已有构建产物。数据保存在本示例的`output/`。

## 输入布局与分组

E为组数，M为输入行数，K为归约长度，N为输出列数。HiF4每字节存两个E1M2编码，低四位存前一个元素。K为不小于4的偶数；NN/TN的N必须为偶数，TN的M必须为偶数。

| CSV layout | A文件顺序 | B文件顺序 | 输出形状 | groupList分组维 |
| --- | --- | --- | --- | --- |
| `nn` | `[M,K]` | `[E,K,N]` | `[M,N]` | M |
| `nt` | `[M,K]` | `[E,N,K]` | `[M,N]` | M |
| `tn` | `[K,M]`，各组K段连续 | `[K,N]`，各组K段连续 | `[E,M,N]` | K |

`listType=1`传各组长度，如`31;0;34`；`listType=0`传累计长度，如`31;31;65`。空组保留位置。TN的每组输出独立存储，程序在启动前清零空K组的输出矩阵。

scale的逻辑形状和物理半字顺序不同。令`S=ceil(K/64)`、`P=floor(K/64)+E`，lo16/hi16分别表示scale的低/高16位。

| 文件与场景 | 物理顺序（UINT16） | 字节数 |
| --- | --- | --- |
| `scale_a.bin`，NN/NT | `[M,S,lo16/hi16]` | `4*M*S` |
| `scale_b.bin`，NN | `[E,S,lo16/hi16,N]` | `4*E*N*S` |
| `scale_b.bin`，NT | `[E,N,S,lo16/hi16]` | `4*E*N*S` |
| `scale_a.bin`，TN | `[P,lo16/hi16,M]` | `4*M*P` |
| `scale_b.bin`，TN | `[P,lo16/hi16,N]` | `4*N*P` |

TN每组从槽`floor(前序累计K/64)+组号`开始，使用`ceil(本组K/64)`个槽。生成器将预留位置清零。该寻址对应[Kernel实现](../../../../include/blaze/gemm/kernel/kernel_qgmm_mx.h)的`UpdateBaseOffsets`。

## 用例与校验

[数据生成器](../scripts/gen_qgmm_hif4_data.py)使用固定seed生成带正负号的HiF4数据及不同的Ea、Eb、Ec。golden按K64/K8/K4解码scale，以FP32累加，最后转成CSV的`outputDtype`。输入文件为`input_a.bin`、`input_b.bin`、`scale_a.bin`、`scale_b.bin`、INT64 `group_list.bin`；参考输出为`golden_c.bin`，设备输出为`npu_out.bin`。

CSV中`biasDtype`固定为`none`，`dbL0C`为1或2，`cores`为AIC启动核数且不能超过设备可用核数。`outputRows`在NN/NT为M，在TN为E*M，用于按二维展开校验全部输出。随附用例覆盖两种groupList、空组、FP16/BF16、单双L0C缓冲、短K、K尾块和多核执行。

[校验脚本](../scripts/verify_grouped_weight_antiquant.py)检查文件长度、有限值及逐元素误差`abs(actual-golden) <= atol + rtol*abs(golden)`，容差来自CSV。这是示例的数值检查，产品精度和性能验收需另行执行。

数据生成与序列化测试无需NPU：

```bash
python3 examples/acl/grouped_matmul/quant_grouped_matmul_hif4/tests/test_hif4_data.py -v
```
