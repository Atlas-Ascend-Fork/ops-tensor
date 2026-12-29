# Grouped Matmul MxA8HiF4示例

[示例程序](grouped_matmul_mxa8hif4.cpp)在Ascend 960（`dav-9201`）上直接调用Blaze的`GroupedMatmulWithScaleMx<0>`，计算FP8 E4M3FN激活与HiF4权重的分组矩阵乘。输入按M分组，权重使用转置NZ（Blaze ZN）布局，输出FP16或BF16。可选bias与输出类型相同，按专家、输出列广播。

## 编译与运行

加载支持Ascend 960的CANN环境，在ops-tensor根目录执行：

```bash
python3 -m pip install numpy ml_dtypes
bash examples/acl/common/run.sh --soc=ascend960 --ops=grouped_matmul --target=grouped_matmul_mxa8hif4
```

统一runner按[conf](grouped_matmul_mxa8hif4.conf)读取[CSV](grouped_matmul_mxa8hif4.csv)，逐条生成数据、启动device 0的AIC Kernel、校验完整输出。添加`--build-only`仅编译，`--ti=0`选择首条用例，`--skip-build`使用已有构建产物。数据保存在本示例的`output/`。

## 输入布局与分组

E为专家数，M为输入总行数，K为归约长度，N为输出列数。本示例要求K为[2,8192]范围内的偶数，N为[1,4096]范围内的整数，且不支持`K=2,N=1`。令`S=ceil(K/64)`。CSV的`layout`固定为`nz`。

| 文件 | 类型 | 物理布局 |
| --- | --- | --- |
| `input_a.bin` | FP8 E4M3FN | ND `[M,K]` |
| `input_b.bin` | HiF4 | 每专家ZN `[ceil(K/64),ceil(N/16),16,64]`，每字节两个HiF4 |
| `scale_a.bin` | E8M0 | `[M,S,2]`，一对分别覆盖K64的前后K32 |
| `scale_b.bin` | HIFLOAT4_SCALE | DN `[E,N,S]`，每项32位 |
| `bias.bin` | FP16或BF16 | 可选`[E,N]`，与输出类型相同 |
| `group_list.bin` | INT64 | `[E]` |
| `golden_c.bin`、`npu_out.bin` | FP16或BF16 | ND `[M,N]` |

`listType=1`传各组行数，如`33;0;50`；`listType=0`传累计行数，如`33;33;83`。空组保留对应专家的权重、scale和bias位置。所有组的行数之和为M。

## 用例与校验

[数据生成器](../scripts/gen_qgmm_hif4_data.py)固定seed，为同一个K64生成不同的两个E8M0 scale，并生成带非零Eb/Ec的HiF4 scale。golden分别按A侧K32和B侧K64/K8/K4解码，以FP32累加并加bias，再转成输出类型。HiF4编码及半字顺序见[HiF4示例](../quant_grouped_matmul_hif4/README.md)。

CSV的`biasDtype=none`省略bias，否则必须等于`outputDtype`。`dbL0C`为1或2，`cores`为AIC启动核数且不能超过设备可用核数，`outputRows`等于M。Kernel的A/B scale窗口均为2048个K元素。随附用例覆盖两种groupList、空组、FP16/BF16、可选bias、单双L0C缓冲、多核和K = 2112/4160的跨窗口计算，以及K = 2/32/34/64/66/130/2050、奇数N和N = 1的尾块。

[校验脚本](../scripts/verify_wqgmm_mx_a8w4.py)先检查输出元素数量。FP16和BF16均采用双千分之一标准。绝对误差大于`0.001`或含非有限值的元素计为错误点，错误点占比不超过`0.001`时通过。这是示例的数值检查，产品精度和性能验收需另行执行。两个示例共用的[序列化测试](../quant_grouped_matmul_hif4/tests/test_hif4_data.py)可在无NPU环境执行。

`kn_tail_k66_n71_two_cores`使用两颗AIC处理K = 66、N = 71的双尾块。按`baseM=16`、`baseN=64`分块，三个专家的行数为`1;0;66`，预计每核处理6个分块。校验覆盖完整的`67×71`输出。
