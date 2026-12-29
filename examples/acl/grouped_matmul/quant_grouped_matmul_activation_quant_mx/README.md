# Quant Grouped MatMul Activation Quant MX样例

## 概述

本样例演示GMMAQ（Grouped MatMul + GeluTanh + MX动态量化）在Ascend950
上的Blaze模板调用流程，并通过CSV用例完成输入生成、Kernel执行和输出校验。

计算流程为：

```text
Grouped MX MatMul -> GeluTanh 激活 -> MX 动态量化 -> Y/YScale 输出
```

样例使用固定的、容易阅读的tiling参数。`baseM/baseN/baseK`、L1切分、L0C
双缓冲和输出量化参数直接由CSV传入，Host侧只计算输入文件的字节数和地址，
不在示例中重新实现完整的tiling搜索。

## 支持场景

当前样例覆盖以下MXFP8/MXFP4场景：

- MXFP8 E4M3输入和WeightNZ，`scaleAlg=1`，输出MXFP8 E4M3；
- MXFP4 E2M1输入和WeightNZ，`scaleAlg=2`，输出MXFP4 E2M1；
- 单group、双group、四group的M轴分组；
- `dbL0C=1/2`；
- `l1BufferStage=2/3`；
- MXFP4 `dstTypeMax=0/6/9/12`；
- 小M、小N、尾M以及较大N的固定NZ测试形状。

样例固定使用以下布局和参数，生产代码及Kernel UT覆盖更多组合：

- A使用ND布局，按M轴分组（`groupType=0`）；
- Weight使用单张量FRACTAL_NZ布局（`singleW=1`）；
- `groupListType=1`，CSV中的`groupList`填每个group的M长度；
- 激活函数固定为`gelu_tanh`，偏置关闭；
- K为64，MXFP8的N为32的倍数，MXFP4的N为64的倍数；
- 为匹配当前Ascend950 Blaze tile约束，`baseM`使用不小于16的值；
- 当前数据生成脚本采用全零payload和E8M0 scale = 1，便于对比Y/YScale的字节级golden。

## CSV字段

测试用例定义在`quant_grouped_matmul_activation_quant_mx.csv`中：

| 字段 | 含义 |
| --- | --- |
| `caseName` | 用例名称 |
| `groupNum` | group数量 |
| `m/n/k` | 每个group的矩阵M/N/K |
| `baseM/baseN/baseK` | L0计算块大小 |
| `kAL1/kBL1` | A、B在L1中的K切分 |
| `scaleKAL1/scaleKBL1` | ScaleA、ScaleB在L1中的K切分 |
| `dbL0C` | L0C buffer数量，支持1或2 |
| `l1BufferStage` | L1 buffer数量，支持2或3 |
| `dtype` | `mxfp8_e4m3`或`mxfp4_e2m1` |
| `scaleAlg` | MX量化算法，FP8使用1，FP4 E2M1使用2 |
| `dstTypeMax` | FP4动态量化的目标类型最大值，样例覆盖0、6、9、12 |
| `groupList` | Length类型的group列表，以分号分隔 |

## 编译和运行

在仓库根目录执行：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_activation_quant_mx
```

仅编译：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_activation_quant_mx --build-only
```

跳过编译直接执行：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_activation_quant_mx --skip-build
```

运行器会按CSV逐条执行：

1. `scripts/gen_gmmaq_data.py`生成输入和CPU golden；
2. `quant_grouped_matmul_activation_quant_mx`读取输入、调用Blaze Kernel并写出Y/YScale；
3. `scripts/verify_gmmaq_result.py`对比NPU输出和golden。

结果保存在样例CSV对应的`_result.csv`文件中，单条用例的输入、golden和NPU
输出保存在运行器生成的`input/`、`output/`目录中。

## 目录结构

```text
quant_grouped_matmul_activation_quant_mx/
├── quant_grouped_matmul_activation_quant_mx.cpp
├── quant_grouped_matmul_activation_quant_mx.conf
├── quant_grouped_matmul_activation_quant_mx.csv
└── README.md
```

样例可执行文件由`examples/acl/grouped_matmul/CMakeLists.txt`统一注册，避免同一
target在父子CMake中重复定义；运行器通过`examples/acl/common/run.sh`统一调度。
