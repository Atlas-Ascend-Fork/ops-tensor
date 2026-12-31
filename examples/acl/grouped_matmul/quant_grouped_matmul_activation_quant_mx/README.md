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

当前样例覆盖以下场景：

- MXFP8 E4M3 输入和 WeightNZ，常规用例使用 `scaleAlg=1`，YScale 尾块补零用例使用 `scaleAlg=0`，输出 MXFP8 E4M3；
- MXFP4 E2M1 输入和 WeightNZ，`scaleAlg=2`，输出 MXFP4 E2M1；
- MXA8W4 E4M3/E2M1 输入和转置 WeightNZ，`scaleAlg=0`，输出 MXFP8 E4M3；
- 单 group、双 group、四 group 的 M 轴分组；
- `dbL0C=1/2`；
- `l1BufferStage=2/3`；
- MXFP4 `dstTypeMax=0/6/9/12`；
- 小M、小N、尾M以及较大N的固定NZ测试形状。

样例固定使用以下布局和参数，生产代码及Kernel UT覆盖更多组合：

- A 使用 ND 布局，按 M 轴分组（`groupType=0`）；
- Weight 使用单张量 FRACTAL_NZ 布局（`singleW=1`）；
- `groupListType=1`，CSV 中的 `groupList` 填每个 group 的 M 长度；
- 激活函数固定为 `gelu_tanh`，偏置关闭；
- MXFP8 的 N 为 32 的倍数，MXFP4 输出的 N 为 64 的倍数。MXA8W4 的 N 和 K 为 128 的倍数；
- 为匹配当前 Ascend950 Blaze tile 约束，`baseM` 使用不小于 16 的值；
- 所有用例的输入和权重 scale 均为 E8M0 格式，取值为 1。

当前 CSV 用例中，数据生成脚本按以下方式构造输入和权重：

| 场景 | K | 输入 X | 权重 |
| --- | --- | --- | --- |
| 常规 MXFP8 和 MXFP4 | 64 | 全 0 | 全 0 |
| MXFP8 YScale 尾块补零（`scalePaddingCheck=1`） | 128 | 全 1 | 全 1 |
| MXA8W4 | 128 | 全 1 | 沿 N 维按列交替取 0.5 和 1 |

## UB 与同步

普通 MX 的 epilogue 参数 `shareOutputUb` 默认为 `false`。GELU 最后一次读取 FP32
累加器后，每个 AIV 向 AIC 发一次 ACK，再在 Quant 前等待输出槽可用。下一块
Fixpipe 可复用 FP32 输入区，Quant 使用独立的 BF16 激活区。

MXA8W4 kernel 初始化 epilogue 时将 `shareOutputUb` 设为 `true`。权重 prologue 使用 `MTE3_V`
事件 0–3，epilogue 的输出事件从 4 起。共享区由权重转换 kernel 的握手管理，
epilogue 在返回前等待本 tile 的 Y/YScale 搬出完成。

FP4 输出每字节打包两个元素。配置 FP4 输出用例时，`baseN` 和实际输出 tile 的
N 宽度（含尾块）使用 64 的倍数，使打包后的行距按 32 字节对齐。

## CSV 字段

测试用例定义在`quant_grouped_matmul_activation_quant_mx.csv`中：

| 字段 | 含义 |
| --- | --- |
| `caseName` | 用例名称 |
| `groupNum` | group 数量 |
| `m/n/k` | 每个 group 的矩阵 M/N/K |
| `baseM/baseN/baseK` | L0 计算块大小 |
| `kAL1/kBL1` | A、B 在 L1 中的 K 切分 |
| `scaleKAL1/scaleKBL1` | ScaleA、ScaleB 在 L1 中的 K 切分 |
| `dbL0C` | L0C buffer 数量，支持 1 或 2 |
| `l1BufferStage` | L1 buffer 数量，支持 2 或 3 |
| `dtype` | `mxfp8_e4m3`、`mxfp4_e2m1` 或 `mxa8w4_e2m1` |
| `scaleAlg` | MXFP8 尾块补零用例和 MXA8W4 使用 0，常规 MXFP8 使用 1，MXFP4 E2M1 使用 2 |
| `dstTypeMax` | FP4 动态量化的目标类型最大值，样例覆盖 0、6、9、12 |
| `groupList` | Length 类型的 group 列表，以分号分隔 |
| `scalePaddingCheck` | 设为 1 时检查 YScale 尾块补零 |
| `outputUbBufferCount` | Y 和 YScale 的 UB 输出槽数，1 为单缓冲，2 为双缓冲，与 `dbL0C` 独立 |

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
