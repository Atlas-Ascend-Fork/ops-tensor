# Quant Grouped MatMul MX样例

## 概述

本示例演示基于Blaze框架的Quant Grouped MatMul MX分组矩阵乘算子在昇腾NPU上的运行方式。样例覆盖MXFP4/MXFP8输入、weight ND/NZ数据排布、M轴分组以及K轴分组场景（具体约束参考下方约束），并通过CPU golden对NPU输出进行数值正确性校验。

- **算子**：quant_grouped_matmul
- **场景**：quant_grouped_matmul_mx
- **算法特点**：支持MX量化分组矩阵乘，覆盖M轴分组、K轴分组（具体约束参考下方约束）、weight ND/DN/NZ/ZN、单Tensor weight、NZ多Tensor weight、Bias、L1双缓冲/三缓冲以及A Full Load策略。

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | 支持 |

## 功能说明

本样例支持以下功能：

- MXFP4 E2M1、MXFP4 E1M2、MXFP8 E4M3和MXFP8 E5M2数据类型；
- weight ND和NZ数据排布；
- M轴分组，以及K轴分组场景（具体约束参考下方约束）；
- weight非转置和转置场景，其中ND/DN表示普通二维weight及其转置布局，NZ/ZN表示FRACTAL_NZ weight及其转置布局；
- 连续存储的单Tensor weight，以及NZ场景下的多Tensor weight和scale；
- MXFP4 E2M1场景下的可选Bias输入；
- Length、Offset和Sparse三种Group List类型；
- L1双缓冲、L1三缓冲、L0C双缓冲和A Full Load策略。

样例使用固定随机种子生成可复现的非零MX数据，并采用以下流程验证数值正确性：

1. `../scripts/gen_data.py`根据CSV参数生成输入数据和NumPy `golden_c.bin`；
2. `quant_grouped_matmul_mx.cpp`读取输入数据，在NPU上执行内核并写出`npu_out.bin`；
3. `../scripts/verify_result.py`使用相对误差和绝对误差比较NPU输出与CPU golden。

M轴分组场景按M维度拆分多个分组并拼接输出结果；K轴分组场景按K维度拆分输入与weight，在每个分组内完成分段矩阵乘并累加到输出结果。

精度校验由CSV的`outputDtype`字段驱动，当前覆盖的MX场景均支持FP16、BF16和FP32输出；CSV因此按用例选择`float16`、`bfloat16`或`float32`，数据生成、kernel和校验脚本全链路使用同一类型。FP16/BF16的单点绝对误差阈值及超阈值元素占比阈值均为`1e-3`，FP32均为`1e-4`。

## 使用约束

- `groupNum`、`m`、`n`和`k`必须为正整数；
- 当前样例中，A为ND布局时对应M轴分组路径，A为DN布局时对应K轴分组路径；
- weight支持ND、DN、NZ和ZN数据排布，其中DN表示二维weight转置布局，NZ表示FRACTAL_NZ格式，ZN表示FRACTAL_NZ weight转置布局；
- weight ND/DN场景仅支持单Tensor weight；weight NZ/ZN场景支持单Tensor weight和多Tensor weight；
- 多Tensor weight的数量与分组数量一致，各weight的K轴和N轴分别相同；
- weight NZ/ZN场景要求`k`和`n`均大于1；
- MXFP4 E1M2仅覆盖weight NZ/ZN场景；
- MXFP4（E2M1/E1M2）场景要求`k`为偶数且不等于2；当weight为非转置布局（ND/NZ）时，还要求`n`为偶数；
- K轴分组当前仅覆盖`groupType=2`、A为DN布局、MXFP8/MXFP4 E2M1、单Tensor weight ND、无Bias、Length/Offset Group List场景；
- L1 buffer数量仅支持2或3。

## CSV驱动测试

测试用例通过`quant_grouped_matmul_mx.csv`配置。`QgmmTilingData`为样例侧定义的tiling参数组织结构，其字段来源于Blaze `GroupedMatmulWithScaleMx`内核入口使用的`gmmParams`，用于描述Quant Grouped MatMul MX内核运行所需的分组、shape、切分块、buffer和weight存储模式等参数。CSV中`groupNum`至`singleW`的字段名称和排列顺序与该结构体保持一致，`quant_grouped_matmul_mx.conf`按该顺序将CSV字段传入C++入口，再由C++入口逐项传入AI Core kernel。

| 字段 | 说明 |
|------|------|
| `caseName` | 测试用例名称 |
| `groupNum` | 分组数量 |
| `m` | 每个分组的M维度 |
| `n` | N维度 |
| `k` | K维度 |
| `baseM` | L0计算块的M大小 |
| `baseN` | L0计算块的N大小 |
| `baseK` | L0计算块的K大小 |
| `kAL1` | A在L1中的K切分大小 |
| `kBL1` | weight在L1中的K切分大小 |
| `scaleKAL1` | A scale在L1中的K切分大小 |
| `scaleKBL1` | weight scale在L1中的K切分大小 |
| `isBias` | 是否启用Bias，0表示关闭，1表示启用 |
| `dbL0C` | L0C buffer数量 |
| `l1BufferStage` | L1 buffer数量，支持2或3 |
| `groupType` | 分组轴类型，0表示M轴分组，2表示K轴分组 |
| `groupListType` | Group List类型，0表示Offset，1表示Length，2表示Sparse |
| `singleW` | weight存储模式，1表示单Tensor，0表示多Tensor |
| `dtype` | MX数据类型 |
| `outputDtype` | 输出数据类型，支持`float16`、`bfloat16`和`float32` |
| `layoutA` | A的数据排布，支持ND和DN |
| `layoutB` | weight的数据排布，支持ND、DN、NZ和ZN |
| `groupList` | Group List原始值，以分号分隔；具体格式由`groupListType`决定 |
| `aFullLoad` | A是否全载入，0表示关闭，1表示启用 |

### Group List说明

`groupList`描述输入和输出在分组轴方向上的矩阵乘大小分布。当前样例支持M轴分组和K轴分组：

- M轴分组时，分组轴总长度为`groupNum * m`；
- K轴分组时，分组轴总长度为`k`。

`groupListType`支持以下三种取值：

| `groupListType` | 名称 | `groupList`含义 | 接口约束 | CSV示例 |
|-----------------|------|------------------|----------|----------|
| 0 | Offset | 长度为E的累积偏移序列，每个值表示对应分组的结束位置 | 数值非负且单调非递减，末值不大于分组轴总长度；相邻值相等表示对应分组长度为0 | `13;31;51` |
| 1 | Length | 长度为E的分组大小序列，每个值表示对应分组的长度 | 数值非负，所有值之和不大于分组轴总长度；允许分组长度为0 | `16;16;16` |
| 2 | Sparse | 逻辑shape为`[E, 2]`，每行为`[groupIndex, groupSize]`；CSV按行展开为`groupIndex;groupSize` | 仅全量化M轴分组支持；数值非负，非零分组前置，第二列之和不大于分组轴总长度 | `0;16;1;16` |

其中E表示`groupNum`。以上取值范围为GroupedMatmul V5接口约束。当前样例的数据生成脚本为保证输入、weight和golden完整对应，对CSV配置增加了以下限制：

- Offset、Length均须包含E个值，Sparse须包含E组`[groupIndex, groupSize]`；
- 每个分组长度必须大于0，所有分组长度之和必须等于对应分组轴总长度；
- Sparse中的`groupIndex`必须构成`[0, E)`的一个排列；
- K轴分组仅支持Offset和Length，不支持Sparse。

## 编译和运行

在代码仓根目录执行：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul --target=quant_grouped_matmul_mx
```

运行脚本会读取`quant_grouped_matmul_mx.csv`并批量执行测试用例，结果保存到`quant_grouped_matmul_mx_result.csv`。每个用例的输入、CPU golden和NPU输出保存到`output/`目录中；结果文件中的`stage`字段用于区分参数校验、数据生成、内核运行和精度校验阶段。

仅执行编译：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul --target=quant_grouped_matmul_mx --build-only
```

跳过编译并执行测试：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul --target=quant_grouped_matmul_mx --skip-build
```

## 内核单元测试

在代码仓根目录执行：

```bash
bash build.sh --opkernel -u --ops=quant_grouped_matmul
```

内核单元测试覆盖数据类型、数据格式、矩阵形状、M轴分组、K轴分组、weight转置、Group List、Bias、L0C双缓冲、L1三缓冲以及NZ多Tensor weight和scale等场景。单元测试用于检查各内核分支能否正常执行，数值正确性由NPU样例验证。

## 目录结构

```text
grouped_matmul/
├── scripts/
│   ├── gen_data.py      # 输入数据和 CPU golden 生成脚本
│   └── verify_result.py # NPU 输出精度校验脚本
└── quant_grouped_matmul_mx/
    ├── CMakeLists.txt   # 构建配置
    ├── quant_grouped_matmul_mx.cpp  # NPU 内核执行和输出落盘
    ├── quant_grouped_matmul_mx.conf # 参数路由配置
    ├── quant_grouped_matmul_mx.csv  # 测试用例配置
    └── README.md        # 使用说明
```

构建配置在op层`examples/acl/grouped_matmul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/grouped_matmul/scripts/`下的`gen_data.py`和`verify_result.py`执行。
