# Quant Grouped MatMul CubeOnly样例

## 概述

本样例演示`kernel_qgmm_cube.h`（QGMM Cube / AIC_ONLY Fixpipe量化Grouped MatMul）在NPU上的调用方式。

样例采用与`quant_grouped_matmul_mx`类似的CSV驱动结构：

1. `scripts/gen_data_cubeonly.py`生成输入数据和CPU golden；
2. `quant_grouped_matmul_cubeonly.cpp`读取输入，在NPU上调用Blaze QGMM Cube Kernel；
3. `scripts/verify_result_cubeonly.py`校验NPU输出。

## 支持场景

当前样例覆盖INT8、FP8和HiFloat8场景：

- INT8 × INT8 → FP16，可选INT32 bias；
- FP8 E4M3 × FP8 E4M3 → FP32；
- HiFloat8 × HiFloat8 → HiFloat8，支持M分组、ND权重和单个FP32专家合并乘数；
- PERTENSOR / PERCHANNEL / double-scale；
- Weight支持ND / DN / NZ / ZN；
- M轴分组（`groupType=0`）；
- LENGTH / OFFSET / SPARSE Group List；
- single tensor权重（`singleW=1`）。

## CSV字段

| 字段 | 说明 |
|------|------|
| `caseName` | 用例名称 |
| `groupNum/m/n/k` | 分组数及每组的M/N/K |
| `baseM/baseN/baseK` | L0 block大小 |
| `kAL1/kBL1` | A/B的L1 K切分 |
| `x1QuantMode/x2QuantMode` | 0/1/2：DEFAULT/PERTENSOR/PERCHANNEL |
| `isBias/dbL0C/groupType/groupListType/singleW` | bias、L0C缓冲、分组类型等 |
| `aType/bType/cType/biasType/x2ScaleType` | 类型选择 |
| `layoutA/layoutB` | 数据排布 |
| `groupList` | group list，分号分隔 |
| `dtype` | 数据生成类型：`int8` / `fp8_e4m3` |

## 编译与运行

在仓库根目录执行：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul --target=quant_grouped_matmul_cubeonly
```

仅编译：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul --target=quant_grouped_matmul_cubeonly --build-only
```

## 目录结构

```text
grouped_matmul/
├── scripts/
│   ├── gen_data_cubeonly.py
│   └── verify_result_cubeonly.py
└── quant_grouped_matmul_cubeonly/
    ├── quant_grouped_matmul_cubeonly.cpp
    ├── quant_grouped_matmul_cubeonly.conf
    ├── quant_grouped_matmul_cubeonly.csv
    └── README.md
```

### 输出精度校验

CSV的`cType`同时控制数据生成、Kernel输出类型和校验器。INT8输入支持示例输出FP16/BF16，FP8输入支持FP32/BF16；BF16 golden直接从计算结果转换为`ml_dtypes.bfloat16`，不经过FP16。

与同仓MX校验器一致：FP16/BF16的单点绝对误差阈值和超阈值点占比阈值均为`1e-3`，FP32均为`1e-4`。非有限值计为错误点；错误比例大于阈值时失败，等于阈值时通过。CPU冒烟测试不代表NPU数值精度验证。

HiFloat8用例使用ND权重，并通过`scale_b.bin`为每个专家传入一个FP32合并乘数。参考输出和NPU输出按原始HiFloat8字节比较。

### HiFloat8 device regression

Run from the repository root on Ascend 950 with CANN configured. The example runner compares `npu_out.bin` with `golden_c.bin` byte for byte.

```bash
python3 tests/ut/op_kernel/quant_grouped_matmul/test_qgmm_cube_example.py --device
```
