# Quant Grouped MatMul SwiGLU Quant MX样例

## 概述

本样例演示Ascend950上基于Blaze的MXFP8 Grouped MatMul、SwiGLU mode 2
和MX动态量化融合路径。权重采用FRACTAL_NZ/NZ或其转置ZN布局，Kernel
在L1中拼接权重左右两个N半区，再输出量化后的`Y`和`YScale`。

计算流程为：

```text
MXFP8 Grouped MatMul (full 2N) -> SwiGLU mode 2 -> MXFP8 E4M3FN Y + E8M0 YScale
```

SwiGLU mode 2的计算公式为：

```text
act  = min(left, clampLimit)
gate = clamp(right, -clampLimit, clampLimit) + gluBias
Yfp  = act / (1 + exp(-gluAlpha * act)) * gate
```

本样例不包含SwiGLU mode 0/1或其他模式。

## 支持场景

样例固定使用以下类型和公共约束：

- `X`、`Weight`和`Y`：MXFP8 E4M3FN；
- `XScale`、`WeightScale`和`YScale`：E8M0；
- `LayoutA`：ND；
- `LayoutB`：NZ（非转置）或ZN（转置）；
- `groupType=0`、`groupListType=0`（累计offset）、`singleW=1`；
- 无Bias，`swigluMode=2`；
- 支持`scaleAlg=0`（OCP）和`scaleAlg=1`（cuBLAS）。

样例使用固定tiling配置；增加CSV用例时须遵守以下约束，不支持修改tiling参数：

- `baseM/baseN/baseK`固定为`16/64/64`，`kAL1/kBL1/scaleKAL1/scaleKBL1`
  固定为`64/64/64/64`，`dbL0C`固定为`2`；
- `groupNum`为`[1, 8]`，`m`为正整数，`k >= 2`，SwiGLU前的完整`n`
  为64的正整数倍；`layoutB`仅支持`nz`或`zn`，`scaleAlg`仅支持0或1；
- `clampLimit`为可表示为float32的有限正数，`gluAlpha`和`gluBias`
  为可表示为float32的有限数，`dstTypeMax`固定为`0.0`；
- `groupList`须包含`groupNum`个位于`[0, m]`的非降累计offset，
  最后一项等于`m`；重复offset表示空group；
- 输入文件大小须与对应张量的预期字节数一致，整数参数及张量大小不得溢出。

CSV中的`n`是SwiGLU前的完整宽度`2N`。输出`Y`的形状为
`[m, n/2]`，输出`YScale`的形状为`[m, ceil((n/2)/64), 2]`。

### 输入输出张量约束

| 张量 | 逻辑shape | dtype / layout | 空指针语义 |
| --- | --- | --- | --- |
| `X` | `[m, k]` | E4M3FN / ND | 必须非空 |
| `Weight`（NZ） | `[groupNum, k, n]` | E4M3FN / NZ，按expert分别padding | 必须非空 |
| `Weight`（ZN） | `[groupNum, n, k]` | E4M3FN / ZN，按expert分别padding | 必须非空 |
| `XScale` | `[m, ceil(k/64), 2]` | E8M0 / ScaleA-ND | 必须非空 |
| `WeightScale`（NZ） | `[groupNum, ceil(k/64), n, 2]` | E8M0 / ScaleB-ND | 必须非空 |
| `WeightScale`（ZN） | `[groupNum, n, ceil(k/64), 2]` | E8M0 / ScaleB-DN | 必须非空 |
| `groupList` | `[groupNum]` | int64 / ND，累计offset | 必须非空 |
| `Y` | `[m, n/2]` | E4M3FN / ND | 必须非空 |
| `YScale` | `[m, ceil((n/2)/64), 2]` | E8M0 / ND | 必须非空 |

样例固定`singleW=1`，一个连续Weight/WeightScale Tensor承载全部expert；
内部`cGmAddr`与`biasGmAddr`槽位不使用并传`nullptr`。低层Blaze
Kernel返回`void`，不负责返回ACLNN错误码；CANN算子集成必须在
ACLNN/tiling层完成必选空指针及shape/layout校验，并按接口规范对必选空指针
返回`161001`。

内置用例覆盖：

- NZ非转置与ZN转置；
- `scaleAlg=0/1`；
- 多group的非零累计offset；
- K = 68的第二个L1/Scale窗口和NZ/ZN物理padding；
- 超过两个`baseM`的group，覆盖后续M tile的XScale地址；
- M尾块和输出N尾块；
- 左右N半区、相邻列及首尾K scale group可区分的WeightScale；
- `Y/YScale`双输出。

数据生成器使用非零、稀疏且可精确复现的E4M3FN输入：每行的首、尾K
位置非零，并按行及K scale group设置不同的XScale。WeightScale的逻辑值
先参与Golden计算，再分别按NZ的ScaleBND和ZN的ScaleBDN布局落盘。
这既覆盖多group/M tile地址偏移，也让第二K窗口和左右WeightScale slice
实际影响输出。Golden按设备实现先转换为BF16，再执行对应的MX量化算法；
生成阶段会拒绝超出有限E4M3FN范围的数据。结果校验按下面的数值规则执行，
不将FP8编码当整数比较，也不要求正负零的二进制编码一致。
OCP的零判断使用BF16原始指数：全为零/次正规数的组使用零scale和零倒数；
乘法仍保留正负零的符号。cuBLAS使用绝对值码点判断非零。

### 精度校验规则

`verify_gmmsq_result.py`分别检查两个输出：

- `Y`按E4M3FN解码为FP32后，使用双千分之一标准：
  `abs(actual - golden) / max(abs(actual), abs(golden)) > 1e-3`的点数
  不超过总点数的`1e-3`。
  两者均为零时误差为零，正负零视为数值相同；仅一者为零时相对误差为1。
- `YScale`按E8M0解码为FP32后逐点要求数值相同。它是独立的离散输出，
  合法相邻scale相差2倍；编码0表示`2^-127`，不是浮点零。
  不仅比较反量化后的`Y * YScale`，以免错误的Y和scale相互抵消。
- 任一输出包含NaN/Inf、文件为空或actual/golden元素数不同，均直接失败。

这里的FP32是校验解码类型，不是新增算子输出类型。本样例输出始终为
E4M3FN/E8M0；Y使用上述双千分之一标准，但不以浮点容差放宽scale算法
或布局语义。CPU golden的BF16舍入和MX量化过程保持不变。

## CSV字段

| 字段 | 含义 |
| --- | --- |
| `caseName` | 用例名称 |
| `groupNum` | group数量 |
| `m/n/k` | 总M、SwiGLU前完整2N、K |
| `baseM/baseN/baseK` | L0计算块大小，`baseN`按输出N定义 |
| `kAL1/kBL1` | A、B在L1中的K切分 |
| `scaleKAL1/scaleKBL1` | ScaleA、ScaleB在L1中的K切分 |
| `dbL0C` | L0C buffer数量 |
| `layoutB` | `nz`或`zn` |
| `scaleAlg` | MX输出量化算法，支持0或1 |
| `clampLimit` | SwiGLU输入裁剪上限 |
| `gluAlpha/gluBias` | SwiGLU mode 2参数 |
| `dstTypeMax` | 动态dtype range保留参数；本样例为0 |
| `groupList` | 累计M offset，以分号分隔，最后一个值必须等于`m` |

## 编译和运行

在仓库根目录执行：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_mx
```

仅编译：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_mx --build-only
```

运行单条用例：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_mx --ti=0
```

完整的grouped_matmul样例回归可执行：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul
```

## 目录结构

```text
quant_grouped_matmul_swiglu_quant_mx/
├── quant_grouped_matmul_swiglu_quant_mx.cpp
├── quant_grouped_matmul_swiglu_quant_mx.conf
├── quant_grouped_matmul_swiglu_quant_mx.csv
└── README.md
```

样例由`examples/acl/grouped_matmul/CMakeLists.txt`注册，数据生成与结果校验脚本
位于`examples/acl/grouped_matmul/scripts/`。
