# DualLevelGroupedMatmul组件示例

本样例在Ascend 950上运行沿M轴分组的二级量化矩阵乘法。`x`的每组行与对应expert的`w`相乘，结果按`x`的行顺序写入连续ND矩阵`y`。

AIC使用level1 MX scale（`a1`、`b1`）计算各K段的FP32部分和。AIV对每段应用FP32 level0 scale（`a0`、`b0`）并沿K累加，最后加上可选的FP32 `bias`，并将结果转换为`outputDtype`。组件接口见[BlockEpilogueDualLevelScale](../../../../docs/API/epilogue/block/block_epilogue_dual_level_scale.md)。

## 编译与运行

在配有Ascend 950和CANN Toolkit的Linux环境中运行。数据生成和结果校验依赖NumPy和`ml_dtypes`。在仓库根目录执行以下命令，统一执行器会编译样例、读入用例配置、生成数据、启动kernel并校验输出。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash examples/acl/common/run.sh --soc=ascend950 --ops=grouped_matmul --target=dual_level_grouped_matmul
```

只编译时可加`--build-only`。已有构建产物时可加`--skip-build --ti=0`运行第一条用例，`--ti`从0开始编号。通用参数及环境说明见[Examples总览](../../../README.md)。

## 用例配置

[用例CSV](dual_level_grouped_matmul.csv)包含14条用例。配置字段如下。

- `caseName`是用例名称。`m`是`x`的总行数，`n`是`y`的列数，`k`是矩阵乘的归约维度。
- `groupRows`按expert编号列出各组行数，以分号分隔，总和应等于`m`。
- `groupListType`取`0`（`OFFSET`）、`1`（`LENGTH`）或`2`（`SPARSE`），分别表示累计行数、每组行数、expert编号与行数对。`SPARSE`中非空组在前、空组在后，两部分各自按expert编号递增排列。
- `layoutB`取`nz`或`zn`。`outputDtype`取`float16`或`bfloat16`。`hasBias`取`0`或`1`，控制是否使用`bias`。
- `level0Size`取`256`或`512`，表示每个level0 K段的元素数。`cores`指定启动的AIC数量，须在设备可用范围内。

用例覆盖单段和多段K、M/N/K尾块、空expert、跨level0 scale和level1 scale窗口，以及双核多块调度。

## 输入输出与校验

可执行文件也可直接以`dual_level_grouped_matmul CASE_DIR`运行。样例从`CASE_DIR`读取：

- `x.bin`、`weight.bin`分别存放打包后的MXFP4 `x`和`w`。
- `a0.bin`、`b0.bin`分别存放`x`和`w`的FP32 level0 scale（`a0`、`b0`）。
- `a1.bin`、`b1.bin`分别存放`x`和`w`的E8M0 level1 scale（`a1`、`b1`）。
- `groups.bin`存放INT64 `groups`。`hasBias=1`时还需提供`bias.bin`，其中存放每个expert的FP32 `bias`。
- `tiling.bin`。112字节的tiling参数，格式见[样例源码](dual_level_grouped_matmul.cpp)中的`Tiling`。

设备将`y`写入`output.bin`。数据生成脚本从逻辑矩阵计算参考结果，在FP32中应用level1 scale和level0 scale、按K段累加并加上可选的`bias`，再按`outputDtype`保存为`golden.bin`。

FP16和BF16均按QGMM MX样例的规则校验。绝对误差大于`1e-3`或包含非有限值的元素计为错点，错点占比不超过`1e-3`时用例通过。执行器在用例CSV所在目录生成`dual_level_grouped_matmul_result.csv`。
