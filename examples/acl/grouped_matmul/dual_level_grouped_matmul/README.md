# DualLevelGroupedMatmul 组件示例

本样例在 Ascend 950 上运行沿 M 轴分组的二级量化矩阵乘法。`x` 的每组行与对应 expert 的 `w` 相乘，结果按 `x` 的行顺序写入连续 ND 矩阵 `y`。

AIC 使用 level1 MX scale（`a1`、`b1`）计算各 K 段的 FP32 部分和。AIV 对每段应用 FP32 level0 scale（`a0`、`b0`）并沿 K 累加，最后加上可选的 FP32 `bias`，并将结果转换为 `outputDtype`。组件接口见 [BlockEpilogueDualLevelScale](../../../../docs/API/epilogue/block/block_epilogue_dual_level_scale.md)。

## 编译与运行

在配有 Ascend 950 和 CANN Toolkit 的 Linux 环境中运行。数据生成和结果校验依赖 NumPy 和 `ml_dtypes`。在仓库根目录执行以下命令，统一执行器会编译样例、读入用例配置、生成数据、启动 kernel 并校验输出。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash examples/acl/common/run.sh --soc=ascend950 --ops=grouped_matmul --target=dual_level_grouped_matmul
```

只编译时可加 `--build-only`。已有构建产物时可加 `--skip-build --ti=0` 运行第一条用例，`--ti` 从 0 开始编号。通用参数及环境说明见 [Examples 总览](../../../README.md)。

## 用例配置

[用例 CSV](dual_level_grouped_matmul.csv) 包含 14 条用例。配置字段如下。

- `caseName` 是用例名称。`m` 是 `x` 的总行数，`n` 是 `y` 的列数，`k` 是矩阵乘的归约维度。
- `groupRows` 按 expert 编号列出各组行数，以分号分隔，总和应等于 `m`。
- `groupListType` 取 `0`（`OFFSET`）、`1`（`LENGTH`）或 `2`（`SPARSE`），分别表示累计行数、每组行数、expert 编号与行数对。`SPARSE` 中非空组在前、空组在后，两部分各自按 expert 编号递增排列。
- `layoutB` 取 `nz` 或 `zn`。`outputDtype` 取 `float16` 或 `bfloat16`。`hasBias` 取 `0` 或 `1`，控制是否使用 `bias`。
- `level0Size` 取 `256` 或 `512`，表示每个 level0 K 段的元素数。`cores` 指定启动的 AIC 数量，须在设备可用范围内。

用例覆盖单段和多段 K、M/N/K 尾块、空 expert、跨 level0 scale 和 level1 scale 窗口，以及双核多块调度。

## 输入输出与校验

可执行文件也可直接以 `dual_level_grouped_matmul CASE_DIR` 运行。样例从 `CASE_DIR` 读取：

- `x.bin`、`weight.bin` 分别存放打包后的 MXFP4 `x` 和 `w`。
- `a0.bin`、`b0.bin` 分别存放 `x` 和 `w` 的 FP32 level0 scale（`a0`、`b0`）。
- `a1.bin`、`b1.bin` 分别存放 `x` 和 `w` 的 E8M0 level1 scale（`a1`、`b1`）。
- `groups.bin` 存放 INT64 `groups`。`hasBias=1` 时还需提供 `bias.bin`，其中存放每个 expert 的 FP32 `bias`。
- `tiling.bin`。112 字节的 tiling 参数，格式见[样例源码](dual_level_grouped_matmul.cpp)中的 `Tiling`。

设备将 `y` 写入 `output.bin`。数据生成脚本从逻辑矩阵计算参考结果，在 FP32 中应用 level1 scale 和 level0 scale、按 K 段累加并加上可选的 `bias`，再按 `outputDtype` 保存为 `golden.bin`。

FP16 和 BF16 均按 QGMM MX 样例的规则校验。绝对误差大于 `1e-3` 或包含非有限值的元素计为错点，错点占比不超过 `1e-3` 时用例通过。执行器在用例 CSV 所在目录生成 `dual_level_grouped_matmul_result.csv`。
