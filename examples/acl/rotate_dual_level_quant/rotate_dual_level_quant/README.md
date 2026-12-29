# RotateDualLevelQuant Example

本样例在Ascend 950上通过 <<< >>> 启动Blaze `RotateDualLevelQuant`。AIC计算FP16/BF16输入的旋转矩阵乘法，两个AIV按原始行执行可选clamp、512元素一级归一化和32元素二级MX量化。组件契约见[RotateDualLevelQuant Kernel](../../../../docs/API/gemm/kernel/kernel_rotate_dual_level_quant.md)。

## 样例配置

`M=35`、`N=544`、`K=32`。Cube每块处理16行、32列。Scheduler按512列分配任务，因此每行有2个一级尺度、17个有效二级尺度和1个E8M0填充字节。输出FP4时每行占272字节，输出FP8时每行占544字节。

| 用例 | 分组 | 旋转布局 | 输入 → 输出 | Clamp |
| --- | --- | --- | --- | --- |
| `ordinary_shared_fp4` | 普通 | 共享 | BF16 → FP4 | 关闭 |
| `grouped_count_fp4_clamp` | count `[17,0,17]` | 组内共享 | FP16 → FP4 | 0.5 |
| `grouped_cumsum_e4m3_clamp` | cumsum `[17,17,34]` | 组内按列块 | FP16 → E4M3FN | 0.5 |
| `grouped_count_e5m2` | count `[17,0,17]` | 组内按列块 | BF16 → E5M2 | 关闭 |
| `all_groups_empty` | count `[0,0,0]` | 组内共享 | BF16 → FP4 | 关闭 |

样例的最终舍入模式为rint，FP4使用`scaleAlg=0`，FP8使用`scaleAlg=1`。平台资源满足条件时启用两个Fixpipe接收槽，否则使用单槽。

## 编译与运行

在装有Ascend 950和CANN Toolkit的Linux环境中运行。统一执行器的环境配置及Tensor API子模块准备步骤见[Examples总览](../../../README.md)。样例的数据生成及校验仅使用Python标准库。

在仓库根目录执行以下命令。

```bash
./build.sh --examples --ops=rotate_dual_level_quant --target=rotate_dual_level_quant
```

也可使用公共执行器。编译后，用`--ti`选择从0开始的用例编号。

```bash
bash examples/acl/common/run.sh --ops=rotate_dual_level_quant --target=rotate_dual_level_quant --build-only
bash examples/acl/common/run.sh --ops=rotate_dual_level_quant --target=rotate_dual_level_quant --skip-build --ti=2
```

## 数据与校验

`gen_data.py`生成符号随组、列块及元素变化的对角旋转矩阵，以及有限且可精确表示的FP16/BF16数据。每个32元素块的最大绝对值经一级归一化后等于目标类型最大有限值，因此对应的二级尺度为1。使用这些条件直接生成FP4/FP8编码和两级尺度的预期结果。

| 文件 | 内容 |
| --- | --- |
| `input_x.bin`、`input_rotation.bin` | 连续ND输入和旋转矩阵 |
| `input_group_list.bin` | INT64组表，普通模式为空文件 |
| `golden_y.bin`、`golden_level0_scale.bin`、`golden_level1_scale.bin` | 三路预期输出 |
| `npu_y.bin`、`npu_level0_scale.bin`、`npu_level1_scale.bin` | 执行后回读的设备输出 |
| `verify_metrics.json` | 公共执行器读取的校验结果 |

验证器逐字节比对三个输出。有效行末的E8M0填充字节须为0。Kernel启动前，Host将三路输出填为`0xa5`，据此检查只覆盖前34行、以及全部组为空时的输出保留行为。
