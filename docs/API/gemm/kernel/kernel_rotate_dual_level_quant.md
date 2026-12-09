# RotateDualLevelQuant Kernel

## 功能说明

`KernelMmadRotateDualLevelQuant` 对输入沿尾轴分块做旋转矩阵乘法，并融合可选 clamp、一级归一化和二级 MX 量化。该 `GemmUniversal` 特化面向 Ascend 950（DAV_3510），采用一个 AIC 配合两个 AIV 的 Mix 执行方式。AIC 计算旋转结果，AIV 输出 FP4/FP8 量化数据、FP32 一级尺度和 E8M0 二级尺度。

对原始第 `m` 行的第 `b` 个 `K` 元素块，旋转结果为

$$
Z_{m,b}=\operatorname{cast}_{\mathrm{BF16}}(X_{m,b}R_{e(m),b}).
$$

`e(m)` 为 M 轴分组编号，普通模式按单组处理。若启用 clamp，先在 BF16 域按每 32 个元素限制绝对值，阈值为该块最大绝对值乘以 BF16 系数 `alpha`，乘积保留为 BF16。

一级归一化沿每行的原始尾轴分为 512 元素块。每块按有限值的最大绝对值计算一个 FP32 尺度，输入除以这个尺度后转换为 BF16。FP4 的一级分母为 6，采用 FP32 倒数乘法生成尺度。FP8 的一级分母为 448 或 57344，采用 FP32 除法。二级量化对归一化结果按每 32 个元素生成共享 E8M0 尺度，用对应的内部 BF16 乘数缩放，再将 BF16 乘积转换为目标类型。一级分块可包含多个旋转块，末尾不足 512 时按有效列写回。

## 数据布局与约束

`ProblemShape` 的四个字段为 `(M, N, K, rotationsPerGroup)`。`M` 为合并前导维后的原始行数，`N` 为原始尾维，`K` 为旋转矩阵阶数，支持 32、64、128、256。`N` 须为 `K` 的整数倍。调用方准备连续行优先的 ND 数据，并处理空输入。

| 数据 | GM 布局 | 数据类型 |
| --- | --- | --- |
| `x` | `(M, N)` | FP16 或 BF16 |
| `rotation` | 普通模式为 `(K,K)` 或 `(N/K,K,K)`。分组模式为 `(E,K,K)` 或 `(E,N/K,K,K)` | 与 `x` 相同 |
| `groupListGmAddr` | 分组模式为 `(E,)`，普通模式传空指针 | INT64 |
| `y` | 逻辑形状 `(M,N)`。FP4 每行占 `N/2` 字节，FP8 每行占 `N` 字节 | E2M1 FP4、E4M3FN FP8、E5M2 FP8 |
| 一级尺度 | `(M, ceil(N/512))` | FP32 |
| 二级尺度 | `(M, ceil(N/64), 2)` | E8M0，每尺度占 1 字节 |

- 共享矩阵时 `rotationsPerGroup=1`，按列块配置矩阵时取 `N/K`。
- ACLNN 对接采用 `1≤E≤1024` 的分组约束。`groupListType=0` 表示非负、单调不减的累计行数，最后一个值不超过 `M`。`groupListType=1` 表示各组的非负行数，总和不超过 `M`。空组仍占用旋转矩阵的组下标。仅覆盖部分行时，三路输出在未覆盖行中的原始 GM 内容保留。
- FP4 每字节的低 4 位对应前一个逻辑元素。二级尺度每行有 `ceil(N/32)` 个有效编码，按两个一组存放。有效编码数为奇数时，行末填充字节写入编码 0，对应 E8M0 数值 $2^{-127}$，使用时须跳过该填充。
- 一级尺度小于 FP32 最小正规值时写为正零，一级归一化保留其输入中零元素的符号。二级尺度的内部乘数在边界上由算法单独确定，例如 FP8 的 `scaleAlg=0` 在共享指数编码为 0 时将乘数清零。

## 模板参数

| 参数 | 取值 |
| --- | --- |
| `ProblemShape` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>` |
| `BlockMmad` | 普通 Fixpipe `BlockMmad`，策略为 `MatmulMultiBlockFixpipeOpti<ND_ALIG_1V2_FIXPIPE, OP_TYPE_QUANT, KernelMmadRotateDualLevelQuant, 0>`，输出类型为 `bfloat16_t` |
| `BlockScheduler` | 普通模式用 `BlockSchedulerMatmulBasic<SchedulerShape>`，其 shape 为五维 INT64。分组模式用 `BlockSchedulerGmmNoQuant` |
| `BlockEpilogue` | `BlockEpilogueRotateQuant<bfloat16_t, YType, ScaleType, DefaultFusion<YType, bfloat16_t>, true>`，`ScaleType` 占 1 字节 |

## 数据结构

`GemmUniversal::Params` 包含以下字段。

| 字段 | 设置方式 |
| --- | --- |
| `problemShape` | 传入原始形状和每组物理旋转矩阵数 |
| `mmadParams` | 传入输入和 rotation 的 GM 地址。`oriK`、`nL1`、`nL0` 均为 `K`。`mL1` 为调度行数，`mL0` 为 Cube 基本块行数，`kL1=K`，`kL0` 根据 L0B 双缓冲容量选取。设置 `splitM=1`。BF16 Fixpipe 的行跨度按 16 个元素对齐。 |
| `schedulerParams` | 分组模式设置 `groupType=0`、`groupNum=E`，打开单 X、单 Weight、单 Y，使用连续 ND 权重。折叠面板设置 `baseN=K`、`initialM=M*(N/K)`，完整块设置 `baseN=512`、`initialM=M`。 |
| `foldedGroupPanels` | 普通和分组模式的共享旋转均可设为 `true`，默认值 `false` 选择完整一级块。组装参数时将同一值写入 `epilogueParams.level0.rqPanels`。折叠时 `mmadParams.mL1` 以 K 宽折叠行为单位，`problemShape` 及 `epilogueParams.mx.problemShape` 均取原始形状。分组调度器的 `schedulerParams.matrixView` 对应取 `BatchTransposedA`（折叠）或 `Matrix`（完整一级块）。 |
| `groupListGmAddr` | 分组列表的 GM 地址，仅分组模式使用 |
| `epilogueParams` | `mx` 配置二级量化，`level0` 配置一级归一化和可选 clamp |

### Epilogue 参数

Kernel 统一通过 `operator()(blockShape, blockCoord)` 提交后处理。折叠模式的普通面板形状为 `(折叠行数, K, K, 1)`，坐标 M 是折叠行起点。需要逐片收集的组尾形状为 `(1, 有效列数, K, 1)`，有效列数大于 K，坐标 M、N 是原始矩阵的行列起点。

- `mx` 的 `outGmAddr`、`scaleGmAddr` 分别指向量化数据和二级尺度。`problemShape` 与 Kernel 一致，`axis` 选择尾轴，`ubDB` 与 `mmadParams` 一致，`splitM=true`。Clamp 放在 `level0`，`mx.needClamp` 设为 `false`。
- `level0.scaleGmAddr` 指向 FP32 尺度，`scalesPerRow=ceil(N/512)`，`rotK=K`。`tileRows` 取单 AIV 所需行容量。`alpha` 为 BF16 标量，取值在 `(0,1)` 内时将 `needClamp` 设为 `true`。
- `roundMode` 的内部编码为 `4`（rint）、`0`（round）、`1`（floor）。FP4 支持三种模式，FP8 仅支持 rint。
- `scaleAlg=0` 基于最大绝对值指数选取共享尺度，适用于 FP4/FP8。`scaleAlg=1` 适用于 FP8，块最大绝对值乘以目标最大有限值的 FP32 倒数，再向上选择二次幂尺度。`scaleAlg=2` 适用于 FP4，`dstTypeMax` 取 `[6,12]` 中的有限值。分母为 6 或 7 时使用 BF16 尾数规则，其余值使用 FP32 除法。算法 0、1 的 `dstTypeMax` 设为 0。

### UB 布局

`inputPitch` 以 BF16 元素为单位。每个 AIV 的 Fixpipe 接收槽位于 UB 起点，双槽时第二槽起点为半个 UB。一级量化直接按行将切片写入 512 列的 MX 输入区，末块按有效列补零。每个私有工作区包含 54 KiB MX 区和按 32 字节行跨度保存的 FP32 一级尺度。`workspaceBase`、`level0ScaleUbOffset` 和 `workspaceStride` 以字节计。后者为零时使用一个工作区，有两个工作区时以该跨度寻址第二个。每次 MX 最多处理 32 个一级块。

**直调时的折叠面板。** 普通和分组折叠面板均要求相邻 K 片在 UB 中连续存放。当前 Fixpipe 用 `GetFixpipeRowPitch` 计算 BF16 接收行跨度 `pitch = CeilAlign(rotK, 16)`，单位为 BF16 元素。直调时将 `level0.inputPitch` 设为实际的 `pitch`。支持的 K（32、64、128、256）均满足 `pitch == rotK`。

普通共享旋转取 `width=min(N,512)`，折叠要求 `N % width == 0`。检查满面板及实际尾面板。对含 `r` 个折叠行的面板，两个 AIV 各接收 `ceil(r/2)` 和 `floor(r/2)` 行，两者均须为 `width/K` 的整数倍。通过边界和私有 UB 容量检查后，核 `c` 从第 `c` 个面板开始，每轮推进启动核数个面板。其余输入使用完整一级块调度。

**直调时的容量约束。** ops-nn 的 Host tiling 已检查工作区容量。自行组装 `GemmUniversal::Params` 时，调用方须在启动 Kernel 前校验**单个 AIV 一次回调收到的一级块总数**。完整块路径按该 AIV 本次分到的原始行数计，折叠面板路径按收到的面板所含的一级块数计。

| 一级量化私有工作区配置 | 每个 AIV 每次回调的一级块数上限 |
| --- | ---: |
| 单工作区，`workspaceStride=0` | 32 |
| 双工作区，`workspaceStride` 为两个工作区起点之间的字节距离；两个工作区均在 UB 内，彼此独立且与 Fixpipe 接收槽无重叠 | 64 |

`ubDB` 指定 Fixpipe 接收槽数。规划量化容量时，应以实际分配的私有工作区数为准。例如，完整块路径取 `N=512`、`K=64`、`splitM=1` 时，128 个原始行的调度块会向每个 AIV 分配 64 个一级块。此时须分配两个独立工作区，或将调度块缩至最多 64 个原始行。若仍用单工作区接收这 64 个一级块，后 32 块会覆盖前 32 块的旋转结果，Kernel 可能正常结束并输出错误的 FP32 一级尺度。

## 执行流程

1. 普通和分组模式均调用 RDLQ 专用内核。普通共享旋转采用折叠切分时，AIC 使用同一旋转矩阵计算连续折叠行，AIV 在本地量化并按原始行列写出。分组折叠通过 GMM 调度器根据真实 `groupList` 以 `BatchTransposedA` 视图分派任务。若实际组尾在对半分发时会切开一个一级块，末任务把成对的一级块按原面板处理，再按 K 列逐片计算最后一个一级块。每片只有一个原始行，Fixpipe 将该行发给 AIV0，两个 AIV 均归还接收槽。
2. 普通和分组模式采用完整块切分时传入 `foldedGroupPanels=false`。一个任务在本核按原始行及 512 列收集各个 K 宽 Fixpipe 面板。末块按有效列补零。
3. 两个 AIV 均参与每个接收槽的 READY/ACK 握手。向量流水读完接收槽后返还 ACK；量化私有区在上次 MTE3 写出结束后复用。每个一级块完成裁剪、一级归一化和 MX 量化，仅将三个最终输出写入 GM。

## 调用示例

[RotateDualLevelQuant 直调样例](../../../../examples/acl/rotate_dual_level_quant/rotate_dual_level_quant/README.md) 给出完整的组件组装、UB 参数、Kernel 启动和输出校验。

[Kernel 源码](../../../../include/blaze/gemm/kernel/kernel_rotate_dual_level_quant.h) · [Epilogue 源码](../../../../include/blaze/epilogue/block/block_epilogue_rotate_quant.h)
