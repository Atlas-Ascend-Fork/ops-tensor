# RotateDualLevelQuant Kernel

## 功能说明

`KernelMmadRotateDualLevelQuant`对输入沿尾轴分块做旋转矩阵乘法，并融合可选clamp、一级归一化和二级MX量化。该`GemmUniversal`特化面向Ascend 950（DAV_3510），采用一个AIC配合两个AIV的Mix执行方式。AIC计算旋转结果，AIV输出FP4/FP8量化数据、FP32一级尺度和E8M0二级尺度。

对原始第`m`行的第`b`个`K`元素块，旋转结果为

$$
Z_{m,b}=\operatorname{cast}_{\mathrm{BF16}}(X_{m,b}R_{e(m),b}).
$$

`e(m)`为M轴分组编号，普通模式按单组处理。若启用clamp，先在BF16域按每32个元素限制绝对值，阈值为该块最大绝对值乘以BF16系数`alpha`，乘积保留为BF16。

一级归一化沿每行的原始尾轴分为512元素块。每块按有限值的最大绝对值计算一个FP32尺度，输入除以这个尺度后转换为BF16。FP4的一级分母为6，采用FP32倒数乘法生成尺度。FP8的一级分母为448或57344，采用FP32除法。二级量化对归一化结果按每32个元素生成共享E8M0尺度，用对应的内部BF16乘数缩放，再将BF16乘积转换为目标类型。一级分块可包含多个旋转块，末尾不足512时按有效列写回。

## 数据布局与约束

`ProblemShape`的四个字段为`(M, N, K, rotationsPerGroup)`。`M`为合并前导维后的原始行数，`N`为原始尾维，`K`为旋转矩阵阶数，支持32、64、128、256。`N`须为`K`的整数倍。调用方准备连续行优先的ND数据，并处理空输入。

| 数据 | GM布局 | 数据类型 |
| --- | --- | --- |
| `x` | `(M, N)` | FP16或BF16 |
| `rotation` | 普通模式为`(K,K)`或`(N/K,K,K)`。分组模式为`(E,K,K)`或`(E,N/K,K,K)` | 与`x`相同 |
| `groupListGmAddr` | 分组模式为`(E,)`，普通模式传空指针 | INT64 |
| `y` | 逻辑形状`(M,N)`。FP4每行占`N/2`字节，FP8每行占`N`字节 | E2M1 FP4、E4M3FN FP8、E5M2 FP8 |
| 一级尺度 | `(M, ceil(N/512))` | FP32 |
| 二级尺度 | `(M, ceil(N/64), 2)` | E8M0，每尺度占1字节 |

- 共享矩阵时`rotationsPerGroup=1`，按列块配置矩阵时取`N/K`。
- ACLNN对接采用`1≤E≤1024`的分组约束。`groupListType=0`表示非负、单调不减的累计行数，最后一个值不超过`M`。`groupListType=1`表示各组的非负行数，总和不超过`M`。空组仍占用旋转矩阵的组下标。仅覆盖部分行时，三路输出在未覆盖行中的原始GM内容保留。
- FP4每字节的低4位对应前一个逻辑元素。二级尺度每行有`ceil(N/32)`个有效编码，按两个一组存放。有效编码数为奇数时，行末填充字节写入编码0，对应E8M0数值$2^{-127}$，使用时须跳过该填充。
- 一级尺度小于FP32最小正规值时写为正零，一级归一化保留其输入中零元素的符号。二级尺度的内部乘数在边界上由算法单独确定，例如FP8的`scaleAlg=0`在共享指数编码为0时将乘数清零。

## 模板参数

| 参数 | 取值 |
| --- | --- |
| `ProblemShape` | `asc::te::shape<int64_t, int64_t, int64_t, int64_t>` |
| `BlockMmad` | 普通Fixpipe `BlockMmad`，策略为`MatmulMultiBlockFixpipeOpti<ND_ALIG_1V2_FIXPIPE, OP_TYPE_QUANT, KernelMmadRotateDualLevelQuant, 0>`，输出类型为`bfloat16_t` |
| `BlockScheduler` | 普通模式用`BlockSchedulerMatmulBasic<SchedulerShape>`，其shape为五维INT64。分组模式用`BlockSchedulerGmmNoQuant` |
| `BlockEpilogue` | `BlockEpilogueRotateQuant<bfloat16_t, YType, ScaleType, DefaultFusion<YType, bfloat16_t>, true>`，`ScaleType`占1字节 |

## 数据结构

`GemmUniversal::Params`包含以下字段。

| 字段 | 设置方式 |
| --- | --- |
| `problemShape` | 传入原始形状和每组物理旋转矩阵数 |
| `mmadParams` | 传入输入和rotation的GM地址。`oriK`、`nL1`、`nL0`均为`K`。`mL1`为调度行数，`mL0`为Cube基本块行数，`kL1=K`，`kL0`根据L0B双缓冲容量选取。设置`splitM=1`。BF16 Fixpipe的行跨度按16个元素对齐。 |
| `schedulerParams` | 分组模式设置`groupType=0`、`groupNum=E`，打开单X、单Weight、单Y，使用连续ND权重。折叠面板设置`baseN=K`、`initialM=M*(N/K)`，完整块设置`baseN=512`、`initialM=M`。 |
| `foldedGroupPanels` | 普通和分组模式的共享旋转均可设为`true`，默认值`false`选择完整一级块。组装参数时将同一值写入`epilogueParams.level0.rqPanels`。折叠时`mmadParams.mL1`以K宽折叠行为单位，`problemShape`及`epilogueParams.mx.problemShape`均取原始形状。分组调度器的`schedulerParams.matrixView`对应取`BatchTransposedA`（折叠）或`Matrix`（完整一级块）。 |
| `groupListGmAddr` | 分组列表的GM地址，仅分组模式使用 |
| `epilogueParams` | `mx`配置二级量化，`level0`配置一级归一化和可选clamp |

### Epilogue参数

Kernel统一通过`operator()(blockShape, blockCoord)`提交后处理。折叠模式的普通面板形状为`(折叠行数, K, K, 1)`，坐标M是折叠行起点。需要逐片收集的组尾形状为`(1, 有效列数, K, 1)`，有效列数大于K，坐标M、N是原始矩阵的行列起点。

- `mx`的`outGmAddr`、`scaleGmAddr`分别指向量化数据和二级尺度。`problemShape`与Kernel一致，`axis`选择尾轴，`ubDB`与`mmadParams`一致，`splitM=true`。Clamp放在`level0`，`mx.needClamp`设为`false`。
- `level0.scaleGmAddr`指向FP32尺度，`scalesPerRow=ceil(N/512)`，`rotK=K`。`tileRows`取单AIV所需行容量。`alpha`为BF16标量，取值在`(0,1)`内时将`needClamp`设为`true`。
- `roundMode`的内部编码为`4`（rint）、`0`（round）、`1`（floor）。FP4支持三种模式，FP8仅支持rint。
- `scaleAlg=0`基于最大绝对值指数选取共享尺度，适用于FP4/FP8。`scaleAlg=1`适用于FP8，块最大绝对值乘以目标最大有限值的FP32倒数，再向上选择二次幂尺度。`scaleAlg=2`适用于FP4，`dstTypeMax`取`[6,12]`中的有限值。分母为6或7时使用BF16尾数规则，其余值使用FP32除法。算法0、1的`dstTypeMax`设为0。

### UB布局

`inputPitch`以BF16元素为单位。每个AIV的Fixpipe接收槽位于UB起点，双槽时第二槽起点为半个UB。一级量化直接按行将切片写入512列的MX输入区，末块按有效列补零。每个私有工作区包含54KiB MX区和按32字节行跨度保存的FP32一级尺度。`workspaceBase`、`level0ScaleUbOffset`和`workspaceStride`以字节计。后者为零时使用一个工作区，有两个工作区时以该跨度寻址第二个。每次MX最多处理32个一级块。

**直调时的折叠面板。**普通和分组折叠面板均要求相邻K片在UB中连续存放。当前Fixpipe用`GetFixpipeRowPitch`计算BF16接收行跨度`pitch = CeilAlign(rotK, 16)`，单位为BF16元素。直调时将`level0.inputPitch`设为实际的`pitch`。支持的K（32、64、128、256）均满足`pitch == rotK`。

普通共享旋转取`width=min(N,512)`，折叠要求`N % width == 0`。检查满面板及实际尾面板。对含`r`个折叠行的面板，两个AIV各接收`ceil(r/2)`和`floor(r/2)`行，两者均须为`width/K`的整数倍。通过边界和私有UB容量检查后，核`c`从第`c`个面板开始，每轮推进启动核数个面板。其余输入使用完整一级块调度。

**直调时的容量约束。** ops-nn的Host tiling已检查工作区容量。自行组装`GemmUniversal::Params`时，调用方须在启动Kernel前校验**单个AIV一次回调收到的一级块总数**。完整块路径按该AIV本次分到的原始行数计，折叠面板路径按收到的面板所含的一级块数计。

| 一级量化私有工作区配置 | 每个AIV每次回调的一级块数上限 |
| --- | ---: |
| 单工作区，`workspaceStride=0` | 32 |
| 双工作区，`workspaceStride`为两个工作区起点之间的字节距离；两个工作区均在UB内，彼此独立且与Fixpipe接收槽无重叠 | 64 |

`ubDB`指定Fixpipe接收槽数。规划量化容量时，应以实际分配的私有工作区数为准。例如，完整块路径取`N=512`、`K=64`、`splitM=1`时，128个原始行的调度块会向每个AIV分配64个一级块。此时须分配两个独立工作区，或将调度块缩至最多64个原始行。若仍用单工作区接收这64个一级块，后32块会覆盖前32块的旋转结果，Kernel可能正常结束并输出错误的FP32一级尺度。

## 执行流程

1. 普通和分组模式均调用RDLQ专用内核。普通共享旋转采用折叠切分时，AIC使用同一旋转矩阵计算连续折叠行，AIV在本地量化并按原始行列写出。分组折叠通过GMM调度器根据真实`groupList`以`BatchTransposedA`视图分派任务。若实际组尾在对半分发时会切开一个一级块，末任务把成对的一级块按原面板处理，再按K列逐片计算最后一个一级块。每片只有一个原始行，Fixpipe将该行发给AIV0，两个AIV均归还接收槽。
2. 普通和分组模式采用完整块切分时传入`foldedGroupPanels=false`。一个任务在本核按原始行及512列收集各个K宽Fixpipe面板。末块按有效列补零。
3. 两个AIV均参与每个接收槽的READY/ACK握手。向量流水读完接收槽后返还ACK；量化私有区在上次MTE3写出结束后复用。每个一级块完成裁剪、一级归一化和MX量化，仅将三个最终输出写入GM。

## 调用示例

[RotateDualLevelQuant直调样例](../../../../examples/acl/rotate_dual_level_quant/rotate_dual_level_quant/README.md)给出完整的组件组装、UB参数、Kernel启动和输出校验。

[Kernel源码](../../../../include/blaze/gemm/kernel/kernel_rotate_dual_level_quant.h) · [Epilogue源码](../../../../include/blaze/epilogue/block/block_epilogue_rotate_quant.h)
