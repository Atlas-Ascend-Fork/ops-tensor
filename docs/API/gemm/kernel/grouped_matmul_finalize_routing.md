# GroupedMatmulFinalizeRouting组件使用指南

## 适用范围

本组组件面向Ascend950、DAV_3510（arch35），在分组矩阵乘之后执行logit加权和路由累加。组件属于device侧C++接口，不解析aclTensor，不执行算子Host的类型、形状和workspace校验。调用方负责提供合法的模板组合、存储格式和tiling。

| 数据流 | 输入与权重 | 计算组件 | Kernel入口 |
| --- | --- | --- | --- |
| pertoken全量化 | INT8、FP8 E4M3FN、HIFLOAT8的同类型输入；A为ND，B可按组件能力配置ND/DN/NZ/ZN | `BlockMmad<MatmulWithScaleMix<...>>` | `GemmUniversal<ProblemShape, Mmad, Epilogue, Scheduler>` |
| MX全量化 | 同为MXFP8或同为MXFP4；A为ND，B可配置ND/DN/NZ/ZN | `BlockMmad<GroupedMatmulWithScaleMx<...>>` | `GemmUniversal<ProblemShape, Mmad, tuple<Prologue,Epilogue>, Scheduler>` |
| MX A8W4 | FP8 E4M3FN × packed FP4 E2M1；A为ND，B为转置WeightNZ | `BlockMmad<GroupedMatmulFinalizeRoutingWithWeightQuantMx,...>` | `GmmWqgmmMxFinalizeRoutingKernel` |

以上pertoken列列出算子集成使用的组合；组件模板还允许E5M2等类型，其模板准入不等同于aclnn接口支持范围。MX WeightNZ的数据类型限制见[MX Kernel](./kernel_qgmm_mx_mix_finalize_routing.md)。

## 张量语义

逻辑输入A为`[M,K]`，分组数为E，每组逻辑权重为`[K,N]`，输出为`[batch,N]`。groupList、logit和rowIndex分别描述专家分组、输入行权重和输出行映射。

- `groupListType=0`：INT64累计行数列表，非递减，末项为M；相邻值相等表示空组。
- `groupListType=1`：INT64行数列表，每项非负，总和为M。
- logit含M个元素；rowIndex含M个元素。除A8W4的负索引跳过规则外，rowIndex必须落在`[0,batch)`。
- shared input为BF16，逻辑形状为`[sharedInputLen,N]`。其第0行写入y的`sharedInputOffset`行，先乘`residualScale`，随后与路由贡献累加。
- `sharedInputOffset`、`sharedInputLen`、batch的单位均为行；`0 <= offset`且`offset+len <= batch`。len为0时不读取shared input。
- pertoken的ScaleB为每组每列一个元素，逻辑`[E,N]`；可选ScaleA为每输入行一个FP32元素`[M]`。ScaleB为FP32或BF16，bias为可选BF16 `[E,N]`。
- MX ScaleA/ScaleB为E8M0，每32个K元素共享一个scale；尾K的scale存储须满足K64对齐。ScaleA为`[M,ceil(K/64),2]`；非转置ScaleB为`[E,ceil(K/64),N,2]`，转置ScaleB为`[E,N,ceil(K/64),2]`。

非转置B的逻辑存储为`[E,K,N]`；转置B为`[E,N,K]`。NZ/ZN的padding和组跨度由权重dtype、布局共同确定，不能用逻辑元素数代替存储字节数。FP4两个元素占一个字节。

## 调用次序

1. 选择Kernel、Mmad、Epilogue和Scheduler的模板组合。
2. 填入当前设备的核数、分组参数、合法的M/N/K分块及GM地址；FP4地址偏移以packed存储换算。
3. 分配并清零输出，分配可选workspace，构造Kernel的`Params`。
4. 通过`KERNEL_TYPE_MIX_AIC_1_2`启动，一个AIC配两个AIV，调用Kernel的`operator()`。
5. 等待stream完成后读取输出。包含原子累加的路径不承诺不同调度之间逐位一致。

三个数据流均要求调用方在每次启动前清零输出y。Kernel的shared input处理仅覆盖对应窗口，随后epilogue将路由贡献累加到y。单独调用epilogue时，也须由调用方准备正确的输出初值。

## Tiling与资源

baseM/baseN/baseK、kAL1/kBL1、MX scaleKL1均按原始维度元素数计量；scaleKL1不是E8M0元素个数。对齐、L0/L1/UB容量和事件编号必须与选定组件一致。MX scale窗口应覆盖完整K64块，并与操作数K分块配套。

MX和pertoken epilogue的缓冲按最大M = 128、N = 256规划，调用方不能超出对应布局容量。A8W4使用专用的M ≤ 256、N ≤ 256 tile和固定UB分区，其kernel配套构造L1参数。相同核上的组件不得在缓冲生命周期内占用同一UB地址或相同事件编号。

确定性pertoken调用须为Kernel和Epilogue同时配置workspace、deterWorkspaceSize和实际AIC核数，详见[pertoken Kernel](./kernel_qgmm_mix_pertoken_finalize_routing.md)。

## 使用示例与测试

- [GMMFR直调示例](../../../../examples/acl/grouped_matmul/grouped_matmul_finalize_routing/README.md)：统一目标覆盖pertoken、MX WeightND、MX WeightNZ和A8W4，包含FP32/BF16输出。
- [Kernel UT](../../../../tests/ut/op_kernel/grouped_matmul_finalize_routing/README.md)：组件组装和CPU仿真执行检查。
- 三种量化模式共用[BlockEpilogueFinalizeRouting](../../epilogue/block/block_epilogue_finalize_routing.md)。Pertoken和A8W4使用[ProcessSharedInput](../../epilogue/tile/arch35/process_shared_input.md)。
