# GmmWeightQuantMxEpilogueKernel

## 功能与类型

本组件在arch35执行FP8 E4M3FN激活与packed FP4权重的分组矩阵乘，并完成logit加权与FP32路由累加。AIV将packed FP4转换为FP8并写入L1；AIC通过公共MX BlockMmad执行矩阵乘，结果经split-M Fixpipe写入UB。

AType为`fp8_e4m3fn_t`；BType为`fp4x2_e2m1_t`或组件模板允许的`fp4x2_e1m2_t`。算子集成使用E2M1。ScaleA/ScaleB均为E8M0，bias/shared input为BF16，logit/y为FP32，rowIndex为INT64。A使用ND，B使用转置WeightNZ（`zn_layout_ptn`）；不提供非转置B或BF16输出入口。

## 组件组装

```cpp
using Policy = Blaze::Gemm::GroupedMatmulFinalizeRoutingWithWeightQuantMx;
// Mmad 的 A/B 参数分别是 (数据类型, E8M0)，layout 参数是对应二元 tuple。
using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, ATypes, ALayouts, BTypes, BLayouts,
    float, asc::te::nd_ext_layout_ptn, bfloat16_t, asc::te::nd_ext_layout_ptn>;
using Kernel = Blaze::Gemm::Kernel::GmmWqgmmMxFinalizeRoutingKernel<
    ProblemShape, Mmad, Scheduler, WeightPrologue, Epilogue, OutputInit>;
```

`ProblemShape`为三维`(K,N,groupNum)`，不能与全量化Kernel的`(M,N,K,1)`混用。Scheduler使用`BlockSchedulerWqgmmNResplit`；WeightPrologue、OutputInit分别使用本头文件的`GmmWqgmmFrWeightPrologue`、`GmmWqgmmFrOutputInit`；Epilogue的Mode为A8W4。

## Params

### GELU MX量化复用

`GmmWeightQuantMxEpilogueKernel<ProblemShape, Mmad, Scheduler, WeightPrologue, Epilogue, OutputInit, true>`
复用同一套权重预取、MX矩阵乘和Fixpipe同步流程，后处理使用
`BlockEpilogueGeluTanhMxQuant<OutputType, float>`，由Kernel在epilogue参数中配置共享UB和输入缩放，
输出`(M,N)`的FP8数据和E8M0 scale。
该分支不执行路由输出初始化或路由参数预取。原有`GmmWqgmmMxFinalizeRoutingKernel`名称保留为默认路由模式的别名。

GELU集成使用`GmmWqgmmFrWeightPrologue<AType, BType, BiasType>`读取K0 = 32的packed FP4权重。
GMMAQ使用16对齐的M分块，保证两个AIV分担输出时的行边界。调度器的`mAlignment`默认为1，沿用存量调度。

| 字段 | 含义 |
| --- | --- |
| `problemShape` | `(K,N,groupNum)` |
| `mmad` | ScaleA/ScaleB、bias、A、y等GM地址；L1分区及动态K由Kernel配置 |
| `scheduler` | N主块/两级尾块数量与宽度、核数、baseM、N |
| `prologue.ptrB` | 连续packed FP4权重的基址 |
| `epilogue` | 输出、logit、rowIndex地址；`nSize`是完整N，不是tile N |
| `outputInit` | 输出与shared input的初始化范围 |
| `ptrGroupList` | INT64分组列表 |
| `groupListType` | 0为累计行数，1为每组行数 |
| `hasBias` | 是否读取BF16 bias；与bias地址一致 |

`outputInit`的字段按顺序为：

```cpp
float* ptrY;
bfloat16_t* ptrSharedInput;
uint64_t nSize, sharedInputOffset, sharedInputLen;
float sharedInputWeight;
```

GM指针具有`__gm__`地址空间。nSize是列数，sharedInputOffset/sharedInputLen以行为单位。无shared input时len为0，ptrSharedInput可为nullptr。

## 存储与执行约束

- WeightNZ的K0 = 32、N0 = 16。K必须为32的倍数，N必须为16的倍数；每组packed FP4权重占`K*N/2`字节，各组连续存放。逻辑转置权重`[N,K]`存为`[K/32,N/16,16,32]`的分形排列，不支持通过扩大组间存储步长补齐不对齐的K/N。
- ScaleA为`[M,ceil(K/64),2]`；ScaleB为`[E,N,ceil(K/64),2]`。分组A/ScaleA/logit/rowIndex的行偏移按groupList推进。
- tile M/N不超过256；scheduler的coreNum与实际启动AIC核数相同。空专家不生成计算tile。
- kernel为每个tile选择ka/kb/k0，并保证AIC/AIV使用相同的权重K分块；公共BlockMmad由AIC搬运ScaleB。
- 输出/权重转换共用部分UB，必须使用配套组件的缓冲与同步协议。rowIndex预取使用242 KiB起的两个1 KiB槽，logit使用244 KiB起的两个512 B槽。
- AIV在当前tile的前两段权重处理后预取当前tile的路由参数，再消费上一tile。Fixpipe写UB前，AIC等待两个AIV释放输出区域。
- FP32累加结果经Epilogue乘以64，再乘logit。该因子用于恢复权重转换的计算比例，调用方不应再乘一次。
- 非负rowIndex必须小于batch；负rowIndex跳过对应行的路由贡献。写回采用FP32原子加，不提供确定性模板入口。

## 使用方法

`Kernel kernel; kernel(params);`必须位于`KERNEL_TYPE_MIX_AIC_1_2`入口内。调用方须在每次调用前清零y；OutputInit仅在shared input区间写入缩放值。最终输出是该初值与所有路由贡献之和。

完整组装示例见[量化直调示例](../../../../examples/acl/grouped_matmul/grouped_matmul_finalize_routing/README.md)。[实现文件](../../../../include/blaze/gemm/kernel/kernel_wqgmm_mx_mix_finalize_routing.h)。
