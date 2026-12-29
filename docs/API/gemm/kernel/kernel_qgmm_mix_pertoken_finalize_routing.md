# KernelQgmmMixPertokenFinalizeRouting

## 功能与接口

本组件为arch35 pertoken全量化GroupedMatmulFinalizeRouting的`GemmUniversal`特化。AIC执行量化矩阵乘并写出split-M UB结果，AIV执行per-channel/per-token反量化、可选BF16 bias、logit加权和路由写回。

```cpp
using Policy = Blaze::Gemm::MatmulWithScaleMix<
    0, false, Blaze::Gemm::KernelQgmmMixPertokenFinalizeRouting>;
using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, AType, LayoutA,
    AscendC::Std::tuple<BType>, LayoutB, AccType, LayoutC, bfloat16_t, LayoutBias>;
using Epilogue = Blaze::Epilogue::Block::BlockEpilogueFinalizeRouting<
    OutType, AccType, float, RowIndexType, WeightScaleType, IsDeterministic,
    Blaze::Epilogue::Block::FinalizeRoutingMode::PERTOKEN>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, Mmad, Epilogue, Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>;
// Kernel kernel; kernel(params);
```

代码中的类型由调用方声明。`ProblemShape`是`(M,N,K,1)`的四维shape；调度入口由Policy的`ScheduleType`选择。

## 类型和布局

A/B的模板准入类型为INT8、FP8 E4M3FN/E5M2、HIFLOAT8，实际组合还须满足底层MMAD的类型配对要求。算子集成常用INT8×INT8、E4M3FN×E4M3FN、HIFLOAT8×HIFLOAT8。

- A：`nd_ext_layout_ptn`。
- B：`nd_ext_layout_ptn`、`dn_ext_layout_ptn`、`nz_layout_ptn`、`zn_layout_ptn`。
- INT8输入的AccType为INT32；FP8/HIFLOAT8为FP32。Epilogue的DataTypeIn必须与Mmad::L0CType一致。
- OutType为FP32或BF16；logit为FP32；WeightScaleType为FP32或BF16；rowIndex为INT32或INT64。
- 本Kernel不处理INT32 Cube bias，BF16 bias由Epilogue在scale乘法之后相加。

## Params

| 字段 | 含义 |
| --- | --- |
| `problemShape` | 全局逻辑`(M,N,K,1)` |
| `mmadParams` | `Mmad::Params`；输入A/B的GM地址，具体分块参数由Kernel组装 |
| `sharedInputParams` | `residualGm,yGmAddr,sharedInputOffset,sharedInputLen,n,batch,residualScale`；offset/len按行计 |
| `epilogueParams` | 输出、scale、bias、logit、rowIndex和可选确定性workspace地址 |
| `groupListGmAddr` | INT64分组列表 |
| `gmmParams` | 下述`GmmTiling` |

`GmmTiling`字段按声明顺序为：

```cpp
uint32_t groupNum, batch, sharedInputOffset, sharedInputLen;
float residualScale;
uint32_t baseM, baseN, baseK, kAL1, kBL1, l1BufferNum;
uint8_t hasBias, dbL0C, groupListType;
uint32_t deterWorkspaceSize, coreNum;
```

baseM/baseN/baseK和kAL1/kBL1均以矩阵元素数计，deterWorkspaceSize以字节计；coreNum是实际启动的AIC核数。hasBias与bias指针须一致。ScaleB、logit、rowIndex为必需数据，ScaleA为nullptr时跳过逐token scale。

## 输出初始化和计算顺序

调用方须在每次调用前清零输出y。Kernel在开始矩阵乘前，将shared input区间按residualScale写入y。随后按group和调度tile计算，AIC/AIV使用成对同步保护结果UB。

每个INT8累加结果先转换为FP32；依次乘ScaleB、可选ScaleA，再加可选bias，最后乘logit并路由到y。具体转换和写回规则见[Epilogue](../../epilogue/block/block_epilogue_finalize_routing.md)。

## 确定性模式

`IsDeterministic=false`使用Epilogue原子写回。`IsDeterministic=true`将每个输入行贡献先写入workspace，再按输入行次序归并。输出行按`rowIndex % (2*coreNum)`分配给AIV；并行调用的coreNum必须与实际启动配置一致。

调用方必须设置`gmmParams.deterWorkspaceSize`和`epilogueParams.workspaceGmAddr`。地址指向用户workspace，不含系统workspace偏移。有效行窗口为：

```text
windowRows = floor(deterWorkspaceSize / (N * sizeof(OutType)) / baseM) * baseM
```

windowRows至少为baseM。每个专家的M按当前窗口剩余行数分段，所有核按相同的分段边界同步；窗口写满后先按输入行顺序归并，再复用workspace。单个专家可以跨越多个窗口。workspace可写且大小不少于deterWorkspaceSize，调用方须避免与输出/输入重叠。该组件只提供pertoken的确定性处理，不为MX或A8W4提供该模式。

## 相关资料

[组件总览](./grouped_matmul_finalize_routing.md)；[实现](../../../../include/blaze/gemm/kernel/kernel_qgmm_mix_pertoken_finalize_routing.h)。
