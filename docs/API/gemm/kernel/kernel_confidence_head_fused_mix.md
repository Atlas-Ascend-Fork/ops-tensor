# Kernel ConfidenceHeadFused Mix

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_confidence_head_fused_mix.h)

## 功能说明

`GemmUniversal`的`KernelConfidenceHeadMix`特化实现GEMV与置信度后处理融合。hidden和可选markov特征沿K逻辑拼接，与一维weight投影，加上可选bias[N] 后执行温度缩放、截断和Sigmoid，输出FP32。

```text
z = hidden @ weight[:K1] + markov_emb @ weight[K1:] + bias
u = -z / T_eff
if hasLowLimit:  u = max(u, lowLimit)
if hasHighLimit: u = min(u, highLimit)
out = 1 / (1 + exp(u))
```

缺省markov、bias对应项为零。temperature缺省或为正负零时T_eff = 1，其他值按当前值计算。

## 特殊约束

- 适用于AIC:AIV为1:2的Mix模式，每对AIV仅第一个sub-block执行后处理。
- 权重和特征同为FP16或同为BF16，temperature、bias、输出为FP32；GM数据连续。
- weight为`[K1+K2]`，特征展平为`[B*N,K]`，bias为跨batch广播的`[N]`。
- 非空K使用权重全载L1模板；调用者检查分块所需片上容量。

## 组件类型

| 组件 | 类型 |
| --- | --- |
| ProblemShape | `asc::te::shape<int64_t,int64_t,int64_t,int64_t>`，顺序为`(1,B*N,K1,K2)`。 |
| BlockMmad | [BlockMmad的ConfidenceHeadFusedPolicy偏特化](../block/block_mmad_confidence_head_fused.md) |
| BlockScheduler | [BlockSchedulerMatmulBasic](../block/block_scheduler_matmul_basic.md)，使用A全载模式。 |
| BlockEpilogue | [BlockEpilogueConfidenceHeadFused](../../epilogue/block/block_epilogue_confidence_head_fused.md) |

## Params参数结构

| 字段 | 说明 |
| --- | --- |
| problemShape | 完整问题shape。 |
| weightGmAddr / hiddenGmAddr / markovGmAddr | 权重与两段特征的GM地址。 |
| mmadParams | Cube Block参数。 |
| epilogueParams | 后处理参数。 |
| schParams | 基础调度器参数，mL1/baseM为1，nL1/baseN与Cube baseN一致，mTailCnt/nTailCnt为1。 |

`mmadParams.biasGmAddr`控制Cube bias；`epilogueParams.biasGmAddr/hasBias/biasN`供零K后处理和batch广播使用，两组参数须对应同一个可选bias[N]。

## 执行流程

1. Kernel将计算shape转为基础调度器的`(M,N,K,batch)`约定，调度器划分N tile，AIC将权重一次搬入L1。
2. AIC按K段搬运hidden、markov，在首次有效MMAD中加入bias，全部累加完成后将FP32结果写入UB。
3. AIV等待Cube就绪，执行温度、截断、Sigmoid和GM写回；跨核标志保护UB双缓冲复用。

有bias时，调度shape为`(1,N,K1+K2,B)`，每个tile限制在单个batch内；无bias时为`(1,B*N,K1+K2,1)`，沿展平行数切分。基础调度器返回的坐标通过`flattenedN = batchIdx*N + localN`转为特征和输出的偏移，bias使用`flattenedN % N`。mTailCnt/nTailCnt均为1，关闭尾轮额外拆分；实际核数由启动blockDim和总分块数决定。

例如B = 2、N = 129、baseN = 128且带bias时，展平起点为0、128、129、257，有效长度为128、1、128、1。

K1 = 0、K2 > 0时由首轮markov累加初始化bias。K1+K2 = 0时跳过Cube，以bias或零作为logits执行后处理。B = 0或N = 0时在构造调度器前返回，不访问输入数据。

## 使用示例

```cpp
Kernel kernel;
kernel(params);
```

完整参数组装见[ConfidenceHeadFused示例](../../../../examples/acl/confidence_head_fused/confidence_head_fused_mix/README.md)。
