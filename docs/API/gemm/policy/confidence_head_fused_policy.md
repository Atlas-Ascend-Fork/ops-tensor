# ConfidenceHeadFused Policy

> [代码位置](../../../../include/blaze/gemm/policy/dispatch_policy.h)

## 功能说明

`ConfidenceHeadFusedPolicy`通过`ScheduleType=KernelConfidenceHeadMix`选择[GEMV Mix Kernel](../kernel/kernel_confidence_head_fused_mix.md)。

## 模板参数

```cpp
template <uint32_t FullLoadMode_ = A_FULL_LOAD_MODE, bool IsAtomicAdd_ = false,
          bool HasMarkov_ = false>
struct ConfidenceHeadFusedPolicy;
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| FullLoadMode_ | uint32_t | 全载模式，默认A权重全载。 |
| IsAtomicAdd_ | bool | 是否采用原子累加，默认false。 |
| HasMarkov_ | bool | 是否包含第二段Markov特征，默认false。 |

对应静态成员为`FULL_LOAD_MODE`、`IS_ATOMIC_ADD`、`HAS_MARKOV`。当前[BlockMmad偏特化](../block/block_mmad_confidence_head_fused.md)匹配`ConfidenceHeadFusedPolicy<A_FULL_LOAD_MODE, false, HasMarkov_>`，采用A全载、非原子输出；bias由运行时可选指针控制。

## Shape下标常量

以下常量定义于[common_utils.h](../../../../include/blaze/gemm/utils/common_utils.h)，位于`Blaze::Gemm`命名空间。

| 常量 | 值 | 说明 |
| --- | --- | --- |
| CONFIDENCE_HEAD_K_EMBED | 2 | ProblemShape中hidden的K下标。 |
| CONFIDENCE_HEAD_K_MARKOV | 3 | ProblemShape中markov的K下标。 |
