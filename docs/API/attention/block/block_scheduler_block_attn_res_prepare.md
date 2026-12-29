# BlockAttnResPrepare BlockScheduler

> [代码位置](../../../../include/blaze/attention/block/block_scheduler_block_attn_res_prepare.h)

`BlockSchedulerBlockAttnResPrepare<ProblemShape>`负责Phase 1 AIC+AIV模板的运行时任务切分。
`ProblemShape`按`[S,N,D,T]`解释。

## 参数

```cpp
struct Params {
    uint32_t totalWorkUnits;
    uint32_t usedCoreNum;
    uint32_t baseT;
    uint32_t baseS;
    uint32_t sTileNum;
    uint32_t mm1NAlign;
};
```

构造函数接收`(problemShape, params, validN, logicalCoreIndex)`。物理核到逻辑核的映射由Kernel完成，
Scheduler不依赖`GetBlockIdx()`，便于独立验证其调度策略。

## 调度策略

- Kernel根据运行时`validN`计算`baseT/totalWorkUnits`，Scheduler不再修改切分参数；
- Scheduler按连续区间把block近似均分给各逻辑核；
- Scheduler根据`baseT/baseS/sTileNum`生成每个`BlockInfo`；
- Scheduler根据`asc_get_sub_block_num()`与`asc_get_sub_block_id()`把一个block的S行近似均分给同组AIV。

`GetNextBlock()`返回：

```cpp
blockShape = [blockS, validN, totalD, blockT];
blockCoord = [sOffset, 0, 0, tOffset];
```

`GetAivRowRange()`再把一个block的S行近似均分给同组AIV。Scheduler不负责Tensor构造、矩阵乘、
GM搬运或跨核同步。
