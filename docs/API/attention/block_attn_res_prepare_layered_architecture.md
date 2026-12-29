# BlockAttnResPrepare分层结构说明

## 边界

本文描述Phase 1混合AIC+AIV模板在ops-tensor中的公共组件。算子原型、Host Tiling、外部Kernel
入口和TilingData位于ops-transformer。

- 数据输入输出和中间计算均为FP32，`validBlocks`为UINT64；
- 问题形状统一为`[S,N,D,T]`；
- Attention模板使用仓内`AttentionUniversal`，不继承或特化`GemmUniversal`；
- 两个矩阵乘复用GEMM的基础`BlockMmad`，由tuple组合，不新增算子专用MMAD。

## 依赖与职责

```text
ops-transformer kernel entry
    |  显式组装 problemShape 和四组组件 Params
    v
AttentionUniversal specialization
    |-- Kernel: runtime token 合并、Tensor 构造、阶段编排、跨核同步、逻辑核映射
    |-- Scheduler: block 分配、BlockInfo 生成、AIV 行切分
    |-- MMAD tuple: MM1(Q*V^T)、MM2(E*V)
    `-- Epilogue: V 归约、RMS、softmax、空输入
            |-- Epilogue::Tile: ReduceSquare/RmsSoftmax/InitializeEmptySoftmax
            `-- Gemm::Tile: FillUb
```

依赖保持单向：

```text
attention kernel -> attention block / epilogue block / epilogue tile / gemm block / gemm tile
gemm -X-> attention
```

## 文件

| 层 | 文件 | 作用 |
| --- | --- | --- |
| Policy | `include/blaze/attention/policy/dispatch_policy.h` | 编译期选择BlockAttnResPrepare特化 |
| Universal | `include/blaze/attention/kernel/kernel_universal.h` | Attention主模板 |
| Kernel | `include/blaze/attention/kernel/kernel_block_attn_res_prepare.h` | 顶层组件组合和流水编排 |
| Scheduler | `include/blaze/attention/block/block_scheduler_block_attn_res_prepare.h` | T/S block调度 |
| Epilogue | `include/blaze/epilogue/block/block_epilogue_block_attn_res_prepare.h` | AIV后处理 |
| Epilogue Tile | `include/blaze/epilogue/tile/{reduce_square,rms_softmax,initialize_empty_softmax}.h` | 后处理Tensor级向量原语和架构分发 |
| GEMM Tile | `include/blaze/gemm/tile/compute.h` | 计算原语聚合头，提供通用UB清零（`FillUb`）等原语 |
| UT | `tests/ut/op_kernel/block_attn_res_prepare/` | 参数契约、Scheduler和数值验证 |

没有独立的`kernel_block_attn_res_prepare_params.h`。每个组件在自己的头文件内定义`Params`，顶层Kernel
只做组合。

## 参数所有权

```cpp
Kernel::Params {
    problemShape;       // [S,N,D,T]
    mm1Params;          // MM1 地址、L1/L0 切分、stage
    mm2Params;          // MM2 地址、L1/L0 切分、stage
    epilogueParams;     // 后处理地址、D/UB/workspace 参数、epsilon
    schedulerParams;    // work units、逻辑核数和 T/S 调度参数
}
```

ops-transformer从TilingData显式填充这些结构。MMAD参数不由Tensor Kernel根据base block再推导；
Scheduler也不读取整份算子TilingData。

## Scheduler

Kernel首先计算逻辑核：

```text
AIC: logicalCoreIndex = GetBlockIdx()
AIV: logicalCoreIndex = GetBlockIdx() / GetTaskRation()
```

Kernel根据运行时`validN`和`mm1NAlign`决定是否扩大Host的token group，然后把更新后的调度参数与
`logicalCoreIndex`传给Scheduler。Scheduler只生成BlockInfo，并把block连续均分到逻辑核。

```text
sBlockIdx = blockIdx % sTileNum
tBlockIdx = blockIdx / sTileNum
blockShape = [blockS, validN, totalD, blockT]
blockCoord = [sOffset, 0, 0, tOffset]
```

## MMAD tuple

tuple元素0为MM1：

```text
Q[blockS,D] * VGrouped[D,blockT*validN]
    -> dot[blockS,blockT*validN]
```

Residual使用batched `DNExt` B Tensor，基础`BlockMmad`把各token的B数据沿BL1 N方向拼接。
该能力由MM1的`NON_CONTIGUOUS_TYPE_BATCHED_B`策略显式开启；默认`BlockMmad`和MM2不进入该分支。

tuple元素1为MM2：

```text
E[blockS,validN] * V[validN,validD]
    -> numerator[blockS,validD]
```

MM2对每个token、每个D tile执行，Fixpipe直接写最终GM。

## AIV Epilogue

对每个token：

```text
sumSquare[n] = sum_d V[n,d]^2
rms[n]       = sqrt(sumSquare[n] / D + epsilon)
z[s,n]       = dot[s,n] / rms[n]
max[s]       = max_n z[s,n]
E[s,n]       = exp(z[s,n] - max[s])
sum[s]       = sum_n E[s,n]
```

Epilogue的公开阶段函数都接收Tensor。UB offset、长度和stride只在组件内部由Tensor Layout和Params
构造，不暴露给调用者。

## Workspace与同步

Workspace逻辑布局：

```text
per logical core:
| dot workspace | E slot 0 | E slot 1 |
```

Kernel先创建`[usedCoreNum,workspacePerCoreElems]` GM Tensor，再按逻辑核`Slice()`。同组AIC/AIV使用
同一slice。

跨核同步有三类：

- `dot ready`：MM1完成后AIC通知两个AIV；
- `E ready`：两个AIV都写完自己的S行后，AIC才执行MM2；
- `E buffer free`：MM2消费完成后，AIC释放对应ping/pong slot。

## 空输入

`validBlocks == 0`时不执行MM1/MM2。AIV0遍历本逻辑核的输出block，把`numerator`、`logitMax`和
`expSum`全部写0；兄弟AIV空闲。纯AIV模板和混合模板使用相同契约。
