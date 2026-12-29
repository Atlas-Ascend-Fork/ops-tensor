# mat_mul_iterbatch Example

## 概述

本示例演示基于Blaze框架的IterBatch MatMul载入模版在昇腾NPU上的实现。该模版将多个batch同时驻留L1并在L0流水线中流水处理：每核每主循环处理`iterBatchL1`个batch，kernel将下一组GM→L1预取与当前组MMAD重叠执行；输出支持ON_THE_FLY（L0C→GM直接fixpipe）与ND_FIXPIPE_1_2（L0C→UB多帧fixpipe + AIV后处理ND写回）两种输出方式。适用于A/B/C batch维度完全一致的批量矩阵乘场景。

- **算子**: mat_mul
- **场景**: mat_mul_iterbatch
- **算法特点**: iterbatch L1/L0流水线 + 跨tile L1预取 + bias广播；支持FP16/BF16/FP32
- **参考实现**: 基于Blaze框架`blaze/gemm/kernel/kernel_matmul_iterbatch.h`

## 支持架构

| 架构     | SoC       | 支持状态 |
| -------- | --------- | -------- |
| dav-3510 | Ascend950 | ✅       |

## 使用约束

- 输入A shape: `[batch, M, K]`（transA = false）或`[batch, K, M]`（transA = true）
- 输入B shape: `[batch, K, N]`（transB = false）或`[batch, N, K]`（transB = true）
- 输出C shape: `[batch, M, N]`
- 数据类型：float16, bfloat16, float32
- batch约束：A/B/C的batch维度必须完全一致（无广播；广播语义请使用`mat_mul_iterbatch_broadcast`）
- bias: 1D向量，大小必须等于n或0（无bias）
- L1容量约束：`iterBatchL1`组的A/B/bias总量不超过L1单缓冲区（host tiling自动推导）

## 输出模式

| mode | 名称           | 任务类型   | 数据通路                                                     |
| ---- | -------------- | ---------- | ------------------------------------------------------------ |
| 0    | ON_THE_FLY     | AIC_ONLY   | MMAD后逐tile多帧fixpipe L0C→GM（Tensor API批量拷贝）     |
| 2    | ND_FIXPIPE_1_2 | MIX_AIC_1_2 | AIC多帧fixpipe L0C→UB，AIV经CrossCore握手消费UB并ND写回GM |

## IterBatch流水线说明

```text
标准 BMM:   逐 batch 串行处理，每个 batch 独立完成 L1 加载 → L0 计算
IterBatch:  多个 batch 同时驻留 L1，在 L0 流水线中交错计算
Preload:    组 i 计算期间（MTE1/M/FIX），组 i+1 的 GM→L1（MTE2）预取
            至另一 L1 半区，隐藏 GM→L1 延迟
```

**iterbatch参数**：

| 参数        | 层级      | 含义                                          |
| ----------- | --------- | --------------------------------------------- |
| iterBatchL1 | L1缓存   | 同时驻留L1的batch数，控制L1数据复用深度 |
| iterBatchL0 | L0流水线 | L0流水线并行batch数，控制计算重叠深度      |

**batch调度**（与源iterbatch模版一致）：

| 循环   | 每core batch数                                                  |
| ------ | ----------------------------------------------------------------- |
| 主循环 | iterBatchL1                                                       |
| 尾循环 | 每个核从自身blockIdx起以blockNum为步长处理tile，尾组batch数为余数 |

## CSV驱动测试

### 执行方式

通过统一入口驱动，自动完成编译、数据生成、kernel执行和精度验证：

```bash
bash examples/acl/common/run.sh --ops=batch_mat_mul --target=mat_mul_iterbatch
```

### 测试用例定义

测试用例定义在`mat_mul_iterbatch.csv`中，格式如下：

```csv
casename,m,k,n,batch,batchA,batchB,mode,bias,dtype,transA,transB,hf32
iterbatch_fp16_otf,64,64,160,64,64,64,0,0,float16,false,false,false
iterbatch_fp16_mix,64,64,160,64,64,64,2,0,float16,false,false,false
...
```

## 支持范围

| 维度         | 支持范围                                                     |
| ------------ | ------------------------------------------------------------ |
| 数据类型     | float16, bfloat16, float32                                   |
| 转置         | transA/transB任意组合                                       |
| 输出方式     | ON_THE_FLY（mode = 0）、ND_FIXPIPE_1_2（mode = 2）                |
| batch        | A/B/C batch维度一致，batch ≥ 1                              |
| bias         | bias向量大小，必须等于n或0（无bias）                     |
| 尾块         | M/K/N非16对齐由fixpipe/搬运边界处理                       |
| 非连续innerBatch | 暂不支持（B非连续场景待扩展）                           |

## 组件构成

| 组件            | 路径                                                        | 说明                                  |
| --------------- | ----------------------------------------------------------- | ------------------------------------- |
| Kernel          | `blaze/gemm/kernel/kernel_matmul_iterbatch.h`   | 完整kernel入口（AIC流水线 + AIV后处理调度） |
| Block MMAD      | `blaze/gemm/block/block_mmad_matmul_iterbatch.h`             | Block级矩阵乘（标志位轮次预取流水） |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_iterbatch.h`        | batch分组调度器              |
| Epilogue        | `blaze/epilogue/block/block_epilogue_iterbatch.h`     | AIV侧UB消费与ND写回（MIX模式）   |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h`                       | 派发策略（`MatmulIterBatch<FixpOpt>`） |
| Example         | `mat_mul_iterbatch.cpp`                               | host侧运行器（读bin/写bin）         |
| 数据生成        | `../scripts/gen_data.py`                                   | 输入与CPU golden（与broadcast共用）|

## 文件结构

```text
mat_mul_iterbatch/
├── mat_mul_iterbatch.cpp         # host 侧运行器（读 bin/写 bin）
├── mat_mul_iterbatch.conf        # 参数路由配置
├── mat_mul_iterbatch.csv         # CSV 测试用例
└── README.md                     # 本文档

../scripts/
└── gen_data.py                    # 数据生成与 CPU golden（与 broadcast 共用）
```
