# ConfidenceHeadFused Mix示例

## 功能说明

组装GEMV Cube Block、Scheduler和Epilogue，实现hidden/markov投影、可选FP32 bias、温度缩放、截断和Sigmoid。输入为连续FP16/BF16，输出为FP32；bias[N] 在batch间广播。

温度缺省或为正负零时按1计算，其他值使用当前值。clamp作用于指数输入，先下限、后上限截断，none表示省略该侧。K = 0时以bias或零作为logits；空batch/N返回空输出。

## 执行方式

在仓库根目录加载CANN环境后执行：

```bash
bash examples/acl/common/run.sh --ops=confidence_head_fused --target=confidence_head_fused_mix
```

公共入口根据[CSV用例](confidence_head_fused_mix.csv)和[参数映射](confidence_head_fused_mix.conf)生成数据、执行设备程序并校验结果。

| CSV字段 | 说明 |
| --- | --- |
| n / batch | 每个batch的行数与batch数。 |
| k_embed / k_markov | hidden和markov的K。 |
| dtype | float16或bfloat16。 |
| has_markov | 是否传入markov；false时k_markov须为零。 |
| temperature | none或FP32数值，生成对应设备输入。 |
| bias | 是否生成 [N] FP32 bias。 |
| clamp_low / clamp_high | none或FP32截断阈值。 |

保留8条代表用例，覆盖FP16/BF16、双段多轮K、batch bias、markov-only、空markov、零K、温度零值、单侧截断和空输出。

## 代码结构

| 文件 | 说明 |
| --- | --- |
| [confidence_head_fused_mix.cpp](confidence_head_fused_mix.cpp) | 参数解析、设备容量检查、组件组装与Kernel启动。 |
| [gen_data.py](../scripts/gen_data.py) | 生成量化后的FP16/BF16输入及FP32 Golden。 |
| [reference.py](../scripts/reference.py) | CPU投影与后处理计算。 |
| [verify_result.py](../scripts/verify_result.py) | 校验FP32输出长度与精度，生成校验结果。 |

## Blaze组件

组件接口见[Kernel ConfidenceHeadFused Mix](../../../../docs/API/gemm/kernel/kernel_confidence_head_fused_mix.md)。示例配置baseN = baseK = 128、kL1 = 256、L1四缓冲和L0C双缓冲。启动前检查L1、L0、BiasTable和UB容量，仅支持权重全载L1的输入。

## 精度校验

Golden使用量化后的输入，以FP32完成投影与后处理。设备在温度缩放和clamp后内联执行`Exp/Adds/Div`，最后一步保留默认的非精确Div；存量Sigmoid使用精确Div，两者不要求逐位一致。本示例保持现有`atol=1e-4`、`rtol=1e-3`，不因实现拆分放宽阈值。逐元素满足`abs(actual-golden) <= 1e-4 + 1e-3*abs(golden)`，并检查输出长度与非有限值；空输出按长度零校验。设备输出和Golden分别为output/npu_out.bin、output/cpu_output.bin，校验结果写入output/verify_metrics.json。
