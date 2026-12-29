# QuantBatchMatmul MIX Example

本样例对应UT wrapper `qbmm_mix.h`，覆盖两个Kernel：

- `variant=batch`：`kernel_qbmm_mix.h`；
- `variant=without_batch`：`kernel_qbmm_mix_without_batch.h`。

A/B为INT8，A scale为per-token FP32 `[M]`，B scale为per-channel FP32 `[N]`。AIC计算INT32
累加结果，AIV执行反量化并输出FP16。scale使用非单位值，以验证其地址和布局是否正确。

## 执行

```bash
bash examples/acl/common/run.sh \
    --ops=quant_batch_matmul \
    --target=quant_batch_matmul_mix
```

CSV中的`variant`用于选择支持Batch广播的`batch`实现或Batch固定为1的
`without_batch`实现。
