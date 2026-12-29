# QuantBatchMatmul Pergroup A8W4 Example

本样例对应`kernel_wqmm_mix_pergroup.h`（T-CG per-group权重反量化Kernel）：AIV把packed
FP4权重乘per-group BF16 scale反量化成FP8写入共享L1，AIC执行FP8×FP8 MMAD，Fixpipe
乘per-channel yScale（UINT64编码）输出INT8：

```text
y = (x1 @ (x2 * x2Scale)) * yScale
```

- `variant=ND`：Weight ND（转置，`dn_ext_layout_ptn`），x2物理`(n, k)`行主序、x2Scale
  物理`(n, k/32)`行主序；
- `variant=NZ`：Weight NZ（`nz_layout_ptn` fractal），x2为`((16, k1), (32, n1))` fractal、
  nibble沿N打包，x2Scale物理`(k/32, n)`行主序。

tiling为固定单核配置（`stepM == stepN == 1`，baseM = 32/baseN = 64/baseK = 128，BL1四缓冲 +
两AIV N二分），要求`m <= 32`、`n <= 64`、`k`为32的倍数。

## 执行

```bash
bash examples/acl/common/run.sh \
    --ops=weight_quant_matmul \
    --target=quant_batch_matmul_pergroup_a8w4
```

CSV中的`variant`选择ND/NZ输入布局。数据生成与golden参见
`scripts/gen_data_pergroup_a8w4.py`（yScale的UINT64打包与Fixpipe尾数截断均按硬件语义
模拟），校验脚本`scripts/verify_result_pergroup_a8w4.py`按 ±1容差比对INT8输出。
