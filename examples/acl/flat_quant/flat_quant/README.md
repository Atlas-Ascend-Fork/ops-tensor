# FlatQuant Example

本样例演示`Blaze::Attention::Kernel::AttentionUniversal`（FlatQuant特化，
`kernel_flat_quant.h`）的完整可执行用法。算子语义：

- 输入：`x [K, M, N]`（BF16）、`P1 [M, M]`、`P2 [N, N]`（BF16，可选）；
- 计算：`y[b] = P1 @ x[b] @ P2`（`hasP2=false`时退化为`P1 @ x[b]`）；
- 输出：MMAD结果经AIV epilogue做MX动态量化——FP4 (E2M1) 打包值
  `npu_y.bin`（每字节两个nibble，低半字节为偶数下标元素）+ 每32元素一组的
  E8M0 scale `npu_scale.bin`。

样例覆盖：

- AIC/AIV混合执行（`KERNEL_TYPE_MIX_AIC_1_2`，块内cube/vector握手同步）；
- `iterBatch`（单tile内多batch迭代，UB中级联多个batch结果）；
- 多轮tile调度（`K / iterBatch > blockNum`时的AIC↔AIV双向同步轮转）；
- 尾轮混合`iterBatch`（tail tile的batch数自适应）；
- `hasP2=false`路径（跳过第二个矩阵乘）。

## 形状约束

`M`、`N`为16的倍数，`M*N`为64的倍数且不超过4096（epilogue UB中
scaleBlock缓冲的上限），`iterBatch*M*N <= 32768`（L0C上限）。Kernel以固定
8个block启动，实际参与计算的block数由`BlockSchedulerFlatQuant`决定。

## 执行

```bash
bash examples/acl/common/run.sh --ops=flat_quant
```

用例定义见`flat_quant.csv`。数据生成（`scripts/gen_data.py`）使用近正交矩阵
（QR分解）作为`P1/P2`，并以FP32 einsum生成量化前的golden参考；
校验（`scripts/verify_result.py`）将NPU输出按其自身scale反量化后与golden
比对（容差为1.1倍组scale，覆盖FP4舍入与BF16舍入），scale字节与golden
推导的DYN_DTYPE_RANGE指数允许 ±1偏差（组内amax的1 ulp BF16差异）。

## 代码结构

```text
flat_quant/
├── flat_quant.cpp     # kernel entry + host 侧 GM 管理
├── flat_quant.conf    # 参数路由配置
├── flat_quant.csv     # CSV 测试用例
└── README.md          # 本文档
```
