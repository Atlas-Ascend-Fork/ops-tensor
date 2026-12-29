# grouped_matmul_no_quant

非量化Grouped MatMul样例，直接调用Blaze Tensor API kernel（`blaze/gemm/kernel/kernel_grouped_matmul.h`），
覆盖`aclnnGroupedMatmulV5`（Ascend 950）非量化场景矩阵。

## 功能说明

| 维度 | 取值 | 说明 |
| ---- | ---- | ---- |
| groupType | -1 / 0 / 2 | 不分组（m-m-m）/ M轴分组 / K轴分组 |
| groupListType | 0 / 1 / 2 | 累积和（cumsum）/ 各组大小（count）/ 稀疏`[E, 2]`对（仅M轴分组） |
| weightFormat | ND / NZ | ND连续排布 / FRACTAL_NZ亲和排布 |
| dtype | float16 / bfloat16 / float32 | x、weight、bias、y同dtype |

### 场景组合（对齐aclnnGroupedMatmulV5 Ascend 950非量化支持表）

| groupType | x | weight | y | 说明 |
| :---: | :---: | :---: | :---: | ---- |
| -1 | 多 | 多 | 多 | 不分组，groupList必须为空 |
| 0 | 单 | 单 | 单 | M轴分组s-s-s，weight为`[G, K, N]`单tensor |
| 0 | 单 | 多 | 单 | M轴分组s-m-s，weight为2D tensor list |
| 0 | 多 | 多 | 单 | M轴分组m-m-s，tiling侧归一化为不分组语义（kernel不读groupList，M取自各x描述符） |
| 2 | 单 | 单 | 单 | K轴分组s-s-s，x转置为`[K, M]`，y为`[G, M, N]`，不支持bias |
| 2 | 单 | 多 | 多 | K轴分组s-m-m，y为2D tensor list，不支持bias |

groupListType = 2（稀疏`[E, 2]`，非零组前置）仅支持M轴分组；M轴分组的s-s-s / s-m-s按第一列实际组索引
定位weight/bias，m-m-s则完全走dense寻址。K轴分组为空组（size = 0）时由AIV路径补零输出。

## 约束

- NZ weight要求`k % 16 == 0`且`n % (32 / dtypeSize) == 0`；**K轴分组不支持NZ weight**。
- K轴分组不支持bias；不分组（m-m-m）不传groupList。
- M轴分组groupList各组尺寸之和须等于x第一维；K轴分组须等于K。

## 执行方法

```bash
# 从仓库根目录
./build.sh --examples --ops=grouped_matmul --target=grouped_matmul_no_quant

# 或直接使用统一入口
bash examples/acl/common/run.sh --ops=grouped_matmul --target=grouped_matmul_no_quant
```

## 用例表（CSV）

| 用例 | 场景 |
| ---- | ---- |
| mgroup_sss_offset_nd_fp16_bias | M分组s-s-s，cumsum，ND，fp16，bias |
| mgroup_sss_count_nd_fp32 | M分组s-s-s，count，ND，fp32 |
| mgroup_sss_sparse_nd_fp16 | M分组s-s-s，稀疏（含空组截断），ND，fp16 |
| mgroup_sss_sparse_nz_bf16_bias | M分组s-s-s，稀疏，NZ weight，bf16，bias |
| mgroup_sms_count_nd_bf16_bias | M分组s-m-s，count，ND，bf16，bias |
| mgroup_sms_sparse_nd_fp16 | M分组s-m-s，稀疏（按实际组索引选weight），ND，fp16 |
| mgroup_sms_offset_nz_fp16 | M分组s-m-s，cumsum，NZ weight，fp16 |
| mgroup_mms_count_nd_fp16 | M分组m-m-s，count，ND，fp16 |
| mgroup_mms_sparse_nd_fp16 | M分组m-m-s，稀疏groupList（kernel不读取，dense回退），ND，fp16 |
| mgroup_mms_sparse_nz_bf16_bias | M分组m-m-s，稀疏groupList，NZ weight，bf16，bias |
| kgroup_sss_offset_nd_fp16 | K分组s-s-s，cumsum，ND，fp16 |
| kgroup_sss_count_nd_bf16_empty | K分组s-s-s，count（含空组AIV补零），ND，bf16 |
| kgroup_smm_count_nd_fp16 | K分组s-m-m，count，ND，fp16 |
| nosplit_mmm_nd_fp16 | 不分组m-m-m，ND，fp16 |
| nosplit_mmm_nz_bf16_bias | 不分组m-m-m，NZ weight，bf16，bias |

## 数据流

`gen_gmm_no_quant_data.py`生成输入（含NZ帧重排、转置x存储、稀疏groupList）与NumPy golden；
样例可执行文件按CSV参数构造tensor list（携带shape描述符）与tiling后`<<<coreNum>>>`直接启动
Blaze kernel；`verify_result.py`将NPU输出与golden逐元素比对（混合绝对容差 + 错误率阈值）。
