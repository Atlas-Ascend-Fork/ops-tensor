# GroupedMatmul SwiGLU MX A8W4示例

使用Blaze实例化MX A8W4分组矩阵乘、SwiGLU mode 2、可选专家smoothScale和MX输出量化。输入x为E4M3FN，转置WeightNZ为E2M1，输入及输出scale为E8M0，输出y为E4M3FN。

## 运行

在仓库根目录初始化依赖，加载CANN环境后使用仓库统一入口：

```bash
git submodule update --init --recursive
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash examples/acl/common/run.sh --ops=grouped_matmul --target=grouped_matmul_swiglu_mx_a8w4 --soc=ascend950
```

流程为CSV → 数据生成及CPU golden → 编译、运行kernel → 校验y/yScale。复用`gen_gmmsq_data.py`的SwiGLU、MX量化参考计算和`verify_gmmsq_result.py`的数值校验。

## 配置与覆盖

- CSV中n是SwiGLU前的完整宽度；输出形状为`(m,n/2)`。
- 仅支持转置WeightNZ、单个连续权重存放所有专家；示例要求K/N不小于256，且为128的整数倍。
- weight的物理存储为`(E,K/64,N/16,16,64)`，FP4每字节两个元素；weightScale为`(E,N,K/64,2)`。
- 固定基础块M = 256、N = 128，无bias，clampLimit = 7、gluAlpha = 1.702、gluBias = 1。
- 覆盖无smoothScale、按专家及列变化的smoothScale、count/cumsum、scaleAlg = 0/1、多专家非均匀分组及M尾块。
- x的首尾K位置非零，权重左右半区及相邻列有不同数值；部分输入触发clamp。smoothScale采用2的幂，使复用参考计算中的BF16舍入与smoothing的先后顺序数值等价。

新增CSV用例需满足程序中的范围检查：专家数为1～8，M/K/N不超过4096，M不小于专家数。样例范围不代表算子的完整支持范围。
