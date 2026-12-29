# Block Epilogue Matmul With Sigmoid

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_matmul_with_sigmoid.h)

## 功能说明

FusedMatMul sigmoid场景的向量后处理Block，在AIV上读取AIC经Fixpipe搬入UB的FP32累加结果，执行sigmoid、类型转换和输出写回：

$$
y = \frac{1}{1 + \exp(-z)}, \quad z = x1 @ x2 + bias
$$

bias可选，在上游BlockMmad的首轮K累加时加入；本组件接收的累加结果已经包含bias。先完成矩阵乘和bias相加，再执行sigmoid。

**关联框架**：[Block Epilogue基础框架](./block_epilogue.md)

**上游计算**：[BlockMmadMatmulFixpipeOpti](../../gemm/block/block_mmad_matmul_fixpipe_opti.md)

## 特殊约束

### 数据类型

- 累加器和sigmoid向量计算使用FP32。
- FusedMatMul的输出`ElementType_`为FP16或BF16，转换采用round-to-nearest-even。

### splitM子块

一个AIC对应两个AIV，按M轴分配有效行。M为奇数时，第一个AIV多处理一行；M = 1时，另一个AIV不计算有效数据，但仍完成ready/free同步。

### UB复用

FP32累加器放在UB起始位置，输出缓冲区放在实际累加器数据之后。累加器的N轴按8个FP32元素对齐，FP16/BF16输出的N轴按16个元素对齐，均满足32字节对齐要求。剩余UB空间不足以一次处理所有行时，按M轴分段计算和写回。

## 特殊类型别名

| 类型 | 说明 |
|------|------|
| L0CDataType | 累加类型，固定为float |
| OutputType | 输出类型 |
| Tile::Sigmoid | [Tile级sigmoid](../tile/arch35/sigmoid.md)，对FP32输入执行激活和输出转换 |
| BlockCoord | 当前tile的 (M, N, K, Batch) 全局坐标 |
| BlockShape / ProblemShape | 当前Block / 完整问题的 (M, N, K, Batch) 形状 |

## 特殊数据结构

### Params

```cpp
struct Params {
    GM_ADDR outputGmAddr{nullptr};
    ProblemShape problemShape{};
    bool splitM{false};
};
```

## 特殊成员方法

### Init函数

```cpp
__aicore__ inline void Init(const Params& params)
```

从`params`读取输出GM地址、完整`problemShape`和`splitM`配置，用于由tile坐标计算输出地址。入口组装时填写输出地址、`problemShape`和`splitM`，公共Kernel直接调用`Init(params.epilogueParams)`。

### operator函数

```cpp
template <typename TensorC>
__aicore__ inline void operator()(TensorC& ubTensor, const BlockShape& blockShape,
                                const BlockCoord& blockCoord)
```

每次调用处理一个实际Fixpipe tile；M/N长度取自`blockShape`，全局位置取自`blockCoord`，无需传入baseM/baseN或输出偏移。

1. 根据初始化保存的`splitM`计算当前AIV的有效行数与行偏移。
2. 以`((batch * M + coordM + localRowOffset) * N + coordN)`计算输出偏移，并等待AIC当前tile就绪。
3. 将当前分段的输入、输出UB Tensor交给`Tile::Sigmoid::Run`；Tile从输入Tensor的shape获取有效行列数，分别从输入、输出layout读取行跨度，以FP32执行sigmoid和输出转换。
4. 转换为输出类型，写回GM，并通知AIC当前缓冲区可复用。

## 数据流

```text
AIC: x1 @ x2 + optional bias → FP32 L0C → Fixpipe → FP32 UB
AIV: FP32 UB → sigmoid → Cast(FP16/BF16) → GM
```

## 适用场景

arch35上FusedMatMul的二维FP16/BF16矩阵乘与sigmoid融合后处理。组装方式见[Kernel Matmul With Epilogue](../../gemm/kernel/kernel_matmul_with_epilogue.md)。
