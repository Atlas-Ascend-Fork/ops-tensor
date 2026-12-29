# Tile Swish

> [代码位置](../../../../../include/blaze/epilogue/tile/arch35/swish.h)

`Tile::Swish`接收FP32 UB Tensor，计算`x / (1 + exp(-β*x))`后以BF16 RINT写回。
β 默认为1，此时等价于SiLU。计算顺序为FP32 `Muls(x, -β)` → `Exp` → `Adds` → `Div` → BF16 `Cast`。
每行尾部补零到32元素边界，供MX量化使用。

## 接口

```cpp
class Swish {
public:
    template <typename SrcTensor, typename DstTensor>
    __aicore__ inline static void Run(const SrcTensor& srcTensor, const DstTensor& dstTensor, float beta = 1.0F);
};
```

| 参数 | 约定 |
| --- | --- |
| `beta` | 所有元素共用的有限FP32标量，默认1 |
| `srcTensor` / `dstTensor` | UB、NDExt，逻辑形状相同，元素类型分别为`float` / `bfloat16_t`，基址32B对齐且缓冲不重叠 |

元素类型从Tensor推导，并在编译期校验。
行数`mSize`和每行有效元素数`nSize`从`srcTensor.layout()`获取；两个Tensor的行距均须为`Align32(nSize)`个元素。

当前仅支持标量 β。

目标缓冲须容纳`mSize * Align32(nSize)`个BF16元素。
`nSize`为32的倍数时合并所有行计算，否则逐行处理。由于`LoadAlign`每次读取64个FP32元素，
当`mSize > 0`且`nSize > 0`时，源基址之后须至少有下列数量的FP32元素可读：

| 条件 | 可读元素数 |
| --- | --- |
| `nSize % 32 == 0` | `Align64(mSize * nSize)` |
| 其他 | `(mSize - 1) * Align32(nSize) + Align64(nSize)` |

## 使用

通过`blaze/epilogue/tile/compute.h`引入：

```cpp
Blaze::Epilogue::Tile::Swish::Run(srcTensor, dstTensor, beta);
```

Tile只负责计算；调用方负责UB缓冲、同步和GM写回。
[BlockEpilogueSwishMxQuant](../../block/block_epilogue_swish_mx_quant.md)在Tile返回后通知AIC复用FP32输入区，再执行MX量化。
