# ProcessSharedInput

## 功能

`Blaze::Epilogue::Tile::ProcessSharedInput<OutType,DoubleBuffered>`将BF16 shared input从GM搬入UB，完成加权处理后写入输出GM。该arch35 AIV组件不处理分组、rowIndex、全局核间划分或输出区清零，调用方负责这些工作。

OutType为FP32或BF16，DoubleBuffered默认为true。

## 接口

通过`#include "blaze/epilogue/tile/compute.h"`引入组件。

```cpp
struct Buffers {
    uint64_t inputPing, inputPong, outputPing, outputPong, chunkElements;
};
template <class InputTensor, class OutputTensor>
static void Run(const InputTensor& input, const OutputTensor& output,
                float weight, const Buffers& buffers);
```

`Buffers`的前四项是UB字节偏移，`chunkElements`是每次处理的最大元素数。调用方传入已定位到当前AIV分片的一维连续GM Tensor，并在构造输出Tensor时计入shared input窗口偏移。处理元素数从输入Tensor的shape获取。

## 约束与行为

- 输入Tensor元素类型为BF16，输出Tensor元素类型为`OutType`。输出Tensor的有效元素数至少等于输入Tensor的元素数。空输入不触发搬运。
- chunkElements必须大于0；每个input槽容量至少为chunkElements×sizeof(BF16)，每个output槽容量至少为chunkElements×sizeof(OutType)。
- 使用中的input/output槽不能重叠。DoubleBuffered = true使用BufferSlot 0/1的本地锁；false使用事件0的串行拷贝、计算和回写。
- 在AIC上调用直接返回，在AIV上按chunk顺序处理。该接口不发出跨核结束通知。
- FP32输出将BF16输入转换为FP32，再乘FP32 weight。BF16输出将weight按RINT转成BF16，并使用BF16乘法。
- 本接口写入输出初值，不执行原子加；后续路由写回前，调用方须保证所有核的初始化均已完成。

[实现](../../../../../include/blaze/epilogue/tile/arch35/process_shared_input.h)；[GMMFR使用指南](../../../gemm/kernel/grouped_matmul_finalize_routing.md)。
