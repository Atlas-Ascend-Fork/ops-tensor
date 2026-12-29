# BlockEpilogueDualLevelScale

[头文件](../../../../include/blaze/epilogue/block/block_epilogue_dual_level_scale.h)

## 功能与约束

`Blaze::Epilogue::Block::BlockEpilogueDualLevelScale<Output_>`在Ascend 950的双AIV上消费MXFP4分段矩阵乘的FP32 partial。每个K段最多包含512个元素；两侧level0 scale的乘积以FP32计算，再通过`MulAddDst`累加partial。最后一个K段完成后加入可选FP32 bias，并按RINT转换为FP16或BF16。

组件按初始化时传入的布局接收split-M部分和。当前GMM的部分和基本块上限为128×128，沿M分给两路AIV。Kernel负责选择参加计算的矩阵及其GM片段，算子Host校验shape、dtype和容量。

## 初始化参数

GMM调用方通过`Kernel::Params::epilogueParams`提供两路level0 scale的GM地址，通过`mmadParams`提供bias和输出地址。Kernel使用这些地址和块配置一次构造公开的`BlockEpilogueDualLevelScale::Params`，再调用`Init`。

- `scaleA`：`__gm__ float*`。每个矩阵的level0 scale为连续ND `(M,segmentCount)`。
- `scaleB`：`__gm__ float*`。每个矩阵的level0 scale为连续ND `(segmentCount,N)`。
- `bias`：`__gm__ float*`。当前矩阵使用连续ND `(N,)`。无bias时传入空指针，并设置`hasBias=false`。
- `output`：`__gm__ Output_*`。每个输出矩阵为连续ND `(M,N)`，`Output_`为FP16或BF16。
- `n`：由Kernel填写，等于B的level0 scale和输出矩阵的行步长，单位为元素。
- `baseM`、`baseN`：由Kernel填写，分别为调度器基本块的最大行数和列数。

- `segmentCount`：由Kernel根据逻辑K和level0段长计算，计入尾段。

`Init<PartialRows, PartialCols, RowAlignment, PartialBufferCount>(const Params&)`在AIC和AIV上调用。行列上限和split-M行对齐来自BlockMmad，部分和缓冲区数量由Kernel指定。AIC初始化UB视图使用的布局，AIV还负责绑定GM Tensor、计算UB区域并初始化流水事件。调用方须保证UB容量不少于`PartialBufferCount * partialBytes + mTiles * nTiles * partialBytes + mTiles * rowsPerAiv * 32 * sizeof(float) + 2 * baseN * sizeof(float)`。

其中，`mTiles = ceil(baseM / PartialRows)`，`nTiles = ceil(baseN / PartialCols)`，`rowsPerAiv = PartialRows / 2`，`partialBytes = rowsPerAiv * PartialCols * sizeof(float)`。容量按单个AIV计算。

```cpp
Kernel::Params params{};
params.epilogueParams.level0ScaleAGmAddr = a0;
params.epilogueParams.level0ScaleBGmAddr = b0;
params.mmadParams.cGmAddr = y;
params.mmadParams.biasGmAddr = bias; // 无 bias 时传入空指针。
```

## 输出块偏移

`operator()(shape, scaleAOffset, scaleBOffset, biasOffset, outputOffset, hasBias, channel)`接收相对于上述GM Tensor起点的四个元素偏移。

- `scaleAOffset`指向块首行的第一个K段，后续行按K段数跨步。
- `scaleBOffset`指向第一个K段的块首列，后续段按`n`跨步。
- `biasOffset`指向块首列，`hasBias=false`时不读取。
- `outputOffset`指向输出块左上角，后续行按`n`跨步。

GMM Kernel按专家和全局行列计算这四个偏移。QBMM接入时可按A、B、bias和输出各自的batch基址计算偏移，广播Tensor可复用同一基址。

## Partial通道与同步

Epilogue通过`GetAccumulatorTensor(const AccumulatorTensorParams&) const`提供FP32 partial接收Tensor。参数使用公共的`AccumulatorTensorParams`，`rows/cols`须在初始化时传入的基本块上限内，`slot`为0或1，`batch`不参与寻址。列跨度和行对齐取自`Init`，AIC须在初始化后获取视图。

`DualLevelPartialChannel`是`kernel_qgmm_mx.h`中`GemmUniversal`的私有嵌套类，只管理ready/credit同步和连续序号，不提供UB Tensor。缓冲区编号由连续序号对2取模确定，不在输出块或专家边界重置。BlockMmad和Epilogue通过模板参数接收通道，不依赖具体Kernel类型。

Kernel将BlockMmad的布局和`DOUBLE_BUFFER_COUNT`传给Epilogue初始化。Kernel的视图数组和Channel同样使用`DOUBLE_BUFFER_COUNT`，并在编译期检查数组长度和可用的跨核同步标志。Epilogue根据传入的数量计算部分和及后续UB区域的位置。Host Tiling独立计算UB容量。当前GMM使用Kernel私有的`DualLevelPartialTiles`遍历微块。

Kernel从Epilogue获取两个完整微块的接收Tensor，向BlockMmad的`operator()<PartialTiles_>`传入逻辑K长度和完整K段长度，在消费端向Epilogue的`operator()<PartialTiles_>`传入GM偏移、bias标志和通道。双方共享K分段描述与M/N微块遍历器类型，按K段、N微块、M微块的顺序交接。

BlockMmad保留完整K遍历和L1/scale缓存，只在AIC执行；每个微块选择当前缓冲区的Tensor，按有效行数切片，取得credit后通过split-M Fixpipe写入并通知两个AIV。Epilogue的`operator()`仅在AIV执行，等待ready、读取partial后归还credit；零行AIV也完成握手。Kernel负责通道的初始credit和最终drain。

`PartialTiles_`支持`(rows,cols)`构造，提供`Tile{m,n,rows,cols}`和`Next(Tile&)`。消费端通过`Channel_`调用`BufferIndex/WaitReady/Release`。`Release`归还credit后推进本地通道序号。

```cpp
constexpr auto rows = BlockMmad::DUAL_LEVEL_L0_BASE_M;
constexpr auto cols = BlockMmad::DUAL_LEVEL_L0_BASE_N;
using PartialView = decltype(epilogue.GetAccumulatorTensor({rows, cols, 0}));
const PartialView partialBuffers[]{
    epilogue.GetAccumulatorTensor({rows, cols, 0}),
    epilogue.GetAccumulatorTensor({rows, cols, 1}),
};
// Kernel 将缓冲区视图数组和通道传给 BlockMmad。
```

## 执行顺序

1. Kernel在AIV调用`channel.InitConsumer()`，随后在AIC和AIV调用`epilogue.Init<PartialRows, PartialCols, RowAlignment, PartialBufferCount>(epilogueParams)`。
2. Kernel调度输出块。GMM的AIC调用`mmad.operator()<PartialTiles_>`，AIV计算四个GM偏移并调用`epilogue.operator()<PartialTiles_>`。
3. `operator()`内部等待前一块输出DMA，逐段加载level0 scale、消费partial并累加；最后一段加bias、转换并写回。块内的scale搬运和DMA/Vector事件均由epilogue自己管理。
4. 所有块处理完成后，已初始化的AIV在Epilogue对象析构时回收本地事件，AIC调用`channel.DrainProducer()`收回所有缓冲区credit。

`operator()`将遍历器返回的微块直接交给`Consume`，每个K段结束后归还scale缓冲，每个输出块结束后记录写回事件。

同一物理核的AIC和两个AIV必须使用一致的块、K段、微块遍历顺序和缓冲区编号。scale、bias和累加器区域不可被其他并行组件复用。GM偏移使用`int64_t`；VF的两组列寄存器分别覆盖`[0,64)`和`[64,128)`，输出DMA只写有效元素。
