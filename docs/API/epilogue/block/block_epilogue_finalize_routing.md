# BlockEpilogueFinalizeRouting

## 功能说明

`BlockEpilogueFinalizeRouting`是GroupedMatmulFinalizeRouting的AIV后处理组件，支持MX全量化、pertoken全量化和MX A8W4。每个AIC tile按M维拆给两个AIV子核处理。组件从UB读取MMAD结果，按模式执行反量化和logit加权，再根据rowIndex写回输出。确定性pertoken先写workspace，再按输入行顺序归并。

## 模板参数

```cpp
template <typename DataTypeOut, typename DataTypeIn, typename DataTypeLogit,
          typename RowIndexType, typename DataTypeX2Scale = float,
          bool IsDeter = false, FinalizeRoutingMode Mode = FinalizeRoutingMode::MX>
class BlockEpilogueFinalizeRouting;
```

| 参数 | 约束 |
| --- | --- |
| `Mode` | `MX`、`PERTOKEN`或`A8W4`。仅传前四个模板参数时使用MX接口 |
| `DataTypeOut` | FP32或BF16。A8W4要求FP32 |
| `DataTypeIn` | MX和A8W4要求FP32。Pertoken支持INT32或FP32，须与MMAD的累加类型一致 |
| `DataTypeLogit` | FP32或BF16。A8W4要求FP32，pertoken算子组装使用FP32 |
| `RowIndexType` | MX的FP32输出对应INT64，BF16输出对应INT32。Pertoken支持INT32或INT64，A8W4要求INT64 |
| `DataTypeX2Scale` | Pertoken每列scale的类型，支持FP32或BF16 |
| `IsDeter` | 仅pertoken模式支持设为`true` |

算子接口可施加更严格的类型组合约束。Pertoken的逐token scale类型为FP32，bias类型为BF16。

## Params

| 字段 | 适用模式 | 说明 |
| --- | --- | --- |
| `yGmAddr` | 全部 | 输出基址 |
| `x2ScaleGmAddr` | 全部 | Pertoken必需的每列ScaleB，形状为`[E, N]`。MX和A8W4的Epilogue不读取此字段 |
| `x1ScaleGmAddr` | 全部 | Pertoken可选的逐token ScaleA，形状为`[M]`，空指针表示省略该项。MX和A8W4的Epilogue不读取此字段 |
| `biasGmAddr` | 全部 | Pertoken可选bias，形状为`[E, N]`。MX和A8W4的bias由MMAD侧处理 |
| `logitGmAddr` | 全部 | 每个输入行对应一个logit |
| `rowIndexGmAddr` | 全部 | 每个输入行对应一个输出行号 |
| `baseM`、`baseN` | MX | 原MX聚合参数的末尾两个字段，默认值均为256 |
| `workspaceGmAddr` | Pertoken、A8W4 | 确定性pertoken的workspace基址 |
| `nSize` | Pertoken、A8W4 | 初始化时使用的完整输出列数 |

表格按聚合初始化顺序列出字段。输入地址、输出地址和`Params`对象须在组件使用期间有效。调用方负责初始化输出y、校验GM容量和有效行号，并通过跨核通知保证MMAD结果就绪。

## 调用接口

所有模式通过`Init(params)`初始化组件，通过`GetAccumulatorTensor({rows, cols})`获取Fixpipe的UB目标。AIC与AIV须使用相同的UB基址和行跨度。

MX路径调用`operator()(blockShape, blockCoord)`消费tile。Pertoken和A8W4路径调用`operator()(problemShape, blockShape, blockCoord, baseOffset, groupAccumM)`；`problemShape`的N为完整输出列数，`blockCoord`表示tile内寻址偏移，`baseOffset`表示分组或分段的基址偏移。

`BlockCoord`的字段依次对应输出列、bias、ScaleB、ScaleA、logit和rowIndex的元素偏移。每次调用都会设置输出列数并更新分组输入地址，MX返回前等待该tile写回完成，A8W4延后消费时须传入待消费tile所属分组的偏移。

### A8W4路由参数预取

按tile顺序调用`PrefetchRoutingMetadata(rows, mOffset, groupMOffset)`，每个实际tile预取一次。预取使用原始GM基址，可跨组提前执行。生产和消费各自推进双缓冲索引。没有行可处理的AIV也须执行对应的消费调用，释放槽位。Kernel须在组件析构前消费最后一个已预取的tile。

### 确定性pertoken

`groupAccumM`表示当前分段在workspace窗口内的起始行。组件先将逐输入行的贡献线性写入workspace。Kernel通过`PrefetchRowIndicesFromBase`和`GetPrefetchedRowIndex`读取窗口内的行号，再按既定顺序调用`DeterministicFlushRow(mOffset, outRow, nSize)`，保证同一输出行按输入行顺序累加。

## 计算与写回

- **MX**。对MMAD已应用MX scale和bias的FP32结果执行logit加权。
- **Pertoken**。将INT32累加值转换为FP32，FP32累加值直接使用。依次乘ScaleB、可选ScaleA，加可选bias，再乘logit。
- **A8W4**。将MMAD结果乘64，再乘logit。对当前AIV负责的整块结果原地加权，写回后等待搬出完成，随后权重转换可复用该UB区域。

FP32输出使用FP32乘法和原子加。BF16输出先将计算结果和logit转为BF16，再执行BF16乘法和原子加。非确定性模式将每行贡献加到`y[rowIndex, nOffset:nOffset + cols]`。MX和pertoken要求有效行号，A8W4跳过负行号。

MX和pertoken的UB累加区按M ≤ 128、N ≤ 256规划，输出分段最多32行并使用双缓冲。Pertoken的累加行跨度按256 B对齐，MX和A8W4的累加行跨度按32个元素对齐。A8W4的累加和输出区域从80 KiB开始，rowIndex和logit的双缓冲分别从242 KiB和244 KiB开始。调用方须遵循配套Kernel的UB复用和同步约定。

## 相关文件

- [头文件](../../../../include/blaze/epilogue/block/block_epilogue_finalize_routing.h)
- [GroupedMatmulFinalizeRouting Kernel使用指南](../../gemm/kernel/grouped_matmul_finalize_routing.md)
- [MX全量化Kernel](../../gemm/kernel/kernel_qgmm_mx_mix_finalize_routing.md)
- [Pertoken全量化Kernel](../../gemm/kernel/kernel_qgmm_mix_pertoken_finalize_routing.md)
