# Block Epilogue ConfidenceHeadFused

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_confidence_head_fused.h)

## 功能说明

`BlockEpilogueConfidenceHeadFused`管理FP32 UB缓冲、温度读取、零K的输入准备和GM写回。非空K路径接收已包含bias的Cube结果，调用[ConfidenceHeadFused::Run](../tile/arch35/confidence_head_fused.md)执行后处理。

## 特殊约束

- InType_、OutType_ 均为float，输入使用UB NDExt布局。
- problemShape为`(1,B*N,K1,K2)`，baseN与Cube Block、调度器一致。
- 带bias时，tile不跨bias[N] 的广播边界。
- 每个UB槽保存两行物理累加器和一行输出，双缓冲占用`2*3*baseN*sizeof(float)`字节。

## 模板参数

```cpp
template <typename InType_, typename OutType_>
class BlockEpilogueConfidenceHeadFused;
```

## Params参数结构

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| outputGmAddr | GM_ADDR | FP32输出地址。 |
| temperatureGmAddr | GM_ADDR | 可选FP32 [1] 温度；nullptr或值为正负零时按1计算。 |
| biasGmAddr | GM_ADDR | 零K路径使用的可选FP32 [N] bias。 |
| lowLimit / highLimit | float | 指数输入的截断阈值。 |
| biasN | uint32_t | 每个batch的bias长度。 |
| hasBias / hasLowLimit / hasHighLimit | bool | bias与两侧截断的启用标识。 |
| problemShape | ProblemShape | 完整问题shape。 |
| baseN | uint32_t | UB槽的N容量，默认128。 |

## 成员方法

```cpp
epilogue.Init(params);
epilogue(ubTensor, blockShape, blockCoord);
epilogue.template operator()<true>(ubTensor, blockShape, blockCoord); // K1+K2=0
```

`blockShape`为`(1,curN,0,1)`，`blockCoord`的N分量为展平输出坐标。`GetAccumulatorTensor({rows, cols, slot})`返回Cube写入UB双缓冲的Tensor，`slot`取0或1。

零K且带bias时，将`bias[coordN % biasN : coordN % biasN + curN]`搬入输入槽作为logits；无bias时由Tile使用零输入。MTE2/V事件保护输入搬运，V/MTE3事件保护输出写回。Cube与Vector的跨核握手由Kernel管理。
