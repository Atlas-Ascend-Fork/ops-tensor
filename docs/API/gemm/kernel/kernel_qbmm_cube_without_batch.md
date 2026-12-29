# Kernel Qbmm Cube Without Batch

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qbmm_cube_without_batch.h)

## 功能说明

该Kernel面向单Batch量化矩阵乘场景，仅在AIC上执行。Kernel由
`BlockMmadA8W8FixpipeQuant`与`BlockSchedulerQuantBatchMatmulV3`组装，并使用Fixpipe
搬出结果、按需执行scale反量化。由于Batch固定为1，调度过程不涉及多Batch广播、
Batch地址换算和Batch循环。

支持的数据类型、Layout、scale模式、Bias、Atomic Add和L1/L0约束与
[Kernel Qbmm Cube](./kernel_qbmm_cube.md)一致。

## 调度约束

- `BlockMmad::DispatchPolicy::ScheduleType`必须为
  `KernelMmadWithScaleFixpipeQuantWithoutBatch`。
- `problemShape`的Batch固定为1。
- AIV不参与计算，Kernel entry在AIV上启动后直接返回。
- `nBufferNum`支持2、3或4。非全载三缓冲模式下，A/B数据各使用三个L1 buffer；
  A全载三缓冲模式下，A常驻L1，B使用三个L1 buffer。per-tensor标量scale不占用L1；
  per-channel scale使用两个L1 buffer，每个buffer可容纳`baseN`个scale；启用Bias时，
  Bias同样使用两个L1 buffer。

## 参数结构

```cpp
struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    BlockSchedulerParams schParams;
    QBMMTiling qbmmParams;
};
```

`QBMMTiling`包含`x1QuantMode/x2QuantMode`、`kAL1/kBL1`、`nBufferNum`、
`baseM/baseN/baseK`、`isBias`、`dbL0C`和`bMustHitL2`，不包含Batch广播字段。

## 组装示例

```cpp
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<
    FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleFixpipeQuantWithoutBatch>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA, AscendC::Std::tuple<BType, ScaleType>, LayoutB,
    CType, LayoutC, BiasType, LayoutC>;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```
