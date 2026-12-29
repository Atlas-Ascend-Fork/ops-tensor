# Quant Batch Matmul Kernel UT

## HiF8输出模板组装（arch35）

[`arch35/test_quant_batch_matmul.cpp`](./arch35/test_quant_batch_matmul.cpp)中的`QBMMTemplateContractTest`包含两组HiF8输出检查。

- `HiF8RequantOutputAssemblies`检查HiF8输入下Cube和MIX的带Batch、单Batch模板组装。
- `HiF8OutputWithFp8Inputs`检查E4M3FN和E5M2混合输入下的Cube带Batch模板和MIX单Batch模板。

这两组用例检查模板类型、参数结构和调用签名。验证`Dequant<B32ToFpTag>::Run`的函数体需要编译实际调用该接口的设备代码，输出舍入和溢出行为需要在设备上校验。

## MX Mix内部行为测试

`arch35/test_qbmm_mx_mix.cpp`检查`kernel_qbmm_mx_mix.h`的调度和地址计算，
使用`BlockSchedulerQuantBatchMatmulV3`和Tensor API布局、切片逻辑。

MMAD和Epilogue使用记录调用参数的测试组件。测试读取各AIC/AIV的GM记录，检查：

- 每个输出元素恰好被分配一次，跨核、尾块和batch无遗漏或重叠。
- 两个AIV收到的tile顺序、M/N坐标和尺寸与对应AIC一致。
- A/B、两路scale、输出和bias的地址符合独立的四维广播坐标推导。
- FP4元素偏移正确转换为打包字节偏移，NZ/ZN的batch步长包含物理padding。
- B的L2策略覆盖完整M、N对齐、转置、强制保留及同核N尾块恢复；atomic输出禁用L2。
- 双轴尾块重切分、跨batch保持尾块重切分、空split和空batch的行为正确。

共12个测试，包含22次kernel启动。覆盖FP8/FP4地址规则、ND/DN/NZ/ZN输入、
ND/DN输出、共享/逐batch bias、空bias，以及`dbL0C=1/2`参数传递。
测试不执行真实MMAD/VF计算；设备精度和硬件同步时序须在设备侧验证。

在已配置CANN / tikicpulib的Linux环境运行：

```bash
GTEST_FILTER='QbmmMxMix.*' bash build.sh --opkernel -u --ops=quant_batch_matmul --cov
```

`--cov`生成本次执行的覆盖率报告。

## MX显式L0子块

`QBMMV3Test.ExplicitMx*`从`kernel(params)`下发非零`mL0/nL0`，覆盖全程切N复用A/ScaleA、
MXFP4切M复用B/ScaleB、切M重新搬入和FP32 AtomicAdd。K = 320、baseK = 64，最后一个L1窗口只含一个计算子块。
AtomicAdd的输出初值为7。另有整块不切分和零M/N沿用旧策略的用例，覆盖一次初始化的显式计划和零参数回退。用例使用非恒定矩阵及E8M0 scale。新增显式计划覆盖双边batch、A/B分别广播、共享bias、逐batch bias，以及without-batch bias；输入及scale随batch变化，golden逐batch计算。

默认CPU-debug用例验证内核执行。使用支持Cube/Fixpipe写回GM的仿真后端时，设置
`QBMM_MX_UT_VERIFY_OUTPUT=1`启用逐元素golden校验。仅记录指令的后端会保留输出初值。

## HiF4冒烟测试（Ascend960）

`arch92/test_qbmm_mx_hif4.cpp`覆盖batched与without_batch的HiF4 scale寻址，
并覆盖HiF4 L0C ping-pong（含A full-load及显式切分触发9202 K外层路径的splitM/splitN），
同时静态校验`MxScaleKLen`、`GetScaleC0`、`GetScaleGmPos`的HiF4语义。
该用例仅在`--soc=ascend960`时编入：

```bash
bash build.sh --opkernel -u --soc=ascend960 --ops=quant_batch_matmul
```
