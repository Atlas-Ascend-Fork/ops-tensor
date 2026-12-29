# GroupedMatmulFinalizeRouting Kernel UT

## 覆盖范围

本测试目录使用Google Test、tikicpulib和KERNEL_RUN_KF检查arch35 GMMFR的模板组装及CPU仿真执行是否完成。

| 测试文件 | 覆盖内容 |
| --- | --- |
| test_grouped_matmul_finalize_routing.cpp | 9条MX WeightNZ/ND/DN/ZN用例，含FP32/BF16输出及mixed FP8 |
| test_grouped_matmul_finalize_routing_quant.cpp | 5条固定小shape用例，覆盖INT8/FP8/HIFLOAT8 pertoken、INT8确定性和A8W4入口 |

UT使用非零量化输入，直接组装公开Kernel/BlockMmad/Epilogue，不依赖example或ops-transformer。仅检查模板编译和KERNEL_RUN_KF执行完成，不读取输出或比较golden。尾块、bias/shared input和精度场景由example覆盖。

CPU调试使用`grouped_matmul_finalize_routing_cpu_debug_compat.h`：复用GMM A8W4的设备类型、bias常量及UB地址适配，将寄存器转换的CastTrait参数转交给SDK的枚举参数接口。转换仍由SDK实现执行；兼容宏仅在组件头文件包含期间生效，随后取消定义。

## 构建和运行

在已安装配套CANN与tikicpulib的环境，从ops-tensor根目录执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --opkernel -u --ops=grouped_matmul_finalize_routing
```

也可以独立配置：

```bash
cmake -S tests/ut/op_kernel -B build/kernel_ut \
  -DOP_KERNEL_OPS=grouped_matmul_finalize_routing -DKERNEL_UT_SOC=ascend950 \
  -DASCEND_HOME_PATH="$ASCEND_HOME_PATH"
cmake --build build/kernel_ut -j2
./build/kernel_ut/ops_tensor_kernel_ut_ascend950 \
  --gtest_filter='GroupedMatmulFinalizeRouting*'
```

## 检查边界

这些测试检查模板组装、调度和执行完成，不作为NPU数值精度证明。KERNEL_RUN_KF传播子进程的崩溃、断言和失败状态。构建时应使用与当前tensor_api配套的CANN和tikicpulib。

NPU数值验证使用[量化直调示例](../../../../examples/acl/grouped_matmul/grouped_matmul_finalize_routing/README.md)的独立CPU golden；同一目标也覆盖MX WeightNZ/BF16输出。
