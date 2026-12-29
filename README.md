# ops-tensor

## 🔥Latest News

- [2026/12] `MatMul`新增FP32仿真BF16x9 kernel（`MatmulEmuBf16Policy`，AIV拆分 + AIC 9-mmad + AIV精确合并）及样例`matmul_emu_bf16x9`。
- [2026/10] 支持`TransposeQuantBatchMatmul`（TQBMM，新增HIFP8数据类型与FP8 per-token反量化MIX路径）、`RotateQuant`（旋转量化，支持分组量化）算子，新增`FlatQuant`样例；`FusedMatMul`（FMM）支持ReLU激活，`QuantBatchMatmul`（QBMM）MX支持FP8/FP4 ScaleNZ布局，新增SiLU + MXFP8、A4W4 BF16 WeightNZ SwiGLU量化epilogue，GM→L1搬运使能PreAllocate，examples新增torch调用路径。
- [2026/09] 支持`GemmSyrk`（对称秩K更新SYRK）、`GroupedMatmulFinalizeRouting`（GMMFR，MXFP4/MXFP8 + WeightNZ）算子；`GroupedMatmul`（GMM）非量化支持稀疏与GELU后处理融合，`QuantGroupedMatmul`（QGMM）SwiGLU MX支持weight NZ/ZN布局，`WeightQuantBatchMatmul`（WQBMM）支持A16W8量化，`QuantBatchMatmul`（QBMM）新增伪量化A8W4 PerGroup量化，`BatchMatMul`新增IterBatch模板，SwiGLU MX epilogue支持BLAS scale。
- [2026/08] 支持`FusedMatMul`（MatMul + Scale + Add融合矩阵乘）、`WeightQuantBatchMatmul`（Weight-only量化）、`QuantGroupedMatmul`（QGMM）Swiglu激活量化融合（GMMSGQ），`GroupedMatmul`（GMM）支持S8S4/S4S4量化。
- [2026/07] 支持`TransposeBatchMatMul`（TBMM）、`QuantGroupedMatmul`（QGMM）算子。
- [2026/06] 支持`GroupedMatmul`（GMM）算子。
- [2026/05] 支持`MatMul`、`BatchMatMul`算子。
- [2026/04] `Blaze`为算子开发提供基础线性代数加速能力，支持`QuantBatchMatMul`。

## 🚀概述

ops-tensor内置了**Blaze**（Basic Linear Algebra optimiZed Engine）基础线性代数加速引擎，构建NPU高性能CUBE底座，为算子开发提供CUBE公共能力。

## 🔍目录结构

ops-tensor代码目录结构如下：

```text
ops-tensor/
├── cmake/                               # 项目工程编译目录
├── CMakeLists.txt                        # 编译配置文件
├── docs/                                 # 项目文档介绍
│   └ API/                                # API文档
├── examples/						  	  # Samples 测试
├── include/                              # 项目公共头文件
│   ├── blaze/                            # Blaze 高性能线性代数引擎
│   └ tensor_api/                         # Tensor 抽象（Layout/Shape/Coord）
├── tests/                                # UT/ST 测试工程目录
│   └ ut/op_kernel/                       # Kernel UT 测试
├── build.sh                              # 编译脚本
├── README.md                              # 项目说明
├── QUICKSTART.md                          # 快速入门
├── QUICK_OP_INVOCATION.md                 # 算子开发指南
```

## 🔧支持的算子

| 算子名称 | 描述 | 实现变体 | 状态 |
|---------|------|---------|------|
| MatMul | 矩阵乘运算 | Basic / A全载 / B全载 / Fixpipe / StreamK / FP32仿真（BF16x9） | ✅ 已实现 |
| BatchMatMul | 批量矩阵乘运算 | Broadcast / IterBatch Broadcast | ✅ 已实现 |
| FusedMatMul | 融合矩阵乘运算（MatMul + Scale + Add） | Elemwise（add/mul）/ Sigmoid | ✅ 已实现 |
| TransposeBatchMatMul（TBMM） | 转置批量矩阵乘运算 | Basic | ✅ 已实现 |
| QuantBatchMatMul（QBMM） | 量化批量矩阵乘运算 | Cube（per-tensor/per-channel）/ MX / MIX（A8W8）/ StreamK | ✅ 已实现 |
| WeightQuantBatchMatmulMX | 权重量化批量矩阵乘（weight-only，介于全量化与非量化矩阵乘之间） | Weight Prologue（SWAT） | ✅ 已实现 |
| GroupedMatmul（GMM） | 分组矩阵乘运算 | Fixpipe Quant | ✅ 已实现 |
| QuantGroupedMatmul（QGMM） | 量化分组矩阵乘运算 | MX / Swiglu MX / [SwiGLU A8W4 WeightNZ](./examples/acl/grouped_matmul/quant_grouped_matmul_swiglu_quant_a8w4_wnz/README.md) | ✅ 已实现 |

各算子可运行的完整示例见[examples/](./examples/)目录。

## 💻SoC支持

Ascend 950PR / Ascend 950DT

## ⚡️快速入门

若您希望快速体验项目，请访问[快速入门](./QUICKSTART.md)获取简易教程，包括环境搭建、编译执行、本地验证等操作。

- [环境准备](./QUICKSTART.md#环境准备)：安装软件包之前，需要完成搭建基础环境，包括第三方依赖等；基础环境搭建后需要完成社区版CANN软件包安装、环境变量配置等。
- [源码下载](./QUICKSTART.md#源码下载)：本项目源码下载。
- [编译执行](./QUICKSTART.md#编译执行)：环境准备好后，可对源码修改编译生成可执行的文件。
- [Kernel UT测试](./QUICKSTART.md#kernel-ut测试)：基于项目根目录的build.sh脚本，可执行Kernel UT用例，快速验证编译能力。
- [Samples测试](./QUICKSTART.md#samples测试)：基于项目根目录的build.sh脚本，可执行Samples用例，快速验证功能。

## 📖文档介绍

| 文档 | 说明 |
|------|------|
|[快速入门](./QUICKSTART.md)|快速体验项目的简易教程。|
|[算子开发指南](./QUICK_OP_INVOCATION.md)|使用ops-tensor实现算子开发的教程。|
|[Blaze模块](./include/blaze/README.md)|Blaze高性能线性代数引擎介绍。|
|[Blaze接口文档](./docs/API/README.md)|Blaze分层架构与各组件API详细说明。|

## 📝相关信息

- [贡献指南](CONTRIBUTING.md)
- [编程规范](CODING_CONVENTIONS.md)
- [安全声明](SECURITY.md)
- [许可证](LICENSE)
