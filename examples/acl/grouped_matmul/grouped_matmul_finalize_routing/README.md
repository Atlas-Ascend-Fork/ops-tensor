# GroupedMatmulFinalizeRouting示例

## 功能与目录

本示例面向Ascend950（DAV_3510、arch35），通过CSV参数选择量化模式、权重格式和数据类型，直接组装ops-tensor的Kernel、BlockMmad、Epilogue和Scheduler。它是device组件的调用示例，不依赖ops-transformer的aclnn入口。

本目录使用单一目标`grouped_matmul_finalize_routing`，包含同名CPP、CSV、CONF，以及组件组装头`gmmfr_kernel.h`。数据生成和精度校验脚本为`examples/acl/grouped_matmul/scripts/gen_gmmfr_quant_data.py`、`verify_gmmfr_quant_result.py`，遵循统一执行器的目录约定。

## 支持组合

| quant_mode | weight_format | dtype（A） | B | output_dtype | logit_dtype |
| --- | --- | --- | --- | --- | --- |
| pertoken | NZ | int8、fp8_e4m3fn、hifloat8 | 与A同类型，转置WeightNZ | float32 | float32 |
| mx | ND | fp8_e4m3fn、fp8_e5m2、fp4_e2m1 | 与A同类型，非转置ND | float32 | float32 |
| mx | NZ | fp4_e2m1 | 同类型，非转置WeightNZ | bfloat16 | bfloat16 |
| mx | NZ | fp8_e4m3fn | 同类型，非转置WeightNZ | bfloat16、float32 | float32 |
| a8w4 | NZ | fp8_e4m3fn | packed FP4 E2M1，转置WeightNZ | float32 | float32 |

A为ND，bias/shared input为BF16。FP32输出使用INT64 rowIndex，BF16输出使用INT32 rowIndex。本表列出本示例提供的组合，不代表组件模板或aclnn接口的全部能力。

CSV共22条：pertoken的三个类型、MX WeightND的三个类型及A8W4各有对齐与M尾块场景，共14条；另有3条MX WeightNZ FP32/BF16输出场景，以及5条INT8确定性场景（尾块、大N、单专家跨窗口、跨组窗口及恰好写满窗口）。尾块场景覆盖可选token scale、非零bias/shared input、空专家和累计分组列表。

## 构建与执行

从ops-tensor根目录执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
git submodule update --init include/tensor_api
python3 -m pip install numpy ml_dtypes
bash examples/acl/common/run.sh --ops=grouped_matmul --target=grouped_matmul_finalize_routing -j1
```

统一runner依次完成编译、生成输入、执行NPU kernel和CPU golden对比。`--ti=0`选择首条场景；`--build-only`仅构建，`--skip-build`复用可执行文件。输入与输出位于本目录的`input/`、`output/`；runner执行后清理生成数据，结果汇总写入同目录的`grouped_matmul_finalize_routing_result.csv`。

本示例使用仓库固定版本的tensor_api子模块及配套CANN编译器。Kernel启动类型为`KERNEL_TYPE_MIX_AIC_1_2`，一个AIC配两个AIV。

## 配置字段与约束

- `quant_mode,weight_format,dtype,output_dtype,logit_dtype`：取上表组合。A8W4的B固定为FP4 E2M1。
- `e,m,k,n,batch`：正整数，m是所有专家的输入总行数；示例要求K/N为64的倍数。非转置NZ的K0 = 16，FP8/FP4的N0分别为32/64；转置NZ的K0 = 32、N0 = 16。
- `bias,tokenScale`：0/1；tokenScale仅控制pertoken可选的逐token FP32 scale。MX/A8W4的E8M0 ScaleA始终必需。
- `sharedLen,sharedOffset`：行数，非负且和不超过batch；shared input缩放权重固定为0.5。
- `groupType`：0为INT64累计行数列表，1为INT64行数列表。`emptyGroup=1`生成一个空专家。
- `deterministic`：仅pertoken INT8支持。`workspaceRows=0`为完整M分配workspace；非零值必须是baseM的正整数倍，可用于验证单专家跨窗口处理。
- pertoken ScaleB为FP32 `[E,N]`，可选ScaleA为FP32 `[M]`。MX/A8W4的ScaleA/ScaleB为E8M0，每32个K元素一组。

pertoken/MX全量化使用baseM = 32、baseN = 64、baseK = 64；K操作数与MX scale的L1窗口均按完整K配置。这是示例的固定tiling，扩展大K时调用方须重新检查L1等资源容量。A8W4使用配套动态K分块和N重切分调度。上述约束不等同于算子Host的完整支持范围。

可执行文件接收以下位置参数，由CONF提供：

```text
quant_mode weight_format dtype output_dtype logit_dtype E M K N batch bias tokenScale sharedLen sharedOffset groupType dataDir outputPath [deterministic [workspaceRows]]
```

dataDir内包含`x.bin,weight.bin,scale_b.bin,bias.bin,scale_a.bin,groups.bin,shared.bin,logit.bin,rows.bin`；程序检查配置组合和输入字节数。可选输入保留占位文件，由开关决定是否传入有效地址。Kernel启动前将输出置零。

## 数据与精度验证

生成脚本使用明确的有限低精度编码构造非零输入；HIFLOAT8取值为 ±1、±0.5，FP4每两个存储元素打包成一个字节。CPU reference独立执行分组矩阵乘、scale、bias、logit和路由累加；输出初值包含shared input的贡献。

BF16 reference在矩阵乘结果转BF16、logit转BF16、BF16乘法和每次路由加法后分别舍入，不能替换成全部FP32累加结束后只转换一次。

- pertoken、MX WeightND、A8W4：FP32逐元素atol = rtol = 1e-4，不允许错误元素。
- MX WeightNZ：FP32 atol = rtol = 4e-3，错误元素比例不超过4e-3；BF16 atol = rtol = 2e-2，错误元素比例不超过2e-2。

所有模式均拒绝NaN/Inf、空输出和长度不一致。阈值用于本示例的验证，不是组件的通用精度承诺。

## 组件组装

`gmmfr_kernel.h`的`Run<Flow,A,B,Deterministic,Out,Logit,RowIndex>`封装示例组装，不属于Blaze公共API。CSV中的确定性INT8用例同时覆盖完整workspace和有限窗口配置。

[组件使用指南](../../../../docs/API/gemm/kernel/grouped_matmul_finalize_routing.md)；[Kernel UT](../../../../tests/ut/op_kernel/grouped_matmul_finalize_routing/README.md)。

输出y由示例调用端在启动kernel前清零；kernel仅写入shared input初值并累加路由结果。

`deterministic=1`仅用于pertoken INT8，调用方提供按M向上对齐到baseM后的FP32 workspace，验证有序路由累加。
