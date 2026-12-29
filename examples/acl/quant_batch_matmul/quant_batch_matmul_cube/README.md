# quant_batch_matmul_cube样例

本样例直接组装并调用`kernel_qbmm_cube.h`、`kernel_qbmm_cube_without_batch.h`与
`kernel_qbmm_pertensor_streamk.h`，演示Quant Batch Matmul的Cube/Fixpipe路径：

- `kernel_variant=batch`：支持Batch广播；
- `kernel_variant=without_batch`：Batch固定为1，不执行多Batch广播和地址换算；
- `kernel_variant=pertensor_streamk`：Batch固定为1，使用INT8输入、单个FP32 scale和
  StreamK workspace。

数据生成和校验逻辑参考`ops-samples`的`quant_matmul_hifp8/scripts`：

- `x1quantmode=pertensor`、`x2quantmode=pertensor`：A/B scale均为FP32标量；
- `x1quantmode=default`、`x2quantmode=perchannel`：仅B使用per-channel scale。scale文件为
  FP32 `[N]`，Host侧将其转换为Fixpipe使用的`uint64_t[N]`；
- `x1quantmode=default`、`x2quantmode=pertensor`：仅B使用一个per-tensor scale。

`examples/acl/quant_batch_matmul/scripts/gen_data_cube.py`支持生成HiFloat8/BF16、Int8/Int32和per-tensor
StreamK场景的Int8/FP16数据。HiFloat8 Golden按Fixpipe精度清除scale的低13位并保存为BF16；
非StreamK的Int8 Matmul使用Int32累加和Int32 Golden；per-tensor StreamK使用FP32标量
scale并保存FP16 Golden。公共的`verify_result_cube.py`对BF16/FP16使用误差标准，对Int32
逐元素精确比较。

Kernel的`AType/BType/CType/BiasType/X2ScaleType`均为模板参数；Host根据CSV dtype选择对应的
预编译实例，buffer大小也按实例类型计算。

## CSV参数

CSV每行包含：

```text
batch,M,K,N,AType,BType,CType,bias,biasType,transA,transB,x1quantmode,x2quantmode,x2ScaleType,
baseM,baseN,baseK,kL1,l1BufferNum,aFullLoad,kernel_variant
```

其中：

- `bias`为`0`或`N`；
- `transA/transB`支持`true/false`或`1/0`；
- 当前HiFloat8样例支持`AType/BType=hifloat8_t`、`CType=bfloat16_t`、`biasType=float`；
- Int8样例支持`AType/BType=int8_t`、`CType=int32_t`、`biasType=int32_t`，量化模式为
  `default/default`，`x2ScaleType=float`仅作为未使用的模板类型占位；
- A/B均使用per-tensor scale时，`x2ScaleType=float`；仅B使用per-channel scale时，
  `x2ScaleType=uint64_t`。per-channel scale文件仍为FP32，Host将其截断并编码为传给Kernel的
  设备侧`uint64_t` scale；
- `baseM <= 256`、`baseK <= 128`、`baseN <= 256`，最大基本块为`256 * 128 * 256`；
- `l1BufferNum`支持`2`、`3`或`4`；
- `aFullLoad=true`使用A全载调度，否则使用非全载调度；
- `kernel_variant`支持`batch`、`without_batch`和`pertensor_streamk`；后两者要求`batch=1`；
- `pertensor_streamk`固定为Int8×Int8→FP16、`default/pertensor`、FP32 scale、ND输入、无转置、
  无Bias且`aFullLoad=false`，运行时按AIC core数分配并清零workspace；
- batch/without-batch的`blockNum`固定为`32`；per-tensor StreamK使用运行时AIC core数，均不在
  CSV中配置。

CSV还包含用于输出和数据目录命名的`casename`列。当前样例仅使用ND输入，默认用例覆盖HiFloat8
的per-tensor和per-channel scale、without-batch、三缓冲非全载与A全载场景，以及Int8的普通
ND、transA+transB、transB+batch和per-tensor StreamK场景。
两个三缓冲用例均使用`K=288`、`kL1=64`，覆盖五轮L1 buffer轮转（0→1→2→0→1）和32元素
K尾块；非全载用例同时覆盖M/N尾块、B的per-channel scale和Bias；A全载用例设置
`transA=true`，并通过32个M基本块和3个N基本块覆盖转置A的三缓冲布局及A tile复用。

## 在NPU上编译运行

安装Python依赖并初始化CANN环境后，通过统一入口编译并运行：

```bash
source /path/to/cann/set_env.sh
bash examples/acl/common/run.sh --ops=quant_batch_matmul --target=quant_batch_matmul_cube
```

仅编译、不启动Device Kernel：

```bash
bash examples/acl/common/run.sh --ops=quant_batch_matmul --target=quant_batch_matmul_cube --build-only
```

复用已有构建结果：

```bash
bash examples/acl/common/run.sh --ops=quant_batch_matmul --target=quant_batch_matmul_cube --skip-build
```

## 代码结构

```text
quant_batch_matmul_cube/
├── quant_batch_matmul_cube.cpp     # kernel 实现
├── quant_batch_matmul_cube.conf    # 参数路由配置
├── quant_batch_matmul_cube.csv     # CSV 测试用例
└── README.md                       # 本文档
```

构建配置在op层`examples/acl/quant_batch_matmul/CMakeLists.txt`中统一管理；运行通过`examples/acl/common/run.sh`统一调度，数据生成和精度校验由`examples/acl/quant_batch_matmul/scripts/`下的`gen_data_cube.py`和`verify_result_cube.py`执行。

单独生成`default/per-channel` Batch用例的输入：

```bash
python3 examples/acl/quant_batch_matmul/scripts/gen_data_cube.py \
  --batch 2 --m 128 --k 256 --n 128 --bias 0 \
  --a-type hifloat8_t --b-type hifloat8_t --c-type bfloat16_t --bias-type float \
  --trans-a false --trans-b false \
  --x1-quant-mode default --x2-quant-mode perchannel \
  --x2-scale-type uint64_t --kernel-variant batch \
  --output-dir data/tc_nd_batch
```

对应的可执行文件调用为：

```bash
./examples/acl/build/acl/quant_batch_matmul/quant_batch_matmul_cube \
  2 128 256 128 hifloat8_t hifloat8_t bfloat16_t 0 float \
  false false default perchannel uint64_t \
  256 256 128 128 2 false batch data/tc_nd_batch
```
