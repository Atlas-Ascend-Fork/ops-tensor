# Grouped Matmul权重反量化示例

## 功能说明

本示例在Ascend 960（`NPU_ARCH=9201`）上调用[Blaze Tensor API Kernel](../../../../docs/API/gemm/kernel/kernel_wqgmm_mix_antiquant.md)，完成按输入行分组的矩阵乘：每组使用独立的量化权重，先按输出通道反量化，再与FP16/BF16输入相乘，最后加上可选bias。

向量核AIV负责权重反量化，矩阵核AIC负责矩阵乘加（MMAD）；每个AIC配对一个AIV。示例程序完成设备内存分配、参数构造和Kernel启动，Python脚本提供确定性输入、CPU参考结果（golden）和输出比较。

### 维度与支持范围

`E`是分组数，也称专家数；`M`是所有组的总行数；`K`是输入通道数和矩阵乘累加维度；`N`是输出通道数。单单单场景各专家共享K/N，每组行数由groupList指定。多多多允许各组K/N不同，尺寸由各条目描述符提供。

| 参数 | 类型 | 连续存储形状 | 说明 |
| --- | --- | --- | --- |
| x | FP16 / BF16 | `[M,K]` | 所有组的输入行按顺序拼接 |
| weight | INT4 / INT8 / FP8 E4M3FN / FP8 E5M2 / HiFloat8 | `[E,K,N]`或`[E,N,K]` | 每组独立权重，方向由trans指定 |
| scale | 与x相同 | `[E,N]` | 每专家、每输出通道一个缩放系数，沿K共用 |
| offset | 与x相同 | `[E,N]` | 可选，INT4/INT8权重支持 |
| bias | FP16 x配FP16；BF16 x配BF16或FP32 | `[E,N]` | 可选，沿输入行广播 |
| groupList | INT64 | `[E]` | 每组行数或累计行数 |
| y | 与x相同 | `[M,N]` | 与输入的行顺序一致 |

### 权重方向：NN与NT

NN/NT的第一个字母描述x，第二个描述weight；N表示不转置，T表示转置。x始终为不转置的`[M,K]`：

| CSV的trans | 方向 | weight文件的形状 | 每组的矩阵乘 |
| --- | --- | --- | --- |
| 0 | NN：x和weight均不转置 | `[E,K,N]`，N连续 | `x_e × weight_e` |
| 1 | NT：x不转置，weight转置 | `[E,N,K]`，K连续 | `x_e × weight_eᵀ` |

生成器先生成逻辑`[E,K,N]`权重，再按trans写入文件。例如单组逻辑权重`[[1,2,3],[4,5,6]]`，NN写入`1,2,3,4,5,6`，NT写入`1,4,2,5,3,6`。程序将文件原样复制到设备，Kernel用对应layout读取。

### groupList的填写方法

例如三组分别处理2、0、3行，总M = 5：

| listType | 含义 | CSV的groupList |
| --- | --- | --- |
| 1 | count：每个专家的行数 | `2;0;3` |
| 0 | cumsum：截至当前专家的累计行数 | `2;2;5` |

分号分隔E个非负INT64值。count的和等于M；cumsum非递减且最后一项等于M。空组保留在列表中，对应专家的权重和参数仍占一行专家维。

## 编译与运行

先加载支持Ascend 960的CANN环境，在ops-tensor仓库根目录执行：

```bash
python3 -m pip install -r examples/requirements.txt
bash examples/acl/common/run.sh \
  --soc=ascend960 --ops=grouped_matmul \
  --target=grouped_matmul_weight_antiquant
```

统一runner根据[conf](./grouped_matmul_weight_antiquant.conf)读取[CSV](./grouped_matmul_weight_antiquant.csv)，对每条记录依次执行：

```text
CSV 配置 → 生成输入和 golden → 启动设备 Kernel → 比较完整输出
```

只编译示例，或选择CSV中第0条用例：

```bash
bash examples/acl/common/run.sh \
  --soc=ascend960 --ops=grouped_matmul \
  --target=grouped_matmul_weight_antiquant --build-only

bash examples/acl/common/run.sh \
  --soc=ascend960 --ops=grouped_matmul \
  --target=grouped_matmul_weight_antiquant --ti=0
```

已有构建产物时可添加`--skip-build`。设备程序使用device 0，启动核数由CSV的cores指定，取值为1–32且应不超过设备可用AIC数。Python数据处理使用numpy、ml_dtypes，HiFloat8编码使用en_dtypes。

### 参数构造与资源生命周期

示例按照[Kernel Params调用契约](../../../../docs/API/gemm/kernel/kernel_wqgmm_mix_antiquant.md#调用契约)设置完整K、调度基本块和相等的Ka/Kb，并在读取groupList后检查其非负性、累计顺序和总行数。

设备内存及TensorList描述符由`DeviceBuffer`管理，stream由`AclStream`管理，ACL初始化和设备选择由`AclRuntime`管理。正常路径在每次Kernel启动后等待stream完成，比较两次输出，关闭stream并写出结果；设备内存释放后重置设备，再结束ACL。

发生异常时，stream析构先尝试同步已提交任务，再销毁stream，随后释放其使用的设备内存。ACL环境在外层作用域结束时依次尝试重置设备和结束ACL；设备选择失败时，构造过程释放已经初始化的ACL环境。清理接口的错误记录接口名和错误码，析构过程不抛异常，原始异常继续交给main报告。正常路径显式检查关闭结果，关闭失败时程序返回非零退出码。

## 文件与参数

| 文件 | 用途 |
| --- | --- |
| [grouped_matmul_weight_antiquant.cpp](./grouped_matmul_weight_antiquant.cpp) | 分配内存，构造单元素TensorList描述符和Kernel Params，启动混合核 |
| [grouped_matmul_weight_antiquant.csv](./grouped_matmul_weight_antiquant.csv) | 用例配置和校验容差 |
| [grouped_matmul_weight_antiquant.conf](./grouped_matmul_weight_antiquant.conf) | CSV列到生成器、设备程序和校验器参数的映射 |
| [gen_grouped_weight_antiquant.py](../scripts/gen_grouped_weight_antiquant.py) | 生成输入二进制文件和CPU golden |
| [verify_grouped_weight_antiquant.py](../scripts/verify_grouped_weight_antiquant.py) | 逐元素比较golden与设备输出 |
| [test_weight_antiquant_data.py](./tests/test_weight_antiquant_data.py) | 输入序列化、分阶段舍入和校验器的Python单元测试 |

### CSV字段

```text
caseName,groups,m,n,k,xDtype,weightDtype,trans,hasOffset,biasDtype,listType,groupList,cores,seed,atol,rtol
```

| 字段 | 含义及取值 |
| --- | --- |
| caseName | 用例名称，便于识别配置 |
| groups | 专家数E，1–1024 |
| m | 单单单为总行数M；多多多为各组M列表，可含0，总和为1–1048576 |
| n、k | 单单单为N、K；多多多为各组N、K列表，每个值均为1–4096 |
| xDtype | `float16`或`bfloat16`，同时决定scale/offset和输出类型 |
| weightDtype | `int4`、`int8`、`float8_e4m3fn`、`float8_e5m2`或`hifloat8` |
| trans | 0为NN，1为NT，含义见上文 |
| hasOffset | 0省略offset，1使用offset；1可配int4或int8 |
| biasDtype | `none`表示无bias；其余按支持范围填写`float16`、`bfloat16`或`float32` |
| listType | 0为累计行数，1为每组行数 |
| groupList | 分号分隔的E个值 |
| cores | 启动的AIC数，每个AIC配一个AIV |
| seed | 数据生成随机种子，相同配置和种子可复现输入 |
| atol、rtol | 逐元素比较的绝对容差和相对容差 |

例如，下面一行描述FP16输入、INT8转置权重、带offset和FP16 bias的三专家配置：

```csv
custom_fp16_int8_nt,3,5,19,17,float16,int8,1,1,float16,1,2;0;3,4,20261105,0.003,0.003
```

此时x为`[5,17]`，weight文件为`[3,19,17]`，scale/offset/bias均为`[3,19]`，输出为`[5,19]`。

### 生成的数据

runner将数据保存在本示例的`output/`目录，目录内容对应最近执行的用例：

| 文件 | 内容 |
| --- | --- |
| x.bin、weight.bin、scale.bin | 输入、物理布局权重、缩放系数 |
| offset.bin、bias.bin | 启用相应参数时生成的数据 |
| group_list.bin | E个INT64值 |
| golden_weight.bin | 反量化后的逻辑`[E,K,N]`权重，类型与x相同 |
| golden_y.bin | CPU参考输出`[M,N]` |
| npu_out.bin | 设备输出`[M,N]` |

## 数据生成和精度校验

### 输入与参考计算

生成器固定每条用例的随机种子。x从`[-0.5,0.5)`生成，INT8 weight从整数`[-16,16]`生成，浮点低精度weight从`[-4,4)`生成后编码；scale、offset、bias分别从`[0.03,0.12)`、`[-0.5,0.5)`、`[-0.125,0.125)`生成并转为指定类型。

golden从实际写入文件的字节重新解码。NT权重读回后恢复为逻辑`[E,K,N]`，随后对每个专家计算：

```text
w0 = Cast到x类型(weight)
w1 = 舍入到x类型(w0 + offset)       // 未启用 offset 时 w1 = w0
w2 = 舍入到x类型(w1 * scale)
y  = 转为输出类型(FP32矩阵乘(x, w2) + bias)
```

INT8/HiFloat8转BF16经过FP16中间值；E4M3FN/E5M2经过FP32中间值。Add和Mul分开舍入，scale/offset按专家和输出通道广播。CPU矩阵乘使用FP32累加，设备输出按下述容差与其比较。

### 判定方法

设备程序对同一输入连续启动两次Kernel，每次先初始化输出缓冲区，比较两次完整输出是否一致。校验器进一步检查输出文件长度、每个元素是否为有限值，以及：

```text
abs(actual - golden) <= atol + rtol * abs(golden)
```

| 输出类型 | CSV示例的atol | CSV示例的rtol |
| --- | ---: | ---: |
| FP16 | 0.003 | 0.003 |
| BF16 | 0.02 | 0.02 |

校验日志给出元素数`elements`、不匹配数`mismatches`和最大绝对误差`max_abs`。失败时返回非零退出码，并输出首个不匹配元素的行列坐标、参考值和实际值；成功时mismatches为0。

### 用例覆盖

CSV共66条，其中16条INT4用例覆盖FP16/BF16输入、单单单/多多多、offset开关和NN/NT，bias类型均与x相同。INT4的NN/NT用例使用相同种子和不同的K/N形状，分别覆盖N/K偶数的打包约束。维度组合覆盖小K/N、16元素对齐边界、两次Vector计算拼接权重块，以及K = 257/513的多段累加；分组包含空组和专家数多于启动核数的情况。

设备侧采用无bias时baseM = 256、有bias时baseM = 240；baseN =`min(256,Align16(N))`，kL0 =`min(64,Align16(K))`，kL1 = 4×kL0。这里`Align16`表示向上补齐为16的倍数，分块与缓冲区说明见[Kernel文档](../../../../docs/API/gemm/kernel/kernel_wqgmm_mix_antiquant.md#计算流程与缓冲区)。

## 辅助脚本测试

在仓库根目录运行以下命令，可检查生成器的NN/NT存储等价、分步舍入、错误数据拒绝和校验器行为：

```bash
python3 examples/acl/grouped_matmul/grouped_matmul_weight_antiquant/tests/test_weight_antiquant_data.py -v
```

调度和Tensor视图的C++测试入口见[UT说明](../../../../tests/ut/op_kernel/weight_quant_grouped_matmul/README.md)。

## INT4和多多多用例

INT4权重取值为 [-8,7]，两个相邻物理元素打包到一个字节，低4位对应第一个元素。
NN沿N打包并要求N为偶数，NT沿K打包并要求K为偶数。
反量化先将INT4转为x类型，再依次执行可选Add和Mul，两步分别舍入。

已有CSV增加16条INT4用例，覆盖FP16/BF16、NN/NT、offset开关，以及单单单/多多多。
单单单用例含空组及多段K，`m/n/k`均填写标量，沿用原有格式。
多多多的`m/n/k`均填写分号分隔的列表，各列长度须等于`groups`；单元素列表写为`[3]`。
例如NN用例为`m=3;0;2`、`k=17;33;21`、`n=20;18;36`；
NT用例为`m=3;0;2`、`k=18;34;22`、`n=19;17;35`。
覆盖空组、各组K/N不同、非16对齐，以及NN的奇数K和NT的奇数N。
单单单的NN使用K = 529、N = 274，NT使用K = 530、N = 273，同时覆盖多段K与尾块。
程序自动根据列表计算总M、最大K和最大N，无需新增CSV字段。

主程序从`m/n/k`构造包含逻辑二维形状的x/y TensorList描述符。
多多多使用描述符中的尺寸，groupList不参与计算。各组输出按组号连续拼接，校验器比较全部有效输出。

仍通过本示例原有的运行入口执行这些用例。设备数值验证需要在目标A6环境完成。
