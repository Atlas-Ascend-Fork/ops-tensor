# Grouped Matmul MX A8W4示例

## 概述

本示例在Ascend 950（DAV_3510）上直接调用
[kernel_wqgmm_mix_weight_prologue](../../../../docs/API/gemm/kernel/kernel_wqgmm_mix_weight_prologue.md)，
完成FP8 E4M3激活与packed FP4 Weight的Grouped Matmul。设备入口使用示例私有的
GroupedMatmulMxTilingData，直接组装Block MMAD、Scheduler、Prologue和通用Kernel的Params，
不依赖算子专用的公共Tiling或Run适配接口。

支持矩阵如下：

| 维度 | 支持值 |
| :--- | :--- |
| Weight | float4_e2m1、float4_e1m2 |
| 输出与Bias | float16、bfloat16 |
| Bias | 0、1 |
| groupListType | 0（累计Offset）、1（当前组Count）、2（Sparse） |
| singleW | 1（连续存储）、0（TensorList） |

singleW = 1对应IsSingleMultiSingle = false；singleW = 0对应
IsSingleMultiSingle = true。

## 数据组织

- X：FP8 E4M3 ND，[totalM, K]。
- Weight：packed FP4 ZN，每个expert逻辑shape为 [K, N]。
- ScaleA：E8M0，[totalM, ceil(K/64)*2]。
- ScaleB：E8M0，每个expert为 [ceil(K/64)*2, N]。
- Bias：可选，与输出同类型，每个expert为 [N]。
- Y：FP16或BF16 ND，[totalM, N]。

groupListType = 0时，groupList为累计Offset，最后一项须等于totalM；
groupListType = 1时，groupList为每组Count，所有项之和须等于totalM。
两种编码都允许空expert。

groupListType = 2时，groupList为INT64的 [groupNum, 2] 数组，每行为
[expertIndex, count]；非零组按expertIndex升序排列在前，零组按expertIndex升序排列在后。
CSV使用分号展开两列，例如`1;7;3;10;0;0;2;0`对应
`[[1, 7], [3, 10], [0, 0], [2, 0]]`。

## 用例覆盖

grouped_matmul_mx_a8w4.csv包含9条确定性用例，联合覆盖：

- E2M1和E1M2；
- FP16和BF16输出；
- Bias和无Bias；
- Offset、Count和Sparse groupList；
- 连续Weight和TensorList；
- 空expert、单N段、三N段以及长K。

每条用例由gen_wqgmm_mx_a8w4_data.py生成输入与CPU golden，
再由verify_wqgmm_mx_a8w4.py比较完整NPU输出。生成器固定随机种子；
FP4使用明确的code/value对，避免主机Python缺少E1M2 dtype时产生编码歧义。

## CSV字段

```text
caseName,groupNum,totalM,n,k,weightDtype,cDtype,baseM,isBias,
groupListType,singleW,groupList,mainBlockSize,mainBlockCount,
firstTailBlockSize,firstTailBlockCount,secondTailBlockSize,
secondTailBlockCount,coreNum,cubeNumBlocksN
```

| 字段 | 说明 |
| :--- | :--- |
| caseName | 用例标识，不传给kernel |
| groupNum、totalM | expert数与有效M总数 |
| n、k | 所有expert共用的N、K |
| weightDtype | float4_e2m1或float4_e1m2 |
| cDtype | float16或bfloat16；Bias使用同类型 |
| baseM | M方向基础block大小 |
| isBias | 0为无Bias，1为有Bias |
| groupListType | 0为Offset，1为Count，2为Sparse |
| singleW | 1为连续存储，0为TensorList |
| groupList | 分号分隔的INT64值；type 0/1为groupNum项，type 2为groupNum对expertIndex/count |
| mainBlockSize、mainBlockCount | 主N段大小与数量 |
| firstTailBlockSize、firstTailBlockCount | 第一尾段大小与数量 |
| secondTailBlockSize、secondTailBlockCount | 第二尾段大小与数量 |
| coreNum | 逻辑Cube core数 |
| cubeNumBlocksN | 三个N段的block总数 |

N调度必须满足：

```text
mainBlockSize * mainBlockCount
  + firstTailBlockSize * firstTailBlockCount
  + secondTailBlockSize * secondTailBlockCount == N
```

且三个count之和须等于cubeNumBlocksN。当前接口不接收额外的虚拟
L1/UB配置字段。

## 编译与运行

先加载支持Ascend 950的CANN环境，并在仓库根目录执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m pip install -r examples/requirements.txt

bash examples/acl/common/run.sh \
  --ops=grouped_matmul \
  --target=grouped_matmul_mx_a8w4
```

仅编译或运行CSV中第0条：

```bash
bash examples/acl/common/run.sh --ops=grouped_matmul \
  --target=grouped_matmul_mx_a8w4 --build-only

bash examples/acl/common/run.sh --ops=grouped_matmul \
  --target=grouped_matmul_mx_a8w4 --ti=0
```

统一runner按grouped_matmul_mx_a8w4.conf完成CSV参数映射、数据生成、
kernel执行和golden校验。验证脚本以非零退出码报告文件大小或精度失败。

## Kernel UT边界

tests/ut/op_kernel/grouped_matmul_mx_a8w4提供tikicpulib单核smoke UT，
覆盖公共模板实例化与连续/TensorList地址路径。tikicpulib不建模该路径的
FP8×FP4 MMAD/Fixpipe数值，因此数值精度以本示例的NPU golden结果为准。

## 统一BlockMmad接口和数据流

两条数据流通过policy区分：本例的`GroupedMatmulWithWeightQuantMx`接收GMM Kernel动态选择的ka/kb/k0，
ScaleB由AIV转换并写入L1；QBMM示例使用固定K分块，由AIC搬运ScaleB。
公共BlockMmad接口和参数约束见[统一BlockMmad文档](../../../../docs/API/gemm/block/block_mmad_weight_prologue_mx.md)。

`grouped_matmul_mx_a8w4.cpp`通过以下字段指定输入、量化Scale和输出地址：

```cpp
typename BlockMmad::Params mmParams{};
mmParams.aGmAddr = aGm;
mmParams.scaleAGmAddr = scaleAGm;
mmParams.scaleBGmAddr = scaleBGm;
mmParams.biasGmAddr = biasGm;
mmParams.cGmAddr = cGm;
```

调用方通过`Params.mmad`提供上述GM地址；L1分区、缓冲容量及ready/free协议由GMM Kernel配置。
AIC与AIV prologue使用相同的L1地址配置，分别完成矩阵计算和Weight/ScaleB前处理。
Kernel根据当前tile计算ka/kb/k0，再调用
`blockMmad(tensorA, tensorScaleA, tensorScaleB, tensorC, ka, kb, k0)`；bias是否启用由构造参数决定。
此处ScaleB GM Tensor为接口参数，AIC直接消费AIV已转换并写入L1的ScaleB。

GMM Kernel内的`CalcDynamicKBlock`以当前tile的实际M/N选择kb和k0，再选择kb整数倍的ka。A在一个ka窗口内
只搬入L1一次，供多个kb权重块使用；每个kb块完成后释放对应B槽位，A在ka窗口结束后切换槽位。
ScaleA使用独立的4096元素K窗口，其槽位切换不依赖ka；ScaleB的转换与L1写入由AIV完成。
