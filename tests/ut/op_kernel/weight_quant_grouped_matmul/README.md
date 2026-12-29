# Grouped Matmul权重反量化UT

## 测试内容

本目录使用gtest和仓库的Kernel测试框架，检查分组矩阵乘的任务分配与Tensor布局。目标为Ascend 960（`ascend960DT_968B7`），通过[CMakeLists.txt](./CMakeLists.txt)的`AddOpTestCase`注册。

M表示输入/输出的行数，N表示输出通道数，K表示矩阵乘累加维度，E表示专家数。每个矩阵计算核AIC配对一个向量计算核AIV，两者需要取得相同的输出块序列。

权重方向使用NN/NT：NN表示x、weight均不转置，权重连续存储为`[E,K,N]`；NT表示x不转置、weight转置，权重连续存储为`[E,N,K]`。两者的逻辑计算维度均为`[M,K]×[K,N]`。

## 用例组织

### 调度测试

[test_a16w8_scheduler.cpp](./test_a16w8_scheduler.cpp)调用实际的`BlockSchedulerGmmSwatWithTailSplit`，使用8对AIC/AIV，分别检查有bias和无bias的基本块配置。

| 配置 | 输入 |
| --- | --- |
| 每专家行数 | `[0,1,129,0,255,1025]`，含空专家和非均匀分组 |
| N、K | N = 273，K = 1041 |
| M基本块 | 无bias为256，有bias为240 |
| N基本块 | 256 |

测试Kernel将每个核、每个专家的任务记录为`(行起点,列起点,行数,列数)`。Host读取记录后检查：

- 每个专家、每个物理核的任务数量符合独立预期，配对的AIC/AIV任务数量、顺序及块尺寸一致。
- 空专家没有任务；有效块全部位于该专家的输出范围内。
- 每个有效输出元素恰好被一个AIC任务覆盖。
- N方向的块起点按16元素对齐，跨专家继续分配任务。

最大专家有`ceil(1025/240) × ceil(273/256) = 10`个原始块，分到8个核后每核至多处理`ceil(10/8) = 2`块。普通组从前组结束核的下一核继续分配。只有列表末组有效且结束核号加一不超过发核数的一半时才尝试尾拆，每核至多增加一轮，因此记录容量为`2+1=3`。

各组的精确任务数如下，数组按物理核0–7排列，忽略行数或列数为零的拆分块：

| 专家编号 | 行数 | 无bias | 有bias |
| --- | --- | --- | --- |
| 0 | 0 | [0,0,0,0,0,0,0,0] | [0,0,0,0,0,0,0,0] |
| 1 | 1 | [1,1,0,0,0,0,0,0] | [1,1,0,0,0,0,0,0] |
| 2 | 129 | [0,0,1,1,0,0,0,0] | [0,0,1,1,0,0,0,0] |
| 3 | 0 | [0,0,0,0,0,0,0,0] | [0,0,0,0,0,0,0,0] |
| 4 | 255 | [0,0,0,0,1,1,0,0] | [0,0,0,0,1,1,1,1] |
| 5 | 1025 | [1,1,1,1,1,1,2,2] | [2,2,2,2,2,2,2,2] |

测试Kernel只在容量内写记录，但计数始终累加；Host在读取记录前用致命断言检查容量及配对核的数量一致性。`SCOPED_TRACE`提供M基本块大小、专家编号和物理核编号，便于定位数量或覆盖范围不一致的位置。

### Tensor视图测试

[test_a16w8_tensor_views.cpp](./test_a16w8_tensor_views.cpp)构造实际Tensor layout和slice，使用独立的地址公式检查坐标映射。

| 用例 | 检查内容 |
| --- | --- |
| BatchedNdNnAndNtTails | E = 4、K = 529、N = 273时，专家维和K/N尾块的地址映射；两种方向的L1布局 |
| PaddedVfPitchDoesNotShrinkOnTail | Vector输出尾块保持原有分组跨度，避免尾块改变物理行距 |
| TwoOrientationSpecificVfTilesCoverBl1WithoutOverlap | 两次Vector计算的结果拼入一份L1权重块，覆盖完整有效区域且不重叠 |
| InputStageSlicesRetainFullRowPitch | 从256×256输入缓冲区切出第二个子块后，仍使用父Tensor的连续维度跨度 |

Vector输出以16个FP16/BF16元素为一个基本组，称为C0。NN按N的C0分组，NT按K的C0分组；每组物理跨度为`129×16`个元素。测试同时检查有效数据范围与搬运所需的C0补齐范围。

`TwoOrientationSpecificVfTilesCoverBl1WithoutOverlap`使用分层`SCOPED_TRACE`记录权重方向、`kL1/n`和当前子块的`kStart/nStart/tileK/tileN`。断言失败时，gtest将这些上下文与失败位置一起输出，可据此定位两次Vector计算中的具体子块。

UB是Vector使用的片上缓冲区，BL1是L1中保存转换后权重的缓冲区。一个完整256×256 BL1块由两次Vector函数计算填充：NN沿K分成两个128×256子块，NT沿N分成两个256×128子块。尾块测试覆盖1、15、16、17、63、64、65、127、128、129、255、256等相关边界。

### 前处理配置与参数视图测试

[test_weight_antiquant_config.cpp](./test_weight_antiquant_config.cpp)通过`kernel_universal.h`聚合入口实例化生产代码的`GroupedWeightAntiquantConfig`，检查两种输入类型、四种weight类型、NN/NT和合法offset组合，共20组前处理配置。bias不参与配置选择。

用例检查逐通道Policy的单AIV约束、输入/输出槽字节数、GM权重坐标映射、输出尾块的C0补齐和固定pitch，以及跨专家、跨K段的参数子视图。UB总预算由UT按`Config::OUTPUT_BASE + Policy::UB_MTE2_BUFFER_NUM * Config::OUTPUT_SLOT_BYTES`计算，先核对265,216B（259KiB）的布局预算，再通过`AscendC::GetUBSizeInBytes()`取得UT编译目标的SDK可用UB容量，检查容量非零且总占用不超过该容量。该接口在CPU UT中采用目标平台定义，不查询已连接的设备；容量不可用时测试失败，不回退到手写常量。生产配置保留各区域大小和布局约束。参数视图保持`[E,N]`的逐通道含义。

## 构建与运行

准备目标SoC的CANN和CPU-debug运行库后，在仓库根目录执行：

```bash
bash build.sh --opkernel -u \
  --soc=ascend960 --ops=weight_quant_grouped_matmul
```

`--ops`对应本目录名称。调度用例使用`blaze_kernel_stub.h`和`KERNEL_RUN_KF`启动测试Kernel；视图用例直接比较Tensor的形状和坐标映射。构建入口及目标SoC映射见[Kernel UT CMake](../CMakeLists.txt)。

## 配套数值测试

完整权重反量化和矩阵乘的输入生成、设备调用及输出比较由[grouped_matmul_weight_antiquant示例](../../../../examples/acl/grouped_matmul/grouped_matmul_weight_antiquant/README.md)提供。该示例有50组类型、bias、offset和权重方向配置，并附带Python数据生成器与校验器的单元测试。

接口、计算公式和缓冲区说明见[Kernel文档](../../../../docs/API/gemm/kernel/kernel_wqgmm_mix_antiquant.md)；AIC的矩阵乘流程和bias处理见[BlockMmad文档](../../../../docs/API/gemm/block/block_mmad_wqmm_mix_weight_prologue.md)。
