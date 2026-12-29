# Kernel Matmul StreamK

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_streamk.h)

## 功能说明

StreamK矩阵乘Kernel，支持AIC + AIV双核协同计算。支持workspace（用于K轴切分中间结果）、DP+SK混合策略、AIC-AIV跨核同步，适用于大矩阵、高并行度场景。

**继承自**：[Kernel Matmul基础框架](./kernel.md)

## 特殊约束

### BlockEpilogue限制

仅支持`BlockEpilogueMatmulStreamK`系列组件，不支持`BlockEpilogueEmpty`。

### 计算模式

支持AIC + AIV双核协同：

- **AIC核**：执行矩阵乘计算（BlockMmadStreamK）
- **AIV核**：执行后处理（BlockEpilogueMatmulStreamK）

### Workspace必需

必须提供workspace用于存储K轴切分的中间结果：

- AIC计算结果输出到workspace
- AIV从workspace读取并汇聚（Add）
- 最终结果输出到GM

### BlockScheduler限制

仅支持`BlockSchedulerMatmulStreamK`调度器，支持DP+SK混合策略。

### tiling准入条件

进入StreamK Kernel前必须满足调度器的[准入条件](../block/block_scheduler_matmul_streamk.md#准入条件)，核心约束：

- `(mBlockNums × nBlockNums) % usedCoreNum != 0`：MN块数整除核数时不存在SK块，末轮DP块会被误判为SK并写入workspace，而AIV侧`lastLoopTotalCnt == 0`全部早退不回写，导致输出整片全零
- 多batch场景需同时保证`(mBlockNums × nBlockNums × batch) % usedCoreNum != 0`（AIV的早退判断按含batch口径计算）
- **无kernel侧兜底**，整除场景须由tiling侧退回非StreamK模板（如Basic），或调整baseM/baseN/usedCoreNum使余数非零

### HF32模式

可选HF32计算模式，通过scheduler参数控制。

### AIC-AIV同步

使用`Gemm::Sync::NotifyVector`（AIC侧）和`Gemm::Sync::WaitForCube`（AIV侧）进行跨核同步：

- AIC完成后设置同步标志
- AIV等待同步标志后执行后处理

### L0C2Out模式

支持两种Fixpipe输出模式：

- **ON_THE_FLY**：实时输出模式
- **ND_FIXPIPE_1_2**：ND 1v2优化模式（stride对齐到32B）

### L2 Cache配置

可选禁用A/B矩阵的L2 Cache，避免大矩阵场景下的缓存污染：

```text
SetL2Cache(gmA, gmB, params.schParams.l2CacheMode);
```

## 特殊静态常量

| 常量 | 说明 |
|------|------|
| AIC_SYNC_AIV_MODE_4 | 同步模式（MODE_4） |
| AIC_SYNC_AIV_FLAG | AIC同步AIV标志ID（8） |
| FLAG_ID_MAX | 标志ID最大值（16） |
| BLOCK_BASE_M | Block基础M维度（256） |
| BLOCK_BASE_N | Block基础N维度（256） |
| BLOCK_BYTE_SIZE | Block字节对齐大小（32） |

## 特殊数据结构

### Params

```cpp
struct Params {
    ProblemShape problemShape;          // 问题 shape (m, n, k, batch)
    BlockMmadParams mmadParams;         // mmad 参数（包含 workspace 地址）
    BlockEpilogueParams epilogueParams; // epilogue 参数
    BlockSchedulerParams schParams;     // scheduler 参数
};
```

### BlockMmadParams（StreamK特有）

```cpp
struct Params {  // BlockMmad::Params
    GM_ADDR aGmAddr;         // A 矩阵 GM 地址
    GM_ADDR bGmAddr;         // B 矩阵 GM 地址
    GM_ADDR cGmAddr;         // C 矩阵 GM 地址（可选，DP 模式）
    GM_ADDR biasGmAddr;      // Bias GM 地址（可选）
    GM_ADDR workspaceGmAddr; // Workspace GM 地址（必需）
    ....
};
```

说明：workspace用于存储SK模式下的中间计算结果。

## 特殊成员方法

### 构造函数

```cpp
__aicore__ inline GemmUniversal()
```

功能：构造GemmUniversal（KernelMatmulStreamK）对象。

### 析构函数

```cpp
__aicore__ inline ~GemmUniversal()
```

功能：析构GemmUniversal（KernelMatmulStreamK）对象。

### Init函数

```cpp
__aicore__ inline void Init(Params const& params)
```

功能：初始化Kernel，提取问题规模、GM地址、workspace地址。
执行流程：

1. 提取BlockMmad参数（包含workspace地址）
2. 设置A、B、C、workspace的GM地址
3. 判断bias地址是否为nullptr

### SetL2Cache函数

```cpp
template <typename TensorA, typename TensorB>
__aicore__ inline void SetL2Cache(TensorA& gmA, TensorB& gmB, uint32_t l2CacheMode)
```

功能：根据L2CacheMode配置A/B矩阵的L2 Cache。
参数说明：

| 参数 | 类型 | 说明 |
|------|------|------|
| gmA | TensorA | A矩阵GM Tensor |
| gmB | TensorB | B矩阵GM Tensor |
| l2CacheMode | uint32_t | L2 Cache配置模式 |

支持的L2CacheMode：

- `L2_CACHE_DEFAULT`：L2 Cache使能（默认）
- `A_L2_CACHE_DISABLE`：禁用A矩阵L2 Cache
- `B_L2_CACHE_DISABLE`：禁用B矩阵L2 Cache
- `ALL_L2_CACHE_DISABLE`：禁用所有L2 Cache

### operator函数

```cpp
__aicore__ inline void operator()(Params const& params)
```

功能：执行StreamK矩阵乘Kernel计算。
执行流程：
**公共部分**：

1. 调用`Init(params)`设置参数
2. 创建BlockScheduler实例
3. 获取L1/L0 tile形状、tile数量

**AIC核执行流程**：

1. Block索引检查：超出实际数量则设置同步标志并返回
2. HF32模式设置
3. BlockMmadStreamK初始化
4. Layout构建：A、B、C、Bias
5. GM Tensor创建
6. L2 Cache配置（通过SetL2Cache）
7. Tile循环处理：
   - **DP模式**：结果输出到GM
   - **SK模式**：结果输出到workspace
   - **Preload**：SK模式下预加载下一轮tile
8. AIC-AIV同步：设置`AIC_SYNC_AIV_FLAG`
9. 清理：关闭HF32模式

**AIV核执行流程**：

1. Block索引检查：超出处理范围则等待同步并返回
2. 等待AIC同步标志`AIC_SYNC_AIV_FLAG`
3. 调用`SyncAll`全核同步
4. BlockEpilogueMatmulStreamK初始化
5. 执行后处理：
   - 从workspace读取中间结果
   - 执行Add汇聚（K轴切分累加）
   - 执行类型转换（float → half/bf16）
   - 执行可选ReLU
   - 输出到GM

### DP+SK混合策略

```text
// DP 模式：前 (mTileNum * nTileNum - tailMNTileNum) 个 tile
// SK 模式：后 tailMNTileNum * skKTileNum 个 tile
```

说明：

- **DP（Data Parallel）模式**：每个tile完整计算，结果直接输出到GM
- **SK（StreamK）模式**：K轴切分，结果输出到workspace，AIV汇聚

### Preload优化

```text
if (!bs.CheckIsSkScene(0)) { // SK Preload in DP+SK
    if (tileIdx % usedCoreNum < tailSKTotalTileNum &&
        (CeilDiv(tileIdx + 1, usedCoreNum) == (CeilDiv(tileNum, usedCoreNum) - 1))) {
        tmpTileIdx = tileIdx + usedCoreNum;  // Preload 下一轮 SK tile
    }
}
```

说明：在最后一轮DP tile时，预加载SK tile数据到L1，减少SK阶段加载延迟。

## 调用示例

### Kernel组装与调用

```cpp
// ============== 1. 类型定义 ==============
using AType = half;                                    // A 矩阵数据类型
using BType = half;                                    // B 矩阵数据类型
using CType = float;                                   // C 矩阵计算类型（L0C 累加）
using OutType = half;                                  // C 矩阵输出类型
using BiasType = float;                                // Bias 数据类型（可选）
using LayoutA = asc::te::nd_ext_layout_ptn;         // A 矩阵布局（NDExt 支持 stride）
using LayoutB = asc::te::nz_layout_ptn;             // B 矩阵布局（NZ 格式，权重优化）
using LayoutC = asc::te::nd_ext_layout_ptn;          // C 矩阵布局（NDExt 支持 stride）
using LayoutBias = LayoutC;                            // Bias 布局

// ============== 2. ProblemShape 定义 ==============
// 形状：(m, n, k, batch)，batch=0 或 1 表示单 batch
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

// ============== 3. BlockScheduler 组装 ==============
// StreamK 使用专门的 BlockSchedulerMatmulStreamK
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;

// ============== 4. BlockMmad 组装 ==============
// DispatchPolicy: 调度策略，支持 L0C2Out 模式选择
// ON_THE_FLY: 实时输出模式
// ND_FIXPIPE_1_2: ND 1v2 优化模式（stride 对齐到 32B）
using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<Blaze::Gemm::MatMulL0C2Out::ON_THE_FLY>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<
    DispatchPolicy, AType, LayoutA,
    BType, LayoutB, CType, LayoutC,
    BiasType, LayoutBias>;

// ============== 5. BlockEpilogue 组装 ==============
// StreamK 必须使用 BlockEpilogueMatmulStreamK，不支持 Empty
// 参数：计算类型，输出类型，调度策略
using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueMatmulStreamK<CType, OutType, DispatchPolicy>;

// ============== 6. Kernel 组装 ==============
using StreamKKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

// ============== 7. Params 构造 ==============
using Params = typename StreamKKernel::Params;
Params params;

// --- ProblemShape 参数 ---
params.problemShape = {m, n, k, batch};              // (M, N, K, Batch)

// --- BlockMmad 参数 ---
params.mmadParams.aGmAddr = aGM;                     // A 矩阵 GM 地址
params.mmadParams.bGmAddr = bGM;                     // B 矩阵 GM 地址
params.mmadParams.cGmAddr = cGM;                     // C 矩阵 GM 地址
params.mmadParams.biasGmAddr = biasGM;               // Bias GM 地址（可选，nullptr 表示无 bias）
params.mmadParams.workspaceGmAddr = workspaceGM;    // Workspace GM 地址（必需，SK 模式使用）
params.mmadParams.mL1 = 256;                         // L1 M 维度尺寸
params.mmadParams.nL1 = 256;                         // L1 N 维度尺寸
params.mmadParams.kL1 = 128;                         // L1 K 维度尺寸
params.mmadParams.mL0 = 128;                         // L0 M 维度尺寸
params.mmadParams.nL0 = 128;                         // L0 N 维度尺寸
params.mmadParams.kL0 = 64;                          // L0 K 维度尺寸
params.mmadParams.l1Stages = 2;                      // L1 缓冲数量（双缓冲）
params.mmadParams.l0cStages = 1;                     // L0C 缓冲数量（单缓冲）

// --- BlockScheduler 参数 ---
params.schParams.usedCoreNum = 8;                    // 使用的核心数量
params.schParams.baseM = 128;                        // M 轴 L0 base 尺寸
params.schParams.baseN = 128;                        // N 轴 L0 base 尺寸
params.schParams.baseK = 64;                         // K 轴 L0 base 尺寸
params.schParams.singleCoreK = 256;                  // 单核 K 维度大小（用于 SK 模式 K轴切分）
params.schParams.kL1 = 128;                          // K 轴 L1 tile 尺寸
params.schParams.isHf32 = 0;                         // HF32 模式标志（0=关闭）
params.schParams.l2CacheMode = Blaze::Gemm::L2_CACHE_DEFAULT;  // L2Cache 使能

// --- BlockEpilogue 参数 ---
params.epilogueParams.cGmAddr = cGM;                 // C 矩阵 GM 地址（最终输出）
params.epilogueParams.workspaceGmAddr = workspaceGM; // Workspace GM 地址（中间结果读取）

// ============== 8. Kernel 调用 ==============
StreamKKernel streamk;
streamk(params);                                      // 执行 StreamK 矩阵乘计算
```

### 常用配置示例

**DP+SK混合策略场景**：

```cpp
// DP 模式处理大部分 tile，SK 模式处理尾块
params.schParams.usedCoreNum = 8;                    // 使用 8 个核心
params.schParams.baseM = 128;
params.schParams.baseN = 128;
params.schParams.baseK = 64;
params.schParams.singleCoreK = k / 4;                // SK 模式 单核 K 维度
params.schParams.kL1 = 128;                          // L1 K 维度
params.mmadParams.l1Stages = 2;                      // 双缓冲提升性能
params.mmadParams.l0cStages = 1;
params.schParams.l2CacheMode = Blaze::Gemm::ALL_L2_CACHE_DISABLE;  // 禁用 L2 Cache
```

**大矩阵场景（ND_FIXPIPE_1_2优化）**：

```cpp
// 使用 ND_FIXPIPE_1_2 模式，stride 对齐到 32B
using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<Blaze::Gemm::MatMulL0C2Out::ND_FIXPIPE_1_2>;
params.schParams.baseM = 256;                        // 大 Block 尺寸
params.schParams.baseN = 256;
params.schParams.baseK = 128;
params.schParams.usedCoreNum = 16;                   // 使用更多核心
params.mmadParams.l1Stages = 2;                      // 双缓冲
params.mmadParams.l0cStages = 1;
params.schParams.l2CacheMode = Blaze::Gemm::ALL_L2_CACHE_DISABLE;  // 避免缓存污染
```

**Workspace大小配置**：

```cpp
// Workspace 大小计算：tailMNTileNum × skKTileNum × BLOCK_BASE_M × CeilAlign(BLOCK_BASE_N, 32) × sizeof(float)
// N 方向需按 32 元素向上对齐（与实现 kernel_matmul_streamk.h 中 alignedBaseN 的划分一致）
// 示例：假设尾块 tile 数量为 4，SK 切分 K 轴数量为 2
constexpr int64_t BLOCK_BASE_M = 128;
constexpr int64_t BLOCK_BASE_N = 128;
constexpr int64_t BLOCK_BASE_N_ALIGNED = (BLOCK_BASE_N + 31) / 32 * 32;  // CeilAlign(BLOCK_BASE_N, 32)
size_t workspaceSize = 4 * 2 * BLOCK_BASE_M * BLOCK_BASE_N_ALIGNED * sizeof(float);
GM_ADDR workspaceGM = AllocWorkspace(workspaceSize);
```

**Preload优化配置**：

```cpp
// Preload 优化在最后一轮 DP tile 时预加载 SK tile 数据
// 无需额外参数配置，Kernel 内部自动判断 Preload 时机
params.mmadParams.l1Stages = 2;                      // 双缓冲支持 Preload
params.schParams.usedCoreNum = 8;
```

**HF32计算模式（仅float32输入合法）**：

```cpp
// float32 输入时启用 HF32 模式，FP32 以 HF32 格式参与 Cube 计算，提升计算性能
params.schParams.isHf32 = 1;                         // 启用 HF32 模式（仅 dtype=float32 时有效）
```

## 数据流

### 存储层次

```text
GM (A/B/Bias) → BlockScheduler (DP+SK 混合调度) → L1 → L0 → L0C
                                                          ↓
                                          DP: → GM (C)
                                          SK: → Workspace → AIV → GM (C)
```

### DP模式流程

```text
AIC: GM → L1 → L0 → Mmad → L0C → GM (C)
```

### SK模式流程

```text
AIC: GM → L1 → L0 → Mmad → L0C → Workspace (K 轴切分)
AIV: Workspace → Add 汇聚 → Cast → ReLU → GM (C)
```

### Kernel执行流程

```text
BlockScheduler 初始化（DP+SK 策略）
    ↓
DP Tile 循环（完整 tile）
    ↓
AIC 计算 → 输出到 GM
    ↓
SK Tile 循环（K 轴切分）
    ↓
AIC 计算 → 输出到 Workspace
    ↓
AIC-AIV 同步（`Sync::NotifyVector`）
    ↓
AIV 后处理 → 输出到 GM
```

### Workspace布局

```text
workspace 布局：
offsetWorkspace = (((tileIdx % usedCoreNum) / skKTileNum) * skKTileNum + kCntIndex) * BLOCK_BASE_M * CeilAlign(BLOCK_BASE_N, 32)
```

说明：每个 (m, n) tile的K轴切分结果按顺序存储在workspace中；`offsetWorkspace`以float元素（非字节）为单位，实现中workspace指针为`__gm__ float*`，直接在该元素偏移上寻址。

## 性能优化建议

### DP+SK混合策略配置

- **策略选择**：
  - DP模式：前 (mTileNum × nTileNum - tailMNTileNum) 个tile完整计算，结果直接输出到GM
  - SK模式：后tailMNTileNum个tile进行K轴切分，结果输出到workspace，AIV汇聚
- **参数调优**：
  - `usedCoreNum`：建议设置为物理核心数量的1/2到2/3，预留资源给AIV
  - `singleCoreK`：SK模式下单核处理的K维度大小，建议`k / 4`
  - `skKTileNum`：SK模式下K轴切分数量，建议2-4
- **负载均衡**：通过调整`tailMNTileNum`和`skKTileNum`，确保DP和SK阶段负载均衡

### L0C2Out模式选择

- **ON_THE_FLY模式**：
  - 实时输出模式，适用于小到中等矩阵
  - 无需stride对齐要求
  - 较低的内存占用
- **ND_FIXPIPE_1_2模式**：
  - ND 1v2优化模式，适用于大矩阵
  - 要求stride对齐到32B
  - 更高的输出效率
  - 配置示例：

    ```cpp
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<Blaze::Gemm::MatMulL0C2Out::ND_FIXPIPE_1_2>;
    params.schParams.baseM = 256;  // 使用更大的 base 尺寸
    params.schParams.baseN = 256;
    params.schParams.baseK = 128;
    ```

### L2 Cache配置

- **大矩阵场景**：
  - 建议禁用L2 Cache避免缓存污染
  - 使用`ALL_L2_CACHE_DISABLE`禁用所有L2 Cache
  - 配置示例：`params.schParams.l2CacheMode = Blaze::Gemm::ALL_L2_CACHE_DISABLE;`
- **小矩阵场景**：
  - 可保留L2 Cache提升数据复用
  - 使用`L2_CACHE_DEFAULT`保留默认配置
- **选择性禁用**：
  - 禁用A矩阵L2 Cache：`A_L2_CACHE_DISABLE`
  - 禁用B矩阵L2 Cache：`B_L2_CACHE_DISABLE`

### L1/L0缓冲配置

- **小矩阵场景**：
  - L1单缓冲：`l1Stages = 1`
  - L0C单缓冲：`l0cStages = 1`
  - 减少缓冲开销
- **中等矩阵场景**：
  - L1双缓冲：`l1Stages = 2`
  - L0C单缓冲：`l0cStages = 1`
  - 平衡性能和资源
- **大矩阵场景**：
  - L1双缓冲或四缓冲：`l1Stages = 2`或`4`
  - L0C单缓冲或双缓冲：`l0cStages = 1`或`2`
  - 提升数据搬运效率

### Workspace配置

- **大小计算**：
  - 基本公式：`tailMNTileNum × skKTileNum × BLOCK_BASE_M × CeilAlign(BLOCK_BASE_N, 32) × sizeof(float)`（N方向按32元素向上对齐）
- 示例：尾块4个，SK切分2次，Block 128×128

  ```cpp
  size_t workspaceSize = 4 * 2 * 128 * 128 * sizeof(float);  // 512KB
  ```

- **内存规划**：
  - 提前分配足够大的workspace
  - workspace地址对齐到32B边界
  - 避免workspace与其他GM数据冲突
- **性能影响**：
  - workspace大小影响SK模式的存储效率
  - 过小的workspace会导致多次K轴切分，增加开销

### Preload优化

- **原理**：在最后一轮DP tile时，预加载SK tile数据到L1
- **配置要求**：
  - L1双缓冲：`l1Stages = 2`
  - 无需额外参数，Kernel自动判断Preload时机
- **性能提升**：
  - 减少SK阶段数据加载延迟
  - 平滑DP到SK的过渡
- **适用场景**：
  - DP+SK混合策略
  - 大矩阵场景，数据加载延迟明显

### AIC-AIV同步优化

- **同步机制**：
  - AIC完成计算后设置同步标志：`Sync::NotifyVector`
  - AIV等待同步标志后执行后处理：`Sync::WaitForCube`
  - 全核同步：`SyncAll`
- **优化建议**：
  - 确保AIC和AIV任务分配均衡
  - 避免过长的同步等待时间
  - 合理设置`usedCoreNum`，预留AIV资源

### HF32计算模式

- **适用条件**：仅float32输入可启用（isHf32只与float32输入组合有效）
- **作用**：FP32数据以HF32格式参与Cube计算，提升计算性能
- **配置方式**：`params.schParams.isHf32 = 1;`
- **注意事项**：
  - HF32对FP32输入做舍入（尾数位数减少），计算结果存在相应精度损失
  - 适用于允许该精度损失、以计算性能为优先的场景，启用前需验证输出误差
  - isHf32仅切换Cube的HF32计算模式，不改变L0C累加类型与布局

### NZ格式优化

- **权重矩阵（B）**：优先使用NZ格式，提升L1/L0搬运效率
- **激活矩阵（A）**：使用NDExt格式，支持灵活stride配置
- **输出矩阵（C）**：使用NDExt格式，便于后续处理

### 适用场景

- **大矩阵场景**：(m × n × k) 较大，需要多核并行
- **K轴切分场景**：K维度远大于M/N，需要K轴切分优化
- **高并行度场景**：需要充分利用AIC和AIV双核
- **FP32高吞吐场景**：float32输入可启用HF32模式提升计算性能（存在相应精度损失）
