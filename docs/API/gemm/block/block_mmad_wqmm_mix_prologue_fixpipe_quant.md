# Block Mmad Wqmm Mix Prologue Fixpipe Quant

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_wqmm_mix_prologue_fixpipe_quant.h)

## 功能说明

这是`BlockMmad<MatmulWithWeightQuantPergroup, ...>`的arch35特化，负责AIC（Cube）侧
的单tile T-CG per-group量化matmul：等待AIV（Vector）把FP4权重反量化成FP8写入共享
L1后，搬入L0执行FP8×FP8 MMAD，最后Fixpipe阶段乘per-channel yScale量化输出
（`out = (x1 @ (x2 ⊙ x2Scale)) ⊙ yScale`）。

本组件不接收B Tensor——B的L1数据由Kernel内的AIV prologue写入；A/YScale/C是
Kernel准备的per-tile GM slice。转换后权重的BL1槽位也由本组件统一划分：AIV侧通过
`GetSharedMemPtr`查询这些共享地址。

**配套组件**：[Kernel Wqmm Mix Pergroup](../kernel/kernel_wqmm_mix_pergroup.md)和
[Dequant](../../epilogue/tile/arch35/dequant.md)

## 特殊约束

### 架构和policy

仅支持`__NPU_ARCH__ == 3510`（arch35），且只能与`MatmulWithWeightQuantPergroup`组合
（`blaze/gemm/policy/dispatch_policy.h`）。跨核ready/free标志不经过policy，全部取用
公共接口`blaze/gemm/utils/sync.h`：同步模式`SYNC_MODE_INTRA=4`（块内AIC与单个AIV
之间的点对点握手）；ready通道`MIX_AIV_SYNC_AIC_FLAG=1`（AIV -> AIC，B块已写入L1）、
free通道`MIX_AIC_SYNC_AIV_FLAG=0`（AIC -> AIV，B块已读完）。当一个AIC同时与两个
AIV握手、或双buffer需要按槽位区分信号时，一条通道要用两路flag id：第二路取原id
加`MIX_FLAG_ID_MAX=16`，flag id由此分成0 ~ 15与16 ~ 31两段。块侧与Kernel侧共用
同名公共常量，无本地重复定义。

### 模板类型约束

- `BTypeTuple`为二元tuple `{BType, ScaleType}`：B必须为packed FP4，ScaleB
  （`half`/`bfloat16_t`）只在AIV反量化时使用，不进入AIC。
- A必须为`fp8_e4m3fn_t`且非转置ND layout。
- 尾部`BiasType/LayoutBias`槽位仅是签名占位，必须传`void`：T-CG无bias输入。

### 缓冲和同步

- L1总预算512KB，`L1Storage`按传入的`BL1Pingpong/AL1Pingpong/vecPingpong`组合规划
  B/A槽偏移（QUAD模式下B槽0/2与1/3分居两个256KB半区，A槽交错其间）。
- B的L1数据由AIV写入、AIC读取：`InitSync`启动时先发出`BL1Pingpong`个AIC_FREE
  标志，相当于预先声明这些槽位是空的；之后AIV每写完一个槽要先等到一个AIC_FREE，
  AIC每读完一个槽再发回一个AIC_FREE；`EndSync`结束前把最初多发出的那几个标志等
  回来。这样收尾时置位与等待次数刚好配平：AIC一定读完了AIV写入的最后一批数据，
  也不会留下残留的标志位干扰下一次运行。
- 跨核等待/通知用哪路flag id由`BL1Pingpong`模式决定（代码里对应`WeightFlagSel`
  的BASE_ONLY / OFFSET_ONLY / BOTH三种选择）：QUAD时一个AIC配两个AIV，基础id和
  id+16两路都要等/都要发，分别对应两个AIV（BOTH）；DOUBLE时按BL1槽位选，slot 0
  用基础id（BASE_ONLY）、slot 1用id+16（OFFSET_ONLY）；单buffer时看
  `vecCoreParallel`：0表示只有一个AIV，只等/发基础id（BASE_ONLY）；1表示两个AIV，
  两路都等/发（BOTH）。
- A的GM→L1/ L1→L0 / L0C→GM搬运由本组件负责；intra-AIC流水经
  `BufferManager`的槽位锁保护。

## 特殊数据结构

### `Params`

```cpp
struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR cGmAddr;
    GM_ADDR yScaleGmAddr;
    L1TileShape l1TileShape;   // (mAL1Size, nBL1Size, kAL1Size, kBL1Size)
    L0TileShape l0TileShape;   // (baseM, baseN, baseK)
    uint8_t vecCoreParallel;
    uint16_t AL1Pingpong;
    uint16_t BL1Pingpong;      // 限 4 或 2（NZ）/ 4、2、1（ND）
    uint32_t dbL0C;
};
```

| 字段 | 说明 |
| :--- | :--- |
| `aGmAddr` / `cGmAddr` / `yScaleGmAddr` | A、输出C、per-channel yScale的GM地址；yScale为`(1, N)`的uint64行 |
| `l1TileShape` | L1级A/B块尺寸；`kAL1Size`是L1预算内A的自由大块，`kBL1Size`受AIV产能约束偏小，典型`kAL1Size ≥ kBL1Size` |
| `l0TileShape` | L0级基准tile |
| `vecCoreParallel` / `AL1Pingpong` / `BL1Pingpong` / `dbL0C` | 来自host tiling的流水配置 |

### 协作接口

- `GetSharedMemPtr<WeightOperand>(slotId)`：纯地址查询，返回BL1槽相对L1起始的byte
  偏移；`slotId`与AIV侧使用相同映射且小于`BL1Pingpong`。跨核ready/free标志与此
  无关，由sync.h公共同步常量统一管理。
- `WeightOperand`：空的结构体标签（仅用于类型区分），当前共享数据只有weight一种。

它们是Kernel prologue与BlockMmad之间的内部协作契约，调用方通过Kernel使用，不应
自行创建第二套L1地址或同步协议。

## 特殊成员方法

### 构造函数和析构函数

```cpp
__aicore__ inline explicit BlockMmad(const Params& params);
__aicore__ inline ~BlockMmad();
```

构造只做布局计算和`L1Storage`初始化，不含任何只属于AIC的操作（`SetMMLayoutTransform`
内部已按核类型区分，仅在AIC上生效），所以AIC和AIV都能执行同一个构造——配对的
AIV侧构造相同实例，即可查询到与AIC一致的共享地址。析构时关闭MM layout transform。

### `InitAIC` / `InitSync`

```cpp
__aicore__ inline void InitAIC();    // AIC 专属：初始化 L1A/BL1/L0/L0C/ScaleL1 槽位
__aicore__ inline void InitSync();   // AIC 专属：预先发出 BL1Pingpong 个 free 标志
```

### `operator()`

```cpp
template <typename TensorA_, typename TensorYScale_, typename TensorC_>
__aicore__ inline void operator()(const TensorA_& gmBlockA, const TensorYScale_& gmBlockYScale,
                                  const TensorC_& gmBlockC, const BlockShape& blockShape);
```

三个Tensor为当前scheduler tile的GM slice（A: `(validM, k)`，YScale: `(1, validN)`，
C: `(validM, validN)`）；一次调用处理一个M/N tile，K/AL1/BL1/L0循环在内部完成。

## 计算流程

1. 记录tile的`validM/validN`，按`kSingleCoreIterNum`（K按`min(kAL1Size, kBL1Size)`
   分段数）进入K生成循环。
2. 外层生成循环（步进`kAl1Factor`）表达"A槽驻留期"：每代先把A的当前K段
   ND2NZ搬入L1（`GetAL1`），随后在内层按`kBL1Size`逐B块推进。
3. 内层每个`kFactorIdx`：`WaitBL1`（B块整倍数边界处等AIV的ready标志）→
    `IterateMatmul`（L1→L0搬运 + MMAD累加到L0C；从共享BL1槽的intra-slot偏移读
    转换后B）→ `PostProcess`（B块整倍数边界处发回free标志、推进BL1槽）。
4. K循环结束后`FixpipeOutput`：yScale搬入L1尾部，L0C经`copy_l0c_to_gm`携带
   scale量化写回C的GM slice；末代/末块双尾截断对齐在循环边界处理。

A的生成循环只为把"一个A槽的整个使用周期"圈进bufMgr槽位锁的作用域，B的驻留
用一个取模判断控制重载，两级循环与ops-nn旧实现的逐拍推进等价。

## Kernel内部调用

该Block不能脱离配套的AIV写入方独立调用：执行时按相同tile序列等AIV写入B并发
ready标志，AIV也依赖其`GetSharedMemPtr`查询BL1地址。完整类型组装和参数构造见
[Kernel Wqmm Mix Pergroup](../kernel/kernel_wqmm_mix_pergroup.md#调用示例)。

```cpp
BlockMmad blockMmad(params.mmadParams);
blockMmad.InitAIC();
blockMmad.InitSync();
for (uint64_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
    // scheduler tile → blockA/blockYScale/blockC GM slice
    blockMmad(blockA, blockYScale, blockC, blockShape);
}
```

## 适用场景

- `GemmUniversal` Weight-Quant-Pergroup特化的AIC计算侧。
- 配套Kernel支持arch35 T-CG per-group A8W4 Weight ND/NZ输入，AIV负责反量化
  前处理，输出经per-channel yScale量化。
- 不适合单独调用；没有配套的AIV写入方时，B的L1数据和ready标志都不存在。
