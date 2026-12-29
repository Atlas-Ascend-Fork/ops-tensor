# Kernel QGMM SwiGLU MX

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_qgmm_swiglu_mx.h)

## 功能说明

`KernelGmmSwiGluMixMx`对应的`GemmUniversal`特化将MXFP8 Grouped
MatMul、SwiGLU和MX输出量化组成一个AIC:AIV = 1:2的MIX Kernel。输入矩阵乘
的完整N维由前后两个等宽半区组成，AIC计算两个半区，AIV执行SwiGLU后将
输出宽度缩减为原来的一半，并写出量化结果`y`与E8M0 `yScale`。

本组件使用
[BlockMmad QGMM MX](../block/block_mmad_qgmm_mx.md)、
[BlockScheduler GMM SWAT](../block/block_scheduler_gmm_swat_with_tail_split.md)
和[BlockEpilogue SwiGLU MX Quant](../../epilogue/block/block_epilogue_swiglu_mx_quant.md)。

## 支持范围

- `AType`、`BType`仅支持MXFP8；`CType`、`BiasType`固定为`float`。
- `LayoutA`固定为ND。
- `LayoutB`支持ND、DN、NZ和ZN；NZ/ZN为物理WeightNZ路径。
- `LayoutC`、`LayoutBias`不支持NZ/ZN。
- ScaleA、ScaleB和输出scale使用E8M0。
- 当前融合路径不计算bias，`cGmAddr`和`biasGmAddr`为未使用槽位。
- `groupType`固定为0；`groupListType`支持0（累计offset）和1（逐组count）。
- V3 WeightNZ接口使用`singleW=1`，即一个连续Tensor承载全部expert。

## Shape与布局契约

下表使用`NFull=2*NOut`。源码中的`GMMTiling::n`和`ProblemShape::N`
均表示`NFull`。

| 张量 | 逻辑shape | dtype / layout | 空指针语义 |
| --- | --- | --- | --- |
| A / X | `[M, K]` | MXFP8 / ND | `groupNum>0`时必须非空 |
| B / Weight（非转置） | `[E, K, NFull]` | MXFP8 / ND或NZ | 必须非空 |
| B / Weight（转置） | `[E, NFull, K]` | MXFP8 / DN或ZN | 必须非空 |
| ScaleA / XScale | `[M, ceil(K/64), 2]` | E8M0 / ScaleA-ND | 必须非空 |
| ScaleB / WeightScale（非转置） | `[E, ceil(K/64), NFull, 2]` | E8M0 / ScaleB-ND | 必须非空 |
| ScaleB / WeightScale（转置） | `[E, NFull, ceil(K/64), 2]` | E8M0 / ScaleB-DN | 必须非空 |
| groupList | `[E]` | int64 / ND | `groupNum>0`时必须非空 |
| y | `[M, NOut]` | MXFP8 / ND | 必须非空 |
| yScale | `[M, ceil(NOut/64), 2]` | E8M0 / ND | 必须非空 |

表中转置shape是低层Kernel接收的归一化内部Tensor。上层ACLNN
WeightNZ V3接口通过stride识别ZN，其公开入口view仍为`[E,K,NFull]`和
`[E,ceil(K/64),NFull,2]`；上层在下发Kernel前分别交换K/N与scaleK/N，形成
表中的转置内部shape。直接调用Blaze Kernel的示例则按表中shape构造ZN/DN Tensor。

NZ/ZN权重按expert分别做物理padding。Kernel依据实际`K/NFull`的分形
大小为`singleW=1`计算每个expert的物理起始地址，不能使用未padding的逻辑
元素数作为expert stride。共享Kernel的`singleW=0` TensorList路径直接使用
对应expert的Tensor地址，不再追加group stride；这不扩展V3 WeightNZ的
单Tensor限制。ScaleB仍使用ScaleB-ND/ScaleB-DN逻辑布局。

## SwiGLU与量化口径

共享Epilogue保留`swigluMode=0`以兼容既有V2内部调用；本V3路径只允许
`swigluMode=2`，不公开mode 0、mode 1或其他模式。mode 2将前半区作为激活
分支，后半区作为gate：

```text
act  = min(left, clampLimit)
gate = clamp(right, -clampLimit, clampLimit) + gluBias
yFp  = act / (1 + exp(-gluAlpha * act)) * gate
```

V3 MXFP8接口公开`scaleAlg=0`（OCP）和`scaleAlg=1`（cuBLAS），并要求
`dstTypeMax=0`。Epilogue复用`Tile::MxQuant`并只选择OCP/cuBLAS算法，
没有动态dtype range分支，V3调用方不得传入`scaleAlg=2`。

## 参数结构

```cpp
struct GMMTiling {
    uint32_t groupNum;
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t kAL1;
    uint32_t kBL1;
    uint32_t scaleKAL1;
    uint32_t scaleKBL1;
    uint8_t dbL0C;
    int8_t groupType;
    uint8_t groupListType;
    uint8_t singleW;
};

struct Params {
    ProblemShape problemShape;
    BlockMmadAddressParams blockMmadAddressParams;
    BlockEpilogueParams epilogueParams;
    GM_ADDR groupListGmAddr;
    GMMTiling gmmParams;
};
```

`gmmParams`是运行时问题规模的权威来源；`problemShape`应与其
`m/n/k`保持一致。当前BlockMmad使用`scaleKAL1`作为共享
`scaleKL1`，因此`scaleKBL1`必须与`scaleKAL1`相等。

## NZ/ZN双源搬运

对每个输出N tile，Kernel分别建立左右半区的Weight和WeightScale slice。
NZ/ZN路径将四个slice显式传给BlockMmad，BlockMmad在L1中拼成
`[left, right]`后执行MMAD；ND/DN兼容路径继续使用单源拼接接口。优化搬运
条件不满足时会回退到两个独立Tensor copy，逻辑结果不变。

## 调用与校验边界

```cpp
Kernel kernel;
kernel(params);
```

Blaze Kernel是返回`void`的设备侧模板，不负责ACLNN状态码，也不会返回
`161001`。必选地址、TensorList、shape、dtype、layout和属性合法性必须由
上层ACLNN/tiling在下发Kernel前校验；上层对必选空指针按接口规范返回
`161001`。
