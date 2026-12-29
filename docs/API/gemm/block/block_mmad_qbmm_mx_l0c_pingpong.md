# Block Mmad QBMM MX L0C PingPong

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_qbmm_mx_l0c_pingpong.h)

## 功能说明

`block_mmad_qbmm_mx_l0c_pingpong`是QBMM MX量化场景的BlockMmad性能模板，基于Tensor API实现AIC侧矩阵乘计算。

该模板复用普通MX BlockMmad的MxFP4/MxFP8量化输入、ScaleA/ScaleB反量化、K轴Padding、L1/L0缓冲能力。未传入显式子块计划时，沿用原L0C ping-pong逻辑：

- 当当前L0C输出块可放入半个L0C时，直接开启L0C ping-pong。
- 当当前L0C输出块无法放入半个L0C时，在KL1尾轮按N方向拆分输出子块，以满足L0C ping-pong使用条件。

传入非零`mL0/nL0`时，由Host决定不切分、切M或切N，所有K-L1段执行相同计划。

## 使用限制

- 支持`__NPU_ARCH__ == 3510`、`9201`、`9202`，其中K外层执行路径仅在`9202`生效。
- 仅支持AIC计算，不支持AIV计算。
- 仅支持`MatmulWithScaleMxL0CPingpong`调度策略。
- 输入量化类型支持MxFP4/MxFP8（Scale类型`fp8_e8m0_t`）和HiF4（Scale类型`hif4_scale`，仅在`__NPU_ARCH__ == 9201/9202`下识别）。
- 输出通过Fixpipe搬出到输出Tensor，支持GM或UB，不支持workspace。
- 子块拆分由模板内部执行，调用侧传入的`singleShape`需要与GM Tensor Slice保持一致。
- SplitK场景下，仅最后一个SplitK分片写回输出。

### ScaleB独立布局

`LayoutB`参数保留原有矩阵布局写法，也接受`tuple<WeightLayout, ScaleLayout>`。
前者沿用由B转置决定的ND scale布局；后者分别指定B与ScaleB布局。
ScaleNZ使用`nn_layout_ptn`，不随B转置改变。模板形参和调用接口不变。

E8M0 ScaleNZ的逻辑shape为`[batch_B..., ceil(K/64), N, 2]`，storage shape为
`[batch_B..., ceil(N/16), ceil(K/64), 16, 2]`。应在format cast前交换真实轴和数据；
不能以reshape代替换轴，也不能在打包后转置ScaleNZ。

此布局约定独立于矩阵类型；QBMM的接口集成仍遵守WeightNZ的既有类型和转置限制。
shape校验不能恢复历史转置操作，`N == ceil(K/64)`时也无法区分同形状的错误轴含义。

## 外部接口

### L1Params

```cpp
struct L1Params {
    uint64_t kL1;
    uint64_t scaleKL1;
    uint64_t l1BufNum;
};
```

`l1BufNum`支持2、3或4缓冲；其中3缓冲用于在L1容量不足以放下4缓冲时保留三缓冲流水。

### Params

```cpp
struct Params {
    GM_ADDR aGmAddr{nullptr};
    GM_ADDR bGmAddr{nullptr};
    GM_ADDR cGmAddr{nullptr};
    GM_ADDR biasGmAddr{nullptr};
    GM_ADDR scaleAGmAddr{nullptr};
    GM_ADDR scaleBGmAddr{nullptr};
    // Optional compute M/N; zero keeps the legacy path.
    uint32_t mL0{0};
    uint32_t nL0{0};
    ProblemShape problemShape{};
    BlockShape l1TileShape{};
    L1Params l1Params{};
    bool isBias{false};
    bool dbL0C{false};
    uint64_t splitKNum{1};
    uint64_t kL0{0}; // A zero kL0 selects the legacy GemmUniversal entry.
};
```

### Init

```cpp
__aicore__ inline void Init(
    const ProblemShape& problemShape,
    const BlockShape& l0TileShape,
    const L1Params& l1Params,
    bool isBias,
    bool dbL0C,
    uint64_t splitKNum = 1);
```

用于初始化问题规模、L0 tile shape、L1切分参数、Bias状态、L0C ping-pong开关和SplitK数量。

### operator()

```cpp
template <
    typename TensorA_, typename TensorB_, typename TensorScaleA_, typename TensorScaleB_, typename TensorBias_,
    typename TensorC_>
__aicore__ inline void operator()(
    TensorA_ const& gmA,
    TensorB_ const& gmB,
    TensorScaleA_ const& gmScaleA,
    TensorScaleB_ const& gmScaleB,
    TensorBias_ const& gmBias,
    TensorC_ const& gmC,
    BlockShape const& singleShape,
    uint64_t splitKIdx = 0);
```

执行当前Block的MX量化矩阵乘计算。

### 通过Params一次完成初始化

```cpp
__aicore__ inline void Init(const Params& params);
```

调用方在`Params`中填写问题规模、块形状、L1缓冲和开关。NN在选中PingPong模板的Kernel入口填好这些字段，Tensor直接把`mmadParams`传入Block。`mL0/nL0`的单位为元素，两者非零时执行Host显式计划，任一为零时沿用旧策略。

```cpp
BlockMmad::Params params{};
params.problemShape = problemShape;
params.l1TileShape = {baseM, baseN, kL1, 0};
params.kL0 = kL0;
params.l1Params = l1Params;
params.isBias = isBias;
params.dbL0C = dbL0C;
params.mL0 = mL0;
params.nL0 = nL0;
params.splitKNum = splitKNum;
blockMmad.Init(params);
```

`l1TileShape`的M/N/K是GM到L1的搬运块尺寸，K取`kL1`。`mL0/nL0/kL0`是MMAD的计算子块尺寸，`kL0`取Host tiling的`baseK`。
`qbmmParams.baseM/baseN`保留原搬运和调度块大小。`L1Params::kL1`为旧接口保留，单参数`Init`从`l1TileShape`读取搬运K。

调用方应检查M/N子块能够整分基本块，`kL0`能够整分`kL1`，每个C子块不超过半L0C，
A/B子块可放入各自半L0，并满足布局对齐。支持不切分、切N两份、切M两份；
NN在DAV_3510的原生MXFP8/MXFP4路径按上述容量及对齐约束选择子块。QBMM的带batch和无batch入口均传递mL0/nL0。带bias时L1容量计算包含bias缓冲。InplaceAdd的输入类型以该算子的接口规格为准。

所有K-L1段按同一计划执行。切片使用独立紧凑L0C布局和固定地址，仅最后K子块搬出。
当`kL1 <= 2 * kL0`时，切N的后片复用A/ScaleA，切M的后片复用B/ScaleB；
否则正常重新搬入。该传参调整不改变GM→L1分块、L1分区或Fixpipe输出路径。

### 旧调用与兼容范围

原多参数`Init(problemShape, blockShape, l1Params, isBias, dbL0C, splitKNum)`保留。内部仍从旧`blockShape`取得基本块M/N和计算K，搬运K取`l1Params.kL1`。
旧`GemmUniversal`调用中的`mmadParams.kL0`默认为零，因此继续使用原多参数`Init`。省略`mL0/nL0`时沿用原有尾段切分规则。

新增字段带默认值，普通六地址聚合初始化仍可编译；但`Params`大小发生变化，
包含它的外层`GemmUniversal::Params`布局也随之变化，不保证新旧布局或二进制混用兼容。
依赖固定大小、序列化、结构化绑定的调用方需要适配。
`Init`新增同名重载后，`auto p = &BlockMmad::Init`需要显式指定原函数指针类型。
使用新头文件的调用方应重新编译；外部调用者的完整兼容性回归尚未完成。
