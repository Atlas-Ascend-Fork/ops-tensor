# BlockMmad Syrk

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_syrk.h)

## 功能说明

对称秩k更新（syrk）的BlockMmad特化：`C[i, j] = A[i-rows] @ A[j-rows]^T`，仅处理上三角槽位。

利用分形对偶性实现单次搬运：**NZ(X)(m, k) 与ZN(X^T)(k, m) 字节级相等**。每个A行块每k-chunk仅一次`nd2nz CopyGM2L1`，同一份L1镜像同时喂两个cube输入：

- L0A ← 行块I的NZ视图（`CopyL12L0A`）
- L0B ← 行块J的ZN视图（`CopyL12L0B`）
- 对角块（i == j）一次搬运同时喂L0A与L0B

镜像tile (j, i) 不在本Block内计算：`CopyOutFromL0C2UB`在`FILL_MODE == FULL`时把单个L0C累加器fixpipe两次——`nz2nd`出 (i, j) 的ND图像、`nz2dn`（硬件转置）出 (j, i) 的DN图像；up/low只发目标三角的单个图像。CV配比由`MIX_CV_RATIO`编译期决定：DAV_3510（1:2）的up/low用`DUAL_DST_SPLIT_M`把单图像行对半分给两个AIV；DAV_9201/9202（1:1）只有单AIV，整幅消费单图像（**单次fixpipe、无需split-M**），full模式的两个镜像则在单lane UB内前后排布（每slot为一块block×block fp32图像，epilogue按`AccumulatorTensorParams::slot`选择，slot 1指向镜像）。两种情况每个槽位对都只消耗**单条Mmad链**（cube计算量减半，nB(nB+1)/2）。

## 调度策略

```cpp
template <uint8_t FillMode_ = SYRK_FILL_MODE_FULL>
struct MatmulSyrkFill {
    using ScheduleType = KernelMmadSyrk;
    static constexpr uint8_t FILL_MODE = FillMode_;
};

// 向后兼容别名：旧代码以裸类型名 `MatmulSyrk` 使用（等价于默认 full 实例）
using MatmulSyrk = MatmulSyrkFill<SYRK_FILL_MODE_FULL>;
```

`FillMode_`取`SYRK_FILL_MODE_FULL`/`UP`/`LOW`（`SyrkFillMode`枚举），非法值由特化内`static_assert`拒绝，否则会混用split-M fixpipe与full镜像epilogue，静默写错。新代码需要up/low时显式传`MatmulSyrkFill<FillMode_>`，旧代码的裸`MatmulSyrk`保持编译兼容。

**特化自**：[block_mmad.md](./block_mmad.md)公共模板，按`MatmulSyrkFill`调度策略特化。

## Params

| 字段 | 说明 |
|---|---|
| `aGmAddr` / `workspaceGmAddr` | 唯一GM数据源（B经ZN L1视图复用A的搬运）；workspace |
| `oriK` | K维长度 |
| `block` | 对称方块尺寸（`mL1 == nL1 == baseM == baseN`） |
| `kL1` / `kL0` | L1 k-chunk与L0 k-step |
| `l1Stages` | L1缓冲级数（kernel固定2） |

`splitM`不再是Params字段：由`FILL_MODE`在类内编译期派生（`FILL_MODE != FULL`）。

## 输出路径（CopyOutFromL0C2UB）

- `FILL_MODE == FULL`：`nz2nd` + `nz2dn`双图像（完整对称输出）。DAV_3510分落sub0/sub1的UB；DAV_9201/9202单lane内两幅图前后排布，镜像在图一之后（`AccumulatorTensorParams::slot == 1`定位，slot步长 = block×block图像字节），fixpipe目的sub_block_id取`MIX_CV_RATIO - 1`。
- `FILL_MODE != FULL`（up/low）且`MIX_CV_RATIO == 2`：`DUAL_DST_SPLIT_M`单图像，行对半分给两个AIV。硬件要求`m_size`为偶数，奇数尾块在源（L0C NZ）与目的（UB ND）两侧layout各补一行padding（AIC err 169的修复），epilogue按ceil/floor分行只读有效行。
- `FILL_MODE != FULL`且`MIX_CV_RATIO == 1`：单lane整幅ND图像，普通（非split-M）fixpipe且直接消费MMAD unit flag；三角由epilogue的元素级`triMask`限定。

## Kernel侧使用契约（host tiling强制）

- 块几何坍缩为一个对称方块尺寸：`mL1 == nL1 == baseM == baseN == baseBlock`。
- 每轴单尾块（`mTailCnt == nTailCnt == 1`，不做核间尾块切分）。
- L0C单累加器槽（无ping-pong）；UB容纳fp32累加器镜像与本lane的staging。
  1:2时每个AIV lane容纳1幅镜像；1:1且full时单lane容纳2幅（slot 0主图 / slot 1镜像，每slot为block×block图像），up/low只容纳1幅。
- L1双缓冲（`SYRK_L1_STAGES = 2`），`kL1`使一个stage的A图 + B图各占L1一半。

## 数据流

`FILL_MODE == FULL`走镜像双写路径（`nz2nd` + `nz2dn`双图像，两个AIV分别写`C[i,j]`与`C[j,i]`）：

```text
                     AIC
GM(A) ──(nd2nz, 每行块每k-chunk一次)──→ L1 镜像 ──NZ视图──→ L0A ──┐
                                          │                      Mmad ──→ L0C
                                          └──ZN视图──→ L0B ──────┘
                                                          │ fixpipe ×2
                        ┌─────────────────────────────────┴──────────────────┐
                  nz2nd → UB(sub0) (i,j) ND                    nz2dn → UB(sub1) (j,i) DN
                        │ AIC/AIV 握手                                        │
                  [epilogue] 写 C[i,j]                        [epilogue] 写 C[j,i]
```

`FILL_MODE != FULL`（up/low）只发`DUAL_DST_SPLIT_M`单图像到UB，两个AIV按行对半分写**同一个三角tile**（不做镜像双写），与下方「输出路径」小节的fill_mode表一致。

### L1缓冲区布局

```text
L1 stage[i] ├─ A L1[i]（行块 I 的 NZ 镜像） ├─ B L1[i]（行块 J 的 NZ 镜像，对角块复用 A L1[i]）
```

对角槽位只执行一次`CopyGM2L1`；非对角槽位两次，GM→L1总量 = nB²（下界，相比通用装配减半）。

## 与通用装配对比

| 特性 | BlockMmadSyrk | 通用装配（FixpipeOpti + ScaleAdd） |
|------|---------------|-----------------------------------|
| B来源 | A自身存储的ZN视图（分形对偶） | DNExt列主序A^T视图 |
| GM→L1次数 | 每行块每k-chunk 1次 | 每行块每k-chunk 2次（A、B各一） |
| cube计算量 | nB(nB+1)/2（单链 + nz2dn镜像） | nB² |
| 输出 | 上三角槽位 + nz2dn镜像；`up`/`low`单图像split-M | 全网格 |
