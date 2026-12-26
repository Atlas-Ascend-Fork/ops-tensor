# BlockMmad Syrk
> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_syrk.h)

## 功能说明
对称秩 k 更新（syrk）的 BlockMmad 特化：`C[i, j] = A[i-rows] @ A[j-rows]^T`，仅处理上三角槽位。

利用分形对偶性实现单次搬运：**NZ(X)(m, k) 与 ZN(X^T)(k, m) 字节级相等**。每个 A 行块每 k-chunk 仅一次 `nd2nz CopyGM2L1`，同一份 L1 镜像同时喂两个 cube 输入：

- L0A ← 行块 I 的 NZ 视图（`CopyL12L0A`）
- L0B ← 行块 J 的 ZN 视图（`CopyL12L0B`）
- 对角块（i == j）一次搬运同时喂 L0A 与 L0B

镜像 tile (j, i) 不在本 Block 内计算：`CopyOutFromL0C2UB` 在 `FILL_MODE == FULL` 时把单个 L0C 累加器 fixpipe 两次——`nz2nd` 出 (i, j) 的 ND 图像、`nz2dn`（硬件转置）出 (j, i) 的 DN 图像；up/low 只发目标三角的单个图像。CV 配比由 `MIX_CV_RATIO` 编译期决定：DAV_3510（1:2）的 up/low 用 `DUAL_DST_SPLIT_M` 把单图像行对半分给两个 AIV；DAV_9201/9202（1:1）只有单 AIV，整幅消费单图像（**单次 fixpipe、无需 split-M**），full 模式的两个镜像则在单 lane UB 内前后排布（每 slot 为一块 block×block fp32 图像，epilogue 按 `AccumulatorTensorParams::slot` 选择，slot 1 指向镜像）。两种情况每个槽位对都只消耗**单条 Mmad 链**（cube 计算量减半，nB(nB+1)/2）。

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

`FillMode_` 取 `SYRK_FILL_MODE_FULL`/`UP`/`LOW`（`SyrkFillMode` 枚举），非法值由特化内 `static_assert` 拒绝，否则会混用 split-M fixpipe 与 full 镜像 epilogue，静默写错。新代码需要 up/low 时显式传 `MatmulSyrkFill<FillMode_>`，旧代码的裸 `MatmulSyrk` 保持编译兼容。

**特化自**：[block_mmad.md](./block_mmad.md) 公共模板，按 `MatmulSyrkFill` 调度策略特化。

## Params

| 字段 | 说明 |
|---|---|
| `aGmAddr` / `workspaceGmAddr` | 唯一 GM 数据源（B 经 ZN L1 视图复用 A 的搬运）；workspace |
| `oriK` | K 维长度 |
| `block` | 对称方块尺寸（`mL1 == nL1 == baseM == baseN`） |
| `kL1` / `kL0` | L1 k-chunk 与 L0 k-step |
| `l1Stages` | L1 缓冲级数（kernel 固定 2） |

`splitM` 不再是 Params 字段：由 `FILL_MODE` 在类内编译期派生（`FILL_MODE != FULL`）。

## 输出路径（CopyOutFromL0C2UB）

- `FILL_MODE == FULL`：`nz2nd` + `nz2dn` 双图像（完整对称输出）。DAV_3510 分落 sub0/sub1 的 UB；DAV_9201/9202 单 lane 内两幅图前后排布，镜像在图一之后（`AccumulatorTensorParams::slot == 1` 定位，slot 步长=block×block 图像字节），fixpipe 目的 sub_block_id 取 `MIX_CV_RATIO - 1`。
- `FILL_MODE != FULL`（up/low）且 `MIX_CV_RATIO == 2`：`DUAL_DST_SPLIT_M` 单图像，行对半分给两个 AIV。硬件要求 `m_size` 为偶数，奇数尾块在源（L0C NZ）与目的（UB ND）两侧 layout 各补一行 padding（AIC err 169 的修复），epilogue 按 ceil/floor 分行只读有效行。
- `FILL_MODE != FULL` 且 `MIX_CV_RATIO == 1`：单 lane 整幅 ND 图像，普通（非 split-M）fixpipe 且直接消费 MMAD unit flag；三角由 epilogue 的元素级 `triMask` 限定。

## Kernel 侧使用契约（host tiling 强制）

- 块几何坍缩为一个对称方块尺寸：`mL1 == nL1 == baseM == baseN == baseBlock`。
- 每轴单尾块（`mTailCnt == nTailCnt == 1`，不做核间尾块切分）。
- L0C 单累加器槽（无 ping-pong）；UB 容纳 fp32 累加器镜像与本 lane 的 staging。
  1:2 时每个 AIV lane 容纳 1 幅镜像；1:1 且 full 时单 lane 容纳 2 幅（slot 0 主图 / slot 1 镜像，每 slot 为 block×block 图像），up/low 只容纳 1 幅。
- L1 双缓冲（`SYRK_L1_STAGES = 2`），`kL1` 使一个 stage 的 A 图 + B 图各占 L1 一半。

## 数据流

`FILL_MODE == FULL` 走镜像双写路径（`nz2nd` + `nz2dn` 双图像，两个 AIV 分别写 `C[i,j]` 与 `C[j,i]`）：

```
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

`FILL_MODE != FULL`（up/low）只发 `DUAL_DST_SPLIT_M` 单图像到 UB，两个 AIV 按行对半分写**同一个三角 tile**（不做镜像双写），与下方「输出路径」小节的 fill_mode 表一致。

### L1 缓冲区布局

```
L1 stage[i] ├─ A L1[i]（行块 I 的 NZ 镜像） ├─ B L1[i]（行块 J 的 NZ 镜像，对角块复用 A L1[i]）
```

对角槽位只执行一次 `CopyGM2L1`；非对角槽位两次，GM→L1 总量 = nB²（下界，相比通用装配减半）。

## 与通用装配对比

| 特性 | BlockMmadSyrk | 通用装配（FixpipeOpti + ScaleAdd） |
|------|---------------|-----------------------------------|
| B 来源 | A 自身存储的 ZN 视图（分形对偶） | DNExt 列主序 A^T 视图 |
| GM→L1 次数 | 每行块每 k-chunk 1 次 | 每行块每 k-chunk 2 次（A、B 各一） |
| cube 计算量 | nB(nB+1)/2（单链 + nz2dn 镜像） | nB² |
| 输出 | 上三角槽位 + nz2dn 镜像；`up`/`low` 单图像 split-M | 全网格 |
