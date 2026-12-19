# BlockMmad Symm
> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_symm.h)

## 功能说明

对称矩阵乘（cublas symm，side = 'L'）的 BlockMmad 特化：一次调用完成输出 tile
（行面板 i × N 块 nc），块内以 block 为步长遍历 A 的 M 轴完成整个规约（q 循环即
K 循环）。

三角感知取数：每个规约位置 q 仅搬运一次持有逻辑 A(i, q) tile 的物理三角块。

- 直取（逻辑方向与存储方向一致）：(curM, curK) 的 GM tile 经 nd2nz 进入 L1，
  NZ 视图直喂 L0A（copy_l1_to_l0a nz2nz）；
- 转置取（A(i, q) 在镜像三角）：物理存储的 (curK, curM) tile 搬运一次，同一份
  L1 字节经 ZN 视图喂 L0A——分形对偶 NZ(X)(r, c) ≡ ZN(X^T)(c, r)（字节级相等，
  copy_l1_to_l0a zn2nz），无第二次 GM→L1 搬运、无软件转置；
- 对角块（coordM == posQ）：读取 AIV prologue 写入 workspace 的对称对角镜像
  `D = 有效三角 T + 镜像 T^T`，保证 full-baseM MMA 看到完整对称 D；首次对角读取前
  消费一次性 Flag 8（`operator()` 的 `diagReadyFlag`/`diagPending` 参数传入，
  由 kernel 持有 `diagPending` 状态），避免在对角读取之前阻塞非对角 q 预取；
  若一次调用未访问任何对角 q，operator 末尾在 BlockMmad 内补等一次。

fill_mode 选择有效三角（"up" 上三角含对角 / "low" 下三角含对角）；镜像三角永不
被读取（fill_mode "up" 的 syrk 输出可直接作为输入）。B 走通用 matmul 的
nd2nz → ZN L0B 通路流式搬运。

fp32 累加器经 DUAL_DST_SPLIT_M fixpipe 按行分发到两个 AIV 子块，epilogue 双子块
协作完成（见 [kernel_matmul_symm.md](../kernel/kernel_matmul_symm.md)）。
fixpipe 要求 Mmad 列主序输出（构造函数 `SetMMLayoutTransform(true)`）。

## 调度策略

```cpp
using DispatchPolicy = MatmulSymm<SYRK_FILL_MODE_UP, SYMM_SIDE_LEFT>;
```

`FillMode_`（`SYRK_FILL_MODE_UP`/`SYRK_FILL_MODE_LOW`）与 `Side_`
（当前仅 `SYMM_SIDE_LEFT`）为 dispatch policy 的模板参数，由编译期确定，不经
tiling data / mmad params 传递，避免运行时 scalar 分支。

`ScheduleType = KernelMmadSymm`，由 `GemmUniversal` 的 symm 专化装配。

## Kernel 侧使用契约（host tiling 强制）

- 对称方阵 A 的块：`baseM == mL1 == kL1 == block`；`baseN` 是独立的 dense 输出 N
  块（`nL1`），`baseK <= baseM` 是 L0 K 步长（L1 按完整 baseM 存一整个 q）。
- `block * block * sizeof(float) <= L0C_SIZE / 2`：单累加器位于一个 L0C 槽。
- 一个 L1 stage 的 A + B 镜像 (`baseM^2 + baseM * baseN`) * dtype 不超过 L1 的
  1/l1Stages；L0A (`baseM * baseK`) / L0B (`baseK * baseN`) 各不超过对应半区。
- 每轴单尾块（不做核间尾块切分）。
- 对角 workspace：`coreNums * pairsPerCore * baseM^2 * dtype` 字节，按 core 独占槽位。

## 与现有组件的复用边界

按 BLAZE-22 逐函数比较现有同层组件后，Symm 使用独立 BlockMmad/调度器的原因：

- 调度器：Symm 的 work item 是 `(行面板 i, N 块 nc)` 的矩形网格（`baseM != baseN`），
  每项内部完成整条 M 轴规约；`BlockSchedulerSyrkTriangular` 枚举上三角槽位对
  `(i, j)/(j, i)`，`BlockSchedulerMatmulBasic` 枚举普通 `(m, n)` 输出网格，三者的索引
  空间、尾块与蛇形扫描均不同，不能用参数化合并。
- BlockMmad 主循环（`operator()`/`CopyL1FromGM`/`CopyL0FromL1`/`Compute`/
  `CopyOutFromL0C2UB`）：与 basic/syrk 共享 L1→L0→MMAD→L0C 的基本依赖顺序，但 Symm
  每个 q 需要三角路由（`IsDirectOrientation` 选择直取/转置视图）、对角 q 改写读
  workspace、以及带 Flag 8 门控的首次对角读取；basic 的 B 路径、syrk 的双 A 复用
  路径均不包含这些状态。该差异属于“读取数据逻辑核心算法不同”，因此保留独立特化，
  未做简单 if-else 包装；后续若抽公共主干，需把这三点以 trait/参数注入后再合并。

## 数据流

```
GM(A tri) ─(nd2nz, 每 q 一次, 直取/转置双视图)─→ L1 ─→ L0A(NZ 或 ZN→NZ) ─┐
GM(B)     ─(nd2nz, (curK, baseN) tile)────────→ L1 ─→ L0B(ZN)          Mmad ─→ L0C
workspace(D, 对角 q) ─(nd2nz)──────────────────→ L1 ─→ L0A(NZ)          │ fixpipe(splitM)
                                                                          ▼
                                    GM(C) ◄── [sub0/sub1: alpha*acc+beta*C, 各自行半区] ◄── UB
```
