# BlockMmad Symm

> [代码位置](../../../../include/blaze/gemm/block/block_mmad_matmul_symm.h)

## 功能说明

对称矩阵乘（cublas symm，side = 'L'）的BlockMmad特化：一次调用完成输出tile
（行面板i × N块nc），块内以block为步长遍历A的M轴完成整个规约（q循环即
K循环）。

三角感知取数：每个规约位置q仅搬运一次持有逻辑A(i, q) tile的物理三角块。

- 直取（逻辑方向与存储方向一致）：(curM, curK) 的GM tile经nd2nz进入L1，
  NZ视图直喂L0A（copy_l1_to_l0a nz2nz）；
- 转置取（A(i, q) 在镜像三角）：物理存储的 (curK, curM) tile搬运一次，同一份
  L1字节经ZN视图喂L0A——分形对偶NZ(X)(r, c) ≡ ZN(X^T)(c, r)（字节级相等，
  copy_l1_to_l0a zn2nz），无第二次GM→L1搬运、无软件转置；
- 对角块（coordM == posQ）：读取AIV prologue写入workspace的对称对角镜像
  `D = 有效三角 T + 镜像 T^T`，保证full-baseM MMA看到完整对称D；首次对角读取前
  消费一次性Flag 8（`operator()`的`diagReadyFlag`/`diagPending`参数传入，
  由kernel持有`diagPending`状态），避免在对角读取之前阻塞非对角q预取；
  若一次调用未访问任何对角q，operator末尾在BlockMmad内补等一次。

fill_mode选择有效三角（"up" 上三角含对角 / "low" 下三角含对角）；镜像三角永不
被读取（fill_mode "up" 的syrk输出可直接作为输入）。B走通用matmul的
nd2nz → ZN L0B通路流式搬运。

fp32累加器经DUAL_DST_SPLIT_M fixpipe按行分发到两个AIV子块，epilogue双子块
协作完成（见[kernel_matmul_symm.md](../kernel/kernel_matmul_symm.md)）。
fixpipe要求Mmad列主序输出（构造函数`SetMMLayoutTransform(true)`）。

## 调度策略

```cpp
using DispatchPolicy = MatmulSymm<SYRK_FILL_MODE_UP, SYMM_SIDE_LEFT>;
```

`FillMode_`（`SYRK_FILL_MODE_UP`/`SYRK_FILL_MODE_LOW`）与`Side_`
（当前仅`SYMM_SIDE_LEFT`）为dispatch policy的模板参数，由编译期确定，不经
tiling data / mmad params传递，避免运行时scalar分支。

`ScheduleType = KernelMmadSymm`，由`GemmUniversal`的symm专化装配。

## Kernel侧使用契约（host tiling强制）

- 对称方阵A的块：`baseM == mL1 == kL1 == block`；`baseN`是独立的dense输出N
  块（`nL1`），`baseK <= baseM`是L0 K步长（L1按完整baseM存一整个q）。
- `block * block * sizeof(float) <= L0C_SIZE / 2`：单累加器位于一个L0C槽。
- 一个L1 stage的A + B镜像 (`baseM^2 + baseM * baseN`) * dtype不超过L1的
  1/l1Stages；L0A (`baseM * baseK`) / L0B (`baseK * baseN`) 各不超过对应半区。
- 每轴单尾块（不做核间尾块切分）。
- 对角workspace：`coreNums * pairsPerCore * baseM^2 * dtype`字节，按core独占槽位。

## 与现有组件的复用边界

按BLAZE-22逐函数比较现有同层组件后，Symm使用独立BlockMmad/调度器的原因：

- 调度器：Symm的work item是`(行面板 i, N 块 nc)`的矩形网格（`baseM != baseN`），
  每项内部完成整条M轴规约；`BlockSchedulerSyrkTriangular`枚举上三角槽位对
  `(i, j)/(j, i)`，`BlockSchedulerMatmulBasic`枚举普通`(m, n)`输出网格，三者的索引
  空间、尾块与蛇形扫描均不同，不能用参数化合并。
- BlockMmad主循环（`operator()`/`CopyL1FromGM`/`CopyL0FromL1`/`Compute`/
  `CopyOutFromL0C2UB`）：与basic/syrk共享L1→L0→MMAD→L0C的基本依赖顺序，但Symm
  每个q需要三角路由（`IsDirectOrientation`选择直取/转置视图）、对角q改写读
  workspace、以及带Flag 8门控的首次对角读取；basic的B路径、syrk的双A复用
  路径均不包含这些状态。该差异属于“读取数据逻辑核心算法不同”，因此保留独立特化，
  未做简单if-else包装；后续若抽公共主干，需把这三点以trait/参数注入后再合并。

## 数据流

```text
GM(A tri) ─(nd2nz, 每 q 一次, 直取/转置双视图)─→ L1 ─→ L0A(NZ 或 ZN→NZ) ─┐
GM(B)     ─(nd2nz, (curK, baseN) tile)────────→ L1 ─→ L0B(ZN)          Mmad ─→ L0C
workspace(D, 对角 q) ─(nd2nz)──────────────────→ L1 ─→ L0A(NZ)          │ fixpipe(splitM)
                                                                          ▼
                                    GM(C) ◄── [sub0/sub1: alpha*acc+beta*C, 各自行半区] ◄── UB
```
