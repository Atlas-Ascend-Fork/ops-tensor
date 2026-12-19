# Kernel Matmul Symm
> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_symm.h)

## 功能说明

对称矩阵乘 kernel（inplace 输入对称模式）：`C = alpha * (A_sym @ B) + beta * C`
（cublas symm，side = 'L'，uplo 与 side 由 `MatmulSymm<FillMode_, Side_>` dispatch policy 模板参数在编译期给出）。基于 Tensor API 实现。

调度器 `BlockSchedulerMatmulSymm` 枚举输出 tile（行面板 i × N 块 nc），AIC 运行
[BlockMmadSymm](../block/block_mmad_matmul_symm.md)：块内 q 循环对 A 的 M 轴做
全量规约，三角感知取数（镜像三角永不被读，转置操作数经 NZ/ZN 分形对偶零开销获得）。
fp32 累加器经 DUAL_DST_SPLIT_M fixpipe 按行分发，两个 AIV 子块协作跑
scale-add epilogue 各自行半区。

FP32 输入以 HF32（TF32 尾数）cube 模式运行（`Blaze::Gemm::SetHF32`）。

## AIV 对角 prologue 与 workspace

AIC 的对角 q 不能直接读原始 A 的三角块（镜像三角是脏数据），因此 kernel 在起始由
本 mix core 的两条 AIV 线构建对角对称镜像：

1. 按连续分块语义确定本 core 负责的 `(batch, mBlock)` pair 区间和独占 workspace
   槽位区间（`coreSlotBase = coreBlockIdx * pairsPerCore`）；
2. 对每个非空 pair，读取有效 `realM×realM` 到 UB，按 `MatmulSymm<FillMode_, Side_>` 的编译期 `fillMode` 用向量
   `T`/`T^T` + `Compare/Select` 构造对称对角块 `D`，只写回本 lane 行带的有效列；
3. 两条 AIV 各发一次 `NotifyCube(PIPE_MTE3, DIAG_READY_FLAG)`；AIC 将等待推迟到
   BlockMmad 首次对角读取之前，先执行不依赖 workspace 的非对角 q 预取/计算；
   无任务/空区间的 core 在 AIV prologue 前直接返回，不发送也不等待 Flag 8，保证
   每个有效 core 恰好消费一轮 Flag 8。

## Host tiling 契约

见 [BlockMmadSymm](../block/block_mmad_matmul_symm.md)：`baseM == block` 为对称方阵 A
的块边长，`baseN` 为独立 dense N 块，`baseK <= baseM` 为 L0 K 步长；
`block^2 * 4B <= L0C_SIZE / 2`、单个 L1 stage 的 A+B 镜像不超过 L1 的
1/l1Stages、每轴单尾块；workspace 大小按 `coreNums * pairsPerCore * baseM^2 * dtype`
由 host tiling 下发。

## 数据流

```
GM(A tri) ──→ AIV prologue (UB: T, T^T, vsel) ──→ workspace(D)   [一次 Flag 8]
                                                        │ 首次对角读取前等待
GM(A tri) ─→ [BlockMmadSymm: 非对角 q NZ/ZN 双视图] ─→ L0A ─┐
GM(B)     ─→ [BlockMmadSymm: B nd2nz→ZN] ───────────→ L0B ─┼─→ Mmad ─→ L0C
workspace(D) → [BlockMmadSymm: 对角 q] ─────────────→ L0A ─┘             │ fixpipe(splitM)
                                                                          ▼
GM(C) ◄── [sub0/sub1 epilogue: alpha*acc + beta*C, 各自行半区] ◄────────── UB
```
