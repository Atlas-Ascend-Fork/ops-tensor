# Kernel Matmul Symm

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_symm.h)

## 功能说明

对称矩阵乘kernel（inplace输入对称模式）：`C = alpha * (A_sym @ B) + beta * C`
（cublas symm，side = 'L'，uplo与side由`MatmulSymm<FillMode_, Side_>` dispatch policy模板参数在编译期给出）。基于Tensor API实现。

调度器`BlockSchedulerMatmulSymm`枚举输出tile（行面板i × N块nc），AIC运行
[BlockMmadSymm](../block/block_mmad_matmul_symm.md)：块内q循环对A的M轴做
全量规约，三角感知取数（镜像三角永不被读，转置操作数经NZ/ZN分形对偶零开销获得）。
fp32累加器经DUAL_DST_SPLIT_M fixpipe按行分发，两个AIV子块协作跑
scale-add epilogue各自行半区。

FP32输入以HF32（TF32尾数）cube模式运行（`Blaze::Gemm::SetHF32`）。

## AIV对角prologue与workspace

AIC的对角q不能直接读原始A的三角块（镜像三角是脏数据），因此kernel在起始由
本mix core的两条AIV线构建对角对称镜像：

1. 按连续分块语义确定本core负责的`(batch, mBlock)` pair区间和独占workspace
   槽位区间（`coreSlotBase = coreBlockIdx * pairsPerCore`）；
2. 对每个非空pair，读取有效`realM×realM`到UB，按`MatmulSymm<FillMode_, Side_>`的编译期`fillMode`用向量
   `T`/`T^T` + `Compare/Select`构造对称对角块`D`，只写回本lane行带的有效列；
3. 两条AIV各发一次`NotifyCube(PIPE_MTE3, DIAG_READY_FLAG)`；AIC将等待推迟到
   BlockMmad首次对角读取之前，先执行不依赖workspace的非对角q预取/计算；
   无任务/空区间的core在AIV prologue前直接返回，不发送也不等待Flag 8，保证
   每个有效core恰好消费一轮Flag 8。

## Host tiling契约

见[BlockMmadSymm](../block/block_mmad_matmul_symm.md)：`baseM == block`为对称方阵A
的块边长，`baseN`为独立dense N块，`baseK <= baseM`为L0 K步长；
`block^2 * 4B <= L0C_SIZE / 2`、单个L1 stage的A+B镜像不超过L1的
1/l1Stages、每轴单尾块；workspace大小按`coreNums * pairsPerCore * baseM^2 * dtype`
由host tiling下发。

## 数据流

```text
GM(A tri) ──→ AIV prologue (UB: T, T^T, vsel) ──→ workspace(D)   [一次 Flag 8]
                                                        │ 首次对角读取前等待
GM(A tri) ─→ [BlockMmadSymm: 非对角 q NZ/ZN 双视图] ─→ L0A ─┐
GM(B)     ─→ [BlockMmadSymm: B nd2nz→ZN] ───────────→ L0B ─┼─→ Mmad ─→ L0C
workspace(D) → [BlockMmadSymm: 对角 q] ─────────────→ L0A ─┘             │ fixpipe(splitM)
                                                                          ▼
GM(C) ◄── [sub0/sub1 epilogue: alpha*acc + beta*C, 各自行半区] ◄────────── UB
```
