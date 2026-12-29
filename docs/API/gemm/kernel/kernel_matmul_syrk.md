# Kernel Matmul Syrk

> [代码位置](../../../../include/blaze/gemm/kernel/kernel_matmul_syrk.h)

## 功能说明

对称秩k更新kernel：`C = alpha * (A @ A^T) + beta * C`，配[BlockMmadSyrk](../block/block_mmad_matmul_syrk.md)与`BlockEpilogueFmmWithScaleAdd`使用。

遍历**紧凑上三角槽位空间**（`BlockSchedulerSyrkTriangular`，stride轮询，每核slots/核数 ±1；下三角槽位不占索引）。每个被处理槽位：

1. 驱动一次`BlockMmadSyrk`调用：nd2nz GM→L1搬运产出L1双视图（对角块一次搬运同时喂L0A/L0B，非对角块两次），单条Mmad链产出 (i, j) 累加器。
2. 输出路径按`fill_mode`与CV配比分派（`BlockMmadSyrk::CopyOutFromL0C2UB`）：
   - `full`（DAV_3510，1:2）：fixpipe双发，`nz2nd` → AIV sub0的 (i, j) ND图像、`nz2dn`（硬件转置）→ sub1的 (j, i) DN图像；两路写回均无GM回读、无软件转置；对角块 (i, i) 只由sub0单次写出（镜像即自身）。
   - `full`（DAV_9201/9202，1:1）：同样双发，但两幅图像都落单AIV lane的UB（镜像由`AccumulatorTensorParams::slot == 1`定位，slot步长为block×block图像字节，staging紧随两幅图像之后），该lane按每镜像一次ready/free握手串行消费两幅。
   - `up`/`low`（DAV_3510）：`DUAL_DST_SPLIT_M`单图像，两个AIV按行对半分写同一个三角tile。
   - `up`/`low`（DAV_9201/9202）：单lane整幅ND图像，**单次fixpipe、无split-M**，epilogue直接按元素级`triMask`写目标三角。
3. scale-add epilogue：`full`时两个AIV各写一个镜像tile（sub0写C[i, j]、sub1写C[j, i]）；`up`/`low`时sub0、sub1分行写同一三角tile。

## fill_mode（DispatchPolicy模板参数，编译期）

| fill_mode | 行为 |
|---|---|
| `full` | 双图像（nz2nd + nz2dn），完整对称矩阵输出；对角块仅由sub0单次写出 |
| `up` | 仅 (i, j) ND图像，`DUAL_DST_SPLIT_M` fixpipe把行对半分给两个AIV；对角块按元素粒度三角掩码（`triMask=1`：行 <= 列保留计算值，其余恢复原C） |
| `low` | kernel层交换A/B tile先算出 (j, i) 转置tile，再走与up相同的split-M输出；对角块`triMask=2`（行 >= 列保留） |

`SPLIT_M`由`FILL_MODE`与`MIX_CV_RATIO`编译期派生（不经Params传递）：DAV_3510的`up`/`low`走split-M双AIV输出；DAV_9201/9202为单AIV整幅输出，`SPLIT_M == false`。

## 三角掩码（triMask）

- `0`：整tile写出（非对角块，整块都在目标三角内）。
- `1`/`2`：对角块逐元素比较全局行号与列号（`rowBase`校准sub半幅的行偏移，`vcmps_ge`/`vcmps_le`生成掩码，`vsel`选择），掩码外元素写回staged原C，保证bit-exact。
- `beta == 0`且`triMask != 0`时仍强制加载x3 staging（掩码恢复需要原值），计算主体用`skipX3`的VF实例（不读、不乘C，NaN/Inf不传播）。

## staging同步

x3 staging与输出复用同一UB区。每块写前等两个方向（`MTE3→MTE2`供x3 load、`MTE3→V`供向量输出），store后两个方向各set一次；每块每方向严格set/wait配对。对角块（load）与`beta == 0`非对角块（skip）混合轮转时不产生跨类型窗口。

## Host tiling契约

见[BlockMmadSyrk](../block/block_mmad_matmul_syrk.md)：`mL1 == nL1 == baseM == baseN == baseBlock`（对称方块）、每轴单尾块、16对齐、L1双缓冲。`baseBlock² × sizeof(float)`的L0C预算：DAV_3510的`full`取L0C/2，`up`/`low`取全量L0C；DAV_9201/9202两种模式都取全量L0C，`full`另受单lane双镜像UB可行性约束（fp16/bf16上限192、fp32上限176），`up`/`low`单镜像上限256。

## 数据流

`fill_mode == full`的镜像双写路径（`nz2nd` + `nz2dn`双图像）：

```text
GM(A) ─→ [BlockMmadSyrk: nd2nz(对角1次/非对角2次) → L1镜像 → L0A/L0B → Mmad 单链] ─→ L0C
                                                                                    │ fixpipe ×2
                                          ┌─────────────────────────────────────────┴──────────────┐
                                    nz2nd → UB(sub0) (i,j) ND                        nz2dn → UB(sub1) (j,i) DN
                                          │ AIC/AIV 握手                                          │
                                    [epilogue] 写 C[i,j]                              [epilogue] 写 C[j,i]
```

`fill_mode == up`/`low`：`low`先在kernel层交换A/B tile得到 (j, i) 转置结果。DAV_3510用`DUAL_DST_SPLIT_M`单图像到UB、两个AIV按行对半分写同一个三角tile；DAV_9201/9202单AIV整幅写出（单次fixpipe、无split-M），对角块由`triMask`逐元素限定。
