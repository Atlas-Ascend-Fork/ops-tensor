# Tile层组件概述

## API清单

| 组件名 | 描述 |
| :----------------------------------------------------------- | :------: |
| [tile_developer_guide](./tile_developer_guide.md) | Tile层编写指导（文件结构、Copy/Compute/Trait Tile编写模式） |
| [tile_mmad_confidence_head_fused](./tile_mmad_confidence_head_fused.md) | ConfidenceHeadFused native M = 1 GEMV MMAD Trait |
| [tile_mmad_mx](./tile_mmad_mx.md) | MX Mmad Trait定义，用于量化矩阵乘计算 |
| [pad_mx_k_l1](./pad_mx_kl1.md) | MX K轴Padding，用于L1数据对齐补零 |
| [copy_gm_to_l1](./copy_gm_to_l1.md) | A矩阵ND slice、SwiGLU MX左右B/ScaleB拼接，以及IterBatch的ND2NZ / Merge / MovAlign搬运 |
| [copy_ub_to_l1](./copy_ub_to_l1.md) | CopyPaddedUBToL1：FP16/BF16权重padding布局与转换后8-bit权重（ZN列padding / ZN-ZN / NZ行padding三分支）的UB→L1搬运 |
| [tile_weight_quant_mx_preprocess](./tile_weight_quant_mx_preprocess.md) | packed FP4 ND/NZ转换、bias预缩放和UB/L1布局契约 |

## 聚合头

Tile层原语按功能聚合为两个public入口头，按架构宏分发到`arch35/`或`arch92/`实现：

- **`blaze/gemm/tile/datamove.h`**：数据搬运原语，聚合
  `copy_gm_to_l1` / `copy_gm_to_ub` / `copy_mx_scale` / `copy_weight_ub_to_l1` / `copy_ub_to_l1`
- **`blaze/gemm/tile/compute.h`**：计算与变换原语，聚合
  `fill_ub` / `pad_mx_kl1` / `scale_mx_bias` / `shift_w4_to_w8`

调用方推荐直接包含聚合头；单原语转发头（如`copy_gm_to_l1.h`、`shift_w4_to_w8.h`）
保留仅为兼容既有引用，同样转发到上述聚合头。

## 核心组件关系

```text
BlockMmadMX（量化矩阵乘）
    ├── TileMmadMX（MX Mmad Trait）
    │       ├── MmadTraitMX trait 定义
    │       └── 支持 FP4/FP8 量化计算
    └── PadMxKAL1 / PadMxKBL1（K 轴 Padding）
            ├── NZ/ZN 布局补零
            └── 对齐到 C0_SIZE

BlockMmadQGmmMx（SwiGLU MX）
    ├── CopyConcatGM2L1（B/ScaleB 通用左右半区拼接）
    └── NZ/ZN 双源 Copy（tensor_api，按需补零后分别搬运左右半区）

GemmUniversal（KernelMixWithWeightPrologue）
    └── Weight Quant MX Preprocess
            ├── CopyGM2UBWeight
            ├── ShiftW4ToW8
            ├── CopyUB2L1Weight8Bit
            └── ScaleMxBias
```

## 使用流程

1. **PadMxKL1**：在GM→L1搬运后，对K轴尾部进行补零对齐
2. **TileMmadMX**：执行MX Mmad计算（使用MmadTraitMX trait）
3. **CopyGM2UBWeight**：将packed FP4从GM搬入UB
4. **ShiftW4ToW8 / ScaleMxBias**：转换FP4权重，并对可选bias预缩放
5. **CopyUB2L1Weight8Bit**：将转换后的FP8权重从UB写入共享L1

## 与Block层的关系

Tile层是Block层的底层辅助组件，提供：

- **数据对齐**：PadMxKL1确保K轴对齐到C0_SIZE
- **Mmad Trait**：TileMmadMX定义MX量化计算trait
- **拼接搬运**：CopyConcatGM2L1将SwiGLU左右B/ScaleB半区组织到同一L1 Tensor
- **Weight前处理**：Weight Quant MX Preprocess为`GemmUniversal` Weight Prologue路径提供AIV搬运和转换

详见：[Block Mmad MX](../block/block_mmad_qbmm_mx.md)、
[Block Mmad Weight Prologue MX](../block/block_mmad_weight_prologue_mx.md)和
[Kernel Matmul Mix Weight Prologue](../kernel/kernel_matmul_mix_weight_prologue.md)。
