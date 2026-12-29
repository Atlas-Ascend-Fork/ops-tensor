# Tile Weight Quant MX Preprocess

> 相关头文件：
> [数据搬运聚合头datamove.h](../../../../include/blaze/gemm/tile/datamove.h)（含GM→UB、UB→L1） ·
> [计算原语聚合头compute.h](../../../../include/blaze/gemm/tile/compute.h)（含FP4→FP8、Bias缩放）

## 功能说明

这些Tile仅描述arch35的packed FP4权重前处理，不负责Kernel的AIV/AIC跨核同步或L1
buffer生命周期。Kernel负责同步和存储管理，Tile负责Tensor layout、FP4→FP8转换和数据搬运。

## 特殊约束

### 架构和数据类型

- 仅支持`__NPU_ARCH__ == 3510`（arch35）。
- 输入权重为`fp4x2_e2m1_t`，转换输出为`fp8_e4m3fn_t`。
- bias支持Kernel配置的输出类型（通常为`half`或`bfloat16_t`）。

### Layout

| Tile | 输入layout | 输出layout | 说明 |
| :--- | :--- | :--- | :--- |
| `CopyGM2UBWeight` | `zn_layout_ptn` / `dn_ext_layout_ptn` | 带显式stride的`zn_layout_ptn` / packed `dn_ext_layout_ptn` | 根据Weight NZ/ND layout选择搬运路径 |
| `ShiftW4ToW8` | `zn_layout_ptn` / `dn_ext_layout_ptn` | `Weight8BitZnToZnUbLayoutPtn` / `Weight8BitDnToZnUbLayoutPtn` | 根据输入format选择VF路径 |
| `CopyUB2L1Weight8Bit` | `Weight8BitZnToZnUbLayoutPtn` / `Weight8BitDnToZnUbLayoutPtn` | L1 ZN | ZN直接压实，DN→ZN剥离gap |

## 使用方式

### `CopyGM2UBWeight`

```cpp
auto copy = asc::te::make_copy(Blaze::Gemm::Tile::CopyGM2UBWeight{});
asc::te::copy(copy, weightUbTensor, weightGmSlice);
```

仅接受`zn_layout_ptn`或`dn_ext_layout_ptn`的源Tensor。packed FP4的K方向按两个4-bit
元素一个字节处理，GM/UB步长（stride）由Tensor layout提供。

### `ShiftW4ToW8`

```cpp
Blaze::Gemm::Tile::ShiftW4ToW8<fp8_e4m3fn_t, fp4x2_e2m1_t>(weight4Ub, weight8Ub);
```

以类构造函数形式发起转换。源为Weight NZ对应的`zn_layout_ptn`时执行ZN interleave转换并生成
`Weight8BitZnToZnUbLayoutPtn`；源为`dn_ext_layout_ptn`时按N行读取并执行DN→ZN-like的
`DATA_BLOCK_COPY`输出，生成`Weight8BitDnToZnUbLayoutPtn`。两条路径都由输入format对应的
layout在编译期选择。

MX GMM融合路径将bias预缩放合并到同一条VF命令，`processBias`在编译期分派，
steady-state K迭代中不含bias分支或额外VF入口：

```cpp
Blaze::Gemm::Tile::ShiftW4ToW8<fp8_e4m3fn_t, fp4x2_e2m1_t>(
    weight4Ub, weight8Ub, biasInUb, biasOutUb, /*processBias=*/true);
```

### `CopyUB2L1Weight8Bit`

```cpp
auto copy = asc::te::make_copy(Blaze::Gemm::Tile::CopyUB2L1Weight8Bit{});
asc::te::copy(copy, weightL1Tensor, weight8UbTensor);
```

`Weight8BitUBLayout`的原有两参数调用现在返回`Weight8BitZnToZnUbLayoutPtn`，并委托到
`Weight8BitZnToZnUBLayout`；后者供kernel传入运行时的interleave stride。新增的
`Weight8BitDnToZnUBLayout`返回
`Weight8BitDnToZnUbLayoutPtn`，对应DN→ZN的额外gap搬运。原始GM权重是ND还是NZ
由W4→W8阶段选择对应的物理UB layout。

### `ScaleMxBias`

```cpp
Blaze::Gemm::Tile::ScaleMxBias<BiasType>(biasInUbTensor, biasOutUbTensor);
```

以类构造函数形式发起计算。该Tile将bias乘以MX MMAD所需的`1/64`。它以256B为一轮并使用整向量mask，**输入和输出
UB backing storage均至少需要`CeilAlign(N, 256 / sizeof(BiasType))`个元素**；Tensor的有效列数可为
`Align16(N)`。

## 布局契约

- 算子ND格式的B是转置权重；Blaze使用`dn_ext_layout_ptn`，Tensor坐标顺序为`(K, N)`，
  GM物理数据按`(N, K)`行主序存放。
- DN→ZN转换后的临时UB layout使用`Weight8BitDnToZnUbLayoutPtn`，逻辑shape仍为K×N，
  每个K32 slab的物理N span为`(Align16(N) + 1) * 32B`。额外的`+1`表示一个32B data
  block，用于打散相邻K32 slab的UB bank映射，并不是对GM逻辑N轴增加有效元素。
- UB→L1时，`CopyUB2L1Weight8Bit`根据layout stride计算并剥离该UB-only gap，L1保持标准ZN。
- Weight NZ转换后的UB使用标准`zn_layout_ptn`配合显式shape/stride，取`n0=8`、
  `n1=Align16(N)/8`，因此footprint按`Align16(N)`计算。

## 数据流

```text
GM packed FP4
    │ CopyGM2UBWeight
    ▼
UB packed FP4 ── ShiftW4ToW8 ──► UB FP8（ZN 或 DN→ZN pitched layout）
                                      │ CopyUB2L1Weight8Bit
                                      ▼
                                  L1 ZN weight

UB bias ── ScaleMxBias ──► UB bias(1/64) ── Tensor API copy_ub_to_l1 ──► L1 bias
```

调用方应包含聚合头`blaze/gemm/tile/datamove.h`（数据搬运原语）和
`blaze/gemm/tile/compute.h`（计算原语），不应直接包含`tile/arch35`实现文件。

## 使用场景

由[Kernel Matmul Mix Weight Prologue](../kernel/kernel_matmul_mix_weight_prologue.md)的AIV
前处理路径调用；不应脱离该Kernel的buffer所有权和ready/free标志协议单独组合。
