# Tile Mmad ConfidenceHeadFused

> [代码位置](../../../../include/blaze/gemm/tile/tile_trait.h)

## 功能说明

`MmadTraitGemv`为`asc::te::make_mmad`提供M = 1的原生GEMV配置，关闭M补齐，保留向量乘矩阵的计算方式。

## 特殊约束

- MMAD的逻辑M为1，N/K为当前有效长度。
- 普通累加与首次带BiasTable的累加共用该Trait。
- 特征搬运、两段K累加和Fixpipe布局由[Cube Block](../block/block_mmad_confidence_head_fused.md)管理；本层不处理温度和激活。

## 使用示例

```cpp
#include "blaze/gemm/tile/tile_trait.h"

auto atom = asc::te::make_mmad(
    asc::te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitGemv{});
```
