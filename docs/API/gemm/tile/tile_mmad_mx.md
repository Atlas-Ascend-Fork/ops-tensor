# Tile Mmad MX

> [代码位置](../../../../include/blaze/gemm/tile/tile_trait.h)

## 功能说明

MX量化矩阵乘Tile，定义MmadTraitMX trait，用于支持MxFP4/MxFP8量化矩阵乘计算。

## 特殊约束

### 数据类型支持

仅支持MxFP4和MxFP8量化数据类型：

- **MxFP4**：`fp4x2_e2m1_t`、`fp4x2_e1m2_t`
- **MxFP8**：`fp8_e5m2_t`、`fp8_e4m3fn_t`

### Trait定义

```text
constexpr asc::te::mmad_trait MX_MMAD_TRAIT = asc::te::mmad_trait{0, false, false, true, asc::te::mmad_type::mx};
```

说明：

- `asc::te::mmad_type::mx`：标识MX量化计算模式
- 自动应用于Mmad计算

## 特殊类型

### MmadTraitMX

```cpp
struct MmadTraitMX {
    using TraitType = asc::te::mmad_trait;
    static constexpr const TraitType value = MX_MMAD_TRAIT;
};
```

功能：MX Mmad Trait定义，用于量化矩阵乘。

## 使用示例

### 在BlockMmadMX中使用

```text
// Mmad 计算（自动使用 MmadTraitMX）
asc::te::mmad(
    asc::te::mmad_atom<
        asc::te::mmad_traits<
            asc::te::mmad_operation,
            Blaze::Gemm::Tile::MmadTraitMX>>{},
    tensorL0C, tensorAL0, tensorBL0);
```

说明：

- `MmadTraitMX`自动应用于MX量化计算
- 无需手动指定trait参数

## 数据流

```text
L0A（量化数据） + L0B（量化数据）
    ↓
Mmad（MmadTraitMX）
    ↓
L0C（float 结果）
```

说明：量化数据在Mmad计算时自动反量化为float。
