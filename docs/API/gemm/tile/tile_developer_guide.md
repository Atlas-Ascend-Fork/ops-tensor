# Tile层编写指导

> Tile层是Blaze三层架构（Kernel → Block → Tile）中最底层的组件，提供细粒度的数据搬运和计算原语。本文档以`CopySliceGM2L1`等现有Tile为参考，介绍如何编写一个新的Tile。

## Tile分类

| 类别 | 典型代表 | 注册方式 | 调用方式 | `.with()` |
|------|---------|---------|---------|-----------|
| **Copy Tile（委托基类式）** | `CopySliceGM2L1`, `CopyGM2UBWeight` | CopyTraits继承框架基类 | `MakeCopy → Copy` | 否 |
| **Copy Tile（自定义式）** | `CopyConcatGM2L1`, `CopyMatmulSliceGM2L1` | 复用算子作为OpWith + 带参CopyTraits | `MakeCopy → .with(params) → Copy` | 是 |
| **Compute Tile** | `PadMxKAL1`, `FillUb`, `ScaleMxBias` | 无 | `X::Method(args...)` | 否 |
| **Trait-Only Tile** | `MmadTraitMX`, `CopyL0C2GMTraitRelu` | MmadTraits特化 | 作为模板参数传入`MmadAtom` | 通过MmadAtom的`.with()` |

> Epilogue Tile（`ReduceSquare`、`RmsSoftmax`、`Gelu`等）的编写模式请参阅[Epilogue层编写指导](../../epilogue/epilogue_developer_guide.md)。

## 文件结构与统一Include

### 目录结构

```text
include/blaze/gemm/tile/
├── compute.h              # 统一入口：计算/变换类 Tile
├── datamove.h             # 统一入口：数据搬运类 Tile
├── tile_trait.h           # Trait 定义（独立）
├── copy_gm_to_l1.h        # 以下 5 个为兼容保留的转发头，仅 include 聚合头；
├── copy_gm_to_ub.h        # 新代码请勿包含它们，也不得再新增同类转发头
├── copy_weight_ub_to_l1.h
├── pad_mx_kl1.h
├── shift_w4_to_w8.h
└── arch35/                # 架构实现
    ├── copy_gm_to_l1.h
    ├── copy_gm_to_ub.h
    ├── copy_mx_scale.h
    ├── copy_ub_to_l1.h
    ├── copy_weight_ub_to_l1.h
    ├── fill_ub.h
    ├── pad_mx_kl1.h
    ├── scale_mx_bias.h
    └── shift_w4_to_w8.h
└── arch92/                # 9201 专用实现
    └── copy_gm_to_l1.h
```

### 统一Include模式

Tile层对外提供两个统一入口头文件，**使用者只需include这两个文件**，无需关心具体架构：

```cpp
// 数据搬运类（CopyGM2L1, CopyGM2UB, CopyUB2L1, CopyMxScale 等）
#include "blaze/gemm/tile/datamove.h"

// 计算/变换类（PadMxKL1, FillUb, ScaleMxBias, ShiftW4ToW8 等）
#include "blaze/gemm/tile/compute.h"
```

每个统一入口内部按架构条件转发：

```cpp
// compute.h 示例
#pragma once
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
#include "blaze/gemm/tile/arch35/fill_ub.h"
#include "blaze/gemm/tile/arch35/pad_mx_kl1.h"
#include "blaze/gemm/tile/arch35/scale_mx_bias.h"
#include "blaze/gemm/tile/arch35/shift_w4_to_w8.h"
#endif
```

### 新增Tile的注册步骤

1. 在对应架构目录（如`arch35/`、`arch92/`）下创建实现文件
2. 根据类别将其`#include`添加到`compute.h`或`datamove.h`
3. 无需创建单独的顶层转发头文件（旧有的`copy_gm_to_l1.h`等仅为向后兼容保留）

## Copy Tile编写

Copy Tile的核心是定义一个包含`static void Copy(...)`的结构体，并注册`CopyTraits`特化将其接入框架。根据是否需要调用方传入运行时参数，CopyTraits的注册方式分为两种：**委托基类式**和**自定义式**。

### 两种CopyTraits注册模式对比

| 对比项 | 委托基类式 | 自定义式 |
|---|---|---|
| **代表** | `CopySliceGM2L1`, `CopyGM2UBWeight` | `CopyConcatGM2L1`, `CopyMatmulSliceGM2L1` |
| **CopyTraits实现** | 继承框架4参数基类 | 带参2参偏特化 + 默认特化继承4参数基类 |
| **`.with()`支持** | 不支持 | 支持（由基类提供） |
| **`CopyUnpack`** | 由框架基类提供 | 带参特化自行实现，转发存储的参数 |
| **额外参数传递** | 函数入参直接传 | 通过`.with()`存储，`CopyUnpack`转发 |
| **Copy方法签名** | `<Tp, traits, T, U>`标准4参数 | `<Tp, traits, T, U>` + 额外参数 |
| **适用场景** | 不需要运行时参数，或参数可从Layout推导 | 需要调用方显式传入运行时参数 |

### 定义Tile结构体（两种模式共用）

以`CopySliceGM2L1`为参考模板，展示Tile结构体的通用编写方式：

```cpp
#include "tensor_api/tensor.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace Blaze::Gemm::Tile {
using AscendC::Te::C0_ELEMENT;

struct CopySliceGM2L1 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src)
    {
        using srcType = typename U::elementType;
        auto layoutGm = src.Layout(); // shape: [ndNum, [sliceM, curK]], stride: [oriM * k, [k, 1]]
        auto layoutL1 = dst.Layout(); // l1 shape: [mL1, kL1] ==> NZ: ((m0, m1), (k0, k1))

        // 1. 从 layout 提取 shape 信息（使用 MNK_M 等语义化常量）
        auto m0 = AscendC::Te::Get<MNK_M>(AscendC::Te::Get<MNK_M>(layoutL1.Shape()));
        auto m1 = AscendC::Te::Get<1>(AscendC::Te::Get<MNK_M>(layoutL1.Shape()));
        uint32_t mL1 = m1 * m0; // curML1
        uint16_t ndNum = static_cast<uint16_t>(AscendC::Te::Get<0>(layoutGm.Shape()));
        uint16_t nValue = static_cast<uint16_t>(AscendC::Te::Get<0>(AscendC::Te::Get<1>(layoutGm.Shape())));
        uint32_t dValue = static_cast<uint32_t>(AscendC::Te::Get<1>(AscendC::Te::Get<1>(layoutGm.Shape())));

        // 2. 计算 stride
        uint64_t srcDValue = AscendC::Te::Get<0>(AscendC::Te::Get<1>(layoutGm.Stride()));
        uint32_t dstNzC0Stride = AscendC::Std::ceil_align(mL1, AscendC::BLOCK_CUBE);
        uint32_t dstNzMatrixStride = nValue * C0_ELEMENT<srcType>;
        uint8_t cacheMode = src.Engine().GetCacheMode();

        // 3. 按数据类型分发到底层 DMA 指令
        if constexpr (sizeof(srcType) == sizeof(half)) {
            CopyGmToCbufMultiNd2nz((__cbuf__ half*)(dst.Data().Get()),
                                   (__gm__ half*)(src.Data().Get()), ndNum, ...);
        } else if constexpr (sizeof(srcType) == sizeof(float)) {
            CopyGmToCbufMultiNd2nz((__cbuf__ float*)(dst.Data().Get()),
                                   (__gm__ float*)(src.Data().Get()), ndNum, ...);
        }
    }

private:
    template <typename T>
    __aicore__ inline static void CopyGmToCbufMultiNd2nz(__cbuf__ T* dst, __gm__ T* src,
                                                          uint16_t ndNum, ...)
    {
        if ASCEND_IS_AIV { return; }  // MTE2 操作仅在 Cube 核执行
        if constexpr (AscendC::Te::CURRENT_ARCH_VERSION == AscendC::Te::ArchVersion::V3510) {
            // 配置 MTE2 NZ 参数并调用 DMA 指令
            uint64_t mte2NzPara = /* 组装 loop4/loop3/loop2 dst stride + ndNum */;
            AscendC::Te::SetMTE2NzPara(mte2NzPara);
            asc_copy_gm2l1_nd2nz(dst, src, ...);
        }
    }
};

} // namespace Blaze::Gemm::Tile
```

**关键要点：**

- **模板签名**：两种Copy Tile均使用`<typename Tp, const Tp& traits, typename T, typename U>`标准4参数；自定义式需要额外运行时参数时，在函数入参末尾追加params参数
- **Layout信息从Tensor运行时提取**：通过`.Layout()`获取shape/stride，不硬编码。NZ layout的M轴使用`MNK_M`语义常量索引
- **流水线守卫**：MTE2/MTE3搬运操作需要`if ASCEND_IS_AIV { return; }`跳过Vector核
- **架构守卫**：使用`if constexpr (CURRENT_ARCH_VERSION == ArchVersion::V3510)`保护架构相关代码
- **MTE2 NZ参数组装**：通过位运算将loop2/3/4 dst stride和ndNum打包到64位`mte2NzPara`，调用`SetMTE2NzPara`写入CCE寄存器

### 委托基类式CopyTraits（不支持`.with()`）

CopyTraits通过继承框架的4参数基类完成注册，框架自动提供`CopyUnpack`等机制。适用于**不需要调用方传入额外运行时参数**的场景。

```cpp
namespace AscendC {
namespace Te {

// 泛型 Traits 委托：支持用户传入自定义 Traits
template <typename Traits>
struct CopyTraits<Blaze::Gemm::Tile::CopySliceGM2L1, Traits>
    : public CopyTraits<Blaze::Gemm::Tile::CopySliceGM2L1, Traits,
                        Blaze::Gemm::Tile::CopySliceGM2L1, Traits> {};

// 默认 Traits 特化：无参调用时使用
template <>
struct CopyTraits<Blaze::Gemm::Tile::CopySliceGM2L1>
    : public CopyTraits<Blaze::Gemm::Tile::CopySliceGM2L1, CopyGM2L1TraitDefault> {};

} // namespace Te
} // namespace AscendC
```

**工作原理：**框架基类`CopyTraits<Tile, Traits, Tile, Traits>`内部已实现`CopyUnpack`，它会直接以标准4参数形式调用`Tile::Copy<Tp, traits>(dst, src)`，不需要额外的参数转发。

**调用方式：**

```cpp
auto copyGM2L1Slice = AscendC::Te::MakeCopy(Blaze::Gemm::Tile::CopySliceGM2L1{});
AscendC::Te::Copy(copyGM2L1Slice, tensorAL1, gmTileA);
```

**Traits基类选择**（根据搬运方向）：

| 搬运方向 | 默认Trait基类 |
|---------|----------------|
| GM → L1 | `CopyGM2L1TraitDefault` |
| GM → UB | `CopyGM2UBTraitDefault` |
| UB → L1 | `CopyUB2L1TraitDefault` |
| L0C → UB | `CopyL0C2UBTraitDefault` |
| L0C → GM | `CopyL0C2GMTraitDefault` |

### 自定义式CopyTraits（支持`.with()`传参）

当Tile需要调用方**显式传入运行时参数**时，复用算子自身作为OpWith：带参`copy_traits<Op, Traits>`承载参数并实现`CopyUnpack`转发；默认全特化继承4参数基类，`.with()`由基类提供并返回同一算子的带参traits。

自定义式内部根据参数形式又分为两种子模式：

| 对比项 | 结构体参数式 | 标量参数式 |
|---|---|---|
| **代表** | `CopyConcatGM2L1` | `CopyMatmulSliceGM2L1` |
| **参数形式** | Params结构体（`n`, `k`） | 标量（`sliceM`） |
| **Copy签名** | `<Tp, traits, T, U>` + params（保留标准4参数） | `<Tp, traits, T, U>` + 标量（保留标准4参数） |
| **OpWith标签** | 复用算子自身 | 复用算子自身 |
| **CopyUnpack** | 直接调用`Copy<Tp, trait>`，显式`<T, U>` | 可变参数包`Args...`转发 |
| **默认特化** | 继承4参数基类，`with()`由基类提供 | 继承4参数基类，`with()`由基类提供 |

#### 模式A：结构体参数式 — `CopyConcatGM2L1`

**步骤1：定义Params结构体**

```cpp
namespace Blaze::Gemm::Tile {

struct CopyConcatGM2L1Params {
    uint64_t n;
    uint64_t k;
};

} // namespace Blaze::Gemm::Tile
```

**步骤2：Tile结构体 — 单一Copy入口（void），保留标准4参数签名`<Tp, traits, T, U>`（带默认值）**

```cpp
struct CopyConcatGM2L1 {
    // Tp/traits 带默认值：traits 路由时由框架显式传入，Block 直调时省略
    template <typename Tp = asc::te::gm_to_l1_trait,
              const Tp& traits = asc::te::gm_to_l1_trait_default::value,
              typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src,
                                       const CopyConcatGM2L1Params& params)
    {
        using SrcLayoutPtn = asc::te::get_layout_pattern<typename U::layout_type>;
        constexpr bool isScaleB = AscendC::Std::is_one_of_v<SrcLayoutPtn,
            asc::te::scaleb_nd_layout_ptn, asc::te::scaleb_dn_layout_ptn>;
        if constexpr (isScaleB) {
            // ...通用 ScaleB 拼接路径...
        } else {
            // ...通用 B 拼接路径...
        }
    }

private:
    // ...内部实现省略
};

```

注意：`Copy`保留标准4参数签名`<Tp, traits, T, U>`（与`CopySliceGM2L1::Copy`一致），
traits检测路径因此对所有算子统一；默认值让Block直调免于显式传trait。

**步骤3：CopyTraits — 带参2参偏特化承载params，默认全特化继承4参数基类**

```cpp
namespace asc {
namespace te {

// 带参形态：承载 params 成员，CopyUnpack 转发 params
template <typename Traits>
struct copy_traits<Blaze::Gemm::Tile::CopyConcatGM2L1, Traits> {
    using trait_type = get_trait_member_type_t<Traits>;
    static constexpr const trait_type default_trait = Traits::value;

    template <const trait_type& trait = default_trait, typename T, typename U>
    __aicore__ inline void CopyUnpack(const T& dst, const U& src) const
    {
        Blaze::Gemm::Tile::CopyConcatGM2L1::template Copy<trait_type, trait>(dst, src, params);
    }

    Blaze::Gemm::Tile::CopyConcatGM2L1Params params;
};

// 默认全特化：继承 4 参数基类，with() 由基类提供并返回带参 traits
template <>
struct copy_traits<Blaze::Gemm::Tile::CopyConcatGM2L1>
    : public copy_traits<Blaze::Gemm::Tile::CopyConcatGM2L1, gm_to_l1_trait_default,
                         Blaze::Gemm::Tile::CopyConcatGM2L1, gm_to_l1_trait_default> {};

} // namespace te
} // namespace asc
```

**步骤4：调用方式**

```cpp
auto copyConcatGM2L1 = AscendC::Te::MakeCopy(Blaze::Gemm::Tile::CopyConcatGM2L1{});
AscendC::Te::Copy(
    copyConcatGM2L1.with(Blaze::Gemm::Tile::CopyConcatGM2L1Params{n_, k_}),
    tensorBL1, gmBlockB);
```

#### 模式B：标量参数式 — `CopyMatmulSliceGM2L1`

与模式A的关键区别：额外参数是标量而非结构体，OpWith复用算子自身，CopyUnpack使用**可变参数包**转发；Copy方法同样**保留标准4参数签名** `<Tp, traits, T, U>`。

**步骤1：Tile结构体 — Copy方法保留标准4参数 + 额外标量**

```cpp
namespace Blaze::Gemm::Tile {

struct CopyMatmulSliceGM2L1 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src, uint64_t sliceM = 8)
    {
        using srcType = typename T::elementType;
        auto layoutGm = src.Layout();
        auto layoutL1 = dst.Layout();

        // 使用 sliceM 计算 ndNum、nValue 等
        auto m0 = AscendC::Te::Get<0>(AscendC::Te::Get<0>(layoutL1.Shape()));
        auto m1 = AscendC::Te::Get<1>(AscendC::Te::Get<0>(layoutL1.Shape()));
        uint32_t mL1 = m1 * m0;
        uint16_t ndNum = mL1 / sliceM;
        uint16_t nValue = sliceM;
        uint32_t dValue = /* curKL1 from layout */;

        // ... 计算 stride 并调用 DMA 指令（与 CopySliceGM2L1 类似）
    }
};

} // namespace Blaze::Gemm::Tile
```

**步骤2：CopyTraits — 针对特定TraitDefault特化，CopyUnpack用可变参数包**

```cpp
namespace AscendC {
namespace Te {

template <>
struct CopyTraits<Blaze::Gemm::Tile::CopyMatmulSliceGM2L1,
                  AscendC::Te::CopyGM2L1TraitDefault> {
    using TraitType = typename AscendC::Te::CopyGM2L1TraitDefault::TraitType;
    static constexpr const TraitType defaultTrait =
        AscendC::Te::CopyGM2L1TraitDefault::value;

    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void CopyUnpack(const Args&... args) const
    {
        Blaze::Gemm::Tile::CopyMatmulSliceGM2L1::Copy<TraitType, trait, Args...>(
            args..., sliceM);
    }

    uint64_t sliceM = 0;
};

// 无参版本：继承 4 参数基类，使 MakeCopy(X{}) 不带 .with() 也能编译
template <>
struct AscendC::Te::CopyTraits<Blaze::Gemm::Tile::CopyMatmulSliceGM2L1>
    : public CopyTraits<
          AscendC::Te::CopyGM2L1, AscendC::Te::CopyGM2L1TraitDefault,
          Blaze::Gemm::Tile::CopyMatmulSliceGM2L1,
          AscendC::Te::CopyGM2L1TraitDefault> {
};

} // namespace Te
} // namespace AscendC
```

注意与模式A的区别：

- 特化目标是`<CopyMatmulSliceGM2L1, CopyGM2L1TraitDefault>`（针对特定Trait），而非`<CopyMatmulSliceGM2L1>`（默认特化）
- `CopyUnpack`使用`typename... Args`可变参数包，而非显式`<T, U>`类型
- 额外提供一个无参的默认特化继承4参数基类，使不带`.with()`的调用也能编译（此时`sliceM`使用默认值8）

**步骤3：调用方式**

```cpp
// 调用方先 Slice GM Tensor，再通过 .with(sliceM) 传入参数
auto gmTileA = gmA.Slice(
    AscendC::Te::MakeCoord(0, AscendC::Te::MakeCoord(0, iter0 * kL1_)),
    AscendC::Te::MakeShape(1, AscendC::Te::MakeShape(curM, curKL1)));

auto copyGM2L1Slice = AscendC::Te::MakeCopy(Blaze::Gemm::Tile::CopyMatmulSliceGM2L1{});
AscendC::Te::Copy(copyGM2L1Slice.with(sliceM_), tensorAL1, gmTileA);
```

#### `.with()`的工作流程（两种模式通用）

```text
调用方 .with(params)
  → CopyTraits 拷贝一份新实例，存储 params/sliceM
    → 框架调用 CopyUnpack(dst, src)
      → CopyUnpack 将存储的参数转发给 Tile::Copy(...)
```

#### 机制差异详解（FAQ）

开发新Tile时，容易对模式A和模式B的写法差异产生困惑。以下逐一解答。

**Q1：为什么两种模式都不用自己写`with()`**

**答案：默认特化都继承了框架4参数基类，`with()`由基类统一提供。**

基类`with()`返回`copy_traits<Op, Trait>{params}`（aggregate初始化进带参traits的
`params`成员）。两种模式都复用算子自身作为OpWith，差别只在带参traits的特化形式和
`CopyUnpack`的参数转发方式。

模式A的完整调用链：

```text
MakeCopy(CopyConcatGM2L1{})
  → 命中默认全特化（继承 4 参数基类，基类提供 with()）
    → .with(CopyConcatGM2L1Params{n_, k_})
      → 基类 with() 返回 copy_traits<CopyConcatGM2L1, Trait>{params}
        → 框架调用该实例的 CopyUnpack(dst, src)
          → CopyConcatGM2L1::Copy<Tp, trait>(dst, src, params)
```

**核心规则：默认特化继承4参数基类 = `with()`由基类提供；带参traits只负责承载参数并转发。**

**Q2：哪些入口必须保留`<Tp, traits, T, U>`标准签名，哪些不需要**

**答案：经copy_traits机制路由的入口一律保留；Block直调、不经traits的辅助入口不需要。**

凡是由`CopyUnpack`（或4参基类`copy_unpack`）经检测路径
（`has_pascal_copy_method`）调用的算子入口，签名统一为
`template <typename Tp, const Tp& traits, typename T, typename U> Copy(...)`——
与`CopySliceGM2L1::Copy`及tensor_api内建算子一致，即使实现不使用trait
（如concat路径）也保留，检测路径因此对所有算子统一。

需要同时服务traits路由和直调的入口可为trait参数提供默认值：

- `CopyConcatGM2L1::Copy`：唯一对外入口，void返回，`Tp`/`traits`带默认值（直调免填）
- `PadMxKBL1::PadZero`等：普通直调辅助，不带trait参数

**核心规则：traits路由入口保留`<Tp, traits, T, U>`；需要同时服务直调的入口为trait参数提供默认值。**

**总结对照表**

| 对比项 | 模式A：`CopyConcatGM2L1` | 模式B：`CopyMatmulSliceGM2L1` |
|---|---|---|
| 默认特化 | 继承4参数基类 | 继承4参数基类 |
| `with()`来源 | 基类提供 | 基类提供 |
| OpWith标签 | 复用算子自身 | 复用算子自身 |
| `CopyUnpack`对trait | 显式传给`Copy<Tp, trait, ...>` | 显式传给`Copy<Tp, trait, ...>` |
| `Copy`模板参数 | `<Tp, traits, T, U>`（保留标准4参数） | `<Tp, traits, T, U>`（保留标准4参数） |
| `CopyUnpack`参数 | 显式`<T, U>`类型 | 可变参数包`Args...` |

### 如何选择注册模式

```text
需要调用方传入运行时参数？
├── 否 → 委托基类式
│         CopyTraits 继承框架基类，代码量少
│
└── 是 → 自定义式（复用算子作为 OpWith）
          默认特化继承 4 参数基类，.with() 由基类提供，带参 traits 承载参数
          ├── 参数是结构体（如 n, k）→ 模式 A：带参 2 参偏特化承载 params，
          │   CopyUnpack 显式使用 <T, U>
          └── 参数是标量（如 sliceM）→ 模式 B：针对 TraitDefault 特化，
              CopyUnpack 用 Args... 可变参数包转发
```

## Compute Tile编写

Compute Tile不需要注册CopyTraits，直接通过静态方法调用。以`PadMxKAL1`为参考。

### 基本结构

```cpp
namespace Blaze::Gemm::Tile {

struct PadMxKAL1 {
    template <typename T, typename U>
    __aicore__ inline static void PadZero(const T& tensorL1, const U& tensorGm)
    {
        using type = typename T::elementType;
        static_assert(IsMxFp4<type>() || IsMxFp8<type>(), "Only support mxfp4/mxfp8!");

        auto layoutL1 = tensorL1.Layout();
        auto layoutGm = tensorGm.Layout();

        // 提取 K 轴维度
        auto kAxis = /* 从 layoutGm 提取 */;
        auto kAxisL1Align = /* 从 layoutL1 提取 */;

        if (kAxis == kAxisL1Align) { return; }

        // 使用 Slice 定位需要补零的区域
        auto sliceTensor = tensorL1.Slice(
            AscendC::Te::MakeCoord(0, kAxisND2NZAlign),
            AscendC::Te::MakeShape(mAlign, kAxisL1Align - kAxisND2NZAlign));

        // 调用底层 fill 指令
        asc_fill_l1((__cbuf__ half*)sliceTensor.Data().Get(), half(0), config);
    }
};

} // namespace Blaze::Gemm::Tile
```

### 调用方式

```cpp
Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmTileA);
```

## Trait-Only Tile编写

仅定义constexpr Trait值，不包含任何方法实现。以`MmadTraitMX`为参考。

```cpp
namespace Blaze::Gemm::Tile {

constexpr AscendC::Te::MmadTrait MX_MMAD_TRAIT = AscendC::Te::MmadTrait{
    0, false, false, true, AscendC::Te::MmadType::MX};

struct MmadTraitMX {
    using TraitType = AscendC::Te::MmadTrait;
    static constexpr const TraitType value = MX_MMAD_TRAIT;
};

} // namespace Blaze::Gemm::Tile
```

调用方式（作为模板参数传入MmadAtom）：

```cpp
AscendC::Te::Mmad(
    AscendC::Te::MmadAtom<
        AscendC::Te::MmadTraits<AscendC::Te::MmadOperation,
                                Blaze::Gemm::Tile::MmadTraitMX>>{}.with(mmadParams),
    tensorL0C, tensorAL0, tensorBL0);
```

## Layout信息提取速查

Tile内部通过Tensor的`.Layout()`获取运行时元信息：

```cpp
auto layout = tensor.Layout();

// NZ Layout shape: ((m0, m1), (k0, k1))
auto m0 = AscendC::Te::Get<0>(AscendC::Te::Get<0>(layout.Shape()));
auto m1 = AscendC::Te::Get<1>(AscendC::Te::Get<0>(layout.Shape()));
auto k0 = AscendC::Te::Get<0>(AscendC::Te::Get<1>(layout.Shape()));
auto k1 = AscendC::Te::Get<1>(AscendC::Te::Get<1>(layout.Shape()));

// ZN Layout shape: ((k0, k1), (n0, n1))
auto k0 = AscendC::Te::Get<0>(AscendC::Te::Get<0>(layout.Shape()));
auto n1 = AscendC::Te::Get<1>(AscendC::Te::Get<1>(layout.Shape()));

// 3D ND Layout shape: (ndNum, (sliceM, curK))
auto ndNum = AscendC::Te::Get<0>(layout.Shape());
auto sliceM = AscendC::Te::Get<0>(AscendC::Te::Get<1>(layout.Shape()));
auto curK = AscendC::Te::Get<1>(AscendC::Te::Get<1>(layout.Shape()));

// 总行/列维度（自动展平）
uint64_t totalRow = AscendC::Te::GetTotalRowShape(layout);
uint64_t totalCol = AscendC::Te::GetTotalColumnShape(layout);

// Stride 提取方式与 Shape 相同
auto stride0 = AscendC::Te::Get<0>(layout.Stride());

// Layout Pattern 编译期判断
constexpr bool isNZ = AscendC::Te::IsSatisfiedPtnFormatV<Tensor, AscendC::Te::NZLayoutPtn>;
constexpr bool isZN = AscendC::Te::IsSatisfiedPtnFormatV<Tensor, AscendC::Te::ZNLayoutPtn>;

// 内存位置
using MemLoc = AscendC::Te::GetMemLocation<Tensor>;
constexpr bool isUB = AscendC::Std::is_same_v<MemLoc, AscendC::Te::Location::UB>;
```

## 常用工具函数

| 函数/常量 | 头文件 | 说明 |
|----------|--------|------|
| `BLOCK_CUBE` (16) | `common_utils.h` | 分形块维度 |
| `C0_SIZE_B8` (32), `C0_SIZE_B4` (64) | `common_utils.h` | 8-bit/4-bit C0维度 |
| `C0_ELEMENT<T>`, `C0_SIZE<T>` | `legacy_type.h` | 类型T的C0元素数/字节数 |
| `CeilDiv(a, b)` | `common_utils.h` | 向上取整除法 |
| `CeilAlign(a, b)` | `common_utils.h` | 向上对齐 |
| `Align16/32/64(x)` | `common_utils.h` | 2的幂对齐 |
| `MXFP_DIVISOR_SIZE` (64) | `common_utils.h` | MXFP K轴对齐粒度 |
| `AscendC::Std::ceil_align(v, align)` | 框架 | 对齐到align的倍数 |
| `AscendC::BLOCK_CUBE` | 框架 | 框架侧BLOCK_CUBE常量 |

## 编写检查清单

### 文件结构

- [ ] 实现文件放在`tile/arch35/my_tile.h`
- [ ] 在`compute.h`（计算/变换类）或`datamove.h`（数据搬运类）中添加`#include`
- [ ] 不新增顶层转发头（旧有的5个仅为兼容保留）
- [ ] 使用正确的命名空间：`Blaze::Gemm::Tile`

### Copy Tile

- [ ] 结构体包含`static void Copy(...)`方法
- [ ] 模板签名`<typename Tp, const Tp& traits, typename T, typename U>`（无参）或`<typename T, typename U>`（带参）
- [ ] 从`src.Layout()` / `dst.Layout()`提取shape/stride，不硬编码
- [ ] MTE2/MTE3操作包含`if ASCEND_IS_AIV { return; }`守卫
- [ ] 架构相关代码包含`if constexpr (CURRENT_ARCH_VERSION == ...)`守卫
- [ ] 在`namespace AscendC::Te`中注册`CopyTraits`特化
- [ ] 带参Tile实现`.with()`返回新CopyTraits实例，`CopyUnpack`转发存储的参数

### Compute Tile

- [ ] 使用`static_assert`校验元素类型、内存位置、Layout Pattern
- [ ] 方法名使用语义化命名（`PadZero`、`FillWithValue`、`Run`）
- [ ] SIMD函数使用`__simd_vf__`，可组合子函数使用`__simd_callee__`
- [ ] 向量写操作后添加`LocalMemBar`保证可见性

### 通用

- [ ] 包含必要的头文件：`tensor_api/tensor.h`、`common_utils.h`、`layout_utils.h`
- [ ] 添加文件头版权信息和`\file`、`\brief`注释
- [ ] 数据类型分发使用`if constexpr (sizeof(T) == ...)`或`is_one_of_v`
- [ ] 使用者只需`#include "blaze/gemm/tile/compute.h"`或`"blaze/gemm/tile/datamove.h"`，无需include架构子目录
