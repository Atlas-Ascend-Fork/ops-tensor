# Copy GM To L1
> 代码位置：
> - [arch35/copy_gm_to_l1.h](../../../../include/blaze/gemm/tile/arch35/copy_gm_to_l1.h)：`CopySliceGM2L1` / `CopyConcatGM2L1`
> - [arch92/copy_gm_to_l1.h](../../../../include/blaze/gemm/tile/arch92/copy_gm_to_l1.h)：`CopyMergeNd2nzGM2L1` / `CopyAlignGM2L1`

说明：调用方应包含聚合头 `tile/datamove.h`（`tile/copy_gm_to_l1.h` 为兼容保留的转发入口）。

## 功能说明
GM->L1 搬运 Tile，覆盖 A 矩阵 ND slice、SwiGLU MX 左右 B/ScaleB 半区拼接，以及 IterBatch 的 ND2NZ / Merge / MovAlign 三种搬运路径。

`CopySliceGM2L1` 将三维 GM layout `[ndNum, [sliceM, curK]]` 按 ND2NZ 方式搬运到 L1 NZ layout，GM stride 为 `[srcNdStride, [k, 1]]`。
`CopyMergeNd2nzGM2L1` 和 `CopyAlignGM2L1` 服务于 IterBatch，用于减少小 ND 矩阵批量搬入 L1 时的指令数和搬运开销。

## 特殊约束

### 调用场景
`CopySliceGM2L1` 仅用于 A 矩阵 ND slice 非连续输入。普通连续输入继续使用默认 `CopyGM2L1`。
`CopyConcatGM2L1` 则服务于 SwiGLU 的 B/ScaleB 左右半区拼接。
`CopyMergeNd2nzGM2L1` / `CopyAlignGM2L1` 由 `BlockMmadMatmulIterBatch` 根据 host tiling 下发的 `CopyGM2L1Mode` 选择。

### 架构支持
`CopySliceGM2L1` / `CopyConcatGM2L1` 位于 `tile/arch35/copy_gm_to_l1.h`，`CopyMergeNd2nzGM2L1` / `CopyAlignGM2L1` 位于 `tile/arch92/copy_gm_to_l1.h`。调用方应包含聚合头 `tile/datamove.h`；单原语转发头为兼容保留入口。

- `CopySliceGM2L1` / `CopyConcatGM2L1`：3510 路径。
- `CopyMergeNd2nzGM2L1` / `CopyAlignGM2L1`：当前仅 9201 实现；其他架构的 host tiling 固定下发 `ND2NZ`，不会进入这两个分支。

### 数据类型
`CopySliceGM2L1` 支持 `half` 和 `float` 数据类型。

`CopyConcatGM2L1` 还支持 QGMM MX 使用的 FP8/FP4 B 与 E8M0 ScaleB。
`CopyMergeNd2nzGM2L1` / `CopyAlignGM2L1` 支持 `half` 和 `float`。

## 特殊类型

### CopySliceGM2L1
```cpp
struct CopySliceGM2L1 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src);
};
```

功能：将 A 矩阵 slice 后的三维 GM Tensor 搬运到 L1 Tensor。

## 使用方式

```cpp
auto copyGM2L1Slice = asc::te::make_copy(Blaze::Gemm::Tile::CopySliceGM2L1{});
asc::te::copy(copyGM2L1Slice, tensorAL1, gmTileASlice);
```

说明：
- `gmTileASlice` 的 shape 为 `[curM / sliceM, [sliceM, curK]]`
- `tensorAL1` 的 layout 为 A 矩阵 L1 NZ layout
- 该路径由 `BlockMmadMatmulBasic` 在 `NON_CONTIGUOUS_TYPE_SLICE` 场景下自动选择

### CopyMergeNd2nzGM2L1

```cpp
struct CopyMergeNd2nzGM2L1 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src);
};
```

用于 IterBatch 中 `nValue == 1` 的 ND 矩阵：把源 batch 轴折叠到 ND2NZ 的 N 轴，
一次搬运 `ndNum` 个单行矩阵，目标 L1 中只生成一个 NZ 矩阵。

```text
源: [batch, [1, d]]  ->  目标: NZ[1, batch, d]
硬件 ndNum = 1, nValue = batch, dValue = d
```

### CopyAlignGM2L1

```cpp
struct CopyAlignGM2L1 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src);
};
```

用于 IterBatch 中小 D 的批量 ND 矩阵搬运：

- 完整 C0 block 使用 `asc_copy_gm2l1_align` 搬入；
- D 方向尾部使用一次 padding 搬运补齐；
- 适用于 `n > 1` 且矩阵足够小、D 至少覆盖 3/4 个 C0 block 的场景。

### IterBatch 模式选择

`BlockMmadMatmulIterBatch` 通过 `CopyGmToL1ByMode` 选择：

| mode | 搬运 |
|---|---|
| `ND2NZ` | 默认 `copy_gm_to_l1` |
| `MERGE_ND2NZ` | `CopyMergeNd2nzGM2L1` |
| `MOV_ALIGN` | `CopyAlignGM2L1` |

host tiling 仅在 9201 上计算 `aCopyGM2L1Mode` / `bCopyGM2L1Mode`；其他架构固定为 `ND2NZ`。
bias 不使用该分发，直接走 `copy_gm_to_l1`。

### CopyConcatGM2L1

```cpp
struct CopyConcatGM2L1Params {
    uint64_t n;  // SwiGLU 拆分前完整 N
    uint64_t k;  // 完整 K
};

struct CopyConcatGM2L1 {
    // 前导 <Tp, traits> 遵循 copy_traits 检测约定（直调时用默认值），拼接路径不使用
    template <typename Tp = asc::te::gm_to_l1_trait,
              const Tp& traits = asc::te::gm_to_l1_trait_default::value,
              typename T, typename U>
    __aicore__ inline static void Copy(
        const T& dst, const U& src, const CopyConcatGM2L1Params& params);
};

```

`Copy` 通过通用 ND2NZ/DN2NZ 路径把 SwiGLU 的左右两个 N 半区拼接到同一 L1 Tensor。
B 使用完整 N/K 的 GM stride；ScaleB 仍使用 `scaleb_nd_layout_ptn` 或
`scaleb_dn_layout_ptn`，每个 K/64 分组保存两个 scale。所有调用统一经
`asc::te::copy(make_copy(CopyConcatGM2L1{}).with(params), dst, src)` 发起。

`BlockMmadQGmmMx` 的普通 NZ/ZN 双源 Tensor 使用 tensor_api `copy_gm_to_l1`
分别搬运左右半区，不经过 `CopyConcatGM2L1`；搬运前按需补零，K 已对齐时无需额外填充。

## UT

[mat_mul UT](../../../../tests/ut/op_kernel/mat_mul/test_mat_mul.cpp) 的 Test_FP16_IterBatchMergeCopy / Test_FP16_IterBatchAlignCopy 通过 IterBatch kernel 集成路径覆盖模式分发；9201 的实际指令搬运由目标平台验证。
