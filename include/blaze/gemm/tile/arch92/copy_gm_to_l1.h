/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file copy_gm_to_l1.h
 * \brief Arch92 GM-to-L1 copy helpers for IterBatch merge/align paths.
 */
#pragma once

#include "tensor_api/tensor.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace Blaze::Gemm::Tile {

/*!
 * \brief IterBatch GM->L1 copy for single-row ND matrices (nValue == 1).
 *
 * The source is a batch of ND matrices. Its batch axis is folded into the
 * ND2NZ N axis and copied as one NZ matrix. For source shape
 * [batch, [nValue, dValue]], the destination is
 * NZ[1, batch * nValue, dValue]. For a transposed source, nValue/dValue and
 * the source strides are read from the transposed layout.
 *
 * Folding the batch axis removes one ND2NZ descriptor/instruction per batch.
 * BlockMmadMatmulIterBatch selects this path when host tiling sends
 * MERGE_ND2NZ.
 *
 * \note Implemented only for __NPU_ARCH__ == 9201.
 */
struct CopyMergeNd2nzGM2L1 {
public:
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src)
    {
        using srcType = asc::te::get_attribute_element_type<typename U::element_type*>;
        using SrcLayoutPtn = asc::te::get_layout_pattern<typename U::layout_type>;
        constexpr bool isTrans = IsTrans<SrcLayoutPtn>::value;
        auto layoutGm = src.layout();
        auto layoutL1 = dst.layout();
        uint16_t ndNum = static_cast<uint16_t>(asc::te::get_shape_batch_size(layoutGm.shape())); // source batch count
        uint16_t srcNValue = 0;                                            // N of one source matrix
        uint32_t dValue = 0;                                               // D of one source matrix
        uint64_t srcDValue = 0;                                            // source row stride in elements
        const uint64_t c0ElementCount = BLOCK_BYTE_SIZE / sizeof(srcType); // elements per C0 block
        uint64_t dstNzMatrixStride = 0;                                    // NZ matrix stride in elements
        if constexpr (isTrans) {
            srcNValue = static_cast<uint16_t>(asc::te::get_shape_columns(layoutGm.shape()));
            dValue = static_cast<uint32_t>(asc::te::get_shape_rows(layoutGm.shape()));
            srcDValue = static_cast<uint64_t>(asc::te::get_column_stride(layoutGm));
            dstNzMatrixStride = static_cast<uint64_t>(asc::te::get<0>(layoutL1.stride()));
        } else {
            srcNValue = static_cast<uint16_t>(asc::te::get_shape_rows(layoutGm.shape()));
            dValue = static_cast<uint32_t>(asc::te::get_shape_columns(layoutGm.shape()));
            srcDValue = static_cast<uint64_t>(asc::te::get_row_stride(layoutGm));
            dstNzMatrixStride = CeilAlign(static_cast<uint64_t>(srcNValue), BLOCK_CUBE) *
                                CeilAlign(static_cast<uint64_t>(dValue), c0ElementCount);
        }
        uint64_t mergedNValue = static_cast<uint64_t>(ndNum) * srcNValue;      // fold batch into NZ N axis
        uint16_t mergedNdNum = 1UL;                                            // one merged NZ matrix
        uint64_t loop1SrcStride = srcDValue * sizeof(srcType);                 // source row stride in bytes
        uint64_t dstNzMatrixStrideBytes = dstNzMatrixStride * sizeof(srcType); // NZ matrix stride in bytes
        uint16_t loop2DstStride = static_cast<uint16_t>(dstNzMatrixStrideBytes / BLOCK_BYTE_SIZE); // NZ N stride
        uint16_t loop3DstStride = static_cast<uint16_t>(BLOCK_CUBE);                               // NZ C0 stride
        uint16_t loop4DstStride = 0U;  // no matrix stride after batch merge
        uint64_t loop4SrcStride = 0UL; // no source matrix stride after batch merge
        const uint8_t cacheMode = src.engine().get_cache_mode();
        CopyGmToCbufMultiNd2nz(dst.data().get(), src.data().get(), mergedNdNum, loop2DstStride, loop3DstStride,
                               loop4DstStride, loop1SrcStride, cacheMode, static_cast<uint16_t>(mergedNValue),
                               static_cast<uint32_t>(dValue), loop4SrcStride, false, traits.pre_allocation);
    }

private:
    template <typename T>
    __aicore__ inline static void CopyGmToCbufMultiNd2nz(__cbuf__ T* dst, __gm__ T* src, uint16_t ndNum,
                                                         uint16_t loop2DstStride, uint16_t loop3DstStride,
                                                         uint16_t loop4DstStride, uint64_t loop1SrcStride,
                                                         uint8_t cacheMode, uint16_t nValue, uint32_t dValue,
                                                         uint64_t loop4SrcStride, bool enableSmallC0,
                                                         bool preAllocation)
    {
        if ASCEND_IS_AIV {
            return;
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        asc_set_gm2l1_nz_para(ndNum, loop2DstStride, loop3DstStride, loop4DstStride);
        asc_copy_gm2l1_nd2nz(dst, src, loop1SrcStride, static_cast<asc_load_l2_cache_mode>(cacheMode), nValue, dValue,
                             loop4SrcStride, enableSmallC0, preAllocation);
#endif
    }
};

/*!
 * \brief IterBatch GM->L1 mov_align copy for small ND matrix tiles.
 *
 * Moves ndNum ND matrices into the L1 NZ layout with AIC mov_align. Each
 * matrix has burstCount rows and dValue columns; complete C0 blocks are
 * transferred by one align burst, and the D-direction tail by one padded
 * align burst. This reduces the descriptor count for small-D batches.
 *
 * Source shape: [batch, [nValue, dValue]]. For a transposed source,
 * nValue/dValue are swapped when reading shape and strides. Host tiling
 * selects MOV_ALIGN only when dValue covers at least 3/4 of a C0 block and
 * nValue * dValue * sizeof(T) <= 512B.
 *
 * \note Implemented only for __NPU_ARCH__ == 9201.
 */
struct CopyAlignGM2L1 {
public:
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src)
    {
        using srcType = asc::te::get_attribute_element_type<typename U::element_type*>;
        using SrcLayoutPtn = asc::te::get_layout_pattern<typename U::layout_type>;
        constexpr bool isTrans = IsTrans<SrcLayoutPtn>::value;
        constexpr uint64_t C0_BYTES = BLOCK_BYTE_SIZE;
        auto layoutGm = src.layout();
        auto layoutL1 = dst.layout();
        uint16_t ndNum = static_cast<uint16_t>(asc::te::get_shape_batch_size(layoutGm.shape())); // source batch count
        uint32_t burstCount = 0;        // rows per source matrix, columns when transposed
        uint32_t rowBytes = 0;          // bytes per source row
        uint64_t dstNzMatrixStride = 0; // NZ matrix stride in elements
        if constexpr (isTrans) {
            burstCount = static_cast<uint32_t>(asc::te::get_shape_columns(layoutGm.shape()));
            rowBytes = static_cast<uint32_t>(asc::te::get_shape_rows(layoutGm.shape()) * sizeof(srcType));
            dstNzMatrixStride = static_cast<uint64_t>(asc::te::get<0>(layoutL1.stride()));
        } else {
            burstCount = static_cast<uint32_t>(asc::te::get_shape_rows(layoutGm.shape()));
            rowBytes = static_cast<uint32_t>(asc::te::get_shape_columns(layoutGm.shape()) * sizeof(srcType));
            dstNzMatrixStride = CeilAlign(static_cast<uint64_t>(burstCount), BLOCK_CUBE) *
                                (CeilAlign(static_cast<uint64_t>(rowBytes), C0_BYTES) / sizeof(srcType));
        }
        const uint64_t c0ElementCount = C0_BYTES / sizeof(srcType); // elements per C0 block
        const uint64_t fullC0Count = rowBytes / C0_BYTES;           // complete C0 blocks per row
        const uint32_t tailBytes = rowBytes % C0_BYTES;             // bytes in the last partial C0 block
        const uint64_t dstNzMatrixStrideBytes = dstNzMatrixStride * sizeof(srcType); // NZ matrix stride in bytes
        const uint64_t srcNdMatrixStride = asc::te::get<0>(layoutGm.stride());       // source batch stride in elements
        const uint64_t dstNzC0Stride = CeilAlign(static_cast<uint64_t>(burstCount), BLOCK_CUBE); // NZ C0 stride

        auto cacheMode = static_cast<asc_load_l2_cache_mode>(src.engine().get_cache_mode());
        const uint64_t loop1SrcStride = C0_BYTES;                 // source step to next C0 block
        const uint64_t loop1DstStride = dstNzC0Stride * C0_BYTES; // destination step to next C0 block
        const uint64_t loop2DstStride = dstNzMatrixStrideBytes;   // destination batch matrix stride
        const uint64_t srcStride = rowBytes;                      // source row step
        const uint64_t dstStride = C0_BYTES;                      // destination C0 block step

        if (fullC0Count != 0UL) {
            CopyGmToCbufMovAlign((__cbuf__ srcType*)dst.data().get(), (__gm__ srcType*)src.data().get(), burstCount,
                                 C0_BYTES, 0, 0, cacheMode, srcStride, static_cast<uint32_t>(dstStride),
                                 traits.pre_allocation, fullC0Count, ndNum, loop1SrcStride, loop1DstStride,
                                 srcNdMatrixStride * sizeof(srcType), loop2DstStride, false);
        }

        if (tailBytes != 0U) {
            auto* dstTail = (__cbuf__ srcType*)dst.data().get() + fullC0Count * dstNzC0Stride * c0ElementCount;
            auto* srcTail = (__gm__ srcType*)src.data().get() + fullC0Count * c0ElementCount;
            CopyGmToCbufMovAlign(dstTail, srcTail, burstCount, tailBytes, 0,
                                 static_cast<uint8_t>(c0ElementCount - tailBytes / sizeof(srcType)), cacheMode,
                                 srcStride, static_cast<uint32_t>(dstStride), traits.pre_allocation, 1UL, ndNum,
                                 loop1SrcStride, loop1DstStride, srcNdMatrixStride * sizeof(srcType), loop2DstStride,
                                 true);
        }
    }

private:
    template <typename T>
    __aicore__ inline static void CopyGmToCbufMovAlign(__cbuf__ T* dst, __gm__ T* src, uint32_t burstCount,
                                                       uint32_t burstLen, uint8_t leftPadding, uint8_t rightPadding,
                                                       asc_load_l2_cache_mode cacheMode, uint64_t srcStride,
                                                       uint32_t dstStride, bool preAllocation, uint64_t loopSize,
                                                       uint16_t ndNum, uint64_t loop1SrcStride, uint64_t loop1DstStride,
                                                       uint64_t loop2SrcStride, uint64_t loop2DstStride, bool isTail)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        asc_set_gm2l1_loop_size(loopSize, ndNum);
        if (isTail) {
            asc_set_gm2l1_loop2_stride(loop2SrcStride, loop2DstStride);
            asc_set_gm2l1_pad(0U);
        } else {
            asc_set_gm2l1_loop1_stride(loop1SrcStride, loop1DstStride);
            asc_set_gm2l1_loop2_stride(loop2SrcStride, loop2DstStride);
        }
        asc_copy_gm2l1_align(dst, src, burstCount, burstLen, leftPadding, rightPadding, true, preAllocation, cacheMode,
                             srcStride, dstStride);
        asc_set_gm2l1_loop_size(1UL, 1UL);
#endif
    }
};

} // namespace Blaze::Gemm::Tile

namespace asc {
namespace te {

template <typename Traits>
struct copy_traits<Blaze::Gemm::Tile::CopyMergeNd2nzGM2L1, Traits>
    : public copy_traits<Blaze::Gemm::Tile::CopyMergeNd2nzGM2L1, Traits, Blaze::Gemm::Tile::CopyMergeNd2nzGM2L1,
                         Traits> {};

template <>
struct copy_traits<Blaze::Gemm::Tile::CopyMergeNd2nzGM2L1>
    : public copy_traits<Blaze::Gemm::Tile::CopyMergeNd2nzGM2L1, gm_to_l1_trait_default> {};

template <typename Traits>
struct copy_traits<Blaze::Gemm::Tile::CopyAlignGM2L1, Traits>
    : public copy_traits<Blaze::Gemm::Tile::CopyAlignGM2L1, Traits, Blaze::Gemm::Tile::CopyAlignGM2L1, Traits> {};

template <>
struct copy_traits<Blaze::Gemm::Tile::CopyAlignGM2L1>
    : public copy_traits<Blaze::Gemm::Tile::CopyAlignGM2L1, gm_to_l1_trait_default> {};

} // namespace te
} // namespace asc
