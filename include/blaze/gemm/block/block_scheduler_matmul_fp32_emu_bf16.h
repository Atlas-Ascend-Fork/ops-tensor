/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_scheduler_matmul_fp32_emu_bf16.h
 * \brief Work-unit decode of the FP32-emulated BF16x9 matmul. Every fixed
 *        quantity (tile geometry and counts, K split, chunk schedule, tails,
 *        workspace strides and region bases) is precomputed by the host tiling
 *        and handed in as individual params; this scheduler owns what only the
 *        running core can decide: from the core's unit index, where each round
 *        reads from and writes to. Two accessors:
 *          GetBlockShape<P>(u)            extents of unit u of phase P
 *          GetBlockCoord<P>(u, round)     addresses of round `round` of unit u
 *        The kernel loops the units of a phase with a stride of the active rank
 *        count (AIC: GetBlockNum(); AIV lanes of the MIX_AIC_1_2 launch:
 *        2*GetBlockNum()). The three phases run serially (split -> SyncAll ->
 *        gemm -> SyncAll -> merge), so every phase covers the whole problem:
 *          split units  (AIV): mCnt*kCnt A tiles + kCnt*nCnt B tiles,
 *                            A tiles first (order mTile*kCnt+kSeg), then B
 *                            (order kSeg*nCnt+nTile).
 *          gemm units   (AIC): mCnt*nCnt*gCnt (tile, group) units, unit = t*gCnt + g,
 *                            rounds = the group's kL1 segments.
 *          merge units  (AIV): mCnt*nCnt*MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE (tile, strip) units.
 *        The on-chip budgets of the tile geometry are listed in
 *        block_mmad_matmul_fp32_emu_bf16x9.h.
 */

#pragma once

#include "blaze/gemm/utils/common_utils.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Block {

template <class ProblemShape_>
class BlockSchedulerMatmulFp32EmuBf16 {
public:
    using ProblemShape = ProblemShape_;

    // Host-precomputed params (fixed for the whole launch).
    struct Params {
        // Tile geometry.
        uint32_t baseM{0}; // output tile M edge
        uint32_t baseN{0}; // output tile N edge
        uint32_t kL1{0};   // K per L1 segment (one GM -> L1 load) = baseK * stepK
        // Tile counts and tails.
        uint32_t mCnt{0};  // output tiles along M = ceil(M/baseM)
        uint32_t nCnt{0};  // output tiles along N = ceil(N/baseN)
        uint32_t kCnt{0};  // K segments = ceil(K/kL1)
        uint32_t mTail{0}; // rows of the last M tile (baseM when M divides)
        uint32_t nTail{0}; // columns of the last N tile (baseN when N divides)
        uint32_t kTail{0}; // K of the last segment (kL1 when K divides)
        // K split and the L0C chunk schedule.
        uint32_t kLen{0};          // kL1 segments per K group
        uint32_t kLastLen{0};      // kL1 segments of the last K group
        uint32_t gCnt{0};          // K groups
        uint32_t accCnt{1};        // interleaved GM accumulator chains per (bucket, group, tile)
        uint32_t chunkSegs{0};     // kL1 segments per L0C chunk (clamped to kLen)
        uint32_t lastChunkSegs{0}; // kL1 segments per L0C chunk of the last group
        // Workspace strides (element units: component region bf16, accumulator region fp32).
        uint64_t teA{0};            // elements per A component tile = baseM*kL1
        uint64_t teB{0};            // elements per B component tile = kL1*baseN
        uint64_t teC{0};            // elements per acc tile = baseM*baseN
        uint64_t gSpan{0};          // fp32 elements per (chain, group) = mCnt*nCnt*teC
        uint64_t chainSpan{0};      // fp32 elements per chain = gCnt*gSpan
        uint64_t compStrideA{0};    // bf16 elements between A components = mCnt*kCnt*teA
        uint64_t compStrideB{0};    // bf16 elements between B components = kCnt*nCnt*teB
        uint64_t stripRows{0};      // rows of one merge strip = baseM/MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE
        uint64_t stripElems{0};     // fp32 elements per merge strip = stripRows*baseN
        uint32_t lastStrip0Rows{0}; // rows of the last M tile's first strip
        uint32_t lastStrip1Rows{0}; // rows of the last M tile's second strip (0 when the tile is <= stripRows)
        // Workspace region bases (component 0).
        uint64_t offA0{0};  // A component 0 region base (bf16)
        uint64_t offB0{0};  // B component 0 region base (bf16)
                            // Source storage order: the split units read the user's matrices as stored.
        bool transA{false}; // x stored (k, m)
        bool transB{false}; // w stored (n, k)
    };

    __aicore__ inline BlockSchedulerMatmulFp32EmuBf16(const ProblemShape& shape, const Params& params) : p_(params)
    {
        m_ = static_cast<uint32_t>(asc::te::get<MNK_M>(shape));
        n_ = static_cast<uint32_t>(asc::te::get<MNK_N>(shape));
        k_ = static_cast<uint32_t>(asc::te::get<MNK_K>(shape));
    }

    // Extents of work unit u of phase P (element order: kernel_matmul_fp32_emu_bf16.h).
    template <MatmulFp32EmuBf16Phase P>
    __aicore__ inline auto GetBlockShape(uint64_t u) const
    {
        if constexpr (P == MatmulFp32EmuBf16Phase::SPLIT) {
            const bool isA = u < static_cast<uint64_t>(p_.mCnt) * p_.kCnt;
            // A units: tile (mTile, kSeg) = (q / kCnt, q % kCnt);
            // B units: tile (kSeg, nTile) = (q / nCnt, q % nCnt).
            const uint64_t q = isA ? u : u - static_cast<uint64_t>(p_.mCnt) * p_.kCnt;
            const uint32_t kSeg = static_cast<uint32_t>(isA ? q % p_.kCnt : q / p_.nCnt);
            const uint32_t mnTile = static_cast<uint32_t>(isA ? q / p_.kCnt : q % p_.nCnt);
            const uint32_t kLen = (kSeg == p_.kCnt - 1U) ? p_.kTail : p_.kL1;
            // Valid storage rows and elements per row of the tile: x is read
            // over its (M, K) extents, w over its (K, N) extents; the storage
            // order picks which extent is the row count.
            uint32_t rows;
            uint32_t cols;
            uint32_t fullRows;
            uint32_t dstW;
            if (isA) {
                const uint32_t mLen = (mnTile == p_.mCnt - 1U) ? p_.mTail : p_.baseM;
                rows = p_.transA ? kLen : mLen;
                cols = p_.transA ? mLen : kLen;
                fullRows = p_.transA ? p_.kL1 : p_.baseM;
                dstW = p_.transA ? p_.baseM : p_.kL1;
            } else {
                const uint32_t nLen = (mnTile == p_.nCnt - 1U) ? p_.nTail : p_.baseN;
                rows = p_.transB ? nLen : kLen;
                cols = p_.transB ? kLen : nLen;
                fullRows = p_.transB ? p_.baseN : p_.kL1;
                dstW = p_.transB ? p_.kL1 : p_.baseN;
            }
            return AscendC::Std::make_tuple(isA, rows, cols, fullRows, dstW, isA ? p_.teA : p_.teB);
        } else if constexpr (P == MatmulFp32EmuBf16Phase::GEMM) {
            const bool lastGroup = (u % p_.gCnt == p_.gCnt - 1U);
            return AscendC::Std::make_tuple(lastGroup ? p_.kLastLen : p_.kLen,
                                            lastGroup ? p_.lastChunkSegs : p_.chunkSegs);
        } else {
            const uint32_t tile = static_cast<uint32_t>(u / MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE);
            const uint32_t strip = static_cast<uint32_t>(u % MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE);
            uint32_t rows = static_cast<uint32_t>(p_.stripRows);
            // The M tail applies to every tile of the last M tile row.
            if (tile / p_.nCnt == p_.mCnt - 1U) {
                rows = (strip == 0U) ? p_.lastStrip0Rows : p_.lastStrip1Rows;
            }
            const uint32_t cols = (tile % p_.nCnt == p_.nCnt - 1U) ? p_.nTail : p_.baseN;
            return AscendC::Std::make_tuple(rows, cols);
        }
    }

    // Addresses of round `round` of work unit u of phase P: where the round
    // reads from and where it writes to (element order: kernel_matmul_fp32_emu_bf16.h).
    template <MatmulFp32EmuBf16Phase P>
    __aicore__ inline auto GetBlockCoord(uint64_t u, uint32_t round = 0U) const
    {
        if constexpr (P == MatmulFp32EmuBf16Phase::SPLIT) {
            const bool isA = u < static_cast<uint64_t>(p_.mCnt) * p_.kCnt;
            const uint64_t q = isA ? u : u - static_cast<uint64_t>(p_.mCnt) * p_.kCnt;
            const uint32_t kSeg = static_cast<uint32_t>(isA ? q % p_.kCnt : q / p_.nCnt);
            const uint32_t mnTile = static_cast<uint32_t>(isA ? q / p_.kCnt : q % p_.nCnt);
            uint64_t srcOff;
            uint32_t gmStride;
            uint64_t wsBase;
            uint64_t compStride;
            if (isA) {
                // x stored (m, k) / (k, m): tile origin at (mTile*baseM, kSeg*kL1).
                srcOff = p_.transA ? static_cast<uint64_t>(kSeg) * p_.kL1 * m_ + mnTile * p_.baseM :
                                     static_cast<uint64_t>(mnTile) * p_.baseM * k_ + kSeg * p_.kL1;
                gmStride = p_.transA ? m_ : k_;
                // Workspace tile order mTile*kCnt + kSeg.
                wsBase = p_.offA0 + q * p_.teA;
                compStride = p_.compStrideA;
            } else {
                // w stored (k, n) / (n, k): tile origin at (kSeg*kL1, nTile*baseN).
                srcOff = p_.transB ? static_cast<uint64_t>(mnTile) * p_.baseN * k_ + kSeg * p_.kL1 :
                                     static_cast<uint64_t>(kSeg) * p_.kL1 * n_ + mnTile * p_.baseN;
                gmStride = p_.transB ? k_ : n_;
                // Workspace tile order kSeg*nCnt + nTile.
                wsBase = p_.offB0 + q * p_.teB;
                compStride = p_.compStrideB;
            }
            return AscendC::Std::make_tuple(srcOff, gmStride, wsBase, compStride);
        } else if constexpr (P == MatmulFp32EmuBf16Phase::GEMM) {
            const uint32_t g = static_cast<uint32_t>(u % p_.gCnt);
            const uint32_t t = static_cast<uint32_t>(u / p_.gCnt);
            const uint32_t chunkSegs = (g == p_.gCnt - 1U) ? p_.lastChunkSegs : p_.chunkSegs;
            const uint32_t chunk = round / chunkSegs;
            const uint32_t kSeg = g * p_.kLen + round;
            const uint32_t nTailLen = (t % p_.nCnt == p_.nCnt - 1U) ? p_.nTail : p_.baseN;
            return AscendC::Std::make_tuple(
                // A tile (mTile, kSeg), B tile (kSeg, nTile) of the workspace (same tile order as SPLIT).
                p_.offA0 + (static_cast<uint64_t>(t / p_.nCnt) * p_.kCnt + kSeg) * p_.teA,
                p_.offB0 + (static_cast<uint64_t>(kSeg) * p_.nCnt + t % p_.nCnt) * p_.teB,
                // acc[j][chunk % accCnt][g][t]: the chunk's chain, relative to the bucket j base.
                static_cast<uint64_t>(chunk % p_.accCnt) * p_.chainSpan + static_cast<uint64_t>(g) * p_.gSpan +
                    static_cast<uint64_t>(t) * p_.teC,
                // The bias is seeded into acc0 of the group-0 first chunk's first segment only.
                (t % p_.nCnt) * p_.baseN, (g == 0U && chunk == 0U) ? nTailLen : 0U);
        } else {
            const uint32_t tile = static_cast<uint32_t>(u / MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE);
            const uint32_t strip = static_cast<uint32_t>(u % MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE);
            return AscendC::Std::make_tuple(
                // Output strip origin (mTile*baseM + strip*stripRows, nTile*baseN).
                (static_cast<uint64_t>((tile / p_.nCnt) * p_.baseM) + strip * p_.stripRows) * n_ +
                    (tile % p_.nCnt) * p_.baseN,
                n_, static_cast<uint64_t>(tile) * p_.teC + strip * p_.stripElems);
        }
    }

private:
    Params p_;      // host-precomputed params
    uint32_t m_{0}; // problem M
    uint32_t n_{0}; // problem N
    uint32_t k_{0}; // problem K
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
