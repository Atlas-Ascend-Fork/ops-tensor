/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_epilogue_rotate_quant.h
 * \brief
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#if !defined(ASC_DEVKIT_VERSION_NUM) && __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/utils/buffer_manager.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/epilogue/fusion/default_fusion_op.h"
#include "tensor_api/tensor.h"
#include "blaze/epilogue/tile/compute.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_,
          typename FusionOp_ = Fusion::DefaultFusion<DataTypeOut_, DataTypeIn_>, bool EnableLevel0_ = false>
class BlockEpilogueRotateQuant {
public:
    using DataTypeIn = DataTypeIn_;
    using DataTypeOut = DataTypeOut_;
    using DataTypeScale = DataTypeScale_;
    using FusionOp = FusionOp_;
    static constexpr bool ENABLE_LEVEL0 = EnableLevel0_;

    // The dual-level kernel reserves this complete MX workspace in each AIV.
    // FP32 level0 scales are placed after this region.
    static constexpr uint32_t NORMALIZED_COLS = 512;
    static constexpr uint32_t MAX_NORMALIZED_ROWS = 32;
    static constexpr uint32_t NORMALIZED_WORKSPACE_BYTES = 54 * 1024;
    static_assert(AscendC::IsSameType<DataTypeIn, bfloat16_t>::value,
                  "BlockEpilogueRotateQuant requires BF16 input from Fixpipe.");
    static constexpr bool IS_HIF4 = Gemm::IsHif4<DataTypeOut>();
    static_assert(sizeof(DataTypeScale) == (IS_HIF4 ? sizeof(uint32_t) : sizeof(uint8_t)),
                  "RotateQuant requires four-byte HiF4 scales or one-byte MX scales.");
    static_assert(!EnableLevel0_ || !IS_HIF4, "Level0 requires MX output.");

    static_assert(IS_HIF4 || AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value ||
                      AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<DataTypeOut, fp8_e5m2_t>::value,
                  "BlockEpilogueRotateQuant requires HiF4 or MX FP4/FP8 output.");

    using BlockShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Te::Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

private:
    struct MxParams {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
        AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t> problemShape{};
        bfloat16_t alpha{0};
        bool needClamp{false};
        int64_t axis{0};
        int64_t roundMode{0};
        int64_t scaleAlg{0};
        float dstTypeMax{0.0f};
        float invDstTypeMax{0.0f};
        uint32_t ubDB{1};
        bool splitM{false};
    };

    struct Level0Params {
        GM_ADDR scaleGmAddr{nullptr};
        int64_t scalesPerRow{0};
        uint32_t tileRows{0};
        uint32_t rotK{0};
        uint32_t workspaceBase{0}; // Byte offset of the private workspace within this AIV's UB.
        uint32_t inputPitch{0};    // BF16 elements between rows in a Fixpipe slot.
        uint32_t collectUbOffset{0};
        uint32_t level0ScaleUbOffset{0};
        bfloat16_t alpha{0};
        bool needClamp{false};
        uint32_t workspaceStride{0};
        bool rqPanels{false}; // Consume a complete folded RQ panel per callback.
    };

    struct DualLevelParams {
        MxParams mx{};
        Level0Params level0{};
    };

public:
    using Params = AscendC::Std::conditional_t<EnableLevel0_, DualLevelParams, MxParams>;

    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    __aicore__ inline BlockEpilogueRotateQuant();
    __aicore__ inline ~BlockEpilogueRotateQuant();
    __aicore__ inline void Init(Params const& params);
    __aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
    __aicore__ inline void operator()(const BlockShape& blockShape, const BlockCoord& blockCoord);

private:
    __aicore__ inline void ConsumeGroupTailBlock(int64_t row, int64_t col, uint32_t width)
    {
        static_assert(EnableLevel0_, "A group tail block requires Level0 quantization.");
        // Mainline Fixpipe sends a one-row MMAD to AIV0. Both AIVs acknowledge every K-wide slice.
        const uint32_t localRows = AscendC::GetSubBlockIdx() == 0 ? 1U : 0U;
        RunLevel0Tile({row, col, localRows, width});
    }

    __aicore__ inline void ClampNormalizedInput(uint32_t rows, const Level0Params& level0);

    // Original matrix coordinates for this AIV's quantization tile.
    struct RotateQuantTileContext {
        int64_t mStart;
        int64_t nStart;
        uint32_t rows;
        uint32_t validCols;
        bool contiguousBlocks{false};
    };

    struct FoldedTileContext {
        int64_t firstElement;
        uint32_t width;
        uint32_t rows; // Number of normalized blocks.
    };

    __aicore__ inline void ConfigureMx(const MxParams& params);
    __aicore__ inline void RunLevel0Tile(const RotateQuantTileContext& tile);
    template <typename TileContext>
    __aicore__ inline void ProcessLevel0Banks(const TileContext& tile, const Gemm::BufferSlot& input);
    __aicore__ inline void CollectLevel0Panels(const RotateQuantTileContext& tile, const Gemm::BufferSlot& firstInput,
                                               const Gemm::BufferSlot& firstBank);
    __aicore__ inline void CollectLevel0Panels(const FoldedTileContext& tile, const Gemm::BufferSlot& input,
                                               const Gemm::BufferSlot& firstBank);
    __aicore__ inline void PrepareLevel0Tile(const RotateQuantTileContext& tile, const Gemm::BufferSlot& bank);
    __aicore__ inline void FinishLevel0Tile(const RotateQuantTileContext& tile, const Gemm::BufferSlot& bank);
    __aicore__ inline void ConsumeFolded(int64_t firstElement, uint32_t halfRows);

    __aicore__ inline RotateQuantTileContext GetLevel0Tile(const RotateQuantTileContext& tile, uint32_t row) const
    {
        return {tile.mStart + row, tile.nStart, Gemm::Min(tile.rows - row, MAX_NORMALIZED_ROWS), tile.validCols};
    }

    __aicore__ inline RotateQuantTileContext GetLevel0Tile(const FoldedTileContext& tile, uint32_t row) const
    {
        const int64_t pos = tile.firstElement + row * tile.width;
        return {pos / shape_.n, pos % shape_.n, Gemm::Min(tile.rows - row, MAX_NORMALIZED_ROWS), tile.width,
                tile.width == NORMALIZED_COLS};
    }

    __aicore__ inline void StoreLevel0Scale(const RotateQuantTileContext& tile, const Level0Params& level0);
    __aicore__ inline void ComputeNormalizedTile(const RotateQuantTileContext& tile);
    __aicore__ inline void StoreNormalizedTile(const RotateQuantTileContext& tile);

    __aicore__ inline static constexpr uint32_t WorkspaceBytes(uint32_t maxRows)
    {
        if constexpr (IS_HIF4) {
            return HIF4_WORKSPACE_BYTES;
        }
        return (SCALE_BLOCK_UB_OFFSET + maxRows * SCALE_STORE_STRIDE + SCALE_STORE_STRIDE - 1) / SCALE_STORE_STRIDE *
               SCALE_STORE_STRIDE;
    }

    __aicore__ inline Gemm::BufferSlot WaitForFixpipe() const;
    __aicore__ inline void AcknowledgeFixpipe(const Gemm::BufferSlot& input);
    static constexpr uint32_t WORKSPACE_COUNT = 2;
    static constexpr uint32_t DOUBLE_BUFFER_SLOTS = Gemm::DOUBLE_BUFFER_COUNT;
    static constexpr int64_t AIVS_PER_SPLIT_M_TILE = 2;
    static constexpr int64_t MODE_RINT = 4;
    static constexpr int64_t MODE_ROUND = 0;
    static constexpr int64_t MODE_FLOOR = 1;

    static constexpr int32_t GROUP_SIZE = 32;
    static constexpr int32_t MN_SIZE = 16 * 1024;
    static constexpr int32_t EMAX_SIZE = MN_SIZE / GROUP_SIZE; // One maximum per MX group.
    // All buffer offsets are relative to this instance's workspace base.
    static constexpr uint32_t X_UB_OFFSET = 0;
    static constexpr uint32_t Y_UB_OFFSET = X_UB_OFFSET + MN_SIZE * sizeof(bfloat16_t);
    static constexpr uint32_t LIMIT_UB_OFFSET = Y_UB_OFFSET + MN_SIZE * sizeof(int8_t);
    static constexpr uint32_t MAX_EXP_UB_OFFSET = LIMIT_UB_OFFSET + EMAX_SIZE * sizeof(bfloat16_t);
    static constexpr uint32_t RECIPROCAL_UB_OFFSET = MAX_EXP_UB_OFFSET + EMAX_SIZE * sizeof(uint16_t);
    static constexpr uint32_t SCALE_UB_OFFSET = RECIPROCAL_UB_OFFSET + EMAX_SIZE * sizeof(uint16_t);
    static constexpr uint32_t SCALE_BLOCK_UB_OFFSET = SCALE_UB_OFFSET + EMAX_SIZE * sizeof(int8_t);

    static constexpr float FP4_E2M1_MAX_VALUE = 6.0f;
    static constexpr float FP4_DYNAMIC_SCALE_ALT_MAX = 7.0f;
    static constexpr float FP8_E4M3FN_MAX_VALUE = 448.0f;
    static constexpr float FP8_E5M2_MAX_VALUE = 57344.0f;
    static constexpr uint32_t FP4_ELEMENTS_PER_BYTE = 2;
    static constexpr int64_t SCALE_ALG_OCP = 0;
    static constexpr int64_t SCALE_ALG_PER_CHANNEL = 1;
    static constexpr int64_t SCALE_ALG_UNBIASED = 1;
    static constexpr float HIF4_E1P8_THRESH_MSE_FIRST = 4.0f;
    static constexpr float HIF4_E1P16_THRESH_MSE_FIRST = 2.0f;
    static constexpr float HIF4_E1P8_THRESH_UNBIASED = 3.75f;
    static constexpr float HIF4_E1P16_THRESH_UNBIASED = 1.875f;
    static constexpr uint32_t SCALE_STORE_STRIDE = AscendC::ONE_BLK_SIZE;
    static constexpr uint32_t MX_READ_GUARD_BYTES = 512;

    static_assert(MAX_NORMALIZED_ROWS * NORMALIZED_COLS <= MN_SIZE,
                  "Normalized tiles must fit the existing MX input buffer.");
    static_assert(MAX_NORMALIZED_ROWS * (NORMALIZED_COLS / GROUP_SIZE) <= EMAX_SIZE,
                  "Normalized tiles must fit the existing MX scale buffers.");
    static_assert(SCALE_BLOCK_UB_OFFSET + MAX_NORMALIZED_ROWS * SCALE_STORE_STRIDE + MX_READ_GUARD_BYTES <=
                      NORMALIZED_WORKSPACE_BYTES,
                  "Reserve scale rows and a readable vector guard inside the MX workspace.");

    static constexpr uint16_t FP4_E2M1_MAX_EXP = 0x0100;
    static constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400;
    static constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780;
    static constexpr uint16_t ADD_VALUE_FOR_BF16_MAN1 = 0x003f;
    static constexpr uint16_t ADD_VALUE_FOR_BF16_MAN2 = 0x001f;

    __aicore__ inline void InitGlobalBuffer(MxParams const& params);
    __aicore__ inline void InitProblemShape(const ProblemShape& problemShape);
    __aicore__ inline void InitQuantParams(bfloat16_t alpha, bool needClamp, int64_t axis, int64_t roundMode,
                                           int64_t scaleAlg, float dstTypeMax, float invDstTypeMax);
    __aicore__ inline void CopyUbToGm(__gm__ int8_t* dst, uint32_t srcUbOffset, uint16_t rows, uint32_t columns,
                                      uint32_t srcRowPitch, uint32_t dstRowPitch);
    __aicore__ inline void CopyOutputFromUbToGm(uint64_t offset, uint16_t blockCount, uint32_t dataSize,
                                                uint32_t dstStride);
    __aicore__ inline void CopyScaleFromUbToGm(uint64_t offset, uint32_t srcUbOffset, uint16_t blockCount,
                                               uint32_t dataSize, uint32_t dstStride, uint32_t srcStride);
    __aicore__ inline void CopyPadScaleFromUbToGm(uint64_t offset, uint32_t nKRatio, uint32_t nkIdx, uint32_t blkM);

    __aicore__ inline void ComputeMxQuant(uint32_t totalDataInUB);
    __aicore__ inline void ClearScaleBlock(uint32_t blkM);
    __aicore__ inline void ComputeTransLayout(uint16_t mSize, uint16_t scaleBlockN);
    __aicore__ inline void TransFp4Output(uint16_t mSize, uint16_t kSize);
    __aicore__ inline void PadScale(uint32_t nKRatio, uint32_t nkIdx, uint32_t blkM);

    __aicore__ inline void QuantizeRqTile(uint64_t offset, int64_t rows, int64_t k);
    __aicore__ inline void StoreRqTile(uint64_t offset, int64_t rows, int64_t k);

    // Fixpipe receive slots and private Level0 banks use distinct AIV lock IDs.
    __aicore__ inline Gemm::BufferSlot GetInputSlot(uint32_t index) const
    {
        return {index * ubSlotBytes_, static_cast<uint8_t>(index)};
    }

    __aicore__ inline Gemm::BufferSlot GetLevel0Bank(uint32_t index) const
    {
        return {level0_.workspaceBase + index * level0_.workspaceStride,
                static_cast<uint8_t>(DOUBLE_BUFFER_SLOTS + index)};
    }

    static constexpr uint32_t GROUPS_PER_BLOCK = NORMALIZED_COLS / GROUP_SIZE;
    static constexpr uint32_t VECTOR_ELEMENTS = 128;
    // A deinterleaving load fills two BF16 registers with one clamp limit per MX group.
    static constexpr uint32_t CLAMP_ELEMENTS_PER_ITERATION = 2 * VECTOR_ELEMENTS;
    static constexpr uint32_t CLAMP_GROUPS_PER_ITERATION = CLAMP_ELEMENTS_PER_ITERATION / GROUP_SIZE;
    static constexpr uint32_t SCALE_ROW_BYTES = AscendC::ONE_BLK_SIZE;
    static constexpr int16_t BF16_MANTISSA_BITS = 7;
    static constexpr int16_t FP32_MANTISSA_BITS = 23;
    static constexpr int32_t EXPONENT_BIAS = 127; // Shared by BF16 and FP32.
    static constexpr uint16_t BF16_SIGN_MASK = 0x8000;
    static constexpr uint16_t ABS_MASK = 0x7fff;
    static constexpr uint16_t BF16_INF = 0x7f80;
    static constexpr uint16_t BF16_ONE_BITS = EXPONENT_BIAS << BF16_MANTISSA_BITS;
    static constexpr uint32_t FP32_INF_BITS = 0x7f800000U;
    static constexpr uint32_t FP32_FRACTION_MASK = (1U << FP32_MANTISSA_BITS) - 1;
    static constexpr uint32_t E8M0_NAN_CODE = 0xffU;
    static constexpr uint32_t E8M0_MAX_FINITE_CODE = E8M0_NAN_CODE - 1;
    static constexpr uint32_t BF16_NAN_INVERSE_BITS = 0x7f81U;
    // Subtract the E8M0 exponent from twice the bias to encode its reciprocal in BF16.
    static constexpr uint32_t BF16_INVERSE_BIAS_BITS = (2U * EXPONENT_BIAS) << BF16_MANTISSA_BITS;

    // FP8 Level0 uses exact division for a row containing 0 < |x| < 2^-32, or with finite amax >= 2^33.
    // Both bounds are powers of two, so their bit patterns contain only the biased exponent.
    static constexpr int32_t REGULAR_MIN_INPUT_EXPONENT = -32;
    static constexpr int32_t EXACT_MIN_AMAX_EXPONENT = 33;
    static constexpr uint16_t BF16_MIN_REGULAR_INPUT_BITS = static_cast<uint32_t>(EXPONENT_BIAS +
                                                                                  REGULAR_MIN_INPUT_EXPONENT)
                                                            << BF16_MANTISSA_BITS;
    static constexpr uint32_t FP32_MIN_EXACT_AMAX_BITS = static_cast<uint32_t>(EXPONENT_BIAS + EXACT_MIN_AMAX_EXPONENT)
                                                         << FP32_MANTISSA_BITS;
    static __simd_vf__ inline void PadScaleVf(__ubuf__ int8_t* scaleAddr, __ubuf__ int8_t* scaleBlkAddr,
                                              uint32_t nKRatio, uint16_t firstNum, uint16_t lastNum,
                                              uint16_t rowLoopNum);
    static __simd_vf__ inline void ZeroNormalizedPaddingVf(__ubuf__ uint8_t* scaleBlkAddr, uint16_t rows,
                                                           uint16_t paddingColumn);
    static __simd_callee__ inline void DataCopyByCount(__ubuf__ int8_t* dstAddr, __ubuf__ int8_t* srcAddr,
                                                       uint32_t count);

    // A single Fixpipe slot covers 16K BF16 values. The scale packer reads 256 groups per register pass.
    static constexpr uint32_t HIF4_GROUP_SIZE = 64;
    static constexpr uint32_t HIF4_GROUPS = MN_SIZE / HIF4_GROUP_SIZE;
    static constexpr uint32_t HIF4_SCALE_BYTES = sizeof(uint32_t);
    static constexpr int64_t HIF4_ROTATION_K_64 = 64;
    static constexpr int64_t HIF4_ROTATION_K_128 = 128;
    static constexpr int64_t HIF4_ROTATION_K_256 = 256;
    static constexpr uint32_t HIF4_E8 = X_UB_OFFSET + MN_SIZE * sizeof(bfloat16_t);
    static constexpr uint32_t HIF4_E1P8 = HIF4_E8 + HIF4_GROUPS * sizeof(uint16_t);
    static constexpr uint32_t HIF4_E1P16 = HIF4_E1P8 + HIF4_GROUPS * sizeof(uint32_t);
    static constexpr uint32_t HIF4_MAX4 = HIF4_E1P16 + HIF4_GROUPS * sizeof(uint16_t);
    static constexpr uint32_t HIF4_MAX8 = HIF4_MAX4 + MN_SIZE / 4 * sizeof(bfloat16_t);
    static constexpr uint32_t HIF4_TMP = HIF4_MAX8 + MN_SIZE / 8 * sizeof(bfloat16_t);
    static constexpr uint32_t HIF4_Y = HIF4_TMP + MN_SIZE / 2 * sizeof(bfloat16_t);
    static constexpr uint32_t HIF4_SCALE = HIF4_Y + MN_SIZE / 2;
    static constexpr uint32_t HIF4_WORKSPACE_BYTES = HIF4_SCALE + HIF4_GROUPS * HIF4_SCALE_BYTES;
    static_assert(HIF4_GROUPS == 256 && HIF4_WORKSPACE_BYTES == 72704, "HiF4 Host/epilogue workspace mismatch");

    // The host pass does not provide the Reg types used by these members.
#ifdef __NPU_ARCH__
    // CANN 9.2 does not declare the E6M2 scale type or the required Reg conversions.
#if !defined(ASC_DEVKIT_VERSION_NUM) || ASC_DEVKIT_VERSION_NUM < 90300000
    static_assert(!IS_HIF4, "RotateQuant HiF4 requires SDK support for E6M2 Cast and ReciprocalCast.");
#else
    using Hif4MainScaleCode = AscendC::Std::conditional_t<IS_HIF4, fp8_e6m2_t, void>;

    static constexpr uint32_t HIF4_VECTOR_BYTES = 256; // One register in the scale packing sequence.
    static_assert(X_UB_OFFSET + HIF4_GROUPS * SCALE_STORE_STRIDE <= HIF4_E8,
                  "Aligned scale rows must fit the consumed input buffer.");
    static_assert(HIF4_MAX4 + HIF4_GROUPS * HIF4_SCALE_BYTES + HIF4_VECTOR_BYTES <= HIF4_MAX8,
                  "Packed scales and vector read-ahead must fit the consumed MAX4 buffer.");
    static constexpr uint32_t HIF4_BF16_LANES = HIF4_VECTOR_BYTES / sizeof(bfloat16_t);
    static constexpr uint32_t HIF4_SUBGROUP_SIZE = 8;
    static constexpr uint32_t HIF4_MICROGROUP_SIZE = 4;
    static constexpr uint32_t HIF4_SUBGROUPS_PER_GROUP = HIF4_GROUP_SIZE / HIF4_SUBGROUP_SIZE;
    static constexpr uint32_t HIF4_MICROGROUPS_PER_GROUP = HIF4_GROUP_SIZE / HIF4_MICROGROUP_SIZE;
    static constexpr uint32_t HIF4_MAX8_GROUPS_PER_LOOP = HIF4_BF16_LANES / HIF4_SUBGROUPS_PER_GROUP;
    static constexpr uint32_t HIF4_MAX4_GROUPS_PER_LOOP = HIF4_BF16_LANES / HIF4_MICROGROUPS_PER_GROUP;
    static constexpr uint32_t HIF4_E1P16_BYTES_PER_LOOP = HIF4_BF16_LANES / 8; // One bit per microgroup lane.
    static constexpr uint32_t HIF4_PAIR_LOAD_STEP = HIF4_VECTOR_BYTES / sizeof(float) * 2;
    static constexpr uint32_t HIF4_PACKED_STORE_STEP = HIF4_VECTOR_BYTES / sizeof(int32_t) / 4;
    static constexpr uint32_t HIF4_SCALE_LOAD_STEP = HIF4_VECTOR_BYTES / sizeof(float);
    static constexpr uint32_t HIF4_E8_STEP = HIF4_VECTOR_BYTES * 2;

    template <typename T>
    __aicore__ inline auto Hif4Ub(uint32_t offset) const
    {
        return asc::te::make_mem_ptr<asc::te::location::ub, T>(ubBaseOffset_ + offset).get();
    }

    __aicore__ inline void ClearHif4Bytes(uint32_t offset, uint32_t bytes)
    {
        auto layout = Gemm::MakeNDExtLayout<int8_t>(1, bytes, bytes);
        auto tensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + offset),
                                           layout);
        Gemm::Tile::FillUb<int8_t>::FillWithValue(tensor, 0);
    }

    static __simd_vf__ inline void AlignHif4ScaleRows(__ubuf__ int8_t* packed, __ubuf__ int8_t* aligned, uint16_t rows,
                                                      uint32_t rowBytes)
    {
        for (uint16_t row = 0; row < rows; ++row) {
            DataCopyByCount(aligned + row * SCALE_STORE_STRIDE, packed + row * rowBytes, rowBytes);
        }
    }

    __aicore__ inline void QuantizeHif4Tile(int64_t rows, int64_t k)
    {
        static_assert(HIF4_WORKSPACE_BYTES <= AscendC::TOTAL_UB_SIZE, "HiF4 workspace must fit the UB");
        static_assert(asc::te::get_vf_len() == HIF4_VECTOR_BYTES,
                      "HiF4 scale packing requires 256-byte vector registers");
        const bool validK = k == HIF4_ROTATION_K_64 || k == HIF4_ROTATION_K_128 || k == HIF4_ROTATION_K_256;
        const bool valid = validK && rows > 0 && rows <= MN_SIZE / k;
        ASCENDC_ASSERT(valid, { KERNEL_LOG(KERNEL_ERROR, "Invalid RotateQuant HiF4 tile"); });
        const uint32_t elements = static_cast<uint32_t>(rows * k);
        const uint32_t groups = elements / HIF4_GROUP_SIZE;
        const uint16_t max8Loops = Gemm::CeilDiv<uint32_t>(groups, HIF4_MAX8_GROUPS_PER_LOOP);
        const uint32_t paddedGroups = max8Loops * HIF4_MAX8_GROUPS_PER_LOOP;
        const uint16_t max4Loops = paddedGroups / HIF4_MAX4_GROUPS_PER_LOOP;
        const uint32_t padded = paddedGroups * HIF4_GROUP_SIZE;
        if (elements < padded) {
            ClearHif4Bytes(elements * sizeof(bfloat16_t), (padded - elements) * sizeof(bfloat16_t));
        }
        if (padded < MN_SIZE) {
            // The four-byte scale interleave loads whole registers, including inactive groups.
            ClearHif4Bytes(HIF4_E8, HIF4_MAX4 - HIF4_E8);
        }
        // TBMM and GMM select USE_API (CTRL[60] = 0) for the AIV epilogue.
        asc_vf_call<Hif4MaxPer4>(max4Loops, Hif4Ub<float>(X_UB_OFFSET), Hif4Ub<uint16_t>(HIF4_MAX4));
        asc_vf_call<Hif4MaxPer8>(max8Loops, Hif4Ub<uint16_t>(HIF4_MAX4), Hif4Ub<uint16_t>(HIF4_E8),
                                 Hif4Ub<uint16_t>(HIF4_MAX8));
        asc_vf_call<Hif4SubgroupScales>(max4Loops, Hif4Ub<uint16_t>(HIF4_MAX4), Hif4Ub<uint16_t>(HIF4_MAX8),
                                        Hif4Ub<uint16_t>(HIF4_E8), Hif4Ub<uint32_t>(HIF4_E1P8),
                                        Hif4Ub<uint8_t>(HIF4_E1P16), Hif4Ub<uint16_t>(HIF4_TMP),
                                        static_cast<int32_t>(scaleAlg_));
        // MAX4 is dead after SubgroupScales and provides vector read-ahead for unaligned scale rows.
        const bool strided = shape_.b > 1 && rows > 1;
        const uint32_t packedScale = strided ? HIF4_MAX4 : HIF4_SCALE;
        asc_vf_call<PackHif4Scales>(uint16_t{1}, Hif4Ub<uint8_t>(HIF4_E8), Hif4Ub<uint8_t>(HIF4_E1P8),
                                    Hif4Ub<uint8_t>(HIF4_E1P16), Hif4Ub<uint16_t>(packedScale));
        const uint16_t valueLoops = Gemm::CeilDiv<uint32_t>(groups, 2);
        asc_vf_call<PackHif4Values>(valueLoops, Hif4Ub<bfloat16_t>(X_UB_OFFSET), Hif4Ub<uint16_t>(HIF4_TMP),
                                    Hif4Ub<int32_t>(HIF4_Y));
        if (strided) {
            // Fixpipe input is consumed. Reuse its UB region for MTE3's 32-byte source row pitch.
            const uint32_t scaleRowBytes = k / HIF4_GROUP_SIZE * HIF4_SCALE_BYTES;
            asc_vf_call<AlignHif4ScaleRows>(Hif4Ub<int8_t>(packedScale), Hif4Ub<int8_t>(X_UB_OFFSET),
                                            static_cast<uint16_t>(rows), scaleRowBytes);
        }
    }

    __aicore__ inline void StoreHif4Tile(uint64_t offset, int64_t rows, int64_t k)
    {
        const uint32_t elements = static_cast<uint32_t>(rows * k);
        const uint32_t groups = elements / HIF4_GROUP_SIZE;
        const bool strided = shape_.b > 1 && rows > 1;
        const uint64_t start = offset * k;
        auto* y = cGlobal_ + start / 2;
        auto* scale = scaleGlobal_ + start / HIF4_GROUP_SIZE * HIF4_SCALE_BYTES;
        if (strided) {
            const uint32_t scaleRowBytes = k / HIF4_GROUP_SIZE * HIF4_SCALE_BYTES;
            CopyUbToGm(y, HIF4_Y, rows, k / 2, k / 2, shape_.n / 2);
            CopyUbToGm(scale, X_UB_OFFSET, rows, scaleRowBytes, SCALE_STORE_STRIDE,
                       shape_.n / HIF4_GROUP_SIZE * HIF4_SCALE_BYTES);
        } else {
            const uint32_t yBytes = elements / 2;
            const uint32_t scaleBytes = groups * HIF4_SCALE_BYTES;
            CopyUbToGm(y, HIF4_Y, 1, yBytes, yBytes, yBytes);
            CopyUbToGm(scale, HIF4_SCALE, 1, scaleBytes, scaleBytes, scaleBytes);
        }
    }

    static __simd_vf__ inline void Hif4MaxPer4(uint16_t regLoop, __ubuf__ float* xAddr1,
                                               __ubuf__ uint16_t* maxPer4BufAddr)
    {
        AscendC::Reg::RegTensor<bfloat16_t> vregIn1;
        AscendC::Reg::RegTensor<bfloat16_t> vregIn2;
        AscendC::Reg::RegTensor<bfloat16_t> vregIn3;
        AscendC::Reg::RegTensor<bfloat16_t> vregIn4;
        AscendC::Reg::RegTensor<bfloat16_t> vregMax1;
        AscendC::Reg::RegTensor<bfloat16_t> vregMax2;
        AscendC::Reg::RegTensor<bfloat16_t> vregOut;
        AscendC::Reg::RegTensor<uint16_t> expMaskBF16;
        AscendC::Reg::Duplicate(expMaskBF16, 0x7fff);
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint8_t>();
        for (uint16_t loopIdx = 0; loopIdx < regLoop; loopIdx++) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DINTLV_B32>(
                reinterpret_cast<AscendC::Reg::RegTensor<float>&>(vregIn1),
                reinterpret_cast<AscendC::Reg::RegTensor<float>&>(vregIn2), xAddr1, HIF4_PAIR_LOAD_STEP);
            AscendC::Reg::And(reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn1),
                              reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn1), expMaskBF16, maskAll);
            AscendC::Reg::And(reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn2),
                              reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn2), expMaskBF16, maskAll);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DINTLV_B32>(
                reinterpret_cast<AscendC::Reg::RegTensor<float>&>(vregIn3),
                reinterpret_cast<AscendC::Reg::RegTensor<float>&>(vregIn4), xAddr1, HIF4_PAIR_LOAD_STEP);
            AscendC::Reg::And(reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn3),
                              reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn3), expMaskBF16, maskAll);
            AscendC::Reg::And(reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn4),
                              reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregIn4), expMaskBF16, maskAll);
            AscendC::Reg::Max(vregMax1, vregIn1, vregIn2, maskAll);
            AscendC::Reg::Max(vregMax2, vregIn3, vregIn4, maskAll);
            AscendC::Reg::DeInterleave(vregMax1, vregMax2, vregMax1, vregMax2);
            AscendC::Reg::Max(vregOut, vregMax1, vregMax2, maskAll);
            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxPer4BufAddr, reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregOut), HIF4_BF16_LANES,
                maskAll);
        }
    }

    static __simd_vf__ inline void Hif4MaxPer8(uint16_t maxPer8RegLoop, __ubuf__ uint16_t* maxPer4BufReadAddr,
                                               __ubuf__ uint16_t* e8BufAddr, __ubuf__ uint16_t* maxPer8BufAddr)
    {
        AscendC::Reg::RegTensor<bfloat16_t> vreg0Maxper4;
        AscendC::Reg::RegTensor<bfloat16_t> vreg1Maxper4;
        AscendC::Reg::RegTensor<bfloat16_t> vreg0Maxper8;
        AscendC::Reg::RegTensor<bfloat16_t> vreg0Maxper64;
        AscendC::Reg::RegTensor<bfloat16_t> vreg1Maxper64;
        AscendC::Reg::RegTensor<uint16_t> vreg0E6m2;
        AscendC::Reg::RegTensor<uint16_t> vreg1E6m2;
        AscendC::Reg::RegTensor<uint16_t> vregBf16E6M2ScaleBias;
        AscendC::Reg::Duplicate(vregBf16E6M2ScaleBias, 0x3e12);
        AscendC::Reg::UnalignRegForStore ureg1;
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint8_t>();
        static constexpr AscendC::Reg::CastTrait castTraitE6M2 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        for (uint16_t loopIdx = 0; loopIdx < maxPer8RegLoop; loopIdx++) {
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DINTLV_B16>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper4),
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg1Maxper4), maxPer4BufReadAddr,
                HIF4_BF16_LANES * 2);
            AscendC::Reg::Max(vreg0Maxper8, vreg0Maxper4, vreg1Maxper4, maskAll);
            AscendC::Reg::Interleave(vreg0Maxper4, vreg1Maxper4, vreg0Maxper4, vreg1Maxper4);

            AscendC::Reg::ReduceMaxWithDataBlock<uint16_t>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper64),
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper4), maskAll);
            AscendC::Reg::ReduceMaxWithDataBlock<uint16_t>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg1Maxper64),
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg1Maxper4), maskAll);

            AscendC::Reg::Mul(vreg0Maxper64, vreg0Maxper64,
                              reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(vregBf16E6M2ScaleBias), maskAll);
            AscendC::Reg::Mul(vreg1Maxper64, vreg1Maxper64,
                              reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(vregBf16E6M2ScaleBias), maskAll);

            AscendC::Reg::Cast<Hif4MainScaleCode, bfloat16_t, castTraitE6M2>(
                reinterpret_cast<AscendC::Reg::RegTensor<Hif4MainScaleCode>&>(vreg0E6m2), vreg0Maxper64, maskAll);
            AscendC::Reg::Cast<Hif4MainScaleCode, bfloat16_t, castTraitE6M2>(
                reinterpret_cast<AscendC::Reg::RegTensor<Hif4MainScaleCode>&>(vreg1E6m2), vreg1Maxper64, maskAll);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxPer8BufAddr, reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper8), HIF4_BF16_LANES,
                maskAll);
            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(e8BufAddr, vreg0E6m2,
                                                                                              ureg1, 8);
            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(e8BufAddr, vreg1E6m2,
                                                                                              ureg1, 8);
        }
        AscendC::Reg::StoreUnAlignPost(e8BufAddr, ureg1, 0);
    }

    static __simd_vf__ inline void Hif4SubgroupScales(uint16_t regLoop, __ubuf__ uint16_t* maxPer4BufRead2Addr,
                                                      __ubuf__ uint16_t* maxPer8BufReadAddr,
                                                      __ubuf__ uint16_t* e8BufRead1Addr, __ubuf__ uint32_t* e1p8BufAddr,
                                                      __ubuf__ uint8_t* e1p16BufAddr, __ubuf__ uint16_t* tmpScaleAddr,
                                                      int32_t scaleAlg)
    {
        const float e1p8Thresh = (scaleAlg == SCALE_ALG_UNBIASED) ? HIF4_E1P8_THRESH_UNBIASED :
                                                                    HIF4_E1P8_THRESH_MSE_FIRST;
        const float e1p16Thresh = (scaleAlg == SCALE_ALG_UNBIASED) ? HIF4_E1P16_THRESH_UNBIASED :
                                                                     HIF4_E1P16_THRESH_MSE_FIRST;
        AscendC::Reg::RegTensor<bfloat16_t> vreg0Maxper4;
        AscendC::Reg::RegTensor<bfloat16_t> vreg0Maxper8;
        AscendC::Reg::RegTensor<bfloat16_t> vreg0Maxper64;
        AscendC::Reg::RegTensor<bfloat16_t> eaReciprocal;
        AscendC::Reg::RegTensor<bfloat16_t> vregTmpScale;

        float number1 = 1.0;
        AscendC::Reg::RegTensor<bfloat16_t> vregNum1;
        AscendC::Reg::Duplicate(vregNum1, number1);
        float numberhalf = 0.5;
        AscendC::Reg::RegTensor<bfloat16_t> vregNumhalf;
        AscendC::Reg::Duplicate(vregNumhalf, static_cast<bfloat16_t>(numberhalf));

        AscendC::Reg::MaskReg vb1E8Comp;
        AscendC::Reg::MaskReg vb1E16Comp;
        AscendC::Reg::UnalignRegForStore ureg1;
        static constexpr AscendC::Reg::CastTrait castTraitReciprocalCast = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};

        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint8_t>();
        for (uint16_t loopIdx = 0; loopIdx < regLoop; loopIdx++) {
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_E2B_B16>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper64), e8BufRead1Addr,
                HIF4_MAX4_GROUPS_PER_LOOP);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_US_B16>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper8), maxPer8BufReadAddr, 64);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg0Maxper4), maxPer4BufRead2Addr, 128);

            AscendC::Reg::ReciprocalCast<bfloat16_t, Hif4MainScaleCode, castTraitReciprocalCast>(
                eaReciprocal, reinterpret_cast<AscendC::Reg::RegTensor<Hif4MainScaleCode>&>(vreg0Maxper64), maskAll);
            AscendC::Reg::Mul(vreg0Maxper8, vreg0Maxper8, eaReciprocal, maskAll);
            AscendC::Reg::CompareScalar<bfloat16_t, AscendC::CMPMODE::GE>(vb1E8Comp, vreg0Maxper8, e1p8Thresh, maskAll);
            AscendC::Reg::Select(vreg0Maxper8, vregNumhalf, vregNum1, vb1E8Comp);
            AscendC::Reg::Mul(vreg0Maxper4, vreg0Maxper4, eaReciprocal, maskAll);
            AscendC::Reg::Mul(vreg0Maxper4, vreg0Maxper4, vreg0Maxper8, maskAll);
            AscendC::Reg::CompareScalar<bfloat16_t, AscendC::CMPMODE::GE>(vb1E16Comp, vreg0Maxper4, e1p16Thresh,
                                                                          maskAll);
            AscendC::Reg::Select(vreg0Maxper4, vregNumhalf, vregNum1, vb1E16Comp);
            AscendC::Reg::Mul(vreg0Maxper4, vreg0Maxper4, vreg0Maxper8, maskAll);
            AscendC::Reg::Mul(vregTmpScale, vreg0Maxper4, eaReciprocal, maskAll);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::StoreDist::DIST_INTLV_B16>(
                tmpScaleAddr + loopIdx * HIF4_VECTOR_BYTES,
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregTmpScale),
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregTmpScale), maskAll);

            AscendC::Reg::StoreUnAlign<uint32_t>(e1p8BufAddr, vb1E8Comp, ureg1);
            AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::MaskDist::DIST_PACK>(e1p16BufAddr, vb1E16Comp,
                                                                        HIF4_E1P16_BYTES_PER_LOOP);
        }
        AscendC::Reg::StoreUnAlignPost<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(e1p8BufAddr, ureg1, 0);
    }

    static __simd_vf__ inline void PackHif4Scales(uint16_t scaleRegLoop, __ubuf__ uint8_t* e8BufRead2Addr,
                                                  __ubuf__ uint8_t* e1p8BufReadAddr, __ubuf__ uint8_t* e1p16BufReadAddr,
                                                  __ubuf__ uint16_t* scaleAddr)
    {
        AscendC::Reg::RegTensor<uint8_t> vregE8;
        AscendC::Reg::RegTensor<uint8_t> vreg1E8;
        AscendC::Reg::RegTensor<uint8_t> vreg1E16First;
        AscendC::Reg::RegTensor<uint8_t> vreg1E16Second;

        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint8_t>();
        for (uint16_t loopIdx = 0; loopIdx < scaleRegLoop; loopIdx++) {
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DS_B8>(vregE8, e8BufRead2Addr, HIF4_E8_STEP);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg1E8, e1p8BufReadAddr, HIF4_VECTOR_BYTES);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg1E16First, e1p16BufReadAddr,
                                                                       HIF4_VECTOR_BYTES);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg1E16Second, e1p16BufReadAddr,
                                                                       HIF4_VECTOR_BYTES);

            AscendC::Reg::Interleave<uint8_t>(vregE8, vreg1E8, vregE8, vreg1E8);
            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::StoreDist::DIST_INTLV_B16>(
                scaleAddr + loopIdx * HIF4_E8_STEP, reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vregE8),
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg1E16First), maskAll);
            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::StoreDist::DIST_INTLV_B16>(
                scaleAddr + loopIdx * HIF4_E8_STEP + HIF4_VECTOR_BYTES,
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg1E8),
                reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vreg1E16Second), maskAll);
        }
    }

    static __simd_vf__ inline void PackHif4Values(uint16_t outRegLoop, __ubuf__ bfloat16_t* xAddr2,
                                                  __ubuf__ uint16_t* tmpScaleReadAddr, __ubuf__ int32_t* yAddr)
    {
        AscendC::Reg::RegTensor<uint16_t> vregScaleTmp;
        static constexpr AscendC::Reg::CastTrait castTrait = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        AscendC::Reg::RegTensor<fp4x2_e1m2_t> vbOut;
        AscendC::Reg::RegTensor<bfloat16_t> vregOutbf16;
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint8_t>();
        for (uint16_t loopIdx = 0; loopIdx < outRegLoop; loopIdx++) {
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vregOutbf16, xAddr2, HIF4_BF16_LANES);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_US_B16>(vregScaleTmp, tmpScaleReadAddr,
                                                                         HIF4_SCALE_LOAD_STEP);
            AscendC::Reg::Mul(vregOutbf16, vregOutbf16,
                              reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(vregScaleTmp), maskAll);
            AscendC::Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait>(vbOut, vregOutbf16, maskAll);
            AscendC::Reg::StoreAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                yAddr, reinterpret_cast<AscendC::Reg::RegTensor<int32_t>&>(vbOut), HIF4_PACKED_STORE_STEP, maskAll);
        }
    }
#endif // ASC_DEVKIT_VERSION_NUM

    static constexpr AscendC::Reg::DivSpecificMode DUAL_LEVEL_DIV_MODE = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                          AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    static constexpr uint32_t FP32_MIN_NORMAL = 0x00800000;
    static constexpr float MAX_VALUE = AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value ?
                                           FP4_E2M1_MAX_VALUE :
                                           (AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value ?
                                                FP8_E4M3FN_MAX_VALUE :
                                                FP8_E5M2_MAX_VALUE);
    static constexpr AscendC::Reg::CastTrait CAST_BF16_TO_FP32_ZERO = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::Reg::CastTrait CAST_BF16_TO_FP32_ONE = {
        AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::Reg::CastTrait CAST_FP32_TO_BF16 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    static __simd_vf__ inline void CopyPanelVf(__ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst, uint32_t rows,
                                               uint32_t pitch, uint32_t columns)
    {
        AscendC::Reg::RegTensor<bfloat16_t> value;
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t col = 0; col < columns; col += VECTOR_ELEMENTS) {
                uint32_t remaining = columns - col;
                auto mask = AscendC::Reg::UpdateMask<bfloat16_t>(remaining);
                AscendC::Reg::LoadAlign(value, src + row * pitch + col);
                AscendC::Reg::StoreAlign(dst + row * NORMALIZED_COLS + col, value, mask);
            }
        }
    }

    static __simd_vf__ inline void PadTailVf(__ubuf__ bfloat16_t* dst, uint32_t rows, uint32_t columns)
    {
        AscendC::Reg::RegTensor<bfloat16_t> zero;
        AscendC::Reg::Duplicate(zero, static_cast<bfloat16_t>(0));
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t col = columns; col < NORMALIZED_COLS; col += VECTOR_ELEMENTS) {
                uint32_t remaining = NORMALIZED_COLS - col;
                auto mask = AscendC::Reg::UpdateMask<bfloat16_t>(remaining);
                AscendC::Reg::StoreAlign(dst + row * NORMALIZED_COLS + col, zero, mask);
            }
        }
    }

    static __simd_vf__ inline void ClampVf(__ubuf__ bfloat16_t* input, __ubuf__ bfloat16_t* limits, uint32_t loopCount)
    {
        AscendC::Reg::RegTensor<bfloat16_t> value0;
        AscendC::Reg::RegTensor<bfloat16_t> value1;
        AscendC::Reg::RegTensor<bfloat16_t> limit;
        AscendC::Reg::RegTensor<bfloat16_t> negLimit;
        AscendC::Reg::RegTensor<uint16_t> signMask;
        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<bfloat16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Duplicate(signMask, BF16_SIGN_MASK);
        for (uint32_t i = 0; i < loopCount; ++i) {
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DINTLV_B16>(value0, value1, input,
                                                                             CLAMP_ELEMENTS_PER_ITERATION);
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_E2B_B16>(limit, limits, CLAMP_GROUPS_PER_ITERATION);
            AscendC::Reg::Xor(reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(negLimit),
                              reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(limit), signMask, mask);
            AscendC::Reg::Max(value0, value0, negLimit, mask);
            AscendC::Reg::Max(value1, value1, negLimit, mask);
            AscendC::Reg::Min(value0, value0, limit, mask);
            AscendC::Reg::Min(value1, value1, limit, mask);
            AscendC::Reg::Interleave(value0, value1, value0, value1);
            AscendC::Reg::StoreAlign(input - CLAMP_ELEMENTS_PER_ITERATION, value0, mask);
            AscendC::Reg::StoreAlign(input - VECTOR_ELEMENTS, value1, mask);
        }
    }

    static __simd_callee__ inline void FiniteAbs(AscendC::Reg::RegTensor<uint16_t>& result,
                                                 AscendC::Reg::RegTensor<bfloat16_t>& value,
                                                 AscendC::Reg::RegTensor<uint16_t>& absMask,
                                                 AscendC::Reg::RegTensor<uint16_t>& inf,
                                                 AscendC::Reg::RegTensor<uint16_t>& zero, AscendC::Reg::MaskReg& mask)
    {
        AscendC::Reg::MaskReg nonFinite;
        AscendC::Reg::And(result, reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(value), absMask, mask);
        AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::GE>(nonFinite, result, inf, mask);
        AscendC::Reg::Select<uint16_t>(result, zero, result, nonFinite);
    }

    static __simd_callee__ inline void NormalizeVector(__ubuf__ bfloat16_t* dst,
                                                       AscendC::Reg::RegTensor<bfloat16_t>& value,
                                                       AscendC::Reg::RegTensor<float>& scale)
    {
        AscendC::Reg::RegTensor<float> fp32Zero;
        AscendC::Reg::RegTensor<float> fp32One;
        AscendC::Reg::RegTensor<bfloat16_t> resultZero;
        AscendC::Reg::RegTensor<bfloat16_t> resultOne;
        AscendC::Reg::RegTensor<bfloat16_t> zero;
        AscendC::Reg::MaskReg mask16 = AscendC::Reg::CreateMask<bfloat16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg mask32 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg zeroMask;
        AscendC::Reg::Duplicate(zero, static_cast<bfloat16_t>(0));
        AscendC::Reg::Compare<bfloat16_t, AscendC::CMPMODE::EQ>(zeroMask, value, zero, mask16);
        AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ZERO>(fp32Zero, value, mask16);
        AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ONE>(fp32One, value, mask16);
        if constexpr (EnableLevel0_ && !AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
            AscendC::Reg::Div<float, &DUAL_LEVEL_DIV_MODE>(fp32Zero, fp32Zero, scale, mask32);
            AscendC::Reg::Div<float, &DUAL_LEVEL_DIV_MODE>(fp32One, fp32One, scale, mask32);
        } else {
            AscendC::Reg::Div(fp32Zero, fp32Zero, scale, mask32);
            AscendC::Reg::Div(fp32One, fp32One, scale, mask32);
        }
        AscendC::Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(resultZero, fp32Zero, mask32);
        AscendC::Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(resultOne, fp32One, mask32);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
            reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(resultZero),
            reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(resultZero));
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
            reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(resultOne),
            reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(resultOne));
        AscendC::Reg::Interleave(resultZero, resultOne, resultZero, resultOne);
        // Restore the original signed zero instead of retaining the result of 0/0.
        AscendC::Reg::Select<bfloat16_t>(resultZero, value, resultZero, zeroMask);
        AscendC::Reg::StoreAlign(dst, resultZero, mask16);
    }

    // Stage 2 for dual FP4 with a custom denominator. The FP32 quotient decides the E8M0 boundary.
    static __simd_vf__ inline void GenDualFp4CublasScaleVf(__ubuf__ uint16_t* maxima, __ubuf__ uint8_t* scales,
                                                           __ubuf__ uint16_t* reciprocals, uint32_t totalScale,
                                                           float dstTypeMax)
    {
        constexpr uint32_t LANES = asc::te::get_vf_len() / sizeof(float);
        AscendC::Reg::RegTensor<float> maximum;
        AscendC::Reg::RegTensor<float> divisor;
        AscendC::Reg::RegTensor<uint16_t> unpacked;
        AscendC::Reg::RegTensor<uint16_t> packed;
        AscendC::Reg::RegTensor<uint32_t> exponent;
        AscendC::Reg::RegTensor<uint32_t> fraction;
        AscendC::Reg::RegTensor<uint32_t> nextExponent;
        AscendC::Reg::RegTensor<uint32_t> code;
        AscendC::Reg::RegTensor<uint32_t> inverse;
        AscendC::Reg::RegTensor<uint32_t> fractionMask;
        AscendC::Reg::RegTensor<uint32_t> zero;
        AscendC::Reg::RegTensor<uint32_t> nanCode;
        AscendC::Reg::RegTensor<uint32_t> nanInverse;
        AscendC::Reg::RegTensor<uint32_t> inverseBias;
        AscendC::Reg::MaskReg finite;
        AscendC::Reg::MaskReg nonzero;
        AscendC::Reg::MaskReg roundUp;
        AscendC::Reg::MaskReg predicate;
        AscendC::Reg::Duplicate(divisor, dstTypeMax);
        AscendC::Reg::Duplicate(fractionMask, FP32_FRACTION_MASK);
        AscendC::Reg::Duplicate(zero, 0U);
        AscendC::Reg::Duplicate(nanCode, E8M0_NAN_CODE);
        AscendC::Reg::Duplicate(nanInverse, BF16_NAN_INVERSE_BITS);
        AscendC::Reg::Duplicate(inverseBias, BF16_INVERSE_BIAS_BITS);

        for (uint32_t offset = 0; offset < totalScale; offset += LANES) {
            uint32_t remaining = totalScale - offset;
            uint32_t storeCount = remaining < LANES ? remaining : LANES;
            auto storeMask = AscendC::Reg::UpdateMask<uint16_t>(storeCount);
            auto mask = AscendC::Reg::UpdateMask<uint32_t>(remaining);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(unpacked, maxima + offset);
            AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ZERO>(
                maximum, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(unpacked), mask);
            auto& bits = reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maximum);
            AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::LT>(finite, bits, FP32_INF_BITS, mask);
            AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::NE>(nonzero, bits, 0U, mask);
            AscendC::Reg::Div<float, &DUAL_LEVEL_DIV_MODE>(maximum, maximum, divisor, mask);

            AscendC::Reg::ShiftRights(exponent, bits, FP32_MANTISSA_BITS, mask);
            AscendC::Reg::And(fraction, bits, fractionMask, mask);
            // FP4 rounds up only normalized, in-range quotients with a nonzero fraction.
            AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::GT>(roundUp, exponent, 0U, mask);
            AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::LT>(predicate, exponent, E8M0_MAX_FINITE_CODE,
                                                                        mask);
            AscendC::Reg::MaskAnd(roundUp, roundUp, predicate, mask);
            AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::NE>(predicate, fraction, 0U, mask);
            AscendC::Reg::MaskAnd(roundUp, roundUp, predicate, mask);
            AscendC::Reg::Adds(nextExponent, exponent, 1U, mask);
            AscendC::Reg::Select(code, nextExponent, exponent, roundUp);
            AscendC::Reg::Select(code, code, nanCode, finite);
            AscendC::Reg::Select(code, code, zero, nonzero);
            AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(packed, code);
            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::StoreDist::DIST_PACK_B16>(
                reinterpret_cast<__ubuf__ uint16_t*>(scales + offset), packed, storeMask);

            AscendC::Reg::ShiftLefts(inverse, code, BF16_MANTISSA_BITS, mask);
            AscendC::Reg::Sub(inverse, inverseBias, inverse, mask);
            AscendC::Reg::Select(inverse, inverse, nanInverse, finite);
            AscendC::Reg::Select(inverse, inverse, zero, nonzero);
            AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(packed, inverse);
            AscendC::Reg::StoreAlign<uint16_t>(reciprocals + offset, packed, storeMask);
        }
    }

    static __simd_vf__ inline void NormalizeVf(__ubuf__ bfloat16_t* input, __ubuf__ float* level0Scale, uint32_t rows)
    {
        AscendC::Reg::RegTensor<bfloat16_t> x0;
        AscendC::Reg::RegTensor<bfloat16_t> x1;
        AscendC::Reg::RegTensor<bfloat16_t> x2;
        AscendC::Reg::RegTensor<bfloat16_t> x3;
        AscendC::Reg::RegTensor<uint16_t> abs0;
        AscendC::Reg::RegTensor<uint16_t> abs1;
        AscendC::Reg::RegTensor<uint16_t> abs2;
        AscendC::Reg::RegTensor<uint16_t> abs3;
        AscendC::Reg::RegTensor<uint16_t> absMask;
        AscendC::Reg::RegTensor<uint16_t> inf;
        AscendC::Reg::RegTensor<uint16_t> zero16;
        AscendC::Reg::RegTensor<uint32_t> minNormal;
        AscendC::Reg::RegTensor<uint32_t> zero32;
        AscendC::Reg::RegTensor<float> scale;
        AscendC::Reg::MaskReg mask16 = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg mask32 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg underflow;
        AscendC::Reg::Duplicate(absMask, ABS_MASK);
        AscendC::Reg::Duplicate(inf, BF16_INF);
        AscendC::Reg::Duplicate(zero16, static_cast<uint16_t>(0));
        AscendC::Reg::Duplicate(zero32, static_cast<uint32_t>(0));
        AscendC::Reg::Duplicate(minNormal, FP32_MIN_NORMAL);
        constexpr bool useFp8Quotient = EnableLevel0_ && !AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value;
        AscendC::Reg::RegTensor<float> divisor;
        if constexpr (useFp8Quotient) {
            AscendC::Reg::Duplicate(divisor, MAX_VALUE);
        }
        for (uint32_t row = 0; row < rows; ++row) {
            auto rowAddr = input + row * NORMALIZED_COLS;
            // Load the four consecutive BF16 vectors of one Level0 block before writing it back in place.
            AscendC::Reg::LoadAlign(x0, rowAddr);
            AscendC::Reg::LoadAlign(x1, rowAddr + VECTOR_ELEMENTS);
            AscendC::Reg::LoadAlign(x2, rowAddr + VECTOR_ELEMENTS * 2);
            AscendC::Reg::LoadAlign(x3, rowAddr + VECTOR_ELEMENTS * 3);
            // Follow DynamicDualLevelMxQuant: only the amax statistic excludes Inf/NaN.
            FiniteAbs(abs0, x0, absMask, inf, zero16, mask16);
            FiniteAbs(abs1, x1, absMask, inf, zero16, mask16);
            FiniteAbs(abs2, x2, absMask, inf, zero16, mask16);
            FiniteAbs(abs3, x3, absMask, inf, zero16, mask16);
            AscendC::Reg::Max(abs0, abs0, abs1, mask16);
            AscendC::Reg::Max(abs2, abs2, abs3, mask16);
            AscendC::Reg::Max(abs0, abs0, abs2, mask16);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(abs0, abs0, mask16);
            AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ZERO>(
                scale, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(abs0), mask16);
            if constexpr (useFp8Quotient) {
                AscendC::Reg::Div<float, &DUAL_LEVEL_DIV_MODE>(scale, scale, divisor, mask32);
            } else {
                AscendC::Reg::Muls(scale, scale, 1.0f / MAX_VALUE, mask32);
            }
            AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::LT>(
                underflow, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(scale), minNormal, mask32);
            AscendC::Reg::Select<float>(scale, reinterpret_cast<AscendC::Reg::RegTensor<float>&>(zero32), scale,
                                        underflow);
            auto scaleAddr = level0Scale + row * (SCALE_ROW_BYTES / sizeof(float));
            AscendC::Reg::UnalignRegForStore unalign;
            AscendC::Reg::StoreUnAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(scaleAddr, scale, unalign,
                                                                                           1);
            AscendC::Reg::StoreUnAlignPost<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(scaleAddr, unalign, 0);
            AscendC::Reg::Duplicate(scale, scale, mask32);
            NormalizeVector(rowAddr, x0, scale);
            NormalizeVector(rowAddr + VECTOR_ELEMENTS, x1, scale);
            NormalizeVector(rowAddr + VECTOR_ELEMENTS * 2, x2, scale);
            NormalizeVector(rowAddr + VECTOR_ELEMENTS * 3, x3, scale);
        }
    }

    // Each scratch region occupies one FP32 vector. Offsets below are in FP32 elements.
    static constexpr uint32_t FP32_LANES = VECTOR_ELEMENTS * sizeof(bfloat16_t) / sizeof(float);
    static constexpr uint32_t SCALE_SCRATCH_OFFSET = FP32_LANES; // Maxima occupy the first vector.
    static constexpr uint32_t INVERSE_SCRATCH_OFFSET = SCALE_SCRATCH_OFFSET + FP32_LANES;
    static constexpr uint32_t FLAGS_SCRATCH_OFFSET = INVERSE_SCRATCH_OFFSET + FP32_LANES;
    static_assert((FLAGS_SCRATCH_OFFSET + FP32_LANES) * sizeof(float) <= MAX_EXP_UB_OFFSET - LIMIT_UB_OFFSET,
                  "Level0 maxima, scales, reciprocals and flags must fit the MX limit buffer.");
    static constexpr uint32_t EXACT_ROW_MASK_BITS = 32; // One bit per row in uint32_t exactRows.
    static_assert(MAX_NORMALIZED_ROWS <= EXACT_ROW_MASK_BITS,
                  "The scalar exact-row mask must hold every row in the bank.");

    // Compute the finite maximum and remember rows outside the corrected-quotient range.
    // Keep the real maximum for those rows: the exact path also needs the same scale.
    static __simd_vf__ inline void MaximaVf(__ubuf__ bfloat16_t* input, __ubuf__ float* scratch, uint32_t rows)
    {
        auto mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<uint16_t> magnitude;
        AscendC::Reg::RegTensor<uint16_t> maximum;
        AscendC::Reg::RegTensor<uint16_t> hazard;
        AscendC::Reg::RegTensor<uint16_t> zero;
        AscendC::Reg::RegTensor<uint16_t> one;
        AscendC::Reg::RegTensor<uint16_t> absMask;
        AscendC::Reg::RegTensor<float> result;
        AscendC::Reg::Duplicate(absMask, ABS_MASK);
        AscendC::Reg::Duplicate(zero, static_cast<uint16_t>(0));
        AscendC::Reg::Duplicate(one, BF16_ONE_BITS);
        AscendC::Reg::UnalignRegForStore maxStream;
        AscendC::Reg::UnalignRegForStore flagStream;
        auto maxima = scratch;
        auto flags = scratch + FLAGS_SCRATCH_OFFSET;
        for (uint16_t row = 0; row < rows; ++row) {
            AscendC::Reg::Duplicate(maximum, static_cast<uint16_t>(0));
            AscendC::Reg::Duplicate(hazard, static_cast<uint16_t>(0));
            for (uint16_t col = 0; col < NORMALIZED_COLS; col += VECTOR_ELEMENTS) {
                AscendC::Reg::LoadAlign(magnitude,
                                        reinterpret_cast<__ubuf__ uint16_t*>(input) + row * NORMALIZED_COLS + col);
                AscendC::Reg::And(magnitude, magnitude, absMask, mask);
                AscendC::Reg::MaskReg small;
                AscendC::Reg::MaskReg nonzero;
                AscendC::Reg::MaskReg nonfinite;
                AscendC::Reg::CompareScalar<uint16_t, AscendC::CMPMODE::LT>(small, magnitude,
                                                                            BF16_MIN_REGULAR_INPUT_BITS, mask);
                AscendC::Reg::CompareScalar<uint16_t, AscendC::CMPMODE::NE>(nonzero, magnitude, 0, mask);
                AscendC::Reg::MaskAnd(small, small, nonzero, mask);
                AscendC::Reg::CompareScalar<uint16_t, AscendC::CMPMODE::GE>(nonfinite, magnitude, BF16_INF, mask);
                AscendC::Reg::Select(magnitude, zero, magnitude, nonfinite);
                AscendC::Reg::MaskOr(small, small, nonfinite, mask);
                AscendC::Reg::Select(hazard, one, hazard, small);
                AscendC::Reg::Max(maximum, maximum, magnitude, mask);
            }
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maximum, maximum, mask);
            AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ZERO>(
                result, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(maximum), mask);
            AscendC::Reg::StoreUnAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(maxima, result, maxStream,
                                                                                           1);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(hazard, hazard, mask);
            AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ZERO>(
                result, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t>&>(hazard), mask);
            AscendC::Reg::StoreUnAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(flags, result, flagStream,
                                                                                           1);
        }
        AscendC::Reg::StoreUnAlignPost<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(maxima, maxStream, 0);
        AscendC::Reg::StoreUnAlignPost<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(flags, flagStream, 0);
    }

    static __simd_vf__ inline void ScalesVf(__ubuf__ float* scratch, uint32_t rows)
    {
        auto mask = AscendC::Reg::UpdateMask<float>(rows);
        AscendC::Reg::RegTensor<float> maxima;
        AscendC::Reg::RegTensor<float> one;
        AscendC::Reg::RegTensor<float> divisor;
        AscendC::Reg::RegTensor<float> scale;
        AscendC::Reg::RegTensor<float> inverse;
        AscendC::Reg::RegTensor<float> safeScale;
        AscendC::Reg::RegTensor<uint32_t> zeroBits;
        AscendC::Reg::RegTensor<uint32_t> oneBits;
        AscendC::Reg::RegTensor<uint32_t> flags;
        AscendC::Reg::MaskReg large;
        AscendC::Reg::MaskReg exact;
        AscendC::Reg::MaskReg test;
        AscendC::Reg::LoadAlign(maxima, scratch);
        auto flagAddr = reinterpret_cast<__ubuf__ uint32_t*>(scratch + FLAGS_SCRATCH_OFFSET);
        AscendC::Reg::LoadAlign(flags, flagAddr);
        AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::NE>(exact, flags, 0, mask);
        auto& bits = reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxima);
        AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::GE>(large, bits, FP32_MIN_EXACT_AMAX_BITS, mask);
        AscendC::Reg::MaskOr(exact, exact, large, mask);
        AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::EQ>(test, bits, 0, mask);
        AscendC::Reg::MaskOr(exact, exact, test, mask);
        AscendC::Reg::Duplicate(zeroBits, 0U);
        AscendC::Reg::Duplicate(oneBits, 1U);
        AscendC::Reg::Select(flags, oneBits, zeroBits, exact);
        AscendC::Reg::StoreAlign(flagAddr, flags, mask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(flags, flags, mask);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ uint32_t*>(scratch), flags, mask);

        AscendC::Reg::Duplicate(one, 1.0f);
        AscendC::Reg::Duplicate(divisor, MAX_VALUE);
        AscendC::Reg::Div<float, &DUAL_LEVEL_DIV_MODE>(scale, maxima, divisor, mask);
        AscendC::Reg::CompareScalar<uint32_t, AscendC::CMPMODE::LT>(
            test, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(scale), FP32_MIN_NORMAL, mask);
        AscendC::Reg::Select<float>(scale, reinterpret_cast<AscendC::Reg::RegTensor<float>&>(zeroBits), scale, test);
        AscendC::Reg::Select(safeScale, one, scale, exact);
        AscendC::Reg::Div<float, &DUAL_LEVEL_DIV_MODE>(inverse, one, safeScale, mask);
        AscendC::Reg::StoreAlign(scratch + SCALE_SCRATCH_OFFSET, scale, mask);
        AscendC::Reg::StoreAlign(scratch + INVERSE_SCRATCH_OFFSET, inverse, mask);
    }

    static __simd_callee__ inline void CorrectQuotient(AscendC::Reg::RegTensor<float>& x,
                                                       AscendC::Reg::RegTensor<float>& inverse,
                                                       AscendC::Reg::RegTensor<float>& negScale,
                                                       AscendC::Reg::MaskReg& mask)
    {
        AscendC::Reg::RegTensor<float> q;
        AscendC::Reg::Mul(q, x, inverse, mask);
        AscendC::Reg::Mula(x, q, negScale, mask); // fused residual = x - q * scale
        AscendC::Reg::Mula(q, x, inverse, mask);  // fused correction before the BF16 rounding
        x = q;
    }

    static __simd_vf__ inline void NormalizeRegularVf(__ubuf__ bfloat16_t* input, __ubuf__ float* scales,
                                                      __ubuf__ float* scratch, uint32_t rows)
    {
        auto mask16 = AscendC::Reg::CreateMask<bfloat16_t, AscendC::Reg::MaskPattern::ALL>();
        auto mask32 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<float> scale;
        AscendC::Reg::RegTensor<float> inverse;
        AscendC::Reg::RegTensor<float> negScale;
        AscendC::Reg::RegTensor<float> even;
        AscendC::Reg::RegTensor<float> odd;
        AscendC::Reg::RegTensor<bfloat16_t> value;
        AscendC::Reg::RegTensor<bfloat16_t> zero;
        AscendC::Reg::RegTensor<bfloat16_t> lo;
        AscendC::Reg::RegTensor<bfloat16_t> hi;
        AscendC::Reg::Duplicate(zero, static_cast<bfloat16_t>(0));
        for (uint16_t row = 0; row < rows; ++row) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scale,
                                                                                 scratch + SCALE_SCRATCH_OFFSET + row);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                inverse, scratch + INVERSE_SCRATCH_OFFSET + row);
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                scales + row * (SCALE_ROW_BYTES / sizeof(float)), scale, mask32);
            AscendC::Reg::Muls(negScale, scale, -1.0f, mask32);
            for (uint16_t col = 0; col < NORMALIZED_COLS; col += VECTOR_ELEMENTS) {
                auto addr = input + row * NORMALIZED_COLS + col;
                AscendC::Reg::LoadAlign(value, addr);
                AscendC::Reg::MaskReg isZero;
                AscendC::Reg::Compare<bfloat16_t, AscendC::CMPMODE::EQ>(isZero, value, zero, mask16);
                AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ZERO>(even, value, mask16);
                AscendC::Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32_ONE>(odd, value, mask16);
                CorrectQuotient(even, inverse, negScale, mask32);
                CorrectQuotient(odd, inverse, negScale, mask32);
                AscendC::Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(lo, even, mask32);
                AscendC::Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(hi, odd, mask32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
                    reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(lo),
                    reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(lo));
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
                    reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(hi),
                    reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(hi));
                AscendC::Reg::Interleave(lo, hi, lo, hi);
                AscendC::Reg::Select(lo, value, lo, isZero);
                AscendC::Reg::StoreAlign(addr, lo, mask16);
            }
        }
    }

    static __simd_vf__ inline void NormalizeExactVf(__ubuf__ bfloat16_t* input, __ubuf__ float* scales,
                                                    __ubuf__ float* scratch, uint16_t rows)
    {
        AscendC::Reg::RegTensor<float> scale;
        AscendC::Reg::RegTensor<bfloat16_t> value;
        auto mask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t row = 0; row < rows; ++row) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scale,
                                                                                 scratch + SCALE_SCRATCH_OFFSET + row);
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                scales + row * (SCALE_ROW_BYTES / sizeof(float)), scale, mask);
            for (uint16_t col = 0; col < NORMALIZED_COLS; col += VECTOR_ELEMENTS) {
                auto addr = input + row * NORMALIZED_COLS + col;
                AscendC::Reg::LoadAlign(value, addr);
                NormalizeVector(addr, value, scale);
            }
        }
    }

    __aicore__ inline uint32_t ReadExactRowMask(uint32_t rows) const
    {
        const auto flags = reinterpret_cast<volatile __ubuf__ uint32_t*>(ubBaseOffset_ + LIMIT_UB_OFFSET);
        uint32_t exactRows = 0;
        if (flags[0] != 0) {
            for (uint32_t row = 0; row < rows; ++row) {
                exactRows |= flags[FLAGS_SCRATCH_OFFSET + row] << row;
            }
        }
        return exactRows;
    }

    __aicore__ inline void NormalizeFp8(uint32_t rows, uint32_t exactRows)
    {
        auto input = reinterpret_cast<__ubuf__ bfloat16_t*>(ubBaseOffset_);
        auto scales = reinterpret_cast<__ubuf__ float*>(ubBaseOffset_ + level0_.level0ScaleUbOffset);
        auto scratch = reinterpret_cast<__ubuf__ float*>(ubBaseOffset_ + LIMIT_UB_OFFSET);
        if (exactRows == 0) {
            asc_vf_call<NormalizeRegularVf>(input, scales, scratch, rows);
        } else {
            for (uint32_t first = 0; first < rows;) {
                const uint32_t exact = (exactRows >> first) & 1U;
                uint32_t end = first + 1;
                while (end < rows && ((exactRows >> end) & 1U) == exact) {
                    ++end;
                }
                auto x = input + first * NORMALIZED_COLS;
                auto s0 = scales + first * (SCALE_ROW_BYTES / sizeof(float));
                if (exact) {
                    asc_vf_call<NormalizeExactVf>(x, s0, scratch + first, end - first);
                } else {
                    asc_vf_call<NormalizeRegularVf>(x, s0, scratch + first, end - first);
                }
                first = end;
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
#endif // __NPU_ARCH__

    struct NoLevel0Params {};
    AscendC::Std::conditional_t<EnableLevel0_, Level0Params, NoLevel0Params> level0_{};

    // ---- Shape ----
    struct RotateQuantShapeInfo {
        int64_t m;
        int64_t n;
        int64_t b;
    };

    RotateQuantShapeInfo shape_;

    // ---- GM ----
    __gm__ int8_t* cGlobal_{nullptr};
    __gm__ int8_t* scaleGlobal_{nullptr};

    // ---- Quant Params ----
    bfloat16_t alpha_ = 0.0f;
    bool needClamp_ = false;
    int64_t axis_ = 0;
    int64_t roundMode_ = 0;
    int64_t scaleAlg_ = 0;
    float dstTypeMax_ = 0.0f;
    float invDstTypeMax_ = 0.0f;
    uint16_t fpEmax_ = 0;
    uint16_t addValueBits_ = 0;
    uint32_t ubBaseOffset_ = 0;
    uint32_t nextLevel0Bank_ = 0;
    bool inputDoubleBuffered_{false};
    uint32_t ubSlotBytes_{};
    bool splitM_{false};
    uint64_t inputSequence_{0};
};

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void
BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_, EnableLevel0_>::ComputeNormalizedTile(
    const RotateQuantTileContext& tile)
{
    if ASCEND_IS_AIC {
        return;
    }
    if (tile.rows == 0 || tile.validCols == 0) {
        return;
    }

    // Every row has a complete 512-value physical stride, including a zero tail.
    // It is therefore safe to scan the tile linearly without mixing MX groups.
    AscendC::PipeBarrier<PIPE_V>();
    ComputeMxQuant(tile.rows * NORMALIZED_COLS);
    AscendC::PipeBarrier<PIPE_V>();
    if (tile.contiguousBlocks) {
        // MX already emitted packed E8M0 scales in original column order.
        return;
    }
    ComputeTransLayout(static_cast<uint16_t>(tile.rows), NORMALIZED_COLS / GROUP_SIZE);
    AscendC::PipeBarrier<PIPE_V>();

    const uint32_t scalesPerRow = Gemm::CeilDiv<int64_t>(shape_.n, GROUP_SIZE);
    const uint32_t validScales = tile.validCols / GROUP_SIZE;
    const bool padLastScale = tile.nStart + tile.validCols == shape_.n && (scalesPerRow & 1) != 0;
    if (padLastScale) {
        // A zero-valued padded MX group does not define the public padding byte.
        // Set the byte explicitly after transposing the full 16-scale source rows.
        asc_vf_call<ZeroNormalizedPaddingVf>(reinterpret_cast<__ubuf__ uint8_t*>(ubBaseOffset_ + SCALE_BLOCK_UB_OFFSET),
                                             static_cast<uint16_t>(tile.rows), static_cast<uint16_t>(validScales));
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::StoreNormalizedTile(const RotateQuantTileContext& tile)
{
    if (tile.rows == 0 || tile.validCols == 0) {
        return;
    }
    const uint32_t scalesPerRow = Gemm::CeilDiv<int64_t>(shape_.n, GROUP_SIZE);
    const uint32_t storedScalesPerRow = scalesPerRow + (scalesPerRow & 1);
    const uint32_t validScales = tile.validCols / GROUP_SIZE;
    const bool padLastScale = tile.nStart + tile.validCols == shape_.n && (scalesPerRow & 1) != 0;
    constexpr uint32_t ELEMENTS_PER_BYTE = AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value ?
                                               FP4_ELEMENTS_PER_BYTE :
                                               1;
    const uint64_t yOffset = (static_cast<uint64_t>(tile.mStart) * shape_.n + tile.nStart) / ELEMENTS_PER_BYTE;
    const uint64_t scaleOffset = static_cast<uint64_t>(tile.mStart) * storedScalesPerRow + tile.nStart / GROUP_SIZE;

    if (tile.contiguousBlocks) {
        const uint32_t yBytes = tile.rows * NORMALIZED_COLS / ELEMENTS_PER_BYTE;
        const uint32_t scaleBytes = tile.rows * GROUPS_PER_BLOCK;
        CopyUbToGm(cGlobal_ + yOffset, Y_UB_OFFSET, 1, yBytes, yBytes, yBytes);
        CopyScaleFromUbToGm(scaleOffset, SCALE_UB_OFFSET, 1, scaleBytes, scaleBytes, scaleBytes);
        return;
    }
    CopyUbToGm(cGlobal_ + yOffset, Y_UB_OFFSET, static_cast<uint16_t>(tile.rows), tile.validCols / ELEMENTS_PER_BYTE,
               NORMALIZED_COLS / ELEMENTS_PER_BYTE, static_cast<uint32_t>(shape_.n / ELEMENTS_PER_BYTE));
    CopyScaleFromUbToGm(scaleOffset, SCALE_BLOCK_UB_OFFSET, static_cast<uint16_t>(tile.rows),
                        validScales + static_cast<uint32_t>(padLastScale), storedScalesPerRow, SCALE_STORE_STRIDE);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                           EnableLevel0_>::BlockEpilogueRotateQuant()
{}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                           EnableLevel0_>::~BlockEpilogueRotateQuant()
{
    if ASCEND_IS_AIV {
        // Wait for the last MTE3 read of each workspace before returning ownership to the caller.
        for (uint32_t index = 0; index < WORKSPACE_COUNT; ++index) {
            if constexpr (EnableLevel0_) {
                auto lock = GetLevel0Bank(index).LockV();
            } else {
                auto lock = GetInputSlot(index).LockV();
            }
        }
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline auto
BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_, EnableLevel0_>::GetAccumulatorTensor(
    const AccumulatorTensorParams& params) const
{
    const int64_t alignN = Gemm::CeilAlign(params.cols, static_cast<int64_t>(Gemm::BLOCK_CUBE));
    // BlockMmad takes the slot-0 view and adds its ping-pong offset when issuing Fixpipe.
    const uint32_t offset = X_UB_OFFSET + params.slot * (AscendC::TOTAL_UB_SIZE / DOUBLE_BUFFER_SLOTS);
    return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, DataTypeIn>(offset),
                                asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(params.rows, alignN));
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::Init(Params const& params)
{
    if constexpr (EnableLevel0_) {
        level0_ = params.level0;
        const uint32_t base = level0_.workspaceBase;
        const bool validWorkspace = base % AscendC::ONE_BLK_SIZE == 0 &&
                                    static_cast<uint64_t>(base) + NORMALIZED_WORKSPACE_BYTES <= AscendC::TOTAL_UB_SIZE;
        ASCENDC_ASSERT(validWorkspace, {
            KERNEL_LOG(
                KERNEL_ERROR,
                "Invalid normalized MX workspace: base %u must be 32-aligned and base + %lu must be within UB %lu",
                base, static_cast<uint64_t>(NORMALIZED_WORKSPACE_BYTES), static_cast<uint64_t>(AscendC::TOTAL_UB_SIZE));
        });
        ubBaseOffset_ = base;
        ConfigureMx(params.mx);
    } else {
        const uint32_t slotBytes = params.ubDB == DOUBLE_BUFFER_SLOTS ? AscendC::TOTAL_UB_SIZE / DOUBLE_BUFFER_SLOTS :
                                                                        AscendC::TOTAL_UB_SIZE;
        const bool validSlots = params.ubDB == 1 || params.ubDB == DOUBLE_BUFFER_SLOTS;
        const bool validWorkspace = validSlots && WorkspaceBytes(0) <= slotBytes;
        ASCENDC_ASSERT(validWorkspace && (!params.splitM || AscendC::GetTaskRation() == AIVS_PER_SPLIT_M_TILE), {
            KERNEL_LOG(
                KERNEL_ERROR,
                "Invalid RotateQuant epilogue configuration: ubDB %u, splitM %d, workspace bytes %lu, slot bytes %lu, "
                "ubDB must be 1 or 2, splitM requires two AIVs, and workspace bytes must not exceed slot bytes",
                params.ubDB, params.splitM ? 1 : 0, static_cast<uint64_t>(WorkspaceBytes(0)),
                static_cast<uint64_t>(slotBytes));
        });
        ConfigureMx(params);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ConfigureMx(const MxParams& params)
{
    inputDoubleBuffered_ = params.ubDB == DOUBLE_BUFFER_SLOTS;
    ubSlotBytes_ = inputDoubleBuffered_ ? AscendC::TOTAL_UB_SIZE / DOUBLE_BUFFER_SLOTS : AscendC::TOTAL_UB_SIZE;
    splitM_ = params.splitM;
    inputSequence_ = 0;
    InitGlobalBuffer(params);
    InitProblemShape(params.problemShape);
    InitQuantParams(params.alpha, !EnableLevel0_ && params.needClamp, params.axis, params.roundMode, params.scaleAlg,
                    params.dstTypeMax, params.invDstTypeMax);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline Gemm::BufferSlot
BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_, EnableLevel0_>::WaitForFixpipe() const
{
    const uint32_t slot = inputDoubleBuffered_ ? inputSequence_ & 1U : 0U;
    Gemm::Sync::WaitForCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(Gemm::Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot);
    return GetInputSlot(slot);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::AcknowledgeFixpipe(const Gemm::BufferSlot& input)
{
    // The caller holds the input slot on MTE3 through the ACK.
    Gemm::Sync::NotifyCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_MTE3>(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + input.Id());
    ++inputSequence_;
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::QuantizeRqTile(uint64_t offset, int64_t blkM, int64_t k)
{
    const bool validWorkspace = blkM > 0 && k > 0 &&
                                static_cast<uint64_t>(blkM) * static_cast<uint64_t>(k) <= MN_SIZE &&
                                WorkspaceBytes(static_cast<uint32_t>(blkM)) <= ubSlotBytes_;

    ASCENDC_ASSERT(validWorkspace, {
        KERNEL_LOG(KERNEL_ERROR,
                   "RotateQuant epilogue tile exceeds its workspace: blkM %ld, k %ld, blkM * k must be within %d, "
                   "workspace bytes %lu must be within slot bytes %lu",
                   blkM, k, MN_SIZE, static_cast<uint64_t>(WorkspaceBytes(static_cast<uint32_t>(blkM))),
                   static_cast<uint64_t>(ubSlotBytes_));
    });
    ComputeMxQuant(blkM * k);

    if (shape_.b > 1) {
        uint16_t scaleBlockN = Gemm::CeilDiv<int64_t>(k, GROUP_SIZE);
        // CopyScaleFromUbToGm 按行距 SCALE_STORE_STRIDE(32B) 读取, 清零必须覆盖每行完整行距,
        // 否则最后一个 bIdx 的 pad 字节(行 m 的 m*32+1 处)读到未初始化 UB, 污染 scale 输出
        ClearScaleBlock(blkM);
        ComputeTransLayout(blkM, scaleBlockN);
        if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
            // A packed K=32 row occupies only 16 bytes. Give MTE3 a 32-byte UB row pitch.
            if (k < FP4_ELEMENTS_PER_BYTE * AscendC::ONE_BLK_SIZE && blkM > 1) {
                AscendC::PipeBarrier<PIPE_V>();
                TransFp4Output(blkM, k);
            }
        }
    } else if (Gemm::CeilDiv<int64_t>(shape_.n, GROUP_SIZE) & 1) {
        const uint32_t nKRatio = shape_.n / k;
        ClearScaleBlock(blkM);
        PadScale(nKRatio, offset % nKRatio, blkM);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::StoreRqTile(uint64_t offset, int64_t blkM, int64_t k)
{
    const uint32_t mnSize = blkM * k;
    const uint64_t yOffset = offset * static_cast<uint64_t>(k);
    uint32_t nScaleSize = Gemm::CeilDiv<int64_t>(shape_.n, GROUP_SIZE);
    const uint32_t isOdd = nScaleSize & 1;
    nScaleSize += isOdd;
    if (shape_.b > 1) {
        const uint64_t mIdx = offset / shape_.b;
        const uint64_t bIdx = offset % shape_.b;
        const uint64_t scaleOffset = mIdx * nScaleSize + Gemm::CeilDiv<uint64_t>(bIdx * k, GROUP_SIZE);
        const uint16_t scaleBlockN = Gemm::CeilDiv<int64_t>(k, GROUP_SIZE);
        const uint16_t dataSize = scaleBlockN + ((bIdx == shape_.b - 1) ? isOdd : 0);
        CopyOutputFromUbToGm(yOffset, blkM, k, shape_.n);
        CopyScaleFromUbToGm(scaleOffset, SCALE_BLOCK_UB_OFFSET, blkM, dataSize, nScaleSize, SCALE_STORE_STRIDE);
    } else if (isOdd == 1) {
        uint32_t nKRatio = shape_.n / k;
        uint64_t mIdx = offset / nKRatio;
        uint32_t nkIdx = offset % nKRatio;
        uint64_t scaleOffset = mIdx * nScaleSize + nkIdx;
        CopyOutputFromUbToGm(yOffset, 1, mnSize, 0);
        CopyPadScaleFromUbToGm(scaleOffset, nKRatio, nkIdx, blkM);
    } else {
        uint64_t scaleOffset = offset * Gemm::CeilDiv<int64_t>(k, GROUP_SIZE);
        CopyOutputFromUbToGm(yOffset, 1, mnSize, 0);
        uint32_t scaleSize = Gemm::CeilDiv<uint32_t>(mnSize, GROUP_SIZE);
        CopyScaleFromUbToGm(scaleOffset, SCALE_UB_OFFSET, 1, scaleSize, 0, scaleSize);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::operator()(const BlockShape& blockShape,
                                                                           const BlockCoord& blockCoord)
{
    // The host pass only needs the callback signature.
#ifdef __NPU_ARCH__
    const int64_t fullM = asc::te::get<Gemm::MNK_M>(blockShape);
    const int64_t rowsPerAiv = splitM_ ? Gemm::CeilDiv(fullM, AIVS_PER_SPLIT_M_TILE) : fullM;
    const int64_t rowStart = static_cast<int64_t>(AscendC::GetSubBlockIdx()) * rowsPerAiv;
    const int64_t localRows = Gemm::Max(int64_t{0}, Gemm::Min(rowsPerAiv, fullM - rowStart));
    if constexpr (EnableLevel0_) {
        if (level0_.rqPanels) {
            // Folded panels have N == K. The one-row group tail spans several K-wide Fixpipe slices.
            const int64_t width = asc::te::get<Gemm::MNK_N>(blockShape);
            if (width > asc::te::get<Gemm::MNK_K>(blockShape)) {
                ConsumeGroupTailBlock(asc::te::get<Gemm::MNK_M>(blockCoord), asc::te::get<Gemm::MNK_N>(blockCoord),
                                      static_cast<uint32_t>(width));
                return;
            }
            const int64_t first = (asc::te::get<Gemm::MNK_M>(blockCoord) + rowStart) * level0_.rotK;
            ConsumeFolded(first, static_cast<uint32_t>(localRows));
            return;
        }
        const RotateQuantTileContext tile{asc::te::get<Gemm::MNK_M>(blockCoord) + rowStart,
                                          asc::te::get<Gemm::MNK_N>(blockCoord), static_cast<uint32_t>(localRows),
                                          static_cast<uint32_t>(asc::te::get<Gemm::MNK_N>(blockShape))};
        RunLevel0Tile(tile);
    } else {
        const auto input = WaitForFixpipe();
        ubBaseOffset_ = input.Addr();
        const int64_t k = asc::te::get<Gemm::MNK_N>(blockShape);
        const uint64_t offset = (asc::te::get<Gemm::MNK_M>(blockCoord) + rowStart) * shape_.b +
                                asc::te::get<Gemm::MNK_B>(blockCoord);
        {
            auto lock = input.LockV();
            if (localRows > 0) {
                if constexpr (IS_HIF4) {
                    this->QuantizeHif4Tile(localRows, k);
                } else {
                    QuantizeRqTile(offset, localRows, k);
                }
            }
        }
        {
            auto lock = input.LockMte3();
            if (localRows > 0) {
                if constexpr (IS_HIF4) {
                    this->StoreHif4Tile(offset, localRows, k);
                } else {
                    StoreRqTile(offset, localRows, k);
                }
            }
            AcknowledgeFixpipe(input);
        }
    }
#endif // __NPU_ARCH__
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::InitGlobalBuffer(MxParams const& params)
{
    cGlobal_ = reinterpret_cast<__gm__ int8_t*>(params.outGmAddr);
    scaleGlobal_ = reinterpret_cast<__gm__ int8_t*>(params.scaleGmAddr);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::InitProblemShape(const ProblemShape& problemShape)
{
    shape_.m = asc::te::get<Gemm::MNK_M>(problemShape);
    shape_.n = asc::te::get<Gemm::MNK_N>(problemShape);
    shape_.b = asc::te::get<Gemm::MNK_B>(problemShape);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::InitQuantParams(bfloat16_t alpha, bool needClamp,
                                                                                int64_t axis, int64_t roundMode,
                                                                                int64_t scaleAlg, float dstTypeMax,
                                                                                float invDstTypeMax)
{
    alpha_ = alpha;
    needClamp_ = needClamp;
    axis_ = axis;
    roundMode_ = roundMode;
    scaleAlg_ = scaleAlg;
    dstTypeMax_ = dstTypeMax;
    invDstTypeMax_ = invDstTypeMax;

    // 进位附加值规则统一为 gelu_tanh 语义（DYN 路径使用）
    addValueBits_ = dstTypeMax_ == FP4_DYNAMIC_SCALE_ALT_MAX ? ADD_VALUE_FOR_BF16_MAN2 : ADD_VALUE_FOR_BF16_MAN1;

    if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
        fpEmax_ = FP4_E2M1_MAX_EXP;
    } else if constexpr (AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value) {
        fpEmax_ = FP8_E4M3_MAX_EXP;
        // FP8 时 host 强制 dstTypeMax=0（下刷的 invDstTypeMax 为 0），cuBLAS 路径按输出 dtype 取 1/dstTypeMax
        invDstTypeMax_ = 1.0f / FP8_E4M3FN_MAX_VALUE;
    } else if constexpr (AscendC::IsSameType<DataTypeOut, fp8_e5m2_t>::value) {
        fpEmax_ = FP8_E5M2_MAX_EXP;
        invDstTypeMax_ = 1.0f / FP8_E5M2_MAX_VALUE;
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::CopyUbToGm(__gm__ int8_t* dst, uint32_t srcUbOffset,
                                                                           uint16_t rows, uint32_t columns,
                                                                           uint32_t srcRowPitch, uint32_t dstRowPitch)
{
    auto ubLayout = Gemm::MakeNDExtLayout<int8_t>(rows, columns, srcRowPitch);
    auto gmLayout = Gemm::MakeNDExtLayout<int8_t>(rows, columns, dstRowPitch);
    auto src = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + srcUbOffset),
                                    ubLayout);
    auto output = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(dst), gmLayout);
    asc::te::copy(asc::te::make_copy(asc::te::copy_ub_to_gm{}), output, src);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void
BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_, EnableLevel0_>::CopyOutputFromUbToGm(
    uint64_t offset, uint16_t blockCount, uint32_t dataSize, uint32_t dstStride)
{
    uint32_t srcUbOffset = Y_UB_OFFSET;
    uint32_t srcStride = dataSize;
    if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
        offset /= FP4_ELEMENTS_PER_BYTE;
        dataSize /= FP4_ELEMENTS_PER_BYTE;
        dstStride /= FP4_ELEMENTS_PER_BYTE;
        srcStride = dataSize;
        if (blockCount > 1 && dataSize < AscendC::ONE_BLK_SIZE) {
            srcUbOffset = X_UB_OFFSET;
            srcStride = AscendC::ONE_BLK_SIZE;
        }
    }
    CopyUbToGm(cGlobal_ + offset, srcUbOffset, blockCount, dataSize, srcStride, dstStride == 0 ? dataSize : dstStride);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void
BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_, EnableLevel0_>::CopyScaleFromUbToGm(
    uint64_t offset, uint32_t srcUbOffset, uint16_t blockCount, uint32_t dataSize, uint32_t dstStride,
    uint32_t srcStride)
{
    CopyUbToGm(scaleGlobal_ + offset, srcUbOffset, blockCount, dataSize, srcStride,
               dstStride == 0 ? dataSize : dstStride);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::CopyPadScaleFromUbToGm(uint64_t offset,
                                                                                       uint32_t nKRatio, uint32_t nkIdx,
                                                                                       uint32_t blkM)
{
    uint16_t firstNum = (nKRatio - nkIdx <= blkM) ? nKRatio - nkIdx : blkM;
    uint16_t rowLoopNum = (firstNum < blkM) ? (blkM - firstNum) / nKRatio : 0;
    uint16_t lastNum = (firstNum < blkM) ? (blkM - firstNum) % nKRatio : 0;

    uint32_t dataSize = firstNum + ((nkIdx + firstNum == nKRatio) ? 1 : 0);
    uint32_t srcOffset = SCALE_BLOCK_UB_OFFSET;
    CopyScaleFromUbToGm(offset, srcOffset, 1, dataSize, dataSize, dataSize);
    offset += dataSize;
    srcOffset += Gemm::CeilAlign<uint32_t>(firstNum + 1, SCALE_STORE_STRIDE);

    if (rowLoopNum > 0) {
        dataSize = nKRatio + 1;
        uint32_t srcStride = Gemm::CeilAlign<uint32_t>(dataSize, SCALE_STORE_STRIDE);
        CopyScaleFromUbToGm(offset, srcOffset, rowLoopNum, dataSize, dataSize, srcStride);
        offset += rowLoopNum * dataSize;
        srcOffset += rowLoopNum * srcStride;
    }

    if (lastNum > 0) {
        CopyScaleFromUbToGm(offset, srcOffset, 1, lastNum, lastNum, lastNum);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ComputeMxQuant(uint32_t totalDataInUB)
{
    const uint32_t totalScale = Gemm::CeilDiv<uint32_t>(totalDataInUB, GROUP_SIZE);
    auto dataLayout = Gemm::MakeNDExtLayout<int8_t>(1, static_cast<int64_t>(totalDataInUB),
                                                    static_cast<int64_t>(totalDataInUB));
    auto scaleLayout = Gemm::MakeNDExtLayout<int8_t>(1, static_cast<int64_t>(totalScale),
                                                     static_cast<int64_t>(totalScale));
    auto srcTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(ubBaseOffset_ + X_UB_OFFSET), dataLayout);
    auto quantYTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + Y_UB_OFFSET), dataLayout);
    auto limitTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(ubBaseOffset_ + LIMIT_UB_OFFSET), scaleLayout);
    auto maxExpTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, uint16_t>(ubBaseOffset_ + MAX_EXP_UB_OFFSET), scaleLayout);
    auto yScaleTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + SCALE_UB_OFFSET), scaleLayout);
    auto reciprocalTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, uint16_t>(ubBaseOffset_ + RECIPROCAL_UB_OFFSET), scaleLayout);

    // MxQuantConfig 由 Init 阶段解析的普通成员在调用点组装（tile 类型不得出现在类作用域）
    // zeroScaleOnZeroExp=false: rotate/gelu_tanh 阵营（sharedExp 判定，仅清零 reciprocal）
    Tile::MxQuantConfig cfg{Tile::MxScaleAlg::OCP, fpEmax_, invDstTypeMax_, addValueBits_, false};
    // The original RotateQuant only rounds subnormal scales up for FP8.
    cfg.roundSubnormalScaleUp = !AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value;
    if (scaleAlg_ == SCALE_ALG_PER_CHANNEL) { // per-channel cuBLAS（仅 FP8）
        cfg.alg = Tile::MxScaleAlg::CUBLAS;
    } else if (scaleAlg_ == SCALE_ALG_OCP) {
        cfg.alg = Tile::MxScaleAlg::OCP;
    } else if (dstTypeMax_ == FP4_E2M1_MAX_VALUE || dstTypeMax_ == FP4_DYNAMIC_SCALE_ALT_MAX) {
        cfg.alg = Tile::MxScaleAlg::DYN_DTYPE_RANGE;
    } else { // FP4 cuBLAS: dstTypeMax in [6, 12], excluding 6 and 7.
        cfg.alg = Tile::MxScaleAlg::CUBLAS;
    }

    Tile::MxQuant<DataTypeOut> mx;
    if (needClamp_) {
        // 钳位链路: limit = absMax * alpha；useExp: OCP 取 limit 指数字段，其余取 limit 全位
        mx.GroupMaxExp(srcTensor, maxExpTensor, limitTensor, totalDataInUB, alpha_, scaleAlg_ == SCALE_ALG_OCP);
    } else {
        // useAbs: OCP 取指数字段，cuBLAS/Dyn 取绝对值位
        mx.GroupMaxExp(srcTensor, maxExpTensor, totalDataInUB, scaleAlg_ != SCALE_ALG_OCP);
    }
    if constexpr (EnableLevel0_) {
        AscendC::PipeBarrier<PIPE_V>();
    }
    if constexpr (EnableLevel0_ && AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
        cfg.zeroScaleOnZeroExp = cfg.alg == Tile::MxScaleAlg::OCP;
        if (cfg.alg == Tile::MxScaleAlg::CUBLAS) {
            if ASCEND_IS_AIV {
                asc_vf_call<GenDualFp4CublasScaleVf>(
                    reinterpret_cast<__ubuf__ uint16_t*>(maxExpTensor.data().get()),
                    reinterpret_cast<__ubuf__ uint8_t*>(yScaleTensor.data().get()),
                    reinterpret_cast<__ubuf__ uint16_t*>(reciprocalTensor.data().get()), totalScale, dstTypeMax_);
            }
        } else {
            mx.GenScale(maxExpTensor, yScaleTensor, reciprocalTensor, cfg, totalScale);
        }
    } else {
        mx.GenScale(maxExpTensor, yScaleTensor, reciprocalTensor, cfg, totalScale);
    }
    if constexpr (EnableLevel0_) {
        AscendC::PipeBarrier<PIPE_V>();
    }

    Tile::MxQuantFp4RoundMode fp4RoundMode = Tile::MxQuantFp4RoundMode::RINT;
    if (roundMode_ == MODE_FLOOR) {
        fp4RoundMode = Tile::MxQuantFp4RoundMode::FLOOR;
    } else if (roundMode_ == MODE_ROUND) {
        fp4RoundMode = Tile::MxQuantFp4RoundMode::ROUND;
    }
    if (needClamp_) {
        mx.Quantize(srcTensor, reciprocalTensor, limitTensor, quantYTensor, totalDataInUB, fp4RoundMode);
    } else {
        mx.Quantize(srcTensor, reciprocalTensor, quantYTensor, totalDataInUB, fp4RoundMode);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ClearScaleBlock(uint32_t blkM)
{
    uint32_t count = blkM * SCALE_STORE_STRIDE;
    auto layout = Gemm::MakeNDExtLayout<int8_t>(1, count, count);
    auto scaleBlock = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + SCALE_BLOCK_UB_OFFSET), layout);
    Gemm::Tile::FillUb<int8_t>::FillWithValue(scaleBlock, 0);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ComputeTransLayout(uint16_t mSize, uint16_t scaleBlockN)
{
    // scale 布局: (M, scaleBlockN) -> (M, 32B 行块)，供 MTE 按行距 SCALE_STORE_STRIDE 搬运
    auto srcLayout = Gemm::MakeNDExtLayout<int8_t>(static_cast<int64_t>(mSize), static_cast<int64_t>(scaleBlockN),
                                                   static_cast<int64_t>(scaleBlockN));
    auto srcTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + SCALE_UB_OFFSET), srcLayout);
    auto dstLayout = Gemm::MakeNDExtLayout<int8_t>(static_cast<int64_t>(mSize),
                                                   static_cast<int64_t>(AscendC::ONE_BLK_SIZE),
                                                   static_cast<int64_t>(AscendC::ONE_BLK_SIZE));
    auto dstTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + SCALE_BLOCK_UB_OFFSET), dstLayout);
    Tile::MxQuant<DataTypeOut> mx;
    mx.TransScaleLayout(srcTensor, dstTensor, mSize, scaleBlockN);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::TransFp4Output(uint16_t mSize, uint16_t kSize)
{
    uint32_t packedBytes = kSize / FP4_ELEMENTS_PER_BYTE;
    auto srcLayout = Gemm::MakeNDExtLayout<int8_t>(mSize, packedBytes, Gemm::Align16(packedBytes));
    auto dstLayout = Gemm::MakeNDExtLayout<int8_t>(mSize, packedBytes, Gemm::Align32(packedBytes));
    auto src = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + Y_UB_OFFSET),
                                    srcLayout);
    auto dst = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + X_UB_OFFSET),
                                    dstLayout);
    Tile::MxQuant<DataTypeOut> mx;
    mx.TransFp4OutLayout(src, dst, mSize, kSize);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::PadScale(uint32_t nKRatio, uint32_t nkIdx,
                                                                         uint32_t blkM)
{
    if ASCEND_IS_AIC {
        return;
    }
    auto srcLayout = Gemm::MakeNDExtLayout<int8_t>(1, blkM, blkM);
    auto dstLayout = Gemm::MakeNDExtLayout<int8_t>(1, blkM * SCALE_STORE_STRIDE, blkM * SCALE_STORE_STRIDE);
    auto src = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + SCALE_UB_OFFSET), srcLayout);
    auto dst = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + SCALE_BLOCK_UB_OFFSET), dstLayout);
    uint16_t firstNum = (nKRatio - nkIdx <= blkM) ? nKRatio - nkIdx : blkM;
    uint16_t rowLoopNum = (firstNum < blkM) ? (blkM - firstNum) / nKRatio : 0;
    uint16_t lastNum = (firstNum < blkM) ? (blkM - firstNum) % nKRatio : 0;
    asc_vf_call<PadScaleVf>(reinterpret_cast<__ubuf__ int8_t*>(src.data().get()),
                            reinterpret_cast<__ubuf__ int8_t*>(dst.data().get()), nKRatio, firstNum, lastNum,
                            rowLoopNum);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__simd_vf__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                 EnableLevel0_>::PadScaleVf(__ubuf__ int8_t* scaleAddr,
                                                                            __ubuf__ int8_t* scaleBlkAddr,
                                                                            uint32_t nKRatio, uint16_t firstNum,
                                                                            uint16_t lastNum, uint16_t rowLoopNum)
{
    // ClearScaleBlock provides the zero padding; each staged row starts at a 32-byte boundary.
    DataCopyByCount(scaleBlkAddr, scaleAddr, firstNum);
    scaleAddr += firstNum;
    scaleBlkAddr += (firstNum + SCALE_STORE_STRIDE) / SCALE_STORE_STRIDE * SCALE_STORE_STRIDE;

    for (uint16_t mIdx = 0; mIdx < rowLoopNum; ++mIdx) {
        DataCopyByCount(scaleBlkAddr, scaleAddr, nKRatio);
        scaleAddr += nKRatio;
        scaleBlkAddr += (nKRatio + SCALE_STORE_STRIDE) / SCALE_STORE_STRIDE * SCALE_STORE_STRIDE;
    }

    if (lastNum > 0) {
        DataCopyByCount(scaleBlkAddr, scaleAddr, lastNum);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__simd_callee__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                     EnableLevel0_>::DataCopyByCount(__ubuf__ int8_t* dstAddr,
                                                                                     __ubuf__ int8_t* srcAddr,
                                                                                     uint32_t count)
{
    constexpr uint32_t VF_LEN_8 = asc::te::get_vf_len() / sizeof(uint8_t);
    uint16_t loopNum = (count + VF_LEN_8 - 1) / VF_LEN_8;
    AscendC::Reg::RegTensor<int8_t> value;
    AscendC::Reg::UnalignReg unalign;
    for (uint16_t i = 0; i < loopNum; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<int8_t>(count);
        AscendC::Reg::LoadUnAlignPre(unalign, srcAddr + i * VF_LEN_8);
        AscendC::Reg::LoadUnAlign(value, unalign, srcAddr + i * VF_LEN_8);
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(dstAddr + i * VF_LEN_8, value, mask);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__simd_vf__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                 EnableLevel0_>::ZeroNormalizedPaddingVf(__ubuf__ uint8_t* scaleBlkAddr,
                                                                                         uint16_t rows,
                                                                                         uint16_t paddingColumn)
{
    AscendC::Reg::RegTensor<uint8_t> zero;
    AscendC::Reg::Duplicate(zero, 0);
    for (uint16_t row = 0; row < rows; ++row) {
        auto rowAddr = scaleBlkAddr + static_cast<uint32_t>(row) * SCALE_STORE_STRIDE + paddingColumn;
        AscendC::Reg::UnalignRegForStore unalign;
        AscendC::Reg::StoreUnAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(rowAddr, zero, unalign, 1);
        AscendC::Reg::StoreUnAlignPost<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(rowAddr, unalign, 0);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::CollectLevel0Panels(const RotateQuantTileContext& tile,
                                                                                    const Gemm::BufferSlot& firstInput,
                                                                                    const Gemm::BufferSlot& firstBank)
{
    auto input = firstInput;
    uint32_t col = 0;
    for (;;) {
        {
            auto lock = input.LockV();
            auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(input.Addr());
            for (uint32_t row = 0; row < tile.rows; row += MAX_NORMALIZED_ROWS) {
                const uint32_t bankOffset = (row / MAX_NORMALIZED_ROWS) * level0_.workspaceStride;
                auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(firstBank.Addr() + bankOffset);
                asc_vf_call<CopyPanelVf>(src + row * level0_.inputPitch, dst + col,
                                         Gemm::Min(tile.rows - row, MAX_NORMALIZED_ROWS), level0_.inputPitch,
                                         level0_.rotK);
            }
        }
        {
            auto lock = input.LockMte3();
            AcknowledgeFixpipe(input);
        }
        col += level0_.rotK;
        if (col >= tile.validCols) {
            break;
        }
        input = WaitForFixpipe();
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::RunLevel0Tile(const RotateQuantTileContext& tile)
{
    if (tile.validCols == 0) {
        return;
    }
    const auto firstInput = WaitForFixpipe();
    ProcessLevel0Banks(tile, firstInput);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
template <typename TileContext>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ProcessLevel0Banks(const TileContext& tile,
                                                                                   const Gemm::BufferSlot& input)
{
    const uint32_t rows = tile.rows;
    const bool twoBanks = rows > MAX_NORMALIZED_ROWS;
    const uint32_t lastIndex = twoBanks ? 1U : (level0_.workspaceStride ? nextLevel0Bank_ : 0U);
    const auto lastBank = GetLevel0Bank(lastIndex);
    nextLevel0Bank_ ^= 1U;
    if (rows == 0) {
        CollectLevel0Panels(tile, input, lastBank); // Both AIVs must acknowledge even when only one received rows.
        return;
    }
    const auto lastTile = GetLevel0Tile(tile, twoBanks ? MAX_NORMALIZED_ROWS : 0U);
    {
        auto lastLock = lastBank.LockV();
        if (twoBanks) {
            const auto firstBank = GetLevel0Bank(0);
            const auto firstTile = GetLevel0Tile(tile, 0);
            {
                auto firstLock = firstBank.LockV();
                CollectLevel0Panels(tile, input, firstBank);
                PrepareLevel0Tile(firstTile, firstBank);
            }
            // MTE3 can write this bank while V processes the last bank.
            FinishLevel0Tile(firstTile, firstBank);
        } else {
            CollectLevel0Panels(tile, input, lastBank);
        }
        PrepareLevel0Tile(lastTile, lastBank);
    }
    FinishLevel0Tile(lastTile, lastBank);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::PrepareLevel0Tile(const RotateQuantTileContext& tile,
                                                                                  const Gemm::BufferSlot& bank)
{
    ubBaseOffset_ = bank.Addr();
    auto input = reinterpret_cast<__ubuf__ bfloat16_t*>(ubBaseOffset_);
    if (tile.validCols < NORMALIZED_COLS) {
        asc_vf_call<PadTailVf>(input, tile.rows, tile.validCols);
    }
    AscendC::PipeBarrier<PIPE_V>();
    ClampNormalizedInput(tile.rows, level0_);
    if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
        auto scale = reinterpret_cast<__ubuf__ float*>(ubBaseOffset_ + level0_.level0ScaleUbOffset);
        asc_vf_call<NormalizeVf>(input, scale, tile.rows);
        ComputeNormalizedTile(tile);
    } else {
        // Reuse MX scratch for maxima and the per-row exact-division flags.
        auto scratch = reinterpret_cast<__ubuf__ float*>(ubBaseOffset_ + LIMIT_UB_OFFSET);
        asc_vf_call<MaximaVf>(input, scratch, tile.rows);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<ScalesVf>(scratch, tile.rows);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::FinishLevel0Tile(const RotateQuantTileContext& tile,
                                                                                 const Gemm::BufferSlot& bank)
{
    if constexpr (!AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
        uint32_t exactRows;
        {
            auto lock = bank.Lock<PIPE_S>();
            exactRows = ReadExactRowMask(tile.rows);
        }
        {
            auto lock = bank.LockV();
            NormalizeFp8(tile.rows, exactRows);
            ComputeNormalizedTile(tile);
        }
    }
    auto lock = bank.LockMte3();
    StoreLevel0Scale(tile, level0_);
    StoreNormalizedTile(tile);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::CollectLevel0Panels(const FoldedTileContext& tile,
                                                                                    const Gemm::BufferSlot& input,
                                                                                    const Gemm::BufferSlot& firstBank)
{
    const uint32_t width = tile.width;
    const uint32_t blocks = tile.rows;
    {
        auto lock = input.LockV();
        auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(input.Addr());
        auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(firstBank.Addr());
        if (blocks > 0) {
            asc_vf_call<CopyPanelVf>(src, dst, Gemm::Min(blocks, MAX_NORMALIZED_ROWS), width, width);
        }
        if (blocks > MAX_NORMALIZED_ROWS) {
            auto next = reinterpret_cast<__ubuf__ bfloat16_t*>(firstBank.Addr() + level0_.workspaceStride);
            asc_vf_call<CopyPanelVf>(src + MAX_NORMALIZED_ROWS * width, next, blocks - MAX_NORMALIZED_ROWS, width,
                                     width);
        }
    }
    auto lock = input.LockMte3();
    AcknowledgeFixpipe(input);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ConsumeFolded(int64_t firstElement, uint32_t halfRows)
{
    const auto input = WaitForFixpipe();
    const uint32_t width = Gemm::Min<int64_t>(shape_.n, NORMALIZED_COLS);
    const uint32_t blocks = halfRows * level0_.rotK / width;
    ProcessLevel0Banks(FoldedTileContext{firstElement, width, blocks}, input);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::ClampNormalizedInput(uint32_t rows,
                                                                                     const Level0Params& level0)
{
    if (!level0.needClamp) {
        return;
    }
    auto inputLayout = Gemm::MakeNDExtLayout<bfloat16_t>(rows, NORMALIZED_COLS, NORMALIZED_COLS);
    auto input = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(ubBaseOffset_ + X_UB_OFFSET), inputLayout);
    auto inputAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(input.data().get());
    auto groupLayout = Gemm::MakeNDExtLayout<int8_t>(1, rows * GROUPS_PER_BLOCK, rows * GROUPS_PER_BLOCK);
    auto limit = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(ubBaseOffset_ + LIMIT_UB_OFFSET), groupLayout);
    auto maxExp = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, uint16_t>(ubBaseOffset_ + MAX_EXP_UB_OFFSET), groupLayout);
    Tile::MxQuant<DataTypeOut> mx;
    // Only the BF16 limits are consumed here; MX computes its own exponents after level0.
    mx.GroupMaxExp(input, maxExp, limit, rows * NORMALIZED_COLS, level0.alpha, false);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<ClampVf>(inputAddr, reinterpret_cast<__ubuf__ bfloat16_t*>(limit.data().get()),
                         rows * (NORMALIZED_COLS / CLAMP_ELEMENTS_PER_ITERATION));
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_, typename FusionOp_, bool EnableLevel0_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_, FusionOp_,
                                                EnableLevel0_>::StoreLevel0Scale(const RotateQuantTileContext& tile,
                                                                                 const Level0Params& level0)
{
    const uint64_t gmOffset = (static_cast<uint64_t>(tile.mStart) * level0.scalesPerRow +
                               tile.nStart / NORMALIZED_COLS) *
                              sizeof(float);
    auto ubLayout = Gemm::MakeNDExtLayout<int8_t>(tile.rows, sizeof(float), SCALE_ROW_BYTES);
    auto gmLayout = Gemm::MakeNDExtLayout<int8_t>(tile.rows, sizeof(float),
                                                  (tile.contiguousBlocks ? 1 : level0.scalesPerRow) * sizeof(float));
    auto src = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubBaseOffset_ + level0.level0ScaleUbOffset), ubLayout);
    auto dst = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ int8_t*>(level0.scaleGmAddr) + gmOffset),
        gmLayout);
    asc::te::copy(asc::te::make_copy(asc::te::copy_ub_to_gm{}), dst, src);
}

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
