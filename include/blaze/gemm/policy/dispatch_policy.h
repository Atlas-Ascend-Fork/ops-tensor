/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dispatch_policy.h
 * \brief
 */
#pragma once

#include "blaze/gemm/utils/common_utils.h"

namespace Blaze {
namespace Gemm {

/* block schedule policies */
struct KernelMmadWithScaleMx {};        // Multi-block with Mx scale
struct KernelGroupedMmadWithScaleMx {}; // Grouped multi-block with Mx scale
// Grouped MX schedule with FP32 partials exchanged between AIC and AIV.
struct KernelGroupedMmadWithDualLevelScaleMx {};
// QBMM dual-level schedule with FP32 partials exchanged between AIC and AIV.
struct KernelQbmmWithDualLevelScaleMx {};

struct KernelMmadWithScaleMxWithoutBatch {};           // Multi-block with Mx scale, without batch broadcast
struct KernelGroupedMmadWithScaleMxActivationQuant {}; // Grouped Mx matmul with AIV activation and quantization
struct KernelMmadWithScaleMxActivationQuant {}; // Multi-block with Mx scale, AIC+AIV fusion (gelu/swiglu + mx quant)
struct KernelMmadWithScaleFixpipeQuant {};      // Multi-block with fixpipe quant scale (A8W8 fixpipe)
struct KernelMmadWithScaleFixpipeQuantWithoutBatch {}; // Multi-block with fixpipe quant scale, without batch broadcast
struct KernelGroupedMmadWithScaleFixpipeQuant {};      // Grouped S8S4 with fixpipe per-channel/per-group scale
struct KernelGroupedMmadFixpipeQuant {};           // Grouped multi-block with fixpipe quant scale (A8W8 fixpipe GMM)
struct KernelMmadWithScaleMix {};                  // QBMM with AIC accumulation and AIV dequantization
struct KernelGroupedMmadWithScaleMixInplaceAdd {}; // K-grouped inplace addfixpipe T-C
struct KernelMmadWithScaleMixWithoutBatch {};      // Single-batch QBMM with AIV dequantization
struct KernelMultiBlockStreamK {};                 // Multi-tile transfer with K-axis spliting and caching
struct KernelQbmmMultiBlockStreamK {};             // QBMM MX StreamK schedule
struct KernelQbmmPertensorMultiBlockStreamK {};    // QBMM per-tensor StreamK schedule
struct KernelMmadMultiBlockBasic {};               // Multi-tile basic
struct KernelMmadWithEpilogue {};                  // Matmul with a dedicated AIV epilogue
struct KernelMmadFmmWithScaleAdd {};               // Fused matmul with scale/add epilogue
struct KernelConfidenceHeadMix {};                 // GEMV with a confidence-head epilogue
struct KernelMmadSyrk {};                          // Symmetric rank-k update, single nd2nz fetch per row-block
struct KernelMmadSymm {};                          // Symmetric-matrix multiply, triangle-aware A fetch (zn2nz duality)
struct KernelIterBatchBroadcast {};                // Multi-tile batchMatmul broadcast + iterbatch
struct KernelIterBatch {};                         // Multi-tile batchMatmul iterbatch
struct KernelMmadMultiBlockBmmBroadcast {};        // Multi-tile batchMatmul broadcast
struct KernelMmadMultiBlockAFullLoad {};           // Multi-tile aFullLoad
struct KernelMmadMultiBlockBFullLoad {};           // Multi-tile fullLoad
struct KernelMmadMultiBlockFixpipeOpti {};         // Multi-tile FixpipeOpti
struct KernelMmadMultiBlockTBMM {};                // tbmm schedule
struct KernelMmadMultiBlockTQBMM {};               // tqbmm schedule
struct KernelMmadMultiBlockTQBMMFixpipeQuant {};   // tqbmm fixpipe quant schedule (HIFP8)
struct KernelMmadMultiBlockTQBMMMx {};             // tqbmm mix schedule (FP8 per-token dequant)
struct KernelMixWithWeightPrologue {};             // Mix matmul with AIV weight preprocessing
struct KernelMixWithWeightPergroupPrologue {};     // Mix matmul with AIV per-group weight dequant preprocessing
struct KernelWqgmmMxMix {};                        // Grouped MX mix kernel with AIV weight preprocessing
struct KernelGmmSwiGluMixMx {};                    // MIX AIC+AIV schedule for GroupedMatmul + SwiGLU + MX quant
struct KernelGmmSwiGluMix {};                      // INT8 grouped matmul, weighted SwiGLU and whole-row INT8 quant
struct KernelMatmulEmuSplitWeight {};              // Double bf16 matmul to simulate fp32 (AIC+AIV)
struct KernelMatmulFp32EmuBf16 {};        // BF16x9 matmul to emulate fp32 (AIV split prologue + AIC 3-bucket mmad)
struct KernelMmadWithScaleMxMix {};       // Multi-block with Mx scale, epilogue after block mmad
struct KernelQgmmMxMixFinalizeRouting {}; // MIX AIC+AIV schedule for GroupedMatmulFinalizeRouting MX
// MIX AIC+AIV schedule for GroupedMatmulFinalizeRouting per-token dequant (INT8/FP8/HIFLOAT8
// full-quantization, L0C -> UB splitM -> vector dequant + logit muls + routing scatter).
struct KernelQgmmMixPertokenFinalizeRouting {};
struct KernelGroupedMmadNoQuant {};       // Grouped multi-block without quantization
struct KernelWqgmmMixAntiquant {};        // Grouped vector antiquant
struct KernelMmadAPrefetchBAntiquant {};  // AIV weight dequantization and AIC matrix multiplication
struct KernelMmadRotateDualLevelQuant {}; // Rotation matmul with dual-level quantization

enum class MatmulOutputMode : std::uint8_t { OVERWRITE = 0, INPLACE_ADD = 1, INPLACE_ADD_UB = 2 };
enum class MatMulL0C2Out : std::uint8_t { ON_THE_FLY = 0, ND_FIXPIPE_1_1 = 1, ND_FIXPIPE_1_2 = 2 };

/**
 * @struct MatmulWithScaleFixpipeQuant
 * @brief Quantized fixpipe matmul with scale and fixpipe dequant (Tensor API / Blaze)
 * @param [in] FullLoadMode_: full-load mode, 0 = none, A_FULL_LOAD_MODE = A full load
 * @param [in] AtomicAdd_: whether to enable atomic add on output
 * @param [in] ScheduleType_: kernel schedule tag, default KernelMmadWithScaleFixpipeQuant
 * @param [in] GmmArrayPtr_: grouped shape array pointer type, preserving the caller's address space
 * @param [in] IsTensorList_: QGMM Cube A/B/C arguments are TensorList descriptor pointers when true (default)
 *                            and direct GM data pointers when false.
 */
template <uint64_t FullLoadMode_ = 0, bool AtomicAdd_ = false, class ScheduleType_ = KernelMmadWithScaleFixpipeQuant,
          class GmmArrayPtr_ = __gm__ int32_t*, uint64_t NonContiguousType_ = 0, bool IsTensorList_ = true>
struct MatmulWithScaleFixpipeQuant {
    using ScheduleType = ScheduleType_;
    using GmmArrayPtr = GmmArrayPtr_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr bool IS_ATOMIC_ADD = AtomicAdd_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
    static constexpr bool IS_TENSOR_LIST = IsTensorList_;
};

/**
 * @struct MatmulWithScaleMix
 * @brief MIX matmul with Fixpipe transfer to UB and dequantization on AIV (Tensor API / Blaze)
 * @param [in] FullLoadMode_: full-load mode, 0 = none, A_FULL_LOAD_MODE = A full load
 * @param [in] AtomicAdd_: whether to enable atomic add on output
 */
template <uint64_t FullLoadMode_ = 0, bool AtomicAdd_ = false, class ScheduleType_ = KernelMmadWithScaleMix,
          uint64_t NonContiguousType_ = 0>
struct MatmulWithScaleMix {
    using ScheduleType = ScheduleType_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr bool IS_ATOMIC_ADD = AtomicAdd_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
};

/**
 * @struct MatmulWithScaleMx
 * @brief Mx Matrix multiplication with scaleA and scaleB
 */
template <uint64_t FullLoadMode_ = 0, bool AtomicAdd_ = false, class ScheduleType_ = KernelMmadWithScaleMx,
          uint64_t L0C2UBMode_ = L0C2UB_MODE_NONE, uint64_t NonContiguousType_ = 0, bool ConcatN_ = false>
struct MatmulWithScaleMx {
    using ScheduleType = ScheduleType_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr bool IS_ATOMIC_ADD = AtomicAdd_;
    static constexpr uint64_t L0C2UB_MODE = L0C2UBMode_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
    // Concat-N layout: the mmad produces [gate|linear] concatenated N columns, so the
    // epilogue consumes an N/2-wide output. Orthogonal to the kernel family tag.
    static constexpr bool CONCAT_N = ConcatN_;
};

template <class Policy, class = void>
struct IsL0CPingpongPolicy {
    static constexpr bool value = false;
};

template <class Policy>
struct IsL0CPingpongPolicy<Policy, decltype(void(Policy::IS_L0C_PINGPONG))> {
    static constexpr bool value = Policy::IS_L0C_PINGPONG;
};

enum class WeightPrologueMxKSchedule : std::uint8_t { FIXED, DYNAMIC };
enum class WeightPrologueMxScaleBSource : std::uint8_t { AIC, AIV };
enum class WeightPrologueMxOutput : std::uint8_t { GM, DEFERRED_UB };

/**
 * @struct WeightQuantMxPolicy
 * @brief MX 权重前处理策略，声明调度类型、K 调度方式、ScaleB 生产方和结果输出方式。
 */
template <class ScheduleType_, WeightPrologueMxKSchedule KSchedule_, WeightPrologueMxScaleBSource ScaleBSource_,
          WeightPrologueMxOutput Output_ = WeightPrologueMxOutput::GM, bool SingleAiv_ = false>
struct WeightQuantMxPolicy {
    using ScheduleType = ScheduleType_;
    static constexpr auto K_SCHEDULE = KSchedule_;
    static constexpr auto SCALE_B_SOURCE = ScaleBSource_;
    static constexpr auto OUTPUT = Output_;
    static constexpr bool SINGLE_AIV = SingleAiv_;
};

/**
 * @brief QBMM MX weight prologue with fixed K blocking and AIC ScaleB loads.
 */
using MatmulWithWeightQuantMx = WeightQuantMxPolicy<KernelMixWithWeightPrologue, WeightPrologueMxKSchedule::FIXED,
                                                    WeightPrologueMxScaleBSource::AIC>;

/**
 * @struct MatmulFp32EmuBf16Policy
 * @brief FP32-emulated BF16x9 matrix multiplication.
 *        The AIV split prologue splits each FP32 operand into three BF16
 *        components (the two residual components in the 2^8 domain) and
 *        stores them into the GM workspace; the AIC block streams them back
 *        (L1/L0), issues nine BF16 mmads grouped into three scale-consistent
 *        L0C accumulators and fixpipes them into the workspace; the epilogue
 *        merges the buckets with exact power-of-two rescales:
 *        acc0 = A0B0; acc1 = A0B1 + A1B0 + A0B2 + A2B0;
 *        acc2 = A1B1 + A1B2 + A2B1 + A2B2;
 *        C = acc0 + acc1*2^-8 + acc2*2^-16 (compensated evaluation).
 *        Phase synchronization is SyncAll full-core barriers in the kernel
 *        layer (serial three-phase schedule); the components carry no
 *        cross-core synchronization. The workspace layout contract lives in
 *        blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h.
 */
struct MatmulFp32EmuBf16Policy {
    using ScheduleType = KernelMatmulFp32EmuBf16;
};

/**
 * @struct MatmulWithWeightQuantPergroup
 * @brief T-CG weight-only per-group quantized matrix multiplication.
 *        AIV converts FP4 weights (FLOAT4_E2M1) + per-group scale (BFLOAT16/FLOAT16) to FP8, writes to L1.
 *        AIC performs FP8 x FP8 matmul with per-channel output quant via yScale (UINT64/INT64) in fixpipe.
 *        Formula: out = (x1 @ (x2 * x2Scale)) * yScale
 */
struct MatmulWithWeightQuantPergroup {
    using ScheduleType = KernelMixWithWeightPergroupPrologue;
};

/**
 * @brief Dispatch policy for grouped MX weight-quant matrix
 * multiplication.
 */
using GroupedMatmulWithWeightQuantMx = WeightQuantMxPolicy<KernelWqgmmMxMix, WeightPrologueMxKSchedule::DYNAMIC,
                                                           WeightPrologueMxScaleBSource::AIV>;
using GroupedMatmulWithWeightQuantMxSingleAiv = WeightQuantMxPolicy<
    KernelWqgmmMxMix, WeightPrologueMxKSchedule::DYNAMIC, WeightPrologueMxScaleBSource::AIV, WeightPrologueMxOutput::GM,
    true>;

enum class MxPipelineMode : uint32_t { ParameterDriven = 0U, Aligned = 2U, OperandTriple = 3U, WeightQuad = 4U };

constexpr uint64_t MX_WEIGHT_DEFAULT_SCALE_WINDOW_K = 4096UL;
constexpr uint64_t MX_WEIGHT_QUAD_SCALE_WINDOW_K = 1024UL;
constexpr uint64_t MX_WEIGHT_MAX_K_TILE = 512UL;

// Unlike the parameter-driven parent policy, this policy selects staged operand/weight reuse.
// Pipeline denotes the Aligned, OperandTriple or WeightQuad loading/compute schedule.
// Mode determines buffer counts; physical addresses are owned by BlockMmad.
template <uint32_t Mode_, bool IsSingleMultiSingle_ = false>
struct GroupedMatmulWithWeightQuantMxPipeline : GroupedMatmulWithWeightQuantMx {
    static constexpr uint32_t MODE = Mode_;
    static constexpr bool IS_SINGLE_MULTI_SINGLE = IsSingleMultiSingle_;
    static constexpr bool IS_MX_PIPELINE = true;
    static constexpr uint64_t WEIGHT_STAGES = Mode_ == static_cast<uint32_t>(MxPipelineMode::WeightQuad) ?
                                                  QUADRUPLE_BUFFER_COUNT :
                                                  (Mode_ == static_cast<uint32_t>(MxPipelineMode::OperandTriple) ?
                                                       TRIPLE_BUFFER_COUNT :
                                                       DOUBLE_BUFFER_COUNT);
    static constexpr uint64_t SCALE_STAGES = Mode_ == static_cast<uint32_t>(MxPipelineMode::WeightQuad) ?
                                                 QUADRUPLE_BUFFER_COUNT :
                                                 DOUBLE_BUFFER_COUNT;
    static constexpr uint64_t SCALE_WINDOW_K = Mode_ == static_cast<uint32_t>(MxPipelineMode::WeightQuad) ?
                                                   MX_WEIGHT_QUAD_SCALE_WINDOW_K :
                                                   MX_WEIGHT_DEFAULT_SCALE_WINDOW_K;
};

// Finalize routing uses dynamic K blocking with AIC ScaleB loads and a deferred AIV epilogue.
using GroupedMatmulFinalizeRoutingWithWeightQuantMx = WeightQuantMxPolicy<
    KernelWqgmmMxMix, WeightPrologueMxKSchedule::DYNAMIC, WeightPrologueMxScaleBSource::AIC>;

/**
 * @brief Grouped MX weight conversion with AIC ScaleB and deferred UB output for an epilogue.
 */
using GroupedMatmulSwigluWithWeightQuantMx = WeightQuantMxPolicy<KernelWqgmmMxMix, WeightPrologueMxKSchedule::DYNAMIC,
                                                                 WeightPrologueMxScaleBSource::AIC,
                                                                 WeightPrologueMxOutput::DEFERRED_UB>;

/**
 * @struct GroupedMatmulWithScaleMx
 * @brief Grouped Mx matrix multiplication with scaleA and scaleB
 */
template <uint64_t FullLoadMode_ = 0, bool AtomicAdd_ = false, class ScheduleType_ = KernelGroupedMmadWithScaleMx,
          bool IsDualLevel_ = false, bool SplitOutput_ = false>
struct GroupedMatmulWithScaleMx {
    using ScheduleType = ScheduleType_;
    static constexpr bool IS_DUAL_LEVEL = IsDualLevel_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr bool IS_ATOMIC_ADD = AtomicAdd_;
    static constexpr bool SPLIT_OUTPUT = SplitOutput_;
};

/**
 * @struct MatmulWithScaleMxL0CPingpong
 * @brief Mx matrix multiplication with L0C ping-pong perf schedule.
 */
template <uint64_t FullLoadMode_ = 0, bool AtomicAdd_ = false, class ScheduleType_ = KernelMmadWithScaleMx>
struct MatmulWithScaleMxL0CPingpong {
    using ScheduleType = ScheduleType_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr bool IS_ATOMIC_ADD = AtomicAdd_;
    static constexpr bool IS_L0C_PINGPONG = true;
};

/**
 * @struct MatmulMultiBlockWithStreamK
 * @brief Matrix multiplication split k axis processing structure, no quant, no bias, implemented base on layout
 * @param [in] FixpOpti_: enum, judge if enabling fixp align optimize, default is ON_THE_FLY
 * @param [in] FusedOpType_: execute fusion after mmad , default is 0
 * @param [in] KernelSchedule_: mmad dispatch policy
 */
template <MatMulL0C2Out FixpOpti_ = MatMulL0C2Out::ON_THE_FLY, uint64_t FusedOpType_ = 0,
          class KernelSchedule_ = KernelMultiBlockStreamK>
struct MatmulMultiBlockWithStreamK {
    using ScheduleType = KernelSchedule_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;
    static constexpr MatMulL0C2Out FIXP_OPTI = FixpOpti_;
};

/**
 * @struct MatmulMultiBlockWithStreamKSplitK
 * @brief Matrix multiplication split k axis processing structure, no quant, no bias, implemented base on layout
 * @param [in] FixpOpti_: enum, judge if enabling fixp align optimize, default is ON_THE_FLY
 * @param [in] IsSplitSinglecoreK_: indicate whether splited singlecorek is enabled，default is true(split single
 * core k)
 *  @param [in] KernelSchedule_: mmad dispatch policy
 */
template <MatMulL0C2Out FixpOpti_ = MatMulL0C2Out::ON_THE_FLY, bool IsSplitSinglecoreK_ = true,
          class KernelSchedule_ = KernelMultiBlockStreamK>
struct MatmulMultiBlockWithStreamKSplitK {
    using ScheduleType = KernelSchedule_;
    static constexpr MatMulL0C2Out FIXP_OPTI = FixpOpti_;
    static constexpr bool IS_SPLIT_SINGLECORE_K = IsSplitSinglecoreK_;
};

/**
 * @struct MatmulMultiBlockBasic
 * @brief Matrix multiplication multi-block structure, no quant, implemented based on Layout
 * @param [in] FullLoadMode_: mode of full load, default is 0(no full load)
 * @param [in] FusedOpType_: execute fusion after mmad , default is 0
 * @param [in] KernelSchedule_: mmad dispatch policy
 * @param [in] NonContiguousType_: matmul support non-contiguous scene such as: slice, transpose
 * @param [in] OutputMode_: grouped matmul output mode, default is overwrite
 */
template <uint64_t FullLoadMode_ = 0, uint64_t FusedOpType_ = 0, class KernelSchedule_ = KernelMmadMultiBlockBasic,
          uint64_t NonContiguousType_ = 0, MatmulOutputMode OutputMode_ = MatmulOutputMode::OVERWRITE>
struct MatmulMultiBlockBasic {
    using ScheduleType = KernelSchedule_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
    static constexpr MatmulOutputMode OUTPUT_MODE = OutputMode_;
};

/**
 * @struct MatmulEmuSplitWeightPolicy
 * @brief Dual matmul add dispatch policy for AIC+AIV fused dual-weight matmul (Tensor API / Blaze)
 */
struct MatmulEmuSplitWeightPolicy {
    using ScheduleType = KernelMatmulEmuSplitWeight;
};

/**
 * @struct ConfidenceHeadFusedPolicy
 * @brief Full-load GEMV dispatch policy with optional Markov features and a confidence-head epilogue.
 */
template <uint32_t FullLoadMode_ = A_FULL_LOAD_MODE, bool IsAtomicAdd_ = false, bool HasMarkov_ = false>
struct ConfidenceHeadFusedPolicy {
    using ScheduleType = KernelConfidenceHeadMix;
    static constexpr uint32_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr bool IS_ATOMIC_ADD = IsAtomicAdd_;
    static constexpr bool HAS_MARKOV = HasMarkov_;
};

/**
 * @struct BatchMatmulIterbatchBroadcast
 * @brief Matrix multiplication with batch broadcast, no quant, implemented based on Layout
 * @param [in] ABroadcast: A tensor needs broadcast
 * @param [in] BBroadcast: B tensor needs broadcast
 */
template <bool ABroadcast_, bool BBroadcast_>
struct MatmulIterBatchBroadcast {
    using ScheduleType = KernelIterBatchBroadcast;
    static constexpr bool A_BROADCAST = ABroadcast_;
    static constexpr bool B_BROADCAST = BBroadcast_;
};

/**
 * @struct MatmulIterBatch
 * @brief BatchMatMul with iterbatch L1/L0 pipelining and cross-tile preload,
 *        ON_THE_FLY or ND_FIXPIPE_1_2 out mode
 * @param [in] FixpOpt_: L0C out mode, ON_THE_FLY (AIC fixpipe to GM) or ND_FIXPIPE_1_2 (MIX,
 *        AIC fixpipe to AIV UB slot + AIV ND epilogue)
 * @param [in] FusedOpType_: post-mmad fusion op type, default 0 (OP_TYPE_EMPTY); reserved,
 *        no consumer yet
 * @param [in] NonContiguousType_: input/output batch-axis layout; C/AC/BC/ABC_TRANSPOSE select MBN output;
 *        GM batch strides are described by the kernel layouts for the batched copy
 */
template <MatMulL0C2Out FixpOpt_ = MatMulL0C2Out::ON_THE_FLY, uint64_t FusedOpType_ = 0,
          uint64_t NonContiguousType_ = 0>
struct MatmulIterBatch {
    using ScheduleType = KernelIterBatch;
    static constexpr MatMulL0C2Out FIXP_OPT = FixpOpt_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
};

/**
 * @struct MatmulMultiBlockBasicSplitK
 * @brief Matrix multiplication multi-block structure, no quant, implemented based on Layout
 * @param [in] FullLoadMode_: mode of full load, default is 0(no full load)
 * @param [in] IsSplitSinglecoreK_: indicate whether splited singlecorek is enabled，default is true(split single
 * core k)
 * @param [in] KernelSchedule_: mmad dispatch policy
 * @param [in] NonContiguousType_: 0 indicates support for continuity
 */
template <uint64_t FullLoadMode_ = 0, bool IsSplitSinglecoreK_ = true,
          class KernelSchedule_ = KernelMmadMultiBlockBasic, uint64_t NonContiguousType_ = 0>
struct MatmulMultiBlockBasicSplitK {
    using ScheduleType = KernelSchedule_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr uint64_t FUSED_OP_TYPE = OP_TYPE_EMPTY;
    static constexpr bool IS_SPLIT_SINGLECORE_K = IsSplitSinglecoreK_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
};

/**
 * @struct MatmulMultiBlockAFullLoad
 * @brief Matrix multiplication multi-block structure, no quant, implemented based on Layout
 * @param [in] FullLoadMode_: mode of full load, default is 0(A_FULL_LOAD_MODE)
 * @param [in] FusedOpType_: execute fusion after mmad , default is 0
 * @param [in] KernelSchedule_: mmad dispatch policy
 */
template <uint64_t FullLoadMode_ = A_FULL_LOAD_MODE, uint64_t FusedOpType_ = 0,
          class KernelSchedule_ = KernelMmadMultiBlockAFullLoad, uint64_t NonContiguousType_ = 0>
struct MatmulMultiBlockAFullLoad {
    using ScheduleType = KernelSchedule_;
    static constexpr uint64_t FULL_LOAD_MODE = FullLoadMode_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
};

/**
 * @struct MatmulMultiBlockBFullLoad
 * @brief Matrix multiplication B full-load structure, with optional fixpipe output mode
 * @param [in] L0C2OutModel_: mode of L0C out mode, default is ON_THE_FLY(L0C2GM)
 * @param [in] FusedOpType_: execute fusion after mmad, default is 0
 * @param [in] KernelSchedule_: mmad dispatch policy
 */

template <uint64_t L0C2OutModel_ = ON_THE_FLY, uint64_t FusedOpType_ = 0,
          class KernelSchedule_ = KernelMmadMultiBlockBFullLoad>
struct MatmulMultiBlockBFullLoad {
    using ScheduleType = KernelSchedule_;
    static constexpr uint64_t FULL_LOAD_MODE = B_FULL_LOAD_MODE;
    static constexpr uint64_t L0C2OUT_MODEL = L0C2OutModel_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;
};

/**
 * @struct MatmulMultiBlockFixpipeOpti
 * @brief Matrix multiplication fixpipe optimization without B full-load
 * @param [in] FusedOpType_: execute fusion after mmad, default is 0
 * @param [in] KernelSchedule_: mmad dispatch policy
 * @param [in] NonContiguousType_: input batch-layout selection, default is contiguous
 */
template <uint64_t L0C2OutModel_ = ON_THE_FLY, uint64_t FusedOpType_ = 0,
          class KernelSchedule_ = KernelMmadMultiBlockFixpipeOpti, uint64_t NonContiguousType_ = 0>
struct MatmulMultiBlockFixpipeOpti {
    using ScheduleType = KernelSchedule_;
    static constexpr uint64_t FULL_LOAD_MODE = NONE_FULL_LOAD_MODE;
    static constexpr uint64_t L0C2OUT_MODEL = L0C2OutModel_;
    static constexpr uint64_t FUSED_OP_TYPE = FusedOpType_;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = NonContiguousType_;
    static constexpr MatmulOutputMode OUTPUT_MODE = MatmulOutputMode::OVERWRITE;
};

/**
 * @struct MatmulWithWeightAntiquant
 * @brief Blaze dispatch policy for 8-bit weight dequantization followed by AIC matrix multiplication.
 * @param [in] AivNum_: number of AIV sub-blocks per AIC: supports 1 or 2, 3510 uses 2, 9201/9202 uses 1
 * @param [in] UbMte2InnerSize_: weight input UB row pitch in bytes
 * @param [in] UbMte2BufNum_: number of prologue input buffers; only 2 or 4 are supported
 * @param [in] AntiquantType_: per-tensor or per-channel antiquantization
 * @param [in] HasAntiquantOffset_: whether antiquantOffset is enabled
 * @param [in] KernelSchedule_: kernel scheduling policy; defaults to WQMM
 */
template <uint64_t AivNum_ = 2, uint32_t UbMte2InnerSize_ = 512, uint32_t UbMte2BufNum_ = 2,
          QuantMode AntiquantType_ = QuantMode::PERCHANNEL_MODE, bool HasAntiquantOffset_ = false,
          class KernelSchedule_ = KernelMmadAPrefetchBAntiquant>
struct MatmulWithWeightAntiquant {
    using ScheduleType = KernelSchedule_;

    static constexpr uint64_t AIV_NUM = AivNum_;
    static constexpr uint32_t UB_MTE2_INNER_SIZE = UbMte2InnerSize_;
    static constexpr uint32_t UB_MTE2_BUFFER_NUM = UbMte2BufNum_;
    static constexpr QuantMode ANTIQUANT_TYPE = AntiquantType_;
    static constexpr bool HAS_ANTIQUANT_OFFSET = HasAntiquantOffset_;

    static constexpr uint32_t BL1_BUFFER_NUM = UbMte2BufNum_;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    static_assert(AivNum_ == 1, "Weight antiquantization on 9201/9202 requires MIX_AIC_1_1");
#elif defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    static_assert(AivNum_ == 2, "Weight antiquantization on 3510 requires MIX_AIC_1_2");
#else
    static_assert(AivNum_ == 1 || AivNum_ == 2, "Weight antiquantization requires one or two AIV sub-blocks");
#endif
    static_assert(UbMte2BufNum_ == 2 || UbMte2BufNum_ == 4,
                  "Weight antiquantization supports only 2 or 4 UB input buffers");
    static_assert(AntiquantType_ == QuantMode::PERTENSOR_MODE || AntiquantType_ == QuantMode::PERCHANNEL_MODE,
                  "Weight antiquantization supports only per-tensor or per-channel quantization");
};

/**
 * @struct MatmulSyrkFill
 * @brief Symmetric rank-k update (C = alpha * (A @ A^T) + beta * C) policy.
 *
 * The syrk block loads each A row-block from GM into L1 exactly once per
 * (row-block pair, k-chunk) via a single nd2nz CopyGM2L1. The NZ arrangement
 * of a row-block X(m, k) is byte-identical to the ZN arrangement of X^T(k, m),
 * so one L1 image feeds both cube inputs: an NZ view sources L0A
 * (CopyL12L0A) and a ZN view sources L0B (CopyL12L0B). Upper-triangle tile
 * pairs (i, j) / (j, i) share the two row-block fetches, halving the total
 * GM->L1 traffic versus a generic matmul composition.
 *
 * FillMode_ selects the output region at compile time (SYRK_FILL_MODE_*).
 */
template <uint8_t FillMode_ = SYRK_FILL_MODE_FULL>
struct MatmulSyrkFill {
    using ScheduleType = KernelMmadSyrk;
    static constexpr uint8_t FILL_MODE = FillMode_;
};

// Backward-compatible alias: legacy consumers name the policy as a bare,
// non-template type (`BlockMmad<MatmulSyrk, ...>`), which keeps compiling
// against the default (full) fill mode. New code that needs up/low passes
// MatmulSyrkFill<FillMode_> explicitly.
using MatmulSyrk = MatmulSyrkFill<SYRK_FILL_MODE_FULL>;

/**
 * @struct MatmulSymm
 * @brief Symmetric-matrix multiply (C = alpha * (A_sym @ B) + beta * C, cublas
 * symm uplo semantics) policy. FillMode_ selects the valid triangle at compile
 * time (SYRK_FILL_MODE_UP/LOW) and Side_ selects the symmetric-matrix side
 * (currently left only), keeping both out of tiling data / runtime params.
 *
 * A is a square symmetric matrix whose valid data lives in one triangle
 * (fill_mode "up"/"low"); the mirrored triangle is never read. The block
 * walks the reduction axis in square block steps: for the output row-panel
 * (i, n-chunk) it fetches the physical triangle block holding the logical
 * A(i, q) tile once per q. When the logical orientation matches the stored
 * one the NZ L1 view feeds L0A directly; otherwise the same bytes are
 * reinterpreted through a ZN view (NZ(X) == ZN(X^T) fractal duality, the
 * l1_to_l0a zn2nz copy), so the transposed operand costs no extra GM->L1
 * traffic and no software transpose. B streams (block, baseN) tiles through
 * the standard nd2nz -> ZN L0B path. The fp32 accumulator fixpipes out with
 * the DUAL_DST_SPLIT_M distribution and both AIV sub-blocks cooperatively
 * run the scale-add epilogue over their row halves.
 */
template <uint8_t FillMode_ = SYRK_FILL_MODE_UP, uint8_t Side_ = SYMM_SIDE_LEFT>
struct MatmulSymm {
    using ScheduleType = KernelMmadSymm;
    static_assert(FillMode_ == SYRK_FILL_MODE_UP || FillMode_ == SYRK_FILL_MODE_LOW,
                  "MatmulSymm<FillMode_, Side_>: FillMode_ must be SYRK_FILL_MODE_UP (1) or SYRK_FILL_MODE_LOW (2)");
    static_assert(Side_ == SYMM_SIDE_LEFT,
                  "MatmulSymm<FillMode_, Side_>: only side=left (SYMM_SIDE_LEFT=0) is supported");
    static constexpr SyrkFillMode FILL_MODE = static_cast<SyrkFillMode>(FillMode_);
    static constexpr SymmSide SIDE = static_cast<SymmSide>(Side_);
};

} // namespace Gemm
} // namespace Blaze
