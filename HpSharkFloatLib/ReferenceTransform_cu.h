#pragma once

#include "ReferenceCarry_cu.h"

// This solver owns the transform stages, pointwise products and synchronization order.
namespace HpShark::NTT::ReferenceDetail {
constexpr auto TransformWidth = Multiway::TwoWay;
template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly void
AccumulateAlignedOutputSpectra(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               DebugState<SharkFloatParams> *SharkRestrict debugStates,
                               const HpShark::NTT::Plan &plan,
                               HpSharkReferenceWorkspace<SharkFloatParams> &workspace,
                               bool realProductEnabled,
                               bool imagProductEnabled)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t i = GridThreadRank(block); i < activeN; i += gridSize) {
        uint64_t real = 0ull;
        if (realProductEnabled) {
            const uint64_t sum = AddPSerial(workspace.ZReal[i], workspace.ZImag[i]);
            const uint64_t difference = SubPSerial(workspace.ZReal[i], workspace.ZImag[i]);
            real = MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
        }
        workspace.RealOutput[i] = real;

        uint64_t imag = 0ull;
        if (imagProductEnabled) {
            const uint64_t product = MontgomeryMul<SharkFloatParams>(
                grid, block, debugCombo, workspace.ZReal[i], workspace.ZImag[i]);
            imag = AddPSerial(product, product);
        }
        workspace.ImagOutput[i] = imag;
    }
    if constexpr (!HpShark::DebugChecksums)
        grid.sync();

    StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::Z2_Perm1,
                                                    workspace.RealOutput,
                                                    DebugStatePurpose::Z2_Perm2,
                                                    workspace.ImagOutput,
                                                    activeN);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ApplyReferenceWarpPointwise(cooperative_groups::grid_group &grid,
                            cooperative_groups::thread_block &block,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            bool realProductEnabled,
                            bool imagProductEnabled,
                            uint64_t &zReal,
                            uint64_t &zImag)
{

    const uint64_t zRealInput = zReal;
    const uint64_t zImagInput = zImag;
    uint64_t real = 0ull;
    if (realProductEnabled) {
        const uint64_t sum = AddPSerial(zRealInput, zImagInput);
        const uint64_t difference = SubPSerial(zRealInput, zImagInput);
        real = MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
    }

    uint64_t imag = 0ull;
    if (imagProductEnabled) {
        const uint64_t product =
            MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, zRealInput, zImagInput);
        imag = AddPSerial(product, product);
    }

    zReal = real;
    zImag = imag;
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ProcessReferenceWarpLocalCenter(cooperative_groups::grid_group &grid,
                                cooperative_groups::thread_block &block,
                                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                uint64_t *SharkRestrict sharedDataA,
                                uint64_t *SharkRestrict sharedDataB,
                                uint64_t *SharkRestrict sharedDataC,
                                uint64_t *SharkRestrict sharedDataD,
                                const uint64_t *SharkRestrict forwardTwiddles,
                                const uint64_t *SharkRestrict inverseTwiddles,
                                uint32_t rowCount,
                                uint32_t rowLength,
                                uint32_t rowPitch,
                                bool realProductEnabled,
                                bool imagProductEnabled)
{
    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t SubgroupSize = 16u;
    constexpr uint32_t CoefficientsPerSubgroup = 32u;
    constexpr uint32_t CoefficientsPerWarp = 64u;
    constexpr uint32_t WarpLocalStages = 5u;

    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t laneIndex = threadIndex & (WarpSize - 1u);
    const uint32_t subgroupLane = laneIndex & (SubgroupSize - 1u);
    const uint32_t subgroupIndex = laneIndex / SubgroupSize;
    const uint32_t warpIndex = threadIndex / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;

    const uint32_t warpsPerRow = rowLength >> 6u;
    const uint32_t rowBits = CountTrailingZeros(warpsPerRow);
    const uint32_t rowMask = warpsPerRow - 1u;
    const uint32_t totalWarpChunks = rowCount * warpsPerRow;
    for (uint32_t warpChunk = warpIndex; warpChunk < totalWarpChunks; warpChunk += warpsPerBlock) {
        const uint32_t row = warpChunk >> rowBits;
        const uint32_t rowWarp = warpChunk & rowMask;
        const uint32_t warpBase = row * rowPitch + rowWarp * CoefficientsPerWarp;
        const uint32_t groupBase = warpBase + subgroupIndex * CoefficientsPerSubgroup;
        const uint32_t upperIndex = groupBase + subgroupLane;
        const uint32_t lowerIndex = upperIndex + SubgroupSize;

        uint64_t aUpper = sharedDataA[upperIndex];
        uint64_t aLower = sharedDataA[lowerIndex];
        uint64_t bUpper = sharedDataB[upperIndex];
        uint64_t bLower = sharedDataB[lowerIndex];
        uint64_t cUpper = 0ull;
        uint64_t cLower = 0ull;
        uint64_t dUpper = 0ull;
        uint64_t dLower = 0ull;

        uint64_t twiddle = LoadMatrixWarpStageTwiddle(forwardTwiddles, WarpLocalStages, subgroupLane);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);

        for (uint32_t stage = WarpLocalStages - 1u; stage > 0u; --stage) {
            const uint32_t shuffleDistance = 1u << (stage - 1u);
            const bool ownsLowerInput = (subgroupLane & shuffleDistance) != 0u;
            uint64_t upper = 0ull;
            uint64_t lower = 0ull;

            RegroupWarpButterfly(aUpper, aLower, shuffleDistance, ownsLowerInput, upper, lower);
            aUpper = upper;
            aLower = lower;
            RegroupWarpButterfly(bUpper, bLower, shuffleDistance, ownsLowerInput, upper, lower);
            bUpper = upper;
            bLower = lower;

            twiddle = LoadMatrixWarpStageTwiddle(forwardTwiddles, stage, subgroupLane);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
        }

        ApplyReferenceWarpPointwise<SharkFloatParams>(
            grid, block, debugCombo, realProductEnabled, imagProductEnabled, aUpper, bUpper);
        ApplyReferenceWarpPointwise<SharkFloatParams>(
            grid, block, debugCombo, realProductEnabled, imagProductEnabled, aLower, bLower);

        twiddle = LoadMatrixWarpStageTwiddle(inverseTwiddles, 1u, subgroupLane);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);

        for (uint32_t stage = 2u; stage <= WarpLocalStages; ++stage) {
            const uint32_t shuffleDistance = 1u << (stage - 2u);
            const bool ownsLowerInput = (subgroupLane & shuffleDistance) != 0u;
            uint64_t upper = 0ull;
            uint64_t lower = 0ull;

            RegroupWarpButterfly(aUpper, aLower, shuffleDistance, ownsLowerInput, upper, lower);
            aUpper = upper;
            aLower = lower;
            RegroupWarpButterfly(bUpper, bLower, shuffleDistance, ownsLowerInput, upper, lower);
            bUpper = upper;
            bLower = lower;

            twiddle = LoadMatrixWarpStageTwiddle(inverseTwiddles, stage, subgroupLane);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
        }

        sharedDataA[upperIndex] = aUpper;
        sharedDataA[lowerIndex] = aLower;
        sharedDataB[upperIndex] = bUpper;
        sharedDataB[lowerIndex] = bLower;
    }
}

template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly void
FusedAlignedPointwiseTransform(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               uint64_t *SharkRestrict sharedData,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               const HpShark::NTT::Plan &plan,
                               const HpShark::NTT::RootTables &roots,
                               uint64_t *SharkRestrict input0,
                               uint64_t *SharkRestrict input1,
                               uint64_t *SharkRestrict input2,
                               uint64_t *SharkRestrict input3,
                               uint64_t *SharkRestrict output0,
                               uint64_t *SharkRestrict output1,
                               uint64_t *SharkRestrict output2,
                               uint64_t *SharkRestrict output3,
                               bool realProductEnabled,
                               bool imagProductEnabled)
{

    constexpr uint32_t TileSizeLog2 = 10u;
    constexpr uint32_t TileSize = 1u << TileSizeLog2;
    constexpr uint32_t MaxCachedStages = 7u;
    constexpr size_t RequiredSharedBytes =
        (4u * TileSize + 2u * (1u << MaxCachedStages)) * sizeof(uint64_t);
    static_assert(RequiredSharedBytes <=
                  HpShark::CalculateReferenceSharedMemorySize<SharkFloatParams>());
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t stages = static_cast<uint32_t>(plan.stages);
    const uint32_t smallStageCount = stages < TileSizeLog2 ? stages : TileSizeLog2;
    const uint32_t remainder = activeN & (TileSize - 1u);
    const uint32_t tailLength = remainder == 0u ? TileSize : remainder;
    const uint32_t tailStageCapacity = remainder == 0u ? TileSizeLog2 : CountTrailingZeros(tailLength);
    const uint32_t S1 = smallStageCount < tailStageCapacity ? smallStageCount : tailStageCapacity;
    const uint32_t cachedStages = S1 < MaxCachedStages ? S1 : MaxCachedStages;
    const uint32_t cachedTwiddleCount = cachedStages > 0u ? (1u << cachedStages) - 1u : 0u;

    auto *SharkRestrict const sharedDataA = sharedData;
    auto *SharkRestrict const sharedDataB = sharedDataA + TileSize;
    auto *SharkRestrict const sharedDataC = sharedDataB + TileSize;
    auto *SharkRestrict const sharedDataD = sharedDataC + TileSize;
    auto *SharkRestrict const forwardTwiddles = sharedDataD + TileSize;
    auto *SharkRestrict const inverseTwiddles = forwardTwiddles + (1u << MaxCachedStages);

    const size_t cachedBytes = static_cast<size_t>(cachedTwiddleCount) * sizeof(uint64_t);
    const size_t alignedCachedBytes = (cachedBytes + 15u) & ~static_cast<size_t>(15u);
    if (cachedBytes != 0u) {
        cooperative_groups::memcpy_async(block,
                                         forwardTwiddles,
                                         roots.stage_twiddles_fwd,
                                         cuda::aligned_size_t<16>(alignedCachedBytes));
        cooperative_groups::memcpy_async(block,
                                         inverseTwiddles,
                                         roots.stage_twiddles_inv,
                                         cuda::aligned_size_t<16>(alignedCachedBytes));
    }
    cooperative_groups::wait(block);

    const uint32_t tileCount = (activeN + TileSize - 1u) / TileSize;
    for (uint32_t tile = blockIdx.x; tile < tileCount; tile += gridDim.x) {
        const bool isLastTile = tile == tileCount - 1u;
        const bool hasNextTile = tile + gridDim.x < tileCount;
        const uint32_t len = isLastTile ? tailLength : TileSize;
        constexpr uint32_t WarpLocalStages = 5u;
        constexpr uint32_t CoefficientsPerWarp = 64u;
        const bool useWarpLocalCenter = S1 > WarpLocalStages &&
                                        (len & (CoefficientsPerWarp - 1u)) == 0u &&
                                        (block.size() & 31u) == 0u;
        LoadOneTilePhase1SM<SharkFloatParams, TransformWidth>(block,
                                                              sharedDataA,
                                                              sharedDataB,
                                                              sharedDataC,
                                                              sharedDataD,
                                                              input0,
                                                              input1,
                                                              input2,
                                                              input3,
                                                              tile,
                                                              TileSize,
                                                              len);
        cooperative_groups::wait(block);
        ProcessLoadedTileDIFInPlace<SharkFloatParams, TransformWidth>(
            block,
            grid,
            debugCombo,
            sharedDataA,
            sharedDataB,
            sharedDataC,
            sharedDataD,
            forwardTwiddles,
            roots.stage_twiddles_fwd,
            len,
            S1,
            cachedStages,
            useWarpLocalCenter ? WarpLocalStages : 0u);
        if (useWarpLocalCenter) {
            ProcessReferenceWarpLocalCenter<SharkFloatParams>(grid,
                                                              block,
                                                              debugCombo,
                                                              sharedDataA,
                                                              sharedDataB,
                                                              sharedDataC,
                                                              sharedDataD,
                                                              forwardTwiddles,
                                                              inverseTwiddles,
                                                              1u,
                                                              len,
                                                              len,
                                                              realProductEnabled,
                                                              imagProductEnabled);
            block.sync();

            if (S1 > WarpLocalStages + 1u) {
                ProcessLoadedTileDITInPlace<SharkFloatParams, TransformWidth>(block,
                                                                              grid,
                                                                              debugCombo,
                                                                              sharedDataA,
                                                                              sharedDataB,
                                                                              sharedDataC,
                                                                              sharedDataD,
                                                                              inverseTwiddles,
                                                                              roots.stage_twiddles_inv,
                                                                              len,
                                                                              WarpLocalStages + 1u,
                                                                              S1 - 1u,
                                                                              cachedStages);
            }

            ProcessLoadedTileDITFinalStageToGlobal<SharkFloatParams, TransformWidth>(
                block,
                grid,
                debugCombo,
                sharedDataA,
                sharedDataB,
                sharedDataC,
                sharedDataD,
                output0,
                output1,
                output2,
                output3,
                inverseTwiddles,
                roots.stage_twiddles_inv,
                tile * TileSize,
                len,
                S1,
                cachedStages);
        } else {
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            for (uint32_t i = rank; i < len; i += blockSize) {
                const uint64_t zReal = sharedDataA[i];
                const uint64_t zImag = sharedDataB[i];
                uint64_t real = 0ull;
                if (realProductEnabled) {
                    const uint64_t sum = AddPSerial(zReal, zImag);
                    const uint64_t difference = SubPSerial(zReal, zImag);
                    real = MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
                }
                sharedDataA[i] = real;

                uint64_t imag = 0ull;
                if (imagProductEnabled) {
                    const uint64_t product =
                        MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, zReal, zImag);
                    imag = AddPSerial(product, product);
                }
                sharedDataB[i] = imag;
            }
            block.sync();

            ProcessLoadedTileDITInPlace<SharkFloatParams, TransformWidth>(block,
                                                                          grid,
                                                                          debugCombo,
                                                                          sharedDataA,
                                                                          sharedDataB,
                                                                          sharedDataC,
                                                                          sharedDataD,
                                                                          inverseTwiddles,
                                                                          roots.stage_twiddles_inv,
                                                                          len,
                                                                          1u,
                                                                          S1,
                                                                          cachedStages);
            for (uint32_t i = rank; i < len; i += blockSize) {
                output0[tile * TileSize + i] = sharedDataA[i];
                output1[tile * TileSize + i] = sharedDataB[i];
            }
        }
        if (hasNextTile)
            block.sync();
    }
    grid.sync();
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly uint64_t
PackMatrixCoefficient(cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
                      const HpShark::NTT::Plan &plan,
                      uint64_t inputScaleR,
                      uint32_t outputIndex,
                      uint32_t inputBitOffset,
                      uint32_t coefficientShift,
                      uint32_t residualBitShift,
                      bool negative)
{
    if constexpr (SharkFloatParams::EnablePeriodicity) {
        constexpr int digitBits = HpShark::NTT::ReferencePacking<SharkFloatParams>::DigitBits;
        if (plan.b == digitBits) {
            // Aligned bit reads clip both ends to the active precision, including
            // a short high coefficient and a partial low word after a shift.
            const int64_t bit = static_cast<int64_t>(inputBitOffset) +
                                (static_cast<int64_t>(outputIndex) - coefficientShift) * digitBits -
                                residualBitShift;
            if constexpr (HpShark::NTT::ReferencePacking<SharkFloatParams>::Balanced) {
                // RadixWindow.change uses the preceding raw sign bit as carry-in.
                // Read both in a single clipped window. The extra leading digit
                // receives the last carry even when all its own bits are zero.
                const auto window = ReadAlignedBits(*value, inputBitOffset, bit - 1, digitBits + 1);
                constexpr int radix = 1 << digitBits;
                const int raw = static_cast<int>(window >> 1u);
                const int digit = raw + static_cast<int>(window & 1u) - (raw >= radix / 2 ? radix : 0);
                const auto scaled =
                    MultiplyDigitByMontgomeryConstant(digit < 0 ? -digit : digit, inputScaleR);
                return negative != (digit < 0) ? SubPSerial(0ull, scaled) : scaled;
            }
            const auto digit = ReadAlignedBits(*value, inputBitOffset, bit, digitBits);
            const auto scaled = MultiplyDigitByMontgomeryConstant(digit, inputScaleR);
            return negative ? SubPSerial(0ull, scaled) : scaled;
        }
    }
    if (plan.b == 16) {
        return PackAlignedForwardCoefficientScaled(grid,
                                                   block,
                                                   debugCombo,
                                                   value,
                                                   plan,
                                                   inputScaleR,
                                                   outputIndex,
                                                   inputBitOffset,
                                                   coefficientShift,
                                                   residualBitShift,
                                                   negative);
    }
    return PackAlignedForwardCoefficient(grid,
                                         block,
                                         debugCombo,
                                         value,
                                         plan,
                                         outputIndex,
                                         inputBitOffset,
                                         coefficientShift,
                                         residualBitShift,
                                         negative);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixForwardPhase(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict sharedData,
                   const HpShark::NTT::Plan &plan,
                   const HpShark::NTT::RootTables &roots,
                   const HpSharkFloat<SharkFloatParams> &zReal,
                   const HpSharkFloat<SharkFloatParams> &zImag,
                   const HpSharkReferenceIterationPlan &iterationPlan,
                   uint64_t *SharkRestrict inputReal,
                   uint64_t *SharkRestrict inputImag,
                   uint64_t *SharkRestrict outputReal,
                   uint64_t *SharkRestrict outputImag,
                   uint32_t activeN,
                   uint32_t F,
                   uint32_t P,
                   uint32_t S,
                   uint32_t ignoredPrecisionBits,
                   bool canonicalInput,
                   const uint64_t *SharkRestrict rootCache,
                   bool diagonalCacheEnabled)
{
    const uint32_t rowCount = P * S;
    const uint32_t rowsPerTile = MatrixRowsPerTile<TransformWidth>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;

    const uint32_t blockRows = rowsPerTile;
    const uint32_t gridRows = static_cast<uint32_t>(gridDim.x) * blockRows;
    const uint32_t firstRow = blockIdx.x * blockRows;

    const uint32_t stageCount = CountTrailingZeros(F);
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t diagonalSpanStage = CountTrailingZeros(S) + stageCount;
    if (F >= 64u && stageCount > 5u) {
        for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
            const uint32_t activeRows = min(rowsPerTile, rowCount - rowBase);
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                const uint32_t inputIndex = Q * M + i * S + j;
                if (canonicalInput) {
                    rowReal[i] =
                        PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                block,
                                                                debugCombo,
                                                                &zReal,
                                                                plan,
                                                                roots.InputScaleR,
                                                                inputIndex,
                                                                ignoredPrecisionBits,
                                                                iterationPlan.ZRealCoefficientShift,
                                                                iterationPlan.ZRealResidualBitShift,
                                                                zReal.GetNegative());
                    rowImag[i] =
                        PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                block,
                                                                debugCombo,
                                                                &zImag,
                                                                plan,
                                                                roots.InputScaleR,
                                                                inputIndex,
                                                                ignoredPrecisionBits,
                                                                iterationPlan.ZImagCoefficientShift,
                                                                iterationPlan.ZImagResidualBitShift,
                                                                zImag.GetNegative());

                } else {
                    rowReal[i] = inputReal[inputIndex];
                    rowImag[i] = inputImag[inputIndex];
                }
            }
            block.sync();
            MatrixForwardLocal<SharkFloatParams, TransformWidth>(grid,
                                                                 block,
                                                                 debugCombo,
                                                                 sharedReal,
                                                                 sharedImag,
                                                                 nullptr,
                                                                 nullptr,
                                                                 activeRows,
                                                                 rowPitch,
                                                                 F,
                                                                 stageCount,
                                                                 rootCache,
                                                                 roots);
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t q = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t outputIndex = Q * F * S + q * S + j;
                const uint64_t twiddle =
                    diagonalCacheEnabled
                        ? sharedData[MatrixDiagonalCacheForwardOffsetWords<TransformWidth>() + linear]
                        : MatrixDiagonalTwiddle(
                              grid,
                              block,
                              debugCombo,
                              rootCache,
                              activeStage,
                              diagonalSpanStage,
                              static_cast<uint64_t>(j) * MatrixReverseBits(q, stageCount),
                              false);
                outputReal[outputIndex] =
                    MontgomeryMul(grid, block, debugCombo, sharedReal[localRow * rowPitch + q], twiddle);
                outputImag[outputIndex] =
                    MontgomeryMul(grid, block, debugCombo, sharedImag[localRow * rowPitch + q], twiddle);
            }
            block.sync();
        }
        grid.sync();
        return;
    }

    for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
        for (uint32_t localRow = 0u; localRow < rowsPerTile; ++localRow) {
            const uint32_t row = rowBase + localRow;
            uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

            const bool active = row < rowCount;
            if (active) {
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t i = rank; i < F; i += blockSize) {
                    const uint32_t inputIndex = Q * M + i * S + j;
                    if (canonicalInput) {
                        rowReal[i] =
                            PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    &zReal,
                                                                    plan,
                                                                    roots.InputScaleR,
                                                                    inputIndex,
                                                                    ignoredPrecisionBits,
                                                                    iterationPlan.ZRealCoefficientShift,
                                                                    iterationPlan.ZRealResidualBitShift,
                                                                    zReal.GetNegative());
                        rowImag[i] =
                            PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    &zImag,
                                                                    plan,
                                                                    roots.InputScaleR,
                                                                    inputIndex,
                                                                    ignoredPrecisionBits,
                                                                    iterationPlan.ZImagCoefficientShift,
                                                                    iterationPlan.ZImagResidualBitShift,
                                                                    zImag.GetNegative());

                    } else {
                        rowReal[i] = inputReal[inputIndex];
                        rowImag[i] = inputImag[inputIndex];
                    }
                }
            }
            block.sync();
            if (active) {
                MatrixForwardLocal<SharkFloatParams, TransformWidth>(grid,
                                                                     block,
                                                                     debugCombo,
                                                                     rowReal,
                                                                     rowImag,
                                                                     nullptr,
                                                                     nullptr,
                                                                     1u,
                                                                     rowPitch,
                                                                     F,
                                                                     stageCount,
                                                                     rootCache,
                                                                     roots);
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                MatrixApplyDiagonal<SharkFloatParams, TransformWidth>(grid,
                                                                      block,
                                                                      debugCombo,
                                                                      rootCache,
                                                                      activeN,
                                                                      rowReal,
                                                                      rowImag,
                                                                      nullptr,
                                                                      nullptr,
                                                                      F,
                                                                      M,
                                                                      j,
                                                                      CountTrailingZeros(F),
                                                                      1u,
                                                                      0u,
                                                                      true,
                                                                      false,
                                                                      roots);
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t q = rank; q < F; q += blockSize) {
                    const uint32_t outputIndex = Q * M + q * S + j;
                    outputReal[outputIndex] = rowReal[q];
                    outputImag[outputIndex] = rowImag[q];
                }
            }
            block.sync();
        }
    }
    grid.sync();
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void MatrixPointwise(
    cooperative_groups::thread_block &block,
    cooperative_groups::grid_group &grid,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint64_t *SharkRestrict real,
    uint64_t *SharkRestrict imag,
    uint32_t length,
    bool realProductEnabled,
    bool imagProductEnabled);

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixCenterPhase(cooperative_groups::grid_group &grid,
                  cooperative_groups::thread_block &block,
                  DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                  uint64_t *SharkRestrict sharedData,
                  const HpShark::NTT::Plan &plan,
                  const HpShark::NTT::RootTables &roots,
                  const HpSharkFloat<SharkFloatParams> &zReal,
                  const HpSharkFloat<SharkFloatParams> &zImag,
                  const HpSharkReferenceIterationPlan &iterationPlan,
                  uint64_t *SharkRestrict inputReal,
                  uint64_t *SharkRestrict inputImag,
                  uint64_t *SharkRestrict outputReal,
                  uint64_t *SharkRestrict outputImag,
                  uint32_t F,
                  uint32_t P,
                  uint32_t previousF,
                  uint32_t previousBits,
                  uint32_t ignoredPrecisionBits,
                  bool canonicalInput,
                  bool realProductEnabled,
                  bool imagProductEnabled,
                  bool initializeCarry,
                  HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict carryDescriptors,
                  uint32_t carryCount,
                  uint32_t carryCapacity,
                  uint64_t *SharkRestrict carryPrefixShared,
                  const uint64_t *SharkRestrict rootCache,
                  bool diagonalCacheEnabled)
{
    if (initializeCarry) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, carryCount, carryCapacity, carryDescriptors, carryPrefixShared);
    }

    const uint32_t rowCount = P;
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t rowsPerTile = MatrixRowsPerTile<TransformWidth>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;

    const uint32_t blockRows = rowsPerTile;
    const uint32_t gridRows = static_cast<uint32_t>(gridDim.x) * blockRows;
    const uint32_t firstRow = blockIdx.x * blockRows;

    const uint32_t stageCount = CountTrailingZeros(F);
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t diagonalSpanStage = previousBits + stageCount;
    if (F >= 64u && stageCount > 5u) {
        for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
            const uint32_t activeRows = min(rowsPerTile, rowCount - rowBase);
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            if (canonicalInput) {
                for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                    const uint32_t row = rowBase + localRow;
                    uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t inputIndex = row * F + i;
                        rowReal[i] =
                            PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    &zReal,
                                                                    plan,
                                                                    roots.InputScaleR,
                                                                    inputIndex,
                                                                    ignoredPrecisionBits,
                                                                    iterationPlan.ZRealCoefficientShift,
                                                                    iterationPlan.ZRealResidualBitShift,
                                                                    zReal.GetNegative());
                        rowImag[i] =
                            PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    &zImag,
                                                                    plan,
                                                                    roots.InputScaleR,
                                                                    inputIndex,
                                                                    ignoredPrecisionBits,
                                                                    iterationPlan.ZImagCoefficientShift,
                                                                    iterationPlan.ZImagResidualBitShift,
                                                                    zImag.GetNegative());
                    }
                }
                block.sync();
            } else {
                for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                    const uint32_t row = rowBase + localRow;
                    uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

                    const uint32_t inputBase = row * F;
                    cooperative_groups::memcpy_async(block,
                                                     rowReal,
                                                     inputReal + inputBase,
                                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    cooperative_groups::memcpy_async(block,
                                                     rowImag,
                                                     inputImag + inputBase,
                                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                }
                cooperative_groups::wait(block);
            }
            MatrixForwardSharedStages<SharkFloatParams, TransformWidth>(
                grid,
                block,
                debugCombo,
                sharedReal,
                sharedImag,
                nullptr,
                nullptr,
                activeRows,
                rowPitch,
                F,
                stageCount,
                5u,
                rootCache + MatrixRootCacheForwardLocalOffset,
                roots);
            {
                ProcessReferenceWarpLocalCenter<SharkFloatParams>(
                    grid,
                    block,
                    debugCombo,
                    sharedReal,
                    sharedImag,
                    nullptr,
                    nullptr,
                    rootCache + MatrixRootCacheForwardLocalOffset,
                    rootCache + MatrixRootCacheInverseLocalOffset,
                    activeRows,
                    F,
                    rowPitch,
                    realProductEnabled,
                    imagProductEnabled);
                block.sync();
                MatrixInverseSharedStages<SharkFloatParams, TransformWidth>(
                    grid,
                    block,
                    debugCombo,
                    sharedReal,
                    sharedImag,
                    nullptr,
                    nullptr,
                    activeRows,
                    rowPitch,
                    F,
                    stageCount,
                    6u,
                    rootCache + MatrixRootCacheInverseLocalOffset,
                    roots);
            }
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                const uint32_t outputIndex = P > 1u ? i * P + row : i;
                uint64_t realValue = sharedReal[localRow * rowPitch + i];
                uint64_t imagValue = sharedImag[localRow * rowPitch + i];
                uint64_t twiddle = 0ull;
                if (P > 1u) {
                    if (diagonalCacheEnabled) {
                        twiddle =
                            sharedData[MatrixDiagonalCacheInverseOffsetWords<TransformWidth>() + linear];
                    } else {
                        const uint32_t previousQ = row % previousF;
                        const uint32_t previousK = MatrixReverseBits(previousQ, previousBits);
                        twiddle = MatrixDiagonalTwiddle(grid,
                                                        block,
                                                        debugCombo,
                                                        rootCache,
                                                        activeStage,
                                                        diagonalSpanStage,
                                                        static_cast<uint64_t>(previousK) * i,
                                                        true);
                    }
                    realValue = MontgomeryMul(grid, block, debugCombo, realValue, twiddle);
                    imagValue = MontgomeryMul(grid, block, debugCombo, imagValue, twiddle);
                }
                outputReal[outputIndex] = realValue;
                outputImag[outputIndex] = imagValue;
            }
            block.sync();
        }
        grid.sync();
        return;
    }

    for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
        for (uint32_t localRow = 0u; localRow < rowsPerTile; ++localRow) {
            const uint32_t row = rowBase + localRow;
            uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

            const bool active = row < rowCount;
            if (active) {
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t i = rank; i < F; i += blockSize) {
                    const uint32_t inputIndex = row * F + i;
                    if (canonicalInput) {
                        rowReal[i] =
                            PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    &zReal,
                                                                    plan,
                                                                    roots.InputScaleR,
                                                                    inputIndex,
                                                                    ignoredPrecisionBits,
                                                                    iterationPlan.ZRealCoefficientShift,
                                                                    iterationPlan.ZRealResidualBitShift,
                                                                    zReal.GetNegative());
                        rowImag[i] =
                            PackMatrixCoefficient<SharkFloatParams>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    &zImag,
                                                                    plan,
                                                                    roots.InputScaleR,
                                                                    inputIndex,
                                                                    ignoredPrecisionBits,
                                                                    iterationPlan.ZImagCoefficientShift,
                                                                    iterationPlan.ZImagResidualBitShift,
                                                                    zImag.GetNegative());

                    } else {
                        rowReal[i] = inputReal[inputIndex];
                        rowImag[i] = inputImag[inputIndex];
                    }
                }
            }
            block.sync();
            if (active) {
                MatrixForwardLocal<SharkFloatParams, TransformWidth>(grid,
                                                                     block,
                                                                     debugCombo,
                                                                     rowReal,
                                                                     rowImag,
                                                                     nullptr,
                                                                     nullptr,
                                                                     1u,
                                                                     rowPitch,
                                                                     F,
                                                                     stageCount,
                                                                     rootCache,
                                                                     roots);
                MatrixPointwise<SharkFloatParams>(block,
                                                  grid,
                                                  debugCombo,
                                                  rowReal,
                                                  rowImag,
                                                  F,
                                                  realProductEnabled,
                                                  imagProductEnabled);
                MatrixInverseLocal<SharkFloatParams, TransformWidth>(grid,
                                                                     block,
                                                                     debugCombo,
                                                                     rowReal,
                                                                     rowImag,
                                                                     nullptr,
                                                                     nullptr,
                                                                     1u,
                                                                     rowPitch,
                                                                     F,
                                                                     stageCount,
                                                                     rootCache,
                                                                     roots);
                const uint32_t Q = row;
                if (P == 1u) {
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        outputReal[i] = rowReal[i];
                        outputImag[i] = rowImag[i];
                    }
                } else {
                    const uint32_t previousQ = Q % previousF;
                    uint32_t previousK = 0u;
                    uint32_t remaining = previousQ;
                    for (uint32_t bit = 0u; bit < previousBits; ++bit) {
                        previousK = (previousK << 1u) | (remaining & 1u);
                        remaining >>= 1u;
                    }
                    MatrixApplyDiagonal<SharkFloatParams, TransformWidth>(grid,
                                                                          block,
                                                                          debugCombo,
                                                                          rootCache,
                                                                          activeN,
                                                                          rowReal,
                                                                          rowImag,
                                                                          nullptr,
                                                                          nullptr,
                                                                          F,
                                                                          previousF * F,
                                                                          previousK,
                                                                          CountTrailingZeros(F),
                                                                          1u,
                                                                          0u,
                                                                          false,
                                                                          true,
                                                                          roots);
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t outputIndex = i * P + Q;
                        outputReal[outputIndex] = rowReal[i];
                        outputImag[outputIndex] = rowImag[i];
                    }
                }
            }
            block.sync();
        }
    }
    grid.sync();
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixInversePhase(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict sharedData,
                   const HpShark::NTT::RootTables &roots,
                   uint64_t *SharkRestrict inputReal,
                   uint64_t *SharkRestrict inputImag,
                   uint64_t *SharkRestrict outputReal,
                   uint64_t *SharkRestrict outputImag,
                   uint32_t F,
                   uint32_t P,
                   uint32_t S,
                   uint32_t previousF,
                   uint32_t previousBits,
                   bool finalPhase,
                   HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict carryDescriptors,
                   uint32_t carryCount,
                   uint32_t carryCapacity,
                   uint64_t *SharkRestrict carryPrefixShared,
                   uint32_t activeN,
                   const uint64_t *SharkRestrict rootCache)
{
    if (finalPhase) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, carryCount, carryCapacity, carryDescriptors, carryPrefixShared);
    }

    const uint32_t rowCount = P * S;
    const uint32_t rowsPerTile = MatrixRowsPerTile<TransformWidth>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;

    const uint32_t blockRows = rowsPerTile;
    const uint32_t gridRows = static_cast<uint32_t>(gridDim.x) * blockRows;
    const uint32_t firstRow = blockIdx.x * blockRows;

    const uint32_t stageCount = CountTrailingZeros(F);
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t diagonalSpanStage = previousBits + stageCount + CountTrailingZeros(S);
    if (F >= 64u && stageCount > 5u) {
        for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
            const uint32_t activeRows = min(rowsPerTile, rowCount - rowBase);
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                const uint32_t row = rowBase + localRow;
                uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

                const uint32_t inputBase = row * F;
                cooperative_groups::memcpy_async(block,
                                                 rowReal,
                                                 inputReal + inputBase,
                                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                cooperative_groups::memcpy_async(block,
                                                 rowImag,
                                                 inputImag + inputBase,
                                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
            }
            cooperative_groups::wait(block);
            MatrixInverseLocal<SharkFloatParams, TransformWidth>(grid,
                                                                 block,
                                                                 debugCombo,
                                                                 sharedReal,
                                                                 sharedImag,
                                                                 nullptr,
                                                                 nullptr,
                                                                 activeRows,
                                                                 rowPitch,
                                                                 F,
                                                                 stageCount,
                                                                 rootCache,
                                                                 roots);
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                const uint32_t J = row / P;
                const uint32_t Q = row - J * P;
                uint64_t realValue = sharedReal[localRow * rowPitch + i];
                uint64_t imagValue = sharedImag[localRow * rowPitch + i];

                if (!finalPhase) {
                    const uint32_t previousK = MatrixReverseBits(Q % previousF, previousBits);
                    const uint64_t coordinate = static_cast<uint64_t>(i) * S + J;
                    const uint64_t twiddle =
                        MatrixDiagonalTwiddle(grid,
                                              block,
                                              debugCombo,
                                              rootCache,
                                              activeStage,
                                              diagonalSpanStage,
                                              static_cast<uint64_t>(previousK) * coordinate,
                                              true);
                    realValue = MontgomeryMul(grid, block, debugCombo, realValue, twiddle);
                    imagValue = MontgomeryMul(grid, block, debugCombo, imagValue, twiddle);
                }
                if (finalPhase) {
                    outputReal[i * S + J] = realValue;
                    outputImag[i * S + J] = imagValue;
                } else {
                    const uint32_t newJ = i * S + J;
                    outputReal[newJ * P + Q] = realValue;
                    outputImag[newJ * P + Q] = imagValue;
                }
            }
            block.sync();
        }
        grid.sync();
        return;
    }

    for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
        for (uint32_t localRow = 0u; localRow < rowsPerTile; ++localRow) {
            const uint32_t row = rowBase + localRow;
            uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;

            const bool active = row < rowCount;
            if (active) {
                const uint32_t J = row / P;
                const uint32_t Q = row - J * P;
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                const uint32_t inputBase = (J * P + Q) * F;
                for (uint32_t q = rank; q < F; q += blockSize) {
                    rowReal[q] = inputReal[inputBase + q];
                    rowImag[q] = inputImag[inputBase + q];
                }
            }
            block.sync();
            if (active) {
                MatrixInverseLocal<SharkFloatParams, TransformWidth>(grid,
                                                                     block,
                                                                     debugCombo,
                                                                     rowReal,
                                                                     rowImag,
                                                                     nullptr,
                                                                     nullptr,
                                                                     1u,
                                                                     rowPitch,
                                                                     F,
                                                                     stageCount,
                                                                     rootCache,
                                                                     roots);
                const uint32_t J = row / P;
                const uint32_t Q = row - J * P;
                if (finalPhase) {
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        outputReal[i * S + J] = rowReal[i];
                        outputImag[i * S + J] = rowImag[i];
                    }
                } else {
                    const uint32_t previousQ = Q % previousF;
                    uint32_t previousK = 0u;
                    uint32_t remaining = previousQ;
                    for (uint32_t bit = 0u; bit < previousBits; ++bit) {
                        previousK = (previousK << 1u) | (remaining & 1u);
                        remaining >>= 1u;
                    }
                    MatrixApplyDiagonal<SharkFloatParams, TransformWidth>(grid,
                                                                          block,
                                                                          debugCombo,
                                                                          rootCache,
                                                                          activeN,
                                                                          rowReal,
                                                                          rowImag,
                                                                          nullptr,
                                                                          nullptr,
                                                                          F,
                                                                          previousF * F * S,
                                                                          previousK,
                                                                          0u,
                                                                          S,
                                                                          J,
                                                                          false,
                                                                          true,
                                                                          roots);
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t newJ = i * S + J;
                        outputReal[newJ * P + Q] = rowReal[i];
                        outputImag[newJ * P + Q] = rowImag[i];
                    }
                }
            }
            block.sync();
        }
    }
    grid.sync();
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixReferenceNtt(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   uint64_t *SharkRestrict sharedData,
                   uint32_t sharedMemoryBytes,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict carryPrefixShared,
                   const HpShark::NTT::Plan &plan,
                   const HpShark::NTT::RootTables &roots,
                   const HpSharkFloat<SharkFloatParams> &zReal,
                   const HpSharkFloat<SharkFloatParams> &zImag,
                   const HpSharkReferenceIterationPlan &iterationPlan,
                   HpSharkReferenceWorkspace<SharkFloatParams> &workspace,
                   uint64_t *SharkRestrict carryDescriptors)
{
    // Packing scales both operands by InputScaleR, with N * InputScaleR^2 / R == 1 (mod p).
    // The pointwise Montgomery product and unnormalized inverse therefore yield standard residues.
    // Final inverse stores must not apply Ninv again.
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t stages = static_cast<uint32_t>(plan.stages);
    const uint32_t bitsPerDimension = MatrixDimensionBitsPerDimension<TransformWidth>(sharedMemoryBytes);
    const uint32_t dimensionCount = MatrixDimensionCount<TransformWidth>(stages, bitsPerDimension);
    const bool realProductEnabled = (iterationPlan.Flags & HpSharkReferencePlanRealProduct) != 0u;
    const bool imagProductEnabled = (iterationPlan.Flags & HpSharkReferencePlanImagProduct) != 0u;

    const uint32_t rootCacheOffsetWords =
        MatrixRootCacheOffsetForSharedMemory<TransformWidth>(sharedMemoryBytes);
    const uint64_t rootCacheTag =
        PrepareMatrixRootCache(block, sharedData, rootCacheOffsetWords, roots, iterationPlan.PlanSlot);
    // The decision is uniform and stable for this plan slot throughout the
    // cooperative launch. Cached diagonals assume the canonical split.
    const bool retile = SharkFloatParams::EnablePeriodicity &&
                        PreferReversedMatrixSplit<TransformWidth>(activeN, stages, dimensionCount);
    const auto bitsAt = [&](uint32_t dimension) {
        return MatrixDimensionBits(stages, dimensionCount, retile ? 1u - dimension : dimension);
    };
    bool diagonalCacheEnabled;
    if (rootCacheTag == 0ull) {
        diagonalCacheEnabled = !retile && MatrixDiagonalCacheEligible<TransformWidth>(
                                              sharedMemoryBytes, activeN, stages, dimensionCount);
        if (diagonalCacheEnabled) {
            PrepareMatrixDiagonalCache<TransformWidth>(
                block, sharedData, activeN, stages, dimensionCount, roots);
        }
        block.sync();
        if (block.thread_index().x == 0u) {
            const uint64_t expectedTag = static_cast<uint64_t>(iterationPlan.PlanSlot) + 1ull;
            sharedData[rootCacheOffsetWords + MatrixRootCacheTagOffset] =
                expectedTag | (diagonalCacheEnabled ? MatrixRootCacheDiagonalEligibleBit : 0ull);
        }
        block.sync();
    } else {
        diagonalCacheEnabled = (rootCacheTag & MatrixRootCacheDiagonalEligibleBit) != 0ull;
    }
    const uint64_t *SharkRestrict const rootCache = sharedData + rootCacheOffsetWords;

    for (uint32_t dimension = 0u; dimension + 1u < dimensionCount; ++dimension) {
        const uint32_t bits = bitsAt(dimension);
        const uint32_t prefixBits = MatrixDimensionPrefixBits(stages, dimensionCount, dimension);
        const uint32_t F = 1u << bits;
        const uint32_t P = 1u << prefixBits;
        const uint32_t S = activeN / (P * F);
        const bool oddPhase = (dimension & 1u) != 0u;
        MatrixForwardPhase<SharkFloatParams>(grid,
                                             block,
                                             debugCombo,
                                             sharedData,
                                             plan,
                                             roots,
                                             zReal,
                                             zImag,
                                             iterationPlan,
                                             oddPhase ? workspace.RealOutput : workspace.ZReal,
                                             oddPhase ? workspace.ImagOutput : workspace.ZImag,
                                             oddPhase ? workspace.ZReal : workspace.RealOutput,
                                             oddPhase ? workspace.ZImag : workspace.ImagOutput,
                                             activeN,
                                             F,
                                             P,
                                             S,
                                             workspace.IgnoredPrecisionBits,
                                             dimension == 0u,
                                             rootCache,
                                             dimension == 0u && diagonalCacheEnabled);
    }

    const uint32_t centerDimension = dimensionCount - 1u;
    const uint32_t centerBits = bitsAt(centerDimension);
    const uint32_t centerF = 1u << centerBits;
    const uint32_t centerP = activeN / centerF;
    const uint32_t centerPreviousF = dimensionCount > 1u ? 1u << bitsAt(centerDimension - 1u) : 1u;
    const uint32_t centerPreviousBits = dimensionCount > 1u ? CountTrailingZeros(centerPreviousF) : 0u;
    const uint32_t centerPhase = dimensionCount - 1u;
    const bool centerInputOdd = (centerPhase & 1u) != 0u;
    const bool centerCanonical = dimensionCount == 1u;
    const bool initializeCarry = dimensionCount == 1u;
    MatrixCenterPhase<SharkFloatParams>(
        grid,
        block,
        debugCombo,
        sharedData,
        plan,
        roots,
        zReal,
        zImag,
        iterationPlan,
        centerCanonical ? nullptr : (centerInputOdd ? workspace.RealOutput : workspace.ZReal),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.ImagOutput : workspace.ZImag),
        centerInputOdd ? workspace.ZReal : workspace.RealOutput,
        centerInputOdd ? workspace.ZImag : workspace.ImagOutput,
        centerF,
        centerP,
        centerPreviousF,
        centerPreviousBits,
        workspace.IgnoredPrecisionBits,
        centerCanonical,
        realProductEnabled,
        imagProductEnabled,
        initializeCarry,
        reinterpret_cast<HpSharkReferencePackedCarryPrefixDescriptor *>(carryDescriptors),
        iterationPlan.LimbCount,
        workspace.ActiveMaxFusedLimbs,
        carryPrefixShared,
        rootCache,
        diagonalCacheEnabled);

    for (uint32_t dimension = dimensionCount - 1u; dimension-- > 0u;) {
        const uint32_t bits = bitsAt(dimension);
        const uint32_t prefixBits = MatrixDimensionPrefixBits(stages, dimensionCount, dimension);
        const uint32_t F = 1u << bits;
        const uint32_t P = 1u << prefixBits;
        const uint32_t S = activeN / (P * F);
        const uint32_t phaseIndex = 2u * dimensionCount - 2u - dimension;
        const bool inputOdd = (phaseIndex & 1u) != 0u;
        const bool finalPhase = dimension == 0u;
        const uint32_t previousF = dimension > 0u ? 1u << bitsAt(dimension - 1u) : 1u;
        const uint32_t previousBits = dimension > 0u ? CountTrailingZeros(previousF) : 0u;
        MatrixInversePhase<SharkFloatParams>(
            grid,
            block,
            debugCombo,
            sharedData,
            roots,
            inputOdd ? workspace.RealOutput : workspace.ZReal,
            inputOdd ? workspace.ImagOutput : workspace.ZImag,
            inputOdd ? workspace.ZReal : workspace.RealOutput,
            inputOdd ? workspace.ZImag : workspace.ImagOutput,
            F,
            P,
            S,
            previousF,
            previousBits,
            finalPhase,
            reinterpret_cast<HpSharkReferencePackedCarryPrefixDescriptor *>(carryDescriptors),
            iterationPlan.LimbCount,
            workspace.ActiveMaxFusedLimbs,
            carryPrefixShared,
            activeN,
            rootCache);
    }
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixPointwise(cooperative_groups::thread_block &block,
                cooperative_groups::grid_group &grid,
                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                uint64_t *SharkRestrict real,
                uint64_t *SharkRestrict imag,
                uint32_t length,
                bool realProductEnabled,
                bool imagProductEnabled)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    for (uint32_t index = rank; index < length; index += blockSize) {

        const uint64_t x = real[index];
        const uint64_t y = imag[index];
        real[index] =
            realProductEnabled ? MontgomeryMul(grid, block, debugCombo, AddP(x, y), SubP(x, y)) : 0ull;
        if (imagProductEnabled) {
            const uint64_t product = MontgomeryMul(grid, block, debugCombo, x, y);
            imag[index] = AddP(product, product);
        } else {
            imag[index] = 0ull;
        }
    }
    block.sync();
}

} // namespace HpShark::NTT::ReferenceDetail
