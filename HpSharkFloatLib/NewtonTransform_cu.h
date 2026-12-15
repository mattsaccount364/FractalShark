#pragma once

#include "NewtonCarry_cu.h"

// This solver owns the transform stages, pointwise products and synchronization order.
namespace OrbitArithmetic::NewtonDetail {
constexpr auto TransformWidth = NTT::Multiway::FourWay;
template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly void
AccumulateAlignedOutputSpectra(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               DebugState<SharkFloatParams> *SharkRestrict debugStates,
                               const SharkNTT::Plan &plan,
                               HpSharkNewtonWorkspace<SharkFloatParams> &workspace,
                               bool realProductEnabled,
                               bool imagProductEnabled,
                               uint32_t dzdcProductMask)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t i = GridThreadRank(block); i < activeN; i += gridSize) {
        uint64_t real = 0ull;
        if (realProductEnabled) {
            const uint64_t sum = AddPSerial(workspace.ZReal[i], workspace.ZImag[i]);
            const uint64_t difference = SubPSerial(workspace.ZReal[i], workspace.ZImag[i]);
            real = NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
        }
        workspace.RealOutput[i] = real;

        uint64_t imag = 0ull;
        if (imagProductEnabled) {
            const uint64_t product = NTT::MontgomeryMul<SharkFloatParams>(
                grid, block, debugCombo, workspace.ZReal[i], workspace.ZImag[i]);
            imag = AddPSerial(product, product);
        }
        workspace.ImagOutput[i] = imag;

        {
            uint64_t dzdcReal = 0ull;
            uint64_t dzdcImag = 0ull;
            if (dzdcProductMask != 0u) {
                const uint64_t p1 =
                    (dzdcProductMask & HpSharkNewtonPlanDzdcP1) != 0u
                        ? NTT::MontgomeryMul<SharkFloatParams>(
                              grid, block, debugCombo, workspace.ZReal[i], workspace.DzdcReal[i])
                        : 0ull;
                const uint64_t p2 =
                    (dzdcProductMask & HpSharkNewtonPlanDzdcP2) != 0u
                        ? NTT::MontgomeryMul<SharkFloatParams>(
                              grid, block, debugCombo, workspace.ZImag[i], workspace.DzdcImag[i])
                        : 0ull;
                const uint64_t p3 = (dzdcProductMask & HpSharkNewtonPlanDzdcP3) != 0u
                                        ? NTT::MontgomeryMul<SharkFloatParams>(
                                              grid,
                                              block,
                                              debugCombo,
                                              AddPSerial(workspace.ZReal[i], workspace.ZImag[i]),
                                              AddPSerial(workspace.DzdcReal[i], workspace.DzdcImag[i]))
                                        : 0ull;
                const uint64_t realDifference = SubPSerial(p1, p2);
                const uint64_t imagDifference = SubPSerial(SubPSerial(p3, p1), p2);
                dzdcReal = AddPSerial(realDifference, realDifference);
                dzdcImag = AddPSerial(imagDifference, imagDifference);
            }
            workspace.DzdcRealOutput[i] = dzdcReal;
            workspace.DzdcImagOutput[i] = dzdcImag;
        }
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
                                                    DebugStatePurpose::Z2_PermW0,
                                                    workspace.DzdcRealOutput,
                                                    DebugStatePurpose::Z2_PermW1,
                                                    workspace.DzdcImagOutput,
                                                    activeN);
}

// Goldilocks j = 2^48, j² = -1. Split x into 16:32:16 bits. The
// middle and high terms use 2^64 = 2^32 - 1 and 2^96 = -1 modulo p.
// Each argument to the canonical add/subtract fits below p.
static __device__ uint64_t
MultiplyJ(uint64_t x)
{
    const uint64_t mid = (x >> 16u) & 0xffff'ffffull;
    return SubPSerial(AddPSerial(x << 48u, mid << 32u), mid + (x >> 48u));
}

static __device__ uint64_t
HalfResidue(uint64_t x)
{
    return (x >> 1u) + ((x & 1u) ? ((SharkNTT::MagicPrime + 1u) >> 1u) : 0ull);
}

// This bit is private to the matrix pointwise dispatch. Only dense
// FourWay inputs are eligible. Sparse products retain the cheaper masks.
constexpr uint32_t SplitCenterFlag = 1u << 31;

template <class SharkFloatParams>
static __device__ void
SplitCenter(cooperative_groups::grid_group &grid,
            cooperative_groups::thread_block &block,
            DebugGlobalCount<SharkFloatParams> *debugCombo,
            uint64_t &x,
            uint64_t &y,
            uint64_t &u,
            uint64_t &v)
{
    const uint64_t jy = MultiplyJ(y);
    const uint64_t jv = MultiplyJ(v);
    const uint64_t a = AddPSerial(x, jy);
    const uint64_t b = SubPSerial(x, jy);
    const uint64_t p = NTT::MontgomeryMul(grid, block, debugCombo, a, a);
    const uint64_t q = NTT::MontgomeryMul(grid, block, debugCombo, b, b);
    const uint64_t c = NTT::MontgomeryMul(grid, block, debugCombo, a, AddPSerial(u, jv));
    const uint64_t d = NTT::MontgomeryMul(grid, block, debugCombo, b, SubPSerial(u, jv));
    x = HalfResidue(AddPSerial(p, q));
    y = HalfResidue(MultiplyJ(SubPSerial(q, p)));
    u = AddPSerial(c, d);
    v = MultiplyJ(SubPSerial(d, c));
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ApplyNewtonWarpPointwise(cooperative_groups::grid_group &grid,
                         cooperative_groups::thread_block &block,
                         DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                         bool realProductEnabled,
                         bool imagProductEnabled,
                         uint32_t dzdcProductMask,
                         uint64_t &zReal,
                         uint64_t &zImag,
                         uint64_t &dzdcReal,
                         uint64_t &dzdcImag)
{
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Split) {
        if ((dzdcProductMask & SplitCenterFlag) != 0u) {
            SplitCenter(grid, block, debugCombo, zReal, zImag, dzdcReal, dzdcImag);
            return;
        }
    }
    const uint64_t zRealInput = zReal;
    const uint64_t zImagInput = zImag;
    uint64_t real = 0ull;
    if (realProductEnabled) {
        const uint64_t sum = AddPSerial(zRealInput, zImagInput);
        const uint64_t difference = SubPSerial(zRealInput, zImagInput);
        real = NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
    }

    uint64_t imag = 0ull;
    if (imagProductEnabled) {
        const uint64_t product =
            NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, zRealInput, zImagInput);
        imag = AddPSerial(product, product);
    }

    {
        const uint64_t dzdcRealInput = dzdcReal;
        const uint64_t dzdcImagInput = dzdcImag;
        uint64_t nextDzdcReal = 0ull;
        uint64_t nextDzdcImag = 0ull;
        if (dzdcProductMask != 0u) {
            const uint64_t p1 = (dzdcProductMask & HpSharkNewtonPlanDzdcP1) != 0u
                                    ? NTT::MontgomeryMul<SharkFloatParams>(
                                          grid, block, debugCombo, zRealInput, dzdcRealInput)
                                    : 0ull;
            const uint64_t p2 = (dzdcProductMask & HpSharkNewtonPlanDzdcP2) != 0u
                                    ? NTT::MontgomeryMul<SharkFloatParams>(
                                          grid, block, debugCombo, zImagInput, dzdcImagInput)
                                    : 0ull;
            const uint64_t p3 =
                (dzdcProductMask & HpSharkNewtonPlanDzdcP3) != 0u
                    ? NTT::MontgomeryMul<SharkFloatParams>(grid,
                                                           block,
                                                           debugCombo,
                                                           AddPSerial(zRealInput, zImagInput),
                                                           AddPSerial(dzdcRealInput, dzdcImagInput))
                    : 0ull;
            const uint64_t realDifference = SubPSerial(p1, p2);
            const uint64_t imagDifference = SubPSerial(SubPSerial(p3, p1), p2);
            nextDzdcReal = AddPSerial(realDifference, realDifference);
            nextDzdcImag = AddPSerial(imagDifference, imagDifference);
        }
        dzdcReal = nextDzdcReal;
        dzdcImag = nextDzdcImag;
    }

    zReal = real;
    zImag = imag;
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ProcessNewtonWarpLocalCenter(cooperative_groups::grid_group &grid,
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
                             bool imagProductEnabled,
                             uint32_t dzdcProductMask)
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
        cUpper = sharedDataC[upperIndex];
        cLower = sharedDataC[lowerIndex];
        dUpper = sharedDataD[upperIndex];
        dLower = sharedDataD[lowerIndex];

        uint64_t twiddle = LoadMatrixWarpStageTwiddle(forwardTwiddles, WarpLocalStages, subgroupLane);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);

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
            RegroupWarpButterfly(cUpper, cLower, shuffleDistance, ownsLowerInput, upper, lower);
            cUpper = upper;
            cLower = lower;
            RegroupWarpButterfly(dUpper, dLower, shuffleDistance, ownsLowerInput, upper, lower);
            dUpper = upper;
            dLower = lower;

            twiddle = LoadMatrixWarpStageTwiddle(forwardTwiddles, stage, subgroupLane);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);
        }

        ApplyNewtonWarpPointwise<SharkFloatParams>(grid,
                                                   block,
                                                   debugCombo,
                                                   realProductEnabled,
                                                   imagProductEnabled,
                                                   dzdcProductMask,
                                                   aUpper,
                                                   bUpper,
                                                   cUpper,
                                                   dUpper);
        ApplyNewtonWarpPointwise<SharkFloatParams>(grid,
                                                   block,
                                                   debugCombo,
                                                   realProductEnabled,
                                                   imagProductEnabled,
                                                   dzdcProductMask,
                                                   aLower,
                                                   bLower,
                                                   cLower,
                                                   dLower);

        twiddle = LoadMatrixWarpStageTwiddle(inverseTwiddles, 1u, subgroupLane);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);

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
            RegroupWarpButterfly(cUpper, cLower, shuffleDistance, ownsLowerInput, upper, lower);
            cUpper = upper;
            cLower = lower;
            RegroupWarpButterfly(dUpper, dLower, shuffleDistance, ownsLowerInput, upper, lower);
            dUpper = upper;
            dLower = lower;

            twiddle = LoadMatrixWarpStageTwiddle(inverseTwiddles, stage, subgroupLane);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);
        }

        sharedDataA[upperIndex] = aUpper;
        sharedDataA[lowerIndex] = aLower;
        sharedDataB[upperIndex] = bUpper;
        sharedDataB[lowerIndex] = bLower;
        sharedDataC[upperIndex] = cUpper;
        sharedDataC[lowerIndex] = cLower;
        sharedDataD[upperIndex] = dUpper;
        sharedDataD[lowerIndex] = dLower;
    }
}

template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly void
FusedAlignedPointwiseTransform(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               uint64_t *SharkRestrict sharedData,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               const SharkNTT::Plan &plan,
                               const SharkNTT::RootTables &roots,
                               uint64_t *SharkRestrict input0,
                               uint64_t *SharkRestrict input1,
                               uint64_t *SharkRestrict input2,
                               uint64_t *SharkRestrict input3,
                               uint64_t *SharkRestrict output0,
                               uint64_t *SharkRestrict output1,
                               uint64_t *SharkRestrict output2,
                               uint64_t *SharkRestrict output3,
                               bool realProductEnabled,
                               bool imagProductEnabled,
                               uint32_t dzdcProductMask)
{
    namespace cg = cooperative_groups;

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
        cg::memcpy_async(block,
                         forwardTwiddles,
                         roots.stage_twiddles_fwd,
                         cuda::aligned_size_t<16>(alignedCachedBytes));
        cg::memcpy_async(block,
                         inverseTwiddles,
                         roots.stage_twiddles_inv,
                         cuda::aligned_size_t<16>(alignedCachedBytes));
    }
    cg::wait(block);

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
        NTT::LoadOneTilePhase1SM<SharkFloatParams, TransformWidth>(block,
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
        cg::wait(block);
        NTT::ProcessLoadedTileDIFInPlace<SharkFloatParams, TransformWidth>(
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
            ProcessNewtonWarpLocalCenter<SharkFloatParams>(grid,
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
                                                           imagProductEnabled,
                                                           dzdcProductMask);
            block.sync();

            if (S1 > WarpLocalStages + 1u) {
                NTT::ProcessLoadedTileDITInPlace<SharkFloatParams, TransformWidth>(
                    block,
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

            NTT::ProcessLoadedTileDITFinalStageToGlobal<SharkFloatParams, TransformWidth>(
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
                    real =
                        NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
                }
                sharedDataA[i] = real;

                uint64_t imag = 0ull;
                if (imagProductEnabled) {
                    const uint64_t product =
                        NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, zReal, zImag);
                    imag = AddPSerial(product, product);
                }
                sharedDataB[i] = imag;

                {
                    const uint64_t dzdcRealInput = sharedDataC[i];
                    const uint64_t dzdcImagInput = sharedDataD[i];
                    uint64_t dzdcReal = 0ull;
                    uint64_t dzdcImag = 0ull;
                    if (dzdcProductMask != 0u) {
                        const uint64_t p1 = (dzdcProductMask & HpSharkNewtonPlanDzdcP1) != 0u
                                                ? NTT::MontgomeryMul<SharkFloatParams>(
                                                      grid, block, debugCombo, zReal, dzdcRealInput)
                                                : 0ull;
                        const uint64_t p2 = (dzdcProductMask & HpSharkNewtonPlanDzdcP2) != 0u
                                                ? NTT::MontgomeryMul<SharkFloatParams>(
                                                      grid, block, debugCombo, zImag, dzdcImagInput)
                                                : 0ull;
                        const uint64_t p3 = (dzdcProductMask & HpSharkNewtonPlanDzdcP3) != 0u
                                                ? NTT::MontgomeryMul<SharkFloatParams>(
                                                      grid,
                                                      block,
                                                      debugCombo,
                                                      AddPSerial(zReal, zImag),
                                                      AddPSerial(dzdcRealInput, dzdcImagInput))
                                                : 0ull;
                        const uint64_t realDifference = SubPSerial(p1, p2);
                        const uint64_t imagDifference = SubPSerial(SubPSerial(p3, p1), p2);
                        dzdcReal = AddPSerial(realDifference, realDifference);
                        dzdcImag = AddPSerial(imagDifference, imagDifference);
                    }
                    sharedDataC[i] = dzdcReal;
                    sharedDataD[i] = dzdcImag;
                }
            }
            block.sync();

            NTT::ProcessLoadedTileDITInPlace<SharkFloatParams, TransformWidth>(block,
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
                output2[tile * TileSize + i] = sharedDataC[i];
                output3[tile * TileSize + i] = sharedDataD[i];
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
                      const SharkNTT::Plan &plan,
                      uint64_t inputScaleR,
                      uint32_t outputIndex,
                      uint32_t inputBitOffset,
                      uint32_t coefficientShift,
                      uint32_t residualBitShift,
                      bool negative)
{
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Wide) {
        if (plan.b == 20) {
            // Aligned bit reads clip both ends to the active precision, including
            // a short high coefficient and a partial low word after a shift.
            const int64_t bit = static_cast<int64_t>(inputBitOffset) +
                                (static_cast<int64_t>(outputIndex) - coefficientShift) * 20ll -
                                residualBitShift;
            const auto digit = ReadAlignedBits(*value, inputBitOffset, bit, 20);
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
                   const SharkNTT::Plan &plan,
                   const SharkNTT::RootTables &roots,
                   const HpSharkFloat<SharkFloatParams> &zReal,
                   const HpSharkFloat<SharkFloatParams> &zImag,
                   const HpSharkFloat<SharkFloatParams> &dzdcReal,
                   const HpSharkFloat<SharkFloatParams> &dzdcImag,
                   const HpSharkNewtonIterationPlan &iterationPlan,
                   uint64_t *SharkRestrict inputReal,
                   uint64_t *SharkRestrict inputImag,
                   uint64_t *SharkRestrict inputDzdcReal,
                   uint64_t *SharkRestrict inputDzdcImag,
                   uint64_t *SharkRestrict outputReal,
                   uint64_t *SharkRestrict outputImag,
                   uint64_t *SharkRestrict outputDzdcReal,
                   uint64_t *SharkRestrict outputDzdcImag,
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
    uint64_t *SharkRestrict sharedDzdcReal = sharedImag + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcImag = sharedDzdcReal + rowsPerTile * rowPitch;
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
                uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                const uint32_t inputIndex = Q * M + i * S + j;
                if (canonicalInput) {
                    rowReal[i] = PackMatrixCoefficient(grid,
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
                    rowImag[i] = PackMatrixCoefficient(grid,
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
                    rowDzdcReal[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &dzdcReal,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.DzdcRealCoefficientShift,
                                                           iterationPlan.DzdcRealResidualBitShift,
                                                           dzdcReal.GetNegative());
                    rowDzdcImag[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &dzdcImag,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.DzdcImagCoefficientShift,
                                                           iterationPlan.DzdcImagResidualBitShift,
                                                           dzdcImag.GetNegative());
                } else {
                    rowReal[i] = inputReal[inputIndex];
                    rowImag[i] = inputImag[inputIndex];
                    rowDzdcReal[i] = inputDzdcReal[inputIndex];
                    rowDzdcImag[i] = inputDzdcImag[inputIndex];
                }
            }
            block.sync();
            MatrixForwardLocal<SharkFloatParams, TransformWidth>(grid,
                                                                 block,
                                                                 debugCombo,
                                                                 sharedReal,
                                                                 sharedImag,
                                                                 sharedDzdcReal,
                                                                 sharedDzdcImag,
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
                outputReal[outputIndex] = NTT::MontgomeryMul(
                    grid, block, debugCombo, sharedReal[localRow * rowPitch + q], twiddle);
                outputImag[outputIndex] = NTT::MontgomeryMul(
                    grid, block, debugCombo, sharedImag[localRow * rowPitch + q], twiddle);
                outputDzdcReal[outputIndex] = NTT::MontgomeryMul(
                    grid, block, debugCombo, sharedDzdcReal[localRow * rowPitch + q], twiddle);
                outputDzdcImag[outputIndex] = NTT::MontgomeryMul(
                    grid, block, debugCombo, sharedDzdcImag[localRow * rowPitch + q], twiddle);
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
            uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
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
                        rowReal[i] = PackMatrixCoefficient(grid,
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
                        rowImag[i] = PackMatrixCoefficient(grid,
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
                        rowDzdcReal[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcReal,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcRealCoefficientShift,
                                                               iterationPlan.DzdcRealResidualBitShift,
                                                               dzdcReal.GetNegative());
                        rowDzdcImag[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcImag,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcImagCoefficientShift,
                                                               iterationPlan.DzdcImagResidualBitShift,
                                                               dzdcImag.GetNegative());
                    } else {
                        rowReal[i] = inputReal[inputIndex];
                        rowImag[i] = inputImag[inputIndex];
                        rowDzdcReal[i] = inputDzdcReal[inputIndex];
                        rowDzdcImag[i] = inputDzdcImag[inputIndex];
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
                                                                     rowDzdcReal,
                                                                     rowDzdcImag,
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
                                                                      rowDzdcReal,
                                                                      rowDzdcImag,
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
                    outputDzdcReal[outputIndex] = rowDzdcReal[q];
                    outputDzdcImag[outputIndex] = rowDzdcImag[q];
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
    uint64_t *SharkRestrict derivativeReal,
    uint64_t *SharkRestrict derivativeImag,
    uint32_t length,
    bool realProductEnabled,
    bool imagProductEnabled,
    uint32_t dzdcProductMask);

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixCenterPhase(cooperative_groups::grid_group &grid,
                  cooperative_groups::thread_block &block,
                  DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                  uint64_t *SharkRestrict sharedData,
                  const SharkNTT::Plan &plan,
                  const SharkNTT::RootTables &roots,
                  const HpSharkFloat<SharkFloatParams> &zReal,
                  const HpSharkFloat<SharkFloatParams> &zImag,
                  const HpSharkFloat<SharkFloatParams> &dzdcReal,
                  const HpSharkFloat<SharkFloatParams> &dzdcImag,
                  const HpSharkNewtonIterationPlan &iterationPlan,
                  uint64_t *SharkRestrict inputReal,
                  uint64_t *SharkRestrict inputImag,
                  uint64_t *SharkRestrict inputDzdcReal,
                  uint64_t *SharkRestrict inputDzdcImag,
                  uint64_t *SharkRestrict outputReal,
                  uint64_t *SharkRestrict outputImag,
                  uint64_t *SharkRestrict outputDzdcReal,
                  uint64_t *SharkRestrict outputDzdcImag,
                  uint32_t F,
                  uint32_t P,
                  uint32_t previousF,
                  uint32_t previousBits,
                  uint32_t ignoredPrecisionBits,
                  bool canonicalInput,
                  bool realProductEnabled,
                  bool imagProductEnabled,
                  uint32_t dzdcProductMask,
                  bool initializeCarry,
                  HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict carryDescriptors,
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
    uint64_t *SharkRestrict sharedDzdcReal = sharedImag + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcImag = sharedDzdcReal + rowsPerTile * rowPitch;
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
                    uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t inputIndex = row * F + i;
                        rowReal[i] = PackMatrixCoefficient(grid,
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
                        rowImag[i] = PackMatrixCoefficient(grid,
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
                        rowDzdcReal[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcReal,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcRealCoefficientShift,
                                                               iterationPlan.DzdcRealResidualBitShift,
                                                               dzdcReal.GetNegative());
                        rowDzdcImag[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcImag,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcImagCoefficientShift,
                                                               iterationPlan.DzdcImagResidualBitShift,
                                                               dzdcImag.GetNegative());
                    }
                }
                block.sync();
            } else {
                for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                    const uint32_t row = rowBase + localRow;
                    uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                    const uint32_t inputBase = row * F;
                    cg::memcpy_async(block,
                                     rowReal,
                                     inputReal + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    cg::memcpy_async(block,
                                     rowImag,
                                     inputImag + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    cg::memcpy_async(block,
                                     rowDzdcReal,
                                     inputDzdcReal + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    cg::memcpy_async(block,
                                     rowDzdcImag,
                                     inputDzdcImag + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                }
                cg::wait(block);
            }
            MatrixForwardSharedStages<SharkFloatParams, TransformWidth>(
                grid,
                block,
                debugCombo,
                sharedReal,
                sharedImag,
                sharedDzdcReal,
                sharedDzdcImag,
                activeRows,
                rowPitch,
                F,
                stageCount,
                5u,
                rootCache + MatrixRootCacheForwardLocalOffset,
                roots);
            {
                ProcessNewtonWarpLocalCenter<SharkFloatParams>(
                    grid,
                    block,
                    debugCombo,
                    sharedReal,
                    sharedImag,
                    sharedDzdcReal,
                    sharedDzdcImag,
                    rootCache + MatrixRootCacheForwardLocalOffset,
                    rootCache + MatrixRootCacheInverseLocalOffset,
                    activeRows,
                    F,
                    rowPitch,
                    realProductEnabled,
                    imagProductEnabled,
                    dzdcProductMask);
                block.sync();
                MatrixInverseSharedStages<SharkFloatParams, TransformWidth>(
                    grid,
                    block,
                    debugCombo,
                    sharedReal,
                    sharedImag,
                    sharedDzdcReal,
                    sharedDzdcImag,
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
                    realValue = NTT::MontgomeryMul(grid, block, debugCombo, realValue, twiddle);
                    imagValue = NTT::MontgomeryMul(grid, block, debugCombo, imagValue, twiddle);
                }
                outputReal[outputIndex] = realValue;
                outputImag[outputIndex] = imagValue;
                {
                    uint64_t derivativeRealValue = sharedDzdcReal[localRow * rowPitch + i];
                    uint64_t derivativeImagValue = sharedDzdcImag[localRow * rowPitch + i];
                    if (P > 1u) {
                        derivativeRealValue =
                            NTT::MontgomeryMul(grid, block, debugCombo, derivativeRealValue, twiddle);
                        derivativeImagValue =
                            NTT::MontgomeryMul(grid, block, debugCombo, derivativeImagValue, twiddle);
                    }
                    outputDzdcReal[outputIndex] = derivativeRealValue;
                    outputDzdcImag[outputIndex] = derivativeImagValue;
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
            uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
            const bool active = row < rowCount;
            if (active) {
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t i = rank; i < F; i += blockSize) {
                    const uint32_t inputIndex = row * F + i;
                    if (canonicalInput) {
                        rowReal[i] = PackMatrixCoefficient(grid,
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
                        rowImag[i] = PackMatrixCoefficient(grid,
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
                        rowDzdcReal[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcReal,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcRealCoefficientShift,
                                                               iterationPlan.DzdcRealResidualBitShift,
                                                               dzdcReal.GetNegative());
                        rowDzdcImag[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcImag,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcImagCoefficientShift,
                                                               iterationPlan.DzdcImagResidualBitShift,
                                                               dzdcImag.GetNegative());
                    } else {
                        rowReal[i] = inputReal[inputIndex];
                        rowImag[i] = inputImag[inputIndex];
                        rowDzdcReal[i] = inputDzdcReal[inputIndex];
                        rowDzdcImag[i] = inputDzdcImag[inputIndex];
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
                                                                     rowDzdcReal,
                                                                     rowDzdcImag,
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
                                                  rowDzdcReal,
                                                  rowDzdcImag,
                                                  F,
                                                  realProductEnabled,
                                                  imagProductEnabled,
                                                  dzdcProductMask);
                MatrixInverseLocal<SharkFloatParams, TransformWidth>(grid,
                                                                     block,
                                                                     debugCombo,
                                                                     rowReal,
                                                                     rowImag,
                                                                     rowDzdcReal,
                                                                     rowDzdcImag,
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
                        outputDzdcReal[i] = rowDzdcReal[i];
                        outputDzdcImag[i] = rowDzdcImag[i];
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
                                                                          rowDzdcReal,
                                                                          rowDzdcImag,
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
                        outputDzdcReal[outputIndex] = rowDzdcReal[i];
                        outputDzdcImag[outputIndex] = rowDzdcImag[i];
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
                   const SharkNTT::RootTables &roots,
                   uint64_t *SharkRestrict inputReal,
                   uint64_t *SharkRestrict inputImag,
                   uint64_t *SharkRestrict inputDzdcReal,
                   uint64_t *SharkRestrict inputDzdcImag,
                   uint64_t *SharkRestrict outputReal,
                   uint64_t *SharkRestrict outputImag,
                   uint64_t *SharkRestrict outputDzdcReal,
                   uint64_t *SharkRestrict outputDzdcImag,
                   uint32_t F,
                   uint32_t P,
                   uint32_t S,
                   uint32_t previousF,
                   uint32_t previousBits,
                   bool finalPhase,
                   uint32_t realCoefficientCount,
                   HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict carryDescriptors,
                   uint32_t carryCount,
                   uint32_t carryCapacity,
                   uint64_t *SharkRestrict carryPrefixShared,
                   uint32_t activeN,
                   const uint64_t *SharkRestrict rootCache)
{
    // Each final output has one writer. That same lane removes the folded
    // tail before the normal inverse publication barrier and signed lift.
    const auto unfoldOrigin = [&](uint32_t index) {
        if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Cyclic) {
            if (realCoefficientCount > activeN && index == 0u) {
                outputReal[0] = SubPSerial(outputReal[0], outputReal[activeN]);
                outputImag[0] = SubPSerial(outputImag[0], outputImag[activeN]);
                outputDzdcReal[0] = SubPSerial(outputDzdcReal[0], outputDzdcReal[activeN]);
                outputDzdcImag[0] = SubPSerial(outputDzdcImag[0], outputDzdcImag[activeN]);
            }
        }
    };
    if (finalPhase) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, carryCount, carryCapacity, carryDescriptors, carryPrefixShared);
    }

    const uint32_t rowCount = P * S;
    const uint32_t rowsPerTile = MatrixRowsPerTile<TransformWidth>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcReal = sharedImag + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcImag = sharedDzdcReal + rowsPerTile * rowPitch;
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
                uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                const uint32_t inputBase = row * F;
                cg::memcpy_async(block,
                                 rowReal,
                                 inputReal + inputBase,
                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                cg::memcpy_async(block,
                                 rowImag,
                                 inputImag + inputBase,
                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                cg::memcpy_async(block,
                                 rowDzdcReal,
                                 inputDzdcReal + inputBase,
                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                cg::memcpy_async(block,
                                 rowDzdcImag,
                                 inputDzdcImag + inputBase,
                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
            }
            cg::wait(block);
            MatrixInverseLocal<SharkFloatParams, TransformWidth>(grid,
                                                                 block,
                                                                 debugCombo,
                                                                 sharedReal,
                                                                 sharedImag,
                                                                 sharedDzdcReal,
                                                                 sharedDzdcImag,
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
                uint64_t derivativeRealValue = 0ull;
                uint64_t derivativeImagValue = 0ull;
                derivativeRealValue = sharedDzdcReal[localRow * rowPitch + i];
                derivativeImagValue = sharedDzdcImag[localRow * rowPitch + i];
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
                    realValue = NTT::MontgomeryMul(grid, block, debugCombo, realValue, twiddle);
                    imagValue = NTT::MontgomeryMul(grid, block, debugCombo, imagValue, twiddle);
                    derivativeRealValue =
                        NTT::MontgomeryMul(grid, block, debugCombo, derivativeRealValue, twiddle);
                    derivativeImagValue =
                        NTT::MontgomeryMul(grid, block, debugCombo, derivativeImagValue, twiddle);
                }
                if (finalPhase) {
                    outputReal[i * S + J] = realValue;
                    outputImag[i * S + J] = imagValue;
                    outputDzdcReal[i * S + J] = derivativeRealValue;
                    outputDzdcImag[i * S + J] = derivativeImagValue;
                    unfoldOrigin(i * S + J);
                } else {
                    const uint32_t newJ = i * S + J;
                    outputReal[newJ * P + Q] = realValue;
                    outputImag[newJ * P + Q] = imagValue;
                    outputDzdcReal[newJ * P + Q] = derivativeRealValue;
                    outputDzdcImag[newJ * P + Q] = derivativeImagValue;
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
            uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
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
                    rowDzdcReal[q] = inputDzdcReal[inputBase + q];
                    rowDzdcImag[q] = inputDzdcImag[inputBase + q];
                }
            }
            block.sync();
            if (active) {
                MatrixInverseLocal<SharkFloatParams, TransformWidth>(grid,
                                                                     block,
                                                                     debugCombo,
                                                                     rowReal,
                                                                     rowImag,
                                                                     rowDzdcReal,
                                                                     rowDzdcImag,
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
                        outputDzdcReal[i * S + J] = rowDzdcReal[i];
                        outputDzdcImag[i * S + J] = rowDzdcImag[i];
                        unfoldOrigin(i * S + J);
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
                                                                          rowDzdcReal,
                                                                          rowDzdcImag,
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
                        outputDzdcReal[newJ * P + Q] = rowDzdcReal[i];
                        outputDzdcImag[newJ * P + Q] = rowDzdcImag[i];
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
MatrixNewtonNtt(cooperative_groups::grid_group &grid,
                cooperative_groups::thread_block &block,
                uint64_t *SharkRestrict sharedData,
                uint32_t sharedMemoryBytes,
                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                uint64_t *SharkRestrict carryPrefixShared,
                const SharkNTT::Plan &plan,
                const SharkNTT::RootTables &roots,
                const HpSharkFloat<SharkFloatParams> &zReal,
                const HpSharkFloat<SharkFloatParams> &zImag,
                const HpSharkFloat<SharkFloatParams> &dzdcReal,
                const HpSharkFloat<SharkFloatParams> &dzdcImag,
                const HpSharkNewtonIterationPlan &iterationPlan,
                HpSharkNewtonWorkspace<SharkFloatParams> &workspace,
                uint64_t *SharkRestrict carryDescriptors)
{
    // Packing scales both operands by InputScaleR, with N * InputScaleR^2 / R == 1 (mod p).
    // The pointwise Montgomery product and unnormalized inverse therefore yield standard residues.
    // Final inverse stores must not apply Ninv again.
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Cyclic) {
        if (iterationPlan.RealCoefficientCount > activeN && grid.thread_rank() == 0u) {
            // Products.singleton_tail. Both operands end at or before N/2.
            // Slot N is outside every transform tile but inside the original
            // allocation of at least 2N words. The forward barrier publishes it.
            const auto top = [&](const auto &value, uint32_t shift, uint32_t residual) {
                const int64_t start = static_cast<int64_t>(workspace.IgnoredPrecisionBits) +
                                      (static_cast<int64_t>(activeN / 2u) - shift) * 16ll - residual;
                const int64_t digit = ReadAlignedBits(value, workspace.IgnoredPrecisionBits, start, 16);
                return value.GetNegative() ? -digit : digit;
            };
            // Each magnitude is below 4*65536^2, including the derivative.
            const auto residue = [](int64_t term) {
                return term < 0 ? SharkNTT::MagicPrime - static_cast<uint64_t>(-term)
                                : static_cast<uint64_t>(term);
            };
            const int64_t x =
                top(zReal, iterationPlan.ZRealCoefficientShift, iterationPlan.ZRealResidualBitShift);
            const int64_t y =
                top(zImag, iterationPlan.ZImagCoefficientShift, iterationPlan.ZImagResidualBitShift);
            workspace.RealOutput[activeN] = residue(x * x - y * y);
            workspace.ImagOutput[activeN] = residue(2 * x * y);
            {
                const int64_t u = top(dzdcReal,
                                      iterationPlan.DzdcRealCoefficientShift,
                                      iterationPlan.DzdcRealResidualBitShift);
                const int64_t v = top(dzdcImag,
                                      iterationPlan.DzdcImagCoefficientShift,
                                      iterationPlan.DzdcImagResidualBitShift);
                workspace.DzdcRealOutput[activeN] = residue(2 * (x * u - y * v));
                workspace.DzdcImagOutput[activeN] = residue(2 * (x * v + y * u));
            }
        }
    }
    const uint32_t stages = static_cast<uint32_t>(plan.stages);
    const uint32_t bitsPerDimension = MatrixDimensionBitsPerDimension<TransformWidth>(sharedMemoryBytes);
    const uint32_t dimensionCount = MatrixDimensionCount<TransformWidth>(stages, bitsPerDimension);
    const bool realProductEnabled = (iterationPlan.Flags & HpSharkNewtonPlanRealProduct) != 0u;
    const bool imagProductEnabled = (iterationPlan.Flags & HpSharkNewtonPlanImagProduct) != 0u;
    uint32_t dzdcProductMask = iterationPlan.Flags & HpSharkNewtonPlanDzdcProductMask;
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Split) {
        if (realProductEnabled && imagProductEnabled &&
            dzdcProductMask == HpSharkNewtonPlanDzdcProductMask)
            dzdcProductMask |= SplitCenterFlag;
    }
    const uint32_t rootCacheOffsetWords =
        MatrixRootCacheOffsetForSharedMemory<TransformWidth>(sharedMemoryBytes);
    const uint64_t rootCacheTag =
        PrepareMatrixRootCache(block, sharedData, rootCacheOffsetWords, roots, iterationPlan.PlanSlot);
    // The decision is uniform and stable for this plan slot throughout the
    // cooperative launch. Cached diagonals assume the canonical split.
    const bool retile = HpShark::NewtonExecution<SharkFloatParams>::Retile &&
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
                                             dzdcReal,
                                             dzdcImag,
                                             iterationPlan,
                                             oddPhase ? workspace.RealOutput : workspace.ZReal,
                                             oddPhase ? workspace.ImagOutput : workspace.ZImag,
                                             oddPhase ? workspace.DzdcRealOutput : workspace.DzdcReal,
                                             oddPhase ? workspace.DzdcImagOutput : workspace.DzdcImag,
                                             oddPhase ? workspace.ZReal : workspace.RealOutput,
                                             oddPhase ? workspace.ZImag : workspace.ImagOutput,
                                             oddPhase ? workspace.DzdcReal : workspace.DzdcRealOutput,
                                             oddPhase ? workspace.DzdcImag : workspace.DzdcImagOutput,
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
        dzdcReal,
        dzdcImag,
        iterationPlan,
        centerCanonical ? nullptr : (centerInputOdd ? workspace.RealOutput : workspace.ZReal),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.ImagOutput : workspace.ZImag),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.DzdcRealOutput : workspace.DzdcReal),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.DzdcImagOutput : workspace.DzdcImag),
        centerInputOdd ? workspace.ZReal : workspace.RealOutput,
        centerInputOdd ? workspace.ZImag : workspace.ImagOutput,
        centerInputOdd ? workspace.DzdcReal : workspace.DzdcRealOutput,
        centerInputOdd ? workspace.DzdcImag : workspace.DzdcImagOutput,
        centerF,
        centerP,
        centerPreviousF,
        centerPreviousBits,
        workspace.IgnoredPrecisionBits,
        centerCanonical,
        realProductEnabled,
        imagProductEnabled,
        dzdcProductMask,
        initializeCarry,
        reinterpret_cast<HpSharkNewtonPackedCarryPrefixDescriptor *>(carryDescriptors),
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
            inputOdd ? workspace.DzdcRealOutput : workspace.DzdcReal,
            inputOdd ? workspace.DzdcImagOutput : workspace.DzdcImag,
            inputOdd ? workspace.ZReal : workspace.RealOutput,
            inputOdd ? workspace.ZImag : workspace.ImagOutput,
            inputOdd ? workspace.DzdcReal : workspace.DzdcRealOutput,
            inputOdd ? workspace.DzdcImag : workspace.DzdcImagOutput,
            F,
            P,
            S,
            previousF,
            previousBits,
            finalPhase,
            iterationPlan.RealCoefficientCount,
            reinterpret_cast<HpSharkNewtonPackedCarryPrefixDescriptor *>(carryDescriptors),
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
                uint64_t *SharkRestrict derivativeReal,
                uint64_t *SharkRestrict derivativeImag,
                uint32_t length,
                bool realProductEnabled,
                bool imagProductEnabled,
                uint32_t dzdcProductMask)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    for (uint32_t index = rank; index < length; index += blockSize) {
        if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Split) {
            if ((dzdcProductMask & SplitCenterFlag) != 0u) {
                SplitCenter(grid,
                            block,
                            debugCombo,
                            real[index],
                            imag[index],
                            derivativeReal[index],
                            derivativeImag[index]);
                continue;
            }
        }
        const uint64_t x = real[index];
        const uint64_t y = imag[index];
        real[index] = realProductEnabled
                          ? NTT::MontgomeryMul(grid, block, debugCombo, NTT::AddP(x, y), NTT::SubP(x, y))
                          : 0ull;
        if (imagProductEnabled) {
            const uint64_t product = NTT::MontgomeryMul(grid, block, debugCombo, x, y);
            imag[index] = NTT::AddP(product, product);
        } else {
            imag[index] = 0ull;
        }
        {
            uint64_t dzdcReal = 0ull;
            uint64_t dzdcImag = 0ull;
            if (dzdcProductMask != 0u) {
                const uint64_t p1 =
                    (dzdcProductMask & HpSharkNewtonPlanDzdcP1) != 0u
                        ? NTT::MontgomeryMul(grid, block, debugCombo, x, derivativeReal[index])
                        : 0ull;
                const uint64_t p2 =
                    (dzdcProductMask & HpSharkNewtonPlanDzdcP2) != 0u
                        ? NTT::MontgomeryMul(grid, block, debugCombo, y, derivativeImag[index])
                        : 0ull;
                const uint64_t p3 =
                    (dzdcProductMask & HpSharkNewtonPlanDzdcP3) != 0u
                        ? NTT::MontgomeryMul(grid,
                                             block,
                                             debugCombo,
                                             NTT::AddP(x, y),
                                             NTT::AddP(derivativeReal[index], derivativeImag[index]))
                        : 0ull;
                const uint64_t realDifference = NTT::SubP(p1, p2);
                const uint64_t imagDifference = NTT::SubP(NTT::SubP(p3, p1), p2);
                dzdcReal = NTT::AddP(realDifference, realDifference);
                dzdcImag = NTT::AddP(imagDifference, imagDifference);
            }
            derivativeReal[index] = dzdcReal;
            derivativeImag[index] = dzdcImag;
        }
    }
    block.sync();
}

} // namespace OrbitArithmetic::NewtonDetail
