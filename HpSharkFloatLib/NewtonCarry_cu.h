#pragma once

#include "OrbitArithmetic_cu.h"

// Carry publication, prefix resolution and signed normalization for four simultaneous endpoints.
namespace OrbitArithmetic::NewtonDetail {
template <class SharkFloatParams, AlignedUnpackMode Mode>
static __device__ SharkForceInlineReleaseOnly int64_t
ComputeAlignedB16SignedLimb(cooperative_groups::grid_group &grid,
                            cooperative_groups::thread_block &block,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            const uint64_t *SharkRestrict spectrum,
                            const SharkNTT::Plan &plan,
                            const SharkNTT::RootTables &roots,
                            uint32_t coefficientCount,
                            uint64_t productBitOffset,
                            const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue,
                            uint32_t linearInputBitOffset,
                            uint64_t linearBitOffset,
                            uint32_t limbBegin,
                            uint32_t tileLimbCount,
                            uint32_t laneIndex)
{
    constexpr unsigned FullWarpMask = 0xFFFF'FFFFu;
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Wide &&
                  Mode == AlignedUnpackMode::StandardResidue) {
        if (plan.b == 20) {
            if (laneIndex >= tileLimbCount)
                return 0;
            const uint32_t index = limbBegin + laneIndex;
            int64_t sum =
                SignedLinearLimbContribution(linearValue, linearInputBitOffset, linearBitOffset, index);
            const uint64_t end = (static_cast<uint64_t>(index) + 1u) * 32u - 1u;
            if (coefficientCount && productBitOffset <= end) {
                // Wide.window: the final five starts below the upper edge
                // cover every contributing piece of a 64-bit signed residue.
                const uint32_t last = static_cast<uint32_t>((end - productBitOffset) / 20u);
#pragma unroll
                for (uint32_t lag = 0; lag < 5u; ++lag) {
                    const uint32_t k = last - lag;
                    if (lag <= last && k < coefficientCount)
                        sum += SignedResidueContribution(spectrum[k],
                                                         k,
                                                         index,
                                                         20u,
                                                         (SharkNTT::MagicPrime - 1u) >> 1u,
                                                         productBitOffset);
                }
            }
            return sum;
        }
    }
    MattsCudaAssert(plan.b == 16);
    const uint32_t limbIndex = limbBegin + laneIndex;
    const bool limbIsValid = laneIndex < tileLimbCount;
    const uint32_t limbEnd = limbBegin + tileLimbCount - 1u;
    const int64_t productLimbOffset = static_cast<int64_t>(productBitOffset >> 5u);
    const uint32_t productResidualBitOffset = static_cast<uint32_t>(productBitOffset & 31ull);
    const uint64_t halfPrime = (SharkNTT::MagicPrime - 1ull) >> 1;

    const uint64_t firstBit = limbBegin >= 3u ? static_cast<uint64_t>(limbBegin - 3u) * 32ull : 0ull;
    const uint64_t lastBit = (static_cast<uint64_t>(limbEnd) + 1ull) * 32ull - 1ull;
    const bool productOverlapsTile = productBitOffset <= lastBit;
    uint64_t firstCoefficient = 0;
    uint64_t lastCoefficient = 0;
    if (productOverlapsTile) {
        firstCoefficient =
            firstBit > productBitOffset ? (firstBit - productBitOffset + 15ull) / 16ull : 0ull;
        lastCoefficient = (lastBit - productBitOffset) / 16ull;
        if (coefficientCount != 0u && lastCoefficient >= coefficientCount)
            lastCoefficient = static_cast<uint64_t>(coefficientCount - 1u);
    }
    const bool hasProduct = productOverlapsTile && coefficientCount != 0u &&
                            firstCoefficient <= lastCoefficient && firstCoefficient < coefficientCount;

    int64_t total = limbIsValid ? SignedLinearLimbContribution(
                                      linearValue, linearInputBitOffset, linearBitOffset, limbIndex)
                                : 0;
    if (!hasProduct)
        return total;

    const int64_t pairIndex = static_cast<int64_t>(limbIndex) - productLimbOffset;
    const int64_t evenCoefficientIndex = pairIndex * 2ll;
    const int64_t oddCoefficientIndex = evenCoefficientIndex + 1ll;
    const uint64_t evenResidue =
        NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                           block,
                                                           debugCombo,
                                                           spectrum,
                                                           roots,
                                                           coefficientCount,
                                                           firstCoefficient,
                                                           lastCoefficient,
                                                           evenCoefficientIndex);
    const uint64_t oddResidue = NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                                   block,
                                                                                   debugCombo,
                                                                                   spectrum,
                                                                                   roots,
                                                                                   coefficientCount,
                                                                                   firstCoefficient,
                                                                                   lastCoefficient,
                                                                                   oddCoefficientIndex);

    uint64_t haloEven1Residue = 0;
    uint64_t haloEven2Residue = 0;
    uint64_t haloOdd1Residue = 0;
    uint64_t haloOdd2Residue = 0;
    uint64_t haloOdd3Residue = 0;
    if (laneIndex == 0u) {
        const int64_t tilePairIndex = static_cast<int64_t>(limbBegin) - productLimbOffset;
        haloEven1Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 1ll) * 2ll);
        haloEven2Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 2ll) * 2ll);
        haloOdd1Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 1ll) * 2ll + 1ll);
        haloOdd2Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 2ll) * 2ll + 1ll);
        if (productResidualBitOffset >= 16u) {
            haloOdd3Residue =
                NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   spectrum,
                                                                   roots,
                                                                   coefficientCount,
                                                                   firstCoefficient,
                                                                   lastCoefficient,
                                                                   (tilePairIndex - 3ll) * 2ll + 1ll);
        }
    }

    const uint32_t oddShift =
        productResidualBitOffset < 16u ? productResidualBitOffset + 16u : productResidualBitOffset - 16u;
    int64_t evenPiece0 = 0;
    int64_t evenPiece1 = 0;
    int64_t evenPiece2 = 0;
    int64_t oddPiece0 = 0;
    int64_t oddPiece1 = 0;
    int64_t oddPiece2 = 0;
    SignedB16ShiftPieces(
        evenResidue, productResidualBitOffset, halfPrime, evenPiece0, evenPiece1, evenPiece2);
    SignedB16ShiftPieces(oddResidue, oddShift, halfPrime, oddPiece0, oddPiece1, oddPiece2);

    int64_t haloEven1Piece0 = 0;
    int64_t haloEven1Piece1 = 0;
    int64_t haloEven1Piece2 = 0;
    int64_t haloEven2Piece0 = 0;
    int64_t haloEven2Piece1 = 0;
    int64_t haloEven2Piece2 = 0;
    int64_t haloOdd1Piece0 = 0;
    int64_t haloOdd1Piece1 = 0;
    int64_t haloOdd1Piece2 = 0;
    int64_t haloOdd2Piece0 = 0;
    int64_t haloOdd2Piece1 = 0;
    int64_t haloOdd2Piece2 = 0;
    int64_t haloOdd3Piece0 = 0;
    int64_t haloOdd3Piece1 = 0;
    int64_t haloOdd3Piece2 = 0;
    if (laneIndex == 0u) {
        SignedB16ShiftPieces(haloEven1Residue,
                             productResidualBitOffset,
                             halfPrime,
                             haloEven1Piece0,
                             haloEven1Piece1,
                             haloEven1Piece2);
        SignedB16ShiftPieces(haloEven2Residue,
                             productResidualBitOffset,
                             halfPrime,
                             haloEven2Piece0,
                             haloEven2Piece1,
                             haloEven2Piece2);
        SignedB16ShiftPieces(
            haloOdd1Residue, oddShift, halfPrime, haloOdd1Piece0, haloOdd1Piece1, haloOdd1Piece2);
        SignedB16ShiftPieces(
            haloOdd2Residue, oddShift, halfPrime, haloOdd2Piece0, haloOdd2Piece1, haloOdd2Piece2);
        if (productResidualBitOffset >= 16u) {
            SignedB16ShiftPieces(
                haloOdd3Residue, oddShift, halfPrime, haloOdd3Piece0, haloOdd3Piece1, haloOdd3Piece2);
        }
    }

    haloEven1Piece1 =
        static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloEven1Piece1), 0));
    haloEven2Piece2 =
        static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloEven2Piece2), 0));
    haloEven1Piece2 =
        static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloEven1Piece2), 0));
    if (productResidualBitOffset < 16u) {
        haloOdd1Piece1 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece1), 0));
        haloOdd2Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd2Piece2), 0));
        haloOdd1Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece2), 0));
    } else {
        haloOdd1Piece0 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece0), 0));
        haloOdd2Piece1 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd2Piece1), 0));
        haloOdd3Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd3Piece2), 0));
        haloOdd1Piece1 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece1), 0));
        haloOdd2Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd2Piece2), 0));
        haloOdd1Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece2), 0));
    }

    int64_t evenPrevious =
        static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(evenPiece1), 1u));
    int64_t evenTwoBack =
        static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(evenPiece2), 2u));
    if (laneIndex == 0u) {
        evenPrevious = haloEven1Piece1;
        evenTwoBack = haloEven2Piece2;
    } else if (laneIndex == 1u) {
        evenTwoBack = haloEven1Piece2;
    }

    total += evenPiece0 + evenPrevious + evenTwoBack;

    if (productResidualBitOffset < 16u) {
        int64_t oddPrevious =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece1), 1u));
        int64_t oddTwoBack =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece2), 2u));
        if (laneIndex == 0u) {
            oddPrevious = haloOdd1Piece1;
            oddTwoBack = haloOdd2Piece2;
        } else if (laneIndex == 1u) {
            oddTwoBack = haloOdd1Piece2;
        }
        total += oddPiece0 + oddPrevious + oddTwoBack;
    } else {
        int64_t oddPrevious =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece0), 1u));
        int64_t oddTwoBack =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece1), 2u));
        int64_t oddThreeBack =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece2), 3u));
        if (laneIndex == 0u) {
            oddPrevious = haloOdd1Piece0;
            oddTwoBack = haloOdd2Piece1;
            oddThreeBack = haloOdd3Piece2;
        } else if (laneIndex == 1u) {
            oddTwoBack = haloOdd1Piece1;
            oddThreeBack = haloOdd2Piece2;
        } else if (laneIndex == 2u) {
            oddThreeBack = haloOdd1Piece2;
        }
        total += oddPrevious + oddTwoBack + oddThreeBack;
    }

    return limbIsValid ? total : 0;
}

template <class SharkFloatParams>
__device__ void
FindLowestNonZero(cooperative_groups::grid_group &grid,
                  cooperative_groups::thread_block &block,
                  uint32_t *SharkRestrict realDigits,
                  uint32_t *SharkRestrict realControl,
                  uint32_t *SharkRestrict imagDigits,
                  uint32_t *SharkRestrict imagControl,
                  uint32_t *SharkRestrict dzdcRealDigits,
                  uint32_t *SharkRestrict dzdcRealControl,
                  uint32_t *SharkRestrict dzdcImagDigits,
                  uint32_t *SharkRestrict dzdcImagControl,
                  uint64_t *SharkRestrict sharedStorage)
{
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    uint32_t *SharkRestrict blockMinimum = reinterpret_cast<uint32_t *>(sharedStorage);
    const uint32_t realCount = realControl[FinalizationDigitLengthControl];
    const uint32_t imagCount = imagControl[FinalizationDigitLengthControl];
    const bool realEnabled = realControl[FinalizationNegativeControl] != 0u;
    const bool imagEnabled = imagControl[FinalizationNegativeControl] != 0u;
    const uint32_t dzdcRealCount = dzdcRealControl[FinalizationDigitLengthControl];
    const uint32_t dzdcImagCount = dzdcImagControl[FinalizationDigitLengthControl];
    const bool dzdcRealEnabled = dzdcRealControl[FinalizationNegativeControl] != 0u;
    const bool dzdcImagEnabled = dzdcImagControl[FinalizationNegativeControl] != 0u;

    if (threadIndex == 0u) {
        blockMinimum[0] = realEnabled ? realCount : 0u;
        blockMinimum[1] = imagEnabled ? imagCount : 0u;
        blockMinimum[2] = dzdcRealEnabled ? dzdcRealCount : 0u;
        blockMinimum[3] = dzdcImagEnabled ? dzdcImagCount : 0u;
    }
    __syncthreads();

    uint32_t maximumCount = realEnabled ? realCount : 0u;
    maximumCount = imagEnabled && imagCount > maximumCount ? imagCount : maximumCount;
    maximumCount = dzdcRealEnabled && dzdcRealCount > maximumCount ? dzdcRealCount : maximumCount;
    maximumCount = dzdcImagEnabled && dzdcImagCount > maximumCount ? dzdcImagCount : maximumCount;

    uint32_t realLocalMinimum = realEnabled ? realCount : 0u;
    uint32_t imagLocalMinimum = imagEnabled ? imagCount : 0u;
    uint32_t dzdcRealLocalMinimum = dzdcRealEnabled ? dzdcRealCount : 0u;
    uint32_t dzdcImagLocalMinimum = dzdcImagEnabled ? dzdcImagCount : 0u;

    for (uint32_t index = GridThreadRank(block); index < maximumCount; index += gridSize) {
        if (realEnabled && index < realCount && realDigits[index] != 0u)
            realLocalMinimum = realLocalMinimum < index ? realLocalMinimum : index;
        if (imagEnabled && index < imagCount && imagDigits[index] != 0u)
            imagLocalMinimum = imagLocalMinimum < index ? imagLocalMinimum : index;
        if (dzdcRealEnabled && index < dzdcRealCount && dzdcRealDigits[index] != 0u)
            dzdcRealLocalMinimum = dzdcRealLocalMinimum < index ? dzdcRealLocalMinimum : index;
        if (dzdcImagEnabled && index < dzdcImagCount && dzdcImagDigits[index] != 0u)
            dzdcImagLocalMinimum = dzdcImagLocalMinimum < index ? dzdcImagLocalMinimum : index;
    }

    if (realEnabled && realLocalMinimum != realCount)
        atomicMin(&blockMinimum[0], realLocalMinimum);
    if (imagEnabled && imagLocalMinimum != imagCount)
        atomicMin(&blockMinimum[1], imagLocalMinimum);
    if (dzdcRealEnabled && dzdcRealLocalMinimum != dzdcRealCount)
        atomicMin(&blockMinimum[2], dzdcRealLocalMinimum);
    if (dzdcImagEnabled && dzdcImagLocalMinimum != dzdcImagCount)
        atomicMin(&blockMinimum[3], dzdcImagLocalMinimum);
    __syncthreads();

    if (threadIndex == 0u) {
        if (realEnabled && blockMinimum[0] != realCount)
            atomicMin(&realControl[FinalizationNonZeroReductionControl], blockMinimum[0]);
        if (imagEnabled && blockMinimum[1] != imagCount)
            atomicMin(&imagControl[FinalizationNonZeroReductionControl], blockMinimum[1]);
        if (dzdcRealEnabled && blockMinimum[2] != dzdcRealCount) {
            atomicMin(&dzdcRealControl[FinalizationNonZeroReductionControl], blockMinimum[2]);
        }
        if (dzdcImagEnabled && blockMinimum[3] != dzdcImagCount) {
            atomicMin(&dzdcImagControl[FinalizationNonZeroReductionControl], blockMinimum[3]);
        }
    }
    grid.sync();

    if constexpr (HpShark::Debug) {
        for (uint32_t index = GridThreadRank(block); index < maximumCount; index += gridSize) {
            const uint32_t realLowest = realControl[FinalizationNonZeroReductionControl];
            const uint32_t imagLowest = imagControl[FinalizationNonZeroReductionControl];
            if (realEnabled && index < realCount) {
                if (index < realLowest)
                    MattsCudaAssert(realDigits[index] == 0u);
                if (index == realLowest)
                    MattsCudaAssert(realDigits[index] != 0u);
            }
            if (imagEnabled && index < imagCount) {
                if (index < imagLowest)
                    MattsCudaAssert(imagDigits[index] == 0u);
                if (index == imagLowest)
                    MattsCudaAssert(imagDigits[index] != 0u);
            }
            {
                const uint32_t dzdcRealLowest = dzdcRealControl[FinalizationNonZeroReductionControl];
                const uint32_t dzdcImagLowest = dzdcImagControl[FinalizationNonZeroReductionControl];
                if (dzdcRealEnabled && index < dzdcRealCount) {
                    if (index < dzdcRealLowest)
                        MattsCudaAssert(dzdcRealDigits[index] == 0u);
                    if (index == dzdcRealLowest)
                        MattsCudaAssert(dzdcRealDigits[index] != 0u);
                }
                if (dzdcImagEnabled && index < dzdcImagCount) {
                    if (index < dzdcImagLowest)
                        MattsCudaAssert(dzdcImagDigits[index] == 0u);
                    if (index == dzdcImagLowest)
                        MattsCudaAssert(dzdcImagDigits[index] != 0u);
                }
            }
        }
        grid.sync();
    }
}

static __device__ void
PublishCarryPrefixState(uint32_t *SharkRestrict state, CarryPrefixDescriptorState value)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicState(*state);
    atomicState.store(static_cast<uint32_t>(value), cuda::memory_order_release);
}

static __device__ uint32_t
LoadCarryPrefixState(uint32_t *SharkRestrict state)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicState(*state);
    return atomicState.load(cuda::memory_order_acquire);
}

static __device__ uint32_t
LoadCarryPrefixTransform(uint32_t *SharkRestrict transform)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicTransform(*transform);
    return atomicTransform.load(cuda::memory_order_relaxed);
}

static __device__ uint32_t
LoadCarryPrefixLookbackStatus(uint32_t *SharkRestrict status)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_block> atomicStatus(*status);
    return atomicStatus.load(cuda::memory_order_acquire);
}

static __device__ void
StoreCarryPrefixLookbackStatus(uint32_t *SharkRestrict status, uint32_t value)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_block> atomicStatus(*status);
    atomicStatus.store(value, cuda::memory_order_release);
}

static __device__ bool
IsCarryPrefixLookbackComplete(uint32_t *SharkRestrict control, uint32_t token, uint32_t lane)
{
    if (control == nullptr)
        return false;

    const uint32_t loadedControl = lane == 0u ? LoadCarryPrefixLookbackStatus(control) : 0u;
    const uint32_t controlStatus = __shfl_sync(0xFFFF'FFFFu, loadedControl, 0);
    return controlStatus == PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::Ready);
}

static __device__ void
StoreCarryPrefixTransform(uint32_t *SharkRestrict transform, uint32_t value)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicTransform(*transform);
    atomicTransform.store(value, cuda::memory_order_relaxed);
}

static __device__ void
PublishCarryPrefixDescriptorAggregate(HpSharkNewtonPackedCarryPrefixDescriptor &descriptor,
                                      uint32_t aggregate)
{
    StoreCarryPrefixTransform(&descriptor.AggregateTransform, aggregate);
    PublishCarryPrefixState(&descriptor.State, CarryPrefixDescriptorState::Aggregate);
}

static __device__ void
PublishCarryPrefixDescriptorPrefix(HpSharkNewtonPackedCarryPrefixDescriptor &descriptor, uint32_t prefix)
{
    StoreCarryPrefixTransform(&descriptor.PrefixTransform, prefix);
    PublishCarryPrefixState(&descriptor.State, CarryPrefixDescriptorState::Prefix);
}

static __device__ uint32_t
ResolveCarryPrefixHistory(HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
                          uint32_t part,
                          uint32_t lane)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    uint32_t exclusive = Identity;
    int32_t previousPart = static_cast<int32_t>(part) - 1;
    int spin = 0;

    while (previousPart >= 0) {
        const int32_t descriptorIndex = previousPart - static_cast<int32_t>(lane);
        const bool validDescriptor = descriptorIndex >= 0;
        CarryPrefixDescriptorState state = CarryPrefixDescriptorState::Empty;
        uint32_t descriptorCount = 0;
        uint32_t validDescriptorCount = 0;
        bool foundPrefix = false;

        do {
            if (validDescriptor && state == CarryPrefixDescriptorState::Empty) {
                state = static_cast<CarryPrefixDescriptorState>(
                    LoadCarryPrefixState(&descriptors[descriptorIndex].State));
            }

            const unsigned validMask = __ballot_sync(0xFFFF'FFFFu, validDescriptor);
            const unsigned readyMask = __ballot_sync(
                0xFFFF'FFFFu, !validDescriptor || state != CarryPrefixDescriptorState::Empty);
            const unsigned unresolvedMask = validMask & ~readyMask;
            validDescriptorCount = static_cast<uint32_t>(__popc(validMask));
            const uint32_t contiguousReadyCount = unresolvedMask == 0u
                                                      ? validDescriptorCount
                                                      : static_cast<uint32_t>(__ffs(unresolvedMask) - 1);
            const unsigned contiguousReadyMask =
                contiguousReadyCount == 32u ? 0xFFFF'FFFFu : ((1u << contiguousReadyCount) - 1u);
            const unsigned prefixMask =
                __ballot_sync(0xFFFF'FFFFu,
                              validDescriptor && state == CarryPrefixDescriptorState::Prefix) &
                contiguousReadyMask;

            if (prefixMask != 0u) {
                descriptorCount = static_cast<uint32_t>(__ffs(prefixMask));
                foundPrefix = true;
            } else if (contiguousReadyCount == validDescriptorCount) {
                descriptorCount = validDescriptorCount;
            }

            if (descriptorCount == 0u) {
                if (++spin == 64) {
                    __nanosleep(64);
                    spin = 0;
                }
            }
        } while (descriptorCount == 0u);

        MattsCudaAssert(descriptorCount <= validDescriptorCount);
        MattsCudaAssert(lane >= descriptorCount || state == CarryPrefixDescriptorState::Aggregate ||
                        state == CarryPrefixDescriptorState::Prefix);
        uint32_t transform = Identity;
        if (lane < descriptorCount) {
            transform = state == CarryPrefixDescriptorState::Prefix
                            ? LoadCarryPrefixTransform(&descriptors[descriptorIndex].PrefixTransform)
                            : LoadCarryPrefixTransform(&descriptors[descriptorIndex].AggregateTransform);
        }

        uint32_t windowTransform = transform;
#pragma unroll
        for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
            const uint32_t older = __shfl_down_sync(0xFFFF'FFFFu, windowTransform, offset);
            if (lane + offset < descriptorCount)
                windowTransform = ComposePackedCarryPrefixes(older, windowTransform);
        }

        if (lane == 0u)
            exclusive = ComposePackedCarryPrefixes(windowTransform, exclusive);
        if (foundPrefix)
            break;
        const int32_t nextPreviousPart = previousPart - static_cast<int32_t>(descriptorCount);
        MattsCudaAssert(nextPreviousPart < previousPart);
        previousPart = nextPreviousPart;
    }

    return __shfl_sync(0xFFFF'FFFFu, exclusive, 0);
}

static __device__ uint32_t
ResolveCarryPrefixWindow(HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
                         uint32_t part,
                         uint32_t window,
                         uint32_t lane,
                         uint32_t controlToken,
                         uint32_t *SharkRestrict lookbackControl,
                         uint32_t *SharkRestrict windowStatus,
                         bool *SharkRestrict cancelled)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const int32_t windowStart = static_cast<int32_t>(part) - 1 - static_cast<int32_t>(window * 32u);
    *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Pending);
    *cancelled = false;

    if (windowStart < 0) {
        if (IsCarryPrefixLookbackComplete(lookbackControl, controlToken, lane)) {
            *cancelled = true;
            return Identity;
        }
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::End);
        return Identity;
    }

    const int32_t descriptorIndex = windowStart - static_cast<int32_t>(lane);
    const bool validDescriptor = descriptorIndex >= 0;
    CarryPrefixDescriptorState state = CarryPrefixDescriptorState::Empty;
    uint32_t descriptorCount = 0u;
    uint32_t validDescriptorCount = 0u;
    bool foundPrefix = false;
    int spin = 0;

    do {
        if (IsCarryPrefixLookbackComplete(lookbackControl, controlToken, lane)) {
            *cancelled = true;
            return Identity;
        }

        if (validDescriptor && state == CarryPrefixDescriptorState::Empty) {
            state = static_cast<CarryPrefixDescriptorState>(
                LoadCarryPrefixState(&descriptors[descriptorIndex].State));
        }

        const unsigned validMask = __ballot_sync(0xFFFF'FFFFu, validDescriptor);
        const unsigned readyMask =
            __ballot_sync(0xFFFF'FFFFu, !validDescriptor || state != CarryPrefixDescriptorState::Empty);
        const unsigned unresolvedMask = validMask & ~readyMask;
        validDescriptorCount = static_cast<uint32_t>(__popc(validMask));
        const uint32_t contiguousReadyCount = unresolvedMask == 0u
                                                  ? validDescriptorCount
                                                  : static_cast<uint32_t>(__ffs(unresolvedMask) - 1);
        const unsigned contiguousReadyMask =
            contiguousReadyCount == 32u ? 0xFFFF'FFFFu : ((1u << contiguousReadyCount) - 1u);
        const unsigned prefixMask =
            __ballot_sync(0xFFFF'FFFFu, validDescriptor && state == CarryPrefixDescriptorState::Prefix) &
            contiguousReadyMask;

        if (prefixMask != 0u) {
            descriptorCount = static_cast<uint32_t>(__ffs(prefixMask));
            foundPrefix = true;
        } else if (contiguousReadyCount == validDescriptorCount) {
            descriptorCount = validDescriptorCount;
        }

        if (descriptorCount == 0u) {
            if (++spin == 64) {
                __nanosleep(64);
                spin = 0;
            }
        }
    } while (descriptorCount == 0u);

    MattsCudaAssert(descriptorCount <= validDescriptorCount);
    MattsCudaAssert(lane >= descriptorCount || state == CarryPrefixDescriptorState::Aggregate ||
                    state == CarryPrefixDescriptorState::Prefix);
    uint32_t transform = Identity;
    if (lane < descriptorCount) {
        transform = state == CarryPrefixDescriptorState::Prefix
                        ? LoadCarryPrefixTransform(&descriptors[descriptorIndex].PrefixTransform)
                        : LoadCarryPrefixTransform(&descriptors[descriptorIndex].AggregateTransform);
    }

    uint32_t windowTransform = transform;
#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        const uint32_t older = __shfl_down_sync(0xFFFF'FFFFu, windowTransform, offset);
        if (lane + offset < descriptorCount)
            windowTransform = ComposePackedCarryPrefixes(older, windowTransform);
    }

    if (foundPrefix)
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Prefix);
    else if (windowStart < 32)
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::End);
    else
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Ready);

    return __shfl_sync(0xFFFF'FFFFu, windowTransform, 0);
}

static __device__ void
ResolveCarryPrefixBlockExclusive(HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
                                 uint32_t part,
                                 uint32_t lane,
                                 uint32_t warp,
                                 uint32_t numWarps,
                                 uint32_t lookbackBatchCount,
                                 uint32_t *SharkRestrict packedLookbackTransforms,
                                 uint32_t *SharkRestrict packedLookbackStates)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t initialToken = MakeCarryPrefixLookbackToken(part, 0u, lookbackBatchCount);

    if (warp == 0u && lane == 0u)
        StoreCarryPrefixLookbackStatus(
            &packedLookbackStates[CarryPrefixControlSlot],
            PackCarryPrefixLookbackStatus(initialToken, CarryPrefixLookbackStatus::Pending));

    if (numWarps == 1u) {
        const uint32_t packedBlockExclusive = ResolveCarryPrefixHistory(descriptors, part, lane);
        if (warp == 0u && lane == 0u) {
            packedLookbackTransforms[CarryPrefixControlSlot] = packedBlockExclusive;
            StoreCarryPrefixLookbackStatus(
                &packedLookbackStates[CarryPrefixControlSlot],
                PackCarryPrefixLookbackStatus(initialToken, CarryPrefixLookbackStatus::Ready));
        }
        return;
    }

    if (warp == 0u) {
        // Warp zero consumes the per-warp windows in order and owns the control slot.
        uint32_t batch = 0u;
        uint32_t accumulated = Identity;
        bool done = false;
        while (!done) {
            const uint32_t token = MakeCarryPrefixLookbackToken(part, batch, lookbackBatchCount);
            uint32_t windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Pending);
            bool cancelled = false;
            const uint32_t windowTransform = ResolveCarryPrefixWindow(
                descriptors, part, batch * numWarps, lane, token, nullptr, &windowStatus, &cancelled);
            MattsCudaAssert(!cancelled);

            uint32_t lane0Done = 0u;
            uint32_t nextBatch = batch;
            if (lane == 0u) {
                uint32_t batchTransform = windowTransform;
                bool batchDone =
                    windowStatus == static_cast<uint32_t>(CarryPrefixLookbackStatus::Prefix) ||
                    windowStatus == static_cast<uint32_t>(CarryPrefixLookbackStatus::End);

                if (!batchDone) {
                    for (uint32_t windowWarp = 1u; windowWarp < numWarps; ++windowWarp) {
                        uint32_t slotStatus = 0u;
                        int spin = 0;
                        do {
                            slotStatus =
                                LoadCarryPrefixLookbackStatus(&packedLookbackStates[windowWarp]);
                            if (slotStatus == PackCarryPrefixLookbackStatus(
                                                  token, CarryPrefixLookbackStatus::Ready) ||
                                slotStatus == PackCarryPrefixLookbackStatus(
                                                  token, CarryPrefixLookbackStatus::Prefix) ||
                                slotStatus ==
                                    PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::End))
                                break;
                            if (++spin == 64) {
                                __nanosleep(64);
                                spin = 0;
                            }
                        } while (true);

                        const CarryPrefixLookbackStatus status = static_cast<CarryPrefixLookbackStatus>(
                            slotStatus & CarryPrefixLookbackStatusMask);
                        batchTransform = ComposePackedCarryPrefixes(packedLookbackTransforms[windowWarp],
                                                                    batchTransform);
                        if (status == CarryPrefixLookbackStatus::Prefix ||
                            status == CarryPrefixLookbackStatus::End) {
                            batchDone = true;
                            break;
                        }
                    }
                }

                accumulated = ComposePackedCarryPrefixes(batchTransform, accumulated);
                if (batchDone) {
                    packedLookbackTransforms[CarryPrefixControlSlot] = accumulated;
                    StoreCarryPrefixLookbackStatus(
                        &packedLookbackStates[CarryPrefixControlSlot],
                        PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::Ready));
                    lane0Done = 1u;
                } else {
                    nextBatch = batch + 1u;
                    const uint32_t nextToken =
                        MakeCarryPrefixLookbackToken(part, nextBatch, lookbackBatchCount);
                    StoreCarryPrefixLookbackStatus(
                        &packedLookbackStates[CarryPrefixControlSlot],
                        PackCarryPrefixLookbackStatus(nextToken, CarryPrefixLookbackStatus::Pending));
                }
            }

            done = __shfl_sync(0xFFFF'FFFFu, lane0Done, 0) != 0u;
            if (!done)
                batch = __shfl_sync(0xFFFF'FFFFu, nextBatch, 0);
        }
    } else {
        // Other warps resolve one window, then follow the coordinator command.
        for (uint32_t batch = 0u; batch < lookbackBatchCount; ++batch) {
            const uint32_t token = MakeCarryPrefixLookbackToken(part, batch, lookbackBatchCount);
            uint32_t windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Pending);
            bool cancelled = false;
            const uint32_t windowTransform = ResolveCarryPrefixWindow(descriptors,
                                                                      part,
                                                                      batch * numWarps + warp,
                                                                      lane,
                                                                      token,
                                                                      packedLookbackStates,
                                                                      &windowStatus,
                                                                      &cancelled);
            if (cancelled)
                break;

            if (lane == 0u) {
                packedLookbackTransforms[warp] = windowTransform;
                StoreCarryPrefixLookbackStatus(
                    &packedLookbackStates[warp],
                    PackCarryPrefixLookbackStatus(token,
                                                  static_cast<CarryPrefixLookbackStatus>(windowStatus)));
            }

            bool complete = false;
            bool advance = false;
            do {
                const uint32_t controlStatus =
                    lane == 0u
                        ? LoadCarryPrefixLookbackStatus(&packedLookbackStates[CarryPrefixControlSlot])
                        : 0u;
                const uint32_t command = __shfl_sync(0xFFFF'FFFFu, controlStatus, 0);
                const uint32_t nextToken =
                    batch + 1u < lookbackBatchCount
                        ? MakeCarryPrefixLookbackToken(part, batch + 1u, lookbackBatchCount)
                        : 0u;
                if (command == PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::Ready)) {
                    complete = true;
                } else if (batch + 1u < lookbackBatchCount &&
                           command == PackCarryPrefixLookbackStatus(nextToken,
                                                                    CarryPrefixLookbackStatus::Ready)) {
                    complete = true;
                } else if (batch + 1u < lookbackBatchCount &&
                           command == PackCarryPrefixLookbackStatus(
                                          nextToken, CarryPrefixLookbackStatus::Pending)) {
                    advance = true;
                } else if (lane == 0u) {
                    __nanosleep(64);
                }
            } while (!complete && !advance);

            if (complete)
                break;
        }
    }
}

template <class SharkFloatParams>
static __device__ void
EmitPackedCarryPrefixDigits(uint32_t packedInclusive,
                            uint32_t packedBlockExclusive,
                            uint32_t packedWarpPrefix,
                            uint32_t lane,
                            bool hasValue,
                            uint32_t index,
                            uint32_t count,
                            uint32_t capacity,
                            const int64_t *SharkRestrict realLimbs,
                            uint32_t *SharkRestrict realDigits,
                            uint32_t *SharkRestrict realControl,
                            const int64_t *SharkRestrict imagLimbs,
                            uint32_t *SharkRestrict imagDigits,
                            uint32_t *SharkRestrict imagControl,
                            const int64_t *SharkRestrict dzdcRealLimbs,
                            uint32_t *SharkRestrict dzdcRealDigits,
                            uint32_t *SharkRestrict dzdcRealControl,
                            const int64_t *SharkRestrict dzdcImagLimbs,
                            uint32_t *SharkRestrict dzdcImagDigits,
                            uint32_t *SharkRestrict dzdcImagControl)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, 1);
    const uint32_t packedLocalExclusive = lane == 0u ? Identity : previous;
    if (!hasValue)
        return;

    const uint32_t packedExclusive = ComposePackedCarryPrefixes(
        packedBlockExclusive, ComposePackedCarryPrefixes(packedWarpPrefix, packedLocalExclusive));
    const uint32_t packedCarries = ApplyPackedCarryPrefix(packedExclusive, 0);

    StoreSignedCarryDigit(realLimbs[index],
                          static_cast<int32_t>(packedCarries & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          realDigits,
                          realControl);
    StoreSignedCarryDigit(imagLimbs[index],
                          static_cast<int32_t>((packedCarries >> 8u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          imagDigits,
                          imagControl);
    StoreSignedCarryDigit(dzdcRealLimbs[index],
                          static_cast<int32_t>((packedCarries >> 16u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          dzdcRealDigits,
                          dzdcRealControl);
    StoreSignedCarryDigit(dzdcImagLimbs[index],
                          static_cast<int32_t>((packedCarries >> 24u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          dzdcImagDigits,
                          dzdcImagControl);
}

template <class SharkFloatParams>
static __device__ void
EmitPackedCarryPrefixDigitValues(uint32_t packedInclusive,
                                 uint32_t packedBlockExclusive,
                                 uint32_t packedWarpPrefix,
                                 uint32_t lane,
                                 bool hasValue,
                                 uint32_t index,
                                 uint32_t count,
                                 uint32_t capacity,
                                 int64_t realLimb,
                                 uint32_t *SharkRestrict realDigits,
                                 uint32_t *SharkRestrict realControl,
                                 int64_t imagLimb,
                                 uint32_t *SharkRestrict imagDigits,
                                 uint32_t *SharkRestrict imagControl,
                                 int64_t dzdcRealLimb,
                                 uint32_t *SharkRestrict dzdcRealDigits,
                                 uint32_t *SharkRestrict dzdcRealControl,
                                 int64_t dzdcImagLimb,
                                 uint32_t *SharkRestrict dzdcImagDigits,
                                 uint32_t *SharkRestrict dzdcImagControl)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, 1);
    const uint32_t packedLocalExclusive = lane == 0u ? Identity : previous;
    if (!hasValue)
        return;

    const uint32_t packedExclusive = ComposePackedCarryPrefixes(
        packedBlockExclusive, ComposePackedCarryPrefixes(packedWarpPrefix, packedLocalExclusive));
    const uint32_t packedCarries = ApplyPackedCarryPrefix(packedExclusive, 0);

    StoreSignedCarryDigit(realLimb,
                          static_cast<int32_t>(packedCarries & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          realDigits,
                          realControl);
    StoreSignedCarryDigit(imagLimb,
                          static_cast<int32_t>((packedCarries >> 8u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          imagDigits,
                          imagControl);
    StoreSignedCarryDigit(dzdcRealLimb,
                          static_cast<int32_t>((packedCarries >> 16u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          dzdcRealDigits,
                          dzdcRealControl);
    StoreSignedCarryDigit(dzdcImagLimb,
                          static_cast<int32_t>((packedCarries >> 24u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          dzdcImagDigits,
                          dzdcImagControl);
}

template <class SharkFloatParams>
__device__ void
InitializeCarryPrefixTransformsDLB(cooperative_groups::grid_group &grid,
                                   cooperative_groups::thread_block &block,
                                   uint32_t count,
                                   uint32_t capacity,
                                   HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
                                   uint64_t *SharkRestrict sharedStorage)
{
    if (count == 0u)
        return;

    const uint32_t blockSize = block.dim_threads().x;
    const uint32_t numParts = (count + blockSize - 1u) / blockSize;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t lane = threadIndex & 31u;
    const uint32_t warp = threadIndex >> 5u;
    const uint32_t numWarps = (blockSize + 31u) >> 5u;
    uint32_t *SharkRestrict packedCarryPrefixShared = reinterpret_cast<uint32_t *>(sharedStorage);
    uint32_t *SharkRestrict packedLookbackStates =
        packedCarryPrefixShared + CarryPrefixLookbackStatesOffset;

    MattsCudaAssert(blockSize >= 32u && (blockSize & 31u) == 0u);
    MattsCudaAssert(numWarps <= CarryPrefixMaxWarps);
    MattsCudaAssert(capacity >= count);

    const uint32_t lookbackWindowsPerBatch = numWarps * 32u;
    const uint32_t lookbackBatchCount =
        numWarps == 1u ? 1u : (numParts + lookbackWindowsPerBatch - 1u) / lookbackWindowsPerBatch;
    MattsCudaAssert(lookbackBatchCount != 0u);
    MattsCudaAssert(numParts <= (1u << 30u) / lookbackBatchCount);

    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    const uint32_t processorId = block.group_index().x;
    const uint32_t firstPart = processorId < numParts ? processorId : 0u;
    const uint32_t firstToken = MakeCarryPrefixLookbackToken(firstPart, 0u, lookbackBatchCount);
    for (uint32_t part = GridThreadRank(block); part < numParts; part += gridSize)
        PublishCarryPrefixState(&descriptors[part].State, CarryPrefixDescriptorState::Empty);
    if (lane == 0u)
        StoreCarryPrefixLookbackStatus(
            &packedLookbackStates[warp],
            PackCarryPrefixLookbackStatus(firstToken, CarryPrefixLookbackStatus::Pending));
    // The caller must grid-sync before PrefixCarryTransformsDLB consumes these states.
}

// Build the four active stream transfers, resolve one packed DLB prefix, and emit
// the corresponding digits. Newton-Raphson uses all four packed bytes so the
// reference orbit and both derivative streams share this complete carry path.
template <class SharkFloatParams>
__device__ void
PrefixCarryTransformsDLB(cooperative_groups::grid_group &grid,
                         cooperative_groups::thread_block &block,
                         uint32_t count,
                         uint32_t capacity,
                         const int64_t *SharkRestrict realLimbs,
                         uint32_t *SharkRestrict realDigits,
                         uint32_t *SharkRestrict realControl,
                         const int64_t *SharkRestrict imagLimbs,
                         uint32_t *SharkRestrict imagDigits,
                         uint32_t *SharkRestrict imagControl,
                         const int64_t *SharkRestrict dzdcRealLimbs,
                         uint32_t *SharkRestrict dzdcRealDigits,
                         uint32_t *SharkRestrict dzdcRealControl,
                         const int64_t *SharkRestrict dzdcImagLimbs,
                         uint32_t *SharkRestrict dzdcImagDigits,
                         uint32_t *SharkRestrict dzdcImagControl,
                         HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
                         uint64_t *SharkRestrict sharedStorage)
{
    if (count == 0u)
        return;

    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t blockSize = block.dim_threads().x;
    const uint32_t numParts = (count + blockSize - 1u) / blockSize;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t lane = threadIndex & 31u;
    const uint32_t warp = threadIndex >> 5u;
    const uint32_t numWarps = (blockSize + 31u) >> 5u;
    // Shared scratch is partitioned into warp aggregates, warp prefixes, lookback transforms, and
    // per-warp lookback states. Slot zero is the coordinator's control/transform slot.
    uint32_t *SharkRestrict packedCarryPrefixShared = reinterpret_cast<uint32_t *>(sharedStorage);
    uint32_t *SharkRestrict packedWarpAggregates =
        packedCarryPrefixShared + CarryPrefixWarpAggregatesOffset;
    uint32_t *SharkRestrict packedWarpPrefixes = packedCarryPrefixShared + CarryPrefixWarpPrefixesOffset;
    uint32_t *SharkRestrict packedLookbackTransforms =
        packedCarryPrefixShared + CarryPrefixLookbackTransformsOffset;
    uint32_t *SharkRestrict packedLookbackStates =
        packedCarryPrefixShared + CarryPrefixLookbackStatesOffset;

    MattsCudaAssert(blockSize >= 32u && (blockSize & 31u) == 0u);
    MattsCudaAssert(numWarps <= CarryPrefixMaxWarps);
    MattsCudaAssert(capacity >= count);
    // Descriptors and lookback states were initialized before the preceding publication barrier,
    // which publishes them before this DLB pass begins.

    const uint32_t lookbackWindowsPerBatch = numWarps * 32u;
    const uint32_t lookbackBatchCount =
        numWarps == 1u ? 1u : (numParts + lookbackWindowsPerBatch - 1u) / lookbackWindowsPerBatch;
    MattsCudaAssert(lookbackBatchCount != 0u);
    MattsCudaAssert(numParts <= (1u << 30u) / lookbackBatchCount);

    const uint32_t processorId = block.group_index().x;
    const uint32_t activeProcessors = gridDim.x;

    for (uint32_t part = processorId; part < numParts; part += activeProcessors) {
        // Form the inclusive transform for this thread, then reduce the block to one aggregate.
        const uint32_t base = part * blockSize;
        const uint32_t index = base + threadIndex;
        const bool hasValue = index < count;

        uint32_t packedInclusive = Identity;
        if (hasValue) {
            packedInclusive = MakeSignedCarryPrefixByte(realLimbs[index]);
            packedInclusive |= MakeSignedCarryPrefixByte(imagLimbs[index]) << 8u;
            packedInclusive |= MakeSignedCarryPrefixByte(dzdcRealLimbs[index]) << 16u;
            packedInclusive |= MakeSignedCarryPrefixByte(dzdcImagLimbs[index]) << 24u;
        }

#pragma unroll
        for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, offset);
            if (lane >= offset)
                packedInclusive = ComposePackedCarryPrefixes(previous, packedInclusive);
        }

        const uint32_t warpEnd = (warp + 1u) * 32u;
        const uint32_t warpLastThread = (warpEnd < blockSize ? warpEnd : blockSize) - 1u;
        if (threadIndex == warpLastThread)
            packedWarpAggregates[warp] = packedInclusive;
        __syncthreads();

        uint32_t packedAggregate = Identity;
        if (threadIndex < 32u) {
            uint32_t packedWarpInclusive = lane < numWarps ? packedWarpAggregates[lane] : Identity;
#pragma unroll
            for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
                const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, offset);
                if (lane >= offset && lane < numWarps)
                    packedWarpInclusive = ComposePackedCarryPrefixes(previous, packedWarpInclusive);
            }

            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, 1);
            if (lane < numWarps)
                packedWarpPrefixes[lane] = lane == 0u ? Identity : previous;
            packedAggregate =
                __shfl_sync(0xFFFF'FFFFu, packedWarpInclusive, static_cast<int>(numWarps - 1u));
        }

        if (threadIndex == 0u)
            PublishCarryPrefixDescriptorAggregate(descriptors[part], packedAggregate);

        // Resolve all earlier descriptor aggregates and publish this block's exclusive prefix.
        ResolveCarryPrefixBlockExclusive(descriptors,
                                         part,
                                         lane,
                                         warp,
                                         numWarps,
                                         lookbackBatchCount,
                                         packedLookbackTransforms,
                                         packedLookbackStates);

        if (threadIndex == 0u) {
            // Only the publishing lane may read the shared result before the block barrier.
            const uint32_t resolvedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
            PublishCarryPrefixDescriptorPrefix(
                descriptors[part], ComposePackedCarryPrefixes(resolvedBlockExclusive, packedAggregate));
        }
        __syncthreads();

        // Apply the block, warp, and local prefixes to each active stream.
        const uint32_t packedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
        EmitPackedCarryPrefixDigits<SharkFloatParams>(packedInclusive,
                                                      packedBlockExclusive,
                                                      packedWarpPrefixes[warp],
                                                      lane,
                                                      hasValue,
                                                      index,
                                                      count,
                                                      capacity,
                                                      realLimbs,
                                                      realDigits,
                                                      realControl,
                                                      imagLimbs,
                                                      imagDigits,
                                                      imagControl,
                                                      dzdcRealLimbs,
                                                      dzdcRealDigits,
                                                      dzdcRealControl,
                                                      dzdcImagLimbs,
                                                      dzdcImagDigits,
                                                      dzdcImagControl);
        // The next partition's aggregate barrier protects shared scratch reuse.
    }
    grid.sync();
}

// B16 path: compute the signed limb contributions in the same warp that builds the carry
// transform.  This keeps the normal/release path from materializing and then rereading four
// limb arrays, while MaterializeLimbs preserves the exact Debug checksum buffers.
// Every lane participates, even in the last partial warp. The terminal
// lane owns any sign-extension words and folds them in before publication.
static __device__ void
SummarizeDigits(HpSharkDigitSummary &summary,
                const uint32_t *digits,
                const uint32_t *control,
                uint32_t index,
                uint32_t count,
                uint32_t lane)
{
    const uint32_t word = index < count ? digits[index] : 0u;
    const uint32_t nonzero = __ballot_sync(0xffffffffu, word != 0u);
    const uint32_t different = __ballot_sync(0xffffffffu, index < count && word != UINT32_MAX);
    const uint32_t begin = index - lane;
    if (lane == 0u) {
        if (nonzero) {
            atomicMin(&summary.Low, begin + __ffs(nonzero) - 1u);
            atomicMax(&summary.High, begin + 32u - __clz(nonzero));
        }
        if (different)
            atomicMax(&summary.HighNotOnes, begin + 32u - __clz(different));
    }
    if (index + 1u == count) {
        for (uint32_t i = count; i < control[FinalizationDigitLengthControl]; ++i) {
            if (digits[i] != 0u) {
                atomicMin(&summary.Low, i);
                atomicMax(&summary.High, i + 1u);
            }
            if (digits[i] != UINT32_MAX)
                atomicMax(&summary.HighNotOnes, i + 1u);
        }
    }
}

template <class SharkFloatParams, AlignedUnpackMode Mode, bool MaterializeLimbs>
__device__ void
PrefixAlignedB16CarryTransformsDLB(
    HpSharkCarrySummaries *summaries,
    cooperative_groups::grid_group &grid,
    cooperative_groups::thread_block &block,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint32_t count,
    uint32_t capacity,
    const SharkNTT::Plan &plan,
    const SharkNTT::RootTables &roots,
    const uint64_t *SharkRestrict realSpectrum,
    uint32_t realCoefficientCount,
    uint64_t realProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict realLinearValue,
    uint32_t realLinearInputBitOffset,
    uint64_t realLinearBitOffset,
    int64_t *SharkRestrict realLimbs,
    uint32_t *SharkRestrict realDigits,
    uint32_t *SharkRestrict realControl,
    const uint64_t *SharkRestrict imagSpectrum,
    uint32_t imagCoefficientCount,
    uint64_t imagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict imagLinearValue,
    uint32_t imagLinearInputBitOffset,
    uint64_t imagLinearBitOffset,
    int64_t *SharkRestrict imagLimbs,
    uint32_t *SharkRestrict imagDigits,
    uint32_t *SharkRestrict imagControl,
    const uint64_t *SharkRestrict dzdcRealSpectrum,
    uint32_t dzdcRealCoefficientCount,
    uint64_t dzdcRealProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcRealLinearValue,
    uint32_t dzdcRealLinearInputBitOffset,
    uint64_t dzdcRealLinearBitOffset,
    int64_t *SharkRestrict dzdcRealLimbs,
    uint32_t *SharkRestrict dzdcRealDigits,
    uint32_t *SharkRestrict dzdcRealControl,
    const uint64_t *SharkRestrict dzdcImagSpectrum,
    uint32_t dzdcImagCoefficientCount,
    uint64_t dzdcImagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcImagLinearValue,
    uint32_t dzdcImagLinearInputBitOffset,
    uint64_t dzdcImagLinearBitOffset,
    int64_t *SharkRestrict dzdcImagLimbs,
    uint32_t *SharkRestrict dzdcImagDigits,
    uint32_t *SharkRestrict dzdcImagControl,
    HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
    uint64_t *SharkRestrict sharedStorage)
{
    if (count == 0u)
        return;

    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    constexpr uint32_t WarpSize = 32u;
    const uint32_t blockSize = block.dim_threads().x;
    const uint32_t numParts = (count + blockSize - 1u) / blockSize;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t lane = threadIndex & (WarpSize - 1u);
    const uint32_t warp = threadIndex >> 5u;
    const uint32_t numWarps = (blockSize + 31u) >> 5u;
    uint32_t *SharkRestrict packedCarryPrefixShared = reinterpret_cast<uint32_t *>(sharedStorage);
    uint32_t *SharkRestrict packedWarpAggregates =
        packedCarryPrefixShared + CarryPrefixWarpAggregatesOffset;
    uint32_t *SharkRestrict packedWarpPrefixes = packedCarryPrefixShared + CarryPrefixWarpPrefixesOffset;
    uint32_t *SharkRestrict packedLookbackTransforms =
        packedCarryPrefixShared + CarryPrefixLookbackTransformsOffset;
    uint32_t *SharkRestrict packedLookbackStates =
        packedCarryPrefixShared + CarryPrefixLookbackStatesOffset;

    MattsCudaAssert(plan.b == 16 || (plan.b == 20 && Mode == AlignedUnpackMode::StandardResidue));
    MattsCudaAssert(blockSize >= WarpSize && (blockSize & (WarpSize - 1u)) == 0u);
    MattsCudaAssert(numWarps <= CarryPrefixMaxWarps);
    MattsCudaAssert(capacity >= count);

    // Finalization consumes this control after the carry pass.  Initialize it before
    // the pass so the carry pass's completion barrier publishes both the digits and
    // the control state.
    if (IsLeader(block)) {
        realControl[FinalizationHighestNonZeroControl] = 0u;
        imagControl[FinalizationHighestNonZeroControl] = 0u;
        dzdcRealControl[FinalizationHighestNonZeroControl] = 0u;
        dzdcImagControl[FinalizationHighestNonZeroControl] = 0u;
    }

    const uint32_t lookbackWindowsPerBatch = numWarps * WarpSize;
    const uint32_t lookbackBatchCount =
        numWarps == 1u ? 1u : (numParts + lookbackWindowsPerBatch - 1u) / lookbackWindowsPerBatch;
    MattsCudaAssert(lookbackBatchCount != 0u);
    MattsCudaAssert(numParts <= (1u << 30u) / lookbackBatchCount);

    const uint32_t processorId = block.group_index().x;
    const uint32_t activeProcessors = gridDim.x;

    for (uint32_t part = processorId; part < numParts; part += activeProcessors) {
        const uint32_t base = part * blockSize;
        const uint32_t index = base + threadIndex;
        const bool hasValue = index < count;
        const uint32_t limbBegin = base + (threadIndex & ~(WarpSize - 1u));
        const uint32_t remainingLimbs = limbBegin < count ? count - limbBegin : 0u;
        const uint32_t tileLimbCount = remainingLimbs < WarpSize ? remainingLimbs : WarpSize;

        int64_t realLimb = 0;
        int64_t imagLimb = 0;
        int64_t dzdcRealLimb = 0;
        int64_t dzdcImagLimb = 0;
        if (tileLimbCount != 0u) {
            realLimb = ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                           block,
                                                                           debugCombo,
                                                                           realSpectrum,
                                                                           plan,
                                                                           roots,
                                                                           realCoefficientCount,
                                                                           realProductBitOffset,
                                                                           realLinearValue,
                                                                           realLinearInputBitOffset,
                                                                           realLinearBitOffset,
                                                                           limbBegin,
                                                                           tileLimbCount,
                                                                           lane);
            imagLimb = ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                           block,
                                                                           debugCombo,
                                                                           imagSpectrum,
                                                                           plan,
                                                                           roots,
                                                                           imagCoefficientCount,
                                                                           imagProductBitOffset,
                                                                           imagLinearValue,
                                                                           imagLinearInputBitOffset,
                                                                           imagLinearBitOffset,
                                                                           limbBegin,
                                                                           tileLimbCount,
                                                                           lane);
            dzdcRealLimb =
                ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    dzdcRealSpectrum,
                                                                    plan,
                                                                    roots,
                                                                    dzdcRealCoefficientCount,
                                                                    dzdcRealProductBitOffset,
                                                                    dzdcRealLinearValue,
                                                                    dzdcRealLinearInputBitOffset,
                                                                    dzdcRealLinearBitOffset,
                                                                    limbBegin,
                                                                    tileLimbCount,
                                                                    lane);
            dzdcImagLimb =
                ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    dzdcImagSpectrum,
                                                                    plan,
                                                                    roots,
                                                                    dzdcImagCoefficientCount,
                                                                    dzdcImagProductBitOffset,
                                                                    dzdcImagLinearValue,
                                                                    dzdcImagLinearInputBitOffset,
                                                                    dzdcImagLinearBitOffset,
                                                                    limbBegin,
                                                                    tileLimbCount,
                                                                    lane);
        }

        if constexpr (MaterializeLimbs) {
            if (hasValue) {
                realLimbs[index] = realLimb;
                imagLimbs[index] = imagLimb;
                dzdcRealLimbs[index] = dzdcRealLimb;
                dzdcImagLimbs[index] = dzdcImagLimb;
            }
        }

        uint32_t packedInclusive = Identity;
        if (hasValue) {
            packedInclusive = MakeSignedCarryPrefixByte(realLimb);
            packedInclusive |= MakeSignedCarryPrefixByte(imagLimb) << 8u;
            packedInclusive |= MakeSignedCarryPrefixByte(dzdcRealLimb) << 16u;
            packedInclusive |= MakeSignedCarryPrefixByte(dzdcImagLimb) << 24u;
        }

#pragma unroll
        for (uint32_t offset = 1u; offset < WarpSize; offset <<= 1u) {
            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, offset);
            if (lane >= offset)
                packedInclusive = ComposePackedCarryPrefixes(previous, packedInclusive);
        }

        const uint32_t warpEnd = (warp + 1u) * WarpSize;
        const uint32_t warpLastThread = (warpEnd < blockSize ? warpEnd : blockSize) - 1u;
        if (threadIndex == warpLastThread)
            packedWarpAggregates[warp] = packedInclusive;
        __syncthreads();

        uint32_t packedAggregate = Identity;
        if (threadIndex < WarpSize) {
            uint32_t packedWarpInclusive = lane < numWarps ? packedWarpAggregates[lane] : Identity;
#pragma unroll
            for (uint32_t offset = 1u; offset < WarpSize; offset <<= 1u) {
                const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, offset);
                if (lane >= offset && lane < numWarps)
                    packedWarpInclusive = ComposePackedCarryPrefixes(previous, packedWarpInclusive);
            }

            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, 1);
            if (lane < numWarps)
                packedWarpPrefixes[lane] = lane == 0u ? Identity : previous;
            packedAggregate =
                __shfl_sync(0xFFFF'FFFFu, packedWarpInclusive, static_cast<int>(numWarps - 1u));
        }

        // A zero threshold in every active byte makes this transform
        // independent of any earlier carry. Publish it before resolving our
        // own input. A descriptor reaches Prefix only once per generation.
        // Only matrix calls supply summaries. The small and checksum
        // paths retain the original prefix publication protocol.
        const bool shortcut = HpShark::NewtonExecution<SharkFloatParams>::Shortcut && summaries;
        constexpr uint32_t thresholdMask = 0xf0f0f0f0u;
        const bool independent = shortcut && (packedAggregate & thresholdMask) == 0u;
        bool ready = false;
        if (threadIndex == 0u) {
            if (independent)
                PublishCarryPrefixDescriptorPrefix(descriptors[part], packedAggregate);
            else
                PublishCarryPrefixDescriptorAggregate(descriptors[part], packedAggregate);
            if (shortcut) {
                if (part == 0u) {
                    packedLookbackTransforms[CarryPrefixControlSlot] = Identity;
                    ready = true;
                } else if (static_cast<CarryPrefixDescriptorState>(LoadCarryPrefixState(
                               &descriptors[part - 1u].State)) == CarryPrefixDescriptorState::Prefix) {
                    packedLookbackTransforms[CarryPrefixControlSlot] =
                        LoadCarryPrefixTransform(&descriptors[part - 1u].PrefixTransform);
                    ready = true;
                }
            }
        }

        // The vote broadcasts a uniform decision and orders the shared slot.
        // A miss goes straight to the original ordered lookback, without spin.
        if (!shortcut || !__syncthreads_or(ready)) {
            ResolveCarryPrefixBlockExclusive(descriptors,
                                             part,
                                             lane,
                                             warp,
                                             numWarps,
                                             lookbackBatchCount,
                                             packedLookbackTransforms,
                                             packedLookbackStates);
        }
        if (threadIndex == 0u && !independent) {
            const uint32_t resolvedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
            PublishCarryPrefixDescriptorPrefix(
                descriptors[part], ComposePackedCarryPrefixes(resolvedBlockExclusive, packedAggregate));
        }
        __syncthreads();

        const uint32_t packedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
        EmitPackedCarryPrefixDigitValues<SharkFloatParams>(packedInclusive,
                                                           packedBlockExclusive,
                                                           packedWarpPrefixes[warp],
                                                           lane,
                                                           hasValue,
                                                           index,
                                                           count,
                                                           capacity,
                                                           realLimb,
                                                           realDigits,
                                                           realControl,
                                                           imagLimb,
                                                           imagDigits,
                                                           imagControl,
                                                           dzdcRealLimb,
                                                           dzdcRealDigits,
                                                           dzdcRealControl,
                                                           dzdcImagLimb,
                                                           dzdcImagDigits,
                                                           dzdcImagControl);
        if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Fuse) {
            if (summaries) {
                SummarizeDigits(summaries->Real, realDigits, realControl, index, count, lane);
                SummarizeDigits(summaries->Imag, imagDigits, imagControl, index, count, lane);
                SummarizeDigits(
                    summaries->DzdcReal, dzdcRealDigits, dzdcRealControl, index, count, lane);
                SummarizeDigits(
                    summaries->DzdcImag, dzdcImagDigits, dzdcImagControl, index, count, lane);
            }
        }
    }
    grid.sync();
}

template <class SharkFloatParams, AlignedUnpackMode Mode, bool MaterializeLimbs>
__device__ void
PrefixAlignedB16CarryTransformsFourWay(
    HpSharkCarrySummaries *summaries,
    cooperative_groups::grid_group &grid,
    cooperative_groups::thread_block &block,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint32_t count,
    uint32_t capacity,
    const SharkNTT::Plan &plan,
    const SharkNTT::RootTables &roots,
    const uint64_t *SharkRestrict realSpectrum,
    uint32_t realCoefficientCount,
    uint64_t realProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict realLinearValue,
    uint32_t realLinearInputBitOffset,
    uint64_t realLinearBitOffset,
    int64_t *SharkRestrict realLimbs,
    uint32_t *SharkRestrict realDigits,
    uint32_t *SharkRestrict realControl,
    const uint64_t *SharkRestrict imagSpectrum,
    uint32_t imagCoefficientCount,
    uint64_t imagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict imagLinearValue,
    uint32_t imagLinearInputBitOffset,
    uint64_t imagLinearBitOffset,
    int64_t *SharkRestrict imagLimbs,
    uint32_t *SharkRestrict imagDigits,
    uint32_t *SharkRestrict imagControl,
    const uint64_t *SharkRestrict dzdcRealSpectrum,
    uint32_t dzdcRealCoefficientCount,
    uint64_t dzdcRealProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcRealLinearValue,
    uint32_t dzdcRealLinearInputBitOffset,
    uint64_t dzdcRealLinearBitOffset,
    int64_t *SharkRestrict dzdcRealLimbs,
    uint32_t *SharkRestrict dzdcRealDigits,
    uint32_t *SharkRestrict dzdcRealControl,
    const uint64_t *SharkRestrict dzdcImagSpectrum,
    uint32_t dzdcImagCoefficientCount,
    uint64_t dzdcImagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcImagLinearValue,
    uint32_t dzdcImagLinearInputBitOffset,
    uint64_t dzdcImagLinearBitOffset,
    int64_t *SharkRestrict dzdcImagLimbs,
    uint32_t *SharkRestrict dzdcImagDigits,
    uint32_t *SharkRestrict dzdcImagControl,
    HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict descriptors,
    uint64_t *SharkRestrict sharedStorage)
{
    PrefixAlignedB16CarryTransformsDLB<SharkFloatParams, Mode, MaterializeLimbs>(
        summaries,
        grid,
        block,
        debugCombo,
        count,
        capacity,
        plan,
        roots,
        realSpectrum,
        realCoefficientCount,
        realProductBitOffset,
        realLinearValue,
        realLinearInputBitOffset,
        realLinearBitOffset,
        realLimbs,
        realDigits,
        realControl,
        imagSpectrum,
        imagCoefficientCount,
        imagProductBitOffset,
        imagLinearValue,
        imagLinearInputBitOffset,
        imagLinearBitOffset,
        imagLimbs,
        imagDigits,
        imagControl,
        dzdcRealSpectrum,
        dzdcRealCoefficientCount,
        dzdcRealProductBitOffset,
        dzdcRealLinearValue,
        dzdcRealLinearInputBitOffset,
        dzdcRealLinearBitOffset,
        dzdcRealLimbs,
        dzdcRealDigits,
        dzdcRealControl,
        dzdcImagSpectrum,
        dzdcImagCoefficientCount,
        dzdcImagProductBitOffset,
        dzdcImagLinearValue,
        dzdcImagLinearInputBitOffset,
        dzdcImagLinearBitOffset,
        dzdcImagLimbs,
        dzdcImagDigits,
        dzdcImagControl,
        descriptors,
        sharedStorage);
}

template <class SharkFloatParams>
__device__ void
FinalizeSignedStream(cooperative_groups::grid_group &grid,
                     cooperative_groups::thread_block &block,
                     DebugState<SharkFloatParams> *SharkRestrict debugStates,
                     uint64_t *SharkRestrict carryPrefixShared,
                     HpSharkNewtonPackedCarryPrefixDescriptor *SharkRestrict carryPrefixDescriptors,
                     HpSharkNewtonWorkspace<SharkFloatParams> &workspace,
                     uint32_t limbCount,
                     int32_t realExponent,
                     int32_t imagExponent,
                     int32_t dzdcRealExponent,
                     int32_t dzdcImagExponent,
                     bool carryPrefixReady,
                     HpSharkNewtonResults<SharkFloatParams> *SharkRestrict combo)
{
    using Workspace = HpSharkNewtonWorkspace<SharkFloatParams>;
    using Descriptor = HpSharkNewtonPackedCarryPrefixDescriptor;
    constexpr uint32_t MaxCapacity = Workspace::MaxFusedLimbs;
    constexpr uint32_t MaxDescriptorWords =
        (Workspace::MaxCarryPrefixParts * sizeof(Descriptor) + sizeof(uint64_t) - 1u) / sizeof(uint64_t);
    constexpr uint32_t MaxControlWords =
        (Workspace::CarryPrefixControlCount * sizeof(uint32_t) + sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    static_assert((MaxCapacity * sizeof(uint64_t)) % alignof(Descriptor) == 0u);
    static_assert(MaxCapacity + MaxDescriptorWords + MaxControlWords <= Workspace::MaxFusedN);
    const uint32_t capacity = workspace.ActiveMaxFusedLimbs;
    const uint32_t descriptorWords =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(Descriptor) + sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    const uint32_t controlWords =
        (Workspace::CarryPrefixControlCount * sizeof(uint32_t) + sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    MattsCudaAssert(capacity <= MaxCapacity);
    MattsCudaAssert(capacity + descriptorWords + controlWords <= workspace.ActiveMaxFusedN);

    // Fused B16 carries remain in the dead Z arenas; avoid copying the full workspace capacity.
    uint64_t *SharkRestrict realOutputArena =
        carryPrefixReady ? workspace.ZReal + descriptorWords : workspace.RealOutput;
    int64_t *SharkRestrict realLimbs = workspace.RealLimbs;
    uint32_t *SharkRestrict realDigits = reinterpret_cast<uint32_t *>(realOutputArena);
    uint32_t *SharkRestrict realControl = reinterpret_cast<uint32_t *>(
        realOutputArena + capacity + (carryPrefixReady ? 0u : descriptorWords));
    HpSharkFloat<SharkFloatParams> *SharkRestrict realOutput = &combo->ZReal;

    uint64_t *SharkRestrict imagOutputArena =
        carryPrefixReady ? workspace.ZImag + descriptorWords : workspace.ImagOutput;
    int64_t *SharkRestrict imagLimbs = workspace.ImagLimbs;
    uint32_t *SharkRestrict imagDigits = reinterpret_cast<uint32_t *>(imagOutputArena);
    uint32_t *SharkRestrict imagControl = reinterpret_cast<uint32_t *>(
        imagOutputArena + capacity + (carryPrefixReady ? 0u : descriptorWords));
    HpSharkFloat<SharkFloatParams> *SharkRestrict imagOutput = &combo->ZImag;

    int64_t *SharkRestrict dzdcRealLimbs = nullptr;
    uint32_t *SharkRestrict dzdcRealDigits = nullptr;
    uint32_t *SharkRestrict dzdcRealControl = nullptr;
    HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcRealOutput = nullptr;
    int64_t *SharkRestrict dzdcImagLimbs = nullptr;
    uint32_t *SharkRestrict dzdcImagDigits = nullptr;
    uint32_t *SharkRestrict dzdcImagControl = nullptr;
    HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcImagOutput = nullptr;
    {
        dzdcRealLimbs = workspace.DzdcRealLimbs;
        uint64_t *SharkRestrict dzdcRealOutputArena =
            carryPrefixReady ? workspace.DzdcReal + descriptorWords : workspace.DzdcRealOutput;
        dzdcRealDigits = reinterpret_cast<uint32_t *>(dzdcRealOutputArena);
        dzdcRealControl = reinterpret_cast<uint32_t *>(dzdcRealOutputArena + capacity +
                                                       (carryPrefixReady ? 0u : descriptorWords));
        dzdcRealOutput = &combo->DzdcReal;
        dzdcImagLimbs = workspace.DzdcImagLimbs;
        uint64_t *SharkRestrict dzdcImagOutputArena =
            carryPrefixReady ? workspace.DzdcImag + descriptorWords : workspace.DzdcImagOutput;
        dzdcImagDigits = reinterpret_cast<uint32_t *>(dzdcImagOutputArena);
        dzdcImagControl = reinterpret_cast<uint32_t *>(dzdcImagOutputArena + capacity +
                                                       (carryPrefixReady ? 0u : descriptorWords));
        dzdcImagOutput = &combo->DzdcImag;
    }

    MattsCudaAssert(limbCount > 0u && limbCount <= capacity);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    const uint32_t threadIndex = block.thread_index().x;

    if (!carryPrefixReady) {
        if (IsLeader(block)) {
            realControl[FinalizationHighestNonZeroControl] = 0u;
            imagControl[FinalizationHighestNonZeroControl] = 0u;
            dzdcRealControl[FinalizationHighestNonZeroControl] = 0u;
            dzdcImagControl[FinalizationHighestNonZeroControl] = 0u;
        }
        PrefixCarryTransformsDLB<SharkFloatParams>(grid,
                                                   block,
                                                   limbCount,
                                                   capacity,
                                                   realLimbs,
                                                   realDigits,
                                                   realControl,
                                                   imagLimbs,
                                                   imagDigits,
                                                   imagControl,
                                                   dzdcRealLimbs,
                                                   dzdcRealDigits,
                                                   dzdcRealControl,
                                                   dzdcImagLimbs,
                                                   dzdcImagDigits,
                                                   dzdcImagControl,
                                                   carryPrefixDescriptors,
                                                   carryPrefixShared);
    }

    const uint32_t realDigitLength = realControl[FinalizationDigitLengthControl];
    const uint32_t imagDigitLength = imagControl[FinalizationDigitLengthControl];
    uint32_t maximumDigitLength = realDigitLength > imagDigitLength ? realDigitLength : imagDigitLength;
    {
        const uint32_t dzdcRealDigitLength = dzdcRealControl[FinalizationDigitLengthControl];
        const uint32_t dzdcImagDigitLength = dzdcImagControl[FinalizationDigitLengthControl];
        maximumDigitLength =
            maximumDigitLength > dzdcRealDigitLength ? maximumDigitLength : dzdcRealDigitLength;
        maximumDigitLength =
            maximumDigitLength > dzdcImagDigitLength ? maximumDigitLength : dzdcImagDigitLength;
    }

    if constexpr (HpShark::DebugChecksums) {
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::SignedCarry1,
                                 realDigits,
                                 realControl[FinalizationDigitLengthControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::SignedCarry2,
                                 imagDigits,
                                 imagControl[FinalizationDigitLengthControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::SignedCarryDzdc1,
                                 dzdcRealDigits,
                                 dzdcRealControl[FinalizationDigitLengthControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::SignedCarryDzdc2,
                                 dzdcImagDigits,
                                 dzdcImagControl[FinalizationDigitLengthControl]);
    }

    // In (~digits) + 1, the carry reaches the lowest nonzero digit and stops there.
    // Locating that digit avoids a second cross-block carry-prefix scan.
    FindLowestNonZero<SharkFloatParams>(grid,
                                        block,
                                        realDigits,
                                        realControl,
                                        imagDigits,
                                        imagControl,
                                        dzdcRealDigits,
                                        dzdcRealControl,
                                        dzdcImagDigits,
                                        dzdcImagControl,
                                        carryPrefixShared);

    uint32_t realLocalHighest = 0u;
    uint32_t imagLocalHighest = 0u;
    uint32_t dzdcRealLocalHighest = 0u;
    uint32_t dzdcImagLocalHighest = 0u;
    for (uint32_t index = GridThreadRank(block); index < maximumDigitLength; index += gridSize) {
        if (realControl[FinalizationNegativeControl] != 0u && index < realDigitLength) {
            const uint32_t lowestNonZero = realControl[FinalizationLowestNonZeroControl];
            if (index < lowestNonZero)
                realDigits[index] = 0u;
            else if (index == lowestNonZero)
                realDigits[index] = 0u - realDigits[index];
            else
                realDigits[index] = ~realDigits[index];
        }
        if (imagControl[FinalizationNegativeControl] != 0u && index < imagDigitLength) {
            const uint32_t lowestNonZero = imagControl[FinalizationLowestNonZeroControl];
            if (index < lowestNonZero)
                imagDigits[index] = 0u;
            else if (index == lowestNonZero)
                imagDigits[index] = 0u - imagDigits[index];
            else
                imagDigits[index] = ~imagDigits[index];
        }
        if (index < realDigitLength && realDigits[index] != 0u)
            realLocalHighest = index + 1u;
        if (index < imagDigitLength && imagDigits[index] != 0u)
            imagLocalHighest = index + 1u;
        {
            const uint32_t dzdcRealDigitLength = dzdcRealControl[FinalizationDigitLengthControl];
            if (dzdcRealControl[FinalizationNegativeControl] != 0u && index < dzdcRealDigitLength) {
                const uint32_t lowestNonZero = dzdcRealControl[FinalizationLowestNonZeroControl];
                if (index < lowestNonZero)
                    dzdcRealDigits[index] = 0u;
                else if (index == lowestNonZero)
                    dzdcRealDigits[index] = 0u - dzdcRealDigits[index];
                else
                    dzdcRealDigits[index] = ~dzdcRealDigits[index];
            }

            const uint32_t dzdcImagDigitLength = dzdcImagControl[FinalizationDigitLengthControl];
            if (dzdcImagControl[FinalizationNegativeControl] != 0u && index < dzdcImagDigitLength) {
                const uint32_t lowestNonZero = dzdcImagControl[FinalizationLowestNonZeroControl];
                if (index < lowestNonZero)
                    dzdcImagDigits[index] = 0u;
                else if (index == lowestNonZero)
                    dzdcImagDigits[index] = 0u - dzdcImagDigits[index];
                else
                    dzdcImagDigits[index] = ~dzdcImagDigits[index];
            }
            if (index < dzdcRealDigitLength && dzdcRealDigits[index] != 0u)
                dzdcRealLocalHighest = index + 1u;
            if (index < dzdcImagDigitLength && dzdcImagDigits[index] != 0u)
                dzdcImagLocalHighest = index + 1u;
        }
    }

    if (IsLeader(block)) {
        uint32_t currentRealDigitLength = realControl[FinalizationDigitLengthControl];
        if (realControl[FinalizationNegativeControl] != 0u &&
            realControl[FinalizationLowestNonZeroControl] == currentRealDigitLength) {
            MattsCudaAssert(currentRealDigitLength < capacity);
            if (currentRealDigitLength < capacity) {
                realDigits[currentRealDigitLength++] = 1u;
                realLocalHighest = currentRealDigitLength;
            }
        }
        realControl[FinalizationDigitLengthControl] = currentRealDigitLength;

        uint32_t currentImagDigitLength = imagControl[FinalizationDigitLengthControl];
        if (imagControl[FinalizationNegativeControl] != 0u &&
            imagControl[FinalizationLowestNonZeroControl] == currentImagDigitLength) {
            MattsCudaAssert(currentImagDigitLength < capacity);
            if (currentImagDigitLength < capacity) {
                imagDigits[currentImagDigitLength++] = 1u;
                imagLocalHighest = currentImagDigitLength;
            }
        }
        imagControl[FinalizationDigitLengthControl] = currentImagDigitLength;

        {
            uint32_t currentDzdcRealDigitLength = dzdcRealControl[FinalizationDigitLengthControl];
            if (dzdcRealControl[FinalizationNegativeControl] != 0u &&
                dzdcRealControl[FinalizationLowestNonZeroControl] == currentDzdcRealDigitLength) {
                MattsCudaAssert(currentDzdcRealDigitLength < capacity);
                if (currentDzdcRealDigitLength < capacity) {
                    dzdcRealDigits[currentDzdcRealDigitLength++] = 1u;
                    dzdcRealLocalHighest = currentDzdcRealDigitLength;
                }
            }
            dzdcRealControl[FinalizationDigitLengthControl] = currentDzdcRealDigitLength;

            uint32_t currentDzdcImagDigitLength = dzdcImagControl[FinalizationDigitLengthControl];
            if (dzdcImagControl[FinalizationNegativeControl] != 0u &&
                dzdcImagControl[FinalizationLowestNonZeroControl] == currentDzdcImagDigitLength) {
                MattsCudaAssert(currentDzdcImagDigitLength < capacity);
                if (currentDzdcImagDigitLength < capacity) {
                    dzdcImagDigits[currentDzdcImagDigitLength++] = 1u;
                    dzdcImagLocalHighest = currentDzdcImagDigitLength;
                }
            }
            dzdcImagControl[FinalizationDigitLengthControl] = currentDzdcImagDigitLength;
        }
    }

    uint32_t *SharkRestrict blockMaximum = reinterpret_cast<uint32_t *>(carryPrefixShared);
    if (threadIndex == 0u) {
        blockMaximum[0] = 0u;
        blockMaximum[1] = 0u;
        blockMaximum[2] = 0u;
        blockMaximum[3] = 0u;
    }
    __syncthreads();
    if (realLocalHighest != 0u)
        atomicMax(&blockMaximum[0], realLocalHighest);
    if (imagLocalHighest != 0u)
        atomicMax(&blockMaximum[1], imagLocalHighest);
    if (dzdcRealLocalHighest != 0u)
        atomicMax(&blockMaximum[2], dzdcRealLocalHighest);
    if (dzdcImagLocalHighest != 0u)
        atomicMax(&blockMaximum[3], dzdcImagLocalHighest);
    __syncthreads();
    if (threadIndex == 0u) {
        atomicMax(&realControl[FinalizationHighestNonZeroControl], blockMaximum[0]);
        atomicMax(&imagControl[FinalizationHighestNonZeroControl], blockMaximum[1]);
        atomicMax(&dzdcRealControl[FinalizationHighestNonZeroControl], blockMaximum[2]);
        atomicMax(&dzdcImagControl[FinalizationHighestNonZeroControl], blockMaximum[3]);
    }
    grid.sync();

    if constexpr (HpShark::DebugChecksums) {
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::FinalAdd1,
                                 realDigits,
                                 realControl[FinalizationHighestNonZeroControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::FinalAdd2,
                                 imagDigits,
                                 imagControl[FinalizationHighestNonZeroControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::FinalAddDzdc1,
                                 dzdcRealDigits,
                                 dzdcRealControl[FinalizationHighestNonZeroControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::FinalAddDzdc2,
                                 dzdcImagDigits,
                                 dzdcImagControl[FinalizationHighestNonZeroControl]);
    }

    constexpr uint32_t ActualDigits = SharkFloatParams::GlobalNumUint32;
    constexpr int DesiredBit = (static_cast<int>(ActualDigits) - 1) * 32 + 31;
    if (IsLeader(block)) {
        const uint32_t realHighestNonZeroPlusOne = realControl[FinalizationHighestNonZeroControl];
        if (realHighestNonZeroPlusOne == 0u) {
            realOutput->Exponent = -100'000'000;
            realOutput->SetNegative(false);
        } else {
            const uint32_t highestNonZero = realHighestNonZeroPlusOne - 1u;
            const int currentBit =
                static_cast<int>(highestNonZero) * 32 + 31 - __clz(realDigits[highestNonZero]);
            realOutput->Exponent = realExponent + currentBit - DesiredBit;
            realOutput->SetNegative(realControl[FinalizationNegativeControl] != 0u);
        }

        const uint32_t imagHighestNonZeroPlusOne = imagControl[FinalizationHighestNonZeroControl];
        if (imagHighestNonZeroPlusOne == 0u) {
            imagOutput->Exponent = -100'000'000;
            imagOutput->SetNegative(false);
        } else {
            const uint32_t highestNonZero = imagHighestNonZeroPlusOne - 1u;
            const int currentBit =
                static_cast<int>(highestNonZero) * 32 + 31 - __clz(imagDigits[highestNonZero]);
            imagOutput->Exponent = imagExponent + currentBit - DesiredBit;
            imagOutput->SetNegative(imagControl[FinalizationNegativeControl] != 0u);
        }

        {
            const uint32_t dzdcRealHighestNonZeroPlusOne =
                dzdcRealControl[FinalizationHighestNonZeroControl];
            if (dzdcRealHighestNonZeroPlusOne == 0u) {
                dzdcRealOutput->Exponent = -100'000'000;
                dzdcRealOutput->SetNegative(false);
            } else {
                const uint32_t highestNonZero = dzdcRealHighestNonZeroPlusOne - 1u;
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(dzdcRealDigits[highestNonZero]);
                dzdcRealOutput->Exponent = dzdcRealExponent + currentBit - DesiredBit;
                dzdcRealOutput->SetNegative(dzdcRealControl[FinalizationNegativeControl] != 0u);
            }

            const uint32_t dzdcImagHighestNonZeroPlusOne =
                dzdcImagControl[FinalizationHighestNonZeroControl];
            if (dzdcImagHighestNonZeroPlusOne == 0u) {
                dzdcImagOutput->Exponent = -100'000'000;
                dzdcImagOutput->SetNegative(false);
            } else {
                const uint32_t highestNonZero = dzdcImagHighestNonZeroPlusOne - 1u;
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(dzdcImagDigits[highestNonZero]);
                dzdcImagOutput->Exponent = dzdcImagExponent + currentBit - DesiredBit;
                dzdcImagOutput->SetNegative(dzdcImagControl[FinalizationNegativeControl] != 0u);
            }
        }
    }

    for (uint32_t digit = GridThreadRank(block); digit < ActualDigits; digit += gridSize) {
        const int digitIndex = static_cast<int>(digit);
        {
            const uint32_t highestNonZeroPlusOne = realControl[FinalizationHighestNonZeroControl];
            if (highestNonZeroPlusOne == 0u) {
                realOutput->Digits[digitIndex] = 0u;
            } else {
                const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(realDigits[highestNonZero]);
                const int shift = currentBit - DesiredBit;
                realOutput->Digits[digitIndex] =
                    shift > 0 ? FunnelShiftRight(realDigits, digitIndex, magnitudeLength, shift)
                              : FunnelShiftLeft(realDigits, digitIndex, magnitudeLength, -shift);
            }
        }

        {
            const uint32_t highestNonZeroPlusOne = imagControl[FinalizationHighestNonZeroControl];
            if (highestNonZeroPlusOne == 0u) {
                imagOutput->Digits[digitIndex] = 0u;
            } else {
                const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(imagDigits[highestNonZero]);
                const int shift = currentBit - DesiredBit;
                imagOutput->Digits[digitIndex] =
                    shift > 0 ? FunnelShiftRight(imagDigits, digitIndex, magnitudeLength, shift)
                              : FunnelShiftLeft(imagDigits, digitIndex, magnitudeLength, -shift);
            }
        }

        {
            {
                const uint32_t highestNonZeroPlusOne =
                    dzdcRealControl[FinalizationHighestNonZeroControl];
                if (highestNonZeroPlusOne == 0u) {
                    dzdcRealOutput->Digits[digitIndex] = 0u;
                } else {
                    const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                    const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                    const int currentBit = static_cast<int>(highestNonZero) * 32 + 31 -
                                           __clz(dzdcRealDigits[highestNonZero]);
                    const int shift = currentBit - DesiredBit;
                    dzdcRealOutput->Digits[digitIndex] =
                        shift > 0 ? FunnelShiftRight(dzdcRealDigits, digitIndex, magnitudeLength, shift)
                                  : FunnelShiftLeft(dzdcRealDigits, digitIndex, magnitudeLength, -shift);
                }
            }

            {
                const uint32_t highestNonZeroPlusOne =
                    dzdcImagControl[FinalizationHighestNonZeroControl];
                if (highestNonZeroPlusOne == 0u) {
                    dzdcImagOutput->Digits[digitIndex] = 0u;
                } else {
                    const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                    const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                    const int currentBit = static_cast<int>(highestNonZero) * 32 + 31 -
                                           __clz(dzdcImagDigits[highestNonZero]);
                    const int shift = currentBit - DesiredBit;
                    dzdcImagOutput->Digits[digitIndex] =
                        shift > 0 ? FunnelShiftRight(dzdcImagDigits, digitIndex, magnitudeLength, shift)
                                  : FunnelShiftLeft(dzdcImagDigits, digitIndex, magnitudeLength, -shift);
                }
            }
        }
    }

    if constexpr (HpShark::Debug) {
        grid.sync();
        if (IsLeader(block)) {
            if (realControl[FinalizationHighestNonZeroControl] != 0u) {
                MattsCudaAssert((realOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
            }
            if (imagControl[FinalizationHighestNonZeroControl] != 0u) {
                MattsCudaAssert((imagOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
            }
            if (dzdcRealControl[FinalizationHighestNonZeroControl] != 0u) {
                MattsCudaAssert((dzdcRealOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
            }
            if (dzdcImagControl[FinalizationHighestNonZeroControl] != 0u) {
                MattsCudaAssert((dzdcImagOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
            }
        }
    }
}

} // namespace OrbitArithmetic::NewtonDetail
