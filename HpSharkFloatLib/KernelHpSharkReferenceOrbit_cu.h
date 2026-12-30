#include "KernelHpSharkReferenceOrbit.h"
#include "ReferenceTransform_cu.h"

// Iteration planning and execution for the rendered orbit, including its periodicity probe.
namespace HpShark::NTT::ReferenceDetail {

// Carry.fused_high determines the length without rewriting the signed
// stream. A negative stream with an all-zero payload has a virtual high 1.
struct MagnitudeView {
    const uint32_t *Digits;
    uint32_t Length;
    uint32_t Pivot;
    uint32_t Height;
    bool Negative;

    __device__ uint32_t
    Load(int index) const
    {
        const uint32_t i = static_cast<uint32_t>(index);
        if (i >= Height)
            return 0u;
        if (i == Length)
            return 1u;
        const uint32_t x = Digits[i];
        if (!Negative)
            return x;
        return i < Pivot ? 0u : (i == Pivot ? 0u - x : ~x);
    }

    // Arithmetic shift gives floor(shift / 32) even when normalizing left.
    // Out-of-range indices read zero on either end of the magnitude.
    __device__ uint32_t
    Normalized(int digit, int shift) const
    {
        const int index = digit + (shift >> 5);
        const uint32_t bits = static_cast<uint32_t>(shift) & 31u;
        const uint32_t low = Load(index);
        return bits == 0u ? low : (low >> bits) | (Load(index + 1) << (32u - bits));
    }
};

template <class SharkFloatParams>
static __device__ void
NormalizeSummary(cooperative_groups::grid_group &grid,
                 cooperative_groups::thread_block &block,
                 const uint32_t *digits,
                 const uint32_t *control,
                 const HpSharkDigitSummary &summary,
                 int32_t exponent,
                 HpSharkFloat<SharkFloatParams> &output)
{
    constexpr int digitCount = SharkFloatParams::GlobalNumUint32;
    constexpr int desiredBit = 32 * digitCount - 1;
    const uint32_t length = control[FinalizationDigitLengthControl];
    const uint32_t pivot = min(length, summary.Low);
    const bool negative = control[FinalizationNegativeControl] != 0u;
    const uint32_t height = negative ? max(pivot + 1u, summary.HighNotOnes) : summary.High;
    const MagnitudeView view{digits, length, pivot, height, negative};
    const int shift =
        height == 0u ? 0
                     : static_cast<int>(height * 32u) - 1 - __clz(view.Load(height - 1u)) - desiredBit;
    if (IsLeader(block)) {
        constexpr int32_t zeroExponent = -100'000'000;
        output.Exponent = height ? exponent + shift : zeroExponent;
        output.SetNegative(negative);
    }
    // IsZero and ToNormalizedHDRFloat read exactly these leading words.
    // A single writer owns both so it can safely plan the next iteration
    // while peers are still writing the suffix.
    static_assert(digitCount >= 2);
    if (IsLeader(block)) {
        output.Digits[digitCount - 1] = view.Normalized(digitCount - 1, shift);
        output.Digits[digitCount - 2] = view.Normalized(digitCount - 2, shift);
    }
    for (uint32_t i = GridThreadRank(block); i < digitCount - 2; i += grid.size())
        output.Digits[i] = view.Normalized(i, shift);
}

template <class SharkFloatParams>
static __device__ __noinline__ void
FinalizeMatrixSummaries(const HpSharkIterationSlot<SharkFloatParams> &slot,
                        cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        HpSharkReferenceResults<SharkFloatParams> *combo)
{
    const auto &workspace = *combo->Workspace;
    const auto &plan = slot.Plan;
    const auto &carry = slot.Carry;
    const uint32_t offset =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
         sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    // Matrix spectra are dead after the inverse pass. Their arenas now
    // hold the signed digits followed by the terminal carry controls.
    const auto normalize = [&](const uint64_t *arena,
                               const HpSharkDigitSummary &summary,
                               int32_t exponent,
                               HpSharkFloat<SharkFloatParams> &output) {
        NormalizeSummary(
            grid,
            block,
            reinterpret_cast<const uint32_t *>(arena + offset),
            reinterpret_cast<const uint32_t *>(arena + offset + workspace.ActiveMaxFusedLimbs),
            summary,
            exponent,
            output);
    };
    normalize(workspace.ZReal, carry.Real, plan.RealExponent, combo->ZReal);
    normalize(workspace.ZImag, carry.Imag, plan.ImagExponent, combo->ZImag);
}

template <class SharkFloatParams>
static __device__ __noinline__ void
ExecuteReferenceMatrixIteration(HpSharkIterationSlot<SharkFloatParams> &slot,
                                cooperative_groups::grid_group &grid,
                                cooperative_groups::thread_block &block,
                                uint64_t *SharkRestrict sharedData,
                                uint32_t sharedMemoryBytes,
                                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                DebugState<SharkFloatParams> *SharkRestrict debugStates,
                                uint64_t *SharkRestrict carryPrefixShared,
                                HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo,
                                const HpShark::NTT::Plan &plan,
                                HpShark::NTT::RootTables &roots)
{
    auto &workspace = *combo->Workspace;
    HpSharkCarrySummaries *summaries = nullptr;
    if constexpr (SharkFloatParams::EnablePeriodicity)
        summaries = &slot.Carry;
    const auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;

    {
        MatrixReferenceNtt<SharkFloatParams>(
            grid,
            block,
            sharedData,
            sharedMemoryBytes,
            debugCombo,
            carryPrefixShared,
            plan,
            roots,
            zReal,
            zImag,
            iterationPlan,
            workspace,
            reinterpret_cast<uint64_t *>(workspace.CarryPrefixDescriptors));
        const auto &cReal = combo->CReal;
        const auto &cImag = combo->CImag;
        const uint32_t flags = iterationPlan.Flags;
        const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
        const uint32_t carryPrefixDescriptorWords =
            (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
             sizeof(uint64_t) - 1u) /
            sizeof(uint64_t);
        uint32_t *SharkRestrict tempRealDigits =
            reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempRealControl = reinterpret_cast<uint32_t *>(
            workspace.ZReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        uint32_t *SharkRestrict tempImagDigits =
            reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempImagControl = reinterpret_cast<uint32_t *>(
            workspace.ZImag + carryPrefixDescriptorWords + carryPrefixCapacity);
        PrefixAlignedB16CarryTransformsTwoWay<SharkFloatParams,
                                              AlignedUnpackMode::StandardResidue,
                                              false>(
            summaries,
            grid,
            block,
            debugCombo,
            iterationPlan.LimbCount,
            carryPrefixCapacity,
            plan,
            roots,
            workspace.RealOutput,
            iterationPlan.RealCoefficientCount,
            iterationPlan.RealProductBitOffset,
            (flags & HpSharkReferencePlanRealLinear) != 0u ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.RealLinearBitOffset,
            nullptr,
            tempRealDigits,
            tempRealControl,
            workspace.ImagOutput,
            iterationPlan.ImagCoefficientCount,
            iterationPlan.ImagProductBitOffset,
            (flags & HpSharkReferencePlanImagLinear) != 0u ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.ImagLinearBitOffset,
            nullptr,
            tempImagDigits,
            tempImagControl,
            workspace.CarryPrefixDescriptors,
            carryPrefixShared);
    }

    if constexpr (SharkFloatParams::EnablePeriodicity) {
        FinalizeMatrixSummaries(slot, grid, block, combo);
        return;
    }
    FinalizeSignedStream<SharkFloatParams>(grid,
                                           block,
                                           debugStates,
                                           carryPrefixShared,
                                           workspace.CarryPrefixDescriptors,
                                           workspace,
                                           iterationPlan.LimbCount,
                                           iterationPlan.RealExponent,
                                           iterationPlan.ImagExponent,
                                           true,
                                           combo);
    StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::Result_Add1,
                                                    combo->ZReal,
                                                    DebugStatePurpose::Result_Add2,
                                                    combo->ZImag);
}

template <class SharkFloatParams>
__device__ void
BuildReferenceIterationPlan(const HpShark::NTT::Plan &basePlan,
                            HpSharkIterationSlot<SharkFloatParams> &slot,
                            HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo,
                            uint32_t blockSize)
{
    auto &workspace = *combo->Workspace;
    auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t ignoredPrecisionBits = workspace.IgnoredPrecisionBits;
    const uint32_t bitsPerCoefficient = static_cast<uint32_t>(basePlan.b);

    iterationPlan = {};
    // The plan barrier separates these writes from both the preceding
    // normalization and every atomic reduction of the new generation.
    if constexpr (SharkFloatParams::EnablePeriodicity) {
        slot.Carry.Real = {};
        slot.Carry.Imag = {};
    }

    int32_t stateCommonExponent = 0;
    const bool stateBothZero = ResolveAlignedValueExponent(&stateCommonExponent, zReal, zImag);
    const bool stateRealZero = IsZero(zReal);
    const bool stateImagZero = IsZero(zImag);
    const int64_t stateProductExponent64 = static_cast<int64_t>(stateCommonExponent) * 2ll +
                                           2ll * static_cast<int64_t>(ignoredPrecisionBits);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(stateProductExponent64 >= INT32_MIN &&
                                                 stateProductExponent64 <= INT32_MAX);
    const int32_t stateProductExponent = static_cast<int32_t>(stateProductExponent64);
    const FusedTerm realProductTerm = MakeAlignedProductTerm(stateBothZero, stateProductExponent);
    const FusedTerm imagProductTerm =
        MakeAlignedProductTerm(stateRealZero || stateImagZero, stateProductExponent);
    const FusedTerm realConstantTerm = MakeLinearTerm(cReal, ignoredPrecisionBits);
    const FusedTerm imagConstantTerm = MakeLinearTerm(cImag, ignoredPrecisionBits);
    int32_t realExponent = 0;
    int32_t imagExponent = 0;
    ResolveCommonExponent(&realExponent, realProductTerm, realConstantTerm);
    ResolveCommonExponent(&imagExponent, imagProductTerm, imagConstantTerm);

    const uint64_t stateRealShiftBits =
        stateRealZero ? 0ull : static_cast<uint64_t>(zReal.Exponent - stateCommonExponent);
    const uint64_t stateImagShiftBits =
        stateImagZero ? 0ull : static_cast<uint64_t>(zImag.Exponent - stateCommonExponent);
    const uint64_t stateRealCoefficientShift = stateRealShiftBits / bitsPerCoefficient;
    const uint64_t stateImagCoefficientShift = stateImagShiftBits / bitsPerCoefficient;
    const uint64_t stateRealResidualBitShift = stateRealShiftBits % bitsPerCoefficient;
    const uint64_t stateImagResidualBitShift = stateImagShiftBits % bitsPerCoefficient;
    const uint64_t stateRealInputCoefficients =
        static_cast<uint64_t>(basePlan.L) + (stateRealResidualBitShift != 0ull ? 1ull : 0ull);
    const uint64_t stateImagInputCoefficients =
        static_cast<uint64_t>(basePlan.L) + (stateImagResidualBitShift != 0ull ? 1ull : 0ull);
    const uint64_t stateRealLastCoefficient =
        stateRealCoefficientShift + stateRealInputCoefficients - 1ull;
    const uint64_t stateImagLastCoefficient =
        stateImagCoefficientShift + stateImagInputCoefficients - 1ull;
    const uint64_t stateMaxLastCoefficient = stateRealLastCoefficient > stateImagLastCoefficient
                                                 ? stateRealLastCoefficient
                                                 : stateImagLastCoefficient;
    const uint64_t realRequiredCoefficients =
        stateBothZero ? 0ull : 2ull * stateMaxLastCoefficient + 1ull;
    const uint64_t imagRequiredCoefficients =
        (stateRealZero || stateImagZero) ? 0ull
                                         : stateRealLastCoefficient + stateImagLastCoefficient + 1ull;
    uint64_t requiredCoefficients = realRequiredCoefficients > imagRequiredCoefficients
                                        ? realRequiredCoefficients
                                        : imagRequiredCoefficients;

    uint32_t flags = 0u;
    if (!realProductTerm.IsZero)
        flags |= HpSharkReferencePlanRealProduct;
    if (!imagProductTerm.IsZero)
        flags |= HpSharkReferencePlanImagProduct;

    if (!realConstantTerm.IsZero)
        flags |= HpSharkReferencePlanRealLinear;
    if (!imagConstantTerm.IsZero)
        flags |= HpSharkReferencePlanImagLinear;
    iterationPlan.Flags = flags;
    iterationPlan.RealExponent = realExponent;
    iterationPlan.ImagExponent = imagExponent;

    iterationPlan.RealProductBitOffset =
        realProductTerm.IsZero ? 0ull : static_cast<uint64_t>(realProductTerm.Exponent - realExponent);
    iterationPlan.ImagProductBitOffset =
        imagProductTerm.IsZero ? 0ull : static_cast<uint64_t>(imagProductTerm.Exponent - imagExponent);

    iterationPlan.RealLinearBitOffset =
        realConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(realConstantTerm.Exponent - realExponent);
    iterationPlan.ImagLinearBitOffset =
        imagConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(imagConstantTerm.Exponent - imagExponent);

    const bool hasLinearTerm = !realConstantTerm.IsZero || !imagConstantTerm.IsZero;
    if (requiredCoefficients == 0ull) {
        iterationPlan.Kind =
            static_cast<uint32_t>(hasLinearTerm ? HpSharkReferenceIterationKind::LinearOnly
                                                : HpSharkReferenceIterationKind::Zero);
        iterationPlan.LimbCount = hasLinearTerm ? SharkFloatParams::GlobalNumUint32 + 2u : 0u;
        return;
    }

    const uint64_t requiredN = CeilPowerOfTwo(requiredCoefficients);
    if (requiredN > workspace.ActiveMaxFusedN) {
        combo->PeriodicityStatus = PeriodicityResult::Unknown;
        return;
    }

    using Workspace = HpSharkReferenceWorkspace<SharkFloatParams>;
    const uint32_t activeN = requiredN < workspace.ActiveMinFusedN ? workspace.ActiveMinFusedN
                                                                   : static_cast<uint32_t>(requiredN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(activeN >= workspace.ActiveMinFusedN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(requiredCoefficients <= activeN);
    const uint32_t planSlot = CountTrailingZeros(activeN) - Workspace::MinFusedStages;
    if (planSlot >= Workspace::PlanCacheEntryCount ||
        (workspace.ValidPlanMask & (1u << planSlot)) == 0u) {
        combo->PeriodicityStatus = PeriodicityResult::Unknown;
        return;
    }
    const HpShark::NTT::Plan &plan = workspace.Plans[planSlot];
    HpShark::RefOrbitArithmetic::MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);

    const uint64_t linearBits =
        static_cast<uint64_t>(SharkFloatParams::GlobalNumUint32) * 32ull - ignoredPrecisionBits;
    uint64_t outputBits =
        iterationPlan.RealProductBitOffset + realRequiredCoefficients * bitsPerCoefficient;
    const uint64_t realLinearBits = iterationPlan.RealLinearBitOffset +
                                    ((flags & HpSharkReferencePlanRealLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > realLinearBits ? outputBits : realLinearBits;
    const uint64_t imagProductBits =
        iterationPlan.ImagProductBitOffset + imagRequiredCoefficients * bitsPerCoefficient;
    const uint64_t imagLinearBits = iterationPlan.ImagLinearBitOffset +
                                    ((flags & HpSharkReferencePlanImagLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > imagProductBits ? outputBits : imagProductBits;
    outputBits = outputBits > imagLinearBits ? outputBits : imagLinearBits;

    const uint64_t limbCount64 = (outputBits + 31ull) / 32ull + 2ull;
    if (limbCount64 > workspace.ActiveMaxFusedLimbs ||
        !CarryPrefixLookbackTokensFit(static_cast<uint32_t>(limbCount64), blockSize)) {
        combo->PeriodicityStatus = PeriodicityResult::Unknown;
        return;
    }

    iterationPlan.Kind = static_cast<uint32_t>(HpSharkReferenceIterationKind::Ntt);
    iterationPlan.PlanSlot = planSlot;
    iterationPlan.ActiveN = activeN;
    // RenderPacking.execute covers signed reconstruction. The stored plan
    // still supplies the correct stage roots and inverse scale. Only use
    // this path when it beats even the unshifted B16 support length.
    if constexpr (SharkFloatParams::EnablePeriodicity) {
        // The last index is one below the occupied count. At length
        // 32768 a 16384th signed digit fits the transform but fails the lift.
        if ((HpShark::NTT::ReferencePacking<SharkFloatParams>::AllFit ||
             stateMaxLastCoefficient < HpShark::NTT::ReferencePacking<SharkFloatParams>::MaxDigits) &&
            basePlan.b == HpShark::NTT::ReferencePacking<SharkFloatParams>::DigitBits &&
            activeN > HpShark::NTT::ReferencePacking<SharkFloatParams>::WideThreshold &&
            activeN <= HpShark::NTT::ReferencePacking<SharkFloatParams>::DigitLengthLimit &&
            activeN < 4u * workspace.ActualPrecisionLimbs - 1u) {
            slot.Wide = plan;
            slot.Wide.b = basePlan.b;
            slot.Wide.L = basePlan.L;
            slot.Wide.ok = true;
        }
    }
    iterationPlan.LimbCount = static_cast<uint32_t>(limbCount64);
    iterationPlan.ZRealCoefficientShift = static_cast<uint32_t>(stateRealCoefficientShift);
    iterationPlan.ZImagCoefficientShift = static_cast<uint32_t>(stateImagCoefficientShift);

    iterationPlan.ZRealResidualBitShift = static_cast<uint32_t>(stateRealResidualBitShift);
    iterationPlan.ZImagResidualBitShift = static_cast<uint32_t>(stateImagResidualBitShift);

    HpShark::RefOrbitArithmetic::MattsCudaAssert(realRequiredCoefficients <= activeN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(imagRequiredCoefficients <= activeN);
    iterationPlan.RealCoefficientCount =
        realProductTerm.IsZero ? 0u : static_cast<uint32_t>(realRequiredCoefficients);
    iterationPlan.ImagCoefficientCount =
        imagProductTerm.IsZero ? 0u : static_cast<uint32_t>(imagRequiredCoefficients);
}

// The leader finishes all eligibility checks before publishing a plan.
// A rejected packing trial consumes no iteration. Rebuild the exact B16
// plan before any block starts transforming the operands.
template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
PrepareReferenceIteration(HpSharkIterationSlot<SharkFloatParams> &slot,
                          HpSharkReferenceResults<SharkFloatParams> *combo,
                          uint32_t blockSize)
{
    const auto &workspace = *combo->Workspace;
    const auto &base = workspace.Plans[0];
    if constexpr (SharkFloatParams::EnablePeriodicity) {
        slot.Wide.ok = false;
        // Never trade a distributed B16 transform for a single center
        // row. A rejected plan keeps the original inputs and precision.
        // The smallest prepared length covers at least twice the storage
        // limbs. Its successor is already >= 4 * active limbs, so it cannot
        // pass the strict B16 comparison. Even perfect alignment needs
        // 2*digits-1 coefficients. Avoid building and rejecting a full plan
        // when these necessary conditions fail. The shifted trial below
        // remains authoritative, including status and carry capacity checks.
        constexpr uint32_t wideBits = HpShark::NTT::ReferencePacking<SharkFloatParams>::DigitBits;
        constexpr uint32_t wideBound =
            HpShark::NTT::ReferencePacking<SharkFloatParams>::DigitLengthLimit;
        const uint32_t digits =
            (32u * workspace.ActualPrecisionLimbs + wideBits - 1u) / wideBits +
            static_cast<uint32_t>(HpShark::NTT::ReferencePacking<SharkFloatParams>::Balanced);
        const uint32_t minimum = workspace.ActiveMinFusedN;
        if (!HpShark::DebugChecksums && base.b == 16 &&
            minimum > HpShark::NTT::ReferencePacking<SharkFloatParams>::WideThreshold &&
            minimum <= wideBound && minimum < 4u * workspace.ActualPrecisionLimbs - 1u &&
            2u * digits - 1u <= minimum) {
            auto trial = base;
            trial.b = wideBits;
            trial.L = static_cast<int>(digits);
            BuildReferenceIterationPlan<SharkFloatParams>(trial, slot, combo, blockSize);
            if (slot.Wide.ok)
                return;
            combo->PeriodicityStatus = PeriodicityResult::Continue;
        }
    }
    BuildReferenceIterationPlan<SharkFloatParams>(base, slot, combo, blockSize);
}

template <class SharkFloatParams>
__device__ void
ExecuteReferenceIteration(HpSharkIterationSlot<SharkFloatParams> &slot,
                          cooperative_groups::grid_group &grid,
                          cooperative_groups::thread_block &block,
                          uint64_t *SharkRestrict sharedData,
                          uint32_t sharedMemoryBytes,
                          DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                          DebugState<SharkFloatParams> *SharkRestrict debugStates,
                          uint64_t *SharkRestrict carryPrefixShared,
                          HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo)
{
    auto &workspace = *combo->Workspace;
    const auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t flags = iterationPlan.Flags;

    const auto hasFlag = [flags](uint32_t flag) { return (flags & flag) != 0u; };
    const auto kind = static_cast<HpSharkReferenceIterationKind>(iterationPlan.Kind);

    if (kind == HpSharkReferenceIterationKind::Zero) {
        SetZeroBatch(grid, block, &combo->ZReal, &combo->ZImag);
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag);
        return;
    }

    const uint32_t limbCount = iterationPlan.LimbCount;
    const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
    auto *SharkRestrict carryPrefixDescriptors = workspace.CarryPrefixDescriptors;

    if (kind == HpSharkReferenceIterationKind::LinearOnly) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        GatherLinearToSignedLimbsBatch(grid,
                                       block,
                                       hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                                       workspace.IgnoredPrecisionBits,
                                       workspace.RealLimbs,
                                       hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                                       workspace.IgnoredPrecisionBits,
                                       workspace.ImagLimbs,
                                       limbCount);
        FinalizeSignedStream<SharkFloatParams>(grid,
                                               block,
                                               debugStates,
                                               carryPrefixShared,
                                               carryPrefixDescriptors,
                                               workspace,
                                               limbCount,
                                               iterationPlan.RealExponent,
                                               iterationPlan.ImagExponent,
                                               false,
                                               combo);
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag);
        return;
    }

    HpShark::RefOrbitArithmetic::MattsCudaAssert(kind == HpSharkReferenceIterationKind::Ntt);
    const uint32_t activeN = iterationPlan.ActiveN;
    HpShark::RefOrbitArithmetic::MattsCudaAssert(
        iterationPlan.PlanSlot < HpSharkReferenceWorkspace<SharkFloatParams>::PlanCacheEntryCount);
    const auto &plan = [&]() -> const HpShark::NTT::Plan & {
        if constexpr (SharkFloatParams::EnablePeriodicity) {
            if (slot.Wide.ok)
                return slot.Wide;
        }
        return workspace.Plans[iterationPlan.PlanSlot];
    }();
    HpShark::NTT::RootTables &roots = workspace.PlanRoots[iterationPlan.PlanSlot];
    HpShark::RefOrbitArithmetic::MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(static_cast<uint32_t>(roots.N) == activeN);

    if constexpr (!HpShark::DebugChecksums) {
        if (activeN > 1024u &&
            (plan.b == 16 || (SharkFloatParams::EnablePeriodicity &&
                              plan.b == HpShark::NTT::ReferencePacking<SharkFloatParams>::DigitBits))) {
            ExecuteReferenceMatrixIteration<SharkFloatParams>(slot,
                                                              grid,
                                                              block,
                                                              sharedData,
                                                              sharedMemoryBytes,
                                                              debugCombo,
                                                              debugStates,
                                                              carryPrefixShared,
                                                              combo,
                                                              plan,
                                                              roots);
            return;
        }
    }

    const uint32_t carryPrefixDescriptorWords =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
         sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    uint32_t *SharkRestrict tempRealDigits =
        reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords);
    uint32_t *SharkRestrict tempRealControl =
        reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords + carryPrefixCapacity);
    uint32_t *SharkRestrict tempImagDigits =
        reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords);
    uint32_t *SharkRestrict tempImagControl =
        reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords + carryPrefixCapacity);

    const uint32_t stageCount = static_cast<uint32_t>(plan.stages);
    constexpr uint32_t tileStageCount = 10u;
    const uint32_t largeStageCount = stageCount > tileStageCount ? stageCount - tileStageCount : 0u;

    if constexpr (!HpShark::DebugChecksums) {
        if (largeStageCount == 0u) {
            PackAlignedInputsBatch(grid,
                                   block,
                                   debugCombo,
                                   plan,
                                   roots.InputScaleR,
                                   &zReal,
                                   workspace.ZReal,
                                   workspace.IgnoredPrecisionBits,
                                   iterationPlan.ZRealCoefficientShift,
                                   iterationPlan.ZRealResidualBitShift,
                                   zReal.GetNegative(),
                                   &zImag,
                                   workspace.ZImag,
                                   workspace.IgnoredPrecisionBits,
                                   iterationPlan.ZImagCoefficientShift,
                                   iterationPlan.ZImagResidualBitShift,
                                   zImag.GetNegative());
        } else if (largeStageCount >= 2u) {
            PackAlignedForwardDIFLargeStages<SharkFloatParams>(grid,
                                                               block,
                                                               debugCombo,
                                                               plan,
                                                               roots,
                                                               roots.InputScaleR,
                                                               &zReal,
                                                               workspace.ZReal,
                                                               workspace.IgnoredPrecisionBits,
                                                               iterationPlan.ZRealCoefficientShift,
                                                               iterationPlan.ZRealResidualBitShift,
                                                               zReal.GetNegative(),
                                                               &zImag,
                                                               workspace.ZImag,
                                                               workspace.IgnoredPrecisionBits,
                                                               iterationPlan.ZImagCoefficientShift,
                                                               iterationPlan.ZImagResidualBitShift,
                                                               zImag.GetNegative(),
                                                               nullptr,
                                                               nullptr,
                                                               0u,
                                                               0u,
                                                               0u,
                                                               false,
                                                               nullptr,
                                                               nullptr,
                                                               0u,
                                                               0u,
                                                               0u,
                                                               false);
        } else {
            PackAlignedForwardDIFRadix2<SharkFloatParams>(grid,
                                                          block,
                                                          debugCombo,
                                                          plan,
                                                          roots,
                                                          roots.InputScaleR,
                                                          &zReal,
                                                          workspace.ZReal,
                                                          workspace.IgnoredPrecisionBits,
                                                          iterationPlan.ZRealCoefficientShift,
                                                          iterationPlan.ZRealResidualBitShift,
                                                          zReal.GetNegative(),
                                                          &zImag,
                                                          workspace.ZImag,
                                                          workspace.IgnoredPrecisionBits,
                                                          iterationPlan.ZImagCoefficientShift,
                                                          iterationPlan.ZImagResidualBitShift,
                                                          zImag.GetNegative(),
                                                          nullptr,
                                                          nullptr,
                                                          0u,
                                                          0u,
                                                          0u,
                                                          false,
                                                          nullptr,
                                                          nullptr,
                                                          0u,
                                                          0u,
                                                          0u,
                                                          false);
        }
        ForwardDIFLargeStages<SharkFloatParams, Multiway::TwoWay>(sharedData,
                                                                  grid,
                                                                  block,
                                                                  debugCombo,
                                                                  workspace.ZReal,
                                                                  workspace.ZImag,
                                                                  nullptr,
                                                                  nullptr,
                                                                  roots,
                                                                  largeStageCount >= 2u ? stageCount - 2u
                                                                  : largeStageCount == 1u
                                                                      ? tileStageCount
                                                                      : stageCount);
        FusedAlignedPointwiseTransform<SharkFloatParams>(grid,
                                                         block,
                                                         sharedData,
                                                         debugCombo,
                                                         plan,
                                                         roots,
                                                         workspace.ZReal,
                                                         workspace.ZImag,
                                                         nullptr,
                                                         nullptr,
                                                         workspace.RealOutput,
                                                         workspace.ImagOutput,
                                                         nullptr,
                                                         nullptr,
                                                         hasFlag(HpSharkReferencePlanRealProduct),
                                                         hasFlag(HpSharkReferencePlanImagProduct));

        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        InverseDITLargeStages<SharkFloatParams, Multiway::TwoWay>(sharedData,
                                                                  grid,
                                                                  block,
                                                                  debugCombo,
                                                                  workspace.RealOutput,
                                                                  workspace.ImagOutput,
                                                                  nullptr,
                                                                  nullptr,
                                                                  roots);
        if (plan.b == 16) {
            PrefixAlignedB16CarryTransformsTwoWay<SharkFloatParams,
                                                  AlignedUnpackMode::StandardResidue,
                                                  false>(
                nullptr,
                grid,
                block,
                debugCombo,
                limbCount,
                carryPrefixCapacity,
                plan,
                roots,
                workspace.RealOutput,
                iterationPlan.RealCoefficientCount,
                iterationPlan.RealProductBitOffset,
                hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.RealLinearBitOffset,
                nullptr,
                tempRealDigits,
                tempRealControl,
                workspace.ImagOutput,
                iterationPlan.ImagCoefficientCount,
                iterationPlan.ImagProductBitOffset,
                hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.ImagLinearBitOffset,
                nullptr,
                tempImagDigits,
                tempImagControl,
                carryPrefixDescriptors,
                carryPrefixShared);
        } else {
            UnpackAlignedResiduesToSignedLimbsBatch<SharkFloatParams,
                                                    AlignedUnpackMode::StandardResidue>(
                grid,
                block,
                debugCombo,
                plan,
                roots,
                workspace.RealOutput,
                iterationPlan.RealCoefficientCount,
                iterationPlan.RealProductBitOffset,
                hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.RealLinearBitOffset,
                workspace.RealLimbs,
                workspace.ImagOutput,
                iterationPlan.ImagCoefficientCount,
                iterationPlan.ImagProductBitOffset,
                hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.ImagLinearBitOffset,
                workspace.ImagLimbs,
                limbCount);
        }
        if (plan.b != 16)
            grid.sync();
    } else {
        PackAlignedForwardBatch(grid,
                                block,
                                sharedData,
                                debugCombo,
                                debugStates,
                                plan,
                                roots,
                                &zReal,
                                workspace.ZReal,
                                workspace.IgnoredPrecisionBits,
                                iterationPlan.ZRealCoefficientShift,
                                iterationPlan.ZRealResidualBitShift,
                                zReal.GetNegative(),
                                DebugStatePurpose::Z0XX,
                                DebugStatePurpose::Z2XX,
                                &zImag,
                                workspace.ZImag,
                                workspace.IgnoredPrecisionBits,
                                iterationPlan.ZImagCoefficientShift,
                                iterationPlan.ZImagResidualBitShift,
                                zImag.GetNegative(),
                                DebugStatePurpose::Z0YY,
                                DebugStatePurpose::Z2YY);

        AccumulateAlignedOutputSpectra(grid,
                                       block,
                                       debugCombo,
                                       debugStates,
                                       plan,
                                       workspace,
                                       hasFlag(HpSharkReferencePlanRealProduct),
                                       hasFlag(HpSharkReferencePlanImagProduct));
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);

        {
            if (plan.b == 16) {
                NTTRadix2Batch<SharkFloatParams, true>(sharedData,
                                                       grid,
                                                       block,
                                                       debugCombo,
                                                       workspace.RealOutput,
                                                       workspace.ImagOutput,
                                                       static_cast<uint32_t>(plan.N),
                                                       plan.stages,
                                                       roots);
                grid.sync();
                PrefixAlignedB16CarryTransformsTwoWay<SharkFloatParams,
                                                      AlignedUnpackMode::NormalizedMontgomery,
                                                      true>(
                    nullptr,
                    grid,
                    block,
                    debugCombo,
                    limbCount,
                    carryPrefixCapacity,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    tempImagDigits,
                    tempImagControl,
                    carryPrefixDescriptors,
                    carryPrefixShared);
                StoreReferenceDebugStateBatch<SharkFloatParams>(
                    debugStates,
                    grid,
                    block,
                    DebugStatePurpose::UnpackXX,
                    reinterpret_cast<const uint64_t *>(workspace.RealLimbs),
                    DebugStatePurpose::UnpackYY,
                    reinterpret_cast<const uint64_t *>(workspace.ImagLimbs),
                    limbCount);
            } else {
                InverseAlignedSpectraToSignedLimbsBatch(
                    grid,
                    block,
                    sharedData,
                    debugCombo,
                    debugStates,
                    plan,
                    roots,
                    limbCount,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    DebugStatePurpose::UnpackXX,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    DebugStatePurpose::UnpackYY);
            }
        }
    }

    FinalizeSignedStream<SharkFloatParams>(grid,
                                           block,
                                           debugStates,
                                           carryPrefixShared,
                                           carryPrefixDescriptors,
                                           workspace,
                                           limbCount,
                                           iterationPlan.RealExponent,
                                           iterationPlan.ImagExponent,
                                           plan.b == 16,
                                           combo);
    StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::Result_Add1,
                                                    combo->ZReal,
                                                    DebugStatePurpose::Result_Add2,
                                                    combo->ZImag);
}

// Keep the publication logic out of the transform's register allocation.
// Only the owning warp enters this function. A continuing NTT consumes Z
// and crosses a barrier before replacing it. The zero/linear shortcuts
// have Z == 0 and can overwrite immediately. A stopping probe has no
// successor or valid plan but still owns its last sample.
template <class P>
static __device__ __noinline__ void
RepairTransformPublication(HpSharkReferenceResults<P> *combo, const HpSharkIterationSlot<P> &current)
{
    // Use the count already published by the probe barrier. Passing the
    // kernel's 64-bit loop index here forces an additional local-memory
    // reload in the transform. Only successful stopping probes have
    // counted their own sample. An invalid plan publishes no new sample.
    const auto status = current.Status;
    if (status == PeriodicityResult::Continue) {
        if (current.Plan.Kind != static_cast<uint32_t>(HpSharkReferenceIterationKind::Ntt))
            return;
    } else if (status != PeriodicityResult::Escaped && status != PeriodicityResult::PeriodFound) {
        return;
    }
    // The next NTT cannot increment this count until the owner reaches
    // its first grid barrier. Stopping probes have no subsequent writer.
    const uint64_t index = combo->OutputIterCount - uint64_t(status != PeriodicityResult::Continue);
    HpShark::RefOrbitArithmetic::RepairPublication(combo, index);
}

} // namespace HpShark::NTT::ReferenceDetail

namespace HpShark::NTT {

template <class SharkFloatParams>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkReferenceSetupKernel(HpSharkReferenceWorkspace<SharkFloatParams> *SharkRestrict workspace,
                                uint64_t *SharkRestrict tempData)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo = nullptr;
    DebugState<SharkFloatParams> *SharkRestrict debugStates = nullptr;
    if constexpr (HpShark::DebugGlobalState) {
        debugCombo = reinterpret_cast<DebugGlobalCount<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalGlobalSyncSpace]);
        if (IsLeader(block))
            debugCombo->DebugMultiplyErase();
    }
    if constexpr (HpShark::DebugChecksums) {
        debugStates = reinterpret_cast<DebugState<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalChecksumsOffset]);
        EraseAllDebugStates(debugStates, grid, block);
    }

    using Workspace = HpSharkReferenceWorkspace<SharkFloatParams>;
    for (uint32_t stage = workspace->ActiveMinFusedStages; stage <= workspace->ActiveMaxFusedStages;
         ++stage) {
        const uint32_t activeN = 1u << stage;
        GenerateCachedPlan<SharkFloatParams>(grid, block, debugCombo, activeN, *workspace);
    }

    const uint32_t firstSlot = workspace->ActiveMinFusedStages - Workspace::MinFusedStages;
    const uint32_t activePlanMask = workspace->ActivePlanCacheEntryCount == 32u
                                        ? ~0u
                                        : (1u << workspace->ActivePlanCacheEntryCount) - 1u;
    const uint32_t fullPlanMask = activePlanMask << firstSlot;
    HpShark::RefOrbitArithmetic::MattsCudaAssert(workspace->ValidPlanMask == fullPlanMask);
}

template <class SharkFloatParams, bool capture>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkReferenceGpuLoop(HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo,
                            uint64_t *SharkRestrict tempData,
                            uint32_t sharedMemoryBytes)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    extern __shared__ __align__(16) uint64_t sharedData[];
    __shared__ uint64_t carryPrefixShared[2u * CarryPrefixMaxWarps];
    constexpr auto MatrixMode = ReferenceDetail::TransformWidth;
    const uint32_t rootCacheOffsetWords =
        MatrixRootCacheOffsetForSharedMemory<MatrixMode>(sharedMemoryBytes);
    InitializeMatrixRootCache(block, sharedData, rootCacheOffsetWords);
    const bool leader = IsLeader(block);
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo = nullptr;
    DebugState<SharkFloatParams> *SharkRestrict debugStates = nullptr;
    if constexpr (HpShark::DebugGlobalState) {
        const auto offset = HpShark::AdditionalGlobalSyncSpace;
        debugCombo = reinterpret_cast<DebugGlobalCount<SharkFloatParams> *>(&tempData[offset]);
        if (leader)
            debugCombo->DebugMultiplyErase();
    }
    if constexpr (HpShark::DebugChecksums) {
        debugStates = reinterpret_cast<DebugState<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalChecksumsOffset]);
        EraseAllDebugStates(debugStates, grid, block);
    }

    if (leader) {
        combo->OutputIterCount = 0;
        combo->PeriodicityStatus = PeriodicityResult::Continue;
    }

    StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::ReferenceEntryZReal,
                                                    combo->ZReal,
                                                    DebugStatePurpose::ReferenceEntryZImag,
                                                    combo->ZImag,
                                                    DebugStatePurpose::ReferenceEntryCReal,
                                                    combo->CReal,
                                                    DebugStatePurpose::ReferenceEntryCImag,
                                                    combo->CImag);

    auto &workspace = *combo->Workspace;
    if constexpr (!SharkFloatParams::EnablePeriodicity) {
        // Preserve the original publication order and single plan. The leader
        // can write the next status immediately after the completed-step barrier.
        auto &slot = workspace.Iterations;
        for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
            if (leader)
                HpShark::RefOrbitArithmetic::CheckPeriodicity<SharkFloatParams>(combo, iteration);
            if (leader && combo->PeriodicityStatus == PeriodicityResult::Continue)
                ReferenceDetail::PrepareReferenceIteration<SharkFloatParams>(
                    slot, combo, block.dim_threads().x);
            grid.sync();
            if (combo->PeriodicityStatus != PeriodicityResult::Continue)
                break;

            ReferenceDetail::ExecuteReferenceIteration<SharkFloatParams>(slot,
                                                                         grid,
                                                                         block,
                                                                         sharedData,
                                                                         sharedMemoryBytes,
                                                                         debugCombo,
                                                                         debugStates,
                                                                         carryPrefixShared,
                                                                         combo);
            grid.sync();
            if (leader)
                ++combo->OutputIterCount;
        }
    } else {
        // A fused matrix step publishes the next plan alongside its normalized
        // output. First steps and nonmatrix transitions keep the probe barrier.
        const auto prepare = [&](HpSharkIterationSlot<SharkFloatParams> &slot, uint64_t iteration) {
            if constexpr (capture) {
                // Only the CPU can decide to publish or stop a hybrid orbit.
                // Include the last probe that lies outside the safe input
                // range so the CPU can recover it, if needed.
                if (HpShark::RefOrbitArithmetic::EndCapture(*combo)) {
                    ++combo->OutputIterCount;
                    combo->PeriodicityStatus = PeriodicityResult::Escaped;
                }
            } else {
                HpShark::RefOrbitArithmetic::CheckPeriodicity<SharkFloatParams>(combo, iteration);
            }
            if (combo->PeriodicityStatus == PeriodicityResult::Continue)
                ReferenceDetail::PrepareReferenceIteration<SharkFloatParams>(
                    slot, combo, block.dim_threads().x);
            slot.Status = combo->PeriodicityStatus;
        };
        bool prepared = false;
        for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
            auto &current = (iteration & 1u) ? workspace.Iterations.Odd : workspace.Iterations.Even;
            if (!prepared) {
                if (leader)
                    prepare(current, iteration);
                grid.sync();
            }
            if constexpr (capture) {
                HpShark::RefOrbitArithmetic::CaptureLeadingPair(*combo, combo->DeviceCapture, iteration);
            } else if constexpr (HpSharkReferenceResults<SharkFloatParams>::PublishesBinary64) {
                if (HpShark::RefOrbitArithmetic::OwnsPublication())
                    ReferenceDetail::RepairTransformPublication(combo, current);
            }
            if (current.Status != PeriodicityResult::Continue)
                break;

            const auto &plan = current.Plan;
            prepared = !HpShark::DebugChecksums &&
                       plan.Kind == static_cast<uint32_t>(HpSharkReferenceIterationKind::Ntt) &&
                       plan.ActiveN > 1024u && workspace.Plans[plan.PlanSlot].b == 16 &&
                       iteration + 1u < combo->MaxRuntimeIters;
            ReferenceDetail::ExecuteReferenceIteration<SharkFloatParams>(current,
                                                                         grid,
                                                                         block,
                                                                         sharedData,
                                                                         sharedMemoryBytes,
                                                                         debugCombo,
                                                                         debugStates,
                                                                         carryPrefixShared,
                                                                         combo);
            if (leader) {
                ++combo->OutputIterCount;
                if (prepared)
                    prepare((iteration & 1u) ? workspace.Iterations.Even : workspace.Iterations.Odd,
                            iteration + 1u);
            }
            grid.sync();
        }
    }

    StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::ReferenceExitZReal,
                                                    combo->ZReal,
                                                    DebugStatePurpose::ReferenceExitZImag,
                                                    combo->ZImag);
}

namespace ReferenceLaunchDetail {

inline void
CheckCuda(cudaError_t result, const char *SharkRestrict operation)
{
    if (result == cudaSuccess)
        return;
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(result) << " (code "
            << static_cast<int>(result) << ")";
    throw FractalShark::FractalSharkSeriousException(message.str());
}

inline void
CheckLaunch(cudaError_t result,
            const char *SharkRestrict kernelName,
            const HpShark::LaunchParams &resolved)
{
    if (result == cudaSuccess)
        return;
    std::ostringstream message;
    message << "cudaLaunchCooperativeKernel(" << kernelName << ") failed: " << cudaGetErrorString(result)
            << " (code " << static_cast<int>(result) << ") | blocks=" << resolved.NumBlocks
            << " threads=" << resolved.ThreadsPerBlock;
    throw FractalShark::FractalSharkSeriousException(message.str());
}

} // namespace ReferenceLaunchDetail

template <class SharkFloatParams>
void
ComputeHpSharkReferenceSetup(const HpShark::LaunchParams &launchParams,
                             cudaStream_t &stream,
                             void *kernelArgs[])
{
    constexpr auto SharedMemSize = 0u;
    const cudaError_t attribute = cudaFuncSetAttribute(HpSharkReferenceSetupKernel<SharkFloatParams>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       SharedMemSize);
    ReferenceLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkReferenceSetupKernel)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result =
            config.compute(reinterpret_cast<const void *>(HpSharkReferenceSetupKernel<SharkFloatParams>),
                           SharedMemSize,
                           resolved);
        ReferenceLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkReferenceSetupKernel)");
    }

    const cudaError_t launch = cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(HpSharkReferenceSetupKernel<SharkFloatParams>),
        dim3(resolved.NumBlocks),
        dim3(resolved.ThreadsPerBlock),
        kernelArgs,
        SharedMemSize,
        stream);
    ReferenceLaunchDetail::CheckLaunch(launch, "HpSharkReferenceSetupKernel", resolved);
    const cudaError_t immediate = cudaGetLastError();
    ReferenceLaunchDetail::CheckCuda(immediate,
                                     "cudaGetLastError() after HpSharkReferenceSetupKernel launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    ReferenceLaunchDetail::CheckCuda(synchronized,
                                     "cudaDeviceSynchronize() after HpSharkReferenceSetupKernel");
}

template <class SharkFloatParams>
void
ComputeHpSharkReferenceGpuLoop(const HpShark::LaunchParams &launchParams,
                               cudaStream_t &stream,
                               void *kernelArgs[],
                               bool capture)
{
    // Do not add branches to the regular loop. Query the specialization
    // that will actually launch for occupancy and dynamic shared memory.
    auto kernel = HpSharkReferenceGpuLoop<SharkFloatParams, false>;
    if constexpr (SharkFloatParams::EnablePeriodicity &&
                  std::is_same_v<typename SharkFloatParams::SubType, double>) {
        if (capture)
            kernel = HpSharkReferenceGpuLoop<SharkFloatParams, true>;
    } else if (capture) {
        throw FractalShark::FractalSharkSeriousException("Unsupported transform capture family");
    }
    int device = 0;
    const cudaError_t getDevice = cudaGetDevice(&device);
    ReferenceLaunchDetail::CheckCuda(getDevice, "cudaGetDevice for HpSharkReferenceGpuLoop");

    cudaFuncAttributes functionAttributes{};
    const cudaError_t getFunctionAttributes = cudaFuncGetAttributes(&functionAttributes, kernel);
    ReferenceLaunchDetail::CheckCuda(getFunctionAttributes,
                                     "cudaFuncGetAttributes(HpSharkReferenceGpuLoop)");

    int maxSharedMemory = 0;
    const cudaError_t getSharedBlockLimit =
        cudaDeviceGetAttribute(&maxSharedMemory, cudaDevAttrMaxSharedMemoryPerBlock, device);
    ReferenceLaunchDetail::CheckCuda(getSharedBlockLimit,
                                     "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlock)");
    int maxOptinSharedMemory = 0;
    const cudaError_t getOptinSharedLimit =
        cudaDeviceGetAttribute(&maxOptinSharedMemory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    ReferenceLaunchDetail::CheckCuda(getOptinSharedLimit,
                                     "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin)");

    constexpr uint32_t SharedMemory48KiB = 48u * 1024u;
    constexpr uint32_t SharedMemory96KiB = 96u * 1024u;
    const size_t staticSharedMemory = functionAttributes.sharedSizeBytes;
    const int maxSharedMemoryPerBlock =
        maxOptinSharedMemory > maxSharedMemory ? maxOptinSharedMemory : maxSharedMemory;
    const size_t maxDynamicSharedMemory = static_cast<size_t>(maxSharedMemoryPerBlock);
    uint32_t sharedMemoryBytes = 0u;
    if (staticSharedMemory + SharedMemory96KiB <= maxDynamicSharedMemory) {
        sharedMemoryBytes = SharedMemory96KiB;
    } else if (staticSharedMemory + SharedMemory48KiB <= maxDynamicSharedMemory) {
        sharedMemoryBytes = SharedMemory48KiB;
    } else {
        std::ostringstream message;
        message << "HpSharkReferenceGpuLoop requires at least "
                << (staticSharedMemory + SharedMemory48KiB) << " bytes of shared memory including "
                << staticSharedMemory << " bytes of static storage, but device " << device
                << " supports at most " << maxSharedMemoryPerBlock << " bytes";
        throw FractalShark::FractalSharkSeriousException(message.str());
    }

    const cudaError_t attribute =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedMemoryBytes);
    ReferenceLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkReferenceGpuLoop)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        if (capture && ReferencePacking<SharkFloatParams>::Balanced) {
            // A balanced capture has at most 2^15 slots on the short matrix
            // path. Beyond one block per 256 slots, extra resident blocks
            // mainly participate in grid barriers. Cap the occupancy search
            // at ten warps for this variant. Device limits may reduce either
            // dimension and all transform and carry passes use grid strides.
            constexpr int slotsPerBlock = 256;
            constexpr int warpSizeLimit = 10 * 32;
            config.maxBlocks = ReferencePacking<SharkFloatParams>::BalancedLengthLimit / slotsPerBlock;
            config.blockSizeLimit = warpSizeLimit;
        }
        const cudaError_t result =
            config.compute(reinterpret_cast<const void *>(kernel), sharedMemoryBytes, resolved);
        ReferenceLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkReferenceGpuLoop)");
    } else {
        int maxThreadsPerBlock = 0;
        const cudaError_t getLimit =
            cudaDeviceGetAttribute(&maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, device);
        ReferenceLaunchDetail::CheckCuda(getLimit,
                                         "cudaDeviceGetAttribute(cudaDevAttrMaxThreadsPerBlock)");

        if (resolved.NumBlocks < 1 || resolved.ThreadsPerBlock < 32 ||
            (resolved.ThreadsPerBlock & 31) != 0 || resolved.ThreadsPerBlock > maxThreadsPerBlock) {
            std::ostringstream message;
            message << "Invalid explicit HpSharkReferenceGpuLoop launch shape: blocks="
                    << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock
                    << " (threads must be a warp multiple from 32 through the device maximum of "
                    << maxThreadsPerBlock << ")";
            throw FractalShark::FractalSharkSeriousException(message.str());
        }
    }

    kernelArgs[2] = &sharedMemoryBytes;
    const cudaError_t launch = cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel),
                                                           dim3(resolved.NumBlocks),
                                                           dim3(resolved.ThreadsPerBlock),
                                                           kernelArgs,
                                                           sharedMemoryBytes,
                                                           stream);
    ReferenceLaunchDetail::CheckLaunch(launch, "HpSharkReferenceGpuLoop", resolved);
    const cudaError_t immediate = cudaGetLastError();
    ReferenceLaunchDetail::CheckCuda(immediate,
                                     "cudaGetLastError() after HpSharkReferenceGpuLoop launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    ReferenceLaunchDetail::CheckCuda(synchronized,
                                     "cudaDeviceSynchronize() after HpSharkReferenceGpuLoop");
}

} // namespace HpShark::NTT
