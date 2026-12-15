#include "KernelHpSharkNewton.h"
#include "NewtonTransform_cu.h"

// Iteration planning and execution for z, dz/dc and the HDR curvature recurrence.
namespace OrbitArithmetic::NewtonDetail {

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
FinalizeMatrixSummaries(const HpSharkNewtonIterationSlot<SharkFloatParams> &slot,
                        cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        HpSharkNewtonResults<SharkFloatParams> *combo)
{
    const auto &workspace = *combo->Workspace;
    const auto &plan = slot.Plan;
    const auto &carry = slot.Carry;
    const uint32_t offset =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkNewtonPackedCarryPrefixDescriptor) +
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
    normalize(workspace.DzdcReal, carry.DzdcReal, plan.DzdcRealExponent, combo->DzdcReal);
    normalize(workspace.DzdcImag, carry.DzdcImag, plan.DzdcImagExponent, combo->DzdcImag);
}

template <class SharkFloatParams>
static __device__ __noinline__ void
ExecuteNewtonMatrixIteration(HpSharkNewtonIterationSlot<SharkFloatParams> &slot,
                             cooperative_groups::grid_group &grid,
                             cooperative_groups::thread_block &block,
                             uint64_t *SharkRestrict sharedData,
                             uint32_t sharedMemoryBytes,
                             DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                             DebugState<SharkFloatParams> *SharkRestrict debugStates,
                             uint64_t *SharkRestrict carryPrefixShared,
                             HpSharkNewtonResults<SharkFloatParams> *SharkRestrict combo,
                             const SharkNTT::Plan &plan,
                             SharkNTT::RootTables &roots)
{
    auto &workspace = *combo->Workspace;
    HpSharkCarrySummaries *summaries = nullptr;
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Fuse)
        summaries = &slot.Carry;
    const auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;

    {
        MatrixNewtonNtt<SharkFloatParams>(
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
            combo->DzdcReal,
            combo->DzdcImag,
            iterationPlan,
            workspace,
            reinterpret_cast<uint64_t *>(workspace.CarryPrefixDescriptors));
        const auto &cReal = combo->CReal;
        const auto &cImag = combo->CImag;
        const uint32_t flags = iterationPlan.Flags;
        const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
        const uint32_t carryPrefixDescriptorWords =
            (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkNewtonPackedCarryPrefixDescriptor) +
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
        uint32_t *SharkRestrict tempDzdcRealDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcReal + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempDzdcRealControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        uint32_t *SharkRestrict tempDzdcImagDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcImag + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempDzdcImagControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcImag + carryPrefixDescriptorWords + carryPrefixCapacity);
        PrefixAlignedB16CarryTransformsFourWay<SharkFloatParams,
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
            (flags & HpSharkNewtonPlanRealLinear) != 0u ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.RealLinearBitOffset,
            nullptr,
            tempRealDigits,
            tempRealControl,
            workspace.ImagOutput,
            iterationPlan.ImagCoefficientCount,
            iterationPlan.ImagProductBitOffset,
            (flags & HpSharkNewtonPlanImagLinear) != 0u ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.ImagLinearBitOffset,
            nullptr,
            tempImagDigits,
            tempImagControl,
            workspace.DzdcRealOutput,
            iterationPlan.DzdcRealCoefficientCount,
            iterationPlan.DzdcRealProductBitOffset,
            (flags & HpSharkNewtonPlanDzdcOne) != 0u ? &combo->One : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.DzdcRealLinearBitOffset,
            nullptr,
            tempDzdcRealDigits,
            tempDzdcRealControl,
            workspace.DzdcImagOutput,
            iterationPlan.DzdcImagCoefficientCount,
            iterationPlan.DzdcImagProductBitOffset,
            nullptr,
            workspace.IgnoredPrecisionBits,
            0u,
            nullptr,
            tempDzdcImagDigits,
            tempDzdcImagControl,
            workspace.CarryPrefixDescriptors,
            carryPrefixShared);
    }

    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Fuse) {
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
                                           iterationPlan.DzdcRealExponent,
                                           iterationPlan.DzdcImagExponent,
                                           true,
                                           combo);
    StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::Result_Add1,
                                                    combo->ZReal,
                                                    DebugStatePurpose::Result_Add2,
                                                    combo->ZImag,
                                                    DebugStatePurpose::Result_AddDzdc1,
                                                    combo->DzdcReal,
                                                    DebugStatePurpose::Result_AddDzdc2,
                                                    combo->DzdcImag);
}

template <class SharkFloatParams>
__device__ void
BuildNewtonIterationPlan(const SharkNTT::Plan &basePlan,
                         HpSharkNewtonIterationSlot<SharkFloatParams> &slot,
                         HpSharkNewtonResults<SharkFloatParams> *SharkRestrict combo,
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
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Fuse) {
        slot.Carry.Real = {};
        slot.Carry.Imag = {};
        slot.Carry.DzdcReal = {};
        slot.Carry.DzdcImag = {};
    }

    int32_t stateCommonExponent = 0;
    const bool stateBothZero = ResolveAlignedValueExponent(&stateCommonExponent, zReal, zImag);
    const bool stateRealZero = IsZero(zReal);
    const bool stateImagZero = IsZero(zImag);
    const int64_t stateProductExponent64 = static_cast<int64_t>(stateCommonExponent) * 2ll +
                                           2ll * static_cast<int64_t>(ignoredPrecisionBits);
    MattsCudaAssert(stateProductExponent64 >= INT32_MIN && stateProductExponent64 <= INT32_MAX);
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

    int32_t derivativeCommonExponent = 0;
    bool derivativeBothZero = true;
    bool derivativeRealZero = true;
    bool derivativeImagZero = true;
    int32_t derivativeProductExponent = 0;
    FusedTerm dzdcP1Term = MakeAlignedProductTerm(true, 0);
    FusedTerm dzdcP2Term = MakeAlignedProductTerm(true, 0);
    FusedTerm dzdcP3Term = MakeAlignedProductTerm(true, 0);
    FusedTerm dzdcOneTerm = MakeLinearTerm(combo->One, ignoredPrecisionBits);
    int32_t dzdcRealExponent = 0;
    int32_t dzdcImagExponent = 0;
    {
        derivativeBothZero =
            ResolveAlignedValueExponent(&derivativeCommonExponent, combo->DzdcReal, combo->DzdcImag);
        derivativeRealZero = IsZero(combo->DzdcReal);
        derivativeImagZero = IsZero(combo->DzdcImag);
        const int64_t derivativeProductExponent64 = static_cast<int64_t>(stateCommonExponent) +
                                                    static_cast<int64_t>(derivativeCommonExponent) +
                                                    2ll * static_cast<int64_t>(ignoredPrecisionBits);
        MattsCudaAssert(derivativeProductExponent64 >= INT32_MIN &&
                        derivativeProductExponent64 <= INT32_MAX);
        derivativeProductExponent = static_cast<int32_t>(derivativeProductExponent64);
        dzdcP1Term =
            MakeAlignedProductTerm(stateRealZero || derivativeRealZero, derivativeProductExponent);
        dzdcP2Term =
            MakeAlignedProductTerm(stateImagZero || derivativeImagZero, derivativeProductExponent);
        dzdcP3Term =
            MakeAlignedProductTerm(stateBothZero || derivativeBothZero, derivativeProductExponent);
        ResolveCommonExponent(&dzdcRealExponent, dzdcP1Term, dzdcP2Term, dzdcP3Term, dzdcOneTerm);
        ResolveCommonExponent(&dzdcImagExponent, dzdcP1Term, dzdcP2Term, dzdcP3Term);
    }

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

    uint64_t derivativeRealShiftBits = 0;
    uint64_t derivativeImagShiftBits = 0;
    uint64_t derivativeRealCoefficientShift = 0;
    uint64_t derivativeImagCoefficientShift = 0;
    uint64_t derivativeRealResidualBitShift = 0;
    uint64_t derivativeImagResidualBitShift = 0;
    uint64_t derivativeRealInputCoefficients = 0;
    uint64_t derivativeImagInputCoefficients = 0;
    uint64_t derivativeRealLastCoefficient = 0;
    uint64_t derivativeImagLastCoefficient = 0;
    uint64_t derivativeMaxLastCoefficient = 0;
    uint64_t derivativeP1RequiredCoefficients = 0;
    uint64_t derivativeP2RequiredCoefficients = 0;
    uint64_t derivativeP3RequiredCoefficients = 0;
    derivativeRealShiftBits =
        derivativeRealZero ? 0ull
                           : static_cast<uint64_t>(combo->DzdcReal.Exponent - derivativeCommonExponent);
    derivativeImagShiftBits =
        derivativeImagZero ? 0ull
                           : static_cast<uint64_t>(combo->DzdcImag.Exponent - derivativeCommonExponent);
    derivativeRealCoefficientShift = derivativeRealShiftBits / bitsPerCoefficient;
    derivativeImagCoefficientShift = derivativeImagShiftBits / bitsPerCoefficient;
    derivativeRealResidualBitShift = derivativeRealShiftBits % bitsPerCoefficient;
    derivativeImagResidualBitShift = derivativeImagShiftBits % bitsPerCoefficient;
    derivativeRealInputCoefficients =
        static_cast<uint64_t>(basePlan.L) + (derivativeRealResidualBitShift != 0ull ? 1ull : 0ull);
    derivativeImagInputCoefficients =
        static_cast<uint64_t>(basePlan.L) + (derivativeImagResidualBitShift != 0ull ? 1ull : 0ull);
    derivativeRealLastCoefficient =
        derivativeRealCoefficientShift + derivativeRealInputCoefficients - 1ull;
    derivativeImagLastCoefficient =
        derivativeImagCoefficientShift + derivativeImagInputCoefficients - 1ull;
    derivativeMaxLastCoefficient = derivativeRealLastCoefficient > derivativeImagLastCoefficient
                                       ? derivativeRealLastCoefficient
                                       : derivativeImagLastCoefficient;
    derivativeP1RequiredCoefficients =
        dzdcP1Term.IsZero ? 0ull : stateRealLastCoefficient + derivativeRealLastCoefficient + 1ull;
    derivativeP2RequiredCoefficients =
        dzdcP2Term.IsZero ? 0ull : stateImagLastCoefficient + derivativeImagLastCoefficient + 1ull;
    derivativeP3RequiredCoefficients =
        dzdcP3Term.IsZero ? 0ull : stateMaxLastCoefficient + derivativeMaxLastCoefficient + 1ull;
    requiredCoefficients = requiredCoefficients > derivativeP1RequiredCoefficients
                               ? requiredCoefficients
                               : derivativeP1RequiredCoefficients;
    requiredCoefficients = requiredCoefficients > derivativeP2RequiredCoefficients
                               ? requiredCoefficients
                               : derivativeP2RequiredCoefficients;
    requiredCoefficients = requiredCoefficients > derivativeP3RequiredCoefficients
                               ? requiredCoefficients
                               : derivativeP3RequiredCoefficients;

    uint32_t flags = 0u;
    if (!realProductTerm.IsZero)
        flags |= HpSharkNewtonPlanRealProduct;
    if (!imagProductTerm.IsZero)
        flags |= HpSharkNewtonPlanImagProduct;
    if (!dzdcP1Term.IsZero)
        flags |= HpSharkNewtonPlanDzdcP1;
    if (!dzdcP2Term.IsZero)
        flags |= HpSharkNewtonPlanDzdcP2;
    if (!dzdcP3Term.IsZero)
        flags |= HpSharkNewtonPlanDzdcP3;
    if (!dzdcOneTerm.IsZero)
        flags |= HpSharkNewtonPlanDzdcOne;
    if (!realConstantTerm.IsZero)
        flags |= HpSharkNewtonPlanRealLinear;
    if (!imagConstantTerm.IsZero)
        flags |= HpSharkNewtonPlanImagLinear;
    iterationPlan.Flags = flags;
    iterationPlan.RealExponent = realExponent;
    iterationPlan.ImagExponent = imagExponent;
    iterationPlan.DzdcRealExponent = dzdcRealExponent;
    iterationPlan.DzdcImagExponent = dzdcImagExponent;
    iterationPlan.RealProductBitOffset =
        realProductTerm.IsZero ? 0ull : static_cast<uint64_t>(realProductTerm.Exponent - realExponent);
    iterationPlan.ImagProductBitOffset =
        imagProductTerm.IsZero ? 0ull : static_cast<uint64_t>(imagProductTerm.Exponent - imagExponent);
    iterationPlan.DzdcRealProductBitOffset =
        dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
            ? 0ull
            : static_cast<uint64_t>(derivativeProductExponent - dzdcRealExponent);
    iterationPlan.DzdcImagProductBitOffset =
        dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
            ? 0ull
            : static_cast<uint64_t>(derivativeProductExponent - dzdcImagExponent);
    iterationPlan.RealLinearBitOffset =
        realConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(realConstantTerm.Exponent - realExponent);
    iterationPlan.ImagLinearBitOffset =
        imagConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(imagConstantTerm.Exponent - imagExponent);
    iterationPlan.DzdcRealLinearBitOffset =
        dzdcOneTerm.IsZero ? 0ull : static_cast<uint64_t>(dzdcOneTerm.Exponent - dzdcRealExponent);

    const bool hasLinearTerm =
        !realConstantTerm.IsZero || !imagConstantTerm.IsZero || !dzdcOneTerm.IsZero;
    if (requiredCoefficients == 0ull) {
        iterationPlan.Kind = static_cast<uint32_t>(hasLinearTerm ? HpSharkNewtonIterationKind::LinearOnly
                                                                 : HpSharkNewtonIterationKind::Zero);
        iterationPlan.LimbCount = hasLinearTerm ? SharkFloatParams::GlobalNumUint32 + 2u : 0u;
        return;
    }

    const uint64_t requiredN = CeilPowerOfTwo(requiredCoefficients);
    if (requiredN > workspace.ActiveMaxFusedN) {
        combo->Status = NewtonPlanStatus::Coefficients;
        return;
    }

    using Workspace = HpSharkNewtonWorkspace<SharkFloatParams>;
    const uint32_t activeN = requiredN < workspace.ActiveMinFusedN ? workspace.ActiveMinFusedN
                                                                   : static_cast<uint32_t>(requiredN);
    MattsCudaAssert(activeN >= workspace.ActiveMinFusedN);
    MattsCudaAssert(requiredCoefficients <= activeN);
    const uint32_t planSlot = CountTrailingZeros(activeN) - Workspace::MinFusedStages;
    if (planSlot >= Workspace::PlanCacheEntryCount ||
        (workspace.ValidPlanMask & (1u << planSlot)) == 0u) {
        combo->Status = NewtonPlanStatus::MissingPlan;
        return;
    }
    const SharkNTT::Plan &plan = workspace.Plans[planSlot];
    MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);

    const uint64_t linearBits =
        static_cast<uint64_t>(SharkFloatParams::GlobalNumUint32) * 32ull - ignoredPrecisionBits;
    uint64_t outputBits =
        iterationPlan.RealProductBitOffset + realRequiredCoefficients * bitsPerCoefficient;
    const uint64_t realLinearBits = iterationPlan.RealLinearBitOffset +
                                    ((flags & HpSharkNewtonPlanRealLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > realLinearBits ? outputBits : realLinearBits;
    const uint64_t imagProductBits =
        iterationPlan.ImagProductBitOffset + imagRequiredCoefficients * bitsPerCoefficient;
    const uint64_t imagLinearBits = iterationPlan.ImagLinearBitOffset +
                                    ((flags & HpSharkNewtonPlanImagLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > imagProductBits ? outputBits : imagProductBits;
    outputBits = outputBits > imagLinearBits ? outputBits : imagLinearBits;

    uint64_t derivativeRequiredCoefficients = 0ull;
    {
        derivativeRequiredCoefficients =
            derivativeP1RequiredCoefficients > derivativeP2RequiredCoefficients
                ? (derivativeP1RequiredCoefficients > derivativeP3RequiredCoefficients
                       ? derivativeP1RequiredCoefficients
                       : derivativeP3RequiredCoefficients)
                : (derivativeP2RequiredCoefficients > derivativeP3RequiredCoefficients
                       ? derivativeP2RequiredCoefficients
                       : derivativeP3RequiredCoefficients);
        const uint64_t dzdcRealProductBits =
            iterationPlan.DzdcRealProductBitOffset + derivativeRequiredCoefficients * bitsPerCoefficient;
        const uint64_t dzdcRealLinearBits =
            iterationPlan.DzdcRealLinearBitOffset +
            ((flags & HpSharkNewtonPlanDzdcOne) != 0u ? linearBits : 0ull);
        outputBits = outputBits > dzdcRealProductBits ? outputBits : dzdcRealProductBits;
        outputBits = outputBits > dzdcRealLinearBits ? outputBits : dzdcRealLinearBits;
        const uint64_t dzdcImagProductBits =
            iterationPlan.DzdcImagProductBitOffset + derivativeRequiredCoefficients * bitsPerCoefficient;
        outputBits = outputBits > dzdcImagProductBits ? outputBits : dzdcImagProductBits;
    }

    const uint64_t limbCount64 = (outputBits + 31ull) / 32ull + 2ull;
    if (limbCount64 > workspace.ActiveMaxFusedLimbs ||
        !CarryPrefixLookbackTokensFit(static_cast<uint32_t>(limbCount64), blockSize)) {
        combo->Status = limbCount64 > workspace.ActiveMaxFusedLimbs ? NewtonPlanStatus::Limbs
                                                                    : NewtonPlanStatus::CarryTokens;
        return;
    }

    iterationPlan.Kind = static_cast<uint32_t>(HpSharkNewtonIterationKind::Ntt);
    iterationPlan.PlanSlot = planSlot;
    iterationPlan.ActiveN = activeN;
    // Wide.eligible bounds all four signed combinations. The stored plan
    // still supplies the correct stage roots and inverse scale. Only use
    // this path when it beats even the unshifted B16 support length.
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Wide) {
        if (basePlan.b == 20 && activeN > 1024u && activeN <= (1u << 19u) &&
            activeN < 4u * workspace.ActualPrecisionLimbs - 1u) {
            slot.Wide = plan;
            slot.Wide.b = 20;
            slot.Wide.L = basePlan.L;
            slot.Wide.ok = true;
        }
    }
    iterationPlan.LimbCount = static_cast<uint32_t>(limbCount64);
    iterationPlan.ZRealCoefficientShift = static_cast<uint32_t>(stateRealCoefficientShift);
    iterationPlan.ZImagCoefficientShift = static_cast<uint32_t>(stateImagCoefficientShift);
    iterationPlan.DzdcRealCoefficientShift = static_cast<uint32_t>(derivativeRealCoefficientShift);
    iterationPlan.DzdcImagCoefficientShift = static_cast<uint32_t>(derivativeImagCoefficientShift);
    iterationPlan.ZRealResidualBitShift = static_cast<uint32_t>(stateRealResidualBitShift);
    iterationPlan.ZImagResidualBitShift = static_cast<uint32_t>(stateImagResidualBitShift);
    iterationPlan.DzdcRealResidualBitShift = static_cast<uint32_t>(derivativeRealResidualBitShift);
    iterationPlan.DzdcImagResidualBitShift = static_cast<uint32_t>(derivativeImagResidualBitShift);
    MattsCudaAssert(realRequiredCoefficients <= activeN);
    MattsCudaAssert(imagRequiredCoefficients <= activeN);
    iterationPlan.RealCoefficientCount =
        realProductTerm.IsZero ? 0u : static_cast<uint32_t>(realRequiredCoefficients);
    iterationPlan.ImagCoefficientCount =
        imagProductTerm.IsZero ? 0u : static_cast<uint32_t>(imagRequiredCoefficients);
    {
        MattsCudaAssert(derivativeRequiredCoefficients <= activeN);
        const uint32_t derivativeCoefficientCount =
            dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
                ? 0u
                : static_cast<uint32_t>(derivativeRequiredCoefficients);
        iterationPlan.DzdcRealCoefficientCount = derivativeCoefficientCount;
        iterationPlan.DzdcImagCoefficientCount = derivativeCoefficientCount;
    }
    // Admit exactly one wrapped coefficient and retain the full linear
    // support for carry and normalization. Never shorten below the matrix
    // path or use a plan outside the prepared cache.
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Cyclic && !HpShark::DebugChecksums) {
        const uint32_t halfN = activeN / 2u;
        if (plan.b == 16 && halfN > 1024u && halfN >= workspace.ActiveMinFusedN && planSlot != 0u &&
            (workspace.ValidPlanMask & (1u << (planSlot - 1u))) != 0u &&
            requiredCoefficients == halfN + 1u && iterationPlan.RealCoefficientCount == halfN + 1u &&
            stateMaxLastCoefficient <= halfN / 2u && derivativeMaxLastCoefficient <= halfN / 2u) {
            iterationPlan.PlanSlot = planSlot - 1u;
            iterationPlan.ActiveN = halfN;
        }
    }
}

// The leader finishes all eligibility checks before publishing a plan.
// A rejected wide trial consumes no iteration. Only the selected wide
// specialization contains the trial and its B16 fallback.
template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
PrepareNewtonIteration(HpSharkNewtonIterationSlot<SharkFloatParams> &slot,
                       HpSharkNewtonResults<SharkFloatParams> *combo,
                       uint32_t blockSize)
{
    const auto &workspace = *combo->Workspace;
    const auto &base = workspace.Plans[0];
    if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Wide) {
        slot.Wide.ok = false;
        // The smallest prepared length covers at least twice the storage
        // limbs. Its successor is already >= 4 * active limbs, so it cannot
        // pass the strict B16 comparison. Even perfect alignment needs
        // 2*digits-1 coefficients. Avoid building and rejecting a full plan
        // when these necessary conditions fail. The shifted trial below
        // remains authoritative, including status and carry capacity checks.
        constexpr uint32_t wideBits = 20;
        constexpr uint32_t wideBound = 1u << 19u;
        const uint32_t digits = (32u * workspace.ActualPrecisionLimbs + wideBits - 1u) / wideBits;
        const uint32_t minimum = workspace.ActiveMinFusedN;
        if (!HpShark::DebugChecksums && base.b == 16 && minimum > 1024u && minimum <= wideBound &&
            minimum < 4u * workspace.ActualPrecisionLimbs - 1u && 2u * digits - 1u <= minimum) {
            auto trial = base;
            trial.b = wideBits;
            trial.L = static_cast<int>(digits);
            BuildNewtonIterationPlan<SharkFloatParams>(trial, slot, combo, blockSize);
            if (slot.Wide.ok)
                return;
            combo->Status = NewtonPlanStatus::Ready;
        }
    }
    BuildNewtonIterationPlan<SharkFloatParams>(base, slot, combo, blockSize);
}

template <class SharkFloatParams>
__device__ void
ExecuteNewtonIteration(HpSharkNewtonIterationSlot<SharkFloatParams> &slot,
                       cooperative_groups::grid_group &grid,
                       cooperative_groups::thread_block &block,
                       uint64_t *SharkRestrict sharedData,
                       uint32_t sharedMemoryBytes,
                       DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                       DebugState<SharkFloatParams> *SharkRestrict debugStates,
                       uint64_t *SharkRestrict carryPrefixShared,
                       HpSharkNewtonResults<SharkFloatParams> *SharkRestrict combo)
{
    auto &workspace = *combo->Workspace;
    const auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t flags = iterationPlan.Flags;
    const uint32_t dzdcProductMask = flags & HpSharkNewtonPlanDzdcProductMask;
    const auto hasFlag = [flags](uint32_t flag) { return (flags & flag) != 0u; };
    const auto kind = static_cast<HpSharkNewtonIterationKind>(iterationPlan.Kind);

    if (kind == HpSharkNewtonIterationKind::Zero) {
        SetZeroBatch(grid, block, &combo->ZReal, &combo->ZImag, &combo->DzdcReal, &combo->DzdcImag);
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag,
                                                        DebugStatePurpose::Result_AddDzdc1,
                                                        combo->DzdcReal,
                                                        DebugStatePurpose::Result_AddDzdc2,
                                                        combo->DzdcImag);
        return;
    }

    const uint32_t limbCount = iterationPlan.LimbCount;
    const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
    auto *SharkRestrict carryPrefixDescriptors = workspace.CarryPrefixDescriptors;
    carryPrefixDescriptors =
        reinterpret_cast<HpSharkNewtonPackedCarryPrefixDescriptor *>(workspace.ZReal);

    if (kind == HpSharkNewtonIterationKind::LinearOnly) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        GatherLinearToSignedLimbsBatch<SharkFloatParams>(
            grid,
            block,
            hasFlag(HpSharkNewtonPlanRealLinear) ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            workspace.RealLimbs,
            hasFlag(HpSharkNewtonPlanImagLinear) ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            workspace.ImagLimbs,
            hasFlag(HpSharkNewtonPlanDzdcOne) ? &combo->One : nullptr,
            workspace.IgnoredPrecisionBits,
            workspace.DzdcRealLimbs,
            nullptr,
            workspace.IgnoredPrecisionBits,
            workspace.DzdcImagLimbs,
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
                                               iterationPlan.DzdcRealExponent,
                                               iterationPlan.DzdcImagExponent,
                                               false,
                                               combo);
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag,
                                                        DebugStatePurpose::Result_AddDzdc1,
                                                        combo->DzdcReal,
                                                        DebugStatePurpose::Result_AddDzdc2,
                                                        combo->DzdcImag);
        return;
    }

    MattsCudaAssert(kind == HpSharkNewtonIterationKind::Ntt);
    const uint32_t activeN = iterationPlan.ActiveN;
    MattsCudaAssert(iterationPlan.PlanSlot <
                    HpSharkNewtonWorkspace<SharkFloatParams>::PlanCacheEntryCount);
    const auto &plan = [&]() -> const SharkNTT::Plan & {
        if constexpr (HpShark::NewtonExecution<SharkFloatParams>::Wide) {
            if (slot.Wide.ok)
                return slot.Wide;
        }
        return workspace.Plans[iterationPlan.PlanSlot];
    }();
    SharkNTT::RootTables &roots = workspace.PlanRoots[iterationPlan.PlanSlot];
    MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);
    MattsCudaAssert(static_cast<uint32_t>(roots.N) == activeN);

    if constexpr (!HpShark::DebugChecksums) {
        if (activeN > 1024u &&
            (plan.b == 16 || (HpShark::NewtonExecution<SharkFloatParams>::Wide && plan.b == 20))) {
            ExecuteNewtonMatrixIteration<SharkFloatParams>(slot,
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
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkNewtonPackedCarryPrefixDescriptor) +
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
    uint32_t *SharkRestrict tempDzdcRealDigits = nullptr;
    uint32_t *SharkRestrict tempDzdcRealControl = nullptr;
    uint32_t *SharkRestrict tempDzdcImagDigits = nullptr;
    uint32_t *SharkRestrict tempDzdcImagControl = nullptr;
    {
        tempDzdcRealDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcReal + carryPrefixDescriptorWords);
        tempDzdcRealControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        tempDzdcImagDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcImag + carryPrefixDescriptorWords);
        tempDzdcImagControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcImag + carryPrefixDescriptorWords + carryPrefixCapacity);
    }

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
                                   zImag.GetNegative(),
                                   &combo->DzdcReal,
                                   workspace.DzdcReal,
                                   workspace.IgnoredPrecisionBits,
                                   iterationPlan.DzdcRealCoefficientShift,
                                   iterationPlan.DzdcRealResidualBitShift,
                                   combo->DzdcReal.GetNegative(),
                                   &combo->DzdcImag,
                                   workspace.DzdcImag,
                                   workspace.IgnoredPrecisionBits,
                                   iterationPlan.DzdcImagCoefficientShift,
                                   iterationPlan.DzdcImagResidualBitShift,
                                   combo->DzdcImag.GetNegative());
        } else if (largeStageCount >= 2u) {
            PackAlignedForwardDIFLargeStages(grid,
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
                                             &combo->DzdcReal,
                                             workspace.DzdcReal,
                                             workspace.IgnoredPrecisionBits,
                                             iterationPlan.DzdcRealCoefficientShift,
                                             iterationPlan.DzdcRealResidualBitShift,
                                             combo->DzdcReal.GetNegative(),
                                             &combo->DzdcImag,
                                             workspace.DzdcImag,
                                             workspace.IgnoredPrecisionBits,
                                             iterationPlan.DzdcImagCoefficientShift,
                                             iterationPlan.DzdcImagResidualBitShift,
                                             combo->DzdcImag.GetNegative());
        } else {
            PackAlignedForwardDIFRadix2(grid,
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
                                        &combo->DzdcReal,
                                        workspace.DzdcReal,
                                        workspace.IgnoredPrecisionBits,
                                        iterationPlan.DzdcRealCoefficientShift,
                                        iterationPlan.DzdcRealResidualBitShift,
                                        combo->DzdcReal.GetNegative(),
                                        &combo->DzdcImag,
                                        workspace.DzdcImag,
                                        workspace.IgnoredPrecisionBits,
                                        iterationPlan.DzdcImagCoefficientShift,
                                        iterationPlan.DzdcImagResidualBitShift,
                                        combo->DzdcImag.GetNegative());
        }
        NTT::ForwardDIFLargeStages<SharkFloatParams, NTT::Multiway::FourWay>(
            sharedData,
            grid,
            block,
            debugCombo,
            workspace.ZReal,
            workspace.ZImag,
            workspace.DzdcReal,
            workspace.DzdcImag,
            roots,
            largeStageCount >= 2u   ? stageCount - 2u
            : largeStageCount == 1u ? tileStageCount
                                    : stageCount);
        FusedAlignedPointwiseTransform<SharkFloatParams>(grid,
                                                         block,
                                                         sharedData,
                                                         debugCombo,
                                                         plan,
                                                         roots,
                                                         workspace.ZReal,
                                                         workspace.ZImag,
                                                         workspace.DzdcReal,
                                                         workspace.DzdcImag,
                                                         workspace.RealOutput,
                                                         workspace.ImagOutput,
                                                         workspace.DzdcRealOutput,
                                                         workspace.DzdcImagOutput,
                                                         hasFlag(HpSharkNewtonPlanRealProduct),
                                                         hasFlag(HpSharkNewtonPlanImagProduct),
                                                         dzdcProductMask);

        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        NTT::InverseDITLargeStages<SharkFloatParams, NTT::Multiway::FourWay>(sharedData,
                                                                             grid,
                                                                             block,
                                                                             debugCombo,
                                                                             workspace.RealOutput,
                                                                             workspace.ImagOutput,
                                                                             workspace.DzdcRealOutput,
                                                                             workspace.DzdcImagOutput,
                                                                             roots);
        if (plan.b == 16) {
            PrefixAlignedB16CarryTransformsFourWay<SharkFloatParams,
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
                hasFlag(HpSharkNewtonPlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.RealLinearBitOffset,
                nullptr,
                tempRealDigits,
                tempRealControl,
                workspace.ImagOutput,
                iterationPlan.ImagCoefficientCount,
                iterationPlan.ImagProductBitOffset,
                hasFlag(HpSharkNewtonPlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.ImagLinearBitOffset,
                nullptr,
                tempImagDigits,
                tempImagControl,
                workspace.DzdcRealOutput,
                iterationPlan.DzdcRealCoefficientCount,
                iterationPlan.DzdcRealProductBitOffset,
                hasFlag(HpSharkNewtonPlanDzdcOne) ? &combo->One : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.DzdcRealLinearBitOffset,
                nullptr,
                tempDzdcRealDigits,
                tempDzdcRealControl,
                workspace.DzdcImagOutput,
                iterationPlan.DzdcImagCoefficientCount,
                iterationPlan.DzdcImagProductBitOffset,
                nullptr,
                workspace.IgnoredPrecisionBits,
                0u,
                nullptr,
                tempDzdcImagDigits,
                tempDzdcImagControl,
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
                hasFlag(HpSharkNewtonPlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.RealLinearBitOffset,
                workspace.RealLimbs,
                workspace.ImagOutput,
                iterationPlan.ImagCoefficientCount,
                iterationPlan.ImagProductBitOffset,
                hasFlag(HpSharkNewtonPlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.ImagLinearBitOffset,
                workspace.ImagLimbs,
                workspace.DzdcRealOutput,
                iterationPlan.DzdcRealCoefficientCount,
                iterationPlan.DzdcRealProductBitOffset,
                hasFlag(HpSharkNewtonPlanDzdcOne) ? &combo->One : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.DzdcRealLinearBitOffset,
                workspace.DzdcRealLimbs,
                workspace.DzdcImagOutput,
                iterationPlan.DzdcImagCoefficientCount,
                iterationPlan.DzdcImagProductBitOffset,
                nullptr,
                workspace.IgnoredPrecisionBits,
                0u,
                workspace.DzdcImagLimbs,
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
                                DebugStatePurpose::Z2YY,
                                &combo->DzdcReal,
                                workspace.DzdcReal,
                                workspace.IgnoredPrecisionBits,
                                iterationPlan.DzdcRealCoefficientShift,
                                iterationPlan.DzdcRealResidualBitShift,
                                combo->DzdcReal.GetNegative(),
                                DebugStatePurpose::Z0W1,
                                DebugStatePurpose::Z2W1,
                                &combo->DzdcImag,
                                workspace.DzdcImag,
                                workspace.IgnoredPrecisionBits,
                                iterationPlan.DzdcImagCoefficientShift,
                                iterationPlan.DzdcImagResidualBitShift,
                                combo->DzdcImag.GetNegative(),
                                DebugStatePurpose::Z0W2,
                                DebugStatePurpose::Z2W2);

        AccumulateAlignedOutputSpectra(grid,
                                       block,
                                       debugCombo,
                                       debugStates,
                                       plan,
                                       workspace,
                                       hasFlag(HpSharkNewtonPlanRealProduct),
                                       hasFlag(HpSharkNewtonPlanImagProduct),
                                       dzdcProductMask);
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
                                                       workspace.DzdcRealOutput,
                                                       workspace.DzdcImagOutput,
                                                       static_cast<uint32_t>(plan.N),
                                                       plan.stages,
                                                       roots);
                grid.sync();
                PrefixAlignedB16CarryTransformsFourWay<SharkFloatParams,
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
                    hasFlag(HpSharkNewtonPlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkNewtonPlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    tempImagDigits,
                    tempImagControl,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkNewtonPlanDzdcOne) ? &combo->One : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.DzdcRealLinearBitOffset,
                    workspace.DzdcRealLimbs,
                    tempDzdcRealDigits,
                    tempDzdcRealControl,
                    workspace.DzdcImagOutput,
                    iterationPlan.DzdcImagCoefficientCount,
                    iterationPlan.DzdcImagProductBitOffset,
                    nullptr,
                    workspace.IgnoredPrecisionBits,
                    0u,
                    workspace.DzdcImagLimbs,
                    tempDzdcImagDigits,
                    tempDzdcImagControl,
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
                    DebugStatePurpose::UnpackW0,
                    reinterpret_cast<const uint64_t *>(workspace.DzdcRealLimbs),
                    DebugStatePurpose::UnpackW1,
                    reinterpret_cast<const uint64_t *>(workspace.DzdcImagLimbs),
                    limbCount);
            } else {
                InverseAlignedSpectraToSignedLimbsBatch<SharkFloatParams>(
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
                    hasFlag(HpSharkNewtonPlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    DebugStatePurpose::UnpackXX,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkNewtonPlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    DebugStatePurpose::UnpackYY,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkNewtonPlanDzdcOne) ? &combo->One : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.DzdcRealLinearBitOffset,
                    workspace.DzdcRealLimbs,
                    DebugStatePurpose::UnpackW0,
                    workspace.DzdcImagOutput,
                    iterationPlan.DzdcImagCoefficientCount,
                    iterationPlan.DzdcImagProductBitOffset,
                    nullptr,
                    workspace.IgnoredPrecisionBits,
                    0u,
                    workspace.DzdcImagLimbs,
                    DebugStatePurpose::UnpackW1);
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
                                           iterationPlan.DzdcRealExponent,
                                           iterationPlan.DzdcImagExponent,
                                           plan.b == 16,
                                           combo);
    StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    DebugStatePurpose::Result_AddDzdc1,
                                                    combo->DzdcReal,
                                                    DebugStatePurpose::Result_AddDzdc2,
                                                    combo->DzdcImag,
                                                    DebugStatePurpose::Result_Add1,
                                                    combo->ZReal,
                                                    DebugStatePurpose::Result_Add2,
                                                    combo->ZImag);
}

template <class SharkFloatParams>
__device__ void
UpdateD2(HpSharkNewtonResults<SharkFloatParams> *SharkRestrict combo)
{
    {
        using Hdr = typename SharkFloatParams::Float;
        const Hdr zr = ToNormalizedHDRFloat(combo->ZReal);
        const Hdr zi = ToNormalizedHDRFloat(combo->ZImag);
        const Hdr dzr = ToNormalizedHDRFloat(combo->DzdcReal);
        const Hdr dzi = ToNormalizedHDRFloat(combo->DzdcImag);
        Hdr dz2r = dzr * dzr - dzi * dzi;
        HdrReduce(dz2r);
        Hdr dz2i = Hdr{2.0f} * (dzr * dzi);
        HdrReduce(dz2i);
        Hdr zd2r = zr * combo->D2Real - zi * combo->D2Imag;
        HdrReduce(zd2r);
        Hdr zd2i = zr * combo->D2Imag + zi * combo->D2Real;
        HdrReduce(zd2i);
        Hdr sumr = dz2r + zd2r;
        HdrReduce(sumr);
        Hdr sumi = dz2i + zd2i;
        HdrReduce(sumi);
        combo->D2Real = Hdr{2.0f} * sumr;
        combo->D2Imag = Hdr{2.0f} * sumi;
    }
}

} // namespace OrbitArithmetic::NewtonDetail

template <class SharkFloatParams>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkNewtonSetupKernel(HpSharkNewtonWorkspace<SharkFloatParams> *SharkRestrict workspace,
                             uint64_t *SharkRestrict tempData)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo = nullptr;
    DebugState<SharkFloatParams> *SharkRestrict debugStates = nullptr;
    if constexpr (HpShark::DebugGlobalState) {
        debugCombo = reinterpret_cast<DebugGlobalCount<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalGlobalSyncSpace]);
        if (OrbitArithmetic::IsLeader(block))
            debugCombo->DebugMultiplyErase();
    }
    if constexpr (HpShark::DebugChecksums) {
        debugStates = reinterpret_cast<DebugState<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalChecksumsOffset]);
        EraseAllDebugStates(debugStates, grid, block);
    }

    using Workspace = HpSharkNewtonWorkspace<SharkFloatParams>;
    for (uint32_t stage = workspace->ActiveMinFusedStages; stage <= workspace->ActiveMaxFusedStages;
         ++stage) {
        const uint32_t activeN = 1u << stage;
        OrbitArithmetic::GenerateCachedPlan<SharkFloatParams>(
            grid, block, debugCombo, activeN, *workspace);
    }

    const uint32_t firstSlot = workspace->ActiveMinFusedStages - Workspace::MinFusedStages;
    const uint32_t activePlanMask = workspace->ActivePlanCacheEntryCount == 32u
                                        ? ~0u
                                        : (1u << workspace->ActivePlanCacheEntryCount) - 1u;
    const uint32_t fullPlanMask = activePlanMask << firstSlot;
    OrbitArithmetic::MattsCudaAssert(workspace->ValidPlanMask == fullPlanMask);
}

template <class SharkFloatParams>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkNewtonGpuLoop(HpSharkNewtonResults<SharkFloatParams> *SharkRestrict combo,
                         uint64_t *SharkRestrict tempData,
                         uint32_t sharedMemoryBytes)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();
    extern __shared__ __align__(16) uint64_t sharedData[];
    __shared__ uint64_t carryPrefixShared[2u * OrbitArithmetic::CarryPrefixMaxWarps];
    constexpr auto MatrixMode = OrbitArithmetic::NewtonDetail::TransformWidth;
    const uint32_t rootCacheOffsetWords =
        OrbitArithmetic::MatrixRootCacheOffsetForSharedMemory<MatrixMode>(sharedMemoryBytes);
    OrbitArithmetic::InitializeMatrixRootCache(block, sharedData, rootCacheOffsetWords);
    const bool leader = OrbitArithmetic::IsLeader(block);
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
        combo->Status = NewtonPlanStatus::Ready;
    }

    OrbitArithmetic::StoreReferenceDebugValueBatch<SharkFloatParams>(
        debugStates,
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
    if constexpr (!HpShark::NewtonExecution<SharkFloatParams>::Pipeline) {
        // Preserve the original publication order and single plan. The leader
        // can write the next plan immediately after the completed-step barrier.
        auto &slot = workspace.Iterations;
        for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
            if (leader)
                OrbitArithmetic::NewtonDetail::PrepareNewtonIteration<SharkFloatParams>(
                    slot, combo, block.dim_threads().x);
            grid.sync();
            if (combo->Status != NewtonPlanStatus::Ready)
                break;

            if (leader)
                OrbitArithmetic::NewtonDetail::UpdateD2<SharkFloatParams>(combo);
            OrbitArithmetic::NewtonDetail::ExecuteNewtonIteration<SharkFloatParams>(slot,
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
        // output. First steps and nonmatrix transitions keep the preparation barrier.
        const auto prepare = [&](HpSharkNewtonIterationSlot<SharkFloatParams> &slot,
                                 uint64_t iteration) {
            OrbitArithmetic::NewtonDetail::PrepareNewtonIteration<SharkFloatParams>(
                slot, combo, block.dim_threads().x);
            slot.Status = combo->Status;
        };
        bool prepared = false;
        for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
            auto &current = (iteration & 1u) ? workspace.Iterations.Odd : workspace.Iterations.Even;
            if (!prepared) {
                if (leader)
                    prepare(current, iteration);
                grid.sync();
            }
            if (current.Status != NewtonPlanStatus::Ready)
                break;

            if (leader)
                OrbitArithmetic::NewtonDetail::UpdateD2<SharkFloatParams>(combo);

            const auto &plan = current.Plan;
            prepared = !HpShark::DebugChecksums &&
                       plan.Kind == static_cast<uint32_t>(HpSharkNewtonIterationKind::Ntt) &&
                       plan.ActiveN > 1024u && workspace.Plans[plan.PlanSlot].b == 16 &&
                       iteration + 1u < combo->MaxRuntimeIters;
            OrbitArithmetic::NewtonDetail::ExecuteNewtonIteration<SharkFloatParams>(current,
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

    OrbitArithmetic::StoreReferenceDebugValueBatch<SharkFloatParams>(
        debugStates,
        grid,
        block,
        DebugStatePurpose::ReferenceExitZReal,
        combo->ZReal,
        DebugStatePurpose::ReferenceExitZImag,
        combo->ZImag);
}

namespace NewtonLaunchDetail {

inline void
CheckCuda(cudaError_t result, const char *SharkRestrict operation)
{
    if (result == cudaSuccess)
        return;
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(result);
    throw FractalSharkSeriousException(message.str());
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
            << " | blocks=" << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock;
    throw FractalSharkSeriousException(message.str());
}

} // namespace NewtonLaunchDetail

template <class SharkFloatParams>
void
ComputeHpSharkNewtonSetup(const HpShark::LaunchParams &launchParams,
                          cudaStream_t &stream,
                          void *kernelArgs[])
{
    constexpr auto SharedMemSize = 0u;
    const cudaError_t attribute = cudaFuncSetAttribute(HpSharkNewtonSetupKernel<SharkFloatParams>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       SharedMemSize);
    NewtonLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkNewtonSetupKernel)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result =
            config.compute(reinterpret_cast<const void *>(HpSharkNewtonSetupKernel<SharkFloatParams>),
                           SharedMemSize,
                           resolved);
        NewtonLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkNewtonSetupKernel)");
    }

    const cudaError_t launch =
        cudaLaunchCooperativeKernel(reinterpret_cast<void *>(HpSharkNewtonSetupKernel<SharkFloatParams>),
                                    dim3(resolved.NumBlocks),
                                    dim3(resolved.ThreadsPerBlock),
                                    kernelArgs,
                                    SharedMemSize,
                                    stream);
    NewtonLaunchDetail::CheckLaunch(launch, "HpSharkNewtonSetupKernel", resolved);
    const cudaError_t immediate = cudaGetLastError();
    NewtonLaunchDetail::CheckCuda(immediate, "cudaGetLastError() after HpSharkNewtonSetupKernel launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    NewtonLaunchDetail::CheckCuda(synchronized,
                                  "cudaDeviceSynchronize() after HpSharkNewtonSetupKernel");
}

template <class SharkFloatParams>
void
ComputeHpSharkNewtonGpuLoop(const HpShark::LaunchParams &launchParams,
                            cudaStream_t &stream,
                            void *kernelArgs[])
{
    int device = 0;
    const cudaError_t getDevice = cudaGetDevice(&device);
    NewtonLaunchDetail::CheckCuda(getDevice, "cudaGetDevice for HpSharkNewtonGpuLoop");

    cudaFuncAttributes functionAttributes{};
    const cudaError_t getFunctionAttributes =
        cudaFuncGetAttributes(&functionAttributes, HpSharkNewtonGpuLoop<SharkFloatParams>);
    NewtonLaunchDetail::CheckCuda(getFunctionAttributes, "cudaFuncGetAttributes(HpSharkNewtonGpuLoop)");

    int maxSharedMemory = 0;
    const cudaError_t getSharedBlockLimit =
        cudaDeviceGetAttribute(&maxSharedMemory, cudaDevAttrMaxSharedMemoryPerBlock, device);
    NewtonLaunchDetail::CheckCuda(getSharedBlockLimit,
                                  "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlock)");
    int maxOptinSharedMemory = 0;
    const cudaError_t getOptinSharedLimit =
        cudaDeviceGetAttribute(&maxOptinSharedMemory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    NewtonLaunchDetail::CheckCuda(getOptinSharedLimit,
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
        message << "HpSharkNewtonGpuLoop requires at least " << (staticSharedMemory + SharedMemory48KiB)
                << " bytes of shared memory including " << staticSharedMemory
                << " bytes of static storage, but device " << device << " supports at most "
                << maxSharedMemoryPerBlock << " bytes";
        throw FractalSharkSeriousException(message.str());
    }

    const cudaError_t attribute = cudaFuncSetAttribute(HpSharkNewtonGpuLoop<SharkFloatParams>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       sharedMemoryBytes);
    NewtonLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkNewtonGpuLoop)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result =
            config.compute(reinterpret_cast<const void *>(HpSharkNewtonGpuLoop<SharkFloatParams>),
                           sharedMemoryBytes,
                           resolved);
        NewtonLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkNewtonGpuLoop)");
    } else {
        int maxThreadsPerBlock = 0;
        const cudaError_t getLimit =
            cudaDeviceGetAttribute(&maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, device);
        NewtonLaunchDetail::CheckCuda(getLimit, "cudaDeviceGetAttribute(cudaDevAttrMaxThreadsPerBlock)");

        if (resolved.NumBlocks < 1 || resolved.ThreadsPerBlock < 32 ||
            (resolved.ThreadsPerBlock & 31) != 0 || resolved.ThreadsPerBlock > maxThreadsPerBlock) {
            std::ostringstream message;
            message << "Invalid explicit HpSharkNewtonGpuLoop launch shape: blocks="
                    << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock
                    << " (threads must be a warp multiple from 32 through the device maximum of "
                    << maxThreadsPerBlock << ")";
            throw FractalSharkSeriousException(message.str());
        }
    }

    kernelArgs[2] = &sharedMemoryBytes;
    const cudaError_t launch =
        cudaLaunchCooperativeKernel(reinterpret_cast<void *>(HpSharkNewtonGpuLoop<SharkFloatParams>),
                                    dim3(resolved.NumBlocks),
                                    dim3(resolved.ThreadsPerBlock),
                                    kernelArgs,
                                    sharedMemoryBytes,
                                    stream);
    NewtonLaunchDetail::CheckLaunch(launch, "HpSharkNewtonGpuLoop", resolved);
    const cudaError_t immediate = cudaGetLastError();
    NewtonLaunchDetail::CheckCuda(immediate, "cudaGetLastError() after HpSharkNewtonGpuLoop launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    NewtonLaunchDetail::CheckCuda(synchronized, "cudaDeviceSynchronize() after HpSharkNewtonGpuLoop");
}
