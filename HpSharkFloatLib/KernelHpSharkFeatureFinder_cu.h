#include "FeatureFinderObservations.h"
#include "FeatureFinderTransform_cu.h"
#include "KernelHpSharkFeatureFinder.h"

// Iteration planning and execution for z, dz/dc and the HDR curvature recurrence.
namespace HpShark::NTT::FeatureFinderDetail {

template <class SharkFloatParams>
static __device__ __noinline__ void
ExecuteFeatureFinderMatrixIteration(const HpSharkFeatureFinderIterationPlan &iterationPlan,
                                    cooperative_groups::grid_group &grid,
                                    cooperative_groups::thread_block &block,
                                    uint64_t *SharkRestrict sharedData,
                                    uint32_t sharedMemoryBytes,
                                    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                    DebugState<SharkFloatParams> *SharkRestrict debugStates,
                                    uint64_t *SharkRestrict carryPrefixShared,
                                    HpSharkFeatureFinderResults<SharkFloatParams> *SharkRestrict combo,
                                    const HpShark::NTT::Plan &plan,
                                    HpShark::NTT::RootTables &roots)
{
    auto &workspace = *combo->Workspace;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;

    {
        MatrixFeatureFinderNtt<SharkFloatParams>(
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
            (workspace.ActiveMaxCarryPrefixParts *
                 sizeof(HpSharkFeatureFinderPackedCarryPrefixDescriptor) +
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
            (flags & HpSharkFeatureFinderPlanRealLinear) != 0u ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.RealLinearBitOffset,
            nullptr,
            tempRealDigits,
            tempRealControl,
            workspace.ImagOutput,
            iterationPlan.ImagCoefficientCount,
            iterationPlan.ImagProductBitOffset,
            (flags & HpSharkFeatureFinderPlanImagLinear) != 0u ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.ImagLinearBitOffset,
            nullptr,
            tempImagDigits,
            tempImagControl,
            workspace.DzdcRealOutput,
            iterationPlan.DzdcRealCoefficientCount,
            iterationPlan.DzdcRealProductBitOffset,
            (flags & HpSharkFeatureFinderPlanDzdcOne) != 0u ? &combo->One : nullptr,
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
PrepareFeatureFinderIteration(HpSharkFeatureFinderIterationPlan &iterationPlan,
                              HpSharkFeatureFinderResults<SharkFloatParams> *SharkRestrict combo,
                              uint32_t blockSize)
{
    auto &workspace = *combo->Workspace;
    const auto &basePlan = workspace.Plans[0];
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t ignoredPrecisionBits = workspace.IgnoredPrecisionBits;
    const uint32_t bitsPerCoefficient = static_cast<uint32_t>(basePlan.b);

    iterationPlan = {};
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
        HpShark::RefOrbitArithmetic::MattsCudaAssert(derivativeProductExponent64 >= INT32_MIN &&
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
        flags |= HpSharkFeatureFinderPlanRealProduct;
    if (!imagProductTerm.IsZero)
        flags |= HpSharkFeatureFinderPlanImagProduct;
    if (!dzdcP1Term.IsZero)
        flags |= HpSharkFeatureFinderPlanDzdcP1;
    if (!dzdcP2Term.IsZero)
        flags |= HpSharkFeatureFinderPlanDzdcP2;
    if (!dzdcP3Term.IsZero)
        flags |= HpSharkFeatureFinderPlanDzdcP3;
    if (!dzdcOneTerm.IsZero)
        flags |= HpSharkFeatureFinderPlanDzdcOne;
    if (!realConstantTerm.IsZero)
        flags |= HpSharkFeatureFinderPlanRealLinear;
    if (!imagConstantTerm.IsZero)
        flags |= HpSharkFeatureFinderPlanImagLinear;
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
        iterationPlan.Kind =
            static_cast<uint32_t>(hasLinearTerm ? HpSharkFeatureFinderIterationKind::LinearOnly
                                                : HpSharkFeatureFinderIterationKind::Zero);
        iterationPlan.LimbCount = hasLinearTerm ? SharkFloatParams::GlobalNumUint32 + 2u : 0u;
        return;
    }

    const uint64_t requiredN = CeilPowerOfTwo(requiredCoefficients);
    if (requiredN > workspace.ActiveMaxFusedN) {
        combo->Status = FeatureFinderPlanStatus::Coefficients;
        return;
    }

    using Workspace = HpSharkFeatureFinderWorkspace<SharkFloatParams>;
    const uint32_t activeN = requiredN < workspace.ActiveMinFusedN ? workspace.ActiveMinFusedN
                                                                   : static_cast<uint32_t>(requiredN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(activeN >= workspace.ActiveMinFusedN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(requiredCoefficients <= activeN);
    const uint32_t planSlot = CountTrailingZeros(activeN) - Workspace::MinFusedStages;
    if (planSlot >= Workspace::PlanCacheEntryCount ||
        (workspace.ValidPlanMask & (1u << planSlot)) == 0u) {
        combo->Status = FeatureFinderPlanStatus::MissingPlan;
        return;
    }
    HpShark::RefOrbitArithmetic::MattsCudaAssert(static_cast<uint32_t>(workspace.Plans[planSlot].N) ==
                                                 activeN);

    const uint64_t linearBits =
        static_cast<uint64_t>(SharkFloatParams::GlobalNumUint32) * 32ull - ignoredPrecisionBits;
    uint64_t outputBits =
        iterationPlan.RealProductBitOffset + realRequiredCoefficients * bitsPerCoefficient;
    const uint64_t realLinearBits =
        iterationPlan.RealLinearBitOffset +
        ((flags & HpSharkFeatureFinderPlanRealLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > realLinearBits ? outputBits : realLinearBits;
    const uint64_t imagProductBits =
        iterationPlan.ImagProductBitOffset + imagRequiredCoefficients * bitsPerCoefficient;
    const uint64_t imagLinearBits =
        iterationPlan.ImagLinearBitOffset +
        ((flags & HpSharkFeatureFinderPlanImagLinear) != 0u ? linearBits : 0ull);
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
            ((flags & HpSharkFeatureFinderPlanDzdcOne) != 0u ? linearBits : 0ull);
        outputBits = outputBits > dzdcRealProductBits ? outputBits : dzdcRealProductBits;
        outputBits = outputBits > dzdcRealLinearBits ? outputBits : dzdcRealLinearBits;
        const uint64_t dzdcImagProductBits =
            iterationPlan.DzdcImagProductBitOffset + derivativeRequiredCoefficients * bitsPerCoefficient;
        outputBits = outputBits > dzdcImagProductBits ? outputBits : dzdcImagProductBits;
    }

    const uint64_t limbCount64 = (outputBits + 31ull) / 32ull + 2ull;
    if (limbCount64 > workspace.ActiveMaxFusedLimbs ||
        !CarryPrefixLookbackTokensFit(static_cast<uint32_t>(limbCount64), blockSize)) {
        combo->Status = limbCount64 > workspace.ActiveMaxFusedLimbs
                            ? FeatureFinderPlanStatus::Limbs
                            : FeatureFinderPlanStatus::CarryTokens;
        return;
    }

    iterationPlan.Kind = static_cast<uint32_t>(HpSharkFeatureFinderIterationKind::Ntt);
    iterationPlan.PlanSlot = planSlot;
    iterationPlan.ActiveN = activeN;
    iterationPlan.LimbCount = static_cast<uint32_t>(limbCount64);
    iterationPlan.ZRealCoefficientShift = static_cast<uint32_t>(stateRealCoefficientShift);
    iterationPlan.ZImagCoefficientShift = static_cast<uint32_t>(stateImagCoefficientShift);
    iterationPlan.DzdcRealCoefficientShift = static_cast<uint32_t>(derivativeRealCoefficientShift);
    iterationPlan.DzdcImagCoefficientShift = static_cast<uint32_t>(derivativeImagCoefficientShift);
    iterationPlan.ZRealResidualBitShift = static_cast<uint32_t>(stateRealResidualBitShift);
    iterationPlan.ZImagResidualBitShift = static_cast<uint32_t>(stateImagResidualBitShift);
    iterationPlan.DzdcRealResidualBitShift = static_cast<uint32_t>(derivativeRealResidualBitShift);
    iterationPlan.DzdcImagResidualBitShift = static_cast<uint32_t>(derivativeImagResidualBitShift);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(realRequiredCoefficients <= activeN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(imagRequiredCoefficients <= activeN);
    iterationPlan.RealCoefficientCount =
        realProductTerm.IsZero ? 0u : static_cast<uint32_t>(realRequiredCoefficients);
    iterationPlan.ImagCoefficientCount =
        imagProductTerm.IsZero ? 0u : static_cast<uint32_t>(imagRequiredCoefficients);
    {
        HpShark::RefOrbitArithmetic::MattsCudaAssert(derivativeRequiredCoefficients <= activeN);
        const uint32_t derivativeCoefficientCount =
            dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
                ? 0u
                : static_cast<uint32_t>(derivativeRequiredCoefficients);
        iterationPlan.DzdcRealCoefficientCount = derivativeCoefficientCount;
        iterationPlan.DzdcImagCoefficientCount = derivativeCoefficientCount;
    }
}

template <class SharkFloatParams>
__device__ void
ExecuteFeatureFinderIteration(const HpSharkFeatureFinderIterationPlan &iterationPlan,
                              cooperative_groups::grid_group &grid,
                              cooperative_groups::thread_block &block,
                              uint64_t *SharkRestrict sharedData,
                              uint32_t sharedMemoryBytes,
                              DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                              DebugState<SharkFloatParams> *SharkRestrict debugStates,
                              uint64_t *SharkRestrict carryPrefixShared,
                              HpSharkFeatureFinderResults<SharkFloatParams> *SharkRestrict combo)
{
    auto &workspace = *combo->Workspace;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t flags = iterationPlan.Flags;
    const uint32_t dzdcProductMask = flags & HpSharkFeatureFinderPlanDzdcProductMask;
    const auto hasFlag = [flags](uint32_t flag) { return (flags & flag) != 0u; };
    const auto kind = static_cast<HpSharkFeatureFinderIterationKind>(iterationPlan.Kind);

    if (kind == HpSharkFeatureFinderIterationKind::Zero) {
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
        reinterpret_cast<HpSharkFeatureFinderPackedCarryPrefixDescriptor *>(workspace.ZReal);

    if (kind == HpSharkFeatureFinderIterationKind::LinearOnly) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        GatherLinearToSignedLimbsBatch<SharkFloatParams>(
            grid,
            block,
            hasFlag(HpSharkFeatureFinderPlanRealLinear) ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            workspace.RealLimbs,
            hasFlag(HpSharkFeatureFinderPlanImagLinear) ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            workspace.ImagLimbs,
            hasFlag(HpSharkFeatureFinderPlanDzdcOne) ? &combo->One : nullptr,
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

    HpShark::RefOrbitArithmetic::MattsCudaAssert(kind == HpSharkFeatureFinderIterationKind::Ntt);
    const uint32_t activeN = iterationPlan.ActiveN;
    HpShark::RefOrbitArithmetic::MattsCudaAssert(
        iterationPlan.PlanSlot < HpSharkFeatureFinderWorkspace<SharkFloatParams>::PlanCacheEntryCount);
    const auto &plan = workspace.Plans[iterationPlan.PlanSlot];
    HpShark::NTT::RootTables &roots = workspace.PlanRoots[iterationPlan.PlanSlot];
    HpShark::RefOrbitArithmetic::MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);
    HpShark::RefOrbitArithmetic::MattsCudaAssert(static_cast<uint32_t>(roots.N) == activeN);

    if constexpr (!HpShark::DebugChecksums) {
        if (activeN > 1024u && plan.b == 16) {
            ExecuteFeatureFinderMatrixIteration<SharkFloatParams>(iterationPlan,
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
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkFeatureFinderPackedCarryPrefixDescriptor) +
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
        ForwardDIFLargeStages<SharkFloatParams, Multiway::FourWay>(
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
                                                         hasFlag(HpSharkFeatureFinderPlanRealProduct),
                                                         hasFlag(HpSharkFeatureFinderPlanImagProduct),
                                                         dzdcProductMask);

        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        InverseDITLargeStages<SharkFloatParams, Multiway::FourWay>(sharedData,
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
                hasFlag(HpSharkFeatureFinderPlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.RealLinearBitOffset,
                nullptr,
                tempRealDigits,
                tempRealControl,
                workspace.ImagOutput,
                iterationPlan.ImagCoefficientCount,
                iterationPlan.ImagProductBitOffset,
                hasFlag(HpSharkFeatureFinderPlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.ImagLinearBitOffset,
                nullptr,
                tempImagDigits,
                tempImagControl,
                workspace.DzdcRealOutput,
                iterationPlan.DzdcRealCoefficientCount,
                iterationPlan.DzdcRealProductBitOffset,
                hasFlag(HpSharkFeatureFinderPlanDzdcOne) ? &combo->One : nullptr,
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
                hasFlag(HpSharkFeatureFinderPlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.RealLinearBitOffset,
                workspace.RealLimbs,
                workspace.ImagOutput,
                iterationPlan.ImagCoefficientCount,
                iterationPlan.ImagProductBitOffset,
                hasFlag(HpSharkFeatureFinderPlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                iterationPlan.ImagLinearBitOffset,
                workspace.ImagLimbs,
                workspace.DzdcRealOutput,
                iterationPlan.DzdcRealCoefficientCount,
                iterationPlan.DzdcRealProductBitOffset,
                hasFlag(HpSharkFeatureFinderPlanDzdcOne) ? &combo->One : nullptr,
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
                                       hasFlag(HpSharkFeatureFinderPlanRealProduct),
                                       hasFlag(HpSharkFeatureFinderPlanImagProduct),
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
                    hasFlag(HpSharkFeatureFinderPlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkFeatureFinderPlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    tempImagDigits,
                    tempImagControl,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkFeatureFinderPlanDzdcOne) ? &combo->One : nullptr,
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
                    hasFlag(HpSharkFeatureFinderPlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    DebugStatePurpose::UnpackXX,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkFeatureFinderPlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    DebugStatePurpose::UnpackYY,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkFeatureFinderPlanDzdcOne) ? &combo->One : nullptr,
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

} // namespace HpShark::NTT::FeatureFinderDetail

namespace HpShark::NTT {

template <class SharkFloatParams>
__global__ void
__maxnreg__(HpShark::RegisterLimit) HpSharkFeatureFinderSetupKernel(
    HpSharkFeatureFinderWorkspace<SharkFloatParams> *SharkRestrict workspace,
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

    using Workspace = HpSharkFeatureFinderWorkspace<SharkFloatParams>;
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

template <class SharkFloatParams, class... Windows>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkFeatureFinderGpuLoop(HpSharkFeatureFinderResults<SharkFloatParams> *SharkRestrict combo,
                                uint64_t *SharkRestrict tempData,
                                uint32_t sharedMemoryBytes,
                                Windows... windows)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    extern __shared__ __align__(16) uint64_t sharedData[];
    __shared__ uint64_t carryPrefixShared[2u * CarryPrefixMaxWarps];
    constexpr auto MatrixMode = FeatureFinderDetail::TransformWidth;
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
        combo->Status = FeatureFinderPlanStatus::Ready;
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
    // All four streams must be normalized before the leader plans the next
    // derivative step. A failed plan breaks before either recurrence commits.
    auto &plan = workspace.Iteration;
    for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
        if (leader)
            FeatureFinderDetail::PrepareFeatureFinderIteration<SharkFloatParams>(
                plan, combo, block.dim_threads().x);
        grid.sync();
        if (combo->Status != FeatureFinderPlanStatus::Ready)
            break;

        if (leader)
            HpShark::RefOrbitArithmetic::UpdateD2<SharkFloatParams>(combo);
        FeatureFinderDetail::ExecuteFeatureFinderIteration<SharkFloatParams>(plan,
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
        if constexpr (sizeof...(Windows) != 0) {
            if ((HpShark::RefOrbitArithmetic::ObserveFeatureFinder(
                     *combo, uint32_t(iteration), windows) ||
                 ...))
                break;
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

namespace FeatureFinderLaunchDetail {

inline void
CheckCuda(cudaError_t result, const char *SharkRestrict operation)
{
    if (result == cudaSuccess)
        return;
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(result);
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
            << " | blocks=" << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock;
    throw FractalShark::FractalSharkSeriousException(message.str());
}

} // namespace FeatureFinderLaunchDetail

template <class SharkFloatParams>
void
ComputeHpSharkFeatureFinderSetup(const HpShark::LaunchParams &launchParams,
                                 cudaStream_t &stream,
                                 void *kernelArgs[])
{
    constexpr auto SharedMemSize = 0u;
    const cudaError_t attribute = cudaFuncSetAttribute(HpSharkFeatureFinderSetupKernel<SharkFloatParams>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       SharedMemSize);
    FeatureFinderLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkNewtonSetupKernel)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result = config.compute(
            reinterpret_cast<const void *>(HpSharkFeatureFinderSetupKernel<SharkFloatParams>),
            SharedMemSize,
            resolved);
        FeatureFinderLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkNewtonSetupKernel)");
    }

    const cudaError_t launch = cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(HpSharkFeatureFinderSetupKernel<SharkFloatParams>),
        dim3(resolved.NumBlocks),
        dim3(resolved.ThreadsPerBlock),
        kernelArgs,
        SharedMemSize,
        stream);
    FeatureFinderLaunchDetail::CheckLaunch(launch, "HpSharkNewtonSetupKernel", resolved);
    const cudaError_t immediate = cudaGetLastError();
    FeatureFinderLaunchDetail::CheckCuda(immediate,
                                         "cudaGetLastError() after HpSharkNewtonSetupKernel launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    FeatureFinderLaunchDetail::CheckCuda(synchronized,
                                         "cudaDeviceSynchronize() after HpSharkNewtonSetupKernel");
}

template <class SharkFloatParams, class... Windows>
void
ComputeHpSharkFeatureFinderGpuLoop(const HpShark::LaunchParams &launchParams,
                                   cudaStream_t &stream,
                                   void *kernelArgs[])
{
    int device = 0;
    const cudaError_t getDevice = cudaGetDevice(&device);
    FeatureFinderLaunchDetail::CheckCuda(getDevice, "cudaGetDevice for HpSharkNewtonGpuLoop");

    cudaFuncAttributes functionAttributes{};
    const cudaError_t getFunctionAttributes = cudaFuncGetAttributes(
        &functionAttributes, HpSharkFeatureFinderGpuLoop<SharkFloatParams, Windows...>);
    FeatureFinderLaunchDetail::CheckCuda(getFunctionAttributes,
                                         "cudaFuncGetAttributes(HpSharkNewtonGpuLoop)");

    int maxSharedMemory = 0;
    const cudaError_t getSharedBlockLimit =
        cudaDeviceGetAttribute(&maxSharedMemory, cudaDevAttrMaxSharedMemoryPerBlock, device);
    FeatureFinderLaunchDetail::CheckCuda(getSharedBlockLimit,
                                         "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlock)");
    int maxOptinSharedMemory = 0;
    const cudaError_t getOptinSharedLimit =
        cudaDeviceGetAttribute(&maxOptinSharedMemory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    FeatureFinderLaunchDetail::CheckCuda(
        getOptinSharedLimit, "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin)");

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
        throw FractalShark::FractalSharkSeriousException(message.str());
    }

    const cudaError_t attribute =
        cudaFuncSetAttribute(HpSharkFeatureFinderGpuLoop<SharkFloatParams, Windows...>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             sharedMemoryBytes);
    FeatureFinderLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkNewtonGpuLoop)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result = config.compute(
            reinterpret_cast<const void *>(HpSharkFeatureFinderGpuLoop<SharkFloatParams, Windows...>),
            sharedMemoryBytes,
            resolved);
        FeatureFinderLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkNewtonGpuLoop)");
    } else {
        int maxThreadsPerBlock = 0;
        const cudaError_t getLimit =
            cudaDeviceGetAttribute(&maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, device);
        FeatureFinderLaunchDetail::CheckCuda(getLimit,
                                             "cudaDeviceGetAttribute(cudaDevAttrMaxThreadsPerBlock)");

        if (resolved.NumBlocks < 1 || resolved.ThreadsPerBlock < 32 ||
            (resolved.ThreadsPerBlock & 31) != 0 || resolved.ThreadsPerBlock > maxThreadsPerBlock) {
            std::ostringstream message;
            message << "Invalid explicit HpSharkNewtonGpuLoop launch shape: blocks="
                    << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock
                    << " (threads must be a warp multiple from 32 through the device maximum of "
                    << maxThreadsPerBlock << ")";
            throw FractalShark::FractalSharkSeriousException(message.str());
        }
    }

    kernelArgs[2] = &sharedMemoryBytes;
    const cudaError_t launch = cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(HpSharkFeatureFinderGpuLoop<SharkFloatParams, Windows...>),
        dim3(resolved.NumBlocks),
        dim3(resolved.ThreadsPerBlock),
        kernelArgs,
        sharedMemoryBytes,
        stream);
    FeatureFinderLaunchDetail::CheckLaunch(launch, "HpSharkNewtonGpuLoop", resolved);
    const cudaError_t immediate = cudaGetLastError();
    FeatureFinderLaunchDetail::CheckCuda(immediate,
                                         "cudaGetLastError() after HpSharkNewtonGpuLoop launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    FeatureFinderLaunchDetail::CheckCuda(synchronized,
                                         "cudaDeviceSynchronize() after HpSharkNewtonGpuLoop");
}

} // namespace HpShark::NTT
