#include "GpuPrecisionDispatch.h"
#include "HighPrecision.h"
#include "KernelInvoke.h"
#include "KernelInvokeReferenceSetup.h"
#include "RefOrbitCalc.h"
#include "RenderTestSupport.h"
#include "TestFramework.h"

#include <fstream>
#include <vector>

TEST(GpuPrecision_StorageAndEffectiveLimits)
{
    ASSERT_EQ(BitsToSupportedLimbCount(UINT64_MAX), MaxSupportedLimbCount);
    ASSERT_FALSE(IsSupportedLimbCount(0));
    ASSERT_FALSE(IsSupportedLimbCount(MinSupportedLimbCount / 2));
    for (uint32_t storage = MinSupportedLimbCount; storage <= MaxSupportedLimbCount; storage *= 2) {
        // Guard against promoting just one benchmark instantiation. Shape
        // eligibility belongs to the plan, never to a view or a typedef.
        const auto regular = []<class P> {
            static_assert(P::EnablePeriodicity);
            static_assert(std::is_same_v<HpSharkIterationSlot<P>, HpSharkRenderSlot>);
            static_assert(sizeof(HpSharkReferenceWorkspace<P>::Iterations) ==
                          2 * sizeof(HpSharkRenderSlot));
            static_assert(HpShark::ReferencePacking<P>::MinimumLength ==
                          HpSharkReferenceWorkspace<P>::MinFusedN);
            constexpr auto length = HpShark::ReferencePacking<P>::MinimumLength;
            // The signed matrix encoding is available at these lengths.
            // The packing guard excludes single-block centers at launch.
            constexpr bool signedMatrix = length > 1024u && length <= 32768u;
            static_assert(HpShark::ReferencePacking<P>::WideThreshold ==
                          HpShark::TwoWayMatrix::SingleBlockLimit);
            static_assert((length > HpShark::ReferencePacking<P>::WideThreshold) == (length >= 4096u));
            static_assert(HpShark::ReferencePacking<P>::Balanced == signedMatrix);
            if constexpr (signedMatrix) {
                static_assert(HpShark::ReferencePacking<P>::DigitBits == 25u);
                static_assert(HpShark::ReferencePacking<P>::MaxDigits == 16383u);
            }
        };
        DispatchByLimbCount<SharkParamsBaseFamily>(storage, regular);
        DispatchByLimbCount<SharkParamsDblFamily>(storage, regular);
        DispatchByLimbCount<SharkParamsDbfFamily>(storage, regular);
        DispatchByLimbCount<SharkParamsNRFamily>(storage, []<class P> {
            static_assert(P::EnableNewtonRaphson);
            static_assert(sizeof(HpSharkNewtonWorkspace<P>::Iteration) ==
                          sizeof(HpSharkNewtonIterationPlan));
        });
        ASSERT_TRUE(IsSupportedLimbCount(storage));
        ASSERT_FALSE(IsSupportedLimbCount(storage + 1));
        ASSERT_EQ(GetReferenceEffectivePrecisionLimbs(0, storage), MinimumEffectiveLimbs(storage));
        ASSERT_EQ(GetReferenceEffectivePrecisionLimbs(UINT64_MAX, storage), storage);
    }
}

TEST(RefOrbitPrecisionOverride_GpuWidthAndFallback)
{
    constexpr uint64_t limbBits = 32;
    constexpr auto minimumBucketBits = MinSupportedLimbCount * limbBits;
    constexpr auto maximumBits = MaxSupportedLimbCount * limbBits;
    const auto bucket = BitsToSupportedLimbCount(214);
    ASSERT_EQ(bucket, MinSupportedLimbCount);
    ASSERT_EQ(GetReferenceEffectivePrecisionLimbs((214 + limbBits - 1) / limbBits, bucket),
              MinSupportedLimbCount / 2 + 1);
    ASSERT_EQ(BitsToSupportedLimbCount(minimumBucketBits), MinSupportedLimbCount);
    ASSERT_EQ(BitsToSupportedLimbCount(minimumBucketBits + 1), 2 * MinSupportedLimbCount);
    ASSERT_EQ(GetReferenceEffectivePrecisionLimbs(MaxSupportedLimbCount, MaxSupportedLimbCount),
              MaxSupportedLimbCount);
    ASSERT_TRUE(
        RefOrbitCalc::ResolvePrecisionOverrideBackend(RefOrbitCalc::PerturbationAlg::GPU, maximumBits) ==
        RefOrbitCalc::PerturbationAlg::GPU);
    ASSERT_TRUE(RefOrbitCalc::ResolvePrecisionOverrideBackend(RefOrbitCalc::PerturbationAlg::GPU,
                                                              maximumBits + 1) ==
                RefOrbitCalc::PerturbationAlg::MTPeriodicity3);
}

namespace {
void
CheckReferenceOutsidePreparedRange()
{
    using Params = SharkParamsBaseFamily::P1;
    using Workspace = HpSharkReferenceWorkspace<Params>;
    const HighPrecision cx{"0.25"};
    HighPrecision cy{"1"};
    // The nonzero imaginary term forces a larger convolution than the only prepared plan.
    constexpr mp_bitcnt_t AlignmentGap = 65'536;
    mpf_div_2exp(cy.backend(), cy.backend(), AlignmentGap);
    HpSharkFloat<Params> x;
    HpSharkFloat<Params> y;
    x.MpfToHpGpu(cx.backend(), InjectNoiseInLowOrder::Disable);
    y.MpfToHpGpu(cy.backend(), InjectNoiseInLowOrder::Disable);

    const HpShark::LaunchParams launch{0, 0};
    const auto prepared = HpShark::PrepareHpSharkReferenceTables<Params>(
        launch, x, y, Params::GlobalNumUint32, Workspace::MinFusedStages, Workspace::MinFusedStages);
    HpShark::GpuOrbitSession<Params> session(
        launch, typename Params::Float{1e-30}, x, y, *prepared, nullptr);
    session.InvokeChunk(1);

    const auto &result = session.GetResults();
    ASSERT_TRUE(result.PeriodicityStatus == PeriodicityResult::Unknown);
    ASSERT_EQ(result.OutputIterCount, uint64_t{0});
}

template <class Family>
void
CheckReferenceBucket(uint32_t limbs, const std::string &caseId)
{
    RenderTests::ScopedDirectory directory{caseId};
    DispatchByLimbCount<Family>(limbs, [&]<class Params> {
        const HighPrecision cx{"0.125"};
        const HighPrecision cy{"0.25"};
        HpShark::GpuOrbitSession<Params> session{HpShark::LaunchParams{0, 0},
                                                 typename Params::Float{1e-30},
                                                 cx.backend(),
                                                 cy.backend(),
                                                 GetReferenceEffectivePrecisionLimbs(limbs, limbs),
                                                 nullptr};
        session.InvokeChunk(8);
        const auto &results = session.GetResults();
        ASSERT_EQ(results.OutputIterCount, uint64_t{8});
        ASSERT_TRUE(results.PeriodicityStatus == PeriodicityResult::Continue);
        std::string canonical;
        for (uint64_t i = 0; i < results.OutputIterCount; ++i) {
            canonical += HdrToString<true>(results.OutputIters[i].x) + "\n";
            canonical += HdrToString<true>(results.OutputIters[i].y) + "\n";
        }
        std::ofstream output("reference.txt");
        output << canonical;
        ASSERT_TRUE(output.good());
        const std::vector<uint8_t> bytes(canonical.begin(), canonical.end());
        RenderTests::CheckChecksum(caseId, bytes);
        // These short dyadic iterates fit even the smallest active width.
        // Exercise both sides of the unshifted support boundary and
        // compare every published sample to the full-width golden path.
        // The centered bound can be tighter than the transform half-length.
        // Reserve a column for the final carry before converting to words.
        constexpr auto maxDigits = HpShark::ReferencePacking<Params>::MaxDigits;
        const auto room = static_cast<uint32_t>(maxDigits < limbs ? maxDigits : limbs);
        const auto edge = HpShark::ReferencePacking<Params>::DigitBits *
                          (room - static_cast<uint32_t>(HpShark::ReferencePacking<Params>::Balanced)) /
                          32u;
        for (const auto active : {MinimumEffectiveLimbs(limbs), edge, edge + 1u}) {
            HpShark::GpuOrbitSession<Params> candidate{HpShark::LaunchParams{0, 0},
                                                       typename Params::Float{1e-30},
                                                       cx.backend(),
                                                       cy.backend(),
                                                       active,
                                                       nullptr};
            uint64_t offset = 0;
            for (const auto count : {3u, 5u}) {
                candidate.InvokeRenderChunk(count);
                const auto &actual = candidate.GetResults();
                ASSERT_TRUE(actual.PeriodicityStatus == results.PeriodicityStatus);
                ASSERT_EQ(actual.OutputIterCount, static_cast<uint64_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    ASSERT_TRUE(actual.OutputIters[i].x == results.OutputIters[offset + i].x);
                    ASSERT_TRUE(actual.OutputIters[i].y == results.OutputIters[offset + i].y);
                }
                offset += count;
            }
        }
    });
}

template <class Family>
void
CheckReferencePeriodicityNormalization(bool splitChunks)
{
    DispatchByLimbCount<Family>(MinSupportedLimbCount, [&]<class Params> {
        // All values are exact dyadics in every output family. At z1=c, the strict
        // comparison is equality and must continue. At z2=33/64, d2=7/4 gives
        // threshold 21/32. Its product mantissa needs normalization before comparison.
        const HighPrecision cx{"0.375"};
        const HighPrecision cy{"0"};
        HpShark::GpuOrbitSession<Params> session{
            HpShark::LaunchParams{0, 0},
            typename Params::Float{0.1875},
            cx.backend(),
            cy.backend(),
            GetReferenceEffectivePrecisionLimbs(MinSupportedLimbCount, MinSupportedLimbCount),
            nullptr};
        if (splitChunks) {
            session.InvokeChunk(1);
            const auto &first = session.GetResults();
            ASSERT_EQ(first.OutputIterCount, uint64_t{1});
            ASSERT_TRUE(first.PeriodicityStatus == PeriodicityResult::Continue);
            ASSERT_TRUE(first.OutputIters[0].x == typename Params::Float{0.375});
            ASSERT_TRUE(first.OutputIters[0].y == typename Params::Float{0});
        }
        session.InvokeChunk(8);
        const auto &results = session.GetResults();
        ASSERT_TRUE(results.PeriodicityStatus == PeriodicityResult::PeriodFound);
        ASSERT_EQ(results.OutputIterCount, splitChunks ? uint64_t{1} : uint64_t{2});
        if (!splitChunks) {
            ASSERT_TRUE(results.OutputIters[0].x == typename Params::Float{0.375});
            ASSERT_TRUE(results.OutputIters[0].y == typename Params::Float{0});
        }
        const auto last = results.OutputIterCount - 1;
        ASSERT_TRUE(results.OutputIters[last].x == typename Params::Float{0.515625});
        ASSERT_TRUE(results.OutputIters[last].y == typename Params::Float{0});
        ASSERT_TRUE(results.DzdcX == typename Params::Float{1.75});
        // Zero arithmetic may retain an exponent different from a default HDR zero.
        // Verify its numeric value rather than requiring identical representations.
        ASSERT_TRUE(results.DzdcY.getMantissa() == typename Params::SubType{0.0f});
    });
}

template <class Family>
void
CheckReferenceEscapeNormalization(bool splitChunks)
{
    DispatchByLimbCount<Family>(MinSupportedLimbCount, [&]<class Params> {
        // z3 = 249/16. The shadow test squares z3+c = 273/16.
        // The unreduced square had exponent 6 and missed this escape.
        const HighPrecision cx{"1.5"};
        const HighPrecision cy{"0"};
        HpShark::GpuOrbitSession<Params> session{
            HpShark::LaunchParams{0, 0},
            typename Params::Float{0.0625},
            cx.backend(),
            cy.backend(),
            GetReferenceEffectivePrecisionLimbs(MinSupportedLimbCount, MinSupportedLimbCount),
            nullptr};
        if (splitChunks) {
            session.InvokeChunk(2);
            const auto &first = session.GetResults();
            ASSERT_EQ(first.OutputIterCount, uint64_t{2});
            ASSERT_TRUE(first.PeriodicityStatus == PeriodicityResult::Continue);
        }
        session.InvokeChunk(4);
        const auto &results = session.GetResults();
        ASSERT_TRUE(results.PeriodicityStatus == PeriodicityResult::Escaped);
        ASSERT_EQ(results.OutputIterCount, splitChunks ? uint64_t{1} : uint64_t{3});
        ASSERT_TRUE(results.OutputIters[results.OutputIterCount - 1].x ==
                    typename Params::Float{15.5625});
    });
}

template <class Family>
void
CheckReferencePeriodicityStrictBoundary()
{
    DispatchByLimbCount<Family>(MinSupportedLimbCount, [&]<class Params> {
        // At the first output z1=c, the shadow norm is 4*c^2. Equality must continue.
        for (const double value : {7.875, 8.0, 8.125}) {
            const HighPrecision cx{value};
            const HighPrecision cy{"0"};
            HpShark::GpuOrbitSession<Params> session{
                HpShark::LaunchParams{0, 0},
                typename Params::Float{0.0625},
                cx.backend(),
                cy.backend(),
                GetReferenceEffectivePrecisionLimbs(MinSupportedLimbCount, MinSupportedLimbCount),
                nullptr};
            session.InvokeChunk(1);
            const auto &result = session.GetResults();
            ASSERT_EQ(result.OutputIterCount, uint64_t{1});
            const auto expected = value > 8 ? PeriodicityResult::Escaped : PeriodicityResult::Continue;
            ASSERT_TRUE(result.PeriodicityStatus == expected);
        }
        // For c=1/2, z2=3/4 and d2=2. These radii place 2*R*d2 below,
        // exactly on, and above z2 without triggering the first iteration's check.
        for (const double radius : {0.15625, 0.1875, 0.21875}) {
            const HighPrecision cx{"0.5"};
            const HighPrecision cy{"0"};
            HpShark::GpuOrbitSession<Params> session{
                HpShark::LaunchParams{0, 0},
                typename Params::Float{radius},
                cx.backend(),
                cy.backend(),
                GetReferenceEffectivePrecisionLimbs(MinSupportedLimbCount, MinSupportedLimbCount),
                nullptr};
            session.InvokeChunk(2);
            const auto &results = session.GetResults();
            ASSERT_EQ(results.OutputIterCount, uint64_t{2});
            ASSERT_TRUE(results.OutputIters[0].x == typename Params::Float{0.5});
            ASSERT_TRUE(results.OutputIters[1].x == typename Params::Float{0.75});
            const auto expected =
                radius > 0.1875 ? PeriodicityResult::PeriodFound : PeriodicityResult::Continue;
            ASSERT_TRUE(results.PeriodicityStatus == expected);
        }
    });
}

template <class Family>
void
RegisterReferencePeriodicityTests(const std::string &family)
{
    for (const bool splitChunks : {false, true}) {
        TestFramework::RegisterCase(
            "GpuReferencePeriodicity_Escape_" + family + (splitChunks ? "_SplitChunks" : "_SingleChunk"),
            [splitChunks] { CheckReferenceEscapeNormalization<Family>(splitChunks); },
            true,
            "",
            false);
        TestFramework::RegisterCase(
            "GpuReferencePeriodicity_NormalizedThreshold_" + family +
                (splitChunks ? "_SplitChunks" : "_SingleChunk"),
            [splitChunks] { CheckReferencePeriodicityNormalization<Family>(splitChunks); },
            true,
            "",
            false);
    }
    TestFramework::RegisterCase(
        "GpuReferencePeriodicity_StrictBoundary_" + family,
        [] { CheckReferencePeriodicityStrictBoundary<Family>(); },
        true,
        "",
        false);
}

const bool registered = [] {
    TestFramework::RegisterCase(
        "GpuReferencePlan_RejectsUnpreparedStage", CheckReferenceOutsidePreparedRange, true, "", false);
    RegisterReferencePeriodicityTests<SharkParamsBaseFamily>("Float");
    RegisterReferencePeriodicityTests<SharkParamsDblFamily>("Double");
    RegisterReferencePeriodicityTests<SharkParamsDbfFamily>("Dblflt");
    for (uint32_t limbs = MinSupportedLimbCount; limbs <= MaxSupportedLimbCount; limbs *= 2) {
        for (const int family : {0, 1, 2}) {
            const auto name = "RenderGolden_GpuReferenceBucket_" + std::to_string(limbs) +
                              (family == 0   ? "_Float"
                               : family == 1 ? "_Double"
                                             : "_Dblflt");
            TestFramework::RegisterCase(
                name,
                [=] {
                    switch (family) {
                        case 0:
                            CheckReferenceBucket<SharkParamsBaseFamily>(limbs, name);
                            break;
                        case 1:
                            CheckReferenceBucket<SharkParamsDblFamily>(limbs, name);
                            break;
                        case 2:
                            CheckReferenceBucket<SharkParamsDbfFamily>(limbs, name);
                            break;
                    }
                },
                true,
                "",
                true);
        }
    }
    return true;
}();
} // namespace
