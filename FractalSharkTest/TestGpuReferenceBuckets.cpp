#include "DirectConvolutionSession.h"
#include "GpuPrecisionDispatch.h"
#include "HighPrecision.h"
#include "KernelInvoke.h"
#include "KernelInvokeReferenceSetup.h"
#include "RefOrbitCalc.h"
#include "RefOrbitPublication.h"
#include "RenderTestSupport.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <fstream>
#include <type_traits>
#include <vector>

TEST(GpuPrecision_StorageAndEffectiveLimits)
{
    ASSERT_EQ(HpShark::BitsToSupportedLimbCount(UINT64_MAX), HpShark::MaxSupportedLimbCount);
    ASSERT_FALSE(HpShark::IsSupportedLimbCount(0));
    ASSERT_FALSE(HpShark::IsSupportedLimbCount(HpShark::MinSupportedLimbCount / 2));
    for (uint32_t storage = HpShark::MinSupportedLimbCount; storage <= HpShark::MaxSupportedLimbCount;
         storage *= 2) {
        // Guard against promoting just one benchmark instantiation. Shape
        // eligibility belongs to the plan, never to a view or a typedef.
        const auto regular = []<class P> {
            static_assert(P::EnablePeriodicity);
            static_assert(
                std::is_same_v<HpShark::NTT::HpSharkIterationSlot<P>, HpShark::NTT::HpSharkRenderSlot>);
            static_assert(sizeof(HpShark::NTT::HpSharkReferenceWorkspace<P>::Iterations) ==
                          2 * sizeof(HpShark::NTT::HpSharkRenderSlot));
            static_assert(HpShark::NTT::ReferencePacking<P>::MinimumLength ==
                          HpShark::NTT::HpSharkReferenceWorkspace<P>::MinFusedN);
            constexpr auto length = HpShark::NTT::ReferencePacking<P>::MinimumLength;
            // The signed matrix encoding is available at these lengths.
            // The packing guard excludes single-block centers at launch.
            constexpr bool signedMatrix = length > 1024u && length <= 32768u;
            static_assert(HpShark::NTT::ReferencePacking<P>::WideThreshold ==
                          HpShark::NTT::TwoWayMatrix::SingleBlockLimit);
            static_assert((length > HpShark::NTT::ReferencePacking<P>::WideThreshold) ==
                          (length >= 4096u));
            static_assert(HpShark::NTT::ReferencePacking<P>::Balanced == signedMatrix);
            if constexpr (signedMatrix) {
                static_assert(HpShark::NTT::ReferencePacking<P>::DigitBits == 25u);
                static_assert(HpShark::NTT::ReferencePacking<P>::MaxDigits == 16383u);
            }
        };
        HpShark::DispatchByLimbCount<HpShark::SharkParamsBaseFamily>(storage, regular);
        HpShark::DispatchByLimbCount<HpShark::SharkParamsDblFamily>(storage, regular);
        HpShark::DispatchByLimbCount<HpShark::SharkParamsDbfFamily>(storage, regular);
        HpShark::DispatchByLimbCount<HpShark::SharkParamsNRFamily>(storage, []<class P> {
            static_assert(P::EnableNewtonRaphson);
            static_assert(sizeof(HpShark::NTT::HpSharkNewtonWorkspace<P>::Iteration) ==
                          sizeof(HpShark::NTT::HpSharkNewtonIterationPlan));
        });
        ASSERT_TRUE(HpShark::IsSupportedLimbCount(storage));
        ASSERT_FALSE(HpShark::IsSupportedLimbCount(storage + 1));
        ASSERT_EQ(HpShark::GetReferenceEffectivePrecisionLimbs(0, storage),
                  HpShark::MinimumEffectiveLimbs(storage));
        ASSERT_EQ(HpShark::GetReferenceEffectivePrecisionLimbs(UINT64_MAX, storage), storage);
    }
}

TEST(RefOrbitPrecisionOverride_GpuWidthAndFallback)
{
    constexpr uint64_t limbBits = 32;
    constexpr auto minimumBucketBits = HpShark::MinSupportedLimbCount * limbBits;
    constexpr auto maximumBits = HpShark::MaxSupportedLimbCount * limbBits;
    const auto bucket = HpShark::BitsToSupportedLimbCount(214);
    ASSERT_EQ(bucket, HpShark::MinSupportedLimbCount);
    ASSERT_EQ(HpShark::GetReferenceEffectivePrecisionLimbs((214 + limbBits - 1) / limbBits, bucket),
              HpShark::MinSupportedLimbCount / 2 + 1);
    ASSERT_EQ(HpShark::BitsToSupportedLimbCount(minimumBucketBits), HpShark::MinSupportedLimbCount);
    ASSERT_EQ(HpShark::BitsToSupportedLimbCount(minimumBucketBits + 1),
              2 * HpShark::MinSupportedLimbCount);
    ASSERT_EQ(HpShark::GetReferenceEffectivePrecisionLimbs(HpShark::MaxSupportedLimbCount,
                                                           HpShark::MaxSupportedLimbCount),
              HpShark::MaxSupportedLimbCount);
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::ApplyPrecisionOverride(
                    RefOrbitCalc::PerturbationAlg::GPU, maximumBits) ==
                RefOrbitCalc::PerturbationAlg::GPU);
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::ApplyPrecisionOverride(
                    RefOrbitCalc::PerturbationAlg::GPU, maximumBits + 1) ==
                RefOrbitCalc::PerturbationAlg::MTPeriodicity3);
}

namespace {
// Build inputs in storage order. A last-word one is invisible to the
// provisional conversion, including to a hypothetical eight-word prefix.
template <class P>
void
SetMidpoint(HpSharkFloat<P> &value, int exponent, bool negative, uint32_t low, bool sticky)
{
    constexpr int words = P::GlobalNumUint32;
    std::fill_n(value.Digits, words, 0u);
    value.Digits[words - 1] = 0x8000'0000u;
    value.Digits[words - 2] = low;
    value.Digits[0] = sticky ? 1u : 0u;
    value.Exponent = exponent - (words * 32 - 1);
    value.SetNegative(negative);
}

template <class P, class Run>
void
WithRenderSession(const HpSharkFloat<P> &x,
                  const HpSharkFloat<P> &y,
                  uint32_t active,
                  typename P::Float radius,
                  HpShark::OrbitProduct engine,
                  const HpShark::LaunchParams &launch,
                  Run run)
{
    if (engine == HpShark::OrbitProduct::Complete) {
        for (const auto layout : {HpShark::DirectConvolution::DirectLayout::Parallel,
                                  HpShark::DirectConvolution::DirectLayout::Paired,
                                  HpShark::DirectConvolution::DirectLayout::Legacy}) {
            const auto plan = HpShark::DirectConvolution::Session<P>::Select(
                active, 2, HpShark::OrbitTables::Fresh, engine, layout);
            ASSERT_TRUE(plan.Layout == layout);
            HpShark::DirectConvolution::Session<P> direct(launch, radius, x, y, plan);
            run(direct);
        }
    } else {
        HpShark::NTT::GpuOrbitSession<P> ntt(launch, radius, x, y, active, nullptr);
        run(ntt);
    }
}

constexpr double FirstDoubleAfterOne = 1.0 + 0x1p-52;

template <class P>
void
CheckPublishedMidpoints(HpShark::OrbitProduct engine, const HpShark::LaunchParams &launch)
{
    constexpr auto words = P::GlobalNumUint32;
    constexpr uint32_t evenTie = 0x400u;
    HpSharkFloat<P> x, y;
    SetMidpoint(x, 0, false, evenTie, true);
    SetMidpoint(y, 0, true, evenTie, true);
    // The uncorrected probe sees 1 < FirstDoubleAfterOne. Feeding the published sample
    // back to the probe would give equality and change the termination.
    WithRenderSession<P>(
        x, y, words, typename P::Float{FirstDoubleAfterOne * 0.5}, engine, launch, [](auto &session) {
            session.InvokeRenderChunk(1);
            const auto &result = session.GetResults();
            ASSERT_TRUE(result.PeriodicityStatus == HpShark::PeriodicityResult::PeriodFound);
            ASSERT_EQ(result.OutputIterCount, uint64_t{1});
            ASSERT_EQ(result.OutputIters[0].x.getExp(), 0);
            ASSERT_EQ(result.OutputIters[0].y.getExp(), 0);
            ASSERT_EQ(result.ZReal.Digits[0], 1u);
            ASSERT_EQ(result.ZImag.Digits[0], 1u);
            ASSERT_EQ(result.ZReal.Digits[P::GlobalNumUint32 - 2], 0x400u);
            ASSERT_EQ(result.ZImag.Digits[P::GlobalNumUint32 - 2], 0x400u);
            // Report the exact encoding on failure. Default decimal precision
            // prints both sides of an adjacent-double comparison as 1.
            ASSERT_EQ(
                std::bit_cast<uint64_t>(static_cast<double>(result.OutputIters[0].x.getMantissa())),
                std::bit_cast<uint64_t>(FirstDoubleAfterOne));
            ASSERT_EQ(
                std::bit_cast<uint64_t>(static_cast<double>(result.OutputIters[0].y.getMantissa())),
                std::bit_cast<uint64_t>(-FirstDoubleAfterOne));
            ASSERT_EQ(static_cast<double>(result.DzdcX.getMantissa()), 1.0);
        });

    // Exact even/odd ties and an escape on the first probe.
    SetMidpoint(x, 4, true, evenTie, false);
    SetMidpoint(y, 4, false, evenTie + 0x800u, false);
    WithRenderSession<P>(x, y, words, typename P::Float{0.125}, engine, launch, [&](auto &session) {
        session.InvokeRenderChunk(1);
        const auto &result = session.GetResults();
        ASSERT_TRUE(result.PeriodicityStatus == HpShark::PeriodicityResult::Escaped);
        ASSERT_EQ(result.OutputIterCount, uint64_t{1});
        ASSERT_EQ(static_cast<double>(result.OutputIters[0].x.getMantissa()), -1.0);
        ASSERT_EQ(static_cast<double>(result.OutputIters[0].y.getMantissa()), 1.0 + 0x1p-51);
    });

    // This is not a binary64 midpoint. It rounds upward in the first
    // float, so the second float must be negative. In the other component
    // a rounded carry must advance the exponent before the pair is split.
    SetMidpoint(x, 4, false, 0x8000u, false);
    x.Digits[words - 1] |= 0x80u;
    SetMidpoint(y, 4, true, 0xffff'ffffu, false);
    y.Digits[words - 1] = 0xffff'ffffu;
    WithRenderSession<P>(x, y, words, typename P::Float{0.125}, engine, launch, [](auto &session) {
        session.InvokeRenderChunk(1);
        const auto &result = session.GetResults();
        ASSERT_TRUE(result.PeriodicityStatus == HpShark::PeriodicityResult::Escaped);
        ASSERT_EQ(result.OutputIterCount, uint64_t{1});
        const auto &sample = result.OutputIters[0];
        ASSERT_EQ(sample.x.getExp(), 4);
        ASSERT_EQ(sample.y.getExp(), 5);
        ASSERT_EQ(static_cast<double>(sample.x.getMantissa()), 1.0 + 0x1p-24 + 0x1p-48);
        ASSERT_EQ(static_cast<double>(sample.y.getMantissa()), -1.0);
        if constexpr (!std::is_same_v<typename P::SubType, double>) {
            ASSERT_EQ(sample.x.getMantissa().head(), 1.0f + 0x1p-23f);
            ASSERT_EQ(sample.x.getMantissa().tail(), -0x1p-24f + 0x1p-48f);
        }
    });
}

template <class P>
void
CheckPublicationBoundary(HpShark::OrbitProduct engine)
{
    constexpr unsigned words = P::GlobalNumUint32;
    constexpr auto active = HpShark::MinimumEffectiveLimbs(words);
    // c = (1+2^-53)*2^-k. The leading words of c+c^2 are identical
    // to c, but its first nonzero suffix bit lies *below* the active
    // prefix. A partial write leaving old zeros there misses the repair.
    constexpr int k = int(active) * 32 + 8;
    HpSharkFloat<P> x, y;
    SetMidpoint(x, -k, false, 0x400u, false);
    std::fill_n(y.Digits, words, 0u);
    y.Exponent = -k;
    y.SetNegative(false);
    const HpShark::LaunchParams launch{0, 0};
    for (const bool split : {false, true}) {
        WithRenderSession<P>(
            x,
            y,
            active,
            typename P::Float{-k - 4, typename P::SubType{1}},
            engine,
            launch,
            [&](auto &session) {
                if (split) {
                    session.InvokeRenderChunk(1);
                    const auto &first = session.GetResults();
                    ASSERT_EQ(first.OutputIterCount, uint64_t{1});
                    ASSERT_EQ(static_cast<double>(first.OutputIters[0].x.getMantissa()), 1.0);
                    ASSERT_TRUE(first.ZReal.Digits[words - 1 - k / 32] != 0);
                }
                session.InvokeRenderChunk(split ? 1 : 2);
                const auto &result = session.GetResults();
                ASSERT_TRUE(result.PeriodicityStatus == HpShark::PeriodicityResult::Continue);
                ASSERT_EQ(result.OutputIterCount, split ? uint64_t{1} : uint64_t{2});
                if (!split)
                    ASSERT_EQ(static_cast<double>(result.OutputIters[0].x.getMantissa()), 1.0);
                const auto &sample = result.OutputIters[split ? 0 : 1];
                ASSERT_EQ(sample.x.getExp(), -k);
                ASSERT_EQ(static_cast<double>(sample.x.getMantissa()), 1.0 + 0x1p-52);
                ASSERT_EQ(static_cast<double>(sample.y.getMantissa()), 0.0);
            });
    }
}

void
RegisterReferencePublicationTests()
{
    for (const auto engine : {HpShark::OrbitProduct::Complete, HpShark::OrbitProduct::Transform}) {
        const std::string name = engine == HpShark::OrbitProduct::Complete
                                     ? "GpuReference_Publication_Direct_"
                                     : "GpuReference_Publication_NTT_";
        TestFramework::RegisterCase(
            name + "Double",
            [engine] { CheckPublishedMidpoints<SharkParamsDbl1>(engine, {0, 0}); },
            true,
            "",
            false);
        TestFramework::RegisterCase(
            name + "Pair",
            [engine] { CheckPublishedMidpoints<SharkParamsDbf1>(engine, {0, 0}); },
            true,
            "",
            false);
        TestFramework::RegisterCase(
            name + "Chunks",
            [engine] {
                CheckPublicationBoundary<SharkParamsDbl1>(engine);
                CheckPublicationBoundary<SharkParamsDbl3>(engine);
                CheckPublicationBoundary<SharkParamsDbl5>(engine);
            },
            true,
            "",
            false);
    }
    // The smallest explicit NTT launch has no nonleader warp.
    TestFramework::RegisterCase(
        "GpuReference_Publication_NTT_SingleWarp",
        [] { CheckPublishedMidpoints<SharkParamsDbl1>(HpShark::OrbitProduct::Transform, {1, 32}); },
        true,
        "",
        false);
}

void
CheckReferenceOutsidePreparedRange()
{
    using Params = HpShark::SharkParamsBaseFamily::P1;
    using Workspace = HpShark::NTT::HpSharkReferenceWorkspace<Params>;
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
    const auto prepared = HpShark::NTT::PrepareHpSharkReferenceTables<Params>(
        launch, x, y, Params::GlobalNumUint32, Workspace::MinFusedStages, Workspace::MinFusedStages);
    HpShark::NTT::GpuOrbitSession<Params> session(
        launch, typename Params::Float{1e-30}, x, y, *prepared, nullptr);
    session.InvokeChunk(1);

    const auto &result = session.GetResults();
    ASSERT_TRUE(result.PeriodicityStatus == HpShark::PeriodicityResult::Unknown);
    ASSERT_EQ(result.OutputIterCount, uint64_t{0});
}

// For c = 1/8 + i/4 the denominator exponent at z_n is at most
// 3 * 2^(n-1). Even the last of these eight states fits exactly in
// 512 bits. Check the device result against a separate CPU recurrence
// before comparing or generating a serialized reference checksum.
constexpr uint64_t ReferenceBucketSteps = 8;

template <class P>
void
CheckDyadicSamples(const HpShark::HpSharkReferenceResults<P> &results,
                   const HighPrecision &cx,
                   const HighPrecision &cy)
{
    constexpr uint64_t bits = 512;
    static_assert((3u << (ReferenceBucketSteps - 1)) + 2 <= bits);
    HighPrecision x{HighPrecision::SetPrecision::True, bits};
    HighPrecision y{HighPrecision::SetPrecision::True, bits};
    const auto project = [](const HighPrecision &coordinate) {
        const auto projected = FractalShark::ProjectOrbitSample<HDRFloat<double>>(coordinate.backend());
        return typename P::Float{projected.Published};
    };
    for (uint64_t i = 0; i < ReferenceBucketSteps; ++i) {
        const auto xy = x * y;
        x = x * x - y * y + cx;
        y = xy + xy + cy;
        ASSERT_TRUE(results.OutputIters[i].x == project(x));
        ASSERT_TRUE(results.OutputIters[i].y == project(y));
    }
}

template <class Family>
void
CheckReferenceBucket(uint32_t limbs, const std::string &caseId)
{
    RenderTests::ScopedDirectory directory{caseId};
    HpShark::DispatchByLimbCount<Family>(limbs, [&]<class Params> {
        const HighPrecision cx{"0.125"};
        const HighPrecision cy{"0.25"};
        HpShark::NTT::GpuOrbitSession<Params> session{
            HpShark::LaunchParams{0, 0},
            typename Params::Float{1e-30},
            cx.backend(),
            cy.backend(),
            HpShark::GetReferenceEffectivePrecisionLimbs(limbs, limbs),
            nullptr};
        session.InvokeChunk(ReferenceBucketSteps);
        const auto &results = session.GetResults();
        ASSERT_EQ(results.OutputIterCount, ReferenceBucketSteps);
        ASSERT_TRUE(results.PeriodicityStatus == HpShark::PeriodicityResult::Continue);
        if constexpr (HpShark::HpSharkReferenceResults<Params>::PublishesBinary64)
            CheckDyadicSamples(results, cx, cy);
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
        constexpr auto maxDigits = HpShark::NTT::ReferencePacking<Params>::MaxDigits;
        const auto room = static_cast<uint32_t>(maxDigits < limbs ? maxDigits : limbs);
        const auto edge =
            HpShark::NTT::ReferencePacking<Params>::DigitBits *
            (room - static_cast<uint32_t>(HpShark::NTT::ReferencePacking<Params>::Balanced)) / 32u;
        for (const auto active : {HpShark::MinimumEffectiveLimbs(limbs), edge, edge + 1u}) {
            HpShark::NTT::GpuOrbitSession<Params> candidate{HpShark::LaunchParams{0, 0},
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
    HpShark::DispatchByLimbCount<Family>(HpShark::MinSupportedLimbCount, [&]<class Params> {
        // All values are exact dyadics in every output family. At z1=c, the strict
        // comparison is equality and must continue. At z2=33/64, d2=7/4 gives
        // threshold 21/32. Its product mantissa needs normalization before comparison.
        const HighPrecision cx{"0.375"};
        const HighPrecision cy{"0"};
        HpShark::NTT::GpuOrbitSession<Params> session{
            HpShark::LaunchParams{0, 0},
            typename Params::Float{0.1875},
            cx.backend(),
            cy.backend(),
            HpShark::GetReferenceEffectivePrecisionLimbs(HpShark::MinSupportedLimbCount,
                                                         HpShark::MinSupportedLimbCount),
            nullptr};
        if (splitChunks) {
            session.InvokeChunk(1);
            const auto &first = session.GetResults();
            ASSERT_EQ(first.OutputIterCount, uint64_t{1});
            ASSERT_TRUE(first.PeriodicityStatus == HpShark::PeriodicityResult::Continue);
            ASSERT_TRUE(first.OutputIters[0].x == typename Params::Float{0.375});
            ASSERT_TRUE(first.OutputIters[0].y == typename Params::Float{0});
        }
        session.InvokeChunk(8);
        const auto &results = session.GetResults();
        ASSERT_TRUE(results.PeriodicityStatus == HpShark::PeriodicityResult::PeriodFound);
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
    HpShark::DispatchByLimbCount<Family>(HpShark::MinSupportedLimbCount, [&]<class Params> {
        // z3 = 249/16. The shadow test squares z3+c = 273/16.
        // The unreduced square had exponent 6 and missed this escape.
        const HighPrecision cx{"1.5"};
        const HighPrecision cy{"0"};
        HpShark::NTT::GpuOrbitSession<Params> session{
            HpShark::LaunchParams{0, 0},
            typename Params::Float{0.0625},
            cx.backend(),
            cy.backend(),
            HpShark::GetReferenceEffectivePrecisionLimbs(HpShark::MinSupportedLimbCount,
                                                         HpShark::MinSupportedLimbCount),
            nullptr};
        if (splitChunks) {
            session.InvokeChunk(2);
            const auto &first = session.GetResults();
            ASSERT_EQ(first.OutputIterCount, uint64_t{2});
            ASSERT_TRUE(first.PeriodicityStatus == HpShark::PeriodicityResult::Continue);
        }
        session.InvokeChunk(4);
        const auto &results = session.GetResults();
        ASSERT_TRUE(results.PeriodicityStatus == HpShark::PeriodicityResult::Escaped);
        ASSERT_EQ(results.OutputIterCount, splitChunks ? uint64_t{1} : uint64_t{3});
        ASSERT_TRUE(results.OutputIters[results.OutputIterCount - 1].x ==
                    typename Params::Float{15.5625});
    });
}

template <class Family>
void
CheckReferencePeriodicityStrictBoundary()
{
    HpShark::DispatchByLimbCount<Family>(HpShark::MinSupportedLimbCount, [&]<class Params> {
        // At the first output z1=c, the shadow norm is 4*c^2. Equality must continue.
        for (const double value : {7.875, 8.0, 8.125}) {
            const HighPrecision cx{value};
            const HighPrecision cy{"0"};
            HpShark::NTT::GpuOrbitSession<Params> session{
                HpShark::LaunchParams{0, 0},
                typename Params::Float{0.0625},
                cx.backend(),
                cy.backend(),
                HpShark::GetReferenceEffectivePrecisionLimbs(HpShark::MinSupportedLimbCount,
                                                             HpShark::MinSupportedLimbCount),
                nullptr};
            session.InvokeChunk(1);
            const auto &result = session.GetResults();
            ASSERT_EQ(result.OutputIterCount, uint64_t{1});
            const auto expected =
                value > 8 ? HpShark::PeriodicityResult::Escaped : HpShark::PeriodicityResult::Continue;
            ASSERT_TRUE(result.PeriodicityStatus == expected);
        }
        // For c=1/2, z2=3/4 and d2=2. These radii place 2*R*d2 below,
        // exactly on, and above z2 without triggering the first iteration's check.
        for (const double radius : {0.15625, 0.1875, 0.21875}) {
            const HighPrecision cx{"0.5"};
            const HighPrecision cy{"0"};
            HpShark::NTT::GpuOrbitSession<Params> session{
                HpShark::LaunchParams{0, 0},
                typename Params::Float{radius},
                cx.backend(),
                cy.backend(),
                HpShark::GetReferenceEffectivePrecisionLimbs(HpShark::MinSupportedLimbCount,
                                                             HpShark::MinSupportedLimbCount),
                nullptr};
            session.InvokeChunk(2);
            const auto &results = session.GetResults();
            ASSERT_EQ(results.OutputIterCount, uint64_t{2});
            ASSERT_TRUE(results.OutputIters[0].x == typename Params::Float{0.5});
            ASSERT_TRUE(results.OutputIters[1].x == typename Params::Float{0.75});
            const auto expected = radius > 0.1875 ? HpShark::PeriodicityResult::PeriodFound
                                                  : HpShark::PeriodicityResult::Continue;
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
    RegisterReferencePublicationTests();
    TestFramework::RegisterCase(
        "GpuReferencePlan_RejectsUnpreparedStage", CheckReferenceOutsidePreparedRange, true, "", false);
    RegisterReferencePeriodicityTests<HpShark::SharkParamsBaseFamily>("Float");
    RegisterReferencePeriodicityTests<HpShark::SharkParamsDblFamily>("Double");
    RegisterReferencePeriodicityTests<HpShark::SharkParamsDbfFamily>("Dblflt");
    for (uint32_t limbs = HpShark::MinSupportedLimbCount; limbs <= HpShark::MaxSupportedLimbCount;
         limbs *= 2) {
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
                            CheckReferenceBucket<HpShark::SharkParamsBaseFamily>(limbs, name);
                            break;
                        case 1:
                            CheckReferenceBucket<HpShark::SharkParamsDblFamily>(limbs, name);
                            break;
                        case 2:
                            CheckReferenceBucket<HpShark::SharkParamsDbfFamily>(limbs, name);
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
