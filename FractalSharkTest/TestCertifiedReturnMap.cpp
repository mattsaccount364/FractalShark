#include "TestFramework.h"

#include "AbortMonitor.h"
#include "CertifiedReturnMap.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "Fractal.h"
#include "FractalViewPresets.h"
#include "HybridArithmetic.h"
#include "HybridInterpolation.h"
#include "HybridPolynomial.h"
#include "HybridReturnMap.h"
#include "OrbitStorageBlockBuilder.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "RecommendedSettings.h"
#include "RefOrbitPublication.h"
#include "RenderAlgorithm.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ReturnMapFixture.h"
#include "ReturnMapStorage.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace FractalShark::Tests {
namespace {

// Reconstruct the actual renderer word as a dyadic and compare directly
// with the independent full-width ST state. No propagated bounds, gap
// comparisons, or predicted widths from the implementation enter this test.
class SpacingOracle {
public:
    bool
    Within(mpf_srcptr exact, double mantissa, int32_t scale, int digits)
    {
        if (!exact->_mp_size)
            return mantissa == 0;
        const auto high = exact->_mp_d[std::abs(exact->_mp_size) - 1];
        const int64_t exponent = int64_t(exact->_mp_exp) * GMP_NUMB_BITS - std::countl_zero(high);
        SetScaled(m_Sample.backend(), mantissa, scale);
        SetScaled(m_Spacing.backend(), 1.0, exponent - digits);
        mpf_sub(m_Error.backend(), m_Sample.backend(), exact);
        mpf_abs(m_Error.backend(), m_Error.backend());
        return mpf_cmp(m_Error.backend(), m_Spacing.backend()) < 0;
    }

private:
    static void
    SetScaled(mpf_ptr out, double value, int64_t shift)
    {
        mpf_set_d(out, value);
        if (shift < 0)
            mpf_div_2exp(out, out, static_cast<mp_bitcnt_t>(-shift));
        else
            mpf_mul_2exp(out, out, static_cast<mp_bitcnt_t>(shift));
    }
    HighPrecision m_Sample, m_Spacing, m_Error;
};

// Independent ST stream. Checking only reconstructed published words would
// miss a change in the truncation used by the periodicity test.
template <class T>
RefOrbitReturnMapStats
CompareExpectedSamples(const HighPrecision &cx,
                       const HighPrecision &cy,
                       uint64_t count,
                       Platform::TaskWorkers *team,
                       RefOrbitBackend backend,
                       uint64_t expectedFailure)
{
    constexpr auto format = std::is_same_v<T, double>            ? RefOrbitSampleFormat::Native64
                            : std::is_same_v<T, float>           ? RefOrbitSampleFormat::Native32
                            : std::is_same_v<T, HDRFloat<float>> ? RefOrbitSampleFormat::Hdr32
                                                                 : RefOrbitSampleFormat::Hdr64;
    HighPrecision x{cx}, y{cy}, s{cx}, t{cy}, sum, diff, next;
    struct Words {
        OrbitStorage::Blocks::Sample Control, Published;
        bool operator==(const Words &) const = default;
    };
    const auto project = [](mpf_srcptr a, mpf_srcptr b) {
        const auto px = ProjectOrbitSample<T>(a);
        const auto py = ProjectOrbitSample<T>(b);
        return Words{OrbitStorage::Blocks::Sample::Capture(px.Control, py.Control),
                     OrbitStorage::Blocks::Sample::Capture(px.Published, py.Published)};
    };
    ReturnMap::ScratchRows<Words> block;
    std::optional<ReturnMap::Reference> cpu;
    std::optional<ReturnMap::HybridReference> hybrid;
    std::optional<ReturnMap::AdaptiveReference> adaptive;
    SpacingOracle oracle;
    if (RefOrbitBackendPolicy::IsHybrid(backend)) {
        const auto decision = RefOrbitBackendPolicy::PlanGpu(backend, 0, cx.precisionInBits(), count);
        ASSERT_TRUE(decision.Gpu.has_value());
        if (backend == RefOrbitBackend::AdaptiveReturnMap)
            adaptive.emplace(cx.backend(), cy.backend(), count, format, *decision.Gpu);
        else
            hybrid.emplace(cx.backend(), cy.backend(), count, format, *decision.Gpu);
    } else {
        cpu.emplace(
            cx.backend(), cy.backend(), x.backend(), y.backend(), count, 1'000'000, format, team);
    }
    const auto advance = [&](uint64_t index) {
        return adaptive ? adaptive->Next(index) : hybrid ? hybrid->Next(index) : cpu->Next(index);
    };
    const auto finish = [&] {
        return adaptive ? adaptive->Finish() : hybrid ? hybrid->Finish() : cpu->Finish();
    };
    // Report progress only for long, wide independent comparisons.
    constexpr uint64_t progressInterval = 32 * 1024;
    const bool report = count >= progressInterval && cx.precisionInBits() > 100'000;
    for (uint64_t index = 1; index <= count; ++index) {
        if (report && index % progressInterval == 0)
            Log::LogLine(__FILE__, __LINE__) << "Return map oracle comparing " << index << "/" << count;
        const auto sample = advance(index);
        ASSERT_TRUE(sample.From != ReturnMap::Reference::Source::Cancelled);
        if (sample.From == ReturnMap::Reference::Source::Restart) {
            ASSERT_FALSE(cpu.has_value());
            const auto stats = finish();
            if (index != expectedFailure)
                Log::LogLine(__FILE__, __LINE__)
                    << "Unexpected return map restart at " << index << ", " << stats.Reason << ", "
                    << stats.FailureComponent << ", bits=" << stats.MinimumBits << "-"
                    << stats.MaximumBits << ", p=" << stats.Block << ", fit=" << stats.FitBits
                    << ", terms=" << stats.Terms << ", endpoints=" << stats.Endpoints
                    << ", tail=" << stats.Tail << ", error=" << stats.FailureErrorLog2
                    << ", gap=" << stats.FailureGapLog2;
            ASSERT_EQ(index, expectedFailure);
            ASSERT_TRUE(!sample.X && !sample.Y);
            ASSERT_EQ(stats.FailureIndex, index);
            ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints + stats.Tail, index - 1);
            ASSERT_EQ(stats.Replayed, 0u);
            // A failed attempt is terminal, including if called again.
            ASSERT_TRUE(advance(index).From == ReturnMap::Reference::Source::Restart);
            ASSERT_EQ(finish().GpuSamples, stats.GpuSamples);
            return stats;
        }
        const auto actual = sample.From == ReturnMap::Reference::Source::Repeat
                                ? block.Get(sample.Offset)
                                : project(sample.X, sample.Y);
        if (adaptive || hybrid) {
            ASSERT_EQ(block.Size(), index - 1);
            block.Append(actual);
        } else if (sample.From == ReturnMap::Reference::Source::Record) {
            if (!sample.Offset)
                block.Clear();
            ASSERT_EQ(block.Size(), sample.Offset);
            block.Append(actual);
        }
        if (adaptive) {
            constexpr int digits =
                format == RefOrbitSampleFormat::Hdr32 || format == RefOrbitSampleFormat::Native32
                    ? std::numeric_limits<float>::digits
                    : std::numeric_limits<double>::digits;
            const auto &word = actual.Published;
            ASSERT_TRUE(oracle.Within(s.backend(), word.X, word.Ex, digits));
            ASSERT_TRUE(oracle.Within(t.backend(), word.Y, word.Ey, digits));
        } else {
            ASSERT_TRUE(actual == project(s.backend(), t.backend()));
        }
        mpf_mul_2exp(sum.backend(), s.backend(), 1);
        mpf_mul(next.backend(), sum.backend(), t.backend());
        mpf_add(next.backend(), next.backend(), cy.backend());
        mpf_add(sum.backend(), s.backend(), t.backend());
        mpf_sub(diff.backend(), s.backend(), t.backend());
        mpf_mul(s.backend(), sum.backend(), diff.backend());
        mpf_add(s.backend(), s.backend(), cx.backend());
        mpf_swap(t.backend(), next.backend());
    }
    ASSERT_EQ(expectedFailure, 0u);
    const auto stats = finish();
    if (adaptive || hybrid) {
        ASSERT_EQ(stats.Adaptive, adaptive.has_value());
        ASSERT_EQ(stats.CpuSteps + stats.DirectSteps + stats.TransformSteps, stats.Direct);
        ASSERT_TRUE(stats.ScratchBytes >= count * sizeof(uint64_t));
        ASSERT_TRUE(stats.MinimumHeadroom > 0);
    }
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints + stats.Tail, count);
    // The CPU backend takes an optional caller-owned team. The GPU
    // hybrids decide whether to overlap the linear fit independently.
    if (cpu)
        ASSERT_EQ(stats.Parallel, team != nullptr);
    return stats;
}

template <class T>
RefOrbitReturnMapStats
CompareSamples(const HighPrecision &cx,
               const HighPrecision &cy,
               uint64_t count,
               Platform::TaskWorkers *team,
               RefOrbitBackend backend)
{
    return CompareExpectedSamples<T>(cx, cy, count, team, backend, 0);
}

template <class T>
RefOrbitReturnMapStats
ExpectHybridRestart(const HighPrecision &cx, const HighPrecision &cy, uint64_t count, uint64_t failure)
{
    return CompareExpectedSamples<T>(cx, cy, count, nullptr, RefOrbitBackend::HybridReturnMap, failure);
}

template <class T>
RefOrbitReturnMapStats
CompareReturns(
    size_t view, mp_bitcnt_t bits, uint64_t count, Platform::TaskWorkers *team, RefOrbitBackend backend)
{
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(view, bits, count);
    const auto stats = CompareSamples<T>(cx, cy, count, team, backend);
    if (RefOrbitBackendPolicy::IsHybrid(backend)) {
        // Structural coverage, independent of GPU load or host timings.
        Log::LogLine(__FILE__, __LINE__)
            << RefOrbitBackendPolicy::GeneratorName(backend) << " checked view=" << view
            << " samples=" << count << " bits=" << stats.MinimumBits << "-" << stats.MaximumBits
            << " CPU=" << stats.CpuSteps << " Direct=" << stats.DirectSteps
            << " NTT=" << stats.TransformSteps << " restores=" << stats.CheckpointRestores
            << " levels=" << stats.Levels << " shorter_fits=" << stats.ShorterFits
            << " repeated=" << stats.Repeated << " prefix_samples=" << stats.PrefixSamples
            << " prefix_fast=" << stats.PrefixFast << " longest=" << stats.LongestPrefix
            << " after=" << stats.LongestPrefixStart << " endpoints=" << stats.Endpoints
            << " anchors=" << stats.SparseAnchors << " jumps=" << stats.InterpolationBlocks
            << " skipped=" << stats.InterpolationRows << " trials=" << stats.InterpolationAttempts
            << " gpu_samples=" << stats.GpuSamples << " tail=" << stats.Tail;
    }
    return stats;
}

} // namespace

TEST(CertifiedReturnMap_ColdReference)
{
    constexpr uint64_t block = 16'045;
    const auto stats =
        CompareReturns<double>(28, 512, 56 * block, nullptr, RefOrbitBackend::CertifiedReturnMap);
    ASSERT_EQ(stats.Block, block);
    ASSERT_EQ(stats.Direct, 3 * block);
    ASSERT_EQ(stats.Endpoints, 53u);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_TRUE(stats.MinimumHeadroom > 0);
    ASSERT_EQ(CompareReturns<double>(5, 512, block, nullptr, RefOrbitBackend::CertifiedReturnMap).Direct,
              block);
    // A partial final block must not manufacture an extra endpoint.
    const auto partial =
        CompareReturns<double>(15, 1'152, 49 * 8'571 + 43, nullptr, RefOrbitBackend::CertifiedReturnMap);
    ASSERT_EQ(partial.Endpoints, 46u);
    ASSERT_EQ(partial.Repeated, 46u * 8'570 + 43);
}

TEST(CertifiedReturnMap_ParallelAndReplay)
{
    // After a successful run of close returns, the orbit leaves the
    // block domain. Replay must recover the original ST arithmetic.
    Platform::TaskWorkers team;
    const auto stats =
        CompareReturns<double>(16, 1'216, 140 * 48, &team, RefOrbitBackend::CertifiedReturnMap);
    ASSERT_EQ(stats.Block, 48u);
    ASSERT_TRUE(stats.Endpoints > 0);
    ASSERT_TRUE(stats.Retries > 0);
    ASSERT_EQ(stats.Replayed, stats.Endpoints * 48);
    const auto retry =
        CompareReturns<double>(28, 512, 4 * 16'045, &team, RefOrbitBackend::CertifiedReturnMap);
    ASSERT_EQ(retry.Endpoints, 1u);
}

TEST(CertifiedReturnMap_DeepHDR)
{
    // View 29 reaches a complex return at about 10^718 zoom. Include the
    // HDR exponents in both word comparisons at every logical sample.
    constexpr uint64_t block = 52'859;
    const auto stats = CompareReturns<HDRFloat<double>>(
        29, 2'560, 19 * block, nullptr, RefOrbitBackend::CertifiedReturnMap);
    ASSERT_EQ(stats.Block, block);
    ASSERT_EQ(stats.Direct, 3 * block);
    ASSERT_EQ(stats.Endpoints, 16u);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_TRUE(stats.MinimumHeadroom > 0);
}

TEST(CertifiedReturnMap_ClosedProjection)
{
    // A point near the period-two center returns below binary64 range.
    // The entry states round to indistinguishable interpolation nodes,
    // but the entire endpoint disk stays inside a single HDR word bin.
    MPIRPrecision precision{4096};
    HighPrecision cx{-1}, cy{0}, epsilon{1};
    mpf_div_ui(epsilon.backend(), epsilon.backend(), 3);
    mpf_div_2exp(epsilon.backend(), epsilon.backend(), 1'400);
    mpf_add(cx.backend(), cx.backend(), epsilon.backend());
    constexpr uint64_t block = ReturnMap::MinimumBlock;
    constexpr uint64_t count = 100 * block + 7;
    Platform::TaskWorkers team;
    const auto stats =
        CompareSamples<HDRFloat<double>>(cx, cy, count, &team, RefOrbitBackend::CertifiedReturnMap);
    ASSERT_EQ(stats.Block, block);
    ASSERT_EQ(stats.Direct, 2 * block);
    ASSERT_EQ(stats.Endpoints, 98u);
    ASSERT_EQ(stats.FractionBits, 0u);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_TRUE(stats.MinimumHeadroom > 0);
}

TEST(CertifiedReturnMap_ConversionBoundaries)
{
    MPIRPrecision precision{512};
    HighPrecision x{1}, half{1}, y{0};
    RefOrbitPrecisionSchedule gaps(512, x.backend(), y.backend());
    const auto radius = RefOrbitErrorBound::PowerOfTwo(-96);
    double headroom = std::numeric_limits<double>::infinity();
    const auto accepts = [&] {
        return gaps.CertifyDisk(
            x.backend(), y.backend(), RefOrbitSampleFormat::Native64, radius, headroom);
    };
    ASSERT_FALSE(accepts());
    mpf_div_2exp(half.backend(), half.backend(), 53);
    mpf_add(x.backend(), x.backend(), half.backend());
    ASSERT_FALSE(accepts());
    mpf_div_2exp(half.backend(), half.backend(), 1);
    mpf_add(x.backend(), x.backend(), half.backend());
    ASSERT_TRUE(accepts());
    ASSERT_TRUE(headroom > 40);
    ASSERT_TRUE(gaps.GetError().IsZero());

    // No minimum binary64 subnormal should pollute a real-axis disk
    // at a scale deeper than the exponent range of double.
    mpf_set_ui(x.backend(), 1);
    mpf_div_2exp(x.backend(), x.backend(), 4096);
    const auto tiny = ReturnMap::Magnitude(x.backend(), y.backend());
    ASSERT_TRUE(tiny.IsFinite() && !tiny.IsZero());
    ASSERT_EQ(tiny.BinaryExponent(), -4096);
    ASSERT_TRUE(ReturnMap::Magnitude(y.backend(), y.backend()).IsZero());
}

TEST(CertifiedReturnMap_LowWordsCannotPredictNext)
{
    // These two real parameters agree in both Z1 words and the Z2
    // control word. The low bits of c change the Z2 publication by one
    // ulp, as in the Lean lost_digit example. Both steps are exact here.
    MPIRPrecision precision{256};
    const auto pair = [](uint32_t units) {
        HighPrecision delta{units}, c{"-1.5"}, next;
        mpf_div_2exp(delta.backend(), delta.backend(), 56);
        mpf_sub(c.backend(), c.backend(), delta.backend());
        mpf_mul(next.backend(), c.backend(), c.backend());
        mpf_add(next.backend(), next.backend(), c.backend());
        return std::pair{ProjectOrbitSample<double>(c.backend()),
                         ProjectOrbitSample<double>(next.backend())};
    };
    const auto [a, first] = pair(1);
    const auto [b, second] = pair(3);
    ASSERT_EQ(a.Control, b.Control);
    ASSERT_EQ(a.Published, b.Published);
    ASSERT_EQ(first.Control, second.Control);
    ASSERT_EQ(first.Published, 0.75);
    ASSERT_EQ(second.Published, 0.75 + 0x1p-53);
}

namespace {

void
CheckStorageAndPeriodicity(RefOrbitBackend experiment)
{
    const auto mode = RefOrbitBackendPolicy::IsHybrid(experiment) ? GpuMode::Auto : GpuMode::Disabled;
    MPIRPrecision precision{512};
    Fractal camera(128, 128, nullptr, false, UINT64_MAX, true, mode);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    camera.SetNumIterations<uint64_t>(900'000);
    RefOrbitCalc calculator(camera, UINT64_MAX);
    calculator.SetOptions(AddPointOptions::DontSave);
    ReturnMap::ScratchRows<OrbitStorage::Blocks::Sample> baseline;
    uint64_t period{};
    const auto build = [&](RefOrbitBackend method, OrbitStorage::Mode storage) {
        camera.SetOrbitStorage({storage});
        calculator.SetPerturbationAlg(method);
        calculator.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
        calculator.AddPerturbationReferencePoint<uint64_t,
                                                 HDRFloat<double>,
                                                 double,
                                                 PerturbExtras::Disable,
                                                 RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
        const auto *results = calculator.GetLast<uint64_t, HDRFloat<double>, PerturbExtras::Disable>();
        ASSERT_TRUE(results != nullptr);
        const auto &key = results->GetReferencePrecisionKey();
        ASSERT_TRUE(key.Generator == method);
        ASSERT_TRUE(results->GetOrbitStorage().Method == storage);
        if (method == RefOrbitBackend::STPeriodicity) {
            period = results->GetPeriodMaybeZero();
            ASSERT_TRUE(period > 0);
            ASSERT_FALSE(key.ReturnMap.has_value());
        } else {
            ASSERT_TRUE(key.ReturnMap.has_value());
            ASSERT_TRUE(key.ReturnMap->Repeated > 0);
            ASSERT_EQ(results->GetCountOrbitEntries(), baseline.Size());
            ASSERT_EQ(results->GetPeriodMaybeZero(), period);
        }
        OrbitStorage::Reader reader{*results};
        for (size_t i = 0; i < results->GetCountOrbitEntries(); ++i) {
            HDRFloat<double> x, y;
            results->GetComplex(reader, i, x, y);
            const auto sample = OrbitStorage::Blocks::Sample::Capture(x, y);
            if (method == RefOrbitBackend::STPeriodicity)
                baseline.Append(sample);
            else
                ASSERT_TRUE(sample == baseline.Get(i));
        }
    };
    build(RefOrbitBackend::STPeriodicity, OrbitStorage::Mode::Uncompressed);
    for (const auto storage : {OrbitStorage::Mode::Uncompressed,
                               OrbitStorage::Mode::LosslessFma,
                               OrbitStorage::Mode::LosslessFixedBitmap,
                               OrbitStorage::Mode::LosslessFmaBitmap})
        build(experiment, storage);
}

void
CheckWaypointWords(RefOrbitBackend experiment)
{
    const auto mode = RefOrbitBackendPolicy::IsHybrid(experiment) ? GpuMode::Auto : GpuMode::Disabled;
    MPIRPrecision precision{512};
    constexpr auto extras = PerturbExtras::SimpleCompression;
    // Use a different mantissa and iteration width than the lossless
    // stream test. Stop between endpoints to include a partial block.
    constexpr uint32_t limit = 4 * 16'045 + 103;
    Fractal camera(128, 128, nullptr, false, UINT64_MAX, true, mode);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(limit);
    camera.SetOrbitStorage({OrbitStorage::Mode::LossyRC});
    RefOrbitCalc calculator{camera, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::DontSave);
    const auto build = [&](RefOrbitBackend backend) {
        calculator.SetPerturbationAlg(backend);
        calculator.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
        // Exercise the cache lookup as well. A manual switch must not
        // return the preceding ST orbit when no width override is set.
        const auto *result =
            calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                             HDRFloat<float>,
                                                             float,
                                                             extras,
                                                             RefOrbitCalc::Extras::None>(
                camera.GetPtz());
        ASSERT_TRUE(result != nullptr && result->GetCompressedOrbitSize() > 1);
        // The stored orbit begins at the synthetic zero, before the
        // requested limit samples Z_1 through Z_limit.
        ASSERT_EQ(result->GetCountOrbitEntries(), limit + 1);
        if (backend == experiment) {
            const auto &stats = result->GetReferencePrecisionKey().ReturnMap;
            ASSERT_TRUE(stats.has_value());
            const uint64_t endpoints = RefOrbitBackendPolicy::IsHybrid(experiment) ? 3 : 1;
            ASSERT_EQ(stats->Endpoints, endpoints);
            ASSERT_EQ(stats->Repeated, endpoints * 16'044 + 103);
            ASSERT_EQ(stats->Replayed, 0u);
        }
        std::vector<std::pair<uint64_t, OrbitStorage::Blocks::Sample>> words;
        for (size_t i = 0; i < result->GetCompressedOrbitSize(); ++i) {
            const auto &entry = result->GetOrbitData()[i];
            const uint64_t index = entry.u.f.CompressionIndex;
            words.emplace_back(index, OrbitStorage::Blocks::Sample::Capture(entry.x, entry.y));
        }
        return words;
    };
    const auto ordinary = build(RefOrbitBackend::STPeriodicity);
    ASSERT_TRUE(ordinary == build(experiment));
}

} // namespace

TEST(CertifiedReturnMap_StorageAndPeriodicity)
{
    CheckStorageAndPeriodicity(RefOrbitBackend::CertifiedReturnMap);
}

TEST(CertifiedReturnMap_WaypointWords) { CheckWaypointWords(RefOrbitBackend::CertifiedReturnMap); }

TEST(HybridReturnMap_ManualSelection)
{
    constexpr auto hybrid = RefOrbitBackend::HybridReturnMap;
    ASSERT_TRUE(RefOrbitBackendPolicy::Parse("HybridReturnMap") == hybrid);
    ASSERT_TRUE(RefOrbitBackendPolicy::IsGpu(hybrid));
    ASSERT_FALSE(RefOrbitBackendPolicy::RequiresReuse(hybrid));
    ASSERT_TRUE(RefOrbitBackendPolicy::InvalidatesCache(RefOrbitBackend::STPeriodicity, hybrid));
    ASSERT_TRUE(RefOrbitBackendPolicy::InvalidatesCache(hybrid, RefOrbitBackend::Auto));
    const auto &algorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2PO);
    for (const uint64_t bits : {512, 8'192, 22'464, 131'072, 131'073}) {
        ASSERT_TRUE(RefOrbitBackendPolicy::ResolveAuto(bits, true, algorithm, 32) != hybrid);
    }
    // A 32-bit GPU limb is only half an MPIR limb. An odd number must
    // round up before selecting the Direct precision window.
    const auto plan = RefOrbitBackendPolicy::PlanGpu(hybrid, 22'433, 512, 2'000'000);
    ASSERT_TRUE(plan.Gpu.has_value());
    ASSERT_TRUE(plan.Backend == hybrid);
    ASSERT_EQ(plan.Gpu->WorkingBits(), 22'464u);
    ASSERT_EQ(plan.Gpu->StorageLimbs, 1024u);
    ASSERT_TRUE(plan.Gpu->Arithmetic == HpShark::OrbitProduct::Complete);
    const auto wide = RefOrbitBackendPolicy::PlanGpu(hybrid, 131'073, 512, 100);
    ASSERT_TRUE(wide.Backend == hybrid && wide.Gpu.has_value());
    ASSERT_TRUE(wide.Gpu->Arithmetic == HpShark::OrbitProduct::Transform);
    ASSERT_EQ(wide.Gpu->WorkingBits(), 131'136u);
    const auto tooWide = RefOrbitBackendPolicy::PlanGpu(hybrid, UINT64_MAX, 512, 100);
    ASSERT_FALSE(tooWide.Gpu.has_value());
    ASSERT_TRUE(tooWide.Backend == RefOrbitBackend::STPeriodicity);
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    const auto disabled = RefOrbitBackendPolicy::Resolve(hybrid, 0, camera, 32);
    ASSERT_FALSE(disabled.Gpu.has_value());
    ASSERT_TRUE(disabled.Backend == RefOrbitBackend::STPeriodicity);
}

TEST(AdaptiveReturnMap_ManualSelection)
{
    constexpr auto adaptive = RefOrbitBackend::AdaptiveReturnMap;
    constexpr auto exact = RefOrbitBackend::HybridReturnMap;
    ASSERT_TRUE(RefOrbitBackendPolicy::Parse("AdaptiveReturnMap") == adaptive);
    ASSERT_TRUE(RefOrbitBackendPolicy::IsGpu(adaptive));
    ASSERT_FALSE(RefOrbitBackendPolicy::RequiresReuse(adaptive));
    ASSERT_TRUE(RefOrbitBackendPolicy::InvalidatesCache(exact, adaptive));
    ASSERT_TRUE(RefOrbitBackendPolicy::InvalidatesCache(adaptive, exact));
    ASSERT_FALSE(RefOrbitBackendPolicy::MatchesProducer(exact, adaptive));
    ASSERT_FALSE(RefOrbitBackendPolicy::MatchesProducer(adaptive, exact));
    ASSERT_TRUE(RefOrbitBackendPolicy::FromCommand(RefOrbitBackendPolicy::MenuCommand(adaptive)) ==
                adaptive);
    const auto &renderer = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    for (const uint64_t bits : {256u, 14'784u, 21'824u, 131'136u, 380'544u}) {
        const auto automatic = RefOrbitBackendPolicy::ResolveAuto(bits, true, renderer, 32);
        ASSERT_FALSE(RefOrbitBackendPolicy::IsHybrid(automatic));
        const auto a = RefOrbitBackendPolicy::PlanGpu(adaptive, bits, 0, 1'000'000);
        const auto b = RefOrbitBackendPolicy::PlanGpu(exact, bits, 0, 1'000'000);
        ASSERT_TRUE(a.Gpu.has_value() && b.Gpu.has_value());
        ASSERT_TRUE(a.Gpu->Arithmetic == b.Gpu->Arithmetic);
        ASSERT_EQ(a.Gpu->WorkingBits(), b.Gpu->WorkingBits());
        ASSERT_TRUE(a.Gpu->WorkingBits() >= bits);
    }
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    // The manual product choice must not depend on an assumed setup time.
    const auto shortPlan = RefOrbitBackendPolicy::PlanGpu(adaptive, 80'000, 0, 1);
    const auto longPlan = RefOrbitBackendPolicy::PlanGpu(adaptive, 80'000, 0, 1'000'000);
    ASSERT_TRUE(shortPlan.Gpu.has_value() && longPlan.Gpu.has_value());
    ASSERT_TRUE(shortPlan.Gpu->Arithmetic == HpShark::OrbitProduct::Transform);
    ASSERT_TRUE(shortPlan.Gpu->Arithmetic == longPlan.Gpu->Arithmetic);
    const auto disabled = RefOrbitBackendPolicy::Resolve(adaptive, 0, camera, 32);
    ASSERT_FALSE(disabled.Gpu.has_value());
    ASSERT_TRUE(disabled.Backend == RefOrbitBackend::STPeriodicity);
}

TEST(AdaptiveReturnMap_MappedRows)
{
    // Reuse the actual HDR control/publication type across several
    // mapping extensions. Signed zero and the unreduced control
    // exponent would be lost by a numeric conversion during copying.
    using Row = RefOrbitSample<HDRFloat<double>>;
    ReturnMap::ScratchRows<Row> rows;
    const auto make = [](int32_t i) {
        return Row{HDRFloat<double>{-i, -0.0}, HDRFloat<double>{-i - 1, 1.0 + i * 0x1p-20}};
    };
    const auto check = [&](size_t index, int32_t expected) {
        const auto row = rows.Get(index);
        const auto original = make(expected);
        ASSERT_TRUE(OrbitStorage::Blocks::Sample::Capture(row.Control, row.Published) ==
                    OrbitStorage::Blocks::Sample::Capture(original.Control, original.Published));
    };
    constexpr int32_t count = 16'385;
    for (int32_t i = 0; i < count; ++i)
        rows.Append(make(i));
    ASSERT_EQ(rows.Bytes(), sizeof(Row) * count);
    for (int32_t i = 0; i < count; ++i)
        check(i, i);
    rows.Set(0, make(count));
    check(0, count);
    check(count - 1, count - 1);
    rows.Clear();
    ASSERT_EQ(rows.Size(), 0u);
    ASSERT_THROWS(rows.Get(0), FractalSharkSeriousException);
    rows.Append(make(23));
    check(0, 23);
    ASSERT_THROWS(rows.Set(1, make(0)), FractalSharkSeriousException);
}

TEST(AdaptiveReturnMap_CoefficientArithmetic)
{
    // Asymmetric dyadics near cancellation. Form a reference with enough
    // significant limbs for all four exact scalar products and both sums.
    constexpr uint32_t sourceBits = 1024;
    constexpr uint32_t oracleBits = 3 * sourceBits;
    MPIRPrecision precision{oracleBits};
    ReturnMap::Pair left(sourceBits), right(sourceBits), result(sourceBits);
    ReturnMap::Pair exact(oracleBits), temp(oracleBits);
    ReturnMap::Arithmetic arithmetic(sourceBits);
    const auto set = [&](mpf_ptr value, int high, uint32_t shift) {
        mpf_set_si(value, high);
        mpf_set_ui(temp.X, 1);
        mpf_div_2exp(temp.X, temp.X, shift);
        mpf_add(value, value, temp.X);
    };
    const auto check = [&](const ReturnMap::Pair &operand, uint32_t bits) {
        result.Target(bits);
        const auto radius = arithmetic.Multiply(result, left, operand);
        mpf_mul(temp.X, left.X, operand.X);
        mpf_mul(temp.Y, left.Y, operand.Y);
        mpf_sub(exact.X, temp.X, temp.Y);
        mpf_mul(temp.X, left.X, operand.Y);
        mpf_mul(temp.Y, left.Y, operand.X);
        mpf_add(exact.Y, temp.X, temp.Y);
        mpf_sub(temp.X, exact.X, result.X);
        mpf_sub(temp.Y, exact.Y, result.Y);
        mpf_abs(temp.X, temp.X);
        mpf_abs(temp.Y, temp.Y);
        mpf_add(temp.X, temp.X, temp.Y);
        ASSERT_TRUE(radius.IsFinite());
        if (mpf_sgn(temp.X))
            ASSERT_TRUE(RefOrbitErrorBound::Less(RefOrbitErrorBound::FromMpfUpper(temp.X), radius));
    };
    for (const int sign : {-1, 1}) {
        set(left.X, 1, 887);
        set(left.Y, sign, 439);
        set(right.X, -1, 563);
        set(right.Y, sign, 791);
        for (const auto bits : {64u, 192u, 512u, sourceBits}) {
            check(right, bits);
            check(left, bits);
        }
    }
    // Exact cancellation in both a sum and a difference.
    mpf_neg(left.Y, left.X);
    mpf_set(right.Y, right.X);
    check(right, 128);
    check(left, 128);
}

TEST(AdaptiveReturnMap_CpuAndBoundaries)
{
    // At small widths the adaptive recurrence runs entirely on the CPU.
    // A dyadic seed on an ST truncation boundary still satisfies the
    // renderer-spacing contract. A sign-ambiguous component never does.
    MPIRPrecision precision{512};
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    const HighPrecision x{-0.625}, y{0.25};
    const auto dyadic = CompareSamples<HDRFloat<double>>(x, y, 17, nullptr, backend);
    ASSERT_EQ(dyadic.CpuSteps, 17u);
    ASSERT_EQ(dyadic.GpuSamples, 0u);

    // Along the repelling fixed point a factor of roughly four per
    // step releases several whole limbs without reaching a GPU width.
    HighPrecision imaginary{1};
    mpf_div_2exp(imaginary.backend(), imaginary.backend(), 420);
    const auto shrinking =
        CompareSamples<HDRFloat<double>>(HighPrecision{-2}, imaginary, 170, nullptr, backend);
    ASSERT_EQ(shrinking.CpuSteps, 170u);
    ASSERT_TRUE(shrinking.PrecisionDrops > 1);
    ASSERT_EQ(shrinking.GpuSamples, 0u);

    // At x=-1/2 the next imaginary coordinate is exactly zero. The
    // nonzero propagated radius no longer proves its sign. The preceding
    // power-of-two sample is accepted, and the attempt stops at Z2.
    const auto crossing =
        CompareExpectedSamples<HDRFloat<double>>(HighPrecision{-0.5}, y, 3, nullptr, backend, 2);
    ASSERT_EQ(crossing.Direct, 1u);
    ASSERT_TRUE(std::string_view(crossing.FailureBoundary) == "zero crossing");
    HighPrecision tiny{1};
    mpf_div_2exp(tiny.backend(), tiny.backend(), 500);
    const auto rejected = CompareExpectedSamples<HDRFloat<float>>(x, tiny, 1, nullptr, backend, 1);
    ASSERT_EQ(rejected.Direct, 0u);
    ASSERT_TRUE(std::string_view(rejected.FailureComponent) == "imaginary");
    ASSERT_TRUE(std::string_view(rejected.FailureBoundary) == "zero crossing");
    ASSERT_EQ(rejected.GpuSamples, 0u);
}

TEST(AdaptiveReturnMap_CpuProjections)
{
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    constexpr uint64_t block = 16'045;
    const auto seed = CompareReturns<double>(28, 512, block, nullptr, backend);
    ASSERT_EQ(seed.Block, 0u);
    ASSERT_EQ(seed.CpuSteps, block);
    // Here gain minus accumulation allowance never frees a whole limb.
    // A map can still use narrower coefficients than the direct steps.
    ASSERT_EQ(seed.PrecisionDrops, 0u);
    ASSERT_EQ(seed.MinimumBits, seed.MaximumBits);
    const auto full = CompareReturns<float>(28, 512, 2 * block, nullptr, backend);
    ASSERT_EQ(full.Block, block);
    ASSERT_EQ(full.Levels, 1u);
    ASSERT_EQ(full.Endpoints, 1u);
    ASSERT_EQ(full.Repeated, block - 1);
    const auto partial = CompareReturns<HDRFloat<float>>(28, 512, 2 * block + 77, nullptr, backend);
    ASSERT_EQ(partial.Endpoints, 1u);
    ASSERT_EQ(partial.Repeated, block - 1 + 77);
    ASSERT_EQ(partial.CpuSteps, block);
    ASSERT_EQ(partial.GpuSamples, 0u);
    ASSERT_TRUE(partial.FitBits > 0 && partial.FitBits < partial.MaximumBits);
    ASSERT_TRUE(partial.Terms > 0 && partial.Terms <= 4);
    // View 29 reaches a short return after Z_26427, then trains a longer
    // map on the history that includes that first block and its tail.
    // CompareReturns also checks every HDR projection against MPIR.
    constexpr uint64_t shorter = 6'608;
    constexpr uint64_t longer = 52'859;
    const auto deep = CompareReturns<HDRFloat<double>>(29, 2'560, 2 * longer, nullptr, backend);
    ASSERT_EQ(deep.Block, longer);
    ASSERT_EQ(deep.Levels, 2u);
    ASSERT_EQ(deep.ShorterFits, 1u);
    ASSERT_EQ(deep.Endpoints, 2u);
    ASSERT_EQ(deep.Repeated, (shorter - 1) + (longer - 1));
    ASSERT_TRUE(deep.MinimumBits < deep.MaximumBits);
    ASSERT_EQ(deep.GpuSamples, 0u);
}

TEST(AdaptiveReturnMap_NonRecordShorterPlan)
{
    // Feed the planner a synthetic sequence of magnitudes. At the first
    // return, 2*depth bits of cancellation still leave a GPU-sized fit.
    // Later amplification makes a *shallower* return affordable, even
    // though there is room for only the original prefix at that point.
    constexpr int depth = 3'500;
    constexpr size_t length = ReturnMap::MinimumBlock;
    constexpr size_t stretch = 2 * depth + 400;
    constexpr size_t start = length + stretch + 1;
    ReturnMap::PrecisionHints hints{ReturnMap::FitCeiling + 2 * depth + 104};
    const auto half = RefOrbitErrorBound::PowerOfTwo(-1);
    const auto two = RefOrbitErrorBound::PowerOfTwo(1);
    const auto first = RefOrbitErrorBound::PowerOfTwo(-depth);
    const auto later = RefOrbitErrorBound::PowerOfTwo(-depth + 500);
    for (size_t j = 1; j < length; ++j)
        hints.Observe(half);
    ASSERT_FALSE(hints.Candidate<true>(length, start, first, true));
    hints.Observe(first);
    for (size_t j = 0; j < stretch; ++j)
        hints.Observe(two);

    // A short trial requires a ready wide history and a complete
    // endpoint. Rejected preconditions must not consume the length slot.
    ASSERT_FALSE(hints.Candidate<true>(start, length - 1, later, true));
    ASSERT_FALSE(hints.Candidate<true>(start, length, later, false));
    ASSERT_FALSE(hints.Candidate<false>(start, length, later, true));
    const auto plan = hints.Candidate<true>(start, length, later, true);
    ASSERT_TRUE(plan.has_value());
    ASSERT_EQ(plan->Length, length);
    ASSERT_TRUE(plan->Bits.front() < ReturnMap::FitCeiling);
    ASSERT_FALSE(hints.Candidate<true>(start, length, later, true));
}

TEST(AdaptiveReturnMap_InterpolationEnclosure)
{
    // F_2(t)=(c+t)^2+c, c=i/4. Three exact dyadic observations
    // determine it. Exercise a complex quotient and the explicit
    // analytic remainder with just two nodes as well.
    constexpr uint32_t bits = 512;
    MPIRPrecision precision{bits};
    ReturnMap::Pair zero(bits), first(bits), second(bits), target(bits);
    ReturnMap::Pair base(bits), x(bits), y(bits), out(bits);
    mpf_set_d(first.X, 0.0625);
    mpf_set_d(second.Y, -0.0625);
    mpf_set_d(target.X, 0.03125);
    mpf_set_d(target.Y, 0.03125);
    mpf_set_d(base.X, -0.0625);
    mpf_set_d(base.Y, 0.25);
    mpf_set_d(x.X, -0.05859375);
    mpf_set_d(x.Y, 0.28125);
    mpf_set_d(y.X, -0.03515625);
    mpf_set_d(y.Y, 0.25);
    ReturnMap::InterpolationDisk disk{-2, ReturnMap::StepNoise(bits)};
    ASSERT_TRUE(disk.Advance(RefOrbitErrorBound::PowerOfTwo(-2)));
    std::array<ReturnMap::ReturnObservation, 3> data{
        {{&zero, &base, {}}, {&first, &x, {}}, {&second, &y, {}}}};
    RefOrbitErrorBound error;
    const auto enclosed = [&] {
        ReturnMap::Pair exact(bits), delta(bits);
        mpf_set_d(exact.X, -0.078125);
        mpf_set_d(exact.Y, 0.267578125);
        const auto rounding = ReturnMap::Arithmetic::Subtract(delta, exact, out);
        return RefOrbitErrorBound::Less(ReturnMap::Sum(delta.Norm(), rounding), error);
    };
    ASSERT_TRUE(ReturnMap::InterpolateEndpoint(disk, data, target, out, error));
    ASSERT_TRUE(enclosed());
    ASSERT_TRUE(mpf_cmp_d(out.X, -0.078125) == 0 && mpf_cmp_d(out.Y, 0.267578125) == 0);
    ASSERT_TRUE(ReturnMap::InterpolateEndpoint(disk, {data.data(), 2}, target, out, error));
    ASSERT_TRUE(enclosed());
    // The two-node linear prediction really does miss the quadratic term.
    ASSERT_TRUE(mpf_cmp_d(out.X, -0.078125) != 0 || mpf_cmp_d(out.Y, 0.267578125) != 0);
    const auto clean = error;
    data[1].Radius = RefOrbitErrorBound::PowerOfTwo(0);
    ASSERT_TRUE(ReturnMap::InterpolateEndpoint(disk, {data.data(), 2}, target, out, error));
    ASSERT_TRUE(RefOrbitErrorBound::Less(clean, error));
    data[2].Node = data[1].Node;
    ASSERT_FALSE(ReturnMap::InterpolateEndpoint(disk, data, target, out, error));
    ASSERT_FALSE(ReturnMap::InterpolateEndpoint(disk, {}, target, out, error));
    mpf_set_d(target.X, 0.125);
    ASSERT_FALSE(ReturnMap::InterpolateEndpoint(disk, {data.data(), 2}, target, out, error));
}

TEST(AdaptiveReturnMap_InterpolationClusteredNodes)
{
    // Distinct near returns can have the same leading binary64 words.
    // Exercise all node counts, including the nine observations used by
    // View 32 fits. Evaluate F_4(t) independently by three squarings from
    // c+t. The dyadic inputs have at most 96 fractional bits, so the
    // degree-eight results fit exactly in the wider oracle.
    constexpr uint32_t oracleBits = 1'024;
    constexpr uint32_t evaluationBits = 512;
    constexpr unsigned gapBits = 96;
    constexpr size_t count = ReturnMap::SparseReturns::MaxNodes + 1;
    MPIRPrecision precision{oracleBits};
    ReturnMap::Pair c(oracleBits), target(oracleBits), exact(oracleBits), delta(oracleBits);
    mpf_set_d(c.Y, 0.25);
    mpf_set_d(target.X, 0x1p-32);
    mpf_set_d(target.Y, -0x1p-31);
    const auto evaluate = [&](const ReturnMap::Pair &node, ReturnMap::Pair &value) {
        ReturnMap::Pair squares(oracleBits);
        mpf_set(value.X, node.X);
        mpf_add(value.Y, node.Y, c.Y);
        for (int j = 1; j < 4; ++j) {
            mpf_mul(squares.X, value.X, value.X);
            mpf_mul(squares.Y, value.Y, value.Y);
            mpf_mul(value.Y, value.Y, value.X);
            mpf_mul_2exp(value.Y, value.Y, 1);
            mpf_add(value.Y, value.Y, c.Y);
            mpf_sub(value.X, squares.X, squares.Y);
        }
    };
    evaluate(target, exact);

    // With |c|=1/4 the unperturbed prefix stays inside radius 1/2.
    ReturnMap::InterpolationDisk disk{-3, ReturnMap::StepNoise(oracleBits)};
    for (int j = 1; j < 4; ++j)
        ASSERT_TRUE(disk.Advance(RefOrbitErrorBound::PowerOfTwo(-1)));
    std::array<std::optional<ReturnMap::Pair>, count> nodes, values;
    std::array<ReturnMap::ReturnObservation, count> observations{};
    ReturnMap::Pair out(evaluationBits);
    RefOrbitErrorBound error;
    for (size_t i = 0; i < count; ++i) {
        auto &node = nodes[i].emplace(oracleBits);
        auto &value = values[i].emplace(oracleBits);
        if (i) {
            mpf_set_ui(delta.X, static_cast<unsigned long>(i));
            mpf_div_2exp(delta.X, delta.X, gapBits);
            mpf_add(node.X, target.X, delta.X);
            mpf_set(node.Y, target.Y);
            ASSERT_EQ(mpf_get_d(node.X), mpf_get_d(target.X));
            ASSERT_TRUE(mpf_cmp(node.X, target.X) > 0);
        }
        evaluate(node, value);
        observations[i] = {&node, &value, {}};
        ASSERT_TRUE(
            ReturnMap::InterpolateEndpoint(disk, {observations.data(), i + 1}, target, out, error));
        const auto rounding = ReturnMap::Arithmetic::Subtract(delta, exact, out);
        ASSERT_TRUE(RefOrbitErrorBound::Less(ReturnMap::Sum(delta.Norm(), rounding), error));
    }
    // All terms of F_4 are now represented. Require at least half the
    // working bits to rule out a vacuous enclosure from lost differences.
    constexpr int requiredBits = evaluationBits / 2;
    ASSERT_TRUE(RefOrbitErrorBound::Less(error, RefOrbitErrorBound::PowerOfTwo(-requiredBits)));
}

TEST(AdaptiveReturnMap_InterpolationPreflight)
{
    // Exercise the rejection paths without a GPU. Identical tiny inputs
    // cannot determine a divided difference, even when every word of the
    // synthetic prefix has ample margin. No trial may extend that prefix.
    constexpr auto length = ReturnMap::SparseReturns::MinimumLength;
    constexpr uint32_t bits = 512;
    constexpr auto format = RefOrbitSampleFormat::Hdr64;
    MPIRPrecision precision{bits};
    ReturnMap::Pair point(bits);
    mpf_set_d(point.X, 0x1p-200);
    mpf_set_d(point.Y, -0x1p-201);
    const auto gain = RefOrbitErrorBound::PowerOfTwo(0);
    ReturnMap::ProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    for (size_t j = 0; j < length; ++j)
        prefix.Append({0.125, 0.125, 0, 0}, gain, stats);
    const auto populate = [&](ReturnMap::SparseReturns &returns) {
        returns.Record(length, point, {}, 0);
        returns.Record(2 * length, point, {}, std::nullopt);
    };

    ReturnMap::SparseReturns trial(bits, bits, format, stats);
    populate(trial);
    ASSERT_EQ(stats.SparseAnchors, 2u);
    bool cancelled = false;
    ASSERT_EQ(trial.Prepare(2 * length, length - 1, prefix, gain, cancelled), 0u);
    ASSERT_EQ(stats.InterpolationAttempts, 0u);
    ASSERT_EQ(trial.Prepare(2 * length, length, prefix, gain, cancelled), 0u);
    ASSERT_FALSE(cancelled);
    ASSERT_EQ(stats.InterpolationRejected, 1u);
    ASSERT_EQ(stats.InterpolationBlocks, 0u);
    ASSERT_EQ(prefix.Size(), length);

    // An ordinary gate can pass yet lack the additional 1/32 spacing
    // required for an interior. A length containing this row is ineligible.
    RefOrbitReturnMapStats tightStats;
    ReturnMap::SparseReturns tight(bits, bits, format, tightStats);
    ReturnMap::Pair edge(bits);
    mpf_set_ui(edge.X, 1);
    mpf_set_ui(edge.Y, 1);
    const auto radius = RefOrbitErrorBound::FromProjection(63.0 / 64.0, -53);
    ReturnMap::SampleEnvelope gate;
    ASSERT_TRUE(gate.Accept(edge.X, format, radius, tightStats));
    tight.CheckMargin(1, edge, radius, {}, {1.0, 1.0, 0, 0});
    populate(tight);
    ASSERT_EQ(tightStats.SparseAnchors, 0u);

    // Stop while scanning the prefix, before an endpoint can be installed.
    RefOrbitReturnMapStats stoppedStats;
    ReturnMap::SparseReturns stopped(bits, bits, format, stoppedStats);
    populate(stopped);
    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    const auto result = stopped.Prepare(2 * length, length, prefix, gain, cancelled);
    monitor.ResetStopCalculating();
    ASSERT_EQ(result, 0u);
    ASSERT_TRUE(cancelled);
    ASSERT_EQ(stoppedStats.InterpolationBlocks, 0u);
    ASSERT_EQ(prefix.Size(), length);
}

TEST(AdaptiveReturnMap_FrozenPrefix)
{
    // A run ends before its own anchor. A differing deep word may
    // immediately start another run, even at equal numerical value
    // with different stored HDR words.
    constexpr size_t anchor = ReturnMap::MinimumBlock;
    const auto far = RefOrbitErrorBound::PowerOfTwo(0);
    const auto nearOrigin = RefOrbitErrorBound::PowerOfTwo(-ReturnMap::MinimumDepth - 1);
    const OrbitStorage::Blocks::Sample word{0.75, -0.625, 0, 0};
    const OrbitStorage::Blocks::Sample deep{0.75, -0.625, -100, -100};
    const OrbitStorage::Blocks::Sample scaled{1.5, -1.25, -101, -101};
    ReturnMap::ProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    for (size_t j = 1; j < anchor; ++j)
        ASSERT_FALSE(prefix.Append(j == 1 ? deep : word, j == 1 ? nearOrigin : far, stats));
    ASSERT_FALSE(prefix.Append(deep, nearOrigin, stats));
    ASSERT_TRUE(prefix.Active());
    ASSERT_FALSE(prefix.Append(scaled, nearOrigin, stats));
    ASSERT_TRUE(prefix.Active());
    // The first predicted sample has 2|Z| just below 2^-99.
    // Keep two 64-bit limbs, respecting both the horizon and grid.
    ASSERT_EQ(prefix.GuardReduction(512, 1024, 0), 512u);
    ASSERT_EQ(prefix.GuardReduction(512, 1024, 1), 640u);
    ASSERT_EQ(prefix.GuardReduction(512, 576, 1), 576u);
    ASSERT_EQ(prefix.GuardReduction(1024, 512, 1), 1024u);
    for (size_t j = 0; j < anchor; ++j) {
        const auto expected = prefix.Get(j);
        const auto source = prefix.Append(expected, j && j + 1 < anchor ? far : nearOrigin, stats);
        ASSERT_TRUE(source.has_value());
        ASSERT_EQ(*source, j);
    }
    ASSERT_EQ(stats.PrefixRuns, 1u);
    ASSERT_EQ(stats.LongestPrefix, anchor);
    ASSERT_EQ(stats.LongestPrefixStart, anchor + 1);
    // The last deep match is a new anchor, so the next source is row
    // zero, not the preceding run's anchor.
    ASSERT_TRUE(prefix.Active());
    ASSERT_TRUE(prefix.Expected() == deep);
    const auto source = prefix.Append(deep, nearOrigin, stats);
    ASSERT_TRUE(source.has_value());
    ASSERT_EQ(*source, 0u);
    ASSERT_EQ(stats.PrefixRuns, 2u);
}

// Exercise the host side of both GPU capture layouts on CPU-only hosts.
// Only the two leading limbs are used. Supply extra low words to catch
// addressing bugs and a nonzero row to check the batch stride.
class PrefixCapture {
public:
    void
    Set(mpf_srcptr x, mpf_srcptr y)
    {
        const auto store = [&](size_t component, mpf_srcptr value) {
            const auto leading = OrbitPublication::ReadLeading(value);
            SetComponent(component, leading.Window, leading.Exponent, mpf_sgn(value) < 0);
        };
        store(0, x);
        store(1, y);
    }

    void
    Set(const OrbitStorage::Blocks::Sample &word)
    {
        const auto store = [&](size_t component, double mantissa, int32_t scale) {
            int exponent;
            const auto magnitude = std::frexp(std::abs(mantissa), &exponent);
            SetComponent(component,
                         static_cast<uint64_t>(std::ldexp(magnitude, 64)),
                         int64_t(exponent) + scale,
                         std::signbit(mantissa));
        };
        store(0, word.X, word.Ex);
        store(1, word.Y, word.Ey);
    }

    void
    SetComponent(size_t component, uint64_t leading, int64_t exponent, bool negative)
    {
        auto *row = m_Window.Row(1);
        row[component] = static_cast<uint32_t>(2 * exponent + int64_t(negative));
        auto *top = row + (component + 1) * m_Window.Words;
        top[0] = static_cast<uint32_t>(leading);
        top[1] = static_cast<uint32_t>(leading >> 32);
    }

    bool
    Check(RefOrbitSampleFormat format,
          const OrbitStorage::Blocks::Sample &word,
          RefOrbitErrorBound error,
          RefOrbitErrorBound &z)
    {
        return ReturnMap::ProjectionPrefix::Check(m_Window, 1, format, word, error, z);
    }

private:
    static constexpr uint32_t width = 4;
    std::array<uint32_t, 4 * (width + 1)> m_Storage{};
    HpShark::CaptureWindow m_Window{m_Storage.data(), width};
};

TEST(AdaptiveReturnMap_PrefixCaptureBoundaries)
{
    PrefixCapture capture;
    RefOrbitErrorBound z;
    for (const auto format : {RefOrbitSampleFormat::Hdr32,
                              RefOrbitSampleFormat::Hdr64,
                              RefOrbitSampleFormat::Native32,
                              RefOrbitSampleFormat::Native64}) {
        const bool single =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32;
        const bool hdr = format == RefOrbitSampleFormat::Hdr32 || format == RefOrbitSampleFormat::Hdr64;
        const int scale = hdr ? -100'000 : 0;
        const int digits = single ? 24 : 53;
        const OrbitStorage::Blocks::Sample pair{0.75, -0.625, scale, scale};
        capture.Set(pair);
        ASSERT_TRUE(capture.Check(format, pair, {}, z));
        ASSERT_TRUE(RefOrbitErrorBound::Less(RefOrbitErrorBound::PowerOfTwo(scale - 1), z));
        ASSERT_TRUE(RefOrbitErrorBound::Less(z, RefOrbitErrorBound::PowerOfTwo(scale)));
        const auto tooWide = RefOrbitErrorBound::PowerOfTwo(scale - digits - 3);
        ASSERT_FALSE(capture.Check(format, pair, tooWide, z));
        ASSERT_TRUE(capture.Check(format, pair, RefOrbitErrorBound::PowerOfTwo(scale - digits - 4), z));

        auto wrong = pair;
        wrong.Y = -wrong.Y;
        ASSERT_FALSE(capture.Check(format, wrong, {}, z));
        wrong = pair;
        ++wrong.Ex;
        ASSERT_FALSE(capture.Check(format, wrong, {}, z));

        // Do not rely on a rounded-to-even tie, a smaller neighboring
        // binade, or an uninitialized/zero stop marker from either kernel.
        constexpr uint64_t base = uint64_t{3} << 62;
        const uint64_t half = uint64_t{1} << (63 - digits);
        capture.SetComponent(0, base + half, scale, false);
        ASSERT_FALSE(capture.Check(format, pair, {}, z));
        capture.SetComponent(0, base - half, scale, false);
        ASSERT_FALSE(capture.Check(format, pair, {}, z));
        capture.SetComponent(0, base + half / 2, scale, false);
        ASSERT_TRUE(capture.Check(format, pair, {}, z));
        capture.SetComponent(0, 0, scale, false);
        ASSERT_FALSE(capture.Check(format, pair, {}, z));
        wrong = pair;
        wrong.X = 0.5;
        capture.Set(wrong);
        ASSERT_FALSE(capture.Check(format, wrong, {}, z));
    }
}

// Use an independent finite MPIR orbit as a source for the window reader.
// The test never uploads data to the device. It checks each accepted word
// against the unrounded coordinate as well as its actual published bits.
template <class T>
void
CheckView32Windows(const HighPrecision &cx, const HighPrecision &cy, uint64_t count)
{
    constexpr bool single = std::is_same_v<T, HDRFloat<float>>;
    constexpr auto format = single ? RefOrbitSampleFormat::Hdr32 : RefOrbitSampleFormat::Hdr64;
    ReturnMap::ProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    PrefixCapture capture;
    SpacingOracle oracle;
    const auto bits = static_cast<uint32_t>(cx.precisionInBits());
    ReturnMap::PrecisionHints hints{bits};
    uint32_t proposal{}, guarded{};
    HighPrecision x{cx}, y{cy}, sum, diff, next;
    for (uint64_t i = 1; i <= count; ++i) {
        const auto word = OrbitStorage::Blocks::Sample::Capture(
            ProjectOrbitSample<T>(x.backend()).Published, ProjectOrbitSample<T>(y.backend()).Published);
        auto z = ReturnMap::Magnitude(x.backend(), y.backend());
        const auto exactZ = z;
        capture.Set(x.backend(), y.backend());
        if (prefix.Active() && capture.Check(format, prefix.Expected(), {}, z)) {
            ++stats.PrefixFast;
            ASSERT_TRUE(prefix.Expected() == word);
            ASSERT_TRUE(oracle.Within(x.backend(), word.X, word.Ex, single ? 24 : 53));
            ASSERT_TRUE(oracle.Within(y.backend(), word.Y, word.Ey, single ? 24 : 53));
            ASSERT_FALSE(RefOrbitErrorBound::Less(z, exactZ));
        } else {
            z = exactZ;
        }
        const auto offset = prefix.Append(word, z, stats);
        if (offset) {
            ASSERT_TRUE(*offset < i - 1);
            ASSERT_TRUE(prefix.Get(*offset) == word);
        }
        // At a hypothetical downshift after the first batch, the
        // predicted Z_1901 contraction is just ahead. Verify against
        // subsequent *actual* MPIR samples, independently of the GPU.
        hints.Observe(exactZ);
        constexpr size_t anchor = 17'726;
        if (i == anchor + ReturnMap::BatchSize) {
            proposal = hints.NextBits(i);
            guarded = prefix.GuardReduction(proposal, bits, count - i);
            ASSERT_TRUE(guarded > proposal);
            ASSERT_TRUE(guarded <= bits);
        }
        if (i == anchor + 1'901) {
            ASSERT_TRUE(proposal < hints.NextBits(i));
            ASSERT_TRUE(guarded >= hints.NextBits(i));
        }
        // The earlier 8,861-step return breaks at the smaller 1,901
        // endpoint. A later 17,726-step return can go much further.
        if (i == 8'861 + 1'901 || i == 17'726 + 8'861)
            ASSERT_FALSE(offset.has_value());
        mpf_mul_2exp(sum.backend(), x.backend(), 1);
        mpf_mul(next.backend(), sum.backend(), y.backend());
        mpf_add(next.backend(), next.backend(), cy.backend());
        mpf_add(sum.backend(), x.backend(), y.backend());
        mpf_sub(diff.backend(), x.backend(), y.backend());
        mpf_mul(x.backend(), sum.backend(), diff.backend());
        mpf_add(x.backend(), x.backend(), cx.backend());
        mpf_swap(y.backend(), next.backend());
    }
    Log::LogLine(__FILE__, __LINE__)
        << "View 32 MPIR windows HDR" << (single ? 32 : 64) << " samples=" << count
        << " matched=" << stats.PrefixSamples << " fast=" << stats.PrefixFast
        << " longest=" << stats.LongestPrefix << " after=" << stats.LongestPrefixStart
        << " proposed_bits=" << proposal << " guarded_bits=" << guarded;
    ASSERT_TRUE(stats.PrefixRuns > 1);
    ASSERT_EQ(stats.LongestPrefixStart, 17'726u);
    ASSERT_EQ(stats.LongestPrefix, 8'860u);
    ASSERT_TRUE(stats.PrefixFast > 20'000);
    ASSERT_TRUE(stats.PrefixFast <= stats.PrefixSamples);
    ASSERT_EQ(prefix.Bytes(), count * sizeof(OrbitStorage::Blocks::Sample));
}

// A local Imagina reference is optional. Its rounded samples exercise
// long-distance addressing, mismatches and the capture reader, not the
// accuracy of the original high-precision generator. The independent MPIR
// checks above cover arithmetic, including the actual unrounded input.
void
CheckView32Trace(const std::filesystem::path &path)
{
    RenderTests::ScopedDirectory directory{"AdaptiveReturnMap_View32Trace"};
    MPIRPrecision precision{256};
    Fractal camera{32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetOrbitStorage(OrbitStorage::Options{});
    RefOrbitCalc cache{camera, UINT64_MAX};
    cache.SetOptions(AddPointOptions::EnableWithoutSave);
    RecommendedSettings settings;
    const auto *base = cache.LoadOrbit(ImaginaSettings::UseSaved,
                                       CompressToDisk::MaxCompressionImagina,
                                       camera.GetRenderAlgorithm(),
                                       path.wstring(),
                                       &settings);
    const auto check = [&]<class I>() {
        const auto *orbit = cache.GetLast<I, HDRFloat<double>, PerturbExtras::Disable>();
        ASSERT_TRUE(orbit && base == orbit);
        constexpr size_t period = 22'680'804;
        ASSERT_EQ(orbit->GetCountOrbitEntries(), period + 1);
        const auto *data = orbit->GetOrbitData();
        ASSERT_TRUE(data);
        PrefixCapture capture;
        ReturnMap::ProjectionPrefix prefix;
        RefOrbitReturnMapStats stats;
        uint64_t originalMatches{};
        for (size_t i = 1; i <= period; ++i) {
            // Imagina's corrected sum can have an unreduced mantissa.
            // Feed that value to the capture as stored. For the independent
            // publication oracle use the [1,2) layout of HDR64 produced
            // by ProjectOrbitSample, preserving every significand bit.
            const auto raw = OrbitStorage::Blocks::Sample::Capture(data[i].x, data[i].y);
            capture.Set(raw);
            auto x = data[i].x;
            auto y = data[i].y;
            HdrReduce(x);
            HdrReduce(y);
            const auto sample = OrbitStorage::Blocks::Sample::Capture(x, y);
            RefOrbitErrorBound z;
            if (prefix.Active() &&
                capture.Check(RefOrbitSampleFormat::Hdr64, prefix.Expected(), {}, z)) {
                ASSERT_TRUE(prefix.Expected() == sample);
                ++stats.PrefixFast;
            } else {
                // The fixture contains full dyadics, so an upward power
                // of two per coordinate suffices to propose a new return.
                const auto component = [](double value, int32_t scale) {
                    int exponent;
                    std::frexp(value, &exponent);
                    return RefOrbitErrorBound::PowerOfTwo(int64_t(scale) + exponent);
                };
                z = RefOrbitErrorBound::Norm(component(sample.X, sample.Ex),
                                             component(sample.Y, sample.Ey));
            }
            const auto source = prefix.Append(sample, z, stats);
            if (source) {
                ASSERT_TRUE(*source < i - 1);
                ASSERT_TRUE(prefix.Get(*source) == sample);
                const auto &old = data[*source + 1];
                originalMatches += raw == OrbitStorage::Blocks::Sample::Capture(old.x, old.y);
            }
        }
        Log::LogLine(__FILE__, __LINE__)
            << "View 32 Imagina HDR double replay, samples=" << period << " runs=" << stats.PrefixRuns
            << " matched=" << stats.PrefixSamples << " fast=" << stats.PrefixFast
            << " original_words=" << originalMatches << " longest=" << stats.LongestPrefix
            << " after=" << stats.LongestPrefixStart;
        ASSERT_TRUE(originalMatches <= stats.PrefixSamples);
        ASSERT_TRUE(stats.PrefixSamples > period / 2);
        ASSERT_TRUE(stats.PrefixFast > period / 2);
        ASSERT_TRUE(stats.LongestPrefix > 1'000'000);
        ASSERT_TRUE(stats.LongestPrefixStart > 1'000'000);
    };
    if (settings.GetIterType() == IterTypeEnum::Bits64)
        check.template operator()<uint64_t>();
    else
        check.template operator()<uint32_t>();
}

TEST(AdaptiveReturnMap_View32Prefix)
{
    constexpr uint64_t count = 26'600;
    constexpr mp_bitcnt_t bits = 12'224;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(32, bits, count);
    CheckView32Windows<HDRFloat<float>>(cx, cy, count);
    CheckView32Windows<HDRFloat<double>>(cx, cy, count);
    if (const auto trace = Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW32_TRACE"))
        CheckView32Trace(std::filesystem::absolute(*trace));
}

TEST(AdaptiveReturnMap_View32ShorterFit)
{
    // This subproblem still has enough precision to follow the 17,726
    // near return to its first new endpoint, but fits entirely on the CPU.
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    constexpr uint64_t count = 26'600;
    const auto run = []<class T>() {
        const auto stats = CompareReturns<T>(32, 12'224, count, nullptr, backend);
        ASSERT_EQ(stats.GpuSamples, 0u);
        ASSERT_TRUE(stats.ShorterFits > 0);
        ASSERT_EQ(stats.Block, 8'861u);
        ASSERT_TRUE(stats.Endpoints > 0);
        ASSERT_TRUE(stats.Repeated >= 8'860u);
    };
    run.template operator()<HDRFloat<float>>();
    run.template operator()<HDRFloat<double>>();
}

// A return can round correctly today while losing thousands of *relative*
// bits at the next close approach to zero. Force each degree through the
// actual polynomial evaluator, independent of the scheduler's proposals.
// The oracle advances once in ST order. Only projected prefix rows and
// three endpoint continuations survive, never a full array of MPIR states.
void
CheckView32DelayedFailure(uint32_t bits)
{
    constexpr uint64_t start = 17'726;
    constexpr uint64_t length = 8'861;
    constexpr uint64_t endpoint = start + length;
    constexpr uint64_t last = 2 * start;
    constexpr auto format = RefOrbitSampleFormat::Hdr64;
    const auto noise = ReturnMap::StepNoise(bits);
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(32, bits, last);
    ReturnMap::Pair direct(bits), base(bits), seed(bits), fitted(bits), delta(bits), scratch(bits);
    ReturnMap::ScratchRows<OrbitStorage::Blocks::Sample> prefix;
    ReturnMap::SampleEnvelope gate;
    RefOrbitReturnMapStats stats;
    const auto word = [](const ReturnMap::Pair &z) {
        return OrbitStorage::Blocks::Sample::Capture(
            ProjectOrbitSample<HDRFloat<double>>(z.X).Published,
            ProjectOrbitSample<HDRFloat<double>>(z.Y).Published);
    };
    const auto advance = [&](ReturnMap::Pair &z) {
        mpf_mul_2exp(scratch.X, z.X, 1);
        mpf_mul(scratch.Y, scratch.X, z.Y);
        mpf_add(scratch.Y, scratch.Y, cy.backend());
        mpf_add(scratch.X, z.X, z.Y);
        mpf_sub(z.Y, z.X, z.Y);
        mpf_mul(z.X, scratch.X, z.Y);
        mpf_add(z.X, z.X, cx.backend());
        mpf_swap(z.Y, scratch.Y);
    };

    struct Trial {
        ReturnMap::ReturnPolynomial Map;
        ReturnMap::Pair State;
        RefOrbitErrorBound Radius;
        uint64_t FirstMismatch{};
        uint64_t FirstRejected{};
        double EndpointLogError{};
    };
    const auto trial = [&](size_t terms) {
        ReturnMap::FitPlan plan;
        plan.Length = length;
        plan.Terms = terms;
        plan.FullWidth = true;
        // The squared displacement suppresses each successive power by
        // about 2,248 bits. Keep more than three terms' worth of precision
        // so the discarded powers dominate coefficient rounding.
        plan.Bits.fill(ReturnMap::WholeLimbs(9'500));
        // log2 |Z_start| is about -3530.25. Check membership in Step().
        plan.Domain = RefOrbitErrorBound::PowerOfTwo(-3'530);
        return Trial{ReturnMap::ReturnPolynomial{plan, noise}, ReturnMap::Pair{bits}, {}};
    };
    std::array<Trial, 3> trials{trial(1), trial(2), trial(3)};
    for (uint64_t i = 1; i <= last; ++i) {
        advance(direct);
        if (i < length) {
            prefix.Append(word(direct));
            for (auto &probe : trials) {
                // Variation prepares the old coefficient norms for Advance.
                probe.Map.Variation();
                ASSERT_TRUE(probe.Map.Advance(direct, {}, nullptr));
            }
        } else if (i == length)
            base.Set(direct);
        else if (i == start)
            seed.Set(direct);
        else if (i > start && i < endpoint)
            ASSERT_TRUE(prefix.Get(i - start - 1) == word(direct));
        if (i < endpoint)
            continue;

        const auto expected = word(direct);
        if (i == endpoint)
            ASSERT_FALSE(expected == word(base));
        for (auto &probe : trials) {
            auto &z = probe.State;
            if (i == endpoint) {
                ASSERT_TRUE(probe.Map.Step(base, {}, seed, {}, fitted, probe.Radius));
                // Copy into the original grid. Widening does not reset the error.
                mpf_set(z.X, fitted.X);
                mpf_set(z.Y, fitted.Y);
            } else {
                const auto factor = ReturnMap::Sum(ReturnMap::Twice(z.Norm()), probe.Radius);
                probe.Radius = ReturnMap::Sum(ReturnMap::Product(factor, probe.Radius), noise);
                advance(z);
            }
            if (!probe.FirstMismatch && !(word(z) == expected))
                probe.FirstMismatch = i;
            if (!probe.FirstRejected && (!gate.Accept(z.X, format, probe.Radius, stats) ||
                                         !gate.Accept(z.Y, format, probe.Radius, stats)))
                probe.FirstRejected = i;
            if (i != endpoint && i != last)
                continue;
            mpf_sub(delta.X, z.X, direct.X);
            mpf_sub(delta.Y, z.Y, direct.Y);
            ASSERT_TRUE(RefOrbitErrorBound::Less(delta.Norm(), probe.Radius));
            const double relative = delta.Norm().Log2() - direct.Norm().Log2();
            if (i == endpoint) {
                ASSERT_TRUE(relative < -2'000);
                ASSERT_EQ(probe.FirstRejected, 0u);
                probe.EndpointLogError = relative;
                continue;
            }

            const auto degree = probe.Map.Plan().Terms;
            Log::LogLine(__FILE__, __LINE__)
                << "View 32 delayed return bits=" << bits << " terms=" << degree << " log2_relative_at_"
                << endpoint << "=" << probe.EndpointLogError << " log2_relative_at_" << last << "="
                << relative << " log2_absolute_at_" << last << "=" << delta.Norm().Log2()
                << " first_mismatch=" << probe.FirstMismatch
                << " first_rejected=" << probe.FirstRejected;
            // The short fit may be refused conservatively. It must never
            // certify the later gross error. The cubic still has ample room.
            ASSERT_TRUE(std::abs(relative - probe.EndpointLogError - 5'804) < 2);
            if (degree < 3) {
                ASSERT_EQ(probe.FirstMismatch, last);
                ASSERT_TRUE(probe.FirstRejected > endpoint && probe.FirstRejected <= last);
                ASSERT_TRUE(relative > 1'000);
            } else {
                ASSERT_EQ(probe.FirstMismatch, 0u);
                ASSERT_EQ(probe.FirstRejected, 0u);
                ASSERT_TRUE(relative < -900);
            }
        }
    }
}

TEST(AdaptiveReturnMap_View32DelayedFailure)
{
    CheckView32DelayedFailure(22'016);
    CheckView32DelayedFailure(32'768);
}

TEST(HybridReturnMap_RealAxisDeclinesCapture)
{
    // A zero component has no open conversion bin. The seed check must
    // handle this branch without even querying CUDA on CPU-only hosts.
    MPIRPrecision precision{512};
    HighPrecision cx{-1}, cy{0};
    const auto stats = ExpectHybridRestart<double>(cx, cy, 100, 1);
    ASSERT_EQ(stats.GpuSamples, 0u);
    ASSERT_EQ(stats.Direct, 0u);
    ASSERT_EQ(stats.Replayed, 0u);
}

namespace {

void
CheckHybridProjections()
{
    constexpr auto hybrid = RefOrbitBackend::HybridReturnMap;
    constexpr uint64_t block = 16'045;
    // Stop on the candidate, on the next return and between endpoints.
    const auto first = CompareReturns<float>(28, 512, block, nullptr, hybrid);
    ASSERT_EQ(first.GpuSamples, block);
    ASSERT_EQ(first.Endpoints, 0u);
    ASSERT_EQ(first.Block, 0u);
    const auto second = CompareReturns<double>(28, 512, 2 * block, nullptr, hybrid);
    ASSERT_EQ(second.Direct, block);
    ASSERT_EQ(second.Endpoints, 1u);
    ASSERT_EQ(second.Repeated, block - 1);
    const auto partial = CompareReturns<HDRFloat<float>>(28, 512, 4 * block + 37, nullptr, hybrid);
    ASSERT_EQ(partial.Direct, block);
    ASSERT_EQ(partial.Endpoints, 3u);
    ASSERT_EQ(partial.Repeated, 3 * (block - 1) + 37);
    ASSERT_EQ(partial.Replayed, 0u);
    ASSERT_TRUE(partial.MinimumHeadroom > 0);
    // Beyond the native binary64 exponent range, compare both HDR fields.
    constexpr uint64_t deepBlock = 52'859;
    const auto deep = CompareReturns<HDRFloat<double>>(29, 2'560, 19 * deepBlock, nullptr, hybrid);
    ASSERT_EQ(deep.Block, deepBlock);
    ASSERT_EQ(deep.Direct, deepBlock);
    ASSERT_EQ(deep.Endpoints, 18u);
    ASSERT_EQ(deep.Replayed, 0u);
}

void
CheckHybridEscape(mp_bitcnt_t bits, bool transform)
{
    MPIRPrecision precision{bits};
    // A non-dyadic point escapes on the third probe of a seven-item
    // batch. Both kernels must credit it once and stop before another
    // speculative product. No replay or partial suffix is allowed.
    HighPrecision x{1}, y{1};
    mpf_div_ui(x.backend(), x.backend(), 3);
    mpf_div_ui(y.backend(), y.backend(), 5);
    mpf_add_ui(x.backend(), x.backend(), 1);
    const auto failed = ExpectHybridRestart<HDRFloat<double>>(x, y, 7, 3);
    ASSERT_EQ(failed.Transform, transform);
    ASSERT_EQ(failed.GpuSamples, 3u);
    ASSERT_EQ(failed.Direct, 2u);
}

void
CheckHybridRecovery()
{
    CheckHybridEscape(512, false);
    CheckHybridEscape(131'136, true);

    MPIRPrecision precision{512};
    // A dyadic point is exactly on a truncation boundary, so a nonzero
    // radius cannot certify the first sample. Recovery needs no replay.
    HighPrecision a{-0.5}, b{0.25};
    const auto gap = ExpectHybridRestart<double>(a, b, 150, 1);
    ASSERT_TRUE(gap.GpuSamples > 0);
    ASSERT_EQ(gap.Direct, 0u);
    ASSERT_TRUE(gap.SeedProjectionMatches == true);
    ASSERT_TRUE(std::string_view(gap.FailureComponent) == "real");
    ASSERT_EQ(gap.Replayed, 0u);
    ASSERT_EQ(gap.Block, 0u);
}

// Exercise the real cache and storage adapters as well as the isolated
// engine. The restarted orbit, including z0, must be the ordinary producer's
// complete stream. There is no ST equivalence assertion for GPU rounding.
template <class T, class SubType>
RefOrbitReturnMapStats
CompareRestart(Fractal &camera,
               RefOrbitBackend hybrid,
               const HighPrecision &cx,
               const HighPrecision &cy,
               uint32_t bits,
               uint32_t limit,
               uint64_t failure,
               RefOrbitBackend expected,
               OrbitStorage::Mode storage)
{
    constexpr auto extras = PerturbExtras::Disable;
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(limit);
    camera.SetOrbitStorage({storage});
    RefOrbitCalc calculator{camera, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::DontSave);
    calculator.SetReferencePrecisionOverride(bits);
    const auto build = [&](RefOrbitBackend backend) {
        calculator.SetPerturbationAlg(backend);
        calculator.ResetGuess(cx, cy);
        calculator.AddPerturbationReferencePoint<uint32_t,
                                                 T,
                                                 SubType,
                                                 extras,
                                                 RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
        const auto *result = calculator.GetLast<uint32_t, T, extras>();
        ASSERT_TRUE(result != nullptr);
        const auto &key = result->GetReferencePrecisionKey();
        ASSERT_TRUE(key.Backend == backend);
        ASSERT_TRUE(key.Generator == expected);
        ASSERT_EQ(key.RequestedBits, bits);
        ASSERT_TRUE(result->GetOrbitStorage().Method == storage);
        ASSERT_TRUE(key.ReturnMap.has_value() == (backend == hybrid));
        OrbitStorage::Reader reader{*result};
        std::vector<OrbitStorage::Blocks::Sample> words;
        for (size_t i = 0; i < result->GetCountOrbitEntries(); ++i) {
            T x, y;
            result->GetComplex(reader, i, x, y);
            words.push_back(OrbitStorage::Blocks::Sample::Capture(x, y));
        }
        return std::pair{result->GetPeriodMaybeZero(), words};
    };
    const auto ordinary = build(expected);
    ASSERT_TRUE(ordinary.second.size() > failure);
    ASSERT_TRUE(ordinary == build(hybrid));
    const auto *replacement = calculator.GetLast<uint32_t, T, extras>();
    const auto &stats = *replacement->GetReferencePrecisionKey().ReturnMap;
    ASSERT_EQ(stats.Adaptive, hybrid == RefOrbitBackend::AdaptiveReturnMap);
    ASSERT_EQ(stats.FailureIndex, failure);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints + stats.Tail, failure - 1);
    return stats;
}

void
CheckHybridRestart()
{
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    // Crossing the radius-four boundary leaves two certified samples to
    // discard. The replacement owns the first sample and the escape test.
    for (const uint32_t bits : {512u, 131'136u}) {
        MPIRPrecision working{bits};
        HighPrecision x{1}, y{1};
        mpf_div_ui(x.backend(), x.backend(), 3);
        mpf_div_ui(y.backend(), y.backend(), 5);
        mpf_add_ui(x.backend(), x.backend(), 1);
        const auto expected = bits == 512 ? RefOrbitBackend::GpuDirect : RefOrbitBackend::GPU;
        const auto stats =
            CompareRestart<HDRFloat<double>, double>(camera,
                                                     RefOrbitBackend::HybridReturnMap,
                                                     x,
                                                     y,
                                                     bits,
                                                     7,
                                                     3,
                                                     expected,
                                                     OrbitStorage::Mode::LosslessFmaBitmap);
        ASSERT_EQ(stats.Transform, expected == RefOrbitBackend::GPU);
        ASSERT_EQ(stats.GpuSamples, 3u);
    }
    // Native output has no ordinary GPU writer. The same transaction
    // therefore uses the ST generator, independently of the GPU product.
    CompareRestart<double, double>(camera,
                                   RefOrbitBackend::HybridReturnMap,
                                   HighPrecision{-0.5},
                                   HighPrecision{0.25},
                                   512,
                                   13,
                                   1,
                                   RefOrbitBackend::STPeriodicity,
                                   OrbitStorage::Mode::Uncompressed);
}

void
CheckAdaptiveRestart()
{
    // The low-width CPU stage cannot certify this small imaginary sign.
    // A GPU-supported writer must contain the entire ordinary replacement,
    // while a native writer receives the complete independent ST stream.
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    MPIRPrecision working{512};
    HighPrecision x{-0.5}, y{1};
    mpf_div_2exp(y.backend(), y.backend(), 500);
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    const auto stats = CompareRestart<HDRFloat<double>, double>(
        camera, backend, x, y, 512, 13, 1, RefOrbitBackend::GpuDirect, OrbitStorage::Mode::LosslessFma);
    ASSERT_EQ(stats.GpuSamples, 0u);
    ASSERT_TRUE(std::string_view(stats.FailureBoundary) == "zero crossing");
    CompareRestart<double, double>(camera,
                                   backend,
                                   x,
                                   y,
                                   512,
                                   13,
                                   1,
                                   RefOrbitBackend::STPeriodicity,
                                   OrbitStorage::Mode::Uncompressed);
}

void
CheckHybridPublication()
{
    // Exercise the cache and the mapped writer, including a cancelled
    // attempt with no older entry to mask an accidental publication.
    RenderTests::ScopedDirectory scratch{"HybridReturnMap_Publication"};
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.SetIterType(IterTypeEnum::Bits32);
    const HighPrecision x{-0.5}, y{0.25};
    const PointZoomBBConverter view{
        x, y, HighPrecision{"1e20"}, PointZoomBBConverter::TestMode::Enabled};
    camera.SetOfflineView(view);
    camera.SetNumIterations<uint32_t>(17);
    camera.SetOrbitStorage({OrbitStorage::Mode::Uncompressed});
    RefOrbitCalc calculator{camera, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::EnableWithSave);
    calculator.SetReferencePrecisionOverride(512);
    calculator.SetPerturbationAlg(RefOrbitBackend::HybridReturnMap);
    calculator.ResetGuess(x, y);
    constexpr auto extras = PerturbExtras::Disable;
    const auto get = [&] {
        return calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                HDRFloat<double>,
                                                                double,
                                                                extras,
                                                                RefOrbitCalc::Extras::None>(
            camera.GetPtz());
    };
    const auto files = [](const char *extension) {
        return std::ranges::count_if(std::filesystem::directory_iterator{"."}, [&](const auto &entry) {
            return entry.path().extension() == extension;
        });
    };

    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    const auto *cancelled = get();
    monitor.ResetStopCalculating();
    ASSERT_TRUE(cancelled == nullptr);
    const auto *last = calculator.GetLast<uint32_t, HDRFloat<double>, extras>();
    ASSERT_TRUE(last == nullptr);
    ASSERT_EQ(files(".FullOrbit"), 0);
    ASSERT_EQ(files(".met"), 0);

    // Both dyadic seed components touch control boundaries. The first
    // attempt must leave no files, and the next lookup must reuse the
    // successful replacement under the requested manual backend.
    const auto *result = get();
    ASSERT_TRUE(result != nullptr);
    const auto &key = result->GetReferencePrecisionKey();
    ASSERT_TRUE(key.Backend == RefOrbitBackend::HybridReturnMap);
    ASSERT_TRUE(key.Generator == RefOrbitBackend::GpuDirect);
    ASSERT_TRUE(key.ReturnMap.has_value());
    ASSERT_EQ(key.ReturnMap->FailureIndex, 1u);
    const auto generation = result->GetGenerationNumber();
    const auto *again = get();
    ASSERT_TRUE(again != nullptr);
    ASSERT_EQ(again->GetGenerationNumber(), generation);
    RefOrbitDetails details;
    calculator.GetSomeDetails(details);
    ASSERT_TRUE(details.Cached);
    ASSERT_TRUE(details.Generator == key.Generator);
    ASSERT_TRUE(details.PerturbationAlg.find("hybrid restart at Z1") != std::string::npos);
    ASSERT_EQ(files(".FullOrbit"), 1);
    ASSERT_EQ(files(".met"), 1);
}

void
CheckHybridSeedWindow()
{
    // The preset has |Re c| around 2^-26577. Im c lies just below one,
    // with more leading ones than the capture holds. Separate clipping radii let
    // the tiny real component pass, while the other interval touches 1.
    constexpr mp_bitcnt_t bits = 380'544;
    constexpr uint32_t count = 11;
    MPIRPrecision precision{bits};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(30, false);
    const auto [cx, cy] = ReturnCenter(30, bits, count);
    const auto stats = CompareRestart<HDRFloat<float>, float>(camera,
                                                              RefOrbitBackend::HybridReturnMap,
                                                              cx,
                                                              cy,
                                                              bits,
                                                              count,
                                                              1,
                                                              RefOrbitBackend::GPU,
                                                              OrbitStorage::Mode::Uncompressed);
    ASSERT_TRUE(stats.SeedProjectionMatches == true);
    ASSERT_TRUE(std::string_view(stats.FailureComponent) == "imaginary");
    ASSERT_TRUE(std::string_view(stats.FailureBoundary) == "upper_magnitude");
    ASSERT_TRUE(stats.FractionBits > 0);
    ASSERT_EQ(stats.FailureGapLog2, -static_cast<double>(stats.FractionBits));
    ASSERT_TRUE(stats.FailureErrorLog2 >= stats.FailureGapLog2);
    ASSERT_EQ(stats.GpuSamples, count);
}

void
CheckHybridLateRecovery()
{
    // The quartic loses the signs of both components at this near return.
    // Compare both projections of every sample through the subsequent tail.
    constexpr auto hybrid = RefOrbitBackend::HybridReturnMap;
    constexpr uint64_t count = 600'000;
    constexpr uint64_t block = 8'571;
    constexpr uint64_t endpoints = 57;
    const auto stats = CompareReturns<HDRFloat<double>>(15, 1'024, count, nullptr, hybrid);
    // A later candidate has fewer remaining samples than its training
    // length. Continue the tail instead of fitting an unused outer map.
    ASSERT_EQ(stats.Levels, 1u);
    ASSERT_EQ(stats.Block, block);
    ASSERT_EQ(stats.Direct, block);
    ASSERT_EQ(stats.Endpoints, endpoints);
    ASSERT_EQ(stats.Repeated, endpoints * (block - 1));
    ASSERT_EQ(stats.Tail, count - (endpoints + 1) * block);
    ASSERT_TRUE(stats.GpuSamples >= block && stats.GpuSamples < 2 * block);
    ASSERT_EQ(stats.Retries, 1u);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_TRUE(stats.Rebases > 0);
}

void
CheckHybridRetryBoundary()
{
    // The speculative retry must do no work before the first ambiguous
    // sample and must still publish it if it is the last requested sample.
    constexpr auto hybrid = RefOrbitBackend::HybridReturnMap;
    constexpr uint64_t probe = View15TailProbe;
    const auto before = CompareReturns<double>(15, 1'024, probe - 1, nullptr, hybrid);
    const auto at = CompareReturns<double>(15, 1'024, probe, nullptr, hybrid);
    ASSERT_EQ(before.Retries, 0u);
    ASSERT_EQ(before.Replayed, 0u);
    ASSERT_EQ(at.Retries, 1u);
    ASSERT_EQ(at.Replayed, 0u);
    ASSERT_EQ(at.Tail, before.Tail + 1);
    ASSERT_EQ(at.GpuSamples, before.GpuSamples);
    ASSERT_EQ(at.Endpoints, before.Endpoints);
    ASSERT_EQ(at.Direct, before.Direct);

    // The rebuilt state must survive another near return and its next
    // square. Also exercise the narrower projection with an HDR exponent.
    const auto second = CompareReturns<HDRFloat<float>>(15, 1'024, 2 * probe + 1, nullptr, hybrid);
    ASSERT_EQ(second.Retries, 1u);
    ASSERT_EQ(second.Replayed, 0u);
    // With a complete additional repetition available, the recovered
    // endpoint starts a second level. It reuses the entire first prefix,
    // including previously mapped interiors, then one final partial row.
    ASSERT_EQ(second.Block, probe);
    ASSERT_EQ(second.Levels, at.Levels + 1);
    ASSERT_EQ(second.Tail, at.Tail);
    ASSERT_EQ(second.Repeated, at.Repeated + probe);
    ASSERT_EQ(second.Endpoints, at.Endpoints + 1);
    ASSERT_EQ(second.GpuSamples, at.GpuSamples);

    // A narrower ST target has a larger irreducible step allowance.
    // The retry is inconclusive here. Discard the attempt without
    // recomputing any of the already certified samples on the CPU.
    constexpr uint64_t suffix = 3;
    MPIRPrecision precision{384};
    const auto [cx, cy] = ReturnCenter(15, 384, probe + suffix);
    // Compare against the identical target width. Different widths may
    // fit different domains, changing the last completed endpoint.
    const auto lowPrefix = CompareSamples<HDRFloat<double>>(cx, cy, probe - 1, nullptr, hybrid);
    ASSERT_EQ(lowPrefix.Retries, 0u);
    const auto failed = ExpectHybridRestart<HDRFloat<double>>(cx, cy, probe + suffix, probe);
    ASSERT_EQ(failed.Retries, 1u);
    ASSERT_EQ(failed.Replayed, 0u);
    ASSERT_EQ(failed.Direct, failed.Block);
    ASSERT_EQ(failed.Direct, lowPrefix.Direct);
    ASSERT_EQ(failed.Endpoints, lowPrefix.Endpoints);
    ASSERT_EQ(failed.Repeated, lowPrefix.Repeated);
    ASSERT_EQ(failed.Tail, lowPrefix.Tail);
}

void
CheckHybridRetryCancellation()
{
    // Request cancellation between the last valid sample and the rejected
    // probe. No timing race with a GPU launch or a background timer is needed.
    constexpr mp_bitcnt_t bits = 1'024;
    constexpr auto limit = View15TailProbe;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(15, bits, limit);
    const auto plan = RefOrbitBackendPolicy::PlanGpu(RefOrbitBackend::HybridReturnMap, 0, bits, limit);
    ASSERT_TRUE(plan.Gpu.has_value());
    ReturnMap::HybridReference hybrid(
        cx.backend(), cy.backend(), limit, RefOrbitSampleFormat::Native64, *plan.Gpu);
    for (uint64_t index = 1; index < limit; ++index)
        ASSERT_TRUE(hybrid.Next(index).From != ReturnMap::Reference::Source::Cancelled);

    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    const auto sample = hybrid.Next(limit);
    monitor.ResetStopCalculating();
    ASSERT_TRUE(sample.From == ReturnMap::Reference::Source::Cancelled);
    const auto stats = hybrid.Finish();
    ASSERT_EQ(stats.Retries, 1u);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints + stats.Tail, limit - 1);
}

void
CheckReturnMapPixels(RefOrbitBackend experiment)
{
    // At the preset's full zoom a short render is uniform. At this wider
    // scale the same center still requires the retry, periodicity stops
    // precisely on that probe, and the pixels have distinct escape counts.
    RenderTests::ScopedDirectory scratch{experiment == RefOrbitBackend::HybridReturnMap
                                             ? "HybridReturnMap_RetryPixels"
                                             : "AdaptiveReturnMap_Pixels"};
    constexpr size_t width = 48;
    constexpr size_t height = 32;
    constexpr uint64_t limit = 3'200'000;
    constexpr mp_bitcnt_t bits = 1'024;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(15, bits, limit);
    const PointZoomBBConverter view{
        cx, cy, HighPrecision{"1e100"}, PointZoomBBConverter::TestMode::Enabled};
    const auto render = [&](RenderAlgorithmEnum algorithm,
                            OrbitStorage::Mode storage,
                            RefOrbitBackend backend) {
        Fractal camera{width, height, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
        camera.GetRenderPool()->Drain();
        camera.SetResultsAutosave(AddPointOptions::DontSave);
        camera.SetPerturbationAlg(backend);
        camera.ResetDimensions(width, height, 1);
        camera.SetIterType(IterTypeEnum::Bits64);
        camera.SetOfflineView(view);
        camera.SetNumIterations<uint64_t>(limit);
        ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
        camera.SetOrbitStorage({storage});
        camera.CalcFractal(true);
        ASSERT_EQ(camera.SaveCurrentFractal(L"retry.png", true, SaveOverwritePolicy::SkipExisting), 0);
        camera.CleanupThreads(true);
        ASSERT_TRUE(std::filesystem::remove("retry.png"));

        camera.GetRenderPool()->Drain();
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_TRUE(details.Generator == backend);
        ASSERT_TRUE(details.Storage == storage);
        ASSERT_TRUE(details.LASize > 0);
        // Internal counts include the synthetic zero before the first sample.
        ASSERT_EQ(details.InternalPeriodMaybeZero, View15TailProbe + 1);
        ASSERT_EQ(details.UncompressedIters, View15TailProbe + 1);
        if (backend == experiment) {
            ASSERT_TRUE(details.ReturnMap.has_value());
            ASSERT_EQ(details.ReturnMap->Adaptive, experiment == RefOrbitBackend::AdaptiveReturnMap);
            ASSERT_EQ(details.ReturnMap->FailureIndex, 0u);
            ASSERT_TRUE(details.ReturnMap->Repeated > 0);
            if (experiment == RefOrbitBackend::HybridReturnMap)
                ASSERT_EQ(details.ReturnMap->Retries, 1u);
            ASSERT_EQ(details.ReturnMap->Replayed, 0u);
        }
        std::vector<uint64_t> pixels;
        pixels.reserve(width * height);
        for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < width; ++x)
                pixels.push_back(camera.GetCurIters().GetItersArrayValSlow(x, y));
        return pixels;
    };
    const auto check = [&](RenderAlgorithmEnum algorithm, OrbitStorage::Mode storage) {
        const auto expected = render(algorithm, storage, RefOrbitBackend::STPeriodicity);
        ASSERT_TRUE(std::ranges::any_of(expected, [&](uint64_t v) { return v != expected.front(); }));
        // Pixel parity for this fixture is stronger than the bounded mode
        // guarantees in general. Its one-ULP contract ends before storage.
        ASSERT_TRUE(expected == render(algorithm, storage, experiment));
    };
    check(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2, OrbitStorage::Mode::Uncompressed);
    check(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3, OrbitStorage::Mode::LosslessFmaBitmap);
}

void
CheckHybridTransform()
{
    // Just above the largest Direct window, span two full transform
    // batches and a partial one. Matching ST must not rely on recovery.
    constexpr uint64_t count = 2 * 1'024 + 11;
    const auto stats =
        CompareReturns<HDRFloat<double>>(12, 131'136, count, nullptr, RefOrbitBackend::HybridReturnMap);
    ASSERT_TRUE(stats.Transform);
    ASSERT_EQ(stats.GpuSamples, count);
    ASSERT_EQ(stats.Direct, count);
    ASSERT_EQ(stats.Replayed, 0u);
}

void
CheckHybridView12()
{
    // Compare every control and publication word through the last period
    // probe, including the irregular tail. No golden image or timing gate.
    constexpr uint64_t period = 1'903'002;
    constexpr uint64_t block = 116'694;
    const auto result =
        CompareReturns<HDRFloat<double>>(12, 22'464, period, nullptr, RefOrbitBackend::HybridReturnMap);
    ASSERT_EQ(result.Block, block);
    ASSERT_TRUE(result.Levels >= 2);
    ASSERT_TRUE(result.Direct < block);
    ASSERT_TRUE(result.GpuSamples >= result.Direct && result.GpuSamples < block);
    ASSERT_EQ(result.Replayed, 0u);
    ASSERT_TRUE(result.Endpoints > 15);
    ASSERT_TRUE(result.Repeated >= 15 * (block - 1));
    ASSERT_TRUE(result.Tail >= period - 16 * block);
    ASSERT_TRUE(result.Rebases > 0);
    ASSERT_TRUE(result.MinimumHeadroom > 0);
}

// These compare unrounded MPIR states, including coordinates too small for
// native binary64. There are no render-time assertions or machine timings.
void
CheckAdaptiveView32Capture()
{
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    // Cross both the break at +1,901 and the longer repeat at +8,861.
    // Include the mismatching endpoint and ordinary rows after the break.
    constexpr uint64_t count = 26'600;
    const auto check = [&]<class T>(uint32_t bits, bool transform) {
        const auto stats = CompareReturns<T>(32, bits, count, nullptr, backend);
        ASSERT_EQ(stats.Direct, count);
        ASSERT_EQ(stats.Transform, transform);
        ASSERT_EQ(transform ? stats.TransformSteps : stats.DirectSteps, count);
        ASSERT_EQ(stats.LongestPrefixStart, 17'726u);
        ASSERT_EQ(stats.LongestPrefix, 8'860u);
        ASSERT_TRUE(stats.PrefixFast > 20'000);
        ASSERT_TRUE(stats.PrefixFast <= stats.PrefixSamples);
        ASSERT_TRUE(stats.PrefixSamples <= stats.Direct);
        ASSERT_EQ(stats.Repeated, 0u);
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(OrbitStorage::Blocks::Sample));
    };

    // Stay on the same side of the product crossover even after the
    // precision reductions. Both GPU products share the capture layout.
    const auto run = [&]<class T>() {
        check.template operator()<T>(32'768, false);
        check.template operator()<T>(131'072, true);
    };
    run.template operator()<HDRFloat<float>>();
    run.template operator()<HDRFloat<double>>();

    // Opt in to the much larger independent ST products at the preset's
    // actual precision. The length remains the same fixed prefix.
    if (Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW32_WIDE") == "1") {
        MPIRPrecision precision{256};
        const auto preset = GetViewPreset(32, count, 0, 0);
        const PointZoomBBConverter view{
            preset.minX, preset.minY, preset.maxX, preset.maxY, PointZoomBBConverter::TestMode::Enabled};
        const auto bits =
            ReturnMap::WholeLimbs(static_cast<uint32_t>(Fractal::GetPrecision(view, false)));
        check.template operator()<HDRFloat<double>>(bits, true);
    }
}

// Exercise the actual reference builder and period detector without
// rendering pixels or building LA tables. Full-length validation uses
// the same disk-backed storage as an interactive reference. The complete
// independent ST oracle is restricted to the short capture test above.
void
CheckAdaptiveView32Orbit()
{
    const bool full = Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW32_FULL") == "1";
    constexpr uint32_t period = 22'680'804;
    // Leave room past the expected terminal probe so the iteration limit
    // alone cannot satisfy the period assertion.
    const uint32_t limit = full ? period + 1'024 : 26'600;
    const uint32_t count = full ? period : limit;
    RenderTests::ScopedDirectory scratch{"AdaptiveReturnMap_View32Orbit"};
    MPIRPrecision precision{256};
    Fractal camera{128, 128, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(32, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(limit);
    camera.SetOrbitStorage({OrbitStorage::Mode::Uncompressed});
    RefOrbitCalc calculator{camera, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::EnableWithoutSave);
    calculator.SetPerturbationAlg(RefOrbitBackend::AdaptiveReturnMap);
    calculator.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
    calculator.AddPerturbationReferencePoint<uint32_t,
                                             HDRFloat<double>,
                                             double,
                                             PerturbExtras::Disable,
                                             RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
    const auto *result = calculator.GetLast<uint32_t, HDRFloat<double>, PerturbExtras::Disable>();
    ASSERT_TRUE(result);
    const auto &key = result->GetReferencePrecisionKey();
    ASSERT_TRUE(key.Generator == RefOrbitBackend::AdaptiveReturnMap);
    ASSERT_TRUE(key.ReturnMap.has_value());
    const auto &stats = *key.ReturnMap;
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(result->GetCountOrbitEntries(), count + 1);
    ASSERT_EQ(result->GetPeriodMaybeZero(), full ? period + 1 : 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints + stats.Tail, count);
    ASSERT_TRUE(stats.TransformSteps > 0);
    ASSERT_TRUE(stats.PrefixFast > stats.Direct / 2);
    ASSERT_TRUE(stats.PrefixFast <= stats.PrefixSamples);
    ASSERT_TRUE(stats.PrefixSamples <= stats.Direct);
    if (full) {
        ASSERT_TRUE(stats.InterpolationBlocks > 0);
        ASSERT_TRUE(stats.InterpolationRows > 0);
        ASSERT_EQ(stats.InterpolationBlocks + stats.InterpolationRejected, stats.InterpolationAttempts);
        ASSERT_TRUE(stats.GpuSamples < count - 1);
    }

    // Validate the reported longest run from the final published words,
    // including the exponents and the first different pair after it.
    ASSERT_EQ(stats.LongestPrefixStart, full ? 13'610'031u : 17'726u);
    ASSERT_EQ(stats.LongestPrefix, full ? 4'538'868u : 8'860u);
    const auto *data = result->GetOrbitData();
    ASSERT_TRUE(data);
    const auto word = [&](uint64_t i) {
        return OrbitStorage::Blocks::Sample::Capture(data[i].x, data[i].y);
    };
    for (uint64_t j = 1; j <= stats.LongestPrefix; ++j)
        ASSERT_TRUE(word(j) == word(stats.LongestPrefixStart + j));
    const auto mismatch = stats.LongestPrefix + 1;
    ASSERT_TRUE(stats.LongestPrefixStart + mismatch <= count);
    ASSERT_FALSE(word(mismatch) == word(stats.LongestPrefixStart + mismatch));

    if (!full)
        return;

    // An independent cold GPU reference covers the entire production
    // trajectory, including the last resume. This is a fixture comparison,
    // not a proof that Auto and Adaptive must round identically. Retain
    // both file-backed orbits, with separate caches and no LA or pixels.
    RefOrbitCalc baseline{camera, UINT64_MAX};
    baseline.SetOptions(AddPointOptions::EnableWithoutSave);
    baseline.SetPerturbationAlg(RefOrbitBackend::Auto);
    baseline.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
    baseline.AddPerturbationReferencePoint<uint32_t,
                                           HDRFloat<double>,
                                           double,
                                           PerturbExtras::Disable,
                                           RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
    const auto *normal = baseline.GetLast<uint32_t, HDRFloat<double>, PerturbExtras::Disable>();
    ASSERT_TRUE(normal);
    const auto &source = normal->GetReferencePrecisionKey();
    ASSERT_TRUE(source.Generator == RefOrbitBackend::GPU ||
                source.Generator == RefOrbitBackend::GpuDirect);
    ASSERT_EQ(source.WorkingBits, key.WorkingBits);
    ASSERT_EQ(normal->GetPeriodMaybeZero(), period + 1);
    ASSERT_EQ(normal->GetCountOrbitEntries(), count + 1);
    const auto *expected = normal->GetOrbitData();
    ASSERT_TRUE(expected);
    const auto neighbors = [](double a, int32_t ea, double b, int32_t eb) {
        // HDR significands are normalized. Align across a binade carry
        // with an exact power of two before comparing adjacent words.
        if (std::abs(int64_t(ea) - eb) > 1)
            return false;
        a = std::ldexp(a, ea < eb ? -1 : 0);
        b = std::ldexp(b, eb < ea ? -1 : 0);
        return std::nextafter(a, b) == b;
    };
    size_t different = 0;
    for (uint64_t i = 0; i <= count; ++i) {
        const auto a = word(i);
        const auto b = OrbitStorage::Blocks::Sample::Capture(expected[i].x, expected[i].y);
        if (a == b)
            continue;
        ++different;
        ASSERT_TRUE(neighbors(a.X, a.Ex, b.X, b.Ex));
        ASSERT_TRUE(neighbors(a.Y, a.Ey, b.Y, b.Ey));
    }
    Log::LogLine(__FILE__, __LINE__) << "View 32 HDR double vs Auto: " << different << " / " << count + 1
                                     << " different sample pairs, all within one step";
}

void
CheckAdaptiveInterpolation()
{
    // At these precisions the same preset supplies the first few useful
    // pairs early enough for a full independent MPIR oracle. Continue
    // beyond the last endpoint so an off-by-one resume fails as well.
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    const auto check = [](const RefOrbitReturnMapStats &stats, uint64_t count) {
        ASSERT_TRUE(stats.SparseAnchors > 0);
        ASSERT_TRUE(stats.InterpolationBlocks > 0);
        ASSERT_EQ(stats.InterpolationBlocks + stats.InterpolationRejected, stats.InterpolationAttempts);
        ASSERT_TRUE(stats.InterpolationRows > 0);
        ASSERT_EQ(stats.InterpolationRows, stats.Repeated);
        ASSERT_EQ(stats.InterpolationBlocks, stats.Endpoints);
        ASSERT_TRUE(stats.GpuSamples < count - 1);
        ASSERT_EQ(stats.Replayed, 0u);
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(OrbitStorage::Blocks::Sample) + stats.SparseBytes);
    };
    constexpr uint64_t first = 160'000;
    const auto direct = CompareReturns<HDRFloat<double>>(32, 51'968, first, nullptr, backend);
    check(direct, first);
    ASSERT_TRUE(direct.DirectSteps > 0);
    ASSERT_EQ(direct.LongestJump, 17'726u);
    constexpr uint64_t second = 340'000;
    const auto transformed = CompareReturns<HDRFloat<float>>(32, 74'048, second, nullptr, backend);
    check(transformed, second);
    ASSERT_TRUE(transformed.TransformSteps > 0);
    ASSERT_TRUE(transformed.InterpolationBlocks >= 2);
}

void
CheckAdaptiveDeepPrefix()
{
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    // The full independent MPIR comparison does three 380k-bit
    // products per row. Keep it opt-in for ordinary GPU test runs.
    constexpr uint64_t period = 669'772;
    const bool full = Platform::EnvironmentVariable("FS_RETURN_MAP_LONG") == "1";
    const uint64_t count = full ? period : 11;
    const auto stats = CompareReturns<HDRFloat<float>>(30, 380'544, count, nullptr, backend);
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_TRUE(stats.Transform);
    ASSERT_EQ(stats.TransformSteps, count);
    ASSERT_TRUE(stats.MaximumCaptureBits < stats.MaximumBits);
    if (full) {
        ASSERT_TRUE(stats.GpuSamples >= count);
        ASSERT_TRUE(stats.PrecisionDrops > 0);
        ASSERT_TRUE(stats.PrecisionRises > 0);
        ASSERT_TRUE(stats.CheckpointRestores > 0);
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(OrbitStorage::Blocks::Sample) + stats.SparseBytes);
    } else {
        ASSERT_EQ(stats.GpuSamples, count);
    }
}

// c = -2 + i*2^-k shadows the repelling fixed point 2. The derivative
// grows by nearly four per step while y stays small. The ordinary schedule
// therefore crosses product boundaries without a forced precision override.
void
CheckAdaptiveHandoffs()
{
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    const auto run = [&](uint32_t bits, mp_bitcnt_t depth, uint64_t count) {
        MPIRPrecision precision{bits};
        HighPrecision x{-2}, y{1};
        mpf_div_2exp(y.backend(), y.backend(), depth);
        const auto stats = CompareSamples<HDRFloat<double>>(x, y, count, nullptr, backend);
        ASSERT_EQ(stats.Direct, count);
        ASSERT_EQ(stats.FailureIndex, 0u);
        ASSERT_EQ(stats.BackendChanges, 1u);
        ASSERT_TRUE(stats.PrecisionDrops > 0);
        ASSERT_TRUE(stats.DirectSteps > 0);
        return stats;
    };
    // Just above the sustained Direct width, followed by a single
    // transition after the first complete capture batch.
    const auto wide = run(71'744, 60'000, 1'087);
    ASSERT_TRUE(wide.TransformSteps > 0);
    ASSERT_EQ(wide.CpuSteps, 0u);
    // Well below the smallest effective device window after five
    // batches. Comparison continues across individually stepped samples.
    const auto narrow = run(12'288, 11'264, 5'185);
    ASSERT_EQ(narrow.TransformSteps, 0u);
    ASSERT_TRUE(narrow.CpuSteps > 0);
}

void
CheckAdaptivePrecision()
{
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    // This orbit has no useful map. Validate both reductions against ST
    // through the terminal probe, including the handoff to a smaller
    // storage bucket. No wide training tape should be materialized.
    constexpr uint64_t count = 69'078;
    const auto stats = CompareReturns<HDRFloat<float>>(13, 14'784, count, nullptr, backend);
    ASSERT_EQ(stats.DirectSteps, count);
    ASSERT_EQ(stats.Levels, 0u);
    ASSERT_TRUE(stats.MinimumBits < stats.MaximumBits);
    ASSERT_TRUE(stats.PrecisionDrops > 1);
    ASSERT_TRUE(stats.MaximumCaptureBits < stats.MinimumBits);
    ASSERT_EQ(stats.ScratchBytes, count * sizeof(OrbitStorage::Blocks::Sample) + stats.SparseBytes);
}

void
CheckAdaptiveBlocks()
{
    constexpr auto backend = RefOrbitBackend::AdaptiveReturnMap;
    const auto single = CompareReturns<HDRFloat<float>>(14, 21'824, 116'694, nullptr, backend);
    ASSERT_TRUE(single.Levels > 0 && single.Repeated > single.Direct);
    ASSERT_TRUE(single.DirectSteps > 0);
    // The wide training pass must preserve all the already issued
    // words. An increase in arithmetic width on the resumed GPU stage
    // must not reset the uncertainty inherited from the return.
    ASSERT_TRUE(single.MaximumCaptureBits > single.MinimumCaptureBits);
    ASSERT_TRUE(single.PrecisionDrops > 1);
    ASSERT_TRUE(single.PrecisionRises > 0);
    ASSERT_TRUE(single.CheckpointRestores > 1);
    ASSERT_TRUE(single.Parallel);
    // The long block includes shorter mapped interiors. Compare the
    // bounded float projection through the irregular final tail too.
    constexpr uint64_t block = 116'694;
    constexpr uint64_t period = 1'903'002;
    const auto nested = CompareReturns<HDRFloat<float>>(12, 22'464, period, nullptr, backend);
    ASSERT_EQ(nested.Block, block);
    ASSERT_TRUE(nested.Levels >= 2);
    ASSERT_TRUE(nested.Repeated >= 15 * (block - 1));
    ASSERT_TRUE(nested.Direct < block);
    ASSERT_TRUE(nested.Tail > 0);
    ASSERT_EQ(nested.Replayed, 0u);
}

const bool adaptiveInterpolation = TestFramework::RegisterCase(
    "AdaptiveReturnMap_Interpolation", CheckAdaptiveInterpolation, true, "", false);
const bool adaptiveView32Orbit = TestFramework::RegisterCase(
    "AdaptiveReturnMap_View32Orbit", CheckAdaptiveView32Orbit, true, "", false);
const bool adaptiveView32Capture = TestFramework::RegisterCase(
    "AdaptiveReturnMap_View32Capture", CheckAdaptiveView32Capture, true, "", false);
const bool adaptivePrefix = TestFramework::RegisterCase(
    "AdaptiveReturnMap_DeepPrefix", CheckAdaptiveDeepPrefix, true, "", false);
const bool adaptiveHandoffs =
    TestFramework::RegisterCase("AdaptiveReturnMap_Handoffs", CheckAdaptiveHandoffs, true, "", false);
const bool adaptivePrecision =
    TestFramework::RegisterCase("AdaptiveReturnMap_Precision", CheckAdaptivePrecision, true, "", false);
const bool adaptiveBlocks =
    TestFramework::RegisterCase("AdaptiveReturnMap_Blocks", CheckAdaptiveBlocks, true, "", false);
const bool adaptiveStorage = TestFramework::RegisterCase(
    "AdaptiveReturnMap_StorageAndPeriodicity",
    [] { CheckStorageAndPeriodicity(RefOrbitBackend::AdaptiveReturnMap); },
    true,
    "",
    false);
const bool adaptiveWaypoints = TestFramework::RegisterCase(
    "AdaptiveReturnMap_WaypointWords",
    [] { CheckWaypointWords(RefOrbitBackend::AdaptiveReturnMap); },
    true,
    "",
    false);

const bool hybridRestart =
    TestFramework::RegisterCase("HybridReturnMap_Restart", CheckHybridRestart, true, "", false);
const bool hybridPublication =
    TestFramework::RegisterCase("HybridReturnMap_Publication", CheckHybridPublication, true, "", false);
const bool hybridSeedWindow =
    TestFramework::RegisterCase("HybridReturnMap_SeedWindow", CheckHybridSeedWindow, true, "", false);
const bool hybridProjections =
    TestFramework::RegisterCase("HybridReturnMap_Projections", CheckHybridProjections, true, "", false);
const bool hybridRecovery =
    TestFramework::RegisterCase("HybridReturnMap_Recovery", CheckHybridRecovery, true, "", false);
const bool hybridStorage = TestFramework::RegisterCase(
    "HybridReturnMap_StorageAndPeriodicity",
    [] { CheckStorageAndPeriodicity(RefOrbitBackend::HybridReturnMap); },
    true,
    "",
    false);
const bool hybridWaypoints = TestFramework::RegisterCase(
    "HybridReturnMap_WaypointWords",
    [] { CheckWaypointWords(RefOrbitBackend::HybridReturnMap); },
    true,
    "",
    false);
const bool hybridLateRecovery = TestFramework::RegisterCase(
    "HybridReturnMap_LateRecovery", CheckHybridLateRecovery, true, "", false);
const bool hybridRetryBoundary = TestFramework::RegisterCase(
    "HybridReturnMap_RetryBoundary", CheckHybridRetryBoundary, true, "", false);
const bool hybridRetryCancellation = TestFramework::RegisterCase(
    "HybridReturnMap_RetryCancellation", CheckHybridRetryCancellation, true, "", false);
const bool hybridRetryPixels = TestFramework::RegisterCase(
    "HybridReturnMap_RetryPixels",
    [] { CheckReturnMapPixels(RefOrbitBackend::HybridReturnMap); },
    true,
    "",
    false);
const bool adaptivePixels = TestFramework::RegisterCase(
    "AdaptiveReturnMap_Pixels",
    [] { CheckReturnMapPixels(RefOrbitBackend::AdaptiveReturnMap); },
    true,
    "",
    false);
const bool adaptiveRestart =
    TestFramework::RegisterCase("AdaptiveReturnMap_Restart", CheckAdaptiveRestart, true, "", false);
const bool hybridTransform =
    TestFramework::RegisterCase("HybridReturnMap_Transform", CheckHybridTransform, true, "", false);
const bool hybridView12 =
    TestFramework::RegisterCase("HybridReturnMap_View12", CheckHybridView12, true, "", false);

} // namespace

TEST(CertifiedReturnMap_ManualSelection)
{
    constexpr auto experiment = RefOrbitBackend::CertifiedReturnMap;
    ASSERT_TRUE(RefOrbitBackendPolicy::InvalidatesCache(RefOrbitBackend::Auto, experiment));
    ASSERT_TRUE(RefOrbitBackendPolicy::InvalidatesCache(experiment, RefOrbitBackend::STPeriodicity));
    ASSERT_FALSE(RefOrbitBackendPolicy::IsGpu(experiment));
    ASSERT_FALSE(RefOrbitBackendPolicy::RequiresReuse(experiment));
    const auto &algorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
    for (const bool gpu : {false, true}) {
        for (const auto bits : {256u, 512u, 4096u, 8192u, 32'768u, 1'000'000u}) {
            ASSERT_TRUE(RefOrbitBackendPolicy::ResolveAuto(bits, gpu, algorithm, 16) != experiment);
        }
    }
}

} // namespace FractalShark::Tests
