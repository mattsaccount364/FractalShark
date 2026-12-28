#include "TestFramework.h"

#include "AbortMonitor.h"
#include "CertifiedReturnMap.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "FeatureFinder.h"
#include "FeatureSummary.h"
#include "Fractal.h"
#include "FractalViewPresets.h"
#include "HybridArithmetic.h"
#include "HybridReturnMap.h"
#include "NewtonCertificate.h"
#include "NewtonReturnMap.h"
#include "NewtonTemporaries.h"
#include "OrbitStorageBlockBuilder.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "RefOrbitPublication.h"
#include "RenderAlgorithm.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ReturnMapStorage.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <bit>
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

std::pair<HighPrecision, HighPrecision>
ReturnCenter(size_t view, mp_bitcnt_t bits, uint64_t count)
{
    const auto box = GetViewPreset(view, count, 0, 0);
    // Preset parsing temporarily selects four million bits. Set the actual
    // test width explicitly, including the parameter and every scratch value.
    HighPrecision::defaultPrecisionInBits(bits);
    std::pair<HighPrecision, HighPrecision> center;
    auto &[cx, cy] = center;
    mpf_add(cx.backend(), box.minX.backend(), box.maxX.backend());
    mpf_div_2exp(cx.backend(), cx.backend(), 1);
    mpf_add(cy.backend(), box.minY.backend(), box.maxY.backend());
    mpf_div_2exp(cy.backend(), cy.backend(), 1);
    ASSERT_EQ(cx.precisionInBits(), bits);
    return center;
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
            << " levels=" << stats.Levels << " repeated=" << stats.Repeated
            << " endpoints=" << stats.Endpoints << " tail=" << stats.Tail;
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
    // HDR-only samples outside binary64's exponent range.
    const auto deep = CompareReturns<HDRFloat<double>>(29, 2'560, 2 * 52'859, nullptr, backend);
    ASSERT_EQ(deep.Endpoints, 1u);
    ASSERT_TRUE(deep.MinimumBits < deep.MaximumBits);
    ASSERT_EQ(deep.GpuSamples, 0u);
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

// The first close approach after the 57 complete polynomial steps.
constexpr uint64_t View15TailProbe = 549'006;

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
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(OrbitStorage::Blocks::Sample));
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
    ASSERT_EQ(stats.ScratchBytes, count * sizeof(OrbitStorage::Blocks::Sample));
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
            ASSERT_TRUE(Newton::SelectBackend(898'520, bits, gpu, 16) !=
                        NRInnerLoopBackend::CpuCertifiedReturnMap);
        }
    }
}

TEST(CertifiedReturnMap_NewtonView28)
{
    RenderTests::ScopedDirectory scratch{"CertifiedReturnMap_NewtonView28"};
    DeleteNRCheckpoint();
    constexpr mp_bitcnt_t bits = 512;
    constexpr uint64_t block = 16'045;
    constexpr uint64_t period = 56 * block;
    constexpr int scale = -169;
    MPIRPrecision restore{bits};
    const auto view = GetViewPreset(28, period, 0, 0);
    HighPrecision::defaultPrecisionInBits(bits);
    HighPrecision x, y, radius{1};
    mpf_add(x.backend(), view.minX.backend(), view.maxX.backend());
    mpf_div_2exp(x.backend(), x.backend(), 1);
    mpf_add(y.backend(), view.minY.backend(), view.maxY.backend());
    mpf_div_2exp(y.backend(), y.backend(), 1);
    mpf_div_2exp(radius.backend(), radius.backend(), -scale);
    const auto squared = radius * radius;
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary direct{x, y, radius, FeatureFinderMode::PT};
    FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
    for (auto *target : {&direct, &feature})
        target->SetCandidate(x, y, period, HDRFloat<double>{}, squared, scale, bits);

    // A fresh ST solve and the experimental solve share neither an
    // orbit nor a checkpoint. Both answers must enclose the same root.
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, NRInnerLoopBackend::CpuCertifiedReturnMap, false, NRCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined() && feature.IsCertified());
    const auto &stats = *feature.GetCertificate();
    ASSERT_EQ(stats.Block, block);
    ASSERT_EQ(stats.GoalBits, bits);
    ASSERT_TRUE(stats.ProposalSteps > 0);
    ASSERT_TRUE(stats.LastSlope > stats.FirstSlope);
    ASSERT_TRUE(stats.LastSlope < bits);
    ASSERT_EQ(stats.MaxAnchors, 8u);
    ASSERT_TRUE(stats.DirectSteps <= stats.ProposalSteps * block * stats.MaxAnchors);
    ASSERT_EQ(stats.CertificateAttempts, 1u);
    ASSERT_TRUE(std::string_view(stats.Fallback) == "none");
    NRCheckpointData stored{};
    ASSERT_TRUE(ReadFullNRCheckpoint(stored));
    ASSERT_TRUE(stored.phase == NRCheckpointPhase::Complete && !stored.innerIteration);
    ASSERT_FALSE(stored.diag.valid);
    ASSERT_EQ(stored.iteration, stats.ProposalSteps);
    DeleteNRCheckpoint();
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        direct, NRInnerLoopBackend::CpuST, false, NRCheckpointSavePolicy::PreserveExisting));
    ASSERT_FALSE(direct.IsCertified());

    NewtonTemporaries<mpf_complex, 3> points(bits);
    auto &[candidate, reference, seed] = points.m_Values;
    mpf_set(candidate.re, feature.GetFoundX().backend());
    mpf_set(candidate.im, feature.GetFoundY().backend());
    mpf_set(reference.re, direct.GetFoundX().backend());
    mpf_set(reference.im, direct.GetFoundY().backend());
    mpf_set(seed.re, x.backend());
    mpf_set(seed.im, y.backend());
    ASSERT_TRUE(Newton::VerifyRecoveryPair(
                    candidate, reference, seed, period, bits, squared.backend(), nullptr) ==
                Newton::Certificate::Verified);
    // Exercise the two-buffer path and a partial final batch, regardless
    // of the manual thread override. Recheck the decimal checkpoint
    // independently since it can round the low MPIR guard bits.
    Platform::TaskWorkers workers;
    mpf_set(candidate.re, stored.c_re.backend());
    mpf_set(candidate.im, stored.c_im.backend());
    ASSERT_TRUE(
        Newton::VerifyReturnMap(&workers, candidate, seed, period, bits, squared.backend(), nullptr) ==
        Newton::Certificate::Verified);
    static thread_local int polls;
    polls = 0;
    ASSERT_TRUE(Newton::VerifyReturnMap(&workers, candidate, seed, period, bits, squared.backend(), [] {
                    return ++polls == 5;
                }) == Newton::Certificate::Cancelled);
    ASSERT_EQ(polls, 5);
}

TEST(CertifiedReturnMap_NewtonNonDivisor)
{
    RenderTests::ScopedDirectory scratch{"CertifiedReturnMap_NewtonNonDivisor"};
    constexpr mp_bitcnt_t bits = 512;
    constexpr uint64_t block = 8'571;
    constexpr uint64_t period = View15TailProbe;
    static_assert(period == 64 * block + 462);
    MPIRPrecision precision{bits};
    const auto [x, y] = ReturnCenter(15, bits, period);
    HighPrecision radius{1};
    constexpr int radiusBits = 300;
    mpf_div_2exp(radius.backend(), radius.backend(), radiusBits);
    const auto squared = radius * radius;
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
    FeatureSummary direct{x, y, radius, FeatureFinderMode::PT};
    for (auto *target : {&direct, &feature})
        target->SetCandidate(x, y, period, HDRFloat<double>{}, squared, -radiusBits, bits);

    constexpr auto preserve = NRCheckpointSavePolicy::PreserveExisting;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, NRInnerLoopBackend::CpuCertifiedReturnMap, false, preserve));
    ASSERT_TRUE(feature.IsCertified());
    const auto &stats = *feature.GetCertificate();
    ASSERT_TRUE(std::string_view(stats.Fallback) == "none");
    ASSERT_EQ(stats.CertificateAttempts, 1u);
    ASSERT_EQ(stats.Block, block);
    ASSERT_TRUE(stats.TemplatesBuilt > 0 && stats.PeakTemplateBytes > 0);
    ASSERT_TRUE(stats.PeakTemplateBytes <= ReturnMap::TemplateByteLimit);
    ASSERT_TRUE(stats.ReusedSteps > 0);
    ASSERT_EQ(stats.TemplatesBuilt + stats.ReusedSteps, stats.ProposalSteps);
    ASSERT_TRUE(stats.DegreeRetries > 0);
    ASSERT_EQ(stats.MaxDegree, 5u);
    // The orbit leaves the block domain early. Merely running the last
    // 462 steps would incorrectly include several more full blocks.
    ASSERT_TRUE(stats.LastTail > period % block);
    ASSERT_EQ(stats.LastTail % block, period % block);
    ASSERT_EQ(stats.BlockApplications * block + stats.TailSteps, period * stats.ProposalSteps);
    ASSERT_TRUE(stats.DirectSteps < period);

    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(direct, NRInnerLoopBackend::CpuST, false, preserve));
    ASSERT_FALSE(direct.IsCertified());
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    NewtonTemporaries<mpf_complex, 3> points(bits);
    auto &[candidate, reference, seed] = points.m_Values;
    mpf_set(candidate.re, feature.GetFoundX().backend());
    mpf_set(candidate.im, feature.GetFoundY().backend());
    mpf_set(reference.re, direct.GetFoundX().backend());
    mpf_set(reference.im, direct.GetFoundY().backend());
    mpf_set(seed.re, x.backend());
    mpf_set(seed.im, y.backend());
    ASSERT_TRUE(Newton::VerifyRecoveryPair(
                    candidate, reference, seed, period, bits, squared.backend(), nullptr) ==
                Newton::Certificate::Verified);
}

TEST(CertifiedReturnMap_NewtonLeastPeriodAndCheckpoint)
{
    RenderTests::ScopedDirectory scratch{"CertifiedReturnMap_NewtonLeastPeriodAndCheckpoint"};
    DeleteNRCheckpoint();
    constexpr mp_bitcnt_t bits = 512;
    MPIRPrecision precision{bits};
    const HighPrecision seed{-1}, zero{0}, radius{"0.125"};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::Direct};
    const auto stage = [&](uint64_t period) {
        feature.SetCandidate(seed, zero, period, HDRFloat<double>{}, radius * radius, -3, bits);
        ASSERT_FALSE(feature.IsCertified());
    };
    constexpr auto manual = NRInnerLoopBackend::CpuCertifiedReturnMap;
    stage(2);
    // A short period is deliberately handled by the normal CPU solver,
    // followed by the same independent check as any accelerated proposal.
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature, manual, true, NRCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsCertified());
    ASSERT_TRUE(std::string_view(feature.GetCertificate()->Fallback) == "short period");
    NRCheckpointData data{};
    ASSERT_TRUE(ReadFullNRCheckpoint(data));
    ASSERT_TRUE(data.phase == NRCheckpointPhase::Complete);
    ASSERT_EQ(data.innerIteration, 0u);
    ASSERT_EQ(data.diag.activePrecisionBits, 0u);
    stage(2);
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature, manual, false, NRCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsCertified());
    ASSERT_TRUE(std::string_view(feature.GetCertificate()->Fallback) == "completed checkpoint");
    feature.ClearCandidate();
    ASSERT_FALSE(feature.IsCertified());
    DeleteNRCheckpoint();

    // F4(-1) vanishes but the least period is two. A previous numerical
    // refinement, even a completed file, must not bypass divisor exclusion.
    stage(4);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, NRInnerLoopBackend::CpuST, false, NRCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_FALSE(
        finder.RefinePeriodicPoint_HighPrecision(feature, manual, false, NRCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsCertified());
    ASSERT_TRUE(ReadFullNRCheckpoint(data));
    ASSERT_TRUE(data.phase == NRCheckpointPhase::Complete && data.period == 4);
    DeleteNRCheckpoint();
    stage(4);
    ASSERT_FALSE(
        finder.RefinePeriodicPoint_HighPrecision(feature, manual, false, NRCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsRefined() || feature.IsCertified());
    if (ReadFullNRCheckpoint(data))
        ASSERT_TRUE(data.phase != NRCheckpointPhase::Complete);
    DeleteNRCheckpoint();
}

TEST(CertifiedReturnMap_NewtonCancellation)
{
    RenderTests::ScopedDirectory scratch{"CertifiedReturnMap_NewtonCancellation"};
    DeleteNRCheckpoint();
    MPIRPrecision precision{512};
    const HighPrecision x{-1}, y{0}, radius{1};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, 0, 512);
    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    const bool accepted = finder.RefinePeriodicPoint_HighPrecision(
        feature, NRInnerLoopBackend::CpuCertifiedReturnMap, false, NRCheckpointSavePolicy::Save);
    monitor.ResetStopCalculating();
    ASSERT_FALSE(accepted || feature.IsRefined() || feature.IsCertified());
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
}

TEST(CertifiedReturnMap_PresentedCertificate)
{
    RenderTests::ScopedDirectory scratch{"CertifiedReturnMap_PresentedCertificate"};
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetNRInnerLoopBackend(NRInnerLoopBackend::CpuCertifiedReturnMap);
    const HighPrecision seed{-1}, zero{0}, radius{"0.125"};
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::PT};
    const auto snapshot = [&] {
        return PresentedViewState{
            camera.GetPtz(),
            camera.GetNumIterationsRT(),
            0,
            false,
            camera.CaptureRenderFacts(camera.GetPtz(), camera.GetRenderAlgorithm())};
    };
    const auto polish = [&] {
        return camera.ZoomToFoundFeature(feature, nullptr, NRCheckpointSavePolicy::PreserveExisting);
    };
    ASSERT_FALSE(snapshot().Facts.LastVerifiedCenter.has_value());
    ASSERT_FALSE(polish());
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -3, 512);
    ASSERT_TRUE(polish());
    const auto frame = snapshot();
    ASSERT_TRUE(frame.Facts.LastVerifiedCenter.has_value());
    feature.SetCandidate(seed, zero, 4, HDRFloat<double>{}, radius * radius, -3, 512);
    ASSERT_FALSE(polish());
    ASSERT_FALSE(snapshot().Facts.LastVerifiedCenter.has_value());
    // Formatting the original frame must not consult the current solver.
    std::string summary, details;
    Fractal::FormatRenderDetails(frame, false, false, summary, details);
    ASSERT_TRUE(summary.contains("certified least period 2, absolute error <= 2^-512"));
}

} // namespace FractalShark::Tests
