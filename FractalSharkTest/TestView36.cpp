#include "TestFramework.h"

#include "ConsoleLog.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalState.h"
#include "FeatureFinder/FeatureFinder.h"
#include "FeatureFinder/FeatureSummary.h"
#include "FeatureFinderView36.h"
#include "Fractal.h"
#include "FractalViewPresets.h"
#include "PerturbationResults.h"
#include "RefOrbit/RefOrbitBlockWords.h"
#include "RefOrbit/RefOrbitCalc.h"
#include "RenderAlgorithm.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ReturnMapFixture.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <chrono>
#include <vector>

namespace FractalShark::Tests {
namespace {

// These jobs are intentionally outside all automatic suites. Each needs a
// dedicated GPU for minutes to hours, and many GiB of host and scratch space.
// No user checkpoint is read or overwritten, even on a failed assertion.
HighPrecision
ReadView36Number(const View36::Dyadic &source)
{
    static_assert(GMP_NUMB_BITS == 64);
    HighPrecision number{HighPrecision::SetPrecision::True, View36::TargetBits};
    const auto destination = number.backend();
    ASSERT_TRUE(source.Words.size() <= size_t(destination->_mp_prec) + 1);
    ASSERT_FALSE(source.Words.empty());
    ASSERT_TRUE(source.Words.back() != 0);
    std::copy(source.Words.begin(), source.Words.end(), destination->_mp_d);
    const auto size = static_cast<int>(source.Words.size());
    destination->_mp_size = source.Negative ? -size : size;
    destination->_mp_exp = source.Exponent;
    return number;
}

void
CheckView36Root(const HighPrecision &answer, const View36::Dyadic &captured)
{
    // Two coordinates satisfying the same absolute goal can differ by
    // twice that goal. Include one further bit for conversion into MPIR.
    const auto reference = ReadView36Number(captured);
    HighPrecision delta{0}, allowance{1};
    mpf_sub(delta.backend(), answer.backend(), reference.backend());
    mpf_abs(delta.backend(), delta.backend());
    mpf_div_2exp(allowance.backend(), allowance.backend(), View36::TargetBits - 2);
    ASSERT_TRUE(mpf_cmp(delta.backend(), allowance.backend()) <= 0);
}

void
RunView36Newton(bool lastOnly)
{
    RenderTests::ScopedDirectory scratch{lastOnly ? "View36_LastCorrection" : "View36_FreshSolve"};
    MPIRPrecision precision{View36::TargetBits};
    const auto x = ReadView36Number(View36::SeedX);
    const auto y = ReadView36Number(View36::SeedY);
    const auto squared = ReadView36Number(View36::SquaredRadius);
    const auto intrinsic = ReadView36Number(View36::IntrinsicRadius);
    FeatureSummary feature{x, y, intrinsic, FeatureFinderMode::PT};
    // A saved seed carries no low-precision search residual. Exercise
    // the production bare-seed bid without synthesizing a search result.
    feature.SetCandidate(
        x, y, View36::Period, HDRFloat<double>{}, squared, View36::Scale, View36::TargetBits);
    feature.SetNumIterationsAtFind(View36::Limit);
    constexpr auto choice = FeatureFinderBackend::HierarchicalReturnMap;
    if (lastOnly) {
        // Rebuild the checkpoint through the production writer. Start at Z0
        // with no maps. Only the dyadic parameter from correction 9 survives.
        FeatureFinderHierarchicalState state{View36::TargetBits, choice};
        state.Start(FeatureFinderHierarchicalPass::Mapped);
        state.Goal = View36::TargetBits;
        auto &data = state.Data;
        data.period = View36::Period;
        data.scaleExp2 = View36::Scale;
        data.numIterationsAtFind = View36::Limit;
        data.seedReal.setFrom(x);
        data.seedImag.setFrom(y);
        data.sqrRadius.setFrom(squared);
        data.intrinsicRadius.setFrom(intrinsic);
        data.centerReal.setFrom(ReadView36Number(View36::LastX));
        data.centerImag.setFrom(ReadView36Number(View36::LastY));
        data.iteration = 9;
        WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    }
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    const auto start = std::chrono::steady_clock::now();
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, choice, true, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_TRUE(feature.IsHierarchical() && feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), View36::Period);
    const auto &stats = *feature.GetHierarchicalStats();
    Log::LogLine(__FILE__, __LINE__)
        << "View36 solve lastOnly=" << lastOnly
        << " ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count()
        << " updates=" << stats.Updates() << " skipped=" << stats.Skipped
        << " polynomial=" << stats.PolynomialJumps << " interpolation=" << stats.InterpolationJumps
        << " validation=" << stats.ValidationSteps << " fit_ms=" << stats.FitNanoseconds / 1'000'000
        << " peak_bytes=" << stats.PeakBytes;
    ASSERT_EQ(stats.Resumed, lastOnly);
    ASSERT_TRUE(stats.MainPasses && stats.NttSteps);
    ASSERT_TRUE(stats.BoundedValidation || stats.ValidationSteps >= View36::Period);
    CheckView36Root(feature.GetFoundX(), View36::RootX);
    CheckView36Root(feature.GetFoundY(), View36::RootY);
    // The old seed path skipped a few short runs while recomputing
    // essentially every correction. Require a majority of mapped steps
    // even when starting at the final parameter without a warm table.
    // A separately required validation scan is not a main correction.
    ASSERT_TRUE(stats.Updates() >= stats.ValidationSteps);
    ASSERT_TRUE(stats.Skipped > stats.Updates() - stats.ValidationSteps);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
}

const bool lastCorrection =
    TestFramework::RegisterLongGpuCase("View36_LastCorrection", [] { RunView36Newton(true); });
const bool freshSolve =
    TestFramework::RegisterLongGpuCase("View36_FreshSolve", [] { RunView36Newton(false); });

constexpr int Side = 1080;
constexpr int SamplesPerAxis = 4;

void
PrepareView36(Fractal &camera)
{
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(36, false);
    camera.ResetDimensions(Side, Side, SamplesPerAxis);
    camera.SetIterType(IterTypeEnum::Bits64);
    ASSERT_EQ(camera.GetNumIterations<uint64_t>(), View36::Limit);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
}

void
CheckView36Orbit()
{
    RenderTests::ScopedDirectory scratch{"View36_Reference"};
    MPIRPrecision precision{256};
    Fractal camera{Side, Side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    PrepareView36(camera);
    // Lock both inputs on the nominal parameter grid. Widening the
    // ordinary oracle must not pick up further digits from the preset.
    HighPrecision x, y;
    x.setFrom(camera.GetPtz().GetPtX());
    y.setFrom(camera.GetPtz().GetPtY());
    const auto run = [&](RefOrbitCalc &calculator, RefOrbitBackend backend, uint64_t bits) {
        calculator.SetOptions(AddPointOptions::EnableWithoutSave);
        calculator.SetPerturbationAlg(backend);
        calculator.SetReferencePrecisionOverride(bits);
        calculator.ResetGuess(x, y);
        const auto start = std::chrono::steady_clock::now();
        calculator.AddPerturbationReferencePoint<uint64_t,
                                                 HDRFloat<double>,
                                                 double,
                                                 PerturbExtras::Disable,
                                                 RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const auto *result = calculator.GetLast<uint64_t, HDRFloat<double>, PerturbExtras::Disable>();
        ASSERT_TRUE(result && result->GetOrbitData());
        const auto &key = result->GetReferencePrecisionKey();
        Log::LogLine(__FILE__, __LINE__)
            << "View36 reference " << RefOrbitBackendPolicy::DisplayName(backend)
            << " bits=" << key.WorkingBits << " count=" << result->GetCountOrbitEntries()
            << " period=" << result->GetPeriodMaybeZero()
            << " ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        ASSERT_EQ(result->GetCountOrbitEntries(), View36::Period + 1);
        ASSERT_EQ(result->GetPeriodMaybeZero(), View36::Period + 1);
        return result;
    };
    RefOrbitCalc hierarchical{camera, UINT64_MAX};
    const auto *automaticOrbit = run(hierarchical, RefOrbitBackend::HierarchicalReturnMap, 0);
    const auto bits = automaticOrbit->GetReferencePrecisionKey().WorkingBits;
    // Both calculators can allocate the same generation number. Keep
    // their memory-mapped results separate even on a coarse system clock.
    RenderTests::ScopedDirectory ordinaryFolder{"View36_Ordinary"};
    RefOrbitCalc plain{camera, UINT64_MAX};
    const auto *oracle = run(plain, RefOrbitBackend::GPU, bits);
    ASSERT_EQ(oracle->GetReferencePrecisionKey().WorkingBits, bits);
    // Both policies start on NTT at the same full width. Reuse a
    // single independent oracle, never the first Hierarchical attempt.
    const auto check = [&](const auto *actual) {
        const auto &key = actual->GetReferencePrecisionKey();
        ASSERT_TRUE(key.ReturnMap.has_value());
        const auto &stats = *key.ReturnMap;
        Log::LogLine(__FILE__, __LINE__)
            << "View36 guard=" << stats.Precision.ExtraBits
            << " skipped=" << stats.Repeated + stats.Endpoints
            << " early=" << stats.InterpolationEarlySets << " rejected=" << stats.InterpolationRejected
            << " longest=" << stats.LongestJump << " replayed=" << stats.Replayed
            << " physical=" << stats.GpuSamples;
        ASSERT_TRUE(stats.StartingEngine == RefOrbitBackend::HierarchicalGpuNtt);
        ASSERT_EQ(key.WorkingBits, oracle->GetReferencePrecisionKey().WorkingBits);
        ASSERT_TRUE(stats.GpuTarget && stats.Precision.ExtraBits && !key.RequestedBits);
        ASSERT_EQ(key.WorkingBits, HighPrecision::defaultPrecisionInBits() + stats.Precision.ExtraBits);
        ASSERT_EQ(stats.FailureIndex, 0u);
        ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, View36::Period);
        const auto *source = actual->GetOrbitData();
        const auto *reference = oracle->GetOrbitData();
        uint64_t changed = 0;
        for (uint64_t i = 0; i <= View36::Period; ++i) {
            const auto a = RefOrbitSampleWords::Capture(source[i].x, source[i].y);
            const auto b = RefOrbitSampleWords::Capture(reference[i].x, reference[i].y);
            if (a == b)
                continue;
            ++changed;
            ASSERT_TRUE(SameOrAdjacentRefOrbitWord(a.X, a.Ex, b.X, b.Ex));
            ASSERT_TRUE(SameOrAdjacentRefOrbitWord(a.Y, a.Ey, b.Y, b.Ey));
        }
        Log::LogLine(__FILE__, __LINE__) << "View36 adjacent HDR double pairs=" << changed;
        ASSERT_EQ(stats.Replayed, 0u);
        ASSERT_TRUE(stats.InterpolationBlocks > 0);
        // Count actual device work, including lookahead. A few isolated
        // successful maps with an otherwise full traversal used to pass.
        ASSERT_TRUE(stats.GpuSamples < View36::Period / 2);
        ASSERT_TRUE(stats.Repeated + stats.Endpoints > View36::Period / 2);
    };
    check(automaticOrbit);
    RenderTests::ScopedDirectory pinnedFolder{"View36_Pinned"};
    RefOrbitCalc pinned{camera, UINT64_MAX};
    const auto *ntt = run(pinned, RefOrbitBackend::HierarchicalGpuNtt, 0);
    check(ntt);
    ASSERT_EQ(ntt->GetReferencePrecisionKey().ReturnMap->DirectSteps, 0u);
}

void
CheckView36Pixels()
{
    RenderTests::ScopedDirectory scratch{"View36_Pixels"};
    MPIRPrecision precision{256};
    // Separate sessions exercise the unmodified ordinary width and the
    // production Hierarchical policy. Compare every AA sample before coloring.
    constexpr int extent = Side * SamplesPerAxis;
    std::vector<uint64_t> counts(size_t(extent) * extent);
    for (const auto backend : {RefOrbitBackend::HierarchicalReturnMap,
                               RefOrbitBackend::HierarchicalGpuNtt,
                               RefOrbitBackend::Auto}) {
        const bool regular = backend == RefOrbitBackend::Auto;
        const bool first = backend == RefOrbitBackend::HierarchicalReturnMap;
        Fractal camera{Side, Side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
        PrepareView36(camera);
        camera.SetPerturbationAlg(backend);
        camera.GetRenderPool()->Drain();
        camera.CalcFractal(true);
        const auto *file = regular ? L"ordinary.png" : first ? L"hierarchical.png" : L"pinned.png";
        ASSERT_EQ(camera.SaveCurrentFractal(file, true, SaveOverwritePolicy::SkipExisting), 0);
        camera.CleanupThreads(true);
        camera.GetRenderPool()->Drain();
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_EQ(details.InternalPeriodMaybeZero, View36::Period + 1);
        ASSERT_EQ(details.UncompressedIters, View36::Period + 1);
        ASSERT_EQ(details.ReturnMap.has_value(), !regular);
        if (details.ReturnMap) {
            ASSERT_EQ(details.ReturnMap->FailureIndex, 0u);
            ASSERT_EQ(details.ReturnMap->Replayed, 0u);
        }
        uint64_t differences = 0;
        for (int y = 0; y < extent; ++y)
            for (int x = 0; x < extent; ++x) {
                auto &expected = counts[size_t(y) * extent + x];
                const auto sample = camera.GetCurIters().GetItersArrayValSlow(x, y);
                if (!first)
                    differences += sample != expected;
                else
                    expected = sample;
            }
        Log::LogLine(__FILE__, __LINE__) << "View36 " << RefOrbitBackendPolicy::DisplayName(backend)
                                         << " reference_ms=" << details.OrbitMilliseconds
                                         << " samples=" << counts.size() << " different=" << differences;
        ASSERT_EQ(differences, 0u);
    }
}

const bool reference = TestFramework::RegisterLongGpuCase("View36_Reference", CheckView36Orbit);
const bool pixels = TestFramework::RegisterLongGpuCase("View36_Pixels", CheckView36Pixels);

} // namespace
} // namespace FractalShark::Tests
