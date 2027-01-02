#include "TestFramework.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Crc64.h"
#include "Environment.h"
#include "Fractal.h"
#include "FractalViewPresets.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "RecommendedSettings.h"
#include "RefOrbit/RefOrbitBlockStore.h"
#include "RefOrbit/RefOrbitHierarchicalGenerator.h"
#include "RefOrbit/RefOrbitHierarchicalInterpolation.h"
#include "RefOrbit/RefOrbitHierarchicalPolynomial.h"
#include "RefOrbit/RefOrbitHierarchicalRounding.h"
#include "RefOrbit/RefOrbitHierarchicalTrajectory.h"
#include "RefOrbit/RefOrbitPublication.h"
#include "RenderAlgorithm.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ReturnMap/ReturnMapArithmetic.h"
#include "ReturnMap/ReturnMapStorage.h"
#include "ReturnMapFixture.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace FractalShark::Tests {
namespace {

// Reconcile the per-block breakdown with the counters checked against
// the word oracle. Protected prefixes, rejected trials, physical recovery
// work and an incomplete last block must not inflate completed applications.
void
CheckReturnMapBreakdown(const RefOrbitReturnMapStats &stats)
{
    ASSERT_EQ(stats.PolynomialLevels.size(), stats.Levels);
    uint64_t endpoints{}, skipped{}, ordinary{}, rows{}, device{}, shared{};
    for (const auto &level : stats.PolynomialLevels) {
        ASSERT_TRUE(level.Start && level.Length && level.Pieces && level.Threads);
        ASSERT_TRUE(level.Terms > 0 && level.Terms <= level.CoefficientBits.size());
        ASSERT_TRUE(level.ProtectedPrefix < level.Length);
        ASSERT_TRUE(level.Training.DeviceRows <= level.Training.Rows);
        endpoints += level.Applications;
        skipped += level.Skipped;
        ordinary += level.ProtectedSteps;
        rows += level.Training.Rows;
        device += level.Training.DeviceRows;
        shared += level.Training.SharedRows;
    }
    ASSERT_EQ(ordinary, stats.ProtectedSteps);
    ASSERT_EQ(endpoints + stats.InterpolationBlocks, stats.Endpoints);
    ASSERT_EQ(skipped + stats.InterpolationRows + stats.InterpolationBlocks,
              stats.Repeated + stats.Endpoints);
    // The aggregate training cost also includes abandoned fits.
    ASSERT_TRUE(rows <= stats.FitWork.Rows && device <= stats.FitWork.DeviceRows);
    ASSERT_EQ(shared, stats.FitWork.SharedRows);
    uint64_t jumps{}, jumped{}, nestedJumps{}, nestedSteps{}, partial{};
    uint32_t depth{};
    for (const auto &row : stats.InterpolationLengths) {
        ASSERT_TRUE(row.Length > 0 && row.Depth > 0);
        ASSERT_TRUE(row.Skipped >= row.Length * row.Applications);
        ASSERT_TRUE(row.Skipped < row.Length * (row.Applications + 1));
        depth = std::max(depth, row.Depth);
        partial += row.Skipped > row.Length * row.Applications;
        if (row.Depth > 1) {
            nestedJumps += row.Applications;
            nestedSteps += row.Skipped;
        }
        jumps += row.Applications;
        jumped += row.Skipped;
    }
    ASSERT_TRUE(partial <= 1);
    ASSERT_EQ(stats.MaxInterpolationDepth, depth);
    ASSERT_EQ(stats.NestedApplications, nestedJumps);
    ASSERT_EQ(stats.NestedSteps, nestedSteps);
    ASSERT_TRUE(stats.PrefixMarginBits >= depth);
    ASSERT_TRUE(stats.PrefixMarginBits <= depth * std::numeric_limits<double>::digits);
    ASSERT_TRUE(stats.InterpolationDeferredSteps <= stats.InterpolationRows);
    ASSERT_EQ(stats.InterpolationInteriorMisses + stats.InterpolationBudgetMisses +
                  stats.InterpolationSelectionMisses + stats.InterpolationEndpointMisses +
                  stats.InterpolationDeferred,
              stats.InterpolationRejected);
    ASSERT_EQ(jumps, stats.InterpolationBlocks);
    ASSERT_EQ(stats.InterpolationHistoryLimited + stats.InterpolationOrderLimited +
                  stats.InterpolationWorkLimited + stats.InterpolationNoMargin +
                  stats.InterpolationWeightLimited,
              stats.InterpolationSelectionMisses);
    ASSERT_TRUE(stats.InterpolationEarlySets + stats.InterpolationDeepSets <= jumps + partial);
    ASSERT_EQ(jumped, stats.InterpolationBlocks + stats.InterpolationRows);
    ASSERT_EQ(stats.InterpolationUpTo8 + stats.Interpolation9To16 + stats.Interpolation17To32 +
                  stats.Interpolation33To64 + stats.Interpolation65To128,
              jumps + partial);
}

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

// The oracle follows the full ST recurrence independently, including at
// committed jumps, where the Hierarchical driver reuses a prior rounded pair.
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
    HighPrecision s{cx}, t{cy}, sum, diff, next;
    const auto project = [](mpf_srcptr a, mpf_srcptr b) {
        return RefOrbitSampleWords::Capture(ProjectRefOrbitSample<T>(a).Published,
                                            ProjectRefOrbitSample<T>(b).Published);
    };
    ReturnMapScratchRows<RefOrbitSampleWords> block;
    SpacingOracle oracle;
    const auto decision = RefOrbitBackendPolicy::IsHierarchicalCpu(backend)
                              ? RefOrbitDecision{backend, 0, backend, std::nullopt}
                              : RefOrbitBackendPolicy::PlanGpu(backend, 0, cx.precisionInBits(), count);
    RefOrbitHierarchicalGenerator hierarchical(
        cx.backend(), cy.backend(), count, format, decision, team, nullptr);
    // Report progress only for long, wide independent comparisons.
    constexpr uint64_t progressInterval = 32 * 1024;
    const bool report = count >= progressInterval && cx.precisionInBits() > 100'000;
    for (uint64_t index = 1; index <= count; ++index) {
        if (report && index % progressInterval == 0)
            Log::LogLine(__FILE__, __LINE__) << "Return map oracle comparing " << index << "/" << count;
        const auto sample = hierarchical.NextRefOrbitSample(index);
        ASSERT_TRUE(sample.From != RefOrbitHierarchicalSource::Cancelled);
        if (sample.From == RefOrbitHierarchicalSource::Restart) {
            const auto stats = hierarchical.FinishRefOrbit();
            if (index != expectedFailure)
                Log::LogLine(__FILE__, __LINE__)
                    << "Unexpected return map restart at " << index << ", " << stats.Reason << ", "
                    << stats.FailureComponent << ", bits=" << stats.MinimumBits << "-"
                    << stats.MaximumBits << ", p=" << stats.Block << ", fit=" << stats.FitBits
                    << ", terms=" << stats.Terms << ", endpoints=" << stats.Endpoints
                    << ", error=" << stats.FailureErrorLog2 << ", gap=" << stats.FailureGapLog2;
            ASSERT_EQ(index, expectedFailure);
            ASSERT_TRUE(!sample.X && !sample.Y);
            ASSERT_EQ(stats.FailureIndex, index);
            CheckReturnMapBreakdown(stats);
            ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, index - 1);
            ASSERT_EQ(stats.Replayed, 0u);
            // A failed attempt is terminal, including if called again.
            ASSERT_TRUE(hierarchical.NextRefOrbitSample(index).From ==
                        RefOrbitHierarchicalSource::Restart);
            ASSERT_EQ(hierarchical.FinishRefOrbit().GpuSamples, stats.GpuSamples);
            return stats;
        }
        const auto actual = sample.From == RefOrbitHierarchicalSource::Repeat
                                ? block.Get(sample.Offset)
                                : project(sample.X, sample.Y);
        ASSERT_EQ(block.Size(), index - 1);
        block.Append(actual);
        constexpr int digits =
            format == RefOrbitSampleFormat::Hdr32 || format == RefOrbitSampleFormat::Native32
                ? std::numeric_limits<float>::digits
                : std::numeric_limits<double>::digits;
        ASSERT_TRUE(oracle.Within(s.backend(), actual.X, actual.Ex, digits));
        ASSERT_TRUE(oracle.Within(t.backend(), actual.Y, actual.Ey, digits));
        if (backend == RefOrbitBackend::HierarchicalCpuMT3) {
            mpf_mul(sum.backend(), s.backend(), s.backend());
            mpf_mul(diff.backend(), t.backend(), t.backend());
            mpf_mul(next.backend(), s.backend(), t.backend());
            mpf_mul_ui(next.backend(), next.backend(), 2);
            mpf_sub(s.backend(), sum.backend(), diff.backend());
        } else {
            mpf_mul_2exp(sum.backend(), s.backend(), 1);
            mpf_mul(next.backend(), sum.backend(), t.backend());
            mpf_add(sum.backend(), s.backend(), t.backend());
            mpf_sub(diff.backend(), s.backend(), t.backend());
            mpf_mul(s.backend(), sum.backend(), diff.backend());
        }
        mpf_add(next.backend(), next.backend(), cy.backend());
        mpf_add(s.backend(), s.backend(), cx.backend());
        mpf_swap(t.backend(), next.backend());
    }
    ASSERT_EQ(expectedFailure, 0u);
    const auto stats = hierarchical.FinishRefOrbit();
    ASSERT_EQ(stats.CpuSteps + stats.DirectSteps + stats.TransformSteps, stats.Direct);
    // Ordinary CPU discovery and exact suffixes need no full history.
    // Every reconstructed interval still contributes its products once.
    ASSERT_TRUE(stats.HistoryCpuUpdates <= stats.CpuUpdates);
    if (stats.HistoryCpuUpdates)
        ASSERT_TRUE(stats.ScratchBytes >= stats.HistoryCpuUpdates * sizeof(uint64_t));
    ASSERT_TRUE(stats.MinimumHeadroom > 0);
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, count);
    CheckReturnMapBreakdown(stats);
    if (RefOrbitBackendPolicy::IsHierarchicalCpu(backend)) {
        ASSERT_EQ(stats.CpuSteps, stats.Direct);
        ASSERT_EQ(stats.Mt2Steps, backend == RefOrbitBackend::HierarchicalCpuMT2 ? stats.Direct : 0u);
        ASSERT_EQ(stats.Mt3Steps, backend == RefOrbitBackend::HierarchicalCpuMT3 ? stats.Direct : 0u);
        ASSERT_EQ(stats.GpuSamples, 0u);
    }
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
CompareReturns(
    size_t view, mp_bitcnt_t bits, uint64_t count, Platform::TaskWorkers *team, RefOrbitBackend backend)
{
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(view, bits, count);
    const auto stats = CompareSamples<T>(cx, cy, count, team, backend);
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
        << " evaluations=" << stats.InterpolationEvaluations
        << " interpolation_threads=" << stats.MaxInterpolationThreads
        << " gpu_samples=" << stats.GpuSamples << " history_updates=" << stats.HistoryCpuUpdates;
    return stats;
}

} // namespace

TEST(HierarchicalReturnMap_DiscoveryIntervals)
{
    constexpr uint64_t length = 16'045;
    Platform::TaskWorkers workers;
    {
        // A terminal return is emitted before the publisher requests another
        // row. Preparing coefficients (or even rebuilding the prefix) here is wasted work.
        const auto stats = CompareReturns<HDRFloat<double>>(
            28, 512, length, &workers, RefOrbitBackend::HierarchicalCpuST);
        ASSERT_EQ(stats.Direct, length);
        ASSERT_EQ(stats.HistoryCpuUpdates, 0u);
        ASSERT_EQ(stats.CpuUpdates, length - 1);
        ASSERT_TRUE(stats.ScratchBytes < length * sizeof(uint64_t));
    }
    for (const auto backend : {RefOrbitBackend::HierarchicalCpuST,
                               RefOrbitBackend::HierarchicalCpuMT2,
                               RefOrbitBackend::HierarchicalCpuMT3}) {
        const auto stats =
            CompareReturns<HDRFloat<double>>(28, 512, 4 * length + 103, &workers, backend);
        ASSERT_TRUE(stats.Endpoints > 0);
        // Neither the first seed nor the start of any later interval
        // incurs another product in the reconstructed training tape.
        constexpr auto boundaries = (length - 1) / RefOrbitCaptureBatchSize;
        static_assert(boundaries > 0);
        ASSERT_EQ(stats.HistoryCpuUpdates + boundaries + 1, length);
    }
}

TEST(HierarchicalReturnMap_ReusedInteriorRadii)
{
    // A later shorter candidate can replace every variation on the
    // original prefix. Neither that write nor another copy of the same row
    // may change which error was certified for the earlier traversal.
    constexpr uint32_t bits = 320;
    ScopedMpirComplex point(bits), copy(bits);
    mpf_set_si(point.Real(), -3);
    mpf_set_ui(point.Imag(), 1);
    ReturnMapHistory history;
    const auto base = ReturnMapErrorBound::PowerOfTwo(-200);
    const auto first = ReturnMapErrorBound::PowerOfTwo(-80);
    const auto second = ReturnMapErrorBound::PowerOfTwo(-140);
    history.Append(point, base, ReturnMapMagnitude(point));
    history.SetVariation(0, first);
    ReturnMapScratchRows<ReturnMapErrorBound> snapshot;
    const auto forecast = history.SaveRepeatedRadius(0, snapshot);
    const auto eager = history.Repeat(0);
    history.SetVariation(0, second);
    history.Repeat(0);
    history.RestoreRepeatedRow(0, snapshot.Get(0));
    const auto a = history.Load(1, copy);
    const auto b = history.Load(2, copy);
    const auto restored = history.Load(3, copy);
    ASSERT_TRUE(restored.IsFinite());
    ASSERT_TRUE(ReturnMapErrorBound::Less(b, restored));
    ASSERT_FALSE(ReturnMapErrorBound::Less(a, restored));
    ASSERT_FALSE(ReturnMapErrorBound::Less(restored, a));
    ASSERT_FALSE(ReturnMapErrorBound::Less(eager, forecast));
    ASSERT_FALSE(ReturnMapErrorBound::Less(forecast, eager));
    ASSERT_EQ(mpf_cmp(point.Real(), copy.Real()), 0);
    ASSERT_EQ(mpf_cmp(point.Imag(), copy.Imag()), 0);
}

TEST(HierarchicalReturnMap_StreamingHandoff)
{
    // Cross several reconstruction boundaries, defer a real return and
    // stop in the middle of the next interval. Compare unprojected operands
    // to the scalar ST recurrence, including any extra carry limb.
    constexpr uint32_t bits = 512;
    constexpr uint64_t block = 16'045, limit = 4 * block, last = block + 77;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(28, bits, limit);
    Platform::TaskWorkers team;
    for (const auto backend :
         {RefOrbitBackend::HierarchicalCpuST, RefOrbitBackend::HierarchicalCpuMT2}) {
        const RefOrbitDecision decision{backend, bits, backend, std::nullopt};
        RefOrbitHierarchicalGenerator generator(
            cx.backend(), cy.backend(), limit, RefOrbitSampleFormat::Hdr64, decision, &team, nullptr);
        HighPrecision x{cx}, y{cy}, sum, difference, next;
        uint64_t delivered = 0, streamed = 0;
        bool deferred = false;
        auto check = [&](mpf_srcptr a, mpf_srcptr b) {
            ASSERT_EQ(mpf_cmp(a, x.backend()), 0);
            ASSERT_EQ(mpf_cmp(b, y.backend()), 0);
            if (++delivered == last)
                return true;
            mpf_mul_2exp(sum.backend(), x.backend(), 1);
            mpf_mul(next.backend(), sum.backend(), y.backend());
            mpf_add(sum.backend(), x.backend(), y.backend());
            mpf_sub(difference.backend(), x.backend(), y.backend());
            mpf_mul(x.backend(), sum.backend(), difference.backend());
            mpf_add(x.backend(), x.backend(), cx.backend());
            mpf_add(y.backend(), next.backend(), cy.backend());
            return false;
        };
        while (delivered < last) {
            const auto sample = generator.NextRefOrbitSample(delivered + 1);
            ASSERT_TRUE(sample.From == RefOrbitHierarchicalSource::Direct);
            if (check(sample.X, sample.Y))
                break;
            if (sample.Next == RefOrbitHierarchicalSample::CpuAction::PreviewReturn) {
                ASSERT_EQ(delivered, block);
                generator.DeferCpuFit();
                deferred = true;
            } else if (sample.Next == RefOrbitHierarchicalSample::CpuAction::Stream) {
                const auto first = delivered;
                const bool done = generator.StreamCpu(first + 1, check);
                streamed += delivered - first;
                ASSERT_EQ(done, delivered == last);
            }
        }
        const auto stats = generator.FinishRefOrbit();
        ASSERT_TRUE(deferred);
        ASSERT_TRUE(streamed > last / 2);
        ASSERT_EQ(stats.Direct, last);
        ASSERT_EQ(stats.CpuUpdates, last - 1);
        ASSERT_EQ(stats.HistoryCpuUpdates, 0u);
        ASSERT_EQ(stats.FailureIndex, 0u);
    }
}

TEST(HierarchicalReturnMap_ColdReference)
{
    constexpr uint64_t block = 16'045;
    const auto stats =
        CompareReturns<double>(28, 512, 56 * block, nullptr, RefOrbitBackend::HierarchicalCpuST);
    ASSERT_EQ(stats.Block, block);
    ASSERT_TRUE(stats.Endpoints > 0);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_EQ(CompareReturns<double>(5, 512, block, nullptr, RefOrbitBackend::HierarchicalCpuST).Direct,
              block);
}

TEST(HierarchicalReturnMap_ParallelAndReplay)
{
    // MT3 exercises its own square/cross-product order through a partial
    // final block. Compare every projected word against that order.
    Platform::TaskWorkers team;
    constexpr uint64_t block = 16'045;
    const auto stats =
        CompareReturns<double>(28, 512, 4 * block + 103, &team, RefOrbitBackend::HierarchicalCpuMT3);
    ASSERT_EQ(stats.Block, block);
    ASSERT_EQ(stats.Endpoints, 3u);
    ASSERT_EQ(stats.Repeated, 3 * (block - 1) + 103);
    ASSERT_EQ(stats.PolynomialLevels.size(), 1u);
    ASSERT_EQ(stats.PolynomialLevels.front().Applications, 3u);
    ASSERT_EQ(stats.PolynomialLevels.front().Skipped, 3 * block + 103);
}

TEST(HierarchicalReturnMap_ProtectedRecovery)
{
    // Leave room for two further visits after the larger return. A short
    // first map has already moved the cursor off the ST grid. A second map
    // would now spend most of each visit regenerating a protected prefix
    // without a newer exact anchor. Rejoin before entering that prefix.
    constexpr uint64_t count = 3 * View15TailProbe;
    const auto stats =
        CompareReturns<HDRFloat<double>>(15, 1'024, count, nullptr, RefOrbitBackend::HierarchicalCpuST);
    ASSERT_TRUE(stats.Repeated > 0);
    ASSERT_TRUE(stats.PolynomialLevels.size() >= 2);
    const auto &level = stats.PolynomialLevels.back();
    ASSERT_EQ(level.Start, View15TailProbe);
    ASSERT_TRUE(level.ProtectedPrefix >= level.Length - level.ProtectedPrefix);
    ASSERT_EQ(level.ProtectedSteps, 0u);
    ASSERT_EQ(level.Applications, 0u);
    ASSERT_TRUE(stats.Replayed > 0 && stats.Replayed < level.Start);
    ASSERT_TRUE(stats.Direct >= count - level.Start);
}

TEST(HierarchicalReturnMap_ConversionBoundaries)
{
    MPIRPrecision precision{512};
    HighPrecision x{1}, half{1}, y{0};
    RefOrbitPrecisionSchedule gaps(512, x.backend(), y.backend());
    const auto radius = ReturnMapErrorBound::PowerOfTwo(-96);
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
    const auto tiny = ReturnMapMagnitude(x.backend(), y.backend());
    ASSERT_TRUE(tiny.IsFinite() && !tiny.IsZero());
    ASSERT_EQ(tiny.BinaryExponent(), -4096);

    // An HDR mantissa can normalize by decrementing its frexp exponent.
    // The smallest valid exponent must stay distinct from encoded zero.
    for (const auto format : {RefOrbitSampleFormat::Hdr32, RefOrbitSampleFormat::Hdr64}) {
        RefOrbitSampleEnvelope gate;
        RefOrbitReturnMapStats stats;
        mpf_set_ui(x.backend(), 1);
        mpf_div_2exp(x.backend(), x.backend(), 1 - RefOrbitSampleEnvelope::MinimumHdrExponent);
        ASSERT_TRUE(gate.Accept(x.backend(), format, {}, stats));
        mpf_div_2exp(x.backend(), x.backend(), 1);
        ASSERT_FALSE(gate.Accept(x.backend(), format, {}, stats));
    }
    ASSERT_TRUE(ReturnMapMagnitude(y.backend(), y.backend()).IsZero());
}

TEST(HierarchicalReturnMap_LowWordsCannotPredictNext)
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
        return std::pair{ProjectRefOrbitSample<double>(c.backend()),
                         ProjectRefOrbitSample<double>(next.backend())};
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
    const auto mode =
        RefOrbitBackendPolicy::IsHierarchicalCpu(experiment) ? GpuMode::Disabled : GpuMode::Auto;
    MPIRPrecision precision{512};
    Fractal camera(128, 128, nullptr, false, UINT64_MAX, true, mode);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    camera.SetNumIterations<uint64_t>(900'000);
    RefOrbitCalc calculator(camera, UINT64_MAX);
    calculator.SetOptions(AddPointOptions::DontSave);
    ReturnMapScratchRows<RefOrbitSampleWords> baseline;
    uint64_t period{};
    const auto build = [&](RefOrbitBackend method, RefOrbitStorageMode storage) {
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
        RefOrbitStorageReader reader{*results};
        for (size_t i = 0; i < results->GetCountOrbitEntries(); ++i) {
            HDRFloat<double> x, y;
            results->GetComplex(reader, i, x, y);
            const auto sample = RefOrbitSampleWords::Capture(x, y);
            if (method == RefOrbitBackend::STPeriodicity)
                baseline.Append(sample);
            else
                ASSERT_TRUE(sample == baseline.Get(i));
        }
    };
    build(RefOrbitBackend::STPeriodicity, RefOrbitStorageMode::Uncompressed);
    for (const auto storage : {RefOrbitStorageMode::Uncompressed,
                               RefOrbitStorageMode::LosslessFma,
                               RefOrbitStorageMode::LosslessFixedBitmap,
                               RefOrbitStorageMode::LosslessFmaBitmap})
        build(experiment, storage);
}

void
CheckWaypointWords(RefOrbitBackend experiment)
{
    const auto mode =
        RefOrbitBackendPolicy::IsHierarchicalCpu(experiment) ? GpuMode::Disabled : GpuMode::Auto;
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
    camera.SetOrbitStorage({RefOrbitStorageMode::LossyRC});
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
            constexpr uint64_t endpoints = 3;
            ASSERT_EQ(stats->Endpoints, endpoints);
            ASSERT_EQ(stats->Repeated, endpoints * 16'044 + 103);
            ASSERT_EQ(stats->Replayed, 0u);
        }
        std::vector<std::pair<uint64_t, RefOrbitSampleWords>> words;
        for (size_t i = 0; i < result->GetCompressedOrbitSize(); ++i) {
            const auto &entry = result->GetOrbitData()[i];
            const uint64_t index = entry.u.f.CompressionIndex;
            words.emplace_back(index, RefOrbitSampleWords::Capture(entry.x, entry.y));
        }
        return words;
    };
    const auto ordinary = build(RefOrbitBackend::STPeriodicity);
    ASSERT_TRUE(ordinary == build(experiment));
}

} // namespace

TEST(HierarchicalReturnMap_CpuStorageAndPeriodicity)
{
    CheckStorageAndPeriodicity(RefOrbitBackend::HierarchicalCpuST);
}

TEST(HierarchicalReturnMap_CpuWaypointWords) { CheckWaypointWords(RefOrbitBackend::HierarchicalCpuMT3); }

// Final feature position selected near the middle of View 31. The
// terminal sample is small enough to distinguish all three full-width
// operation orders. Use the menu preset so the regression and manual
// comparisons exercise the same input.
void
CheckHierarchicalPeriod452276(bool gpu)
{
    constexpr uint32_t bits = 4'928;
    constexpr uint32_t period = 452'276;
    constexpr uint32_t limit = 69'120'000;
    constexpr auto extras = PerturbExtras::Disable;
    MPIRPrecision scope{bits};
    Fractal camera{
        1080, 1080, nullptr, false, UINT64_MAX, true, gpu ? GpuMode::Auto : GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(limit);
    const auto preset = GetViewPreset(35, 1, 0, 0);
    ASSERT_EQ(preset.numIterations, limit);
    const PointZoomBBConverter view{
        preset.minX, preset.minY, preset.maxX, preset.maxY, PointZoomBBConverter::TestMode::Enabled};
    MPIRPrecision working{bits};
    // Match the application's finite midpoint, including truncation of
    // each edge before the addition. Keep the working width independent
    // of intermediate-precision reuse or a preset's precision defaults.
    const auto midpoint = [](const HighPrecision &left, const HighPrecision &right) {
        HighPrecision a, b, result;
        mpf_set(a.backend(), left.backend());
        mpf_set(b.backend(), right.backend());
        mpf_add(result.backend(), a.backend(), b.backend());
        mpf_div(result.backend(), result.backend(), HighPrecision{2}.backend());
        return result;
    };
    const auto cx = midpoint(view.GetMinX(), view.GetMaxX());
    const auto cy = midpoint(view.GetMinY(), view.GetMaxY());
    if (!gpu) {
        // Even with a complete fitted suffix, a caller can stop during
        // the protected prefix. Publish exactly the requested rows,
        // with no speculative endpoint or outstanding product workers.
        constexpr uint64_t firstReturn = 52'859;
        constexpr uint64_t extra = 5;
        constexpr auto backend = RefOrbitBackend::HierarchicalCpuMT3;
        const RefOrbitDecision decision{backend, bits, backend, std::nullopt};
        Platform::TaskWorkers workers;
        RefOrbitHierarchicalGenerator engine(
            cx.backend(), cy.backend(), limit, RefOrbitSampleFormat::Hdr32, decision, &workers, nullptr);
        for (uint64_t i = 1; i <= firstReturn + extra; ++i) {
            const auto sample = engine.NextRefOrbitSample(i);
            ASSERT_TRUE(sample.From == RefOrbitHierarchicalSource::Direct);
        }
        const auto stopped = engine.FinishRefOrbit();
        ASSERT_EQ(stopped.Direct, firstReturn + extra);
        ASSERT_EQ(stopped.ProtectedSteps, extra);
        ASSERT_EQ(stopped.Repeated + stopped.Endpoints + stopped.Replayed, 0u);
        ASSERT_EQ(stopped.Levels, 1u);
        CheckReturnMapBreakdown(stopped);
        ASSERT_EQ(stopped.PolynomialLevels.front().Start, firstReturn);
        ASSERT_EQ(stopped.PolynomialLevels.front().ProtectedSteps, extra);
        ASSERT_EQ(stopped.PolynomialLevels.front().Skipped, 0u);
        ASSERT_EQ(stopped.PolynomialLevels.front().Applications, 0u);
        CheckReturnMapBreakdown(engine.FinishRefOrbit());
    }
    const auto compare = [](double a, int32_t ea, double b, int32_t eb) {
        // Normalize each component independently, including a possible
        // binade carry in the GPU publication path.
        if (!a || !b)
            return a == b;
        const auto scale = std::ilogb(std::abs(a));
        const auto shift = int64_t(eb) - ea - scale;
        return shift >= -64 && shift <= 64 &&
               std::abs(std::ldexp(a, -scale) - std::ldexp(b, static_cast<int>(shift))) <=
                   std::ldexp(1.0, 1 - std::numeric_limits<float>::digits);
    };

    const auto check = [&](RefOrbitBackend baseline, RefOrbitBackend hierarchical) {
        RefOrbitCalc calculator(camera, UINT64_MAX);
        calculator.SetOptions(AddPointOptions::DontSave);
        calculator.SetReferencePrecisionOverride(bits);
        ASSERT_TRUE(calculator.FailOnHierarchicalRestart());
        ReturnMapScratchRows<RefOrbitSampleWords> reference;
        for (const auto backend : {baseline, hierarchical}) {
            calculator.SetPerturbationAlg(backend);
            calculator.ResetGuess(cx, cy);
            calculator.AddPerturbationReferencePoint<uint32_t,
                                                     HDRFloat<float>,
                                                     float,
                                                     extras,
                                                     RefOrbitCalc::BenchmarkMode::Disable>(view);
            const auto *result = calculator.GetLast<uint32_t, HDRFloat<float>, extras>();
            ASSERT_TRUE(result != nullptr);
            const auto &key = result->GetReferencePrecisionKey();
            ASSERT_EQ(key.WorkingBits, bits);
            ASSERT_EQ(result->GetCountOrbitEntries(), period + 1);
            ASSERT_EQ(result->GetPeriodMaybeZero(), period + 1);
            if (RefOrbitBackendPolicy::IsHierarchical(backend)) {
                ASSERT_TRUE(key.ReturnMap.has_value());
                const auto &stats = *key.ReturnMap;
                ASSERT_EQ(stats.FailureIndex, 0u);
                ASSERT_EQ(stats.GpuTarget, gpu);
                ASSERT_EQ(stats.Replayed, 0u);
                ASSERT_TRUE(stats.ProtectedSteps > 0);
                ASSERT_TRUE(stats.ExactReturns > 0);
                ASSERT_TRUE(stats.Repeated > 0);
                ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, period);
                ASSERT_TRUE(stats.CpuSteps + stats.GpuSamples < period);
                CheckReturnMapBreakdown(stats);
                ASSERT_TRUE(!stats.PolynomialLevels.empty());
                ASSERT_EQ(stats.PolynomialLevels.front().Length, 52'859u);
                if (gpu) {
                    ASSERT_EQ(key.ActiveLimbs, 154u);
                    ASSERT_EQ(key.StorageLimbs, 256u);
                    ASSERT_EQ(stats.CpuSteps, 0u);
                    ASSERT_TRUE(stats.FitWork.DeviceRows > 0);
                    ASSERT_TRUE(stats.FitWork.DevicePieces > 1);
                    ASSERT_TRUE(stats.PolynomialLevels.front().Training.DeviceRows > 0);
                } else {
                    // The first training request crosses the 32nd batch.
                    // Only the even checkpoints remain after one thinning.
                    constexpr size_t prefix = 52'859;
                    constexpr auto boundaries = (prefix - 1) / (2 * RefOrbitCaptureBatchSize);
                    ASSERT_EQ(stats.HistoryCpuUpdates + boundaries + 1, prefix);
                    ASSERT_EQ(stats.FitWork.DeviceRows, 0u);
                    ASSERT_EQ(stats.GpuSamples, 0u);
                    if (backend == RefOrbitBackend::HierarchicalCpuST) {
                        ASSERT_EQ(stats.MaxFitThreads, 1u);
                        ASSERT_EQ(stats.Mt2Steps + stats.Mt3Steps, 0u);
                    } else if (backend == RefOrbitBackend::HierarchicalCpuMT2) {
                        ASSERT_EQ(stats.Mt2Steps, stats.CpuSteps);
                    } else if (backend == RefOrbitBackend::HierarchicalCpuMT3) {
                        ASSERT_EQ(stats.Mt3Steps, stats.CpuSteps);
                        ASSERT_TRUE(stats.Repeated > period / 2);
                        if (Platform::LogicalProcessorCount() > 1) {
                            ASSERT_TRUE(stats.MaxFitThreads > 1);
                            // The second map consumes a certified suffix
                            // of the first. Count each fitted row once.
                            ASSERT_TRUE(stats.FitWork.SharedRows > 0);
                            ASSERT_TRUE(stats.FitWork.ScalarProducts < 22 * stats.FitWork.Rows);
                        }
                    } else {
                        ASSERT_EQ(stats.Mt3Steps, 0u);
                    }
                }
            } else {
                ASSERT_FALSE(key.ReturnMap.has_value());
            }
            RefOrbitStorageReader reader{*result};
            for (size_t i = 0; i <= period; ++i) {
                HDRFloat<float> real, imag;
                result->GetComplex(reader, i, real, imag);
                const auto word = RefOrbitSampleWords::Capture(real, imag);
                if (backend == baseline) {
                    if (i == period) {
                        // Scale both components of the tiny terminal value by
                        // 2^2550. The final return separates operation orders
                        // that otherwise give the same HDR float samples.
                        const auto x = std::ldexp(double(word.X), word.Ex + 2550);
                        const auto y = std::ldexp(double(word.Y), word.Ey + 2550);
                        const bool squares = baseline == RefOrbitBackend::MTPeriodicity3;
                        const double expectedX = gpu ? -1.36835432 : squares ? -0.83263734 : -0.82681283;
                        const double expectedY = gpu ? -1.39257669 : squares ? -0.40567615 : -0.73632398;
                        ASSERT_TRUE(std::abs(x - expectedX) < 2 * std::numeric_limits<float>::epsilon());
                        ASSERT_TRUE(std::abs(y - expectedY) < 2 * std::numeric_limits<float>::epsilon());
                    }
                    reference.Append(word);
                    continue;
                }
                const auto expected = reference.Get(i);
                if (backend == RefOrbitBackend::MTPeriodicity2) {
                    ASSERT_TRUE(word == expected);
                } else {
                    ASSERT_TRUE(compare(expected.X, expected.Ex, word.X, word.Ex));
                    ASSERT_TRUE(compare(expected.Y, expected.Ey, word.Y, word.Ey));
                }
            }
        }
    };
    if (gpu) {
        check(RefOrbitBackend::GpuDirect, RefOrbitBackend::HierarchicalGpuDirect);
        check(RefOrbitBackend::GPU, RefOrbitBackend::HierarchicalGpuNtt);
    } else {
        check(RefOrbitBackend::STPeriodicity, RefOrbitBackend::MTPeriodicity2);
        check(RefOrbitBackend::STPeriodicity, RefOrbitBackend::HierarchicalCpuST);
        check(RefOrbitBackend::MTPeriodicity2, RefOrbitBackend::HierarchicalCpuMT2);
        check(RefOrbitBackend::MTPeriodicity3, RefOrbitBackend::HierarchicalCpuMT3);
        check(RefOrbitBackend::STPeriodicity, RefOrbitBackend::HierarchicalReturnMap);
    }
}

TEST(HierarchicalReturnMap_Period452276Cpu) { CheckHierarchicalPeriod452276(false); }

const bool hierarchicalPeriod452276Gpu = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Period452276Gpu",
    [] { CheckHierarchicalPeriod452276(true); },
    true,
    "",
    false);

TEST(HierarchicalReturnMap_ManualSelection)
{
    constexpr auto hierarchical = RefOrbitBackend::HierarchicalReturnMap;
    constexpr auto direct = RefOrbitBackend::HierarchicalGpuDirect;
    constexpr auto ntt = RefOrbitBackend::HierarchicalGpuNtt;
    constexpr auto st = RefOrbitBackend::HierarchicalCpuST;
    constexpr auto mt2 = RefOrbitBackend::HierarchicalCpuMT2;
    constexpr auto mt3 = RefOrbitBackend::HierarchicalCpuMT3;
    for (const auto option : {hierarchical, st, mt2, mt3, direct, ntt}) {
        ASSERT_TRUE(RefOrbitBackendPolicy::IsHierarchical(option));
        ASSERT_EQ(RefOrbitBackendPolicy::IsGpu(option), option == direct || option == ntt);
        ASSERT_FALSE(RefOrbitBackendPolicy::RequiresReuse(option));
        ASSERT_TRUE(RefOrbitBackendPolicy::FromCommand(RefOrbitBackendPolicy::MenuCommand(option)) ==
                    option);
        for (const auto other : {hierarchical, st, mt2, mt3, direct, ntt}) {
            ASSERT_EQ(RefOrbitBackendPolicy::InvalidatesCache(option, other), option != other);
            ASSERT_EQ(RefOrbitBackendPolicy::MatchesProducer(option, other), option == other);
        }
    }
    const auto &renderer = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    for (const uint64_t bits : {256u, 14'784u, 21'824u, 131'136u, 380'544u}) {
        const auto automatic = RefOrbitBackendPolicy::ResolveAuto(bits, true, renderer, 32);
        ASSERT_FALSE(RefOrbitBackendPolicy::IsHierarchical(automatic));
        const auto a = RefOrbitBackendPolicy::PlanGpu(hierarchical, bits, 0, 1'000'000);
        const auto b = RefOrbitBackendPolicy::PlanGpu(ntt, bits, 0, 1'000'000);
        ASSERT_TRUE(a.Gpu.has_value() && b.Gpu.has_value());
        ASSERT_TRUE(b.Gpu->Arithmetic == HpShark::OrbitProduct::Transform);
        ASSERT_EQ(a.Gpu->WorkingBits(), b.Gpu->WorkingBits());
        ASSERT_TRUE(a.Gpu->WorkingBits() >= bits);
    }
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    // The manual product choice must not depend on an assumed setup time.
    const auto shortPlan = RefOrbitBackendPolicy::PlanGpu(hierarchical, 80'000, 0, 1);
    const auto longPlan = RefOrbitBackendPolicy::PlanGpu(hierarchical, 80'000, 0, 1'000'000);
    ASSERT_TRUE(shortPlan.Gpu.has_value() && longPlan.Gpu.has_value());
    ASSERT_TRUE(shortPlan.Gpu->Arithmetic == HpShark::OrbitProduct::Transform);
    ASSERT_TRUE(shortPlan.Gpu->Arithmetic == longPlan.Gpu->Arithmetic);
    ASSERT_TRUE(RefOrbitBackendPolicy::PlanGpu(direct, 80'000, 0, 1).Gpu->Arithmetic ==
                HpShark::OrbitProduct::Complete);
    const auto disabled = RefOrbitBackendPolicy::Resolve(hierarchical, 512, {}, camera, 32);
    ASSERT_FALSE(disabled.Gpu.has_value());
    ASSERT_TRUE(disabled.Backend == st);
    ASSERT_TRUE(RefOrbitBackendPolicy::Resolve(hierarchical, 640, {}, camera, 3).Backend == mt2);
    ASSERT_TRUE(RefOrbitBackendPolicy::Resolve(hierarchical, 640, {}, camera, 2).Backend == mt2);
    ASSERT_TRUE(RefOrbitBackendPolicy::Resolve(hierarchical, 640, {}, camera, 1).Backend == st);
    ASSERT_TRUE(RefOrbitBackendPolicy::Resolve(mt2, 512, {}, camera, 1).Backend == mt2);
    ASSERT_TRUE(RefOrbitBackendPolicy::Resolve(st, 640, {}, camera, 32).Backend == st);
    ASSERT_TRUE(RefOrbitBackendPolicy::Resolve(mt3, 512, {}, camera, 1).Backend == mt3);
}

TEST(HierarchicalReturnMap_MappedRows)
{
    // Reuse the actual HDR control/publication type across several
    // mapping extensions. Signed zero and the unreduced control
    // exponent would be lost by a numeric conversion during copying.
    using Row = RefOrbitSample<HDRFloat<double>>;
    ReturnMapScratchRows<Row> rows;
    const auto make = [](int32_t i) {
        return Row{HDRFloat<double>{-i, -0.0}, HDRFloat<double>{-i - 1, 1.0 + i * 0x1p-20}};
    };
    const auto check = [&](size_t index, int32_t expected) {
        const auto row = rows.Get(index);
        const auto original = make(expected);
        ASSERT_TRUE(RefOrbitSampleWords::Capture(row.Control, row.Published) ==
                    RefOrbitSampleWords::Capture(original.Control, original.Published));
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

TEST(HierarchicalReturnMap_CoefficientArithmetic)
{
    // Asymmetric dyadics near cancellation. Form a reference with enough
    // significant limbs for all four exact scalar products and both sums.
    constexpr uint32_t sourceBits = 1024;
    constexpr uint32_t oracleBits = 3 * sourceBits;
    MPIRPrecision precision{oracleBits};
    ScopedMpirComplex left(sourceBits), right(sourceBits), result(sourceBits);
    ScopedMpirComplex exact(oracleBits), temp(oracleBits);
    ReturnMapArithmetic arithmetic(sourceBits);
    const auto set = [&](mpf_ptr value, int high, uint32_t shift) {
        mpf_set_si(value, high);
        mpf_set_ui(temp.Real(), 1);
        mpf_div_2exp(temp.Real(), temp.Real(), shift);
        mpf_add(value, value, temp.Real());
    };
    const auto check = [&](const ScopedMpirComplex &operand, uint32_t bits) {
        result.SetWorkingBits(bits);
        const auto radius = arithmetic.Multiply(result, left, operand);
        mpf_mul(temp.Real(), left.Real(), operand.Real());
        mpf_mul(temp.Imag(), left.Imag(), operand.Imag());
        mpf_sub(exact.Real(), temp.Real(), temp.Imag());
        mpf_mul(temp.Real(), left.Real(), operand.Imag());
        mpf_mul(temp.Imag(), left.Imag(), operand.Real());
        mpf_add(exact.Imag(), temp.Real(), temp.Imag());
        mpf_sub(temp.Real(), exact.Real(), result.Real());
        mpf_sub(temp.Imag(), exact.Imag(), result.Imag());
        mpf_abs(temp.Real(), temp.Real());
        mpf_abs(temp.Imag(), temp.Imag());
        mpf_add(temp.Real(), temp.Real(), temp.Imag());
        ASSERT_TRUE(radius.IsFinite());
        if (mpf_sgn(temp.Real()))
            ASSERT_TRUE(
                ReturnMapErrorBound::Less(ReturnMapErrorBound::FromMpfUpper(temp.Real()), radius));
    };
    for (const int sign : {-1, 1}) {
        set(left.Real(), 1, 887);
        set(left.Imag(), sign, 439);
        set(right.Real(), -1, 563);
        set(right.Imag(), sign, 791);
        for (const auto bits : {64u, 192u, 512u, sourceBits}) {
            check(right, bits);
            check(left, bits);
        }
    }
    // Exact cancellation in both a sum and a difference.
    mpf_neg(left.Imag(), left.Real());
    mpf_set(right.Imag(), right.Real());
    check(right, 128);
    check(left, 128);
}

TEST(HierarchicalReturnMap_GrowingDegree)
{
    // A synthetic transfer, independent of any preset. Successive changes
    // in the size of 2H make one further power useful on each row. Four
    // dyadic steps need at most 16*513 fractional places for these inputs.
    constexpr uint32_t bits = 384;
    constexpr uint32_t oracleBits = 16'384;
    MPIRPrecision precision{oracleBits};
    RefOrbitFitPlan plan;
    plan.Terms = RefOrbitFitPlan::MaxTerms;
    plan.Shift = 1;
    plan.ShiftDomain = ReturnMapErrorBound::PowerOfTwo(-512);
    plan.Bits.fill(bits);
    constexpr std::array<unsigned, 4> exponents{0, 240, 588, 1260};
    constexpr std::array<uint64_t, 4> products{3, 8, 14, 22};
    for (const int sign : {-1, 1}) {
        RefOrbitReturnPolynomial map{plan, {}};
        ScopedMpirComplex h(bits), t(bits), out(bits), zero(bits);
        ScopedMpirComplex exact(oracleBits), scratch(oracleBits);
        mpf_set_si(t.Real(), sign);
        mpf_div_2exp(t.Real(), t.Real(), 513);
        mpf_set(exact.Real(), t.Real());
        for (size_t i = 0; i < exponents.size(); ++i) {
            mpf_set_ui(h.Real(), 1);
            mpf_div_2exp(h.Real(), h.Real(), exponents[i]);
            mpf_mul_2exp(scratch.Real(), h.Real(), 1);
            mpf_add(scratch.Real(), scratch.Real(), exact.Real());
            mpf_mul(exact.Real(), exact.Real(), scratch.Real());
            map.Variation();
            ASSERT_TRUE(map.Advance(h, {}, nullptr));
            ASSERT_EQ(map.ActiveTerms(), i + 1);
            RefOrbitFitWork work{};
            work.ChargeRow(static_cast<uint32_t>(map.ActiveTerms()));
            ASSERT_EQ(work.ScalarProducts, products[i]);
            ReturnMapErrorBound radius;
            ASSERT_TRUE(map.Step(zero, {}, t, {}, out, radius));
            ASSERT_TRUE(radius.IsFinite());
            ASSERT_EQ(mpf_sgn(out.Imag()), 0);
            mpf_sub(scratch.Real(), exact.Real(), out.Real());
            // In particular, the first discarded t² must still be
            // covered after activation. There is no independent noise.
            ASSERT_TRUE(mpf_sgn(scratch.Real()) != 0);
            ASSERT_TRUE(
                ReturnMapErrorBound::Less(ReturnMapErrorBound::FromMpfUpper(scratch.Real()), radius));
        }
    }
    // The fixed-order oracle starts with all requested powers.
    plan.FullWidth = true;
    RefOrbitReturnPolynomial oracle{plan, {}};
    ASSERT_EQ(oracle.ActiveTerms(), plan.Terms);
}

// Test the digit window independently of the projection and the polynomial
// remainder. Each prefix is a separate block. Its last coefficient must
// be within three low units, per component, of a convolution of the
// preceding block's actual output and the clipped input.
void
CheckFoldedColumns(std::span<const HpShark::RefOrbitFitPiece> pieces,
                   std::span<const HpShark::RefOrbitFitRow> rows,
                   std::span<const HpShark::RefOrbitFitDigit> input,
                   std::span<const HpShark::RefOrbitFitDigit> output,
                   int stride)
{
    constexpr int bits = HpShark::RefOrbitFitDigit::Bits;
    constexpr int powers = HpShark::RefOrbitFitDigit::Powers;
    // Grid shifts in this fixture are at most a few hundred bits in
    // addition to each complete product. Retain all of these dyadics.
    constexpr int precision = 3 * HpShark::RefOrbitFitDigit::MaximumDigits * bits;
    ScopedMpirComplex h(precision), actual(precision), expected(precision), term(precision);
    std::array<ScopedMpirComplex, powers> old{ScopedMpirComplex(precision),
                                              ScopedMpirComplex(precision),
                                              ScopedMpirComplex(precision),
                                              ScopedMpirComplex(precision)};
    mpf_set_ui(old[0].Real(), 1);
    auto read = [&](ScopedMpirComplex &out,
                    HpShark::RefOrbitFitGrid grid,
                    const HpShark::RefOrbitFitDigit *data) {
        mpf_set_ui(out.Real(), 0);
        mpf_set_ui(out.Imag(), 0);
        for (int j = 0; j < grid.Count; ++j) {
            const int pos = (grid.Low + j) * bits;
            mpf_set_si(term.Real(), data[j].Real);
            mpf_set_si(term.Imag(), data[j].Imag);
            for (auto *v : {&term.Real()[0], &term.Imag()[0]}) {
                if (pos >= 0)
                    mpf_mul_2exp(v, v, pos);
                else
                    mpf_div_2exp(v, v, -pos);
            }
            mpf_add(out.Real(), out.Real(), term.Real());
            mpf_add(out.Imag(), out.Imag(), term.Imag());
        }
    };
    const auto addProduct = [&](const ScopedMpirComplex &x, const ScopedMpirComplex &y) {
        mpf_mul(term.Real(), x.Real(), y.Real());
        mpf_mul(term.Imag(), x.Imag(), y.Imag());
        mpf_add(expected.Real(), expected.Real(), term.Real());
        mpf_sub(expected.Real(), expected.Real(), term.Imag());
        mpf_mul(term.Real(), x.Real(), y.Imag());
        mpf_mul(term.Imag(), x.Imag(), y.Real());
        mpf_add(expected.Imag(), expected.Imag(), term.Real());
        mpf_add(expected.Imag(), expected.Imag(), term.Imag());
    };
    for (size_t i = 0; i < pieces.size(); ++i) {
        const size_t j = pieces[i].First + pieces[i].Count - 1;
        const auto &row = rows[j];
        read(h, row.Base, input.data() + j * stride);
        const std::array grids{row.Linear, row.Quadratic, row.Cubic, row.Quartic};
        for (int t = powers - 1; t >= 0; --t) {
            mpf_set_ui(expected.Real(), 0);
            mpf_set_ui(expected.Imag(), 0);
            addProduct(h, old[t]);
            addProduct(h, old[t]);
            for (int k = 0; k < t; ++k)
                addProduct(old[k], old[t - 1 - k]);
            const auto grid = grids[t];
            read(actual, grid, output.data() + (i * powers + t) * stride);
            mpf_sub(term.Real(), actual.Real(), expected.Real());
            mpf_sub(term.Imag(), actual.Imag(), expected.Imag());
            for (auto *v : {&term.Real()[0], &term.Imag()[0]}) {
                if (!grid.Count) {
                    ASSERT_EQ(mpf_sgn(v), 0);
                    continue;
                }
                const int shift = grid.Low * bits;
                if (shift > 0)
                    mpf_div_2exp(v, v, shift);
                else
                    mpf_mul_2exp(v, v, -shift);
                mpf_abs(v, v);
                ASSERT_TRUE(mpf_cmp_ui(v, 3) < 0);
            }
            old[t].Swap(actual);
        }
    }
}

// All prefixes of the same signed complex input are independent pieces.
// Compare the resulting endpoint disks with direct dyadic recurrence at
// enough precision to hold the full denominator after every square.
void
CheckDevicePolynomial()
{
    constexpr size_t steps = 5;
    constexpr uint32_t maxBits = 5'696;
    constexpr uint32_t oracleBits = (2 * maxBits + 512) * (1u << steps);
    MPIRPrecision scope(oracleBits);
    for (const uint32_t bits : {64u, 384u, 2'880u, maxBits}) {
        RefOrbitFitPlan plan;
        plan.Terms = RefOrbitFitPlan::MaxTerms;
        plan.FullWidth = true;
        plan.Shift = 1;
        plan.ShiftDomain = ReturnMapErrorBound::PowerOfTwo(-int64_t(bits / 5));
        plan.Bits.fill(bits);
        const auto stride = RefOrbitReturnPolynomial(plan, {}).DeviceStride();
        std::vector<HpShark::RefOrbitFitPiece> pieces;
        std::vector<HpShark::RefOrbitFitRow> rows;
        std::vector<HpShark::RefOrbitFitDigit> input;
        std::vector<std::unique_ptr<RefOrbitReturnPolynomial>> maps;
        std::array<ScopedMpirComplex, steps> base{ScopedMpirComplex(oracleBits),
                                                  ScopedMpirComplex(oracleBits),
                                                  ScopedMpirComplex(oracleBits),
                                                  ScopedMpirComplex(oracleBits),
                                                  ScopedMpirComplex(oracleBits)};
        ScopedMpirComplex scratch(oracleBits), noise(oracleBits);
        for (size_t i = 0; i < steps; ++i) {
            // Cross a byte/limb boundary, force sign changes, put
            // nonzero data below the clipping point, and include a
            // base with one exact zero component.
            mpf_set_si(base[i].Real(), i % 2 ? -13 : 9);
            mpf_div_2exp(base[i].Real(), base[i].Real(), 4 + i * 7);
            mpf_set_ui(noise.Real(), 1);
            mpf_div_2exp(noise.Real(), noise.Real(), bits + 137 + i);
            mpf_sub(base[i].Real(), base[i].Real(), noise.Real());
            if (i != 1) {
                mpf_set_si(base[i].Imag(), i % 3 ? -5 : 7);
                mpf_div_2exp(base[i].Imag(), base[i].Imag(), 4 + i * 11);
                mpf_add(base[i].Imag(), base[i].Imag(), noise.Real());
            }
            auto &map = maps.emplace_back(
                std::make_unique<RefOrbitReturnPolynomial>(plan, ReturnMapErrorBound{}));
            pieces.push_back({static_cast<uint32_t>(rows.size()), static_cast<uint32_t>(i + 1)});
            for (size_t j = 0; j <= i; ++j) {
                map->BoundedVariation();
                input.resize(input.size() + stride);
                ASSERT_TRUE(map->PlanDeviceRow(
                    base[j], {}, rows.emplace_back(), input.data() + input.size() - stride));
            }
        }
        const size_t slots = stride * HpShark::RefOrbitFitDigit::Powers;
        std::vector<HpShark::RefOrbitFitDigit> output(pieces.size() * slots);
        HpShark::FitRefOrbitPolynomials(stride, pieces, rows, input, output);
        CheckFoldedColumns(pieces, rows, input, output, stride);
        for (size_t i = 0; i < steps; ++i)
            maps[i]->SetDeviceCoefficients(
                rows[pieces[i].First + pieces[i].Count - 1], output.data() + i * slots, stride);
        // Reuse exactly the same coefficient arrays at two inputs.
        for (int sign : {-1, 1}) {
            ScopedMpirComplex delta(oracleBits), temporary(oracleBits), actual(oracleBits);
            ScopedMpirComplex argument(bits), result(bits), zero(bits);
            mpf_set_si(argument.Real(), sign);
            mpf_set_si(argument.Imag(), -1);
            mpf_div_2exp(argument.Real(), argument.Real(), bits / 5 + 2);
            mpf_div_2exp(argument.Imag(), argument.Imag(), bits / 5 + 3);
            mpf_set(actual.Real(), argument.Real());
            mpf_set(actual.Imag(), argument.Imag());
            for (size_t i = 0; i < steps; ++i) {
                mpf_mul_2exp(delta.Real(), base[i].Real(), 1);
                mpf_mul_2exp(delta.Imag(), base[i].Imag(), 1);
                mpf_add(delta.Real(), delta.Real(), actual.Real());
                mpf_add(delta.Imag(), delta.Imag(), actual.Imag());
                mpf_mul(scratch.Real(), delta.Real(), actual.Real());
                mpf_mul(scratch.Imag(), delta.Imag(), actual.Imag());
                mpf_sub(temporary.Real(), scratch.Real(), scratch.Imag());
                mpf_mul(scratch.Real(), delta.Real(), actual.Imag());
                mpf_mul(scratch.Imag(), delta.Imag(), actual.Real());
                mpf_add(temporary.Imag(), scratch.Real(), scratch.Imag());
                actual.Swap(temporary);
                ReturnMapErrorBound error;
                ASSERT_TRUE(maps[i]->Step(zero, {}, argument, {}, result, error));
                ASSERT_TRUE(error.IsFinite());
                mpf_sub(scratch.Real(), actual.Real(), result.Real());
                mpf_sub(scratch.Imag(), actual.Imag(), result.Imag());
                ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapMagnitude(scratch), error));
                ASSERT_TRUE(ReturnMapErrorBound::Less(error, ReturnMapMagnitude(actual)));
            }
        }
    }
}

const bool hierarchicalDevicePolynomial = TestFramework::RegisterCase(
    "HierarchicalReturnMap_DevicePolynomial", CheckDevicePolynomial, true, "", false);

TEST(HierarchicalReturnMap_RoundingWindow)
{
    // The witness is two-sided. Values immediately above or below an
    // integer have no suitable bit on one side, even across a limb seam.
    MPIRPrecision precision{256};
    HighPrecision x, low{1};
    mpf_div_2exp(low.backend(), low.backend(), 130);
    const auto narrow = ReturnMapErrorBound::PowerOfTwo(-132);
    const auto touching = ReturnMapErrorBound::PowerOfTwo(-130);
    for (int sign : {-1, 1}) {
        mpf_set_si(x.backend(), sign);
        ASSERT_FALSE(RefOrbitHierarchicalRounding::InsideCell(x.backend(), narrow, 0));
        mpf_add(x.backend(), x.backend(), low.backend());
        ASSERT_TRUE(RefOrbitHierarchicalRounding::InsideCell(x.backend(), narrow, 0));
        ASSERT_FALSE(RefOrbitHierarchicalRounding::InsideCell(x.backend(), touching, 0));
        mpf_sub(x.backend(), x.backend(), low.backend());
        mpf_sub(x.backend(), x.backend(), low.backend());
        ASSERT_TRUE(RefOrbitHierarchicalRounding::InsideCell(x.backend(), narrow, 0));
        ASSERT_FALSE(RefOrbitHierarchicalRounding::InsideCell(x.backend(), touching, 0));
    }
}

TEST(HierarchicalReturnMap_ExactCheckpoint)
{
    // Force a precision drop after Z4, then reconstruct the state at
    // Z12 privately. Compare both MPIR operands to a full-width trace,
    // not just their projections. The repair must publish no old rows.
    constexpr uint32_t bits = 512;
    constexpr uint64_t last = 12;
    constexpr uint64_t checkpoint = 4;
    MPIRPrecision precision{bits};
    const HighPrecision cx{-0.71}, cy{0.19};
    Platform::TaskWorkers workers;
    for (const auto backend : {RefOrbitBackend::HierarchicalCpuST,
                               RefOrbitBackend::HierarchicalCpuMT2,
                               RefOrbitBackend::HierarchicalCpuMT3}) {
        const RefOrbitDecision decision{backend, bits, backend, std::nullopt};
        const RefOrbitPrecisionHints hints(bits);
        const auto run = [&](bool narrow, ScopedMpirComplex &row) {
            RefOrbitReturnMapStats stats;
            RefOrbitHierarchicalTrajectory trajectory(
                cx.backend(), cy.backend(), last, bits, bits, bits, decision, &workers, stats);
            ReturnMapErrorBound x, y, radius;
            ASSERT_EQ(trajectory.RecoveryIndex(), 0u);
            for (uint64_t i = 1; i < last; ++i) {
                const auto width = narrow && i > checkpoint ? 128u : bits;
                ASSERT_TRUE(trajectory.Prepare(i, width, nullptr, row));
                ASSERT_TRUE(trajectory.Read(i, row, x, y, radius));
                trajectory.Accept(i, ReturnMapMagnitude(row), hints);
            }
            if (narrow) {
                ASSERT_FALSE(radius.IsZero());
                ASSERT_EQ(trajectory.RecoveryIndex(), checkpoint);
                bool cancelled = false;
                ASSERT_TRUE(trajectory.RestoreExact(last, row, cancelled));
                ASSERT_FALSE(cancelled);
                ASSERT_EQ(stats.Replayed, last - checkpoint);
                ASSERT_EQ(stats.CheckpointRestores, 1u);
            }
            ASSERT_EQ(stats.CpuSteps, last - 1);
            ASSERT_TRUE(trajectory.Prepare(last, bits, nullptr, row));
            ASSERT_TRUE(trajectory.Read(last, row, x, y, radius));
            ASSERT_TRUE(radius.IsZero());
            trajectory.Drain();
        };
        ScopedMpirComplex reference(bits + GMP_NUMB_BITS), restored(bits + GMP_NUMB_BITS);
        run(false, reference);
        run(true, restored);
        ASSERT_EQ(mpf_cmp(reference.Real(), restored.Real()), 0);
        ASSERT_EQ(mpf_cmp(reference.Imag(), restored.Imag()), 0);
    }
}

TEST(HierarchicalReturnMap_CpuAndBoundaries)
{
    // At small widths the hierarchical recurrence runs entirely on the CPU.
    // A dyadic seed on an ST truncation boundary still satisfies the
    // renderer-spacing contract. A sign-ambiguous component never does.
    MPIRPrecision precision{512};
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
    const HighPrecision x{-0.625}, y{0.25};
    const auto dyadic = CompareSamples<HDRFloat<double>>(x, y, 17, nullptr, backend);
    ASSERT_EQ(dyadic.CpuSteps, 17u);
    ASSERT_EQ(dyadic.GpuSamples, 0u);

    // Although the gain at the repelling fixed point would suggest
    // dropping limbs, no reusable return occurred. No need for a history
    // or a speculative loss of the exact CPU checkpoint.
    HighPrecision imaginary{1};
    mpf_div_2exp(imaginary.backend(), imaginary.backend(), 420);
    const auto fixed =
        CompareSamples<HDRFloat<double>>(HighPrecision{-2}, imaginary, 170, nullptr, backend);
    ASSERT_EQ(fixed.CpuSteps, 170u);
    ASSERT_EQ(fixed.PrecisionDrops, 0u);
    ASSERT_EQ(fixed.CpuUpdates, 169u);
    ASSERT_EQ(fixed.HistoryCpuUpdates, 0u);
    ASSERT_EQ(fixed.GpuSamples, 0u);

    // At x=-1/2 the second imaginary coordinate is exactly zero.
    // Identical finite arithmetic must not invent sign uncertainty.
    const auto crossing = CompareSamples<HDRFloat<double>>(HighPrecision{-0.5}, y, 3, nullptr, backend);
    ASSERT_EQ(crossing.Direct, 3u);
    HighPrecision tiny{1};
    mpf_div_2exp(tiny.backend(), tiny.backend(), 500);
    const auto seed = CompareSamples<HDRFloat<float>>(x, tiny, 1, nullptr, backend);
    ASSERT_EQ(seed.Direct, 1u);
    ASSERT_EQ(seed.GpuSamples, 0u);
    CompareSamples<HDRFloat<float>>(HighPrecision{-2}, HighPrecision{0}, 256, nullptr, backend);
    CompareSamples<HDRFloat<float>>(HighPrecision{0}, HighPrecision{0}, 3, nullptr, backend);
    CompareSamples<HDRFloat<float>>(HighPrecision{-0.75}, HighPrecision{0}, 128, nullptr, backend);
    CompareSamples<HDRFloat<float>>(HighPrecision{1}, HighPrecision{0.1}, 5, nullptr, backend);
    CompareSamples<HDRFloat<float>>(HighPrecision{-0.75}, HighPrecision{0.1}, 35, nullptr, backend);
}

TEST(HierarchicalReturnMap_CpuProjections)
{
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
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
    // map on history that includes that block and the resumed recurrence.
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

TEST(HierarchicalReturnMap_NonRecordShorterPlan)
{
    // Feed the planner a synthetic sequence of magnitudes. At the first
    // return, 2*depth bits of cancellation still leave a GPU-sized fit.
    // Later amplification makes a *shallower* return affordable, even
    // though there is room for only the original prefix at that point.
    constexpr int depth = 3'500;
    constexpr size_t length = MinimumReturnMapBlock;
    constexpr size_t stretch = 2 * depth + 400;
    constexpr size_t start = length + stretch + 1;
    RefOrbitPrecisionHints hints{RefOrbitFitCeiling + 2 * depth + 104};
    const auto half = ReturnMapErrorBound::PowerOfTwo(-1);
    const auto two = ReturnMapErrorBound::PowerOfTwo(1);
    const auto first = ReturnMapErrorBound::PowerOfTwo(-depth);
    const auto later = ReturnMapErrorBound::PowerOfTwo(-depth + 500);
    for (size_t j = 1; j < length; ++j)
        hints.Observe(half);
    ASSERT_FALSE(hints.Candidate(length, start, first, true));
    hints.Observe(first);
    for (size_t j = 0; j < stretch; ++j)
        hints.Observe(two);

    // A short trial requires a ready wide history and a complete
    // endpoint. Rejected preconditions must not consume the length slot.
    ASSERT_FALSE(hints.Candidate(start, length - 1, later, true));
    ASSERT_FALSE(hints.Candidate(start, length, later, false));
    const auto plan = hints.Candidate(start, length, later, true);
    ASSERT_TRUE(plan.has_value());
    ASSERT_EQ(plan->Length, length);
    ASSERT_TRUE(plan->Bits.front() < RefOrbitFitCeiling);
    ASSERT_FALSE(hints.Candidate(start, length, later, true));
}

namespace {

// Compare the occupied MPIR limbs, including the extra limb beyond the
// nominal precision. Numerically equal coordinates can have different
// representations, and a one-bit radius change can affect a later jump.
void
CheckInterpolationWords(const ScopedMpirComplex &a,
                        const ScopedMpirComplex &b,
                        ReturnMapErrorBound da,
                        ReturnMapErrorBound db)
{
    const auto check = [](mpf_srcptr x, mpf_srcptr y) {
        ASSERT_EQ(x->_mp_prec, y->_mp_prec);
        ASSERT_EQ(x->_mp_size, y->_mp_size);
        if (x->_mp_size) {
            ASSERT_EQ(x->_mp_exp, y->_mp_exp);
            ASSERT_TRUE(std::equal(x->_mp_d, x->_mp_d + std::abs(x->_mp_size), y->_mp_d));
        }
    };
    check(a.Real(), b.Real());
    check(a.Imag(), b.Imag());
    ASSERT_EQ(da.Magnitude().getExp(), db.Magnitude().getExp());
    ASSERT_EQ(std::bit_cast<uint64_t>(da.Magnitude().getMantissa()),
              std::bit_cast<uint64_t>(db.Magnitude().getMantissa()));
}

// Compare every occupied digit for both carry-out cases, including
// maximal runs of carry propagation and clipping of spare source limbs.
// Exercise unequal sizes, odd and even transform stages and reuse a
// large root table for a smaller transform. Zero stays on the host.
const bool interpolationDeviceProducts = TestFramework::RegisterCase(
    "HierarchicalReturnMap_InterpolationDeviceProducts",
    [] {
        HpShark::NTT::InterpolationProducts products;
        std::mt19937_64 digits(0x9ba28db5u);
        const auto fill = [&](mpf_ptr x, int count, unsigned pattern, int sign) {
            ASSERT_TRUE(count <= x->_mp_prec + 1);
            x->_mp_size = sign * count;
            x->_mp_exp = sign * 32771;
            for (int i = 0; i < count; ++i)
                x->_mp_d[i] = pattern ? digits() : std::numeric_limits<mp_limb_t>::max();
            if (pattern == 1)
                x->_mp_d[count - 1] = 1;
            else
                x->_mp_d[count - 1] |= mp_limb_t(1) << 63;
        };
        // Include both sides of a shortened transform, all five B20
        // offsets in the last group, one-sided products and a length
        // past the largest admissible B20 transform.
        for (const int width : {256,  257,  279,  280,   281,   282,   283,   319,    320, 321, 509,
                                1024, 2039, 4096, 16383, 33772, 81920, 81921, 131073, 279, 8221}) {
            const auto bits = width * GMP_NUMB_BITS;
            ScopedMpirComplex input(bits + 4 * GMP_NUMB_BITS), actual(bits), expected(bits);
            for (unsigned pattern = 0; pattern < 3; ++pattern) {
                fill(input.Real(), width + int(pattern), pattern, pattern == 1 ? -1 : 1);
                fill(input.Imag(),
                     pattern == 2 ? 256 : std::max(256, width - 13),
                     pattern,
                     pattern ? -1 : 1);
                const auto issued = products.DeviceProducts();
                mpf_mul(expected.Real(), input.Real(), input.Imag());
                products.Multiply(actual.Real(), input.Real(), input.Imag());
                mpf_mul(expected.Imag(), input.Real(), input.Real());
                products.Multiply(actual.Imag(), input.Real(), input.Real());
                // A silent CPU fallback would turn the comparison into
                // two calls to the host routine on the very same inputs.
                ASSERT_EQ(products.DeviceProducts() - issued, 2u);
                CheckInterpolationWords(actual, expected, {}, {});
            }
        }
        ScopedMpirComplex zero(1024);
        const auto before = products.DeviceProducts();
        products.Multiply(zero.Real(), zero.Imag(), zero.Imag());
        ASSERT_EQ(mpf_sgn(zero.Real()), 0);
        ASSERT_EQ(products.DeviceProducts(), before);
    },
    true,
    "",
    false);

void
CheckInterpolationTeam(const RefOrbitInterpolationDisk &disk,
                       std::span<const RefOrbitReturnObservation> observations,
                       const ScopedMpirComplex &target,
                       ScopedMpirComplex &out,
                       ReturnMapErrorBound &error,
                       Platform::TaskWorkers &team)
{
    ScopedMpirComplex threaded(out.Bits());
    ReturnMapErrorBound radius;
    const auto serial =
        InterpolateRefOrbitEndpoint(disk, observations, target, out, error, {nullptr, nullptr});
    const auto parallel =
        InterpolateRefOrbitEndpoint(disk, observations, target, threaded, radius, {&team, nullptr});
    ASSERT_TRUE(serial.Accepted && parallel.Accepted);
    ASSERT_FALSE(serial.Cancelled || parallel.Cancelled);
    ASSERT_EQ(serial.Threads, 1u);
    const auto terms = static_cast<uint32_t>(observations.size() - 1);
    const auto expectedThreads = std::max(
        1u, std::min({terms, Platform::LogicalProcessorCount(), RefOrbitSparseReturns::MaxWorkers}));
    ASSERT_EQ(parallel.Threads, expectedThreads);
    CheckInterpolationWords(out, threaded, error, radius);
}

} // namespace

TEST(HierarchicalReturnMap_InterpolationEnclosure)
{
    // F_2(t)=(c+t)^2+c, c=i/4. Three exact dyadic observations
    // determine it. Exercise a complex quotient and the explicit
    // analytic remainder with just two nodes as well.
    constexpr uint32_t bits = 512;
    MPIRPrecision precision{bits};
    ScopedMpirComplex zero(bits), first(bits), second(bits), target(bits);
    ScopedMpirComplex base(bits), x(bits), y(bits), out(bits);
    mpf_set_d(first.Real(), 0.0625);
    mpf_set_d(second.Imag(), -0.0625);
    mpf_set_d(target.Real(), 0.03125);
    mpf_set_d(target.Imag(), 0.03125);
    mpf_set_d(base.Real(), -0.0625);
    mpf_set_d(base.Imag(), 0.25);
    mpf_set_d(x.Real(), -0.05859375);
    mpf_set_d(x.Imag(), 0.28125);
    mpf_set_d(y.Real(), -0.03515625);
    mpf_set_d(y.Imag(), 0.25);
    RefOrbitInterpolationDisk disk{-2, ReturnMapStepNoise(bits)};
    ASSERT_TRUE(disk.Advance(ReturnMapErrorBound::PowerOfTwo(-2)));
    std::array<RefOrbitReturnObservation, 3> data{
        {{&zero, &base, {}}, {&first, &x, {}}, {&second, &y, {}}}};
    ReturnMapErrorBound error;
    const auto enclosed = [&] {
        ScopedMpirComplex exact(bits), delta(bits);
        mpf_set_d(exact.Real(), -0.078125);
        mpf_set_d(exact.Imag(), 0.267578125);
        const auto rounding = ReturnMapArithmetic::Subtract(delta, exact, out);
        return ReturnMapErrorBound::Less(ReturnMapErrorBound::Add(ReturnMapMagnitude(delta), rounding),
                                         error);
    };
    Platform::TaskWorkers team;
    CheckInterpolationTeam(disk, data, target, out, error, team);
    ASSERT_TRUE(enclosed());
    ASSERT_TRUE(mpf_cmp_d(out.Real(), -0.078125) == 0 && mpf_cmp_d(out.Imag(), 0.267578125) == 0);
    CheckInterpolationTeam(disk, {data.data(), 2}, target, out, error, team);
    ASSERT_TRUE(enclosed());
    // The two-node linear prediction really does miss the quadratic term.
    ASSERT_TRUE(mpf_cmp_d(out.Real(), -0.078125) != 0 || mpf_cmp_d(out.Imag(), 0.267578125) != 0);
    const auto clean = error;
    data[1].Radius = ReturnMapErrorBound::PowerOfTwo(0);
    CheckInterpolationTeam(disk, {data.data(), 2}, target, out, error, team);
    ASSERT_TRUE(ReturnMapErrorBound::Less(clean, error));
    data[2].Node = data[1].Node;
    ASSERT_FALSE(InterpolateRefOrbitEndpoint(disk, data, target, out, error, {&team, nullptr}).Accepted);
    ASSERT_FALSE(InterpolateRefOrbitEndpoint(disk, {}, target, out, error, {&team, nullptr}).Accepted);
    mpf_set_d(target.Real(), 0.125);
    ASSERT_FALSE(
        InterpolateRefOrbitEndpoint(disk, {data.data(), 2}, target, out, error, {&team, nullptr})
            .Accepted);
}

TEST(HierarchicalReturnMap_InterpolationAnalyticRadius)
{
    // For c=1 the two-point interpolant through (0,2) and (2t,F_2(2t))
    // overshoots F_2(t) by exactly t^2. A full-width dyadic calculation
    // checks the tighter remainder against a nonzero interpolation error.
    constexpr uint32_t bits = 512;
    MPIRPrecision precision{bits};
    RefOrbitInterpolationDisk disk{-64, {}};
    ASSERT_EQ(disk.AnalyticRadiusBits(), 0);
    ASSERT_TRUE(disk.Advance(ReturnMapErrorBound::PowerOfTwo(0)));
    ASSERT_EQ(disk.AnalyticRadiusBits(), 61);
    ScopedMpirComplex zero(bits), node(bits), target(bits), first(bits), second(bits), predicted(bits);
    mpf_set_ui(first.Real(), 2);
    mpf_set_d(node.Real(), 0x1p-66);
    mpf_set_d(target.Real(), 0x1p-67);
    const auto evaluate = [](mpf_ptr out, mpf_srcptr input) {
        mpf_add_ui(out, input, 1);
        mpf_mul(out, out, out);
        mpf_add_ui(out, out, 1);
    };
    evaluate(second.Real(), node.Real());
    std::array<RefOrbitReturnObservation, 2> data{{{&zero, &first, {}}, {&node, &second, {}}}};
    ReturnMapErrorBound error;
    ASSERT_TRUE(
        InterpolateRefOrbitEndpoint(disk, data, target, predicted, error, {nullptr, nullptr}).Accepted);
    ScopedMpirComplex actual(bits);
    evaluate(actual.Real(), target.Real());
    mpf_sub(actual.Real(), predicted.Real(), actual.Real());
    ASSERT_EQ(mpf_cmp_d(actual.Real(), 0x1p-134), 0);
    ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapMagnitude(actual), error));
    // The ordinary disk would allow roughly 2^-67.
    ASSERT_TRUE(ReturnMapErrorBound::Less(error, ReturnMapErrorBound::PowerOfTwo(-124)));

    // One later row with no spare radius must veto the entire enlargement.
    ASSERT_TRUE(disk.Advance(ReturnMapErrorBound::PowerOfTwo(-64)));
    ASSERT_EQ(disk.AnalyticRadiusBits(), 0);
    RefOrbitInterpolationDisk zeroRow{-64, {}};
    ASSERT_TRUE(zeroRow.Advance({}));
    ASSERT_EQ(zeroRow.AnalyticRadiusBits(), 0);
}

TEST(HierarchicalReturnMap_InterpolationClusteredNodes)
{
    // Distinct near returns can have the same leading binary64 words.
    // Exercise all node counts, including the nine observations used by
    // View 32 fits. Evaluate F_4(t) independently by three squarings from
    // c+t. The dyadic inputs have at most 96 fractional bits, so the
    // degree-eight results fit exactly in the wider oracle.
    constexpr uint32_t oracleBits = 1'024;
    constexpr uint32_t evaluationBits = 512;
    constexpr unsigned gapBits = 96;
    constexpr size_t count = RefOrbitSparseReturns::MaxNodes + 1;
    MPIRPrecision precision{oracleBits};
    ScopedMpirComplex c(oracleBits), target(oracleBits), exact(oracleBits), delta(oracleBits);
    mpf_set_d(c.Imag(), 0.25);
    mpf_set_d(target.Real(), 0x1p-32);
    mpf_set_d(target.Imag(), -0x1p-31);
    const auto evaluate = [&](const ScopedMpirComplex &node, ScopedMpirComplex &value) {
        ScopedMpirComplex squares(oracleBits);
        mpf_set(value.Real(), node.Real());
        mpf_add(value.Imag(), node.Imag(), c.Imag());
        for (int j = 1; j < 4; ++j) {
            mpf_mul(squares.Real(), value.Real(), value.Real());
            mpf_mul(squares.Imag(), value.Imag(), value.Imag());
            mpf_mul(value.Imag(), value.Imag(), value.Real());
            mpf_mul_2exp(value.Imag(), value.Imag(), 1);
            mpf_add(value.Imag(), value.Imag(), c.Imag());
            mpf_sub(value.Real(), squares.Real(), squares.Imag());
        }
    };
    evaluate(target, exact);

    // With |c|=1/4 the unperturbed prefix stays inside radius 1/2.
    RefOrbitInterpolationDisk disk{-3, ReturnMapStepNoise(oracleBits)};
    for (int j = 1; j < 4; ++j)
        ASSERT_TRUE(disk.Advance(ReturnMapErrorBound::PowerOfTwo(-1)));
    std::array<std::optional<ScopedMpirComplex>, count> nodes, values;
    std::array<RefOrbitReturnObservation, count> observations{};
    ScopedMpirComplex out(evaluationBits);
    ReturnMapErrorBound error;
    Platform::TaskWorkers team;
    for (size_t i = 0; i < count; ++i) {
        auto &node = nodes[i].emplace(oracleBits);
        auto &value = values[i].emplace(oracleBits);
        if (i) {
            mpf_set_ui(delta.Real(), static_cast<unsigned long>(i));
            mpf_div_2exp(delta.Real(), delta.Real(), gapBits);
            mpf_add(node.Real(), target.Real(), delta.Real());
            mpf_set(node.Imag(), target.Imag());
            ASSERT_EQ(mpf_get_d(node.Real()), mpf_get_d(target.Real()));
            ASSERT_TRUE(mpf_cmp(node.Real(), target.Real()) > 0);
        }
        evaluate(node, value);
        observations[i] = {&node, &value, {}};
        CheckInterpolationTeam(disk, {observations.data(), i + 1}, target, out, error, team);
        const auto rounding = ReturnMapArithmetic::Subtract(delta, exact, out);
        ASSERT_TRUE(ReturnMapErrorBound::Less(
            ReturnMapErrorBound::Add(ReturnMapMagnitude(delta), rounding), error));
    }
    // All terms of F_4 are now represented. Require at least half the
    // working bits to rule out a vacuous enclosure from lost differences.
    constexpr int requiredBits = evaluationBits / 2;
    ASSERT_TRUE(ReturnMapErrorBound::Less(error, ReturnMapErrorBound::PowerOfTwo(-requiredBits)));

    // Changing grids cannot change how terms are ordered or leave an
    // old wider value alive in a reused lane. Check against the same
    // independently computed degree-eight endpoint.
    for (size_t i = 1; i < count; ++i)
        observations[i].ProductBits = evaluationBits - uint32_t(i % 3) * GMP_NUMB_BITS;
    CheckInterpolationTeam(disk, observations, target, out, error, team);
    const auto mixedRounding = ReturnMapArithmetic::Subtract(delta, exact, out);
    ASSERT_TRUE(ReturnMapErrorBound::Less(
        ReturnMapErrorBound::Add(ReturnMapMagnitude(delta), mixedRounding), error));
    ASSERT_TRUE(ReturnMapErrorBound::Less(error, ReturnMapErrorBound::PowerOfTwo(-requiredBits)));

    // An exact target hit must not create a zero denominator when the
    // product shared by the other numerators contains a zero factor.
    const auto &hit = *nodes[count / 2];
    CheckInterpolationTeam(disk, observations, hit, out, error, team);
    const auto hitRounding = ReturnMapArithmetic::Subtract(delta, *values[count / 2], out);
    ASSERT_TRUE(ReturnMapErrorBound::Less(
        ReturnMapErrorBound::Add(ReturnMapMagnitude(delta), hitRounding), error));

    // Reject oversized input before looking at the extra entry.
    std::array<RefOrbitReturnObservation, count + 1> excess{};
    std::copy(observations.begin(), observations.end(), excess.begin());
    ASSERT_FALSE(
        InterpolateRefOrbitEndpoint(disk, excess, target, out, error, {&team, nullptr}).Accepted);

    // Reject a collision away from the caller's first term. Even if the
    // preceding term was already accumulated, neither output may change.
    const auto reject = [&](Platform::TaskWorkers *workers, bool cancelled) {
        ScopedMpirComplex candidate(evaluationBits), expected(evaluationBits);
        mpf_set_si(candidate.Real(), -11);
        mpf_set_ui(candidate.Imag(), 7);
        expected.Set(candidate);
        const auto sentinel = ReturnMapErrorBound::PowerOfTwo(-37);
        auto radius = sentinel;
        const auto result = InterpolateRefOrbitEndpoint(
            disk, observations, target, candidate, radius, {workers, nullptr});
        ASSERT_FALSE(result.Accepted);
        ASSERT_EQ(result.Cancelled, cancelled);
        CheckInterpolationWords(candidate, expected, radius, sentinel);
    };
    observations[3].Node = observations[2].Node;
    reject(nullptr, false);
    reject(&team, false);
    observations[3].Node = &*nodes[3];
    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    reject(&team, true);
    monitor.ResetStopCalculating();
    CheckInterpolationTeam(disk, observations, target, out, error, team);
}

// Odd denominators fill the mantissas so the products and divisions
// exercise MPIR's wide arithmetic without generating a deep orbit.
static void
CheckWideInterpolation(uint32_t bits, std::initializer_list<uint32_t> sizes, unsigned timedRuns)
{
    const auto width = bits + GMP_NUMB_BITS;
    constexpr size_t count = RefOrbitSparseReturns::MaxNodes + 1;
    MPIRPrecision precision{width};
    // Install the production allocator as well as binding caller TLS. The
    // worker scratch must disappear before its arena is rebound for the
    // next evaluation, while the caller's sums and slots remain valid.
    MPIRBoundedAllocator allocator;
    allocator.InitScopedAllocators();
    MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
    Platform::TaskWorkers team;
    RefOrbitInterpolationDisk disk{-3, ReturnMapStepNoise(bits)};
    ASSERT_TRUE(disk.Advance(ReturnMapErrorBound::PowerOfTwo(-2)));
    std::array<std::optional<ScopedMpirComplex>, count> nodes, values;
    std::array<RefOrbitReturnObservation, count> observations{};
    ScopedMpirComplex target(width), out(width), scratch(width);
    const auto setNode = [](ScopedMpirComplex &node, uint32_t i) {
        mpf_set_ui(node.Real(), 1);
        mpf_set_ui(node.Imag(), 1);
        mpf_div_ui(node.Real(), node.Real(), 2 * i + 1);
        mpf_div_ui(node.Imag(), node.Imag(), 4 * i + 3);
        mpf_div_2exp(node.Real(), node.Real(), 100'000);
        mpf_div_2exp(node.Imag(), node.Imag(), 100'001);
    };
    setNode(target, count);
    // Evaluate the quadratic independently at the stored dyadic target.
    // Allow for both components' shifts, MPIR's extra limbs, the odd
    // divisors above and the product. The difference of squares is
    // factored here, unlike the construction of the observed labels.
    const auto oracleBits = 2 * (width + 100'001 + 4 * GMP_NUMB_BITS);
    ScopedMpirComplex exact(oracleBits), parts(oracleBits), delta(oracleBits);
    mpf_set_d(parts.Imag(), 0.25);
    mpf_add(delta.Imag(), target.Imag(), parts.Imag());
    mpf_add(parts.Real(), target.Real(), delta.Imag());
    mpf_sub(delta.Real(), target.Real(), delta.Imag());
    mpf_mul(exact.Real(), parts.Real(), delta.Real());
    mpf_mul(exact.Imag(), target.Real(), delta.Imag());
    mpf_mul_2exp(exact.Imag(), exact.Imag(), 1);
    mpf_add(exact.Imag(), exact.Imag(), parts.Imag());
    const auto needed = *std::max_element(sizes.begin(), sizes.end());
    ASSERT_TRUE(needed <= count);
    for (uint32_t i = 0; i < needed; ++i) {
        auto &node = nodes[i].emplace(width);
        auto &value = values[i].emplace(width);
        if (i)
            setNode(node, i);
        // Sample F_2(t) = (i/4 + t)^2 + i/4 at the stored dyadics.
        mpf_set_d(scratch.Real(), 0.25);
        mpf_add(value.Imag(), node.Imag(), scratch.Real());
        mpf_mul(value.Real(), node.Real(), node.Real());
        mpf_mul(scratch.Imag(), value.Imag(), value.Imag());
        mpf_sub(value.Real(), value.Real(), scratch.Imag());
        mpf_mul(value.Imag(), value.Imag(), node.Real());
        mpf_mul_2exp(value.Imag(), value.Imag(), 1);
        mpf_add(value.Imag(), value.Imag(), scratch.Real());
        observations[i] = {&node, &value, ReturnMapStepNoise(bits)};
    }
    ReturnMapErrorBound error;
    HpShark::NTT::InterpolationProducts products;
    for (const auto used : sizes) {
        const std::span<const RefOrbitReturnObservation> data{observations.data(), used};
        if (used != count && !timedRuns) {
            CheckInterpolationTeam(disk, data, target, out, error, team);
        }
        // Reuse the same analytic data and worker pool. Include the
        // transfers and synchronization in every measured endpoint.
        if (used == count || timedRuns) {
            ScopedMpirComplex comparison(width);
            ReturnMapErrorBound checked;
            const auto run = [&](RefOrbitInterpolationWorkers workers,
                                 unsigned pass,
                                 const char *label,
                                 ScopedMpirComplex &value,
                                 ReturnMapErrorBound &radius) {
                const auto baseline = products.DeviceProducts();
                const auto start = std::chrono::steady_clock::now();
                const auto result =
                    InterpolateRefOrbitEndpoint(disk, data, target, value, radius, workers);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                ASSERT_TRUE(result.Accepted && !result.Cancelled);
                if (timedRuns) {
                    Log::LogLine(__FILE__, __LINE__)
                        << "Interpolation workload bits=" << bits << " nodes=" << used - 1
                        << " threads=" << result.Threads << " pass=" << pass + 1
                        << " ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
                        << " backend=" << label << " device=" << products.DeviceProducts() - baseline;
                }
            };
            for (unsigned pass = 0; pass < std::max(1u, timedRuns); ++pass) {
                run({&team, nullptr}, pass, "cpu", out, error);
                if (timedRuns) {
                    run({&team, &products}, pass, "hybrid", comparison, checked);
                    CheckInterpolationWords(comparison, out, checked, error);
                    if (!pass) {
                        run({nullptr, &products}, pass, "one", comparison, checked);
                        CheckInterpolationWords(comparison, out, checked, error);
                    }
                }
            }
        }
        const auto rounding = ReturnMapArithmetic::Subtract(delta, exact, out);
        ASSERT_TRUE(ReturnMapErrorBound::Less(
            ReturnMapErrorBound::Add(ReturnMapMagnitude(delta), rounding), error));
        // These labels buy about 100,000 analytic bits per factor.
        // Demand most of that gain, allowing for accumulated data noise
        // and conditioning when the working grid becomes the limit.
        const auto required = std::min(bits - 2048u, used * 99'000u);
        ASSERT_TRUE(
            ReturnMapErrorBound::Less(error, ReturnMapErrorBound::PowerOfTwo(-int64_t(required))));
    }
}

TEST(HierarchicalReturnMap_InterpolationWide) { CheckWideInterpolation(811'520, {3u, 6u, 9u}, 0); }

// Over three million decimal digits. Exercise the largest GPU storage
// specialization on a short ordinary prefix against independent MPIR,
// then check a wide endpoint with more terms than the original limit.
// Deliberately opt-in because of the allocation and arithmetic costs.
static const bool multiMillionDigits =
    TestFramework::RegisterLongGpuCase("HierarchicalReturnMap_MultiMillionDigits", [] {
        constexpr uint32_t bits = 10'000'000;
        constexpr uint64_t points = 24;
        const auto stats = CompareReturns<HDRFloat<double>>(
            13, bits, points, nullptr, RefOrbitBackend::HierarchicalGpuNtt);
        ASSERT_EQ(stats.TransformSteps, points);
        ASSERT_EQ(stats.MaximumBits, bits);
        CheckWideInterpolation(bits, {18u}, 0);
        // Exercise the highest supported order with genuinely wide,
        // dense factors and exponents far outside machine float range.
        CheckWideInterpolation(2'200'000, {RefOrbitSparseReturns::MaxNodes + 1}, 0);
    });

// Optional timing of the same analytic oracle at several node counts.
// The first fit also verifies the independent serial order at small
// widths. Large runs reuse the same worker pool and retain each timing.
// No timing threshold enters test success or automatic selection.
static const bool interpolationTiming =
    TestFramework::RegisterLongGpuCase("HierarchicalReturnMap_InterpolationTiming", [] {
        CheckWideInterpolation(87'232, {4u, 8u, 18u, 34u}, 3);
        CheckWideInterpolation(196'608, {4u, 9u, 18u, 36u}, 3);
        CheckWideInterpolation(327'680, {4u, 9u, 18u, 36u}, 3);
        CheckWideInterpolation(524'288, {4u, 9u, 18u, 36u}, 3);
        CheckWideInterpolation(811'520, {4u, 9u, 18u, 36u}, 3);
        CheckWideInterpolation(1'080'896, {4u, 9u, 18u, 36u}, 3);
        CheckWideInterpolation(2'161'344, {4u, 9u, 18u, 33u, 46u}, 3);
    });

TEST(HierarchicalReturnMap_InterpolationNodeBudget)
{
    // Hold the entire history fixed and change only the required accuracy.
    // Give every tier room to amortize its work. The final check shortens
    // the block with the same radii to exercise the work screen.
    constexpr auto longBlock = 40 * RefOrbitSparseReturns::MinimumLength;
    static_assert(RefOrbitSparseReturns::MinimumLength == 16'384);
    constexpr size_t visits = RefOrbitSparseReturns::MaxNodes + 8;
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats prefixStats;
    for (size_t i = 0; i < longBlock; ++i)
        prefix.Append({1.0, 1.0, -1, -42}, ReturnMapErrorBound::PowerOfTwo(0), prefixStats);
    const auto check = [&](uint32_t bits, uint32_t low, uint32_t high, uint64_t length) {
        MPIRPrecision precision{bits};
        RefOrbitReturnMapStats stats;
        RefOrbitSparseReturns returns(bits, bits, RefOrbitSampleFormat::Hdr64, stats, nullptr);
        ScopedMpirComplex point(bits);
        for (size_t i = 1; i <= visits; ++i) {
            mpf_set_d(point.Real(), double(i) * 0x1p-135);
            mpf_set_d(point.Imag(), double(i) * 0x1p-136);
            returns.Record(i * length, point, {}, i == 1 ? std::optional<int64_t>{0} : std::nullopt);
        }
        bool cancelled = false;
        const auto jump = returns.Prepare(
            visits * length, length, prefix, ReturnMapErrorBound::PowerOfTwo(256), cancelled);
        Log::LogLine(__FILE__, __LINE__)
            << "Sparse fit bits=" << bits << " nodes=" << stats.MaxInterpolationNodes
            << " evaluations=" << stats.InterpolationEvaluations;
        ASSERT_FALSE(cancelled);
        ASSERT_EQ(jump, high ? length : 0u);
        ASSERT_TRUE(low <= stats.MaxInterpolationNodes && stats.MaxInterpolationNodes <= high);
        ASSERT_EQ(stats.InterpolationEvaluations, high ? 1u : 0u);
        ASSERT_EQ(stats.InterpolationSelectionMisses, high ? 0u : 1u);
        ASSERT_EQ(stats.InterpolationUpTo8, high == 8u ? 1u : 0u);
        ASSERT_EQ(stats.Interpolation9To16, high == 16u ? 1u : 0u);
        ASSERT_EQ(stats.Interpolation17To32, high == 32u ? 1u : 0u);
        ASSERT_EQ(stats.Interpolation33To64, high == 64u ? 1u : 0u);
        ASSERT_EQ(stats.Interpolation65To128, high > 64u ? 1u : 0u);
        ASSERT_EQ(stats.InterpolationWorkLimited, !high && length < longBlock ? 1u : 0u);
        ASSERT_EQ(stats.InterpolationOrderLimited, !high && length == longBlock ? 1u : 0u);
    };
    check(768, 1, 8, longBlock);
    // The analytic disk gains another ~100 bits per factor on this
    // prefix. Keep a small-width check for the reduced order as well
    // as independent widths that still require every larger tier.
    check(2'048, 1, 8, longBlock);
    check(3'328, 9, 16, longBlock);
    check(6'144, 17, 32, longBlock);
    check(12'288, 33, 64, longBlock);
    // At this width the best 64 distances lack gain. The 65th
    // correction needs 65*(65+3) products. Shortening the available
    // span by one step must prevent the same expensive trial.
    constexpr uint64_t firstWideBlock = 32 * 65 * (65 + 3);
    check(15'552, 65, 65, firstWideBlock);
    check(15'552, 0, 0, firstWideBlock - 1);
    check(24'576, 65, 128, longBlock);
    check(32'768, 0, 0, longBlock);
    check(6'144, 0, 0, RefOrbitSparseReturns::MinimumLength);
}

TEST(HierarchicalReturnMap_InterpolationConditioning)
{
    // The closest t_i is far inside the target. Its first weight would
    // be 2^750. At low order the remainder hides that large data charge,
    // so a greedy selection by total estimated error keeps this bad node.
    // The remaining observations outside the target suffice on their own.
    constexpr uint32_t bits = 2'048;
    constexpr uint64_t length = RefOrbitSparseReturns::MinimumLength;
    MPIRPrecision precision{bits};
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    for (size_t i = 0; i < length; ++i)
        prefix.Append({1.0, 1.0, -1, -42}, ReturnMapErrorBound::PowerOfTwo(0), stats);
    RefOrbitSparseReturns returns(bits, bits, RefOrbitSampleFormat::Hdr64, stats, nullptr);
    ScopedMpirComplex point(bits), ordinate(bits);
    // An exact affine function at the dyadic nodes isolates conditioning
    // from the shape of any particular orbit. Each observation uses a
    // separate input and endpoint a full block apart.
    mpf_set_d(ordinate.Real(), 0.25);
    mpf_set_d(ordinate.Imag(), 0.25);
    returns.Record(length, ordinate, {}, 0);
    constexpr size_t visits = 12;
    for (size_t i = 1; i <= visits; ++i) {
        const auto start = 2 * i * length;
        mpf_set_d(point.Real(), i == 1 ? 0x1p-510 : double(i) * 0x1p-120);
        returns.Record(start, point, {}, std::nullopt);
        mpf_mul(ordinate.Real(), point.Real(), point.Real());
        mpf_add(ordinate.Real(), ordinate.Real(), ordinate.Imag());
        returns.Record(start + length, ordinate, {}, std::nullopt);
    }
    constexpr auto last = 2 * (visits + 1) * length;
    mpf_set_d(point.Real(), 0x1p-135);
    returns.Record(last, point, {}, std::nullopt);
    bool cancelled = false;
    const auto jump =
        returns.Prepare(last, length, prefix, ReturnMapErrorBound::PowerOfTwo(256), cancelled);
    ASSERT_FALSE(cancelled);
    ASSERT_EQ(jump, length);
    ASSERT_EQ(stats.InterpolationEvaluations, 1u);
    mpf_mul(ordinate.Real(), point.Real(), point.Real());
    mpf_add(ordinate.Real(), ordinate.Real(), ordinate.Imag());
    const auto rounding = ReturnMapArithmetic::Subtract(point, returns.Endpoint(), ordinate);
    ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapErrorBound::Add(ReturnMapMagnitude(point), rounding),
                                          returns.EndpointError()));
}

TEST(HierarchicalReturnMap_InterpolationMiddleHistory)
{
    // Only the middle group returns far enough into the disk. The old
    // first/last window cannot fit this endpoint even with its full history.
    // The synthetic trajectory tests the selector, not orbit geometry.
    constexpr uint32_t bits = 4'096;
    constexpr auto length = RefOrbitSparseReturns::MinimumLength;
    constexpr auto group = RefOrbitSparseReturns::MaxNodes;
    constexpr auto visits = 3 * group;
    MPIRPrecision precision{bits};
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats prefixStats;
    for (size_t i = 0; i < length; ++i)
        prefix.Append({1.0, 1.0, -1, -42}, ReturnMapErrorBound::PowerOfTwo(0), prefixStats);

    const auto check = [&](bool retainDeep) {
        RefOrbitReturnMapStats stats;
        RefOrbitSparseReturns returns(bits, bits, RefOrbitSampleFormat::Hdr64, stats, nullptr);
        ScopedMpirComplex point(bits);
        for (size_t i = 1; i <= visits; ++i) {
            const bool middle = retainDeep && i > group && i <= 2 * group;
            const double scale = i == visits ? 0x1p-220 : middle ? 0x1p-180 : 0x1p-80;
            mpf_set_d(point.Real(), double(i) * scale);
            mpf_set_d(point.Imag(), double(i) * scale * 0.5);
            returns.Record(i * length, point, {}, i == 1 ? std::optional<int64_t>{0} : std::nullopt);
        }
        bool cancelled = false;
        const auto jump = returns.Prepare(
            visits * length, length, prefix, ReturnMapErrorBound::PowerOfTwo(256), cancelled);
        ASSERT_FALSE(cancelled);
        ASSERT_EQ(jump, retainDeep ? length : 0u);
        ASSERT_EQ(stats.InterpolationDeepSets, retainDeep ? 1u : 0u);
        ASSERT_EQ(stats.InterpolationEvaluations, retainDeep ? 1u : 0u);
        ASSERT_EQ(stats.InterpolationSelectionMisses, retainDeep ? 0u : 1u);
    };
    check(false);
    check(true);
}

TEST(HierarchicalReturnMap_InterpolationHierarchy)
{
    // Synthetic geometry isolates the reserve test. At the first row the
    // initial variation is just above half the spare spacing. This forces
    // a two-bit charge, independent of the number of sibling applications.
    constexpr uint32_t bits = 512;
    constexpr auto length = RefOrbitSparseReturns::MinimumLength;
    constexpr auto enclosing = 4 * length;
    MPIRPrecision precision{bits};
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats prefixStats;
    const auto one = ReturnMapErrorBound::PowerOfTwo(0);
    prefix.Append({1.0, 1.0, -1, -65}, one, prefixStats);
    for (size_t i = 1; i < enclosing; ++i)
        prefix.Append({1.0, 1.0, -1, -42}, one, prefixStats);
    const auto check = [&](bool ample, bool preference, uint64_t issued) {
        RefOrbitReturnMapStats stats;
        RefOrbitSparseReturns returns(bits, bits, RefOrbitSampleFormat::Hdr64, stats, nullptr);
        ScopedMpirComplex point(bits);
        const auto record = [&](unsigned i) {
            mpf_set_d(point.Real(), double(i) * 0x1p-135);
            mpf_set_d(point.Imag(), double(i) * 0x1p-136);
            returns.Record(i * length, point, {}, i == 1 ? std::optional<int64_t>{2} : std::nullopt);
        };
        const auto gain = ReturnMapErrorBound::PowerOfTwo(180);
        bool cancelled = false;
        record(1);
        record(2);
        record(3);
        ASSERT_EQ(returns.Prepare(3 * length, length, prefix, gain, cancelled), length);
        ASSERT_EQ(stats.PrefixMarginBits, 2u);
        ASSERT_EQ(stats.MaxInterpolationDepth, 1u);
        ASSERT_EQ(stats.InterpolationScanRows, length - 1);

        if (preference) {
            // Withhold the last endpoint as an observation. A subsequent
            // exact anchor starts a longer collection window. Its square
            // is distinct from the two remaining historical inputs.
            constexpr auto training = enclosing + 1;
            stats.Precision.InterpolationBits = 2 * GMP_NUMB_BITS;
            stats.InterpolationRows = issued;
            returns.Record(training, point, {}, 2);
            ASSERT_EQ(stats.LongestNestedCandidate, training);
            // At unit gain the irreducible noise floor alone fails the
            // unscaled preference. Future copies cannot pay for training
            // this frozen prefix. Exactly one full length can defer the
            // otherwise available child once. The next proposal must
            // still be able to use the ordinary reserve.
            stats.InterpolationRows += length;
            if (issued == length) {
                ASSERT_EQ(returns.Prepare(training, 2 * training, prefix, one, cancelled), 0u);
                ASSERT_EQ(stats.InterpolationDeferredSteps, length);
                ASSERT_EQ(stats.InterpolationDeferred, 1u);
            }
            ASSERT_EQ(returns.Prepare(training, 2 * training, prefix, one, cancelled), length);
            ASSERT_EQ(stats.InterpolationDeferred, issued == length ? 1u : 0u);
            ASSERT_FALSE(cancelled);
            ASSERT_EQ(stats.InterpolationSelectionMisses, 0u);
            ASSERT_EQ(stats.InterpolationNoMargin, 0u);
            ASSERT_EQ(stats.InterpolationUpTo8, 2u);
            return;
        }

        // Only the checked endpoint, including its inherited radius, is
        // available to start the enclosing length. No synthesized state
        // inside that block can contribute to an observation pair.
        returns.Record(enclosing, returns.Endpoint(), returns.EndpointError(), ample ? 2 : 0);
        ASSERT_EQ(stats.LongestNestedCandidate, enclosing);
        ASSERT_EQ(stats.LongestNestedPairs, 0u);
        record(5);
        ASSERT_EQ(returns.Prepare(5 * length, length, prefix, gain, cancelled), length);
        ASSERT_EQ(stats.PrefixMarginBits, 2u);
        ASSERT_EQ(stats.InterpolationScanRows, length - 1);
        returns.Record(6 * length, returns.Endpoint(), returns.EndpointError(), std::nullopt);
        record(8);
        record(12);
        // The history also contains the entrances before discovery.
        // (1,5), (2,6), (4,8) and (8,12) all span four short lengths.
        ASSERT_EQ(stats.LongestNestedPairs, 4u);

        // A two-bit larger disk fits the original margin but cannot
        // inherit it afresh. The old length remains legal at this cursor.
        ASSERT_EQ(returns.Prepare(12 * length, enclosing, prefix, gain, cancelled),
                  ample ? enclosing : length);
        ASSERT_FALSE(cancelled);
        ASSERT_EQ(stats.LongestNestedTrials, 1u);
        ASSERT_EQ(stats.InterpolationInteriorMisses, ample ? 0u : 1u);
        ASSERT_EQ(stats.InterpolationScanRows, length - 1 + (ample ? enclosing - 1 : 1));
        ASSERT_EQ(stats.MaxInterpolationDepth, ample ? 2u : 1u);
        ASSERT_EQ(stats.PrefixMarginBits, ample ? 4u : 2u);
    };
    check(true, false, 0);
    check(false, false, 0);
    check(true, true, length - 1);
    check(true, true, length);
}

TEST(HierarchicalReturnMap_InterpolationWorkerHandoff)
{
    // Exercise the actual MT3 lease. Synthetic sparse observations force
    // a two-term evaluation between ordinary CPU steps two and three.
    constexpr uint32_t bits = 640;
    constexpr auto length = RefOrbitSparseReturns::MinimumLength;
    MPIRPrecision precision{bits};
    Platform::TaskWorkers team;
    ScopedMpirComplex c(bits), point(bits);
    mpf_set_d(c.Real(), 0.125);
    mpf_set_d(c.Imag(), 0.125);
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats prefixStats;
    for (size_t j = 0; j < length; ++j)
        prefix.Append({1.0, 1.0, -1, -42}, ReturnMapErrorBound::PowerOfTwo(0), prefixStats);
    const auto test = [&](RefOrbitBackend backend,
                          ScopedMpirComplex &endpoint,
                          ReturnMapErrorBound &radius) {
        const RefOrbitDecision decision{backend, bits, backend, std::nullopt};
        RefOrbitReturnMapStats stats;
        RefOrbitHierarchicalTrajectory trajectory(
            c.Real(), c.Imag(), 4 * length, bits, bits, bits, decision, &team, stats);
        RefOrbitSparseReturns returns(bits, bits, RefOrbitSampleFormat::Hdr64, stats, &trajectory);
        // On the synthetic prefix |2Z| is approximately one. These three
        // distinct inputs need two nonzero nodes at the selected budget.
        for (int i = 1; i <= 3; ++i) {
            mpf_set_d(point.Real(), i * 0x1p-135);
            mpf_set_d(point.Imag(), i * 0x1p-136);
            returns.Record(i * length, point, {}, i == 1 ? std::optional<int64_t>{0} : std::nullopt);
        }
        RefOrbitPrecisionHints hints(bits);
        ScopedMpirComplex row(bits);
        const auto ordinary = [&](uint64_t index) {
            ReturnMapErrorBound x, y, error;
            ASSERT_TRUE(trajectory.Prepare(index, bits, nullptr, row));
            ASSERT_TRUE(trajectory.Read(index, row, x, y, error));
            trajectory.Accept(index, ReturnMapMagnitude(row), hints);
        };
        ordinary(1);
        ordinary(2);
        bool cancelled = false;
        ASSERT_EQ(
            returns.Prepare(3 * length, length, prefix, ReturnMapErrorBound::PowerOfTwo(0), cancelled),
            0u);
        ASSERT_EQ(stats.InterpolationEvaluations, 0u);
        ASSERT_EQ(
            returns.Prepare(3 * length, length, prefix, ReturnMapErrorBound::PowerOfTwo(100), cancelled),
            length);
        ASSERT_FALSE(cancelled);
        ASSERT_EQ(stats.InterpolationEvaluations, 1u);
        const auto threaded =
            backend == RefOrbitBackend::HierarchicalCpuMT3 && Platform::LogicalProcessorCount() > 1;
        ASSERT_EQ(stats.MaxInterpolationThreads, threaded ? 2u : 1u);
        ASSERT_EQ(stats.Parallel, threaded);
        endpoint.Set(returns.Endpoint());
        radius = returns.EndpointError();

        // The candidate is still private. Resuming the ordinary cursor
        // must reacquire the square jobs and advance the untouched Z2.
        ordinary(3);
        trajectory.Drain();
        ASSERT_EQ(mpf_cmp_d(row.Real(), 119.0 / 1024), 0);
        ASSERT_EQ(mpf_cmp_d(row.Imag(), 21.0 / 128), 0);
    };
    ScopedMpirComplex serial(bits + GMP_NUMB_BITS), threaded(bits + GMP_NUMB_BITS);
    ReturnMapErrorBound a, b;
    test(RefOrbitBackend::HierarchicalCpuST, serial, a);
    test(RefOrbitBackend::HierarchicalCpuMT3, threaded, b);
    CheckInterpolationWords(serial, threaded, a, b);
}

TEST(HierarchicalReturnMap_InterpolationPreflight)
{
    // Exercise the rejection paths without a GPU. Identical tiny inputs
    // cannot determine a divided difference, even when every word of the
    // synthetic prefix has ample margin. No trial may extend that prefix.
    constexpr auto length = RefOrbitSparseReturns::MinimumLength;
    constexpr uint32_t bits = 512;
    constexpr auto format = RefOrbitSampleFormat::Hdr64;
    MPIRPrecision precision{bits};
    ScopedMpirComplex point(bits);
    mpf_set_d(point.Real(), 0x1p-200);
    mpf_set_d(point.Imag(), -0x1p-201);
    const auto gain = ReturnMapErrorBound::PowerOfTwo(0);
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    for (size_t j = 0; j < length; ++j)
        prefix.Append({0.125, 0.125, 0, 0}, gain, stats);
    const auto populate = [&](RefOrbitSparseReturns &returns) {
        returns.Record(length, point, {}, 0);
        returns.Record(2 * length, point, {}, std::nullopt);
    };

    RefOrbitSparseReturns trial(bits, bits, format, stats, nullptr);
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
    RefOrbitSparseReturns tight(bits, bits, format, tightStats, nullptr);
    ScopedMpirComplex edge(bits);
    mpf_set_ui(edge.Real(), 1);
    mpf_set_ui(edge.Imag(), 1);
    const auto radius = ReturnMapErrorBound::FromProjection(HDRFloat<double>{-53, 63.0 / 64.0});
    RefOrbitSampleEnvelope gate;
    ASSERT_TRUE(gate.Accept(edge.Real(), format, radius, tightStats));
    tight.CheckMargin(1, edge, radius, {}, {1.0, 1.0, 0, 0});
    ASSERT_EQ(tightStats.PrefixMarginLimit, 1u);
    populate(tight);
    ASSERT_EQ(tightStats.SparseAnchors, 0u);

    // A missing reserve at p itself cannot invalidate the p-1
    // interiors. It only closes admission to lengths strictly above p.
    RefOrbitReturnMapStats boundaryStats;
    RefOrbitSparseReturns boundary(bits, bits, format, boundaryStats, nullptr);
    boundary.CheckMargin(length, edge, radius, {}, {1.0, 1.0, 0, 0});
    boundary.Record(length, point, {}, 0);
    ASSERT_EQ(boundaryStats.SparseAnchors, 1u);
    boundary.Record(2 * length, edge, {}, 0);
    ASSERT_EQ(boundaryStats.PrefixMarginLimit, length);
    ASSERT_EQ(boundaryStats.SparseAnchors, 2u); // A measured pair for the old length.
    boundary.Record(4 * length, edge, {}, 0);
    ASSERT_EQ(boundaryStats.SparseAnchors, 2u);

    // Stop while scanning the prefix, before an endpoint can be installed.
    RefOrbitReturnMapStats stoppedStats;
    RefOrbitSparseReturns stopped(bits, bits, format, stoppedStats, nullptr);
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

TEST(HierarchicalReturnMap_FrozenPrefix)
{
    // A run ends before its own anchor. A differing deep word may
    // immediately start another run, even at equal numerical value
    // with different stored HDR words.
    constexpr size_t anchor = MinimumReturnMapBlock;
    const auto far = ReturnMapErrorBound::PowerOfTwo(0);
    const auto nearOrigin = ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth - 1);
    const RefOrbitSampleWords word{0.75, -0.625, 0, 0};
    const RefOrbitSampleWords deep{0.75, -0.625, -100, -100};
    const RefOrbitSampleWords scaled{1.5, -1.25, -101, -101};
    RefOrbitProjectionPrefix prefix;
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
            const auto leading = RefOrbitPublication::ReadLeadingBits(value);
            SetComponent(component, leading.Window, leading.Exponent, mpf_sgn(value) < 0);
        };
        store(0, x);
        store(1, y);
    }

    void
    Set(const RefOrbitSampleWords &word)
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
          const RefOrbitSampleWords &word,
          ReturnMapErrorBound error,
          ReturnMapErrorBound &z)
    {
        return RefOrbitProjectionPrefix::Check(m_Window, 1, format, word, error, z);
    }

private:
    static constexpr uint32_t width = 4;
    std::array<uint32_t, 4 * (width + 1)> m_Storage{};
    HpShark::CaptureWindow m_Window{m_Storage.data(), width};
};

TEST(HierarchicalReturnMap_PrefixCaptureBoundaries)
{
    PrefixCapture capture;
    ReturnMapErrorBound z;
    for (const auto format : {RefOrbitSampleFormat::Hdr32,
                              RefOrbitSampleFormat::Hdr64,
                              RefOrbitSampleFormat::Native32,
                              RefOrbitSampleFormat::Native64}) {
        const bool single =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32;
        const bool hdr = format == RefOrbitSampleFormat::Hdr32 || format == RefOrbitSampleFormat::Hdr64;
        const int scale = hdr ? -100'000 : 0;
        const int digits = single ? 24 : 53;
        const RefOrbitSampleWords pair{0.75, -0.625, scale, scale};
        capture.Set(pair);
        ASSERT_TRUE(capture.Check(format, pair, {}, z));
        ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapErrorBound::PowerOfTwo(scale - 1), z));
        ASSERT_TRUE(ReturnMapErrorBound::Less(z, ReturnMapErrorBound::PowerOfTwo(scale)));
        const auto tooWide = ReturnMapErrorBound::PowerOfTwo(scale - digits - 3);
        ASSERT_FALSE(capture.Check(format, pair, tooWide, z));
        ASSERT_TRUE(capture.Check(format, pair, ReturnMapErrorBound::PowerOfTwo(scale - digits - 4), z));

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
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    PrefixCapture capture;
    SpacingOracle oracle;
    const auto bits = static_cast<uint32_t>(cx.precisionInBits());
    RefOrbitPrecisionHints hints{bits};
    uint32_t proposal{}, guarded{};
    HighPrecision x{cx}, y{cy}, sum, diff, next;
    for (uint64_t i = 1; i <= count; ++i) {
        const auto word = RefOrbitSampleWords::Capture(ProjectRefOrbitSample<T>(x.backend()).Published,
                                                       ProjectRefOrbitSample<T>(y.backend()).Published);
        auto z = ReturnMapMagnitude(x.backend(), y.backend());
        const auto exactZ = z;
        capture.Set(x.backend(), y.backend());
        if (prefix.Active() && capture.Check(format, prefix.Expected(), {}, z)) {
            ++stats.PrefixFast;
            ASSERT_TRUE(prefix.Expected() == word);
            ASSERT_TRUE(oracle.Within(x.backend(), word.X, word.Ex, single ? 24 : 53));
            ASSERT_TRUE(oracle.Within(y.backend(), word.Y, word.Ey, single ? 24 : 53));
            ASSERT_FALSE(ReturnMapErrorBound::Less(z, exactZ));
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
        if (i == anchor + RefOrbitCaptureBatchSize) {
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
    ASSERT_EQ(prefix.Bytes(), count * sizeof(RefOrbitSampleWords));
}

// A local Imagina reference is optional. Its rounded samples exercise
// long-distance addressing, mismatches and the capture reader, not the
// accuracy of the original high-precision generator. The independent MPIR
// checks above cover arithmetic, including the actual unrounded input.
void
CheckView32Trace(const std::filesystem::path &path)
{
    RenderTests::ScopedDirectory directory{"HierarchicalReturnMap_View32Trace"};
    MPIRPrecision precision{256};
    Fractal camera{32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetOrbitStorage(RefOrbitStorageOptions{});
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
        RefOrbitProjectionPrefix prefix;
        RefOrbitReturnMapStats stats;
        uint64_t originalMatches{};
        for (size_t i = 1; i <= period; ++i) {
            // Imagina's corrected sum can have an unreduced mantissa.
            // Feed that value to the capture as stored. For the independent
            // publication oracle use the [1,2) layout of HDR64 produced
            // by ProjectRefOrbitSample, preserving every significand bit.
            const auto raw = RefOrbitSampleWords::Capture(data[i].x, data[i].y);
            capture.Set(raw);
            auto x = data[i].x;
            auto y = data[i].y;
            HdrReduce(x);
            HdrReduce(y);
            const auto sample = RefOrbitSampleWords::Capture(x, y);
            ReturnMapErrorBound z;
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
                    return ReturnMapErrorBound::PowerOfTwo(int64_t(scale) + exponent);
                };
                z = ReturnMapErrorBound::Norm(component(sample.X, sample.Ex),
                                              component(sample.Y, sample.Ey));
            }
            const auto source = prefix.Append(sample, z, stats);
            if (source) {
                ASSERT_TRUE(*source < i - 1);
                ASSERT_TRUE(prefix.Get(*source) == sample);
                const auto &old = data[*source + 1];
                originalMatches += raw == RefOrbitSampleWords::Capture(old.x, old.y);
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

TEST(HierarchicalReturnMap_View32Prefix)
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

TEST(HierarchicalReturnMap_View32ShorterFit)
{
    // This subproblem still has enough precision to follow the 17,726
    // near return to its first new endpoint, but fits entirely on the CPU.
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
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

// Use the actual finite ST update order as the independent oracle for
// delayed-error and nested-map comparisons.
void
AdvanceRefOrbitOracle(ScopedMpirComplex &z,
                      ScopedMpirComplex &scratch,
                      const HighPrecision &cx,
                      const HighPrecision &cy)
{
    mpf_mul_2exp(scratch.Real(), z.Real(), 1);
    mpf_mul(scratch.Imag(), scratch.Real(), z.Imag());
    mpf_add(scratch.Imag(), scratch.Imag(), cy.backend());
    mpf_add(scratch.Real(), z.Real(), z.Imag());
    mpf_sub(z.Imag(), z.Real(), z.Imag());
    mpf_mul(z.Real(), scratch.Real(), z.Imag());
    mpf_add(z.Real(), z.Real(), cx.backend());
    mpf_swap(z.Imag(), scratch.Imag());
}

RefOrbitSampleWords
RefOrbitOracleWord(const ScopedMpirComplex &z)
{
    return RefOrbitSampleWords::Capture(ProjectRefOrbitSample<HDRFloat<double>>(z.Real()).Published,
                                        ProjectRefOrbitSample<HDRFloat<double>>(z.Imag()).Published);
}

// Isolate sparse interpolation at a tractable width. The usual renderer
// can train polynomials here and stop at the first passage. The test
// supplies the actual ST trajectory instead, including later passages.
// During a jump the selector sees only its own copies and checked
// endpoint. The independent ST calculation is strictly an oracle there.
TEST(HierarchicalReturnMap_NestedOrbitOracle)
{
    constexpr uint64_t period = 452'276;
    constexpr uint64_t passage = 2 * period;
    constexpr uint64_t limit = 3 * passage;
    // At this width the two-passage extrapolation has fewer than
    // 64 bits left for accumulation. The term count matters.
    constexpr uint32_t base = 4'864;
    const auto guards = RefOrbitBackendPolicy::AutomaticGuardBits(limit);
    const auto plan = RefOrbitBackendPolicy::PlanHierarchical(RefOrbitBackend::HierarchicalCpuST,
                                                              base,
                                                              {RefOrbitGuardMode::Custom, guards},
                                                              base,
                                                              limit,
                                                              false,
                                                              1);
    ASSERT_FALSE(plan.Precision.Error);
    ASSERT_EQ(plan.Precision.ExtraBits, guards);
    MPIRPrecision precision{base};
    const auto [cx, cy] = ReturnCenter(35, base, limit);
    const auto bits = base + guards;
    ScopedMpirComplex direct(bits), scratch(bits);
    RefOrbitProjectionPrefix prefix;
    RefOrbitReturnMapStats stats;
    stats.Precision = plan.Precision;
    RefOrbitPrecisionHints hints(bits);
    RefOrbitSparseReturns returns(bits, bits, RefOrbitSampleFormat::Hdr32, stats, nullptr);
    const auto project = [](const ScopedMpirComplex &state) {
        return RefOrbitSampleWords::Capture(
            ProjectRefOrbitSample<HDRFloat<float>>(state.Real()).Published,
            ProjectRefOrbitSample<HDRFloat<float>>(state.Imag()).Published);
    };
    SpacingOracle oracle;
    const auto entrance = ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth);
    uint64_t offset{}, length{}, skipped{}, firstParent{};
    bool cancelled = false;
    for (uint64_t i = 1; i <= limit; ++i) {
        AdvanceRefOrbitOracle(direct, scratch, cx, cy);
        const bool interior = length && ++offset < length;
        const auto &point = length ? returns.Endpoint() : direct;
        const auto error = length ? returns.EndpointError() : ReturnMapErrorBound{};
        const auto word = interior ? prefix.Get(offset - 1) : project(point);
        const auto z = interior ? ReturnMapErrorBound{}
                                : ReturnMapErrorBound::Add(ReturnMapMagnitude(point), error);
        if (length) {
            ++skipped;
            constexpr int digits = std::numeric_limits<float>::digits;
            ASSERT_TRUE(oracle.Within(direct.Real(), word.X, word.Ex, digits));
            ASSERT_TRUE(oracle.Within(direct.Imag(), word.Y, word.Ey, digits));
            if (interior) {
                returns.AppendInterior(prefix, hints, offset - 1);
                ++stats.InterpolationRows;
                ASSERT_TRUE(prefix.Get(i - 1) == word);
                continue;
            }
            prefix.AppendJump(word, z, stats);

            // Check the wide continuation too. An apparently perfect
            // rounded point alone cannot validate the next observation.
            const auto rounding = ReturnMapArithmetic::Subtract(scratch, direct, point);
            const auto distance = ReturnMapErrorBound::Add(ReturnMapMagnitude(scratch), rounding);
            ASSERT_TRUE(ReturnMapErrorBound::Less(distance, error));
            if (length == passage && stats.LastInterpolationDepth > 1) {
                firstParent = i;
                break;
            }
            offset = length = 0;
        } else {
            prefix.Append(word, z, stats);
        }
        returns.CheckMargin(i, point, error, error, word);
        const bool near = ReturnMapErrorBound::Less(z, entrance);
        if (near) {
            // Withhold the first full period as a *length* only. Its
            // node is still retained. The double passage must then use
            // the shorter jumps in its second half as part of its prefix.
            const auto record = i == period ? std::nullopt : hints.RecordScale(z);
            returns.Record(i, point, error, record);
            if (record)
                hints.RetainPrefix(i, z);
        }
        hints.Observe(z);
        if (near)
            length = returns.Prepare(i, limit - i, prefix, hints.Gain(), cancelled);
        ASSERT_FALSE(cancelled);
    }
    Log::LogLine(__FILE__, __LINE__)
        << "Nested orbit oracle through=" << prefix.Size() << " skipped=" << skipped
        << " parent=" << firstParent << " length=" << stats.LongestNestedCandidate
        << " pairs=" << stats.LongestNestedPairs << " trials=" << stats.LongestNestedTrials;
    ASSERT_TRUE(firstParent && firstParent <= limit);
    ASSERT_TRUE(skipped > passage);
    ASSERT_TRUE(stats.LongestNestedPairs && stats.LongestNestedTrials);
    ASSERT_EQ(stats.MaxInterpolationDepth, 2u);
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
    const auto noise = ReturnMapStepNoise(bits);
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(32, bits, last);
    ScopedMpirComplex direct(bits), base(bits), seed(bits), fitted(bits), delta(bits), scratch(bits);
    ReturnMapScratchRows<RefOrbitSampleWords> prefix;
    RefOrbitSampleEnvelope gate;
    RefOrbitReturnMapStats stats;
    const auto word = RefOrbitOracleWord;
    const auto advance = [&](ScopedMpirComplex &z) { AdvanceRefOrbitOracle(z, scratch, cx, cy); };

    struct Trial {
        RefOrbitReturnPolynomial Map;
        ScopedMpirComplex State;
        ReturnMapErrorBound Radius;
        uint64_t FirstMismatch{};
        uint64_t FirstRejected{};
        double EndpointLogError{};
    };
    const auto trial = [&](size_t terms) {
        RefOrbitFitPlan plan;
        plan.Length = length;
        plan.Terms = terms;
        plan.FullWidth = true;
        // The squared displacement suppresses each successive power by
        // about 2,248 bits. Keep more than three terms' worth of precision
        // so the discarded powers dominate coefficient rounding.
        plan.Bits.fill(RoundToMpirLimbBits(9'500));
        // log2 |Z_start| is about -3530.25. Check membership in Step().
        plan.Domain = ReturnMapErrorBound::PowerOfTwo(-3'530);
        return Trial{RefOrbitReturnPolynomial{plan, noise}, ScopedMpirComplex{bits}, {}};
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
                mpf_set(z.Real(), fitted.Real());
                mpf_set(z.Imag(), fitted.Imag());
            } else {
                const auto factor = ReturnMapErrorBound::Add(
                    ReturnMapErrorBound::Twice(ReturnMapMagnitude(z)), probe.Radius);
                probe.Radius =
                    ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(factor, probe.Radius), noise);
                advance(z);
            }
            if (!probe.FirstMismatch && !(word(z) == expected))
                probe.FirstMismatch = i;
            if (!probe.FirstRejected && (!gate.Accept(z.Real(), format, probe.Radius, stats) ||
                                         !gate.Accept(z.Imag(), format, probe.Radius, stats)))
                probe.FirstRejected = i;
            if (i != endpoint && i != last)
                continue;
            mpf_sub(delta.Real(), z.Real(), direct.Real());
            mpf_sub(delta.Imag(), z.Imag(), direct.Imag());
            ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapMagnitude(delta), probe.Radius));
            const double relative = ReturnMapMagnitude(delta).Log2() - ReturnMapMagnitude(direct).Log2();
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
                << relative << " log2_absolute_at_" << last << "=" << ReturnMapMagnitude(delta).Log2()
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

TEST(HierarchicalReturnMap_View32SharedTraining)
{
    // An intermediate-width experiment, independent of the preset's sparse
    // interpolator. The two reusable lengths fall in one binary length bin.
    // Train H[1..shorter) once. The second piece takes the displacement at
    // H[shorter], so both maps can share those coefficients.
    constexpr uint32_t bits = 16'832;
    constexpr size_t start = 26'587, longer = 1'901, shorter = 1'058, last = 35'452;
    constexpr size_t boundary = start + 3 * longer;
    constexpr auto format = RefOrbitSampleFormat::Hdr64;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(32, bits, last);
    const auto noise = ReturnMapStepNoise(bits);
    RefOrbitSampleEnvelope gate;
    RefOrbitReturnMapStats stats;
    ReturnMapScratchRows<RefOrbitSampleWords> words;
    ReturnMapHistory history;
    ScopedMpirComplex direct(bits), scratch(bits), state(bits), h(bits);
    ReturnMapErrorBound innerDomain, outerDomain;
    for (size_t i = 1; i <= last; ++i) {
        AdvanceRefOrbitOracle(direct, scratch, cx, cy);
        words.Append(RefOrbitOracleWord(direct));
        if (i <= longer)
            history.Append(direct, {}, ReturnMapMagnitude(direct));
        if (i == start)
            state.Set(direct);
        if (i < start || i > boundary || (i - start) % longer)
            continue;
        // The oracle provides trial domain sizes only. Each application
        // must prove it lies inside them including the inherited radius.
        const auto upper =
            ReturnMapErrorBound::PowerOfTwo(ReturnMapMagnitude(direct).BinaryExponent() + 1);
        if (i < boundary && ReturnMapErrorBound::Less(innerDomain, upper))
            innerDomain = upper;
        if (ReturnMapErrorBound::Less(outerDomain, upper))
            outerDomain = upper;
    }

    const auto check = [&](const ScopedMpirComplex &point, ReturnMapErrorBound radius, size_t i) {
        ASSERT_TRUE(gate.Accept(point.Real(), format, radius, stats));
        ASSERT_TRUE(gate.Accept(point.Imag(), format, radius, stats));
        ASSERT_TRUE(RefOrbitOracleWord(point) == words.Get(i - 1));
    };
    const auto transport = [&](ReturnMapErrorBound norm, ReturnMapErrorBound r) {
        const auto factor = ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(norm), r);
        return ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(factor, r), noise);
    };
    RefOrbitFitPlan plan;
    plan.Length = shorter;
    plan.Terms = 4;
    plan.FullWidth = true;
    // Suppression by successive powers of the return permits narrower
    // high-degree products. The continuation state stays on its own grid.
    plan.Bits = {5'952, 4'480, 3'008, 1'536};
    plan.Domain = outerDomain;
    RefOrbitReturnPolynomial prefix{plan, noise};
    size_t trained = 0;
    auto join = ReturnMapErrorBound::Add(ReturnMapErrorBound::Square(innerDomain), noise);
    for (size_t j = 1; j < shorter; ++j) {
        history.Load(j - 1, h);
        check(h, prefix.Variation(), j);
        join = transport(ReturnMapMagnitude(h), join);
        ASSERT_TRUE(prefix.Advance(h, {}, nullptr));
        ++trained;
    }
    plan.Length = longer;
    plan.Shift = shorter;
    plan.ShiftDomain = ReturnMapErrorBound::Twice(join);
    RefOrbitReturnPolynomial suffix{plan, noise};
    for (size_t j = shorter; j < longer; ++j) {
        history.Load(j - 1, h);
        check(h, suffix.Variation(), j);
        ASSERT_TRUE(suffix.Advance(h, {}, nullptr));
        ++trained;
    }

    ScopedMpirComplex zero(bits), delta(bits), next(bits);
    ReturnMapErrorBound radius;
    size_t i = start;
    for (const auto length : {longer, longer, longer, shorter}) {
        for (size_t j = 1; j < length; ++j)
            ASSERT_TRUE(words.Get(i + j - 1) == words.Get(j - 1));
        history.Load(length - 1, h);
        if (length == shorter) {
            ASSERT_TRUE(prefix.Step(h, {}, state, radius, next, radius));
        } else {
            ReturnMapErrorBound joinError;
            ASSERT_TRUE(prefix.Step(zero, {}, state, radius, delta, joinError));
            ASSERT_TRUE(suffix.Step(h, {}, delta, joinError, next, radius));
        }
        state.Swap(next);
        i += length;
        check(state, radius, i);
    }
    ASSERT_EQ(trained, longer - 1);
    ASSERT_EQ(i - start, 6'761u);
    // A projected endpoint match alone says nothing about the deep
    // cancellation at 35,452. Carry the radius through that return.
    for (++i; i <= last; ++i) {
        radius = transport(ReturnMapMagnitude(state), radius);
        AdvanceRefOrbitOracle(state, scratch, cx, cy);
        check(state, radius, i);
    }
}

TEST(HierarchicalReturnMap_View32DelayedFailure)
{
    CheckView32DelayedFailure(22'016);
    CheckView32DelayedFailure(32'768);
}

namespace {

template <class T, class SubType>
RefOrbitReturnMapStats
CompareRestart(Fractal &camera,
               RefOrbitBackend hierarchical,
               const HighPrecision &cx,
               const HighPrecision &cy,
               uint32_t bits,
               uint32_t limit,
               uint64_t failure,
               RefOrbitBackend expected,
               RefOrbitStorageMode storage)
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
        ASSERT_TRUE(key.ReturnMap.has_value() == (backend == hierarchical));
        RefOrbitStorageReader reader{*result};
        std::vector<RefOrbitSampleWords> words;
        for (size_t i = 0; i < result->GetCountOrbitEntries(); ++i) {
            T x, y;
            result->GetComplex(reader, i, x, y);
            words.push_back(RefOrbitSampleWords::Capture(x, y));
        }
        return std::pair{result->GetPeriodMaybeZero(), words};
    };
    const auto ordinary = build(expected);
    ASSERT_TRUE(ordinary.second.size() > failure);
    ASSERT_TRUE(calculator.FailOnHierarchicalRestart());
    ASSERT_THROWS(build(hierarchical), HierarchicalRestartRequired);
    calculator.SetFailOnHierarchicalRestart(false);
    ASSERT_TRUE(ordinary == build(hierarchical));
    const auto *replacement = calculator.GetLast<uint32_t, T, extras>();
    const auto &stats = *replacement->GetReferencePrecisionKey().ReturnMap;
    ASSERT_EQ(stats.FailureIndex, failure);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, failure - 1);
    return stats;
}

void
CheckHierarchicalRestart()
{
    // Deliberately exceed the capture protocol's signed exponent
    // range without overflowing the ordinary HDR representation. A
    // checked failure is transactional. Opting out regenerates every row.
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    MPIRPrecision working{512};
    HighPrecision x{-0.5}, y{1};
    mpf_div_2exp(y.backend(), y.backend(), -HpShark::CaptureWindow::MinimumExponent + GMP_NUMB_BITS);
    const auto stats = CompareRestart<HDRFloat<double>, double>(camera,
                                                                RefOrbitBackend::HierarchicalGpuDirect,
                                                                x,
                                                                y,
                                                                512,
                                                                13,
                                                                1,
                                                                RefOrbitBackend::GpuDirect,
                                                                RefOrbitStorageMode::LosslessFma);
    ASSERT_EQ(stats.GpuSamples, 0u);
    ASSERT_TRUE(std::string_view(stats.Reason) == "capture unavailable or unsupported seed");
}

void
CheckReturnMapPixels(RefOrbitBackend experiment)
{
    // At the preset's full zoom a short render is uniform. At this wider
    // scale the periodicity probe stops the reference and the pixels
    // have distinct escape counts.
    RenderTests::ScopedDirectory scratch{"HierarchicalReturnMap_Pixels"};
    constexpr size_t width = 48;
    constexpr size_t height = 32;
    constexpr uint64_t limit = 3'200'000;
    constexpr mp_bitcnt_t bits = 1'024;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(15, bits, limit);
    const PointZoomBBConverter view{
        cx, cy, HighPrecision{"1e100"}, PointZoomBBConverter::TestMode::Enabled};
    const auto render = [&](RenderAlgorithmEnum algorithm,
                            RefOrbitStorageMode storage,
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
            ASSERT_EQ(details.ReturnMap->FailureIndex, 0u);
            ASSERT_TRUE(details.ReturnMap->Repeated > 0);
            ASSERT_EQ(details.ReturnMap->Replayed, 0u);
        }
        std::vector<uint64_t> pixels;
        pixels.reserve(width * height);
        for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < width; ++x)
                pixels.push_back(camera.GetCurIters().GetItersArrayValSlow(x, y));
        return pixels;
    };
    const auto check = [&](RenderAlgorithmEnum algorithm, RefOrbitStorageMode storage) {
        const auto expected = render(algorithm, storage, RefOrbitBackend::STPeriodicity);
        ASSERT_TRUE(std::ranges::any_of(expected, [&](uint64_t v) { return v != expected.front(); }));
        // Pixel parity for this fixture is stronger than the bounded mode
        // guarantees in general. Its one-ULP contract ends before storage.
        ASSERT_TRUE(expected == render(algorithm, storage, experiment));
    };
    check(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2, RefOrbitStorageMode::Uncompressed);
    check(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3, RefOrbitStorageMode::LosslessFmaBitmap);
}

// View 28 uses a 320-bit ST reference, even though its pixel renderer uses
// paired floats. Exercise the original HDR double source and the actual
// converted render separately so LA, conversion and PNG time cannot hide a
// regression in the publication of a long run of accepted blocks.
constexpr uint32_t View28Side = 1080;
constexpr uint32_t View28Block = 16'045;
constexpr uint32_t View28Applications = 55;
constexpr uint32_t View28Period = (View28Applications + 1) * View28Block;

void
ConfigureView28(Fractal &camera)
{
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(28, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.ResetDimensions(View28Side, View28Side, 1);
    ASSERT_EQ(camera.GetNumIterations<uint32_t>(), 1'658'880'000u);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
}

void
CheckView28Blocks(const RefOrbitReturnMapStats &stats)
{
    CheckReturnMapBreakdown(stats);
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_EQ(stats.HistoryCpuUpdates, View28Block - 1 - (View28Block - 1) / RefOrbitCaptureBatchSize);
    ASSERT_EQ(stats.Direct, View28Block);
    ASSERT_EQ(stats.CpuSteps, View28Block);
    ASSERT_EQ(stats.PolynomialLevels.size(), 1u);
    const auto &level = stats.PolynomialLevels.front();
    ASSERT_EQ(level.Start, View28Block);
    ASSERT_EQ(level.Length, View28Block);
    ASSERT_EQ(level.Applications, View28Applications);
    ASSERT_EQ(level.Skipped, View28Period - View28Block);
    ASSERT_EQ(stats.Repeated, View28Applications * (View28Block - 1));
    ASSERT_EQ(stats.Endpoints, View28Applications);
    ASSERT_EQ(stats.MinimumBits, 320u);
    ASSERT_EQ(stats.MaximumBits, 320u);
    // A complete run needs just its first passage and endpoints. Even a
    // duplicate tape of packed HDR source pairs would exceed this budget.
    ASSERT_TRUE(stats.ScratchBytes < View28Period * sizeof(RefOrbitSampleWords));
}

// Keep the full little-endian word streams only when explicitly generating
// baselines. This also permits a byte comparison between two Release builds.
void
CheckView28Words(const std::string &name, std::span<const uint8_t> bytes)
{
    RenderTests::CheckChecksum(name, bytes);
    if (TestFramework::CurrentOptions().GenerateGoldens) {
        std::ofstream output(name + ".bin", std::ios::binary);
        output.write(reinterpret_cast<const char *>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        output.close();
        ASSERT_TRUE(output.good());
    }
}

void
CheckHierarchicalView28Orbit()
{
    RenderTests::ScopedDirectory scratch{"HierarchicalReturnMap_View28Orbit"};
    MPIRPrecision precision{320};
    Fractal camera{View28Side, View28Side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    ConfigureView28(camera);
    const auto &view = camera.GetPtz();
    const auto build = [&](RefOrbitBackend backend, int round) {
        const bool hierarchical = backend == RefOrbitBackend::HierarchicalReturnMap;
        // Each build owns a fresh cache. Use the renderer's normal precision
        // policy and disk-backed storage, leaving the stopping probe enabled.
        RefOrbitCalc calculator{camera, UINT64_MAX};
        calculator.SetOptions(AddPointOptions::EnableWithoutSave);
        calculator.SetPerturbationAlg(backend);
        const auto start = std::chrono::steady_clock::now();
        const auto *result =
            calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                             HDRFloat<double>,
                                                             double,
                                                             PerturbExtras::Disable,
                                                             RefOrbitCalc::Extras::None>(view);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        ASSERT_TRUE(result != nullptr);
        const auto &key = result->GetReferencePrecisionKey();
        ASSERT_EQ(key.WorkingBits, 320u);
        ASSERT_EQ(result->GetPeriodMaybeZero(), View28Period + 1);
        ASSERT_EQ(result->GetCountOrbitEntries(), View28Period + 1);
        ASSERT_TRUE(key.Generator == (hierarchical ? backend : RefOrbitBackend::STPeriodicity));
        ASSERT_EQ(key.ReturnMap.has_value(), hierarchical);
        if (hierarchical)
            CheckView28Blocks(*key.ReturnMap);
        Log::LogLine(__FILE__, __LINE__)
            << "View28 round=" << round << " producer=" << (hierarchical ? "Hierarchical" : "Auto")
            << " build_ms=" << result->GetBenchmarkOrbit()
            << " wall_ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
            << " fit_ms=" << (hierarchical ? key.ReturnMap->FitNanoseconds / 1.e6 : 0.)
            << " scratch=" << (hierarchical ? key.ReturnMap->ScratchBytes : 0);
        if (round)
            return;

        // Avoid hashing alignment padding in HDRFloat. Include the exact
        // exponent of each component and the synthetic origin.
        static_assert(sizeof(RefOrbitSampleWords) == 2 * sizeof(double) + 2 * sizeof(int32_t));
        GrowableVector<uint8_t> canonical{AddPointOptions::EnableWithoutSave, L""};
        canonical.MutableResize((View28Period + 1) * sizeof(RefOrbitSampleWords));
        const auto *rows = result->GetOrbitData();
        for (size_t i = 0; i <= View28Period; ++i) {
            const auto pair = RefOrbitSampleWords::Capture(rows[i].x, rows[i].y);
            std::memcpy(canonical.GetData() + i * sizeof(pair), &pair, sizeof(pair));
        }
        CheckView28Words(hierarchical ? "View28_Hierarchical_HDR64" : "View28_Auto_HDR64",
                         {canonical.GetData(), canonical.GetSize()});
    };
    // Round zero validates both outputs and warms the CUDA context. Timing
    // is opt-in and never a pass/fail condition on a shared test machine.
    const int pairs = Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW28_BENCH") == "1" ? 8 : 0;
    for (int round = 0; round <= pairs; ++round) {
        const auto ordinary = RefOrbitBackend::Auto;
        const auto hierarchical = RefOrbitBackend::HierarchicalReturnMap;
        build(round % 2 ? hierarchical : ordinary, round);
        build(round % 2 ? ordinary : hierarchical, round);
    }
}

void
CheckHierarchicalView28Pixels()
{
    RenderTests::ScopedDirectory scratch{"HierarchicalReturnMap_View28Pixels"};
    MPIRPrecision precision{320};
    for (const auto backend : {RefOrbitBackend::Auto, RefOrbitBackend::HierarchicalReturnMap}) {
        const bool hierarchical = backend == RefOrbitBackend::HierarchicalReturnMap;
        Fractal camera{View28Side, View28Side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
        ConfigureView28(camera);
        camera.SetPerturbationAlg(backend);
        camera.CalcFractal(true);
        const auto *file = hierarchical ? L"hierarchical.png" : L"ordinary.png";
        ASSERT_EQ(camera.SaveCurrentFractal(file, true, SaveOverwritePolicy::SkipExisting), 0);
        camera.CleanupThreads(true);
        camera.GetRenderPool()->Drain();
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_EQ(details.InternalPeriodMaybeZero, View28Period + 1);
        ASSERT_TRUE(details.LASize > 0);
        ASSERT_EQ(details.ReturnMap.has_value(), hierarchical);
        if (hierarchical)
            CheckView28Blocks(*details.ReturnMap);
        std::vector<uint32_t> counts;
        counts.reserve(View28Side * View28Side);
        for (size_t y = 0; y < View28Side; ++y)
            for (size_t x = 0; x < View28Side; ++x)
                counts.push_back(static_cast<uint32_t>(camera.GetCurIters().GetItersArrayValSlow(x, y)));
        CheckView28Words(
            hierarchical ? "View28_Hierarchical_HDR2x32_LAv3" : "View28_Auto_HDR2x32_LAv3",
            {reinterpret_cast<const uint8_t *>(counts.data()), counts.size() * sizeof(uint32_t)});
    }
}

const bool hierarchicalView28Orbit = TestFramework::RegisterCase(
    "HierarchicalReturnMap_View28Orbit", CheckHierarchicalView28Orbit, true, "", true);
const bool hierarchicalView28Pixels = TestFramework::RegisterCase(
    "HierarchicalReturnMap_View28Pixels", CheckHierarchicalView28Pixels, true, "", true);

// A reference-only benchmark at the renderer's source format. A named case per
// coordinate keeps a failed trial visible without losing the rest of a batch.
// A run never shares an orbit or LA table with any previous measurement.
struct RefOrbitStudyLocation {
    uint32_t View;
    uint32_t Family;
};

constexpr RefOrbitStudyLocation StudyLocations[] = {
    {1, 1},   {2, 2},   {3, 3},   {4, 3},   {5, 5},   {6, 6},   {7, 6},   {8, 6},
    {9, 9},   {11, 11}, {12, 12}, {13, 13}, {14, 12}, {15, 15}, {16, 16}, {17, 17},
    {19, 19}, {21, 21}, {28, 5},  {30, 30}, {31, 11}, {35, 11}};

void
ConfigureStudyPoint(Fractal &camera, uint32_t view, unsigned offset)
{
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(view, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.ResetDimensions(View28Side, View28Side, 1);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
    if (!offset)
        return;

    // Freeze the navigation sample before comparing policies. One pan and
    // one independent recentered 2x zoom per neighborhood. Both arms get
    // the same finite horizon when the new point has a very long period.
    const auto &ptz = camera.GetPtz();
    const auto dx = (ptz.GetMaxX() - ptz.GetMinX()) / HighPrecision{offset == 1 ? 8 : -16};
    const auto dy = (ptz.GetMaxY() - ptz.GetMinY()) / HighPrecision{offset == 1 ? -16 : 8};
    const auto pan = ptz.Panned(dx, dy);
    camera.SetOfflineView(offset == 1 ? pan : pan.ZoomedAtCenter(-0.25));
    constexpr uint32_t navigationLimit = 2'000'000;
    camera.SetNumIterations<uint32_t>(std::min(navigationLimit, camera.GetNumIterations<uint32_t>()));
}

// Pixel comparison is a separate correctness batch. The camera, reference
// cache and iteration buffer are discarded between methods. Read the actual
// counters after draining, including a stop inside the final polynomial.
void
CompareStudyPixels(RefOrbitStudyLocation location,
                   unsigned offset,
                   const std::vector<std::string> &methods)
{
    const int side = location.View == 28 || location.View == 35 ? View28Side : 64;
    std::optional<std::pair<uint64_t, uint64_t>> expected;
    std::vector<uint32_t> original;
    bool consistent = true;
    for (const auto &method : methods) {
        Fractal camera{side, side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
        ConfigureStudyPoint(camera, location.View, offset);
        camera.ResetDimensions(side, side, 1);
        const bool regular = method == "auto";
        camera.SetPerturbationAlg(regular ? RefOrbitBackend::Auto
                                          : RefOrbitBackend::HierarchicalReturnMap);
        camera.GetRenderPool()->Drain();
        camera.CalcFractal(true);
        const auto file = std::wstring(method.begin(), method.end()) + L".png";
        ASSERT_EQ(camera.SaveCurrentFractal(file.c_str(), true, SaveOverwritePolicy::SkipExisting), 0);
        camera.CleanupThreads(true);
        camera.GetRenderPool()->Drain();
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_EQ(details.ReturnMap.has_value(), !regular);
        if (details.ReturnMap) {
            ASSERT_EQ(details.ReturnMap->FailureIndex, 0u);
            CheckReturnMapBreakdown(*details.ReturnMap);
        }
        const auto stop = std::pair{details.UncompressedIters, details.InternalPeriodMaybeZero};
        std::vector<uint32_t> counts;
        counts.reserve(size_t(side) * side);
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                counts.push_back(static_cast<uint32_t>(camera.GetCurIters().GetItersArrayValSlow(x, y)));
        if (!expected) {
            ASSERT_FALSE(regular);
            original = counts;
            expected = stop;
        }
        uint64_t different = 0;
        for (size_t i = 0; i < counts.size(); ++i)
            different += counts[i] != original[i];
        Log::LogLine(__FILE__, __LINE__)
            << "ReferencePixels view=" << location.View << " offset=" << offset << " method=" << method
            << " samples=" << counts.size() << " differences=" << different << " rows=" << stop.first
            << " period=" << stop.second << " stop=" << (stop == *expected)
            << " crc=" << Crc64::ToHex(Crc64::Compute(counts.data(), counts.size() * sizeof(uint32_t)));
        // The original Hierarchical and ordinary Auto agreed on the fixed
        // presets. Keep that as a regression even if valid orbit words
        // change. On new pans and zooms, report ordinary Auto separately.
        // Its arithmetic can differ and MT3 publishes one fewer sample
        // at the iteration limit. Repeated Hierarchical runs must still agree.
        if (!regular || !offset)
            consistent &= !different && stop == *expected;
    }
    ASSERT_TRUE(consistent);
}

void
CompareStudyWords(
    uint32_t view,
    unsigned offset,
    const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> &ordinary,
    const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> &hierarchical)
{
    // Retain only the two file-backed output vectors. A separate scan
    // checks every row including the synthetic origin and the stopping row.
    const auto &target = ordinary.GetReferencePrecisionKey();
    const auto &actual = hierarchical.GetReferencePrecisionKey();
    ASSERT_TRUE(actual.ReturnMap.has_value());
    const bool gpu =
        target.Generator == RefOrbitBackend::GpuDirect || target.Generator == RefOrbitBackend::GPU;
    ASSERT_TRUE(gpu || target.Generator == RefOrbitBackend::STPeriodicity ||
                target.Generator == RefOrbitBackend::MTPeriodicity2);
    ASSERT_EQ(actual.ReturnMap->GpuTarget, gpu);
    ASSERT_EQ(actual.WorkingBits, target.WorkingBits);
    ASSERT_EQ(actual.ActiveLimbs, target.ActiveLimbs);
    ASSERT_EQ(actual.StorageLimbs, target.StorageLimbs);
    ASSERT_EQ(mpf_cmp(ordinary.GetHiX().backend(), hierarchical.GetHiX().backend()), 0);
    ASSERT_EQ(mpf_cmp(ordinary.GetHiY().backend(), hierarchical.GetHiY().backend()), 0);
    ASSERT_EQ(ordinary.GetPeriodMaybeZero(), hierarchical.GetPeriodMaybeZero());
    const auto count = ordinary.GetCountOrbitEntries();
    ASSERT_EQ(count, hierarchical.GetCountOrbitEntries());
    const auto *reference = ordinary.GetOrbitData();
    const auto *test = hierarchical.GetOrbitData();
    ASSERT_TRUE(reference && test);
    uint64_t different{}, distant{};
    for (uint64_t i = 0; i < count; ++i) {
        const auto a = RefOrbitSampleWords::Capture(reference[i].x, reference[i].y);
        const auto b = RefOrbitSampleWords::Capture(test[i].x, test[i].y);
        if (a == b)
            continue;
        ++different;
        if (SameOrAdjacentRefOrbitWord(a.X, a.Ex, b.X, b.Ex) &&
            SameOrAdjacentRefOrbitWord(a.Y, a.Ey, b.Y, b.Ey))
            continue;
        if (!distant)
            Log::LogLine(__FILE__, __LINE__) << "First nonadjacent reference pair at Z" << i;
        ++distant;
    }
    Log::LogLine(__FILE__, __LINE__)
        << "ReferenceWords view=" << view << " offset=" << offset << " rows=" << count
        << " different=" << different << " nonadjacent=" << distant;
    ASSERT_EQ(distant, 0u);
}

void
RunRefOrbitStudy(RefOrbitStudyLocation location, unsigned offset, const std::string &requested)
{
    MPIRPrecision precision{320};
    std::vector<std::string> methods;
    std::istringstream input(requested);
    for (std::string method; std::getline(input, method, ',');) {
        ASSERT_TRUE(method == "adaptive" || method == "auto" || method == "matched" ||
                    requested == "words");
        methods.push_back(method);
    }
    ASSERT_FALSE(methods.empty());
    if (Platform::EnvironmentVariable("FS_REF_PIXELS")) {
        ASSERT_TRUE(methods.size() >= 2 && methods.front() == "adaptive" &&
                    std::ranges::find(methods, "matched") == methods.end());
        return CompareStudyPixels(location, offset, methods);
    }
    Fractal camera{View28Side, View28Side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    ConfigureStudyPoint(camera, location.View, offset);
    const auto &view = camera.GetPtz();
    const auto count = Platform::EnvironmentVariable("FS_REF_ROUNDS");
    const unsigned rounds = count ? std::stoul(*count) : location.View == 8 ? 2u : 6u;
    ASSERT_TRUE(rounds && rounds <= 100);
    std::optional<std::pair<uint64_t, uint64_t>> expected;
    bool consistent = true;
    const auto build = [&](RefOrbitCalc &calculator, const std::string &method, unsigned round) {
        const bool hierarchical = method != "auto" && method != "matched";
        auto backend = hierarchical ? RefOrbitBackend::HierarchicalReturnMap : RefOrbitBackend::Auto;
        uint64_t bits{};
        if (method == "matched") {
            // Resolve the hierarchical request first, including the backend's
            // actual GPU rounding. The ordinary producer has no reuse pad.
            const auto decision = RefOrbitBackendPolicy::Resolve(RefOrbitBackend::HierarchicalReturnMap,
                                                                 0,
                                                                 {},
                                                                 camera,
                                                                 Platform::LogicalProcessorCount());
            bits = HighPrecision::defaultPrecisionInBits();
            if (decision.Gpu && SelectRefOrbitProductRoute(static_cast<uint32_t>(bits), false) !=
                                    RefOrbitProductRoute::Cpu) {
                backend = decision.Gpu->Arithmetic == HpShark::OrbitProduct::Complete
                              ? RefOrbitBackend::GpuDirect
                              : RefOrbitBackend::GPU;
                bits = decision.Gpu->WorkingBits();
            } else {
                backend = bits >= RefOrbitBackendPolicy::HierarchicalParallelBits &&
                                  Platform::LogicalProcessorCount() >= 2
                              ? RefOrbitBackend::MTPeriodicity2
                              : RefOrbitBackend::STPeriodicity;
            }
        }
        calculator.SetOptions(AddPointOptions::EnableWithoutSave);
        calculator.SetPerturbationAlg(backend);
        if (bits)
            calculator.SetReferencePrecisionOverride(bits);
        const auto start = std::chrono::steady_clock::now();
        const auto *result =
            calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                             HDRFloat<double>,
                                                             double,
                                                             PerturbExtras::Disable,
                                                             RefOrbitCalc::Extras::None>(view);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        ASSERT_TRUE(result != nullptr);
        const auto &key = result->GetReferencePrecisionKey();
        const auto stop =
            std::pair<uint64_t, uint64_t>{result->GetCountOrbitEntries(), result->GetPeriodMaybeZero()};
        const RefOrbitReturnMapStats empty;
        const auto &s = key.ReturnMap ? *key.ReturnMap : empty;
        Log::LogLine(__FILE__, __LINE__)
            << "ReferenceStudy view=" << location.View << " family=" << location.Family
            << " offset=" << offset << " method=" << method << " round=" << round
            << " ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
            << " build=" << result->GetBenchmarkOrbit() << " bits=" << key.WorkingBits
            << " engine=" << static_cast<int>(key.Generator) << " limbs=" << key.ActiveLimbs
            << " limit=" << camera.GetNumIterations<uint32_t>() << " rows=" << stop.first
            << " period=" << stop.second << " direct=" << s.Direct
            << " skips=" << s.Repeated + s.Endpoints << " blocks=" << s.Endpoints
            << " replay=" << s.Replayed << " cpu=" << s.CpuUpdates << " gpu=" << s.GpuSamples
            << " mt2=" << s.Mt2Steps << " ntt=" << s.TransformSteps << " minbits=" << s.MinimumBits
            << " fit_ms=" << s.FitNanoseconds / 1.e6 << " fit=" << s.FitWork.Rows
            << " shared=" << s.FitWork.SharedRows << " device=" << s.FitWork.DeviceRows
            << " history=" << s.HistoryCpuUpdates + s.HistoryGpuSamples << " exact=" << s.ExactReturns
            << " scratch=" << s.ScratchBytes << " levels=" << s.Levels
            << " depth=" << s.MaxInterpolationDepth << " nested=" << s.NestedSteps
            << " longest=" << s.LongestNestedCandidate << " scans=" << s.InterpolationScanRows
            << " scan_ms=" << s.InterpolationScanNanoseconds / 1.e6;
        ASSERT_EQ(key.ReturnMap.has_value(), hierarchical);
        if (hierarchical) {
            ASSERT_EQ(s.FailureIndex, 0u);
            ASSERT_EQ(s.Direct + s.Repeated + s.Endpoints + 1, stop.first);
            CheckReturnMapBreakdown(s);
            if (!expected)
                expected = stop;
            consistent &= *expected == stop;
        }
        return result;
    };

    if (requested == "words") {
        // Correctness only. The timing sweep always releases the previous
        // orbit before constructing the next calculator.
        RefOrbitCalc ordinary{camera, UINT64_MAX};
        const auto *reference = build(ordinary, "matched", 1);
        // Both calculators start at generation one. Their time-based
        // filenames can coincide while the first orbit is still mapped.
        // Restore the original directory before releasing that orbit.
        RenderTests::ScopedDirectory secondOrbit{"RefOrbitStudy_HierarchicalWords"};
        RefOrbitCalc hierarchical{camera, UINT64_MAX};
        const auto *test = build(hierarchical, "adaptive", 1);
        CompareStudyWords(location.View, offset, *reference, *test);
        return;
    }

    // Rotate pairs and reverse each odd round. No timing assertion is
    // appropriate on a shared host. Round zero is the untimed warm-up.
    for (unsigned round = 0; round <= rounds; ++round) {
        if (!round && Platform::EnvironmentVariable("FS_REF_WARMED"))
            continue;
        for (size_t i = 0; i < methods.size(); ++i) {
            const auto rotation = round ? (round - 1) / 2 : 0;
            const auto position = (rotation + (round % 2 ? methods.size() - 1 - i : i)) % methods.size();
            RefOrbitCalc calculator{camera, UINT64_MAX};
            build(calculator, methods[position], round);
        }
    }
    ASSERT_TRUE(consistent);
}

// Opt in via FS_REF_STUDY=adaptive,auto,matched and --use-gpu.
// FS_REF_ROUNDS controls the number of timed rotations. FS_REF_HOLDOUT
// selects a pan and a zoom for each family. Use FS_REF_PIXELS separately
// with adaptive,auto to compare actual renderer counts and stopping rows.
// FS_REF_STUDY=words compares each pair with a matched full-width reference.
const bool referenceOrbitStudy = [] {
    // No cost or extra registered cases outside an explicitly requested study.
    const auto requested = Platform::EnvironmentVariable("FS_REF_STUDY");
    if (!requested)
        return false;
    const bool holdout = Platform::EnvironmentVariable("FS_REF_HOLDOUT").has_value();
    for (const auto location : StudyLocations) {
        if (holdout && location.View != location.Family)
            continue;
        for (unsigned offset = holdout ? 1 : 0; offset <= (holdout ? 2u : 0u); ++offset) {
            auto name = "RefOrbitStudy_" + std::to_string(location.View) + "_" + std::to_string(offset);
            TestFramework::RegisterCase(
                name,
                [location, offset, requested, name] {
                    RenderTests::ScopedDirectory scratch{name};
                    RunRefOrbitStudy(location, offset, *requested);
                },
                true,
                "",
                false);
        }
    }
    return true;
}();

void
CheckHierarchicalView32Capture()
{
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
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
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(RefOrbitSampleWords));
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
        const auto bits = RoundToMpirLimbBits(static_cast<uint32_t>(Fractal::GetPrecision(view, false)));
        check.template operator()<HDRFloat<double>>(bits, true);
    }
}

// Use fresh, separate calculators for the two file-backed orbits. The
// control keeps the same coordinate and applies any arithmetic guard to
// the ordinary GPU recurrence. CompareStudyWords verifies both explicitly,
// including the last resume, the stopping row and the synthetic origin.
void
CheckDeepReferenceControl(
    Fractal &camera,
    uint32_t view,
    const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> &hierarchical)
{
    const auto &key = hierarchical.GetReferencePrecisionKey();
    RefOrbitCalc baseline{camera, UINT64_MAX};
    baseline.SetOptions(AddPointOptions::EnableWithoutSave);
    baseline.SetPerturbationAlg(RefOrbitBackend::Auto);
    if (key.ReturnMap->Precision.ExtraBits)
        baseline.SetReferencePrecisionOverride(key.WorkingBits);
    baseline.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
    const auto start = std::chrono::steady_clock::now();
    baseline.AddPerturbationReferencePoint<uint32_t,
                                           HDRFloat<double>,
                                           double,
                                           PerturbExtras::Disable,
                                           RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto *normal = baseline.GetLast<uint32_t, HDRFloat<double>, PerturbExtras::Disable>();
    ASSERT_TRUE(normal);
    const auto &source = normal->GetReferencePrecisionKey();
    ASSERT_TRUE(source.Generator == RefOrbitBackend::GPU ||
                source.Generator == RefOrbitBackend::GpuDirect);
    Log::LogLine(__FILE__, __LINE__)
        << "View" << view
        << " control ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count()
        << " bits=" << source.WorkingBits << " stop=" << normal->GetPeriodMaybeZero();
    CompareStudyWords(view, 0, *normal, hierarchical);
}

void
ReportDeepReference(
    uint32_t view,
    const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> &result,
    std::chrono::steady_clock::duration elapsed)
{
    const auto &key = result.GetReferencePrecisionKey();
    const auto &stats = *key.ReturnMap;
    Log::LogLine(__FILE__, __LINE__)
        << "View" << view
        << " reference ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count()
        << " bits=" << key.WorkingBits << " guard=" << stats.Precision.ExtraBits
        << " stop=" << result.GetPeriodMaybeZero() << " ordinary=" << stats.Direct
        << " physical=" << stats.GpuSamples << " skipped=" << stats.Repeated + stats.Endpoints
        << " jumps=" << stats.InterpolationBlocks << " tiers=" << stats.InterpolationUpTo8 << "/"
        << stats.Interpolation9To16 << "/" << stats.Interpolation17To32 << "/"
        << stats.Interpolation33To64 << "/" << stats.Interpolation65To128
        << " deep=" << stats.InterpolationDeepSets << " largest_order=" << stats.MaxInterpolationNodes
        << " trials=" << stats.InterpolationAttempts << " no_set=" << stats.InterpolationSelectionMisses
        << " history_limited=" << stats.InterpolationHistoryLimited
        << " work_limited=" << stats.InterpolationWorkLimited
        << " order_limited=" << stats.InterpolationOrderLimited
        << " margin=" << stats.InterpolationNoMargin << " weight=" << stats.InterpolationWeightLimited
        << " evaluations=" << stats.InterpolationEvaluations
        << " select_ms=" << stats.InterpolationSelectionNanoseconds / 1.0e6
        << " eval_ms=" << stats.InterpolationNanoseconds / 1.0e6 << " replayed=" << stats.Replayed
        << " cuda_products=" << stats.InterpolationDeviceProducts
        << " nested_steps=" << stats.NestedSteps << " scratch=" << stats.ScratchBytes;
}

// Exercise the actual reference builder and period detector without
// rendering pixels or building LA tables. Full-length validation uses
// the same disk-backed storage as an interactive reference. The complete
// independent ST oracle is restricted to the short capture test above.
void
CheckHierarchicalView32Orbit()
{
    const bool full = Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW32_FULL") == "1";
    constexpr uint32_t period = 22'680'804;
    // Leave room past the expected terminal probe so the iteration limit
    // alone cannot satisfy the period assertion.
    const uint32_t limit = full ? period + 1'024 : 26'600;
    const uint32_t count = full ? period : limit;
    RenderTests::ScopedDirectory scratch{"HierarchicalReturnMap_View32Orbit"};
    MPIRPrecision precision{256};
    Fractal camera{128, 128, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(32, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(limit);
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
    RefOrbitCalc calculator{camera, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::EnableWithoutSave);
    calculator.SetPerturbationAlg(RefOrbitBackend::HierarchicalReturnMap);
    calculator.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
    const auto start = std::chrono::steady_clock::now();
    calculator.AddPerturbationReferencePoint<uint32_t,
                                             HDRFloat<double>,
                                             double,
                                             PerturbExtras::Disable,
                                             RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto *result = calculator.GetLast<uint32_t, HDRFloat<double>, PerturbExtras::Disable>();
    ASSERT_TRUE(result);
    const auto &key = result->GetReferencePrecisionKey();
    ASSERT_TRUE(key.Generator == RefOrbitBackend::HierarchicalReturnMap);
    ASSERT_TRUE(key.ReturnMap.has_value());
    const auto &stats = *key.ReturnMap;
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(result->GetCountOrbitEntries(), count + 1);
    ASSERT_EQ(result->GetPeriodMaybeZero(), full ? period + 1 : 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, count);
    CheckReturnMapBreakdown(stats);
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
    const auto word = [&](uint64_t i) { return RefOrbitSampleWords::Capture(data[i].x, data[i].y); };
    for (uint64_t j = 1; j <= stats.LongestPrefix; ++j)
        ASSERT_TRUE(word(j) == word(stats.LongestPrefixStart + j));
    const auto mismatch = stats.LongestPrefix + 1;
    ASSERT_TRUE(stats.LongestPrefixStart + mismatch <= count);
    ASSERT_FALSE(word(mismatch) == word(stats.LongestPrefixStart + mismatch));

    if (full) {
        ReportDeepReference(32, *result, elapsed);
        CheckDeepReferenceControl(camera, 32, *result);
    }
}

// Explicit GPU job only. A full pass takes minutes and can use several
// GiB of scratch. An optional raw HDR64 trace from an earlier run permits
// a word comparison without paying for another traversal of the same orbit.
void
CheckHierarchicalView33Orbit()
{
    const auto trace = Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW33_WORDS");
    std::ifstream previous;
    if (trace) {
        previous.open(*trace, std::ios::binary);
        ASSERT_TRUE(previous.is_open());
    }
    RenderTests::ScopedDirectory scratch{"HierarchicalReturnMap_View33Orbit"};
    MPIRPrecision precision{256};
    constexpr uint32_t period = 22'680'804;
    Fractal camera{1080, 1080, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(33, false);
    camera.ResetDimensions(1080, 1080, 1);
    camera.SetIterType(IterTypeEnum::Bits32);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
    // 2x32 uses the HDR64 source before the renderer splits the mantissa.
    RefOrbitCalc calculator{camera, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::EnableWithoutSave);
    calculator.SetPerturbationAlg(RefOrbitBackend::HierarchicalReturnMap);
    calculator.ResetGuess(camera.GetPtz().GetPtX(), camera.GetPtz().GetPtY());
    const auto start = std::chrono::steady_clock::now();
    calculator.AddPerturbationReferencePoint<uint32_t,
                                             HDRFloat<double>,
                                             double,
                                             PerturbExtras::Disable,
                                             RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto *result = calculator.GetLast<uint32_t, HDRFloat<double>, PerturbExtras::Disable>();
    ASSERT_TRUE(result && result->GetOrbitData());
    const auto &key = result->GetReferencePrecisionKey();
    ASSERT_TRUE(key.ReturnMap.has_value());
    const auto &stats = *key.ReturnMap;
    ReportDeepReference(33, *result, elapsed);
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(result->GetCountOrbitEntries(), period + 1);
    ASSERT_EQ(result->GetPeriodMaybeZero(), period + 1);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, period);
    CheckReturnMapBreakdown(stats);
    if (trace) {
        // Native little-endian RefOrbitSampleWords, starting with Z0.
        // Two valid Hierarchical projections can round differently. A previous
        // run is a regression comparison, not the full-width oracle.
        static_assert(sizeof(RefOrbitSampleWords) == 24);
        std::vector<RefOrbitSampleWords> words(16'384);
        const auto *data = result->GetOrbitData();
        size_t changed = 0, beyondAdjacent = 0;
        for (size_t i = 0; i <= period;) {
            const auto count = std::min(words.size(), period + 1 - i);
            previous.read(reinterpret_cast<char *>(words.data()), count * sizeof(words[0]));
            ASSERT_TRUE(previous.good());
            for (size_t j = 0; j < count; ++j, ++i) {
                const auto a = RefOrbitSampleWords::Capture(data[i].x, data[i].y);
                const auto &b = words[j];
                if (a == b)
                    continue;
                ++changed;
                if (!SameOrAdjacentRefOrbitWord(a.X, a.Ex, b.X, b.Ex) ||
                    !SameOrAdjacentRefOrbitWord(a.Y, a.Ey, b.Y, b.Ey))
                    ++beyondAdjacent;
            }
        }
        Log::LogLine(__FILE__, __LINE__)
            << "View33 HDR64 compared=" << period + 1 << " changed=" << changed
            << " beyond_adjacent=" << beyondAdjacent;
        ASSERT_EQ(previous.peek(), std::char_traits<char>::eof());
        ASSERT_EQ(beyondAdjacent, 0u);
    }
    ASSERT_EQ(stats.Replayed, 0u);
    ASSERT_TRUE(stats.MaxInterpolationNodes > RefOrbitSparseReturns::InitialNodes);
    ASSERT_TRUE(stats.GpuSamples < period);
    // A second full orbit is expensive. Keep it separate from the
    // optional earlier-run trace and require an explicit opt-in.
    if (Platform::EnvironmentVariable("FS_RETURN_MAP_VIEW33_FULL") == "1")
        CheckDeepReferenceControl(camera, 33, *result);
}

// Opt-in only. A single passage costs many minutes even on a fast GPU.
// Follow the real generator (including its original iteration budget) up
// to the first reuse of the long prefix and exercise its successor. The
// consumer has a separate hard cap. It never renders the full preset.
void
CheckHierarchicalView34Hierarchy()
{
    RenderTests::ScopedDirectory scratch{"View34_Hierarchy"};
    MPIRPrecision precision{256};
    constexpr uint64_t length = 22'680'804;
    constexpr uint64_t continuation = 1024;
    constexpr uint64_t cap = 5 * length + continuation;
    Fractal camera{1080, 1080, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(34, false);
    camera.ResetDimensions(1080, 1080, 1);
    camera.SetIterType(IterTypeEnum::Bits64);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
    const auto limit = camera.GetNumIterations<uint64_t>();
    ASSERT_EQ(limit, 50'000'000'000ull);
    const auto decision = RefOrbitBackendPolicy::Resolve(
        RefOrbitBackend::HierarchicalReturnMap, 0, {}, camera, Platform::LogicalProcessorCount());
    ASSERT_TRUE(!decision.Precision.Error && decision.Gpu.has_value());

    // Reproduce the base-grid rounding before adding arithmetic guards.
    const auto bits = decision.Precision.BaseBits;
    ScopedMpirTemporaries<mpf_t, 1> nominal(bits);
    auto &[frozen] = nominal.Operands();
    ScopedMpirComplex c(bits + decision.Precision.ExtraBits);
    mpf_set(frozen, camera.GetPtz().GetPtX().backend());
    mpf_set(c.Real(), frozen);
    mpf_set(frozen, camera.GetPtz().GetPtY().backend());
    mpf_set(c.Imag(), frozen);
    Log::LogLine(__FILE__, __LINE__)
        << "View34 hierarchy base_bits=" << bits << " guards=" << decision.Precision.ExtraBits
        << " limit=" << limit << " stop_by=" << cap;

    Platform::TaskWorkers team;
    ReturnMapScratchRows<RefOrbitSampleWords> published;
    const auto start = std::chrono::steady_clock::now();
    RefOrbitHierarchicalGenerator generator(
        c.Real(), c.Imag(), limit, RefOrbitSampleFormat::Hdr64, decision, &team, nullptr);
    uint64_t promoted{}, changed{}, nonAdjacent{}, stop = cap;
    const auto report = [&](const RefOrbitReturnMapStats &s) {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        Log::LogLine(__FILE__, __LINE__)
            << "View34 hierarchy through=" << published.Size()
            << " ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
            << " ordinary=" << s.Direct << " physical=" << s.GpuSamples
            << " skipped=" << s.Repeated + s.Endpoints << " jumps=" << s.InterpolationBlocks
            << " depth=" << s.MaxInterpolationDepth << " discount=" << s.PrefixMarginBits
            << " limit_at=" << s.PrefixMarginLimit << " candidates=" << s.NestedCandidates
            << " longest=" << s.LongestNestedCandidate << " pairs=" << s.LongestNestedPairs
            << " trials=" << s.LongestNestedTrials << " nested=" << s.NestedApplications
            << " nested_steps=" << s.NestedSteps << " interior_misses=" << s.InterpolationInteriorMisses
            << " selection_misses=" << s.InterpolationSelectionMisses
            << " deferred=" << s.InterpolationDeferred
            << " deferred_steps=" << s.InterpolationDeferredSteps
            << " cuda_products=" << s.InterpolationDeviceProducts
            << " history_limited=" << s.InterpolationHistoryLimited
            << " weight_limited=" << s.InterpolationWeightLimited
            << " work_limited=" << s.InterpolationWorkLimited
            << " order_limited=" << s.InterpolationOrderLimited
            << " budget_misses=" << s.InterpolationBudgetMisses
            << " endpoint_misses=" << s.InterpolationEndpointMisses
            << " scans=" << s.InterpolationScanRows
            << " scan_ms=" << s.InterpolationScanNanoseconds / 1e6
            << " select_ms=" << s.InterpolationSelectionNanoseconds / 1e6
            << " eval_ms=" << s.InterpolationNanoseconds / 1e6 << " replay=" << s.Replayed
            << " scratch=" << s.ScratchBytes << " changed=" << changed
            << " non_adjacent=" << nonAdjacent;
    };
    for (uint64_t index = 1; index <= stop; ++index) {
        const auto sample = generator.NextRefOrbitSample(index);
        if (sample.From == RefOrbitHierarchicalSource::Restart ||
            sample.From == RefOrbitHierarchicalSource::Cancelled) {
            const auto failure = generator.FinishRefOrbit();
            report(failure);
            Log::LogLine(__FILE__, __LINE__)
                << "View34 interrupted at " << index << " " << failure.Reason;
            ASSERT_TRUE(false);
        }
        const bool copy = sample.From == RefOrbitHierarchicalSource::Repeat;
        ASSERT_TRUE(copy ? sample.Offset < published.Size() : sample.X && sample.Y);
        const auto word = copy ? published.Get(sample.Offset)
                               : RefOrbitSampleWords::Capture(
                                     ProjectRefOrbitSample<HDRFloat<double>>(sample.X).Published,
                                     ProjectRefOrbitSample<HDRFloat<double>>(sample.Y).Published);
        // The second passage is a diagnostic comparison, never a substitute
        // for the independent full-width word oracle on the smaller cases.
        if (length < index && index < 2 * length) {
            const auto prior = published.Get(index - length - 1);
            if (!(word == prior)) {
                ++changed;
                if (!SameOrAdjacentRefOrbitWord(word.X, word.Ex, prior.X, prior.Ex) ||
                    !SameOrAdjacentRefOrbitWord(word.Y, word.Ey, prior.Y, prior.Ey))
                    ++nonAdjacent;
            }
        }
        published.Append(word);
        if (index % length == 0 ||
            (sample.From == RefOrbitHierarchicalSource::Endpoint && index > 2 * length && !promoted)) {
            // The snapshot drains outstanding lookahead without consuming it.
            const auto snapshot = generator.FinishRefOrbit();
            if (!promoted && std::ranges::any_of(snapshot.InterpolationLengths, [&](const auto &row) {
                    return row.Length == length && row.Depth > 1 && row.Applications;
                })) {
                promoted = index;
                stop = std::min(cap, index + continuation);
            }
            if (index % length == 0 || index == promoted) {
                report(snapshot);
                CheckReturnMapBreakdown(snapshot);
            }
        }
    }
    const auto stats = generator.FinishRefOrbit();
    report(stats);
    CheckReturnMapBreakdown(stats);
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_EQ(stats.Direct + stats.Repeated + stats.Endpoints, stop);
    ASSERT_TRUE(promoted && promoted + continuation == stop);
    ASSERT_TRUE(stats.NestedSteps >= length && stats.MaxInterpolationDepth >= 2);
    ASSERT_TRUE(stats.GpuSamples + length < stop);
    ASSERT_EQ(stats.Replayed, 0u);
}

void
CheckHierarchicalInterpolation()
{
    // At these precisions the same preset supplies the first few useful
    // pairs early enough for a full independent MPIR oracle. Continue
    // beyond the last endpoint so an off-by-one resume fails as well.
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
    Platform::TaskWorkers team;
    const auto check = [](const RefOrbitReturnMapStats &stats, uint64_t count) {
        ASSERT_TRUE(stats.SparseAnchors > 0);
        ASSERT_TRUE(stats.InterpolationBlocks > 0);
        ASSERT_TRUE(stats.InterpolationEvaluations >= stats.InterpolationBlocks);
        ASSERT_TRUE(stats.MaxInterpolationThreads >= std::min(2u, Platform::LogicalProcessorCount()));
        ASSERT_EQ(stats.InterpolationBlocks + stats.InterpolationRejected, stats.InterpolationAttempts);
        ASSERT_TRUE(stats.InterpolationRows > 0);
        ASSERT_EQ(stats.InterpolationRows, stats.Repeated);
        ASSERT_EQ(stats.InterpolationBlocks, stats.Endpoints);
        ASSERT_TRUE(stats.GpuSamples < count - 1);
        ASSERT_EQ(stats.Replayed, 0u);
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(RefOrbitSampleWords) + stats.SparseBytes);
    };
    constexpr uint64_t first = 160'000;
    const auto direct = CompareReturns<HDRFloat<double>>(32, 51'968, first, &team, backend);
    check(direct, first);
    ASSERT_TRUE(direct.DirectSteps > 0);
    ASSERT_EQ(direct.LongestJump, 17'726u);
    constexpr uint64_t second = 340'000;
    const auto transformed = CompareReturns<HDRFloat<float>>(32, 74'048, second, &team, backend);
    check(transformed, second);
    ASSERT_TRUE(transformed.TransformSteps > 0);
    ASSERT_TRUE(transformed.InterpolationBlocks >= 2);
}

void
CheckInterpolationProducts()
{
    // Force the product while varying only the host pool. Compare every
    // delivered word and every copy source through the first jump and
    // resumed ordinary steps. Each product has its own rounding history.
    constexpr uint64_t count = 160'000;
    constexpr uint32_t bits = 51'968;
    MPIRPrecision precision{bits};
    const auto [cx, cy] = ReturnCenter(32, bits, count);
    Platform::TaskWorkers team;
    struct SampleRecord {
        RefOrbitHierarchicalSource Source;
        size_t Offset;
        RefOrbitSampleWords Word;
        bool operator==(const SampleRecord &) const = default;
    };
    for (const auto backend :
         {RefOrbitBackend::HierarchicalGpuDirect, RefOrbitBackend::HierarchicalGpuNtt}) {
        const auto decision = RefOrbitBackendPolicy::PlanGpu(backend, bits, bits, count);
        ReturnMapScratchRows<SampleRecord> serial;
        const auto run = [&](Platform::TaskWorkers *workers) {
            RefOrbitHierarchicalGenerator engine(cx.backend(),
                                                 cy.backend(),
                                                 count,
                                                 RefOrbitSampleFormat::Hdr64,
                                                 decision,
                                                 workers,
                                                 nullptr);
            for (uint64_t index = 1; index <= count; ++index) {
                const auto sample = engine.NextRefOrbitSample(index);
                ASSERT_TRUE(sample.From != RefOrbitHierarchicalSource::Restart);
                ASSERT_TRUE(sample.From != RefOrbitHierarchicalSource::Cancelled);
                SampleRecord row{sample.From, sample.Offset, {}};
                if (sample.From == RefOrbitHierarchicalSource::Repeat) {
                    ASSERT_TRUE(sample.Offset < index - 1);
                    row.Word = serial.Get(sample.Offset).Word;
                } else {
                    row.Word = RefOrbitSampleWords::Capture(
                        ProjectRefOrbitSample<HDRFloat<double>>(sample.X).Published,
                        ProjectRefOrbitSample<HDRFloat<double>>(sample.Y).Published);
                }
                if (workers)
                    ASSERT_TRUE(row == serial.Get(index - 1));
                else
                    serial.Append(row);
            }
            return engine.FinishRefOrbit();
        };
        const auto baseline = run(nullptr);
        const auto threaded = run(&team);
        ASSERT_EQ(baseline.MaxInterpolationThreads, 1u);
        ASSERT_TRUE(threaded.MaxInterpolationThreads >= std::min(2u, Platform::LogicalProcessorCount()));
        ASSERT_TRUE(threaded.InterpolationBlocks > 0);
        ASSERT_EQ(baseline.InterpolationBlocks, threaded.InterpolationBlocks);
        ASSERT_EQ(baseline.InterpolationRejected, threaded.InterpolationRejected);
        ASSERT_EQ(baseline.InterpolationEvaluations, threaded.InterpolationEvaluations);
        ASSERT_EQ(baseline.MinimumHeadroom, threaded.MinimumHeadroom);
        ASSERT_EQ(threaded.Direct,
                  backend == RefOrbitBackend::HierarchicalGpuDirect ? threaded.DirectSteps
                                                                    : threaded.TransformSteps);
    }
}

void
CheckHierarchicalDeepPrefix()
{
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
    // The full independent MPIR comparison does three 380k-bit
    // products per row. Keep it opt-in for ordinary GPU test runs.
    constexpr uint64_t period = 669'772;
    const bool full = Platform::EnvironmentVariable("FS_RETURN_MAP_LONG") == "1";
    const uint64_t count = full ? period : 11;
    const auto stats = CompareReturns<HDRFloat<float>>(30, 380'544, count, nullptr, backend);
    ASSERT_EQ(stats.FailureIndex, 0u);
    ASSERT_TRUE(stats.Transform);
    // The MPIR oracle still checks every row, including copied interiors
    // and interpolated endpoints. Only ordinary steps run on NTT. Charge
    // device lookahead and restores when checking the net reduction.
    ASSERT_EQ(stats.TransformSteps, stats.Direct);
    ASSERT_EQ(stats.TransformSteps + stats.InterpolationRows + stats.InterpolationBlocks, count);
    ASSERT_TRUE(stats.MaximumCaptureBits < stats.MaximumBits);
    if (full) {
        ASSERT_TRUE(stats.InterpolationBlocks > 0);
        ASSERT_TRUE(stats.GpuSamples >= stats.TransformSteps);
        ASSERT_TRUE(stats.GpuSamples < count);
        ASSERT_TRUE(stats.PrecisionDrops > 0);
        ASSERT_TRUE(stats.PrecisionRises > 0);
        ASSERT_TRUE(stats.CheckpointRestores > 0);
        ASSERT_EQ(stats.ScratchBytes, count * sizeof(RefOrbitSampleWords) + stats.SparseBytes);
    } else {
        ASSERT_EQ(stats.TransformSteps, count);
        ASSERT_EQ(stats.GpuSamples, count);
    }
}

// c = -2 + i*2^-k shadows the repelling fixed point 2. The derivative
// grows by nearly four per step while y stays small. The ordinary schedule
// therefore crosses product boundaries without a forced precision override.
void
CheckHierarchicalHandoffs()
{
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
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

TEST(HierarchicalReturnMap_GuardPolicy)
{
    constexpr auto automatic = RefOrbitBackend::HierarchicalReturnMap;
    constexpr auto direct = RefOrbitBackend::HierarchicalGpuDirect;
    constexpr auto transform = RefOrbitBackend::HierarchicalGpuNtt;
    constexpr RefOrbitGuard custom{RefOrbitGuardMode::Custom, 65};
    constexpr RefOrbitGuard off{RefOrbitGuardMode::Off, 0};
    constexpr uint64_t limit = Fractal::GetMaxIterations<uint32_t>();
    // The reserve uses bit_width(limit), independent of the counter type.
    // Check both sides of every 64-bit limb boundary. The planner also
    // accepts the full unsigned range, beyond the renderer's signed cap.
    const auto checkLimit = [](uint64_t iterations, uint32_t expected) {
        constexpr uint32_t base = 86'848;
        ASSERT_EQ(RefOrbitBackendPolicy::AutomaticGuardBits(iterations), expected);
        const auto guarded =
            RefOrbitBackendPolicy::PlanHierarchical(automatic, 0, {}, base, iterations, true, 12);
        ASSERT_TRUE(!guarded.Precision.Error && guarded.Gpu.has_value());
        ASSERT_EQ(guarded.Precision.ExtraBits, expected);
        ASSERT_EQ(guarded.Precision.InterpolationBits, 128u);
        ASSERT_EQ(guarded.Gpu->WorkingBits(), base + expected);
    };
    checkLimit(limit, 384u);
    checkLimit((uint64_t{1} << 31) - 1, 384u);
    checkLimit(uint64_t{1} << 31, 448u);
    checkLimit(uint64_t{1} << 32, 448u);
    checkLimit(Fractal::GetMaxIterations<uint64_t>(), 448u);
    checkLimit((uint64_t{1} << 63) - 1, 448u);
    checkLimit(uint64_t{1} << 63, 512u);
    checkLimit(UINT64_MAX, 512u);
    const auto plan = [](RefOrbitBackend backend, uint64_t base, RefOrbitGuard guard, bool manual) {
        return RefOrbitBackendPolicy::PlanHierarchical(
            backend, manual ? base : 0, guard, base, limit, true, 12);
    };
    for (const auto engine : {automatic, direct, transform}) {
        const auto guarded = plan(engine, 86'848, {}, false);
        ASSERT_TRUE(!guarded.Precision.Error && guarded.Gpu.has_value());
        ASSERT_EQ(guarded.Precision.ExtraBits, 384u);
        ASSERT_EQ(guarded.Precision.InterpolationBits, 128u);
        ASSERT_EQ(guarded.Gpu->ActiveLimbs, 2726u);
        ASSERT_EQ(guarded.Gpu->StorageLimbs, 4096u);
        ASSERT_TRUE(guarded.Precision.Start == (engine == direct ? direct : transform));
        ASSERT_EQ(plan(engine, 86'848, {}, true).Precision.ExtraBits, 0u);
        ASSERT_EQ(plan(engine, 86'848, off, false).Precision.ExtraBits, 0u);
        ASSERT_EQ(plan(engine, 65'536, {}, false).Precision.ExtraBits, 0u);
        const auto larger = plan(engine, 65'536, custom, true);
        ASSERT_EQ(larger.Gpu->StorageLimbs, 4096u);
        ASSERT_EQ(larger.Precision.ExtraBits, 128u);
        ASSERT_EQ(larger.Precision.InterpolationBits, 0u);
    }
    for (const auto engine : {RefOrbitBackend::HierarchicalCpuST,
                              RefOrbitBackend::HierarchicalCpuMT2,
                              RefOrbitBackend::HierarchicalCpuMT3}) {
        const auto guarded = plan(engine, 641, custom, true);
        ASSERT_TRUE(guarded.Precision.Start == engine && !guarded.Gpu);
        ASSERT_EQ(guarded.Precision.BaseBits, 704u);
        ASSERT_EQ(guarded.Precision.ExtraBits, 128u);
        ASSERT_EQ(plan(engine, 86'848, {}, false).Precision.ExtraBits, 0u);
    }
    ASSERT_TRUE(plan(automatic, 71'680, custom, false).Precision.Start == direct);
    ASSERT_TRUE(plan(automatic, 71'680, custom, false).Gpu->Arithmetic ==
                HpShark::OrbitProduct::Complete);
    ASSERT_TRUE(plan(direct, 131'072, custom, true).Precision.Error != nullptr);
    ASSERT_TRUE(plan(transform, 131'072, custom, true).Precision.Error == nullptr);
    // The supported NTT storage ceiling must not saturate or silently
    // truncate a request at the upper edge of the dispatch table.
    constexpr uint64_t ceiling = uint64_t{HpShark::MaxSupportedLimbCount} * 32;
    const auto largest = plan(automatic, ceiling, {}, false);
    ASSERT_TRUE(!largest.Precision.Error && largest.Gpu);
    ASSERT_EQ(largest.Precision.ExtraBits, 0u);
    ASSERT_EQ(largest.Gpu->WorkingBits(), ceiling);
    ASSERT_TRUE(plan(automatic, ceiling, custom, false).Precision.Error != nullptr);
    ASSERT_TRUE(plan(transform, ceiling + GMP_NUMB_BITS, {}, true).Precision.Error != nullptr);
    ASSERT_TRUE(!plan(automatic, ceiling + GMP_NUMB_BITS, {}, false).Gpu);
    ASSERT_TRUE(plan(automatic, 576, custom, false).Precision.Start ==
                RefOrbitBackend::HierarchicalCpuST);
    ASSERT_TRUE(plan(automatic, 12'224, custom, false).Precision.Start ==
                RefOrbitBackend::HierarchicalCpuMT2);
}

void
CheckHierarchicalArithmeticGuard()
{
    RenderTests::ScopedDirectory scratch{"HierarchicalReturnMap_ArithmeticGuard"};
    Fractal camera{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(1'000'000);
    constexpr auto automatic = RefOrbitBackend::HierarchicalReturnMap;
    const auto resolve = [&](RefOrbitBackend choice, uint64_t bits) {
        return RefOrbitBackendPolicy::Resolve(
            choice, bits, {}, camera, Platform::LogicalProcessorCount());
    };
    {
        // The optional guard may not force a larger storage family.
        MPIRPrecision boundary{65'536};
        ASSERT_EQ(resolve(automatic, 0).Precision.ExtraBits, 0u);
    }
    constexpr uint32_t nominal = 80'000;
    MPIRPrecision precision{nominal};
    const auto guarded = resolve(automatic, 0);
    const auto fixed = resolve(automatic, nominal);
    ASSERT_TRUE(guarded.Gpu && fixed.Gpu);
    ASSERT_TRUE(guarded.Precision.ExtraBits && guarded.Precision.ExtraBits % GMP_NUMB_BITS == 0);
    ASSERT_EQ(guarded.Gpu->WorkingBits(), nominal + guarded.Precision.ExtraBits);
    ASSERT_EQ(fixed.Precision.ExtraBits, 0u);
    ASSERT_EQ(fixed.Gpu->WorkingBits(), nominal);
    ASSERT_TRUE(fixed.Gpu->Arithmetic == guarded.Gpu->Arithmetic);
    ASSERT_EQ(fixed.Gpu->StorageLimbs, guarded.Gpu->StorageLimbs);
    for (const auto pinned :
         {RefOrbitBackend::HierarchicalGpuDirect, RefOrbitBackend::HierarchicalGpuNtt})
        ASSERT_EQ(resolve(pinned, 0).Precision.ExtraBits, guarded.Precision.ExtraBits);

    // Escape immediately. Go through the real renderer, MPIR allocation
    // and cache publication. In the wide case the low word alone would
    // be 512, too small for any reserve. A narrowed count cannot pass.
    const auto publish = [&]<typename IterType>(uint32_t extra) {
        RefOrbitCalc calculator{camera, UINT64_MAX};
        calculator.SetOptions(AddPointOptions::DontSave);
        calculator.SetPerturbationAlg(automatic);
        calculator.ResetGuess(HighPrecision{3}, HighPrecision{1});
        calculator.AddPerturbationReferencePoint<IterType,
                                                 HDRFloat<double>,
                                                 double,
                                                 PerturbExtras::Disable,
                                                 RefOrbitCalc::BenchmarkMode::Disable>(camera.GetPtz());
        const auto *result = calculator.GetLast<IterType, HDRFloat<double>, PerturbExtras::Disable>();
        ASSERT_TRUE(result);
        const auto &key = result->GetReferencePrecisionKey();
        ASSERT_TRUE(key.ReturnMap && !key.RequestedBits);
        ASSERT_EQ(key.WorkingBits, nominal + extra);
        ASSERT_EQ(key.ReturnMap->Precision.ExtraBits, extra);
        ASSERT_EQ(key.ReturnMap->Precision.InterpolationBits, 128u);
    };
    publish.operator()<uint32_t>(384);
    ASSERT_EQ(HighPrecision::defaultPrecisionInBits(), nominal);
    camera.SetIterType(IterTypeEnum::Bits64);
    camera.SetNumIterations<uint64_t>((uint64_t{1} << 32) + 512);
    publish.operator()<uint64_t>(448);
    ASSERT_EQ(HighPrecision::defaultPrecisionInBits(), nominal);
    camera.SetNumIterations<uint64_t>(Fractal::GetMaxIterations<uint64_t>());
    ASSERT_EQ(resolve(automatic, 0).Precision.ExtraBits, 448u);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(512);
    ASSERT_EQ(resolve(automatic, 0).Precision.ExtraBits, 0u);
}

const bool hierarchicalGuard = TestFramework::RegisterCase(
    "HierarchicalReturnMap_ArithmeticGuard", CheckHierarchicalArithmeticGuard, true, "", false);

void
CheckHierarchicalPrecision()
{
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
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
    ASSERT_EQ(stats.ScratchBytes, count * sizeof(RefOrbitSampleWords) + stats.SparseBytes);
}

void
CheckHierarchicalBlocks()
{
    constexpr auto backend = RefOrbitBackend::HierarchicalReturnMap;
    const auto single = CompareReturns<HDRFloat<float>>(14, 21'824, 116'694, nullptr, backend);
    ASSERT_TRUE(single.Levels > 0 && single.Repeated > single.Direct);
    ASSERT_TRUE(single.DirectSteps > 0);
    // The wide training pass must preserve all the already issued
    // words. An increase in arithmetic width on the resumed GPU stage
    // must not reset the uncertainty inherited from the return.
    ASSERT_TRUE(single.MaximumCaptureBits > single.MinimumCaptureBits);
    ASSERT_TRUE(single.HistoryGpuSamples > 0);
    ASSERT_TRUE(single.GpuSamples >= single.HistoryGpuSamples);
    ASSERT_EQ(single.HistoryCpuUpdates, 0u);
    ASSERT_TRUE(single.PrecisionDrops > 1);
    ASSERT_TRUE(single.PrecisionRises > 0);
    ASSERT_TRUE(single.CheckpointRestores > 1);
    ASSERT_TRUE(single.Parallel);
    // The long block includes shorter mapped interiors. Compare the
    // bounded projection through the resumed ordinary suffix too.
    constexpr uint64_t block = 116'694;
    constexpr uint64_t period = 1'903'002;
    const auto nested = CompareReturns<HDRFloat<float>>(12, 22'464, period, nullptr, backend);
    ASSERT_EQ(nested.Block, block);
    ASSERT_TRUE(nested.Levels >= 2);
    ASSERT_TRUE(nested.Repeated >= 15 * (block - 1));
    ASSERT_TRUE(nested.Direct < block);
    ASSERT_TRUE(nested.OrdinaryContinuations > 0);
    ASSERT_EQ(nested.Replayed, 0u);
}

const bool hierarchicalInterpolation = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Interpolation", CheckHierarchicalInterpolation, true, "", false);
const bool interpolationProducts = TestFramework::RegisterCase(
    "HierarchicalReturnMap_InterpolationProducts", CheckInterpolationProducts, true, "", false);
const bool hierarchicalView33Orbit =
    TestFramework::RegisterLongGpuCase("View33_Reference", CheckHierarchicalView33Orbit);
const bool hierarchicalView34Hierarchy =
    TestFramework::RegisterLongGpuCase("View34_Hierarchy", CheckHierarchicalView34Hierarchy);
const bool hierarchicalView32Orbit = TestFramework::RegisterCase(
    "HierarchicalReturnMap_View32Orbit", CheckHierarchicalView32Orbit, true, "", false);
const bool hierarchicalView32Capture = TestFramework::RegisterCase(
    "HierarchicalReturnMap_View32Capture", CheckHierarchicalView32Capture, true, "", false);
const bool hierarchicalPrefix = TestFramework::RegisterCase(
    "HierarchicalReturnMap_DeepPrefix", CheckHierarchicalDeepPrefix, true, "", false);
const bool hierarchicalHandoffs = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Handoffs", CheckHierarchicalHandoffs, true, "", false);
const bool hierarchicalPrecision = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Precision", CheckHierarchicalPrecision, true, "", false);

const bool millionDecimalOrbit = TestFramework::RegisterCase(
    "HierarchicalReturnMap_MillionDecimal",
    [] {
        // A million decimal places plus guard bits. Give both inputs
        // nontrivial low limbs and compare every short-prefix sample
        // to the independent full-width MPIR recurrence.
        constexpr uint32_t bits = 3'322'240;
        MPIRPrecision precision{bits};
        HighPrecision x{-1}, y{1};
        mpf_div_ui(x.backend(), x.backend(), 5);
        mpf_div_ui(y.backend(), y.backend(), 7);
        constexpr uint64_t count = 8;
        const auto stats = CompareSamples<HDRFloat<double>>(
            x, y, count, nullptr, RefOrbitBackend::HierarchicalReturnMap);
        ASSERT_EQ(stats.TransformSteps, count);
        ASSERT_EQ(stats.MaximumBits, bits);
        ASSERT_EQ(stats.Replayed, 0u);
    },
    true,
    "",
    false);
const bool hierarchicalBlocks = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Blocks", CheckHierarchicalBlocks, true, "", false);
const bool hierarchicalStorage = TestFramework::RegisterCase(
    "HierarchicalReturnMap_StorageAndPeriodicity",
    [] { CheckStorageAndPeriodicity(RefOrbitBackend::HierarchicalReturnMap); },
    true,
    "",
    false);
const bool hierarchicalWaypoints = TestFramework::RegisterCase(
    "HierarchicalReturnMap_WaypointWords",
    [] { CheckWaypointWords(RefOrbitBackend::HierarchicalReturnMap); },
    true,
    "",
    false);

const bool hierarchicalPixels = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Pixels",
    [] { CheckReturnMapPixels(RefOrbitBackend::HierarchicalReturnMap); },
    true,
    "",
    false);
const bool hierarchicalRestart = TestFramework::RegisterCase(
    "HierarchicalReturnMap_Restart", CheckHierarchicalRestart, true, "", false);

} // namespace

} // namespace FractalShark::Tests
