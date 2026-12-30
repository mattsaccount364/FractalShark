#include "TestFramework.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderAdaptiveTrajectory.h"
#include "FeatureFinder/FeatureFinder.h"
#include "FeatureFinder/FeatureSummary.h"
#include "FeatureFinderCertificate.h"
#include "FeatureFinderObservations.h"
#include "Fractal.h"
#include "MenuState.h"
#include "MenuTree.h"
#include "MpirOrbitEval.h"

#include "FeatureFinder/RefOrbitEndpointEvaluator.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ReturnMapFixture.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace FractalShark::Tests {
namespace {

constexpr uint32_t TestBits = 512;

void
SetReal(FeatureFinderComplexDisk &value, double x)
{
    value.Set(0);
    mpf_set_d(value.Center.Real(), x);
}

void
ExpectReal(const FeatureFinderComplexDisk &value, double expected)
{
    ASSERT_TRUE(!mpf_cmp_d(value.Center.Real(), expected));
    ASSERT_TRUE(!mpf_sgn(value.Center.Imag()));
    ASSERT_TRUE(ReturnMapErrorBound::Less(value.Error, ReturnMapErrorBound::PowerOfTwo(-400)));
}

// A small dyadic polynomial exactly separates true second derivatives
// from divided Taylor coefficients. Its parameter derivative is nonzero
// even at a zero entrance.
TEST(AdaptiveNewton_MixedDerivativePolynomial)
{
    FeatureFinderAdaptiveStats stats{};
    FeatureFinderJet base(TestBits);
    FeatureFinderJet entrance(TestBits), offset(TestBits), output(TestBits);
    FeatureFinderDerivativePolynomial fit(
        TestBits, TestBits, FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter);
    base.Zero();
    ASSERT_TRUE(fit.Train(base.Z, 2, 2, false, {}, nullptr, stats));
    SetReal(entrance.Z, 0.125);
    SetReal(entrance.D, 0.5);
    SetReal(entrance.Q, -2);
    SetReal(offset.Z, -0.0625);
    offset.D.Set(1);
    offset.Q.Set(0);
    fit.Evaluate(base, entrance, offset, 2, output, stats);
    // F=(t+b)^2+b, t+b=1/16, (t+b)'=3/2 and (t+b)''=-2.
    ExpectReal(output.Z, -15.0 / 256);
    ExpectReal(output.D, 19.0 / 16);
    ExpectReal(output.Q, 17.0 / 4);
    ASSERT_EQ(stats.MaxDegree, 2u);
    ASSERT_EQ(stats.TrainingSteps, 1u);
    ASSERT_TRUE(stats.TrainingProducts >= 5);
}

// Compare the actual MPIR centers and the propagated radii. Exercise a
// complex parameter, a narrower training grid and several coefficient
// widths within a single pass.
void
CheckSharedPolynomialPrefixes(uint64_t length, size_t required)
{
    Platform::TaskWorkers workers;
    constexpr uint32_t evaluationBits = 2048;
    constexpr uint32_t width = evaluationBits / 2;
    FeatureFinderComplexDisk parameter(evaluationBits);
    SetReal(parameter, -0.51);
    mpf_set_d(parameter.Center.Imag(), 0.125);
    FeatureFinderJet base(evaluationBits), entrance(evaluationBits), shift(evaluationBits);
    base.Zero();
    entrance.Zero();
    SetReal(base.Z, -0.25);
    SetReal(entrance.Z, 0.003);
    SetReal(entrance.D, -0.375);
    SetReal(entrance.Q, 0.125);
    const auto sameWords = [](mpf_srcptr x, mpf_srcptr y) {
        ASSERT_EQ(x->_mp_size, y->_mp_size);
        if (x->_mp_size) {
            ASSERT_EQ(x->_mp_exp, y->_mp_exp);
            ASSERT_TRUE(std::equal(x->_mp_d, x->_mp_d + std::abs(x->_mp_size), y->_mp_d));
        }
    };
    const auto same = [&](const FeatureFinderComplexDisk &x, const FeatureFinderComplexDisk &y) {
        sameWords(x.Center.Real(), y.Center.Real());
        sameWords(x.Center.Imag(), y.Center.Imag());
        ASSERT_TRUE(x.Error.IsFinite() && y.Error.IsFinite());
        ASSERT_FALSE(ReturnMapErrorBound::Less(x.Error, y.Error));
        ASSERT_FALSE(ReturnMapErrorBound::Less(y.Error, x.Error));
    };
    for (const auto variables : {FeatureFinderDerivativePolynomial::Variables::Entrance,
                                 FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter}) {
        const bool both =
            variables == FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter;
        shift.Zero();
        if (both)
            SetReal(shift.Z, -0.0005);
        shift.D.Set(1);
        FeatureFinderAdaptiveStats shared{};
        // Consecutive snapshots read both sides of a parallel row swap.
        std::array<FeatureFinderDerivativePolynomial::Prefix, 2> prefixes{
            {{length / 2, nullptr}, {length / 2 + 1, nullptr}}};
        FeatureFinderDerivativePolynomial parent(evaluationBits, width, variables);
        ASSERT_TRUE(parent.Train(parameter, length, required, true, prefixes, &workers, shared));
        ASSERT_EQ(parent.Degree(), required + 1);
        ASSERT_EQ(shared.MaxFitThreads > 1, length > 512 && Platform::LogicalProcessorCount() > 1);
        ASSERT_EQ(shared.TrainingSteps, length - 1);
        const auto products = required == 3 ? (both ? 38 : 9) : (both ? 66 : 12);
        ASSERT_EQ(shared.TrainingProducts, (length - 1) * products);
        const auto compare = [&](FeatureFinderDerivativePolynomial &fit, uint64_t sample) {
            ASSERT_EQ(fit.TrainingBits(), width);
            for (size_t degree = 2; degree <= required + 1; ++degree) {
                FeatureFinderAdaptiveStats separate{};
                FeatureFinderDerivativePolynomial reference(evaluationBits, width, variables);
                ASSERT_TRUE(reference.Train(parameter, sample, degree, false, {}, nullptr, separate));
                ASSERT_EQ(separate.MaxFitThreads, 1u);
                FeatureFinderJet result(evaluationBits), expected(evaluationBits);
                fit.Evaluate(base, entrance, shift, degree, result, shared);
                reference.Evaluate(base, entrance, shift, degree, expected, separate);
                same(result.Z, expected.Z);
                same(result.D, expected.D);
                same(result.Q, expected.Q);
            }
        };
        compare(parent, length);
        for (auto &prefix : prefixes) {
            ASSERT_TRUE(prefix.Fit != nullptr);
            compare(*prefix.Fit, prefix.Length);
        }
    }
}

TEST(AdaptiveNewton_SharedPolynomialPrefixes) { CheckSharedPolynomialPrefixes(41, 3); }

TEST(AdaptiveNewton_ParallelFitParity) { CheckSharedPolynomialPrefixes(641, 4); }

TEST(AdaptiveNewton_FitFailureAndCancellation)
{
    Platform::TaskWorkers workers;
    FeatureFinderAdaptiveStats stats{};
    FeatureFinderDerivativePolynomial fit(
        TestBits, TestBits, FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter);
    FeatureFinderComplexDisk parameter(TestBits);
    SetReal(parameter, 0);
    std::array<FeatureFinderDerivativePolynomial::Prefix, 2> unordered{{{5, nullptr}, {4, nullptr}}};
    ASSERT_FALSE(fit.Train(parameter, 16, 2, false, unordered, &workers, stats));
    ASSERT_FALSE(fit.Train(
        parameter, 16, FeatureFinderDerivativePolynomial::MaxDegree, true, {}, &workers, stats));
    ASSERT_EQ(stats.TrainingSteps, 0u);
    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    const bool completed = fit.Train(parameter, 1024, 3, true, {}, &workers, stats);
    monitor.ResetStopCalculating();
    ASSERT_FALSE(completed);
    ASSERT_EQ(fit.Degree(), 0u);
    ASSERT_TRUE(stats.TrainingSteps < 1023);
    // The cancelled batch must leave no outstanding mail or stale row
    // pointers. Reuse the same worker slots and then shrink the model.
    ASSERT_TRUE(fit.Train(parameter, 600, 3, false, {}, &workers, stats));
    FeatureFinderAdaptiveStats shortFit{};
    ASSERT_TRUE(fit.Train(parameter, 600, 2, false, {}, &workers, shortFit));
    ASSERT_EQ(shortFit.MaxFitThreads, 1u);
    FeatureFinderJet zero(TestBits), out(TestBits);
    zero.Zero();
    ASSERT_THROWS(fit.Evaluate(zero, zero, zero, 3, out, stats), FractalSharkSeriousException);
}

TEST(AdaptiveNewton_EntrancePolynomial)
{
    // Same polynomial as above at unchanged c. The old jet supplies
    // 1 and 2 in D and Q. The missing 2*t*b contributes 1/4 to D and
    // 2 to Q, so ignoring it would invalidate both derivative disks.
    FeatureFinderAdaptiveStats stats{};
    FeatureFinderDerivativePolynomial fit(
        TestBits, TestBits, FeatureFinderDerivativePolynomial::Variables::Entrance);
    FeatureFinderJet base(TestBits), entrance(TestBits), offset(TestBits), output(TestBits);
    base.Zero();
    base.D.Set(1);
    base.Q.Set(2);
    ASSERT_TRUE(fit.Train(base.Z, 2, 2, false, {}, nullptr, stats));
    ASSERT_TRUE(fit.EntranceOnly());
    SetReal(entrance.Z, 0.125);
    SetReal(entrance.D, 0.5);
    SetReal(entrance.Q, -2);
    offset.Zero();
    offset.D.Set(1);
    fit.Evaluate(base, entrance, offset, 2, output, stats);
    ExpectReal(output.Z, 1.0 / 64);
    ExpectReal(output.D, 9.0 / 8);
    ExpectReal(output.Q, 2);
    ASSERT_EQ(stats.TrainingProducts, 4u);
    // r=1/8, R=1, M=6 bounds the full coefficient mass.
    constexpr int scale = -3;
    const auto bound = ReturnMapErrorBound::Multiply(
        ReturnMapErrorBound::FromProjection(HDRFloat<double>{0, 6.0}),
        ReturnMapErrorBound::Multiply(entrance.Upper().Weight(scale), offset.Upper().Weight(scale)));
    auto error = output.Errors();
    error.ChargeDerivatives(bound, scale);
    output.SetErrors(error);
    ExpectReal(output.Z, 1.0 / 64);
    ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapErrorBound::PowerOfTwo(-2), output.D.Error));
    ASSERT_TRUE(ReturnMapErrorBound::Less(ReturnMapErrorBound::PowerOfTwo(1), output.Q.Error));
}

TEST(AdaptiveNewton_InterpolationCollisionAndRemainder)
{
    FeatureFinderAdaptiveStats stats{};
    FeatureFinderDerivativeTable table(TestBits);
    FeatureFinderJet node(TestBits), image(TestBits), input(TestBits), estimate(TestBits);
    // At b=0 the same F as above has Z=t^2, D=2t+1, Q=2 on constant nodes.
    for (const double label : {0.0, 0.125, -0.125}) {
        node.Zero();
        SetReal(node.Z, label);
        SetReal(image.Z, label * label);
        SetReal(image.D, 2 * label + 1);
        SetReal(image.Q, 2);
        ASSERT_TRUE(table.Append(node, image, stats));
    }
    node.D.Set(1);
    ASSERT_FALSE(table.Append(node, image, stats)); // equal value, different slope
    ASSERT_EQ(table.Size(), 3u);
    SetReal(input.Z, 0.0625);
    SetReal(input.D, 0.5);
    SetReal(input.Q, -2);
    // Three nodes make the analytic remainder identically zero here.
    ASSERT_TRUE(table.Evaluate(input, -6, 0, {}, estimate, stats));
    ExpectReal(estimate.Z, 1.0 / 256);
    ExpectReal(estimate.D, 19.0 / 16);
    ExpectReal(estimate.Q, 17.0 / 4);
    const auto mass = ReturnMapErrorBound::PowerOfTwo(0);
    ASSERT_TRUE(table.Evaluate(input, -6, 0, mass, estimate, stats));
    ASSERT_TRUE(!estimate.Z.Error.IsZero() && !estimate.D.Error.IsZero() && !estimate.Q.Error.IsZero());
    input.Z.Set(1);
    ASSERT_FALSE(table.Evaluate(input, -6, 0, mass, estimate, stats));
}

void
SetPeriodTwo(FeatureFinderAdaptiveState &state)
{
    auto &data = state.Data;
    data.period = 2;
    data.scaleExp2 = -3;
    data.numIterationsAtFind = 1024;
    mpf_set_si(data.centerReal.backend(), -1);
    mpf_set_si(data.seedReal.backend(), -1);
    mpf_set_d(data.sqrRadius.backend(), 1.0 / 64);
    mpf_set_d(data.intrinsicRadius.backend(), 1.0 / 8);
    state.Goal = static_cast<uint32_t>(data.coordBits);
    state.Start(FeatureFinderAdaptivePass::Mapped);
}

bool
RefineTwo(FeatureSummary &feature, FeatureFinderCheckpointSavePolicy policy)
{
    HighPrecision x{-1}, y{0}, radius{0.125};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -3, TestBits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    return finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::AdaptiveReturnMap, false, policy);
}

std::string
ReadBytes(const char *path)
{
    std::ifstream input(path, std::ios::binary);
    ASSERT_TRUE(input.good());
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>{});
}

TEST(AdaptiveNewton_HostSlopeAllowance)
{
    MPIRPrecision precision{TestBits};
    Platform::TaskWorkers workers;
    FeatureFinderAdaptiveState state(TestBits, FeatureFinderBackend::AdaptiveReturnMap);
    constexpr uint64_t length = 47;
    state.Data.period = length;
    state.Data.scaleExp2 = -128;
    state.Goal = TestBits;
    mpf_set_d(state.Data.centerReal.backend(), -0.51);
    mpf_set_d(state.Data.centerImag.backend(), 0.112);
    const auto run = [&](FeatureFinderAdaptivePass pass) {
        state.Start(pass);
        FeatureFinderAdaptiveStats stats{};
        stats.Period = length;
        FeatureFinderAdaptiveMaps maps(state.Full, length, workers, stats);
        FeatureFinderPassWork work{};
        ASSERT_TRUE(
            EvaluateFeatureFinderMappedPass(workers,
                                            false,
                                            state,
                                            maps,
                                            stats,
                                            work,
                                            FeatureFinderCheckpointSavePolicy::PreserveExisting) ==
            FeatureFinderPassResult::Done);
        ASSERT_EQ(stats.CpuSteps, length);
        ASSERT_EQ(state.Width, state.Full);
    };
    // A restart uses full slope precision. The short slope must leave
    // Z alone and its own uncertainty must cover the observed difference.
    run(FeatureFinderAdaptivePass::Mapped);
    FeatureFinderJet speculative(state.Full);
    speculative.Assign(state.Point);
    run(FeatureFinderAdaptivePass::Suffix);
    ASSERT_EQ(mpf_cmp(state.Point.Z.Center.Real(), speculative.Z.Center.Real()), 0);
    ASSERT_EQ(mpf_cmp(state.Point.Z.Center.Imag(), speculative.Z.Center.Imag()), 0);
    ASSERT_TRUE(ReturnMapErrorBound::Less(state.Point.D.Error, speculative.D.Error));
    FeatureFinderComplexDisk difference(state.Full);
    const auto rounding =
        ReturnMapArithmetic::Subtract(difference.Center, speculative.D.Center, state.Point.D.Center);
    ASSERT_FALSE(ReturnMapMagnitude(difference.Center).IsZero());
    ASSERT_TRUE(ReturnMapErrorBound::Less(
        ReturnMapErrorBound::Add(ReturnMapMagnitude(difference.Center), rounding), speculative.D.Error));
}

TEST(AdaptiveNewton_PartialAndRollback)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_PartialAndRollback"};
    MPIRPrecision precision{TestBits};
    FeatureFinderAdaptiveState state(TestBits, FeatureFinderBackend::AdaptiveReturnMap);
    SetPeriodTwo(state);
    auto &data = state.Data;
    std::ofstream("nr_checkpoint.txt", std::ios::binary) << "ordinary";
    data.innerIteration = 1;
    SetReal(state.Point.Z, -1);
    state.Point.D.Set(1);
    state.Point.Z.Error = ReturnMapErrorBound::PowerOfTwo(-600);
    state.Point.Q.Error = ReturnMapErrorBound::PowerOfTwo(-120);
    state.Mark();
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    auto restored = LoadFeatureFinderAdaptiveState(FeatureFinderBackend::AdaptiveReturnMap);
    ASSERT_TRUE(restored && restored->HasSafe);
    ASSERT_EQ(restored->SafeIndex, 1u);
    ASSERT_EQ(restored->Point.Z.Error.BinaryExponent(), -600);
    ASSERT_EQ(restored->Safe.Q.Error.BinaryExponent(), -120);
    const auto before = ReadBytes(FeatureFinderAdaptiveCheckpointName);

    FeatureSummary feature{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{0.125}, FeatureFinderMode::Direct};
    ASSERT_TRUE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_EQ(feature.GetAdaptiveStats()->ResumedAt, 1u);
    ASSERT_EQ(feature.GetAdaptiveStats()->Restores, 0u);
    ASSERT_EQ(feature.GetAdaptiveStats()->Updates(), 3u);
    ASSERT_TRUE(ReadBytes(FeatureFinderAdaptiveCheckpointName) == before);

    // The last speculative advance kept the correct central value, but
    // the slope disk contains zero. Retry from Z1, without evaluating Z1 again.
    data.innerIteration = 2;
    state.Point.Z.Set(0);
    SetReal(state.Point.D, -1);
    state.Point.D.Error = ReturnMapErrorBound::PowerOfTwo(1);
    state.Point.Q.Set(2);
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_TRUE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_EQ(feature.GetAdaptiveStats()->ResumedAt, 2u);
    ASSERT_EQ(feature.GetAdaptiveStats()->Restores, 1u);
    ASSERT_EQ(feature.GetAdaptiveStats()->Updates(), 3u);
    ASSERT_EQ(feature.GetAdaptiveStats()->ReplayedSteps, 1u);
    ASSERT_EQ(feature.GetAdaptiveStats()->FreshPasses, 0u);
    ASSERT_TRUE(ReadBytes("nr_checkpoint.txt") == "ordinary");
    ASSERT_TRUE(LoadFeatureFinderAdaptiveState(FeatureFinderBackend::AdaptiveReturnMap)->Pass ==
                FeatureFinderAdaptivePass::Complete);
}

TEST(AdaptiveNewton_CheckpointIntegrity)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_CheckpointIntegrity"};
    MPIRPrecision precision{TestBits};
    FeatureFinderAdaptiveState state(TestBits, FeatureFinderBackend::AdaptiveReturnMap);
    SetPeriodTwo(state);
    state.Start(FeatureFinderAdaptivePass::Complete);
    // A well-formed but wrong coordinate is never accepted, corrected,
    // or rewritten in place when the file claims completion.
    mpf_set_d(state.Data.centerReal.backend(), -0.9375);
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    const auto original = ReadBytes(FeatureFinderAdaptiveCheckpointName);
    FeatureSummary feature{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{0.125}, FeatureFinderMode::Direct};
    ASSERT_FALSE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsRefined());
    ASSERT_TRUE(ReadBytes(FeatureFinderAdaptiveCheckpointName) == original);
    auto damaged = original;
    damaged[damaged.size() / 2] ^= 1;
    std::ofstream(FeatureFinderAdaptiveCheckpointName, std::ios::binary) << damaged;
    FeatureFinderCheckpointData data{};
    ASSERT_FALSE(
        FeatureFinderAdaptive::ReadAdaptiveCheckpoint(data, FeatureFinderBackend::AdaptiveReturnMap));
    ASSERT_FALSE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(ReadBytes(FeatureFinderAdaptiveCheckpointName) == damaged);
    std::filesystem::resize_file(FeatureFinderAdaptiveCheckpointName, original.size() / 2);
    ASSERT_FALSE(LoadFeatureFinderAdaptiveState(FeatureFinderBackend::AdaptiveReturnMap));

    // Invalid indices remain invalid even with a freshly calculated CRC.
    state.Data.innerIteration = 3;
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(LoadFeatureFinderAdaptiveState(FeatureFinderBackend::AdaptiveReturnMap));
}

TEST(AdaptiveNewton_ValidationResume)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_ValidationResume"};
    MPIRPrecision precision{TestBits};
    FeatureFinderAdaptiveState state(TestBits, FeatureFinderBackend::AdaptiveReturnMap);
    SetPeriodTwo(state);
    state.Start(FeatureFinderAdaptivePass::Validation);
    state.Data.innerIteration = 1;
    SetReal(state.Point.Z, -1);
    state.Point.D.Set(1);
    FeatureSummary feature{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{0.125}, FeatureFinderMode::PT};
    constexpr auto preserve = FeatureFinderCheckpointSavePolicy::PreserveExisting;
    // Immediately before and immediately after checking the boundary.
    // Equal indices must recheck the divisor without repeating the step.
    for (const uint64_t checked : {0, 1}) {
        state.CheckedThrough = checked;
        WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
        ASSERT_TRUE(RefineTwo(feature, preserve));
        const auto &stats = *feature.GetAdaptiveStats();
        ASSERT_EQ(stats.ResumedAt, 1u);
        ASSERT_EQ(stats.MainPasses, 0u);
        ASSERT_EQ(stats.ValidationSteps, 1u);
        ASSERT_EQ(stats.CheckedDivisors, 1u);
    }
    // A valid endpoint without the earlier proper-divisor check must
    // never publish when resumed after that boundary.
    state.Data.innerIteration = 2;
    state.Point.Z.Set(0);
    SetReal(state.Point.D, -1);
    state.Point.Q.Set(2);
    state.CheckedThrough = 0;
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(RefineTwo(feature, preserve));
    ASSERT_FALSE(feature.IsAdaptive());
    state.CheckedThrough = 2;
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(LoadFeatureFinderAdaptiveState(FeatureFinderBackend::AdaptiveReturnMap));
}

TEST(AdaptiveNewton_MenuAndResume)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_MenuAndResume"};
    MPIRPrecision precision{TestBits};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    std::ofstream("nr_checkpoint.txt") << "ordinary untouched";
    Fractal camera(96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    MenuState menu(camera);
    constexpr auto resume = Rule::EnableIfFeatureFinderCheckpointExists;
    ASSERT_TRUE(menu.IsEnabled(resume));
    camera.SetFeatureFinderBackend(FeatureFinderBackend::AdaptiveReturnMap);
    ASSERT_FALSE(menu.IsEnabled(resume));
    ASSERT_FALSE(camera.ResumeFeatureFinderFromCheckpoint());
    FeatureFinderAdaptiveState state(TestBits, FeatureFinderBackend::AdaptiveReturnMap);
    SetPeriodTwo(state);
    state.Start(FeatureFinderAdaptivePass::Complete);
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    const auto original = ReadBytes(FeatureFinderAdaptiveCheckpointName);
    ASSERT_TRUE(menu.IsEnabled(resume));
    ASSERT_TRUE(camera.ResumeFeatureFinderFromCheckpoint());
    const auto facts = camera.CaptureRenderFacts(camera.GetPtz(), camera.GetRenderAlgorithm());
    ASSERT_TRUE(facts.LastAdaptiveFeatureFinder.has_value());
    ASSERT_EQ(facts.LastAdaptiveFeatureFinder->ValidationSteps, 2u);
    ASSERT_EQ(facts.LastAdaptiveFeatureFinder->MainPasses, 0u);
    ASSERT_TRUE(ReadBytes(FeatureFinderAdaptiveCheckpointName) == original);
    ASSERT_TRUE(ReadBytes("nr_checkpoint.txt") == "ordinary untouched");
    // Rejected navigation must restore the iteration limit and view.
    const auto center = camera.GetPtz();
    camera.SetNumIterations<uint32_t>(2048);
    mpf_set_d(state.Data.centerReal.backend(), -0.9375);
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(camera.ResumeFeatureFinderFromCheckpoint());
    ASSERT_EQ(camera.GetNumIterations<uint32_t>(), 2048u);
    ASSERT_TRUE(camera.GetPtz().GetPtX() == center.GetPtX());
    ASSERT_TRUE(camera.GetPtz().GetPtY() == center.GetPtY());
    ASSERT_TRUE(camera.GetPtz().GetZoomFactor() == center.GetZoomFactor());
    DeleteFeatureFinderCheckpoint();
    camera.SetFeatureFinderBackend(FeatureFinderBackend::Auto);
    ASSERT_FALSE(menu.IsEnabled(resume));
    camera.SetFeatureFinderBackend(FeatureFinderBackend::AdaptiveReturnMap);
    ASSERT_TRUE(menu.IsEnabled(resume));
}

TEST(AdaptiveNewton_RejectsSingularAndOutside)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_RejectsSingularAndOutside"};
    MPIRPrecision precision{TestBits};
    for (double seed : {-0.5, -0.875}) {
        HighPrecision x{seed}, y{0}, radius{0.03125};
        FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
        feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -5, TestBits);
        const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
        ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
            feature,
            FeatureFinderBackend::AdaptiveReturnMap,
            false,
            FeatureFinderCheckpointSavePolicy::PreserveExisting));
        ASSERT_FALSE(feature.IsRefined() || feature.IsAdaptive());
        ASSERT_TRUE(feature.GetFoundX() == x && feature.GetFoundY() == y);
    }
}

// Observe a negative component with significant bits below binary64
// and a second component in another limb. A batch boundary must change
// neither wide state nor HDR curvature in the matching ordinary engine.
TEST(AdaptiveNewton_CpuStages)
{
    Platform::TaskWorkers workers;
    ScopedMpirTemporaries<mpf_complex, 5> values(TestBits);
    auto &[c, z, d, checkZ, checkD] = values.Operands();
    constexpr uint32_t length = 47;
    std::array<HpShark::FeatureFinderObservation, length> rows{};
    for (const bool parallel : {false, true}) {
        mpf_set_ui(c.im, 1);
        mpf_div_2exp(c.im, c.im, 60);
        mpf_set_d(c.re, 0.5);
        mpf_add(c.re, c.re, c.im);
        mpf_neg(c.re, c.re);
        mpf_div_2exp(c.im, c.im, 5);
        HDRFloat<double> qx{23.0}, qy{42.0}, checkX{}, checkY{};
        const auto advance = [&](uint64_t start, uint64_t end, uint32_t first) {
            return EvaluateObservedFeatureFinderOrbit(workers,
                                                      parallel,
                                                      c,
                                                      end,
                                                      z,
                                                      d,
                                                      qx,
                                                      qy,
                                                      TestBits,
                                                      TestBits,
                                                      start,
                                                      {rows.data(), first, -53});
        };
        mpf_set_ui(z.re, 91);
        mpf_set_ui(d.im, 112);
        ASSERT_EQ(advance(0, 1, 1), 1u);
        constexpr uint64_t top = uint64_t{1} << 63;
        ASSERT_EQ(rows.front().X.Leading, top + 16);
        ASSERT_EQ(rows.front().X.Exponent, 0);
        ASSERT_EQ(rows.front().Y.Leading, top);
        ASSERT_EQ(rows.front().Y.Exponent, -64);
        ASSERT_EQ(advance(1, length, length), length);
        const auto backend = parallel ? FeatureFinderBackend::CpuMT : FeatureFinderBackend::CpuST;
        ASSERT_EQ(EvaluateCriticalOrbitAndDerivs(backend,
                                                 c,
                                                 length,
                                                 checkZ,
                                                 checkD,
                                                 checkX,
                                                 checkY,
                                                 TestBits,
                                                 TestBits,
                                                 0,
                                                 nullptr,
                                                 nullptr),
                  length);
        ASSERT_TRUE(!mpf_cmp(z.re, checkZ.re) && !mpf_cmp(z.im, checkZ.im));
        ASSERT_TRUE(!mpf_cmp(d.re, checkD.re) && !mpf_cmp(d.im, checkD.im));
        ASSERT_EQ(qx.getMantissa(), checkX.getMantissa());
        ASSERT_EQ(qx.getExp(), checkX.getExp());
        ASSERT_EQ(qy.getMantissa(), checkY.getMantissa());
        ASSERT_EQ(qy.getExp(), checkY.getExp());

        // First is relative to the new batch. Ignore the return at
        // absolute index four, then stop exactly at index six.
        mpf_set_si(c.re, -1);
        mpf_set_ui(c.im, 0);
        ASSERT_EQ(advance(0, length, 1), 2u);
        ASSERT_EQ(advance(2, length, 3), 6u);
        ASSERT_TRUE(!rows[3].X.Leading && !rows[3].Y.Leading);
    }
}

void
CheckGpuObservation(HpShark::OrbitProduct engine)
{
    constexpr uint32_t active = 384;
    constexpr uint32_t width = active * 32;
    ScopedMpirTemporaries<mpf_complex, 3> values(width);
    auto &[c, z, d] = values.Operands();
    mpf_set_si(c.re, -1);
    HDRFloat<double> qx{}, qy{};
    HpShark::FeatureFinderEndpoint point{z.re, z.im, d.re, d.im, qx, qy};
    HpShark::FeatureFinderAdaptiveSession<HpShark::SharkParamsFeatureFinder2> session(
        c.re, c.im, active, 128, engine);
    ASSERT_TRUE(session.Product() == engine);
    std::vector<HpShark::FeatureFinderObservation> rows(8);
    mpf_set_ui(z.re, 123); // A fresh start ignores all three components.
    mpf_set_ui(d.re, 234);
    qx = HDRFloat<double>{345.0};
    session.Restore(0, point);
    ASSERT_EQ(session.Advance(8, 1, -53, rows.data()), 2u);
    ASSERT_TRUE(rows.front().X.Leading && rows.front().Dx.Leading);
    ASSERT_FALSE(rows[1].X.Leading || rows[1].Y.Leading);
    session.Download(point);
    ASSERT_TRUE(!mpf_sgn(z.re) && !mpf_sgn(z.im));
    ASSERT_TRUE(mpf_cmp_si(d.re, -1) == 0 && !mpf_sgn(d.im));
    ASSERT_EQ(std::ldexp(qx.getMantissa(), qx.getExp()), 2.0);
    // Deliberately disturb device state then restore from the endpoint.
    ASSERT_EQ(session.Advance(1, 2, -53, rows.data()), 1u);
    session.Restore(2, point);
    ASSERT_EQ(session.Advance(8, 1, -53, rows.data()), 2u);
    session.Download(point);
    ASSERT_TRUE(!mpf_sgn(z.re) && !mpf_sgn(z.im));
    ASSERT_TRUE(mpf_cmp_si(d.re, -1) == 0 && !mpf_sgn(d.im));
    ASSERT_EQ(std::ldexp(qx.getMantissa(), qx.getExp()), -2.0);
    // An uninterrupted resident run and a split run agree at Z4.
    session.Restore(0, point);
    ASSERT_EQ(session.Advance(4, 5, -53, rows.data()), 4u);
    session.Download(point);
    ASSERT_EQ(std::ldexp(qx.getMantissa(), qx.getExp()), -2.0);

    // A complex handoff with six nonzero fields catches stale rows and
    // order/sign errors hidden by a real period-two orbit.
    mpf_set_d(z.re, 0.5);
    mpf_set_d(z.im, -0.25);
    mpf_set_d(d.re, 1.25);
    mpf_set_d(d.im, -0.5);
    qx = HDRFloat<double>{0.125};
    qy = HDRFloat<double>{0.25};
    session.Restore(7, point);
    ASSERT_EQ(session.Advance(1, 1, -53, rows.data()), 1u);
    session.Download(point);
    ASSERT_TRUE(!mpf_cmp_d(z.re, -0.8125) && !mpf_cmp_d(z.im, -0.25));
    ASSERT_TRUE(!mpf_cmp_d(d.re, 2.0) && !mpf_cmp_d(d.im, -1.125));
    ASSERT_EQ(std::ldexp(qx.getMantissa(), qx.getExp()), 2.875);
    ASSERT_EQ(std::ldexp(qy.getMantissa(), qy.getExp()), -2.3125);
    ASSERT_TRUE(rows[0].X.Leading && rows[0].Y.Leading && rows[0].Dx.Leading && rows[0].Dy.Leading);

    // With z = 1/2 + 2^-60 and c = -1 the next absolute value is
    // 3/4 - 2^-60 - 2^-120. Even the last term changes the 64th bit.
    mpf_set_ui(z.im, 1);
    mpf_div_2exp(z.im, z.im, 60);
    mpf_set_d(z.re, 0.5);
    mpf_add(z.re, z.re, z.im);
    mpf_set_ui(z.im, 0);
    session.Restore(8, point);
    ASSERT_EQ(session.Advance(1, 1, -53, rows.data()), 1u);
    ASSERT_EQ(rows[0].X.Leading, (uint64_t{3} << 62) - 17);
    ASSERT_EQ(rows[0].X.Exponent, 0);
}

void
CheckGpuDirect()
{
    CheckGpuObservation(HpShark::OrbitProduct::Complete);
}
void
CheckGpuNtt()
{
    CheckGpuObservation(HpShark::OrbitProduct::Transform);
}

void
CheckNttSolve()
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_NttSolve"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    // Even the one-step suffix and guarded rescan must use the selected
    // product, resuming only from the matching per-engine checkpoint.
    constexpr auto choice = FeatureFinderBackend::AdaptiveGpuNtt;
    constexpr uint32_t bits = 6144 * 32;
    MPIRPrecision precision{bits};
    FeatureFinderAdaptiveState state(bits, choice);
    SetPeriodTwo(state);
    state.Data.innerIteration = 1;
    SetReal(state.Point.Z, -1);
    state.Point.D.Set(1);
    WriteFeatureFinderAdaptiveState(state, FeatureFinderCheckpointSavePolicy::Save);
    HighPrecision x{-1}, y{0}, radius{0.125};
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -3, bits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, choice, true, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    const auto &stats = *feature.GetAdaptiveStats();
    ASSERT_EQ(stats.ResumedAt, 1u);
    ASSERT_EQ(stats.NttSteps, 3u);
    ASSERT_EQ(stats.ValidationSteps, 2u);
    ASSERT_EQ(stats.Updates(), stats.NttSteps);
    ASSERT_TRUE(feature.GetFoundX() == x && feature.GetFoundY() == y);
}

const bool nttSolve =
    TestFramework::RegisterCase("AdaptiveNewton_NttSolve", CheckNttSolve, true, "", false);
const bool gpuDirect =
    TestFramework::RegisterCase("AdaptiveNewton_GpuDirect", CheckGpuDirect, true, "", false);
const bool gpuNtt = TestFramework::RegisterCase("AdaptiveNewton_GpuNtt", CheckGpuNtt, true, "", false);

} // namespace

TEST(AdaptiveNewton_ManualSelection)
{
    for (const bool gpu : {false, true}) {
        for (const auto bits : {256u, 512u, 4096u, 8192u, 32'768u, 1'000'000u}) {
            ASSERT_FALSE(
                IsAdaptiveFeatureFinderBackend(SelectFeatureFinderBackend(898'520, bits, gpu, 16)));
            for (const auto &entry : FeatureFinderChoices) {
                if (!IsAdaptiveFeatureFinderBackend(entry.Backend) ||
                    entry.Backend == FeatureFinderBackend::AdaptiveReturnMap)
                    continue;
                const auto engine = FeatureFinderEngineChoice(entry.Backend);
                for (const auto span : {1u, 898'520u})
                    ASSERT_TRUE(SelectFeatureFinderAdaptiveBackend(
                                    entry.Backend, 898'520, span, bits, gpu, 16) == engine);
                ASSERT_TRUE(std::string(FeatureFinderAdaptiveCheckpointFor(entry.Backend)) !=
                            FeatureFinderAdaptiveCheckpointName);
            }
        }
    }
}

TEST(AdaptiveNewton_ProductTeam)
{
    // The solver can use idle CPU lanes sooner while preserving Auto's
    // original selection and both GPU product choices.
    const auto serial = SelectFeatureFinderBackend(452'272, 5184, true, 8);
    ASSERT_TRUE(serial == FeatureFinderBackend::CpuST);
    ASSERT_TRUE(SelectFeatureFinderAdaptiveTeam(serial, 2048, 4096, 8) == FeatureFinderBackend::CpuMT);
    ASSERT_TRUE(SelectFeatureFinderAdaptiveTeam(serial, 2047, 5184, 8) == serial);
    ASSERT_TRUE(SelectFeatureFinderAdaptiveTeam(serial, 2048, 4095, 8) == serial);
    ASSERT_TRUE(SelectFeatureFinderAdaptiveTeam(serial, 2048, 5184, 7) == serial);
    for (const auto backend : {FeatureFinderBackend::GPU,
                               FeatureFinderBackend::GpuDirect,
                               FeatureFinderBackend::GpuNtt,
                               FeatureFinderBackend::CpuMT}) {
        ASSERT_TRUE(SelectFeatureFinderAdaptiveTeam(backend, 452'272, 5184, 8) == backend);
        ASSERT_TRUE(SelectFeatureFinderAdaptiveTeam(backend, 1, 512, 1) == backend);
    }
}

TEST(AdaptiveNewton_ProductTeamResume)
{
    // The newly parallel span can begin and end at positive indices.
    // Compare a short/long/short sequence to one uninterrupted ST solve
    // at the same coordinate and slope widths, including HDR curvature.
    constexpr uint32_t width = 5184;
    constexpr uint32_t length = 2112;
    Platform::TaskWorkers workers;
    ScopedMpirTemporaries<mpf_complex, 5> values(width);
    auto &[c, z, d, checkZ, checkD] = values.Operands();
    mpf_set_d(c.re, -0.51);
    mpf_set_d(c.im, 0.112);
    std::vector<HpShark::FeatureFinderObservation> rows(length);
    for (const uint32_t slope : {width / 2, width}) {
        HDRFloat<double> qx{}, qy{}, checkX{}, checkY{};
        const auto advance = [&](uint32_t first, uint32_t end) {
            const auto backend =
                SelectFeatureFinderAdaptiveTeam(FeatureFinderBackend::CpuST, end - first, width, 8);
            ASSERT_EQ(EvaluateObservedFeatureFinderOrbit(workers,
                                                         backend == FeatureFinderBackend::CpuMT,
                                                         c,
                                                         end,
                                                         z,
                                                         d,
                                                         qx,
                                                         qy,
                                                         slope,
                                                         width,
                                                         first,
                                                         {rows.data(), length + 1, -53}),
                      end);
        };
        advance(0, 31);
        advance(31, 31 + 2048);
        advance(31 + 2048, length);
        ASSERT_EQ(EvaluateCriticalOrbitAndDerivsST(
                      c, length, checkZ, checkD, checkX, checkY, slope, width, 0, nullptr, nullptr),
                  length);
        ASSERT_EQ(mpf_cmp(z.re, checkZ.re), 0);
        ASSERT_EQ(mpf_cmp(z.im, checkZ.im), 0);
        ASSERT_EQ(mpf_cmp(d.re, checkD.re), 0);
        ASSERT_EQ(mpf_cmp(d.im, checkD.im), 0);
        ASSERT_EQ(qx.getMantissa(), checkX.getMantissa());
        ASSERT_EQ(qx.getExp(), checkX.getExp());
        ASSERT_EQ(qy.getMantissa(), checkY.getMantissa());
        ASSERT_EQ(qy.getExp(), checkY.getExp());
    }
}

// Opt in to one backend per process so that baseline and candidate executables
// can alternate on exactly the same dyadic seed. Exclude setup and file reads.
// Every solve includes its own final check and sees an empty checkpoint directory.
TEST(AdaptiveNewton_RefinementStudy)
{
    const auto mode = Platform::EnvironmentVariable("FS_NEWTON_BENCHMARK");
    if (!mode)
        return;
    ASSERT_TRUE(*mode == "adaptive" || *mode == "auto");
    const auto backend =
        *mode == "adaptive" ? FeatureFinderBackend::AdaptiveReturnMap : FeatureFinderBackend::Auto;
    const bool gpu = TestFramework::CurrentOptions().UseGpu;
    const auto input = Platform::EnvironmentVariable("FS_NEWTON_SEED");
    const auto source = input ? std::filesystem::absolute(*input) : std::filesystem::path{};
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_RefinementStudy"};
    const auto solve = [&](FeatureSummary &feature) {
        const auto &candidate = *feature.GetCandidate();
        ASSERT_FALSE(std::filesystem::exists(FeatureFinderAdaptiveCheckpointName));
        ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
        const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
        const auto start = std::chrono::steady_clock::now();
        const bool success = finder.RefinePeriodicPoint_HighPrecision(
            feature, backend, gpu, FeatureFinderCheckpointSavePolicy::PreserveExisting);
        const auto duration = std::chrono::steady_clock::now() - start;
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Newton study backend=" << *mode << " period=" << candidate.period
            << " bits=" << candidate.mpfPrecBits << " gpuAllowed=" << gpu
            << " totalUs=" << std::chrono::duration_cast<std::chrono::microseconds>(duration).count()
            << " success=" << success;
        ASSERT_TRUE(success && feature.IsRefined());
        ASSERT_EQ(feature.GetPeriod(), candidate.period);
        ASSERT_EQ(feature.IsAdaptive(), backend == FeatureFinderBackend::AdaptiveReturnMap);
        if (const auto &stats = feature.GetAdaptiveStats()) {
            ASSERT_EQ(stats->ResumedAt, 0u);
            ASSERT_TRUE(stats->MainPasses && stats->ValidationSteps >= candidate.period);
        }
    };
    if (input) {
        // The reader verifies the checksum on a private copy. Only the original
        // seed and search parameters survive, never the checkpoint's refined c.
        ASSERT_TRUE(std::filesystem::copy_file(source, FeatureFinderAdaptiveCheckpointName));
        FeatureFinderCheckpointData seed{};
        ASSERT_TRUE(FeatureFinderAdaptive::ReadAdaptiveCheckpoint(
            seed, FeatureFinderBackend::AdaptiveReturnMap));
        ASSERT_TRUE(std::filesystem::remove(FeatureFinderAdaptiveCheckpointName));
        MPIRPrecision precision{seed.coordBits};
        FeatureSummary feature{
            seed.seedReal, seed.seedImag, seed.intrinsicRadius, FeatureFinderMode::PT};
        const auto initialize = [&](FeatureSummary &target) {
            target.SetCandidate(seed.seedReal,
                                seed.seedImag,
                                seed.period,
                                HDRFloat<double>{},
                                seed.sqrRadius,
                                seed.scaleExp2,
                                seed.coordBits);
            target.SetNumIterationsAtFind(seed.numIterationsAtFind);
        };
        initialize(feature);
        solve(feature);
        if (backend == FeatureFinderBackend::AdaptiveReturnMap &&
            Platform::EnvironmentVariable("FS_NEWTON_VERIFY_SEED")) {
            // Independent correctness runs only. Compare against a fresh
            // CPU Auto solve, never the answer embedded in the seed file.
            FeatureSummary direct{
                seed.seedReal, seed.seedImag, seed.intrinsicRadius, FeatureFinderMode::PT};
            initialize(direct);
            const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
            ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
                direct,
                FeatureFinderBackend::Auto,
                false,
                FeatureFinderCheckpointSavePolicy::PreserveExisting));
            ScopedMpirTemporaries<mpf_complex, 3> points(seed.coordBits);
            auto &[result, reference, initial] = points.Operands();
            mpf_set(result.re, feature.GetFoundX().backend());
            mpf_set(result.im, feature.GetFoundY().backend());
            mpf_set(reference.re, direct.GetFoundX().backend());
            mpf_set(reference.im, direct.GetFoundY().backend());
            mpf_set(initial.re, seed.seedReal.backend());
            mpf_set(initial.im, seed.seedImag.backend());
            ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(result,
                                                                     reference,
                                                                     initial,
                                                                     seed.period,
                                                                     seed.coordBits,
                                                                     seed.sqrRadius.backend(),
                                                                     nullptr) ==
                        FeatureFinderCertificate::Certificate::Verified);
        }
        return;
    }
    // The same fixtures have independent root checks in the correctness tests.
    const auto preset = [&](size_t view, mp_bitcnt_t bits, uint64_t period, int scale) {
        MPIRPrecision precision{bits};
        const auto [x, y] = ReturnCenter(view, bits, period);
        HighPrecision radius{1};
        mpf_div_2exp(radius.backend(), radius.backend(), -scale);
        FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
        feature.SetCandidate(x, y, period, HDRFloat<double>{}, radius * radius, scale, bits);
        solve(feature);
    };
    preset(15, TestBits, View15TailProbe, -300);
    preset(28, TestBits, 56 * 16'045, -169);
    preset(32, 17'664, 35'452, -16'720);
}

TEST(AdaptiveNewton_View28)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_View28"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    DeleteFeatureFinderCheckpoint();
    constexpr mp_bitcnt_t bits = 512;
    constexpr uint64_t block = 16'045;
    constexpr uint64_t period = 56 * block;
    constexpr int scale = -169;
    MPIRPrecision restore{bits};
    const auto [x, y] = ReturnCenter(28, bits, period);
    HighPrecision radius{1};
    mpf_div_2exp(radius.backend(), radius.backend(), -scale);
    const auto squared = radius * radius;
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary direct{x, y, radius, FeatureFinderMode::PT};
    FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
    for (auto *target : {&direct, &feature})
        target->SetCandidate(x, y, period, HDRFloat<double>{}, squared, scale, bits);

    // A fresh CPU Auto solve and the experimental solve share neither an
    // orbit nor a checkpoint. Both answers must enclose the same root.
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(feature,
                                                         FeatureFinderBackend::AdaptiveReturnMap,
                                                         false,
                                                         FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined() && feature.IsAdaptive());
    const auto &stats = *feature.GetAdaptiveStats();
    ASSERT_EQ(stats.GoalBits, bits);
    ASSERT_TRUE(stats.MainPasses && stats.ValidationPasses && stats.CheckedDivisors);
    ASSERT_TRUE(stats.LongestBlock >= block && stats.Jumps > 0);
    ASSERT_TRUE(stats.ValidationSteps >= period);
    ASSERT_EQ(stats.Updates(), stats.CpuSteps);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
    ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
    ASSERT_TRUE(stats.Skipped > period);
    ASSERT_TRUE(stats.ShiftedJumps && stats.HalleySteps);
    ASSERT_TRUE(stats.CpuSteps - stats.ValidationSteps < period * stats.MainPasses);
    FeatureFinderCheckpointData stored{};
    ASSERT_TRUE(
        FeatureFinderAdaptive::ReadAdaptiveCheckpoint(stored, FeatureFinderBackend::AdaptiveReturnMap));
    ASSERT_TRUE(stored.phase == FeatureFinderCheckpointPhase::Complete && !stored.innerIteration);
    ASSERT_EQ(stored.iteration, stats.HalleySteps + stats.NewtonSteps);
    DeleteFeatureFinderCheckpoint();
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        direct, FeatureFinderBackend::Auto, false, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_FALSE(direct.IsAdaptive());

    ScopedMpirTemporaries<mpf_complex, 3> points(bits);
    auto &[candidate, reference, seed] = points.Operands();
    mpf_set(candidate.re, feature.GetFoundX().backend());
    mpf_set(candidate.im, feature.GetFoundY().backend());
    mpf_set(reference.re, direct.GetFoundX().backend());
    mpf_set(reference.im, direct.GetFoundY().backend());
    mpf_set(seed.re, x.backend());
    mpf_set(seed.im, y.backend());
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(
                    candidate, reference, seed, period, bits, squared.backend(), nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
    // The checkpoint carries the original MPIR dyadics including guard limbs.
    ASSERT_TRUE(stored.centerReal == feature.GetFoundX() && stored.centerImag == feature.GetFoundY());
    mpf_set(candidate.re, stored.centerReal.backend());
    mpf_set(candidate.im, stored.centerImag.backend());
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRefinement(
                    candidate,
                    seed,
                    period,
                    bits,
                    squared.backend(),
                    FeatureFinderCertificate::Isolation::RecoveredRoot,
                    nullptr) == FeatureFinderCertificate::Certificate::Verified);
}

TEST(AdaptiveNewton_NonDivisor)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_NonDivisor"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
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

    constexpr auto preserve = FeatureFinderCheckpointSavePolicy::PreserveExisting;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::AdaptiveReturnMap, false, preserve));
    ASSERT_TRUE(feature.IsAdaptive());
    const auto &stats = *feature.GetAdaptiveStats();
    ASSERT_TRUE(stats.ValidationSteps >= period);
    ASSERT_EQ(stats.Updates(), stats.CpuSteps);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
    ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
    ASSERT_TRUE(stats.Jumps > 0 && stats.LongestBlock >= block && stats.PeakBytes > 0);
    // This seed can converge in one correction. Cross-parameter use
    // is covered independently by the multi-correction View 28 solve.
    ASSERT_TRUE(stats.Skipped >= 50 * block);
    ASSERT_TRUE(stats.CpuSteps - stats.ValidationSteps < period);
    ASSERT_FALSE(std::filesystem::exists(FeatureFinderAdaptiveCheckpointName));

    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(direct, FeatureFinderBackend::Auto, false, preserve));
    ASSERT_FALSE(direct.IsAdaptive());
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    ScopedMpirTemporaries<mpf_complex, 3> points(bits);
    auto &[candidate, reference, seed] = points.Operands();
    mpf_set(candidate.re, feature.GetFoundX().backend());
    mpf_set(candidate.im, feature.GetFoundY().backend());
    mpf_set(reference.re, direct.GetFoundX().backend());
    mpf_set(reference.im, direct.GetFoundY().backend());
    mpf_set(seed.re, x.backend());
    mpf_set(seed.im, y.backend());
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(
                    candidate, reference, seed, period, bits, squared.backend(), nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
}

namespace {

// Only the prefix with the delayed-amplification example. Its center
// lies between 2^-16727 and 2^-16726 from the preset (integer replay).
// Check the *solver* against Auto at the same target. No rendering or
// timing of the 22-million-step reference orbit is involved.
void
CheckAdaptiveFeatureFinderView32()
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_View32Prefix"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    DeleteFeatureFinderCheckpoint();
    constexpr mp_bitcnt_t bits = 17'664;
    constexpr uint64_t period = 35'452;
    constexpr int scale = -16'720;
    MPIRPrecision precision{bits};
    const auto [x, y] = ReturnCenter(32, bits, period);
    HighPrecision radius{1};
    mpf_div_2exp(radius.backend(), radius.backend(), -scale);
    const auto squared = radius * radius;
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    FeatureSummary direct{x, y, radius, FeatureFinderMode::Direct};
    for (auto *target : {&direct, &feature})
        target->SetCandidate(x, y, period, HDRFloat<double>{}, squared, scale, bits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    constexpr auto preserve = FeatureFinderCheckpointSavePolicy::PreserveExisting;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::AdaptiveReturnMap, true, preserve));
    const auto &stats = *feature.GetAdaptiveStats();
    ASSERT_TRUE(stats.DirectSteps + stats.NttSteps > 0);
    ASSERT_TRUE(stats.ValidationSteps >= period && stats.CheckedDivisors > 0);
    ASSERT_TRUE(stats.Levels >= 2);
    // The delayed-amplification block at 17726 advances to 26587.
    // Give credit only for retained jumps and count every real update.
    constexpr uint64_t block = 8861;
    ASSERT_TRUE(stats.Skipped >= block && stats.LongestBlock >= block);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
    ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
    ASSERT_TRUE(stats.Updates() < 2 * period);
    // A scalar fit here needs at most twelve complex products per
    // training step through degree five, including its base recurrence.
    ASSERT_TRUE(stats.TrainingSteps && stats.TrainingProducts <= 12 * stats.TrainingSteps);
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(direct, FeatureFinderBackend::Auto, true, preserve));
    ScopedMpirTemporaries<mpf_complex, 3> points(bits);
    auto &[candidate, reference, seed] = points.Operands();
    mpf_set(candidate.re, feature.GetFoundX().backend());
    mpf_set(candidate.im, feature.GetFoundY().backend());
    mpf_set(reference.re, direct.GetFoundX().backend());
    mpf_set(reference.im, direct.GetFoundY().backend());
    mpf_set(seed.re, x.backend());
    mpf_set(seed.im, y.backend());
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(
                    candidate, reference, seed, period, bits, squared.backend(), nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
}

const bool adaptiveFeatureFinderView32 = TestFramework::RegisterCase(
    "AdaptiveNewton_View32Prefix", CheckAdaptiveFeatureFinderView32, true, "", false);

} // namespace

TEST(AdaptiveNewton_LeastPeriodAndCheckpoint)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_LeastPeriodAndCheckpoint"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    DeleteFeatureFinderCheckpoint();
    constexpr mp_bitcnt_t bits = 512;
    MPIRPrecision precision{bits};
    const HighPrecision seed{-1}, zero{0}, radius{"0.125"};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::Direct};
    const auto stage = [&](uint64_t period) {
        feature.SetCandidate(seed, zero, period, HDRFloat<double>{}, radius * radius, -3, bits);
        ASSERT_FALSE(feature.IsAdaptive());
    };
    constexpr auto manual = FeatureFinderBackend::AdaptiveReturnMap;
    stage(2);
    // A short period needs no return map. It still receives the guarded scan.
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, true, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsAdaptive());
    ASSERT_EQ(feature.GetAdaptiveStats()->Jumps, 0u);
    ASSERT_EQ(feature.GetAdaptiveStats()->ValidationSteps, 2u);
    FeatureFinderCheckpointData data{};
    ASSERT_TRUE(
        FeatureFinderAdaptive::ReadAdaptiveCheckpoint(data, FeatureFinderBackend::AdaptiveReturnMap));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(data.innerIteration, 0u);
    ASSERT_TRUE(data.diag.activePrecisionBits > bits);
    stage(2);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsAdaptive());
    ASSERT_EQ(feature.GetAdaptiveStats()->MainPasses, 0u);
    ASSERT_EQ(feature.GetAdaptiveStats()->ValidationSteps, 2u);
    feature.ClearCandidate();
    ASSERT_FALSE(feature.IsAdaptive());
    DeleteFeatureFinderCheckpoint();

    // F4(-1) vanishes but the least period is two. A previous numerical
    // refinement, even a completed file, must not bypass divisor exclusion.
    stage(4);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::CpuST, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsAdaptive());
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(data));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Complete && data.period == 4);
    DeleteFeatureFinderCheckpoint();
    stage(4);
    ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsRefined() || feature.IsAdaptive());
    ASSERT_TRUE(
        FeatureFinderAdaptive::ReadAdaptiveCheckpoint(data, FeatureFinderBackend::AdaptiveReturnMap));
    ASSERT_TRUE(data.phase != FeatureFinderCheckpointPhase::Complete);
    DeleteFeatureFinderCheckpoint();
}

TEST(AdaptiveNewton_Cancellation)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_Cancellation"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    DeleteFeatureFinderCheckpoint();
    MPIRPrecision precision{512};
    const HighPrecision x{-1}, y{0}, radius{1};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, 0, 512);
    AbortMonitor monitor{false};
    monitor.SetStopCalculating(true);
    const bool accepted =
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::AdaptiveReturnMap,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::Save);
    monitor.ResetStopCalculating();
    ASSERT_FALSE(accepted || feature.IsRefined() || feature.IsAdaptive());
    ASSERT_FALSE(std::filesystem::exists(FeatureFinderAdaptiveCheckpointName));
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
}

TEST(AdaptiveNewton_PresentedStatistics)
{
    RenderTests::ScopedDirectory scratch{"AdaptiveNewton_PresentedStatistics"};
    std::filesystem::remove(FeatureFinderAdaptiveCheckpointName);
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetFeatureFinderBackend(FeatureFinderBackend::AdaptiveReturnMap);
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
        return camera.ZoomToFoundFeature(
            feature, nullptr, FeatureFinderCheckpointSavePolicy::PreserveExisting);
    };
    ASSERT_FALSE(snapshot().Facts.LastAdaptiveFeatureFinder.has_value());
    ASSERT_FALSE(polish());
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -3, 512);
    ASSERT_TRUE(polish());
    const auto frame = snapshot();
    ASSERT_TRUE(frame.Facts.LastAdaptiveFeatureFinder.has_value());
    feature.SetCandidate(seed, zero, 4, HDRFloat<double>{}, radius * radius, -3, 512);
    ASSERT_FALSE(polish());
    ASSERT_FALSE(snapshot().Facts.LastAdaptiveFeatureFinder.has_value());
    // Formatting the original frame must not consult the current solver.
    const auto report = Fractal::FormatRenderDetails(frame, false, false);
    ASSERT_TRUE(report.Rendering.contains("Newton fits = "));
    ASSERT_FALSE(report.Reference.contains("Newton fits = "));
    const auto &summary = report.Body;
    ASSERT_TRUE(summary.contains("Last Newton result = Adaptive,"));
    ASSERT_TRUE(summary.contains("Newton fits = "));
    ASSERT_TRUE(summary.contains("period 2, guarded numerical check, 512-bit target"));
}

} // namespace FractalShark::Tests
