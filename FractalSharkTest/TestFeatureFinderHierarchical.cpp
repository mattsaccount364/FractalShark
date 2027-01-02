#include "TestFramework.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalTrajectory.h"
#include "FeatureFinder/FeatureFinder.h"
#include "FeatureFinder/FeatureSummary.h"
#include "FeatureFinderCertificate.h"
#include "FeatureFinderObservations.h"
#include "FeatureFinderPolynomialFit.h"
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
#include <cuda_runtime_api.h>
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

// Uncertainty in a higher derivative must not contaminate a lower order.
TEST(HierarchicalNewton_TriangularErrorTransport)
{
    const auto unit = ReturnMapErrorBound::PowerOfTwo(0);
    const auto large = ReturnMapErrorBound::PowerOfTwo(10'000);
    for (int64_t scale : {-12000, -64, 0, 64}) {
        FeatureFinderDerivativeBounds radii{};
        radii.ChargePrefixes(FeatureFinderDerivativeBounds{{}, {}, large}.PrefixWeights(scale), scale);
        ASSERT_TRUE(radii.Z.IsZero() && radii.D.IsZero());
        ASSERT_FALSE(ReturnMapErrorBound::Less(radii.Q, large));
        radii.ChargePrefixes(FeatureFinderDerivativeBounds{{}, unit, {}}.PrefixWeights(scale), scale);
        ASSERT_TRUE(radii.Z.IsZero());
        ASSERT_FALSE(ReturnMapErrorBound::Less(radii.D, unit));
    }
}

// A small dyadic polynomial exactly separates true second derivatives
// from divided Taylor coefficients. Its parameter derivative is nonzero
// even at a zero entrance.
TEST(HierarchicalNewton_MixedDerivativePolynomial)
{
    FeatureFinderHierarchicalStats stats{};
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

// A different association of high-precision products can change low
// words. Subtract at the wider width and include subtraction roundoff
// in the independent comparison. An infinite error cannot pass.
void
CheckPolynomialOverlap(const FeatureFinderComplexDisk &actual, const FeatureFinderComplexDisk &reference)
{
    FeatureFinderComplexDisk difference(std::max(actual.Center.Bits(), reference.Center.Bits()) +
                                        GMP_NUMB_BITS);
    FeatureFinderDerivativeMath::Difference(difference, actual, reference);
    ASSERT_TRUE(difference.Error.IsFinite());
    ASSERT_FALSE(ReturnMapErrorBound::Less(difference.Error, ReturnMapMagnitude(difference.Center)));
}

// For the streaming fitter a snapshot must duplicate the separate MPIR
// words. Piece boundaries permit another ordering, with explicit disks.
// After three squarings the sole degree-eight contribution is (t+b)^8.
// Add it back to the seven-diagonal fit and compare all three components
// to direct jet iteration, which still charges individual MPIR operations.
// A non-dyadic input represented on a wider grid exercises clipping at the
// scalar replay and descending diagonal widths. No fit tolerance is used.
TEST(HierarchicalNewton_HostDiagonalRounding)
{
    constexpr uint32_t bits = 2'048;
    constexpr size_t degree = 7;
    FeatureFinderDerivativeMath math(bits);
    FeatureFinderJet c(bits), b(bits), t(bits), parameter(bits), base(bits), direct(bits), sum(bits),
        temp(bits), power(bits), approx(bits), restored(bits);
    c.Zero();
    b.Zero();
    t.Zero();
    const auto ratio = [](mpf_ptr out, long numerator, unsigned long denominator) {
        mpf_set_si(out, numerator);
        mpf_div_ui(out, out, denominator);
    };
    ratio(c.Z.Center.Real(), -5, 11);
    ratio(c.Z.Center.Imag(), 3, 17);
    ratio(b.Z.Center.Real(), 1, 19);
    ratio(b.Z.Center.Imag(), -1, 13);
    b.D.Set(1);
    ratio(t.Z.Center.Real(), -1, 23);
    ratio(t.Z.Center.Imag(), 1, 29);
    ratio(t.D.Center.Imag(), -2, 7);
    ratio(t.Q.Center.Real(), 11, 13);
    FeatureFinderDerivativeMath::Add(parameter, c, b);
    FeatureFinderDerivativeMath::Add(sum, t, b);
    FeatureFinderDerivativeMath::Add(direct, parameter, t);
    base.Assign(c);
    power.Assign(sum);
    for (int j = 0; j < 3; ++j) {
        math.Multiply(temp, direct, direct);
        FeatureFinderDerivativeMath::Add(direct, temp, parameter);
        math.Multiply(temp, base, base);
        FeatureFinderDerivativeMath::Add(base, temp, c);
        math.Multiply(temp, power, power);
        power.Assign(temp);
    }
    for (const uint32_t width : {64u, 320u, 1'280u}) {
        FeatureFinderHierarchicalStats work{};
        FeatureFinderDerivativePolynomial fit(
            bits, width, FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter);
        ASSERT_TRUE(fit.Train(c.Z, 4, degree, false, {}, nullptr, work));
        fit.Evaluate(base, t, b, degree, approx, work);
        FeatureFinderDerivativeMath::Add(restored, approx, power);
        CheckPolynomialOverlap(restored.Z, direct.Z);
        CheckPolynomialOverlap(restored.D, direct.D);
        CheckPolynomialOverlap(restored.Q, direct.Q);
        // Exclude a vacuous enclosure even at the minimum supported grid.
        ASSERT_TRUE(ReturnMapErrorBound::Less(restored.Q.Error, ReturnMapErrorBound::PowerOfTwo(-32)));
    }
}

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
        FeatureFinderHierarchicalStats shared{};
        // Consecutive snapshots also exercise a piece just one row long.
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
                FeatureFinderHierarchicalStats separate{};
                FeatureFinderDerivativePolynomial reference(evaluationBits, width, variables);
                ASSERT_TRUE(reference.Train(parameter, sample, degree, false, {}, nullptr, separate));
                ASSERT_EQ(separate.MaxFitThreads, 1u);
                FeatureFinderJet result(evaluationBits), expected(evaluationBits);
                fit.Evaluate(base, entrance, shift, degree, result, shared);
                reference.Evaluate(base, entrance, shift, degree, expected, separate);
                if (shared.JoinProducts) {
                    CheckPolynomialOverlap(result.Z, expected.Z);
                    CheckPolynomialOverlap(result.D, expected.D);
                    CheckPolynomialOverlap(result.Q, expected.Q);
                } else {
                    same(result.Z, expected.Z);
                    same(result.D, expected.D);
                    same(result.Q, expected.Q);
                }
            }
        };
        compare(parent, length);
        for (auto &prefix : prefixes) {
            ASSERT_TRUE(prefix.Fit != nullptr);
            compare(*prefix.Fit, prefix.Length);
        }
    }
}

TEST(HierarchicalNewton_SharedPolynomialPrefixes) { CheckSharedPolynomialPrefixes(41, 3); }

TEST(HierarchicalNewton_ParallelFitParity) { CheckSharedPolynomialPrefixes(641, 4); }

// Forced execution is local to the fitter. Pinning an ordinary recurrence
// in the application does not add a second user-facing backend setting.
void
CheckFeatureFinderPieces(bool device)
{
    Platform::TaskWorkers workers;
    int cooperative = 0;
    if (device) {
        int ordinal = 0;
        ASSERT_EQ(cudaGetDevice(&ordinal), cudaSuccess);
        ASSERT_EQ(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ordinal),
                  cudaSuccess);
    }
    for (const auto variables : {FeatureFinderDerivativePolynomial::Variables::Entrance,
                                 FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter}) {
        const bool bivariate =
            variables == FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter;
        for (size_t degree = 1; degree <= FeatureFinderDerivativePolynomial::MaxDegree; ++degree) {
            // Cross both sides of the shared-memory limit, including
            // non-aligned low grids and a final partial warp tile.
            const uint32_t bits =
                device && degree == HpShark::FeatureFinderFitDigit::WideDegree && !bivariate
                    ? HpShark::FeatureFinderFitDigit::WideBits
                : device && (degree == 5 || degree == 7) ? 12'288
                : degree == 4                            ? 1'024
                                                         : 640;
            const auto wide = 2 * bits;
            const uint64_t length = bits > 4096 ? 133 : 1'031;
            FeatureFinderFitWorkspace workspace;
            workspace.Policy = device ? FeatureFinderFitWorkspace::Execution::CudaPieces
                                      : FeatureFinderFitWorkspace::Execution::CpuPieces;
            FeatureFinderHierarchicalStats work{}, control{};
            FeatureFinderComplexDisk parameter(wide);
            SetReal(parameter, -0.51);
            mpf_set_d(parameter.Center.Imag(), 0.125);
            FeatureFinderJet base(wide), t(wide), b(wide), result(wide), expected(wide);
            base.Zero();
            t.Zero();
            b.Zero();
            SetReal(base.Z, -0.25);
            SetReal(t.Z, 0.03125);
            mpf_set_d(t.Z.Center.Imag(), -0.125);
            SetReal(t.D, 0.375);
            SetReal(t.Q, -2);
            if (bivariate)
                SetReal(b.Z, -0.015625);
            b.D.Set(1);
            FeatureFinderDerivativePolynomial actual(wide, bits, variables);
            FeatureFinderDerivativePolynomial serial(wide, wide, variables);
            std::array<FeatureFinderDerivativePolynomial::Prefix, 1> split{{{length / 2, nullptr}}};
            ASSERT_TRUE(
                actual.TrainPieces(parameter, length, degree, false, split, workers, workspace, work));
            ASSERT_TRUE(split[0].Fit && work.JoinProducts);
            ASSERT_EQ(work.TrainingSteps, length - 1);
            ASSERT_EQ(work.DeviceFitRows, device ? length - 1 : 0);
            ASSERT_TRUE(device ? work.DeviceFitPieces > 1 : work.CpuFitPieces > 1);
            // The mandatory prefix splits the tree into two roots. Both
            // sides must participate, even on the widest one-variable fit.
            ASSERT_EQ(work.DeviceFitJoins, cooperative ? work.DeviceFitPieces - 2 : 0u);
            ASSERT_EQ(work.DeviceFitRounds != 0, cooperative != 0);
            ASSERT_EQ(work.FitFallbacks, 0u);
            const auto compare = [&](FeatureFinderDerivativePolynomial &fit, uint64_t count) {
                ASSERT_TRUE(serial.Train(parameter, count, degree, false, {}, nullptr, control));
                fit.Evaluate(base, t, b, degree, result, work);
                serial.Evaluate(base, t, b, degree, expected, control);
                CheckPolynomialOverlap(result.Z, expected.Z);
                CheckPolynomialOverlap(result.D, expected.D);
                CheckPolynomialOverlap(result.Q, expected.Q);
                ASSERT_TRUE(
                    ReturnMapErrorBound::Less(result.Z.Error, ReturnMapErrorBound::PowerOfTwo(-110)));
            };
            compare(*split[0].Fit, split[0].Length);
            compare(actual, length);
            ASSERT_EQ(work.ScalarRows, length - 1);
            // All diagonals have the same scalar input at a fixed grid.
            ASSERT_TRUE(
                actual.TrainPieces(parameter, length + 3, degree, false, {}, workers, workspace, work));
            ASSERT_EQ(work.SharedScalarRows, length - 1);
            ASSERT_EQ(work.ScalarRows, length + 2);
            ASSERT_EQ(work.SharedCoefficientRows, length - 1);
            ASSERT_EQ(work.TrainingSteps, length + 2);
            compare(actual, length + 3);
            if (degree == 2) {
                // A new request for an inner prefix also needs its
                // snapshot. It cannot jump over it to save arithmetic.
                split.front().Fit.reset();
                FeatureFinderHierarchicalStats nested{};
                ASSERT_TRUE(actual.TrainPieces(
                    parameter, length + 5, degree, false, split, workers, workspace, nested));
                ASSERT_EQ(nested.SharedCoefficientRows, 0u);
                ASSERT_TRUE(split.front().Fit);
                compare(*split.front().Fit, split.front().Length);
                compare(actual, length + 5);
                // The grid stays fixed when a later correction rebases.
                // Neither a new center nor a wider disk may inherit a tape.
                SetReal(parameter, -0.5);
                for (const auto radius :
                     {ReturnMapErrorBound{}, ReturnMapErrorBound::PowerOfTwo(-500)}) {
                    parameter.Error = radius;
                    FeatureFinderHierarchicalStats changed{};
                    ASSERT_TRUE(actual.TrainPieces(
                        parameter, length, degree, false, {}, workers, workspace, changed));
                    ASSERT_EQ(changed.SharedScalarRows, 0u);
                    ASSERT_EQ(changed.SharedCoefficientRows, 0u);
                    ASSERT_EQ(changed.ScalarRows, length - 1);
                    compare(actual, length);
                }
            }
        }
    }
}

TEST(HierarchicalNewton_CpuPieces) { CheckFeatureFinderPieces(false); }

TEST(HierarchicalNewton_ScalarAnchors)
{
    // Z_j(-1) alternates exactly between -1 and 0. Nonuniform cuts on
    // either side of a coefficient boundary catch index/phase mistakes.
    constexpr uint32_t bits = 1024;
    constexpr uint64_t length = 2051;
    FeatureFinderFitWorkspace workspace;
    workspace.Policy = FeatureFinderFitWorkspace::Execution::CpuPieces;
    FeatureFinderComplexDisk parameter(bits), sample(bits);
    SetReal(parameter, -1);
    for (const uint64_t index : {257, 512, 769, 1024, 1281, 1536, 1793, 2051}) {
        SetReal(sample, index % 2 ? -1 : 0);
        sample.Error = ReturnMapErrorBound::PowerOfTwo(-900);
        workspace.Record(index, sample);
        workspace.Record(index, sample);
    }
    FeatureFinderHierarchicalStats work{};
    Platform::TaskWorkers workers;
    FeatureFinderDerivativePolynomial actual(
        bits, bits, FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter);
    ASSERT_TRUE(actual.TrainPieces(parameter, length, 2, false, {}, workers, workspace, work));
    ASSERT_EQ(work.FitAnchors, 8u);
    ASSERT_EQ(work.FitFallbacks, 0u);
    ASSERT_EQ(work.ScalarRows + work.FitAnchors, length - 1);
    ASSERT_EQ(workspace.History.Size(), length);
    for (size_t i = 0; i < length; ++i) {
        const auto error = workspace.History.Load(i, sample.Center);
        ASSERT_TRUE(error.IsFinite());
        ASSERT_EQ(mpf_cmp_si(sample.Center.Real(), i % 2 ? 0 : -1), 0);
        ASSERT_EQ(mpf_sgn(sample.Center.Imag()), 0);
        if (i == 256)
            ASSERT_FALSE(ReturnMapErrorBound::Less(error, ReturnMapErrorBound::PowerOfTwo(-900)));
    }
    workspace.Clear();
    ASSERT_EQ(workspace.AnchorIndices.Size(), 0u);
    ASSERT_EQ(workspace.Bytes(), 0u);
    // Reuse the mappings for a different parameter. Neither the old
    // anchors nor the old coefficient checkpoint may survive the reset.
    SetReal(parameter, 0);
    FeatureFinderHierarchicalStats next{};
    ASSERT_TRUE(actual.TrainPieces(parameter, length, 2, false, {}, workers, workspace, next));
    ASSERT_EQ(next.SharedScalarRows, 0u);
    ASSERT_EQ(next.SharedCoefficientRows, 0u);
    ASSERT_EQ(next.FitAnchors, 0u);
    ASSERT_EQ(workspace.History.Size(), length);
    workspace.History.Load(length - 1, sample.Center);
    ASSERT_EQ(mpf_sgn(sample.Center.Real()), 0);
    ASSERT_EQ(mpf_sgn(sample.Center.Imag()), 0);
}

const bool hierarchicalDevicePieces = TestFramework::RegisterCase(
    "HierarchicalNewton_CudaPieces", [] { CheckFeatureFinderPieces(true); }, true, "", false);

// Exercise the entire stream, including a reused small prefix, an anchor
// at the buffer handoff, two gaps, a short final batch and an extension from
// the previous right endpoint. Both gaps can be shorter than a GPU window
// and still cost several worker strides. The serial control has no checkpoints.
void
CheckStreamedNewtonFit(bool withinWindow)
{
    constexpr uint32_t bits = HpShark::FeatureFinderFitDigit::MaxBits + GMP_NUMB_BITS;
    constexpr size_t degree = 2;
    constexpr uint64_t start = 257;
    constexpr uint64_t batch = 16'384;
    const uint64_t middle = start + (withinWindow ? batch / 2 : batch) + 1;
    const uint64_t boundary = start + (withinWindow ? batch : 3 * batch);
    // The anchor 128 rows before the handoff shortens the second
    // interval by a partial stride in both layouts.
    const uint64_t derived = withinWindow ? 8 + 7 : 16 + 31;
    const uint64_t replay = derived * (batch / 16);
    const uint64_t end = boundary + 359;
    const uint64_t extension = end + 300;
    constexpr auto entrance = FeatureFinderDerivativePolynomial::Variables::Entrance;
    FeatureFinderFitWorkspace workspace;
    workspace.Policy = FeatureFinderFitWorkspace::Execution::CudaPieces;
    Platform::TaskWorkers workers;
    FeatureFinderHierarchicalStats work{}, control{};
    FeatureFinderComplexDisk parameter(bits), row(bits), next(bits);
    SetReal(parameter, -0.5);
    row.Assign(parameter);
    FeatureFinderDerivativeMath math(bits);
    for (uint64_t i = 1; i <= extension; ++i) {
        if (i == start || i == middle || i == boundary - 128 || i == boundary || i == boundary + 128 ||
            i == end)
            workspace.Record(i, row);
        math.Multiply(next, row, row);
        FeatureFinderDerivativeMath::Add(row, next, parameter);
    }
    FeatureFinderDerivativePolynomial actual(bits, bits, entrance), serial(bits, bits, entrance);
    const auto extend = [&](uint64_t length) {
        ASSERT_TRUE(actual.TrainPieces(parameter, length, degree, false, {}, workers, workspace, work));
        ASSERT_EQ(workspace.FittedLength, length);
        ASSERT_EQ(work.TrainingSteps, length - 1);
        ASSERT_EQ(work.DeviceFitRows, length - 1);
        ASSERT_EQ(work.ScalarRows + work.FitAnchors, length - 1 + (length == start ? 0 : replay));
    };
    extend(start);
    ASSERT_EQ(workspace.Window.Size(), 0u);
    extend(end);
    ASSERT_EQ(workspace.Cuts.Size(), derived + 5);
    ASSERT_EQ(workspace.CutIndices.Size(), workspace.Cuts.Size());
    ASSERT_EQ(workspace.Window.Size(), end - boundary + 1);
    extend(extension);
    ASSERT_EQ(workspace.Cuts.Size(), 0u);
    ASSERT_EQ(workspace.CutIndices.Size(), 0u);
    ASSERT_EQ(workspace.Window.Size(), extension - end + 1);
    ASSERT_EQ(workspace.History.Size(), start);
    ASSERT_EQ(work.SharedCoefficientRows, start - 1 + end - 1);
    ASSERT_EQ(work.FitAnchors, derived + 6);
    ASSERT_TRUE(serial.Train(parameter, extension, degree, false, {}, nullptr, control));
    FeatureFinderJet base(bits), t(bits), b(bits), result(bits), expected(bits);
    base.Zero();
    t.Zero();
    b.Zero();
    SetReal(t.Z, 0.03125);
    t.D.Set(1);
    t.Q.Set(2);
    actual.Evaluate(base, t, b, degree, result, work);
    serial.Evaluate(base, t, b, degree, expected, control);
    CheckPolynomialOverlap(result.Z, expected.Z);
    CheckPolynomialOverlap(result.D, expected.D);
    CheckPolynomialOverlap(result.Q, expected.Q);
    workspace.Clear();
    ASSERT_EQ(workspace.Bytes(), 0u);
}

const bool streamedNewtonFit = TestFramework::RegisterCase(
    "HierarchicalNewton_StreamedFit",
    [] {
        CheckStreamedNewtonFit(false);
        CheckStreamedNewtonFit(true);
    },
    true,
    "",
    false);

TEST(HierarchicalNewton_FitFailureAndCancellation)
{
    Platform::TaskWorkers workers;
    FeatureFinderHierarchicalStats stats{};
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
    FeatureFinderHierarchicalStats shortFit{};
    ASSERT_TRUE(fit.Train(parameter, 600, 2, false, {}, &workers, shortFit));
    ASSERT_EQ(shortFit.MaxFitThreads, 1u);
    FeatureFinderJet zero(TestBits), out(TestBits);
    zero.Zero();
    ASSERT_THROWS(fit.Evaluate(zero, zero, zero, 3, out, stats), FractalSharkSeriousException);
}

TEST(HierarchicalNewton_EntrancePolynomial)
{
    // Same polynomial as above at unchanged c. The old jet supplies
    // 1 and 2 in D and Q. The missing 2*t*b contributes 1/4 to D and
    // 2 to Q, so ignoring it would invalidate both derivative disks.
    FeatureFinderHierarchicalStats stats{};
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

TEST(HierarchicalNewton_InterpolationCollisionAndRemainder)
{
    FeatureFinderHierarchicalStats stats{};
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

// A single pass can request up to 128 labels, including the critical
// entrance. The mixed term tests moving labels and second derivatives
// through the *whole* diagonal, even when most coefficients vanish.
void
CheckNewtonTableCapacity(uint32_t bits, size_t nodes)
{
    FeatureFinderHierarchicalStats stats{};
    FeatureFinderDerivativeTable table(bits);
    FeatureFinderJet node(bits), image(bits), input(bits), estimate(bits);
    node.Zero();
    input.Zero();
    for (size_t i = 0; i < nodes; ++i) {
        // Leave every label strictly inside the half-domain.
        const double label = double(i) / (4 * FeatureFinderDerivativeTable::MaxNodes);
        SetReal(node.Z, label);
        SetReal(image.Z, label * label);
        SetReal(image.D, 2 * label + 1);
        SetReal(image.Q, 2);
        ASSERT_TRUE(table.Append(node, image, stats));
    }
    if (nodes == FeatureFinderDerivativeTable::MaxNodes) {
        SetReal(node.Z, -0.125);
        ASSERT_FALSE(table.Append(node, image, stats));
    }
    ASSERT_EQ(table.Size(), nodes);
    ASSERT_EQ(stats.TableDivisions, nodes * (nodes - 1) / 2);
    SetReal(input.Z, -0.0625);
    SetReal(input.D, 0.5);
    SetReal(input.Q, -2);
    // F(t,b) = (t+b)^2+b, t(0)=-1/16, t'(0)=1/2, t''(0)=-2.
    ASSERT_TRUE(table.Evaluate(input, -6, 0, {}, estimate, stats));
    ExpectReal(estimate.Z, 1.0 / 256);
    ExpectReal(estimate.D, 13.0 / 16);
    ExpectReal(estimate.Q, 19.0 / 4);
}

TEST(HierarchicalNewton_InterpolationCapacity)
{
    CheckNewtonTableCapacity(4096, FeatureFinderDerivativeTable::MaxNodes);
}

// Exercise production scheduling with a synthetic enclosed affine map.
// The prefix magnitudes give a radius near 2^-194. Each new observation
// at t = i^2 * 2^-240 buys about 40 bits. Changing the requested error
// alone must select small, extended and infeasible tables.
TEST(HierarchicalNewton_InterpolationGrowth)
{
    constexpr uint32_t bits = 8192;
    constexpr auto visits = FeatureFinderDerivativeTable::MaxNodes + 4;
    constexpr uint64_t length = 192;
    MPIRPrecision precision{bits};
    Platform::TaskWorkers workers;
    const auto one = ReturnMapErrorBound::PowerOfTwo(0);
    const auto exercise = [&](uint32_t goal, size_t minimum, size_t maximum, unsigned holes) {
        FeatureFinderHierarchicalStats stats{};
        stats.Choice = FeatureFinderBackend::HierarchicalCpuST;
        FeatureFinderHierarchicalMaps maps(bits, (2 * visits + 8) * length, workers, false, stats);
        FeatureFinderComplexDisk parameter(bits);
        parameter.Set(0);
        maps.Begin(parameter, true);
        for (uint64_t i = 1; i <= length; ++i)
            maps.Observe(i, one, one);
        FeatureFinderJet state(bits), out(bits);
        // F(t,b) = 2^-60 + 2^191 (t+b) + b^2. A large output cannot
        // itself schedule a visit. Each fresh entrance closes one pair.
        const auto image = [&](unsigned i) {
            state.Zero();
            SetReal(state.Z, 0x1p-60 + double(i * i) * 0x1p-49);
            SetReal(state.D, 0x1p191);
            state.Q.Set(2);
        };
        // Check the exact synthetic triple as well as the acceptance
        // bounds. The slope 2^191 converts the requested parameter
        // accuracy to a Z tolerance. D has a separate relative limit.
        const auto checkEndpoint = [&](double label) {
            ASSERT_TRUE(!mpf_cmp_d(out.Z.Center.Real(), 0x1p-60 + label * label * 0x1p-49));
            ASSERT_TRUE(!mpf_cmp_d(out.D.Center.Real(), 0x1p191));
            ASSERT_TRUE(!mpf_cmp_ui(out.Q.Center.Real(), 2));
            ASSERT_TRUE(!mpf_sgn(out.Z.Center.Imag()) && !mpf_sgn(out.D.Center.Imag()) &&
                        !mpf_sgn(out.Q.Center.Imag()));
            ASSERT_TRUE(ReturnMapErrorBound::Less(out.Z.Error,
                                                  ReturnMapErrorBound::PowerOfTwo(191 - int64_t(goal))));
            ASSERT_TRUE(
                ReturnMapErrorBound::Less(out.D.Error, ReturnMapErrorBound::PowerOfTwo(191 - 4)));
            ASSERT_TRUE(out.Q.Error.IsFinite());
        };
        image(0);
        const FeatureFinderMapGoal demand{goal, goal};
        ASSERT_EQ(maps.Try(length, state, demand, out).Length, 0u);
        for (unsigned i = 1; i <= visits; ++i) {
            const auto index = 2 * i * length;
            state.Zero();
            SetReal(state.Z, double(i) * 0x1p-120);
            const auto jump = maps.Try(index, state, demand, out);
            if (jump.Length) {
                ASSERT_TRUE(jump.Kind == FeatureFinderJumpKind::Interpolation);
                ASSERT_EQ(jump.Length, length);
                ASSERT_TRUE(stats.MaxNodes >= minimum && stats.MaxNodes <= maximum);
                checkEndpoint(double(i));
                if (goal == 480 && !holes) {
                    // Cross the pending endpoint without observing it, then
                    // ask the same table about a new, smaller input. Its
                    // derivative weight changes, its exact labels do not.
                    const auto divisions = stats.TableDivisions;
                    ASSERT_TRUE(divisions > 0);
                    const auto next = double(i) / 2 + 0.125;
                    SetReal(state.Z, next * 0x1p-120);
                    const auto again = maps.Try(index + 2 * length, state, demand, out);
                    ASSERT_TRUE(again.Kind == FeatureFinderJumpKind::Interpolation);
                    ASSERT_EQ(again.Length, length);
                    ASSERT_EQ(stats.TableDivisions, divisions);
                    checkEndpoint(next);
                }
                return;
            }
            // Simulate another map crossing an early endpoint. A
            // missed request retires without becoming a fabricated pair.
            if (i <= holes)
                continue;
            image(i);
            ASSERT_EQ(maps.Try(index + length, state, demand, out).Length, 0u);
        }
        ASSERT_EQ(maximum, 0u);
        ASSERT_EQ(stats.TableDivisions, 0u);
    };
    exercise(480, 2, 8, 0);
    exercise(720, 9, 16, 0);
    exercise(1040, 17, 32, 0);
    exercise(2200, 33, 64, 0);
    exercise(3600, 65, 128, 0);
    exercise(6500, 0, 0, 0);
    exercise(720, 9, 16, 5);

    // At equality the pair can still supply one jump in this pass.
    // One step later there is no possible consumer for that endpoint.
    for (uint64_t period : {4 * length, 4 * length - 1}) {
        FeatureFinderHierarchicalStats stats{};
        FeatureFinderHierarchicalMaps maps(bits, period, workers, false, stats);
        FeatureFinderComplexDisk parameter(bits);
        parameter.Set(0);
        maps.Begin(parameter, true);
        for (uint64_t i = 1; i <= length; ++i)
            maps.Observe(i, one, one);
        FeatureFinderJet state(bits), out(bits);
        state.Zero();
        SetReal(state.Z, 0x1p-60);
        const FeatureFinderMapGoal demand{2200, 2200};
        ASSERT_EQ(maps.Try(length, state, demand, out).Length, 0u);
        SetReal(state.Z, 0x1p-120);
        ASSERT_EQ(maps.Try(2 * length, state, demand, out).Length, 0u);
        ASSERT_EQ(maps.Boundary(), period == 4 * length ? 3 * length : period);
    }
}

TEST(HierarchicalNewton_LateReturnDiscovery)
{
    // Every entrance is in the same half-octave and qualifies on its
    // own disk. There is enough period left to use a polynomial but too
    // little to observe and then reuse an additional pair. A difficult
    // goal prevents the first attempted fit from hiding later discovery.
    constexpr uint32_t bits = 4096;
    constexpr uint64_t length = 192;
    constexpr uint64_t period = 2 * length + 16;
    MPIRPrecision precision{bits};
    Platform::TaskWorkers workers;
    FeatureFinderHierarchicalStats stats{};
    stats.Choice = FeatureFinderBackend::HierarchicalCpuST;
    FeatureFinderHierarchicalMaps maps(bits, period, workers, false, stats);
    FeatureFinderComplexDisk parameter(bits);
    parameter.Set(0);
    maps.Begin(parameter, true);
    FeatureFinderJet state(bits), out(bits);
    state.Zero();
    SetReal(state.Z, 0x1p-120);
    const auto one = ReturnMapErrorBound::PowerOfTwo(0);
    for (uint64_t i = 1; i <= period / 2; ++i) {
        maps.Observe(i, one, one);
        if (i >= length)
            ASSERT_EQ(maps.Try(i, state, {2200, 2200}, out).Length, 0u);
    }
    ASSERT_EQ(stats.Levels, 1u);
    ASSERT_EQ(stats.EnvelopeSteps, length - 1);
    ASSERT_EQ(maps.Boundary(), period);
}

TEST(HierarchicalNewton_InterpolationIndependentValue)
{
    // At the stored dyadic label, a value has zero interpolation
    // remainder even if an incoming derivative is different. A single
    // full-jet weight would lose almost all of these value bits.
    FeatureFinderDerivativeTable table(TestBits);
    FeatureFinderHierarchicalStats stats{};
    FeatureFinderJet input(TestBits), image(TestBits), output(TestBits);
    input.Zero();
    image.Zero();
    SetReal(input.Z, 0.125);
    SetReal(image.Z, 0.25);
    image.Q.Error = ReturnMapErrorBound::PowerOfTwo(15);
    ASSERT_TRUE(table.Append(input, image, stats));
    input.D.Set(1);
    const auto mass = ReturnMapErrorBound::PowerOfTwo(0);
    ASSERT_TRUE(table.Evaluate(input, -16, 0, mass, output, stats));
    ExpectReal(output.Z, 0.25);
    ASSERT_FALSE(output.D.Error.IsZero());
    ASSERT_FALSE(ReturnMapErrorBound::Less(output.Q.Error, image.Q.Error));
}

void
SetPeriodTwo(FeatureFinderHierarchicalState &state)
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
    state.Start(FeatureFinderHierarchicalPass::Mapped);
}

bool
RefineTwo(FeatureSummary &feature, FeatureFinderCheckpointSavePolicy policy)
{
    HighPrecision x{-1}, y{0}, radius{0.125};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -3, TestBits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    return finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::HierarchicalReturnMap, false, policy);
}

std::string
ReadBytes(const char *path)
{
    std::ifstream input(path, std::ios::binary);
    ASSERT_TRUE(input.good());
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>{});
}

TEST(HierarchicalNewton_TransportBounds)
{
    // Independent, fully checked evaluation of the three disk recurrences.
    // Exercise both exponent orderings, the exact-zero start, and curvature
    // hundreds of thousands of bits outside the binary64 exponent range.
    const auto add = ReturnMapErrorBound::Add;
    const auto multiply = ReturnMapErrorBound::Multiply;
    const auto twice = ReturnMapErrorBound::Twice;
    const auto power = ReturnMapErrorBound::PowerOfTwo;
    const auto check = [](ReturnMapErrorBound actual, ReturnMapErrorBound expected) {
        ASSERT_TRUE(actual.IsFinite() && expected.IsFinite());
        ASSERT_FALSE(ReturnMapErrorBound::Less(expected, actual));
        ASSERT_FALSE(ReturnMapErrorBound::Less(actual, expected));
    };
    // Compare common-exponent norms with two independently rounded
    // HDR squares, their HDR sum and the next larger sqrt word. Include
    // the smallest normal square and the first gap using the fallback.
    for (const int scale : {-811'520, -1, 0, 1, 811'520}) {
        for (const int gap : {0, 1, 26, 27, 60, 119, 120, 510, 511, 512, 2'000}) {
            const auto x = add(power(scale), power(scale - 1));
            const auto y = add(power(scale - gap), power(scale - gap - 51));
            const auto squared = add(multiply(x, x), multiply(y, y));
            auto expected = HdrSqrt(squared.Magnitude());
            expected.setMantissa(std::nextafter(expected.getMantissa(), 4.0));
            check(ReturnMapErrorBound::Norm(x, y), ReturnMapErrorBound::FromProjection(expected));
            check(ReturnMapErrorBound::Norm(y, x), ReturnMapErrorBound::FromProjection(expected));
        }
    }
    for (const int bits : {512, 640, 892, 893, 2'560, 43'776, 811'520}) {
        const auto noise = power(12 - bits);
        const auto slope = power(12 - bits / 2);
        const auto curvature = power(-45);
        FeatureFinderDerivativeBounds error{};
        for (const int shift : {0, 1, 35, 79, 120, 121, 128, 129, bits / 4, bits / 2, 2, bits / 8}) {
            const auto z = shift ? add(power(-shift), noise) : ReturnMapErrorBound{};
            const auto d = shift ? add(power(shift), power(shift - 52)) : ReturnMapErrorBound{};
            const auto q = shift ? power(2 * shift) : ReturnMapErrorBound{};
            const auto upper = add(z, error.Z);
            const auto nextZ = add(multiply(add(twice(z), error.Z), error.Z), noise);
            const auto nextD = add(twice(add(multiply(upper, error.D), multiply(d, error.Z))),
                                   multiply(slope, add(power(0), d)));
            const auto mixed = add(multiply(q, error.Z), multiply(add(twice(d), error.D), error.D));
            const auto nextQ = add(twice(add(multiply(upper, error.Q), mixed)),
                                   multiply(curvature, add(multiply(z, q), multiply(d, d))));
            ReturnMapErrorBound::PropagateJetFinite(
                z, d, q, noise, slope, curvature, error.Z, error.D, error.Q);
            check(error.Z, nextZ);
            check(error.D, nextD);
            check(error.Q, nextQ);
        }
    }
}

TEST(HierarchicalNewton_ValidationEvidence)
{
    // Z1(-1) = -1, D1 = 1 and Z2 = 0. Only row 1 needs a lower bound.
    // An exact endpoint never compensates for a missing earlier return.
    MPIRPrecision precision{TestBits};
    Platform::TaskWorkers workers;
    FeatureFinderHierarchicalStats stats{};
    FeatureFinderHierarchicalMaps maps(TestBits, 2, workers, false, stats);
    FeatureFinderComplexDisk parameter(TestBits);
    SetReal(parameter, -1);
    const auto power = ReturnMapErrorBound::PowerOfTwo;
    const auto one = power(0);
    const auto unit = power(-int64_t(TestBits));
    maps.Begin(parameter, true);
    maps.Observe(1, one, one);
    ASSERT_FALSE(maps.CoversCorrection(TestBits, {}, {}, 0));
    maps.Observe(2, {}, {});
    ASSERT_TRUE(maps.CoversCorrection(TestBits, {}, {}, 0));
    ASSERT_TRUE(maps.CoversCorrection(TestBits, unit, power(-int64_t(TestBits) - 1), 0));
    // Both acceptance boundaries are strict. At h = 1/4 the first
    // row alone contributes S * (h + unit) >= 1/8.
    ASSERT_FALSE(maps.CoversCorrection(TestBits, {}, unit, 0));
    ASSERT_FALSE(maps.CoversCorrection(TestBits, power(-2), {}, 0));
    // With h = 0, u = 1/8, G = 3, S = 1/2, the disk still costs
    // 4 G S u^2 = 3/32. The remaining 1/32 must not be spent in full.
    ASSERT_TRUE(maps.CoversCorrection(3, {}, power(-6), 0));
    ASSERT_FALSE(maps.CoversCorrection(3, {}, power(-5), 0));
    maps.Begin(parameter, false);
    maps.Observe(2, {}, {});
    ASSERT_FALSE(maps.CoversCorrection(TestBits, {}, {}, 0));
    maps.Begin(parameter, true);
    maps.Observe(1, one, {});
    maps.Observe(2, {}, {});
    ASSERT_FALSE(maps.CoversCorrection(TestBits, {}, {}, 0));
    maps.Begin(parameter, true);
    maps.Observe(1, one, one);
    maps.Observe(1, one, one);
    maps.Observe(2, {}, {});
    ASSERT_FALSE(maps.CoversCorrection(TestBits, {}, {}, 0));
}

TEST(HierarchicalNewton_HostSlopeAllowance)
{
    MPIRPrecision precision{TestBits};
    Platform::TaskWorkers workers;
    FeatureFinderHierarchicalState state(TestBits, FeatureFinderBackend::HierarchicalReturnMap);
    constexpr uint64_t length = 47;
    state.Data.period = length;
    state.Data.scaleExp2 = -128;
    state.Goal = TestBits;
    mpf_set_d(state.Data.centerReal.backend(), -0.51);
    mpf_set_d(state.Data.centerImag.backend(), 0.112);
    const auto run = [&](FeatureFinderHierarchicalPass pass) {
        state.Start(pass);
        FeatureFinderHierarchicalStats stats{};
        stats.Period = length;
        FeatureFinderHierarchicalMaps maps(state.Full, length, workers, false, stats);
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
    run(FeatureFinderHierarchicalPass::Mapped);
    FeatureFinderJet speculative(state.Full);
    speculative.Assign(state.Point);
    run(FeatureFinderHierarchicalPass::Suffix);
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

TEST(HierarchicalNewton_HostSlopeContraction)
{
    // Resume exactly one step before a return. The product Z D is of
    // order one even when D needs a very large exponent. A charge based
    // on D alone would discard hundreds of usable slope bits here.
    MPIRPrecision precision{TestBits};
    Platform::TaskWorkers workers;
    for (const auto backend :
         {FeatureFinderBackend::HierarchicalCpuST, FeatureFinderBackend::HierarchicalCpuMT}) {
        for (const double factor : {1.0, -0.5, 0.0}) {
            FeatureFinderHierarchicalState state(TestBits, backend);
            SetPeriodTwo(state);
            state.Start(FeatureFinderHierarchicalPass::Suffix);
            state.Data.innerIteration = 1;
            constexpr unsigned shift = 300;
            SetReal(state.Point.Z, factor);
            mpf_div_2exp(state.Point.Z.Center.Real(), state.Point.Z.Center.Real(), shift);
            state.Point.D.Set(1);
            mpf_mul_2exp(state.Point.D.Center.Real(), state.Point.D.Center.Real(), shift);
            FeatureFinderHierarchicalStats stats{};
            stats.Choice = backend;
            stats.Period = 2;
            FeatureFinderHierarchicalMaps maps(state.Full, stats.Period, workers, false, stats);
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
            ASSERT_EQ(mpf_cmp_d(state.Point.D.Center.Real(), 1.0 + 2.0 * factor), 0);
            ASSERT_EQ(mpf_sgn(state.Point.D.Center.Imag()), 0);
            // Even exact cancellation pays for adding one. Include
            // reloading both operands and outward rounding in the cap.
            const auto unit = ReturnMapStepNoise(state.Full);
            ASSERT_FALSE(ReturnMapErrorBound::Less(state.Point.D.Error, unit));
            ASSERT_TRUE(ReturnMapErrorBound::Less(state.Point.D.Error,
                                                  ReturnMapErrorBound::ScaleByPowerOfTwo(unit, 5)));
        }
    }
}

TEST(HierarchicalNewton_PartialAndRollback)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_PartialAndRollback"};
    MPIRPrecision precision{TestBits};
    FeatureFinderHierarchicalState state(TestBits, FeatureFinderBackend::HierarchicalReturnMap);
    SetPeriodTwo(state);
    auto &data = state.Data;
    std::ofstream("nr_checkpoint.txt", std::ios::binary) << "ordinary";
    data.innerIteration = 1;
    SetReal(state.Point.Z, -1);
    state.Point.D.Set(1);
    state.Point.Z.Error = ReturnMapErrorBound::PowerOfTwo(-600);
    state.Point.Q.Error = ReturnMapErrorBound::PowerOfTwo(-120);
    state.Mark();
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    auto restored = LoadFeatureFinderHierarchicalState(FeatureFinderBackend::HierarchicalReturnMap);
    ASSERT_TRUE(restored && restored->HasSafe);
    ASSERT_EQ(restored->SafeIndex, 1u);
    ASSERT_EQ(restored->Point.Z.Error.BinaryExponent(), -600);
    ASSERT_EQ(restored->Safe.Q.Error.BinaryExponent(), -120);
    const auto before = ReadBytes(FeatureFinderHierarchicalCheckpointName);

    FeatureSummary feature{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{0.125}, FeatureFinderMode::Direct};
    ASSERT_TRUE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_EQ(feature.GetHierarchicalStats()->ResumedAt, 1u);
    ASSERT_EQ(feature.GetHierarchicalStats()->Restores, 0u);
    ASSERT_EQ(feature.GetHierarchicalStats()->Updates(), 3u);
    ASSERT_TRUE(ReadBytes(FeatureFinderHierarchicalCheckpointName) == before);

    // The last speculative advance kept the correct central value, but
    // the slope disk contains zero. Retry from Z1, without evaluating Z1 again.
    data.innerIteration = 2;
    state.Point.Z.Set(0);
    SetReal(state.Point.D, -1);
    state.Point.D.Error = ReturnMapErrorBound::PowerOfTwo(1);
    state.Point.Q.Set(2);
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_TRUE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_EQ(feature.GetHierarchicalStats()->ResumedAt, 2u);
    ASSERT_EQ(feature.GetHierarchicalStats()->Restores, 1u);
    ASSERT_EQ(feature.GetHierarchicalStats()->Updates(), 3u);
    ASSERT_EQ(feature.GetHierarchicalStats()->ReplayedSteps, 1u);
    ASSERT_EQ(feature.GetHierarchicalStats()->FreshPasses, 0u);
    ASSERT_TRUE(ReadBytes("nr_checkpoint.txt") == "ordinary");
    ASSERT_TRUE(LoadFeatureFinderHierarchicalState(FeatureFinderBackend::HierarchicalReturnMap)->Pass ==
                FeatureFinderHierarchicalPass::Complete);
}

TEST(HierarchicalNewton_CheckpointIntegrity)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_CheckpointIntegrity"};
    MPIRPrecision precision{TestBits};
    FeatureFinderHierarchicalState state(TestBits, FeatureFinderBackend::HierarchicalReturnMap);
    SetPeriodTwo(state);
    state.Start(FeatureFinderHierarchicalPass::Complete);
    // A well-formed but wrong coordinate is never accepted, corrected,
    // or rewritten in place when the file claims completion.
    mpf_set_d(state.Data.centerReal.backend(), -0.9375);
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    const auto original = ReadBytes(FeatureFinderHierarchicalCheckpointName);
    FeatureSummary feature{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{0.125}, FeatureFinderMode::Direct};
    ASSERT_FALSE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsRefined());
    ASSERT_TRUE(ReadBytes(FeatureFinderHierarchicalCheckpointName) == original);
    auto damaged = original;
    damaged[damaged.size() / 2] ^= 1;
    std::ofstream(FeatureFinderHierarchicalCheckpointName, std::ios::binary) << damaged;
    FeatureFinderCheckpointData data{};
    ASSERT_FALSE(FeatureFinderHierarchical::ReadHierarchicalCheckpoint(
        data, FeatureFinderBackend::HierarchicalReturnMap));
    ASSERT_FALSE(RefineTwo(feature, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(ReadBytes(FeatureFinderHierarchicalCheckpointName) == damaged);
    std::filesystem::resize_file(FeatureFinderHierarchicalCheckpointName, original.size() / 2);
    ASSERT_FALSE(LoadFeatureFinderHierarchicalState(FeatureFinderBackend::HierarchicalReturnMap));

    // Invalid indices remain invalid even with a freshly calculated CRC.
    state.Data.innerIteration = 3;
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(LoadFeatureFinderHierarchicalState(FeatureFinderBackend::HierarchicalReturnMap));
}

TEST(HierarchicalNewton_ValidationResume)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_ValidationResume"};
    MPIRPrecision precision{TestBits};
    FeatureFinderHierarchicalState state(TestBits, FeatureFinderBackend::HierarchicalReturnMap);
    SetPeriodTwo(state);
    state.Start(FeatureFinderHierarchicalPass::Validation);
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
        WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
        ASSERT_TRUE(RefineTwo(feature, preserve));
        const auto &stats = *feature.GetHierarchicalStats();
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
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(RefineTwo(feature, preserve));
    ASSERT_FALSE(feature.IsHierarchical());
    state.CheckedThrough = 2;
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(LoadFeatureFinderHierarchicalState(FeatureFinderBackend::HierarchicalReturnMap));
}

TEST(HierarchicalNewton_MenuAndResume)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_MenuAndResume"};
    MPIRPrecision precision{TestBits};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
    std::ofstream("nr_checkpoint.txt") << "ordinary untouched";
    Fractal camera(96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    MenuState menu(camera);
    constexpr auto resume = Rule::EnableIfFeatureFinderCheckpointExists;
    ASSERT_TRUE(menu.IsEnabled(resume));
    camera.SetFeatureFinderBackend(FeatureFinderBackend::HierarchicalReturnMap);
    ASSERT_FALSE(menu.IsEnabled(resume));
    ASSERT_FALSE(camera.ResumeFeatureFinderFromCheckpoint());
    FeatureFinderHierarchicalState state(TestBits, FeatureFinderBackend::HierarchicalReturnMap);
    SetPeriodTwo(state);
    state.Start(FeatureFinderHierarchicalPass::Complete);
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    const auto original = ReadBytes(FeatureFinderHierarchicalCheckpointName);
    ASSERT_TRUE(menu.IsEnabled(resume));
    ASSERT_TRUE(camera.ResumeFeatureFinderFromCheckpoint());
    const auto facts = camera.CaptureRenderFacts(camera.GetPtz(), camera.GetRenderAlgorithm());
    ASSERT_TRUE(facts.LastHierarchicalFeatureFinder.has_value());
    // Completed files do not serialize an enclosure. The exact saved
    // coordinate must pass the independent scan before navigation.
    ASSERT_FALSE(facts.LastHierarchicalFeatureFinder->BoundedValidation);
    ASSERT_EQ(facts.LastHierarchicalFeatureFinder->ValidationSteps, 2u);
    ASSERT_EQ(facts.LastHierarchicalFeatureFinder->MainPasses, 0u);
    ASSERT_TRUE(ReadBytes(FeatureFinderHierarchicalCheckpointName) == original);
    ASSERT_TRUE(ReadBytes("nr_checkpoint.txt") == "ordinary untouched");
    // Rejected navigation must restore the iteration limit and view.
    const auto center = camera.GetPtz();
    camera.SetNumIterations<uint32_t>(2048);
    mpf_set_d(state.Data.centerReal.backend(), -0.9375);
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    ASSERT_FALSE(camera.ResumeFeatureFinderFromCheckpoint());
    ASSERT_EQ(camera.GetNumIterations<uint32_t>(), 2048u);
    ASSERT_TRUE(camera.GetPtz().GetPtX() == center.GetPtX());
    ASSERT_TRUE(camera.GetPtz().GetPtY() == center.GetPtY());
    ASSERT_TRUE(camera.GetPtz().GetZoomFactor() == center.GetZoomFactor());
    DeleteFeatureFinderCheckpoint();
    camera.SetFeatureFinderBackend(FeatureFinderBackend::Auto);
    ASSERT_FALSE(menu.IsEnabled(resume));
    camera.SetFeatureFinderBackend(FeatureFinderBackend::HierarchicalReturnMap);
    ASSERT_TRUE(menu.IsEnabled(resume));
}

TEST(HierarchicalNewton_RejectsSingularAndOutside)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_RejectsSingularAndOutside"};
    MPIRPrecision precision{TestBits};
    for (double seed : {-0.5, -0.875}) {
        HighPrecision x{seed}, y{0}, radius{0.03125};
        FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
        feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -5, TestBits);
        const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
        ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
            feature,
            FeatureFinderBackend::HierarchicalReturnMap,
            false,
            FeatureFinderCheckpointSavePolicy::PreserveExisting));
        ASSERT_FALSE(feature.IsRefined() || feature.IsHierarchical());
        ASSERT_TRUE(feature.GetFoundX() == x && feature.GetFoundY() == y);
    }
}

// Observe a negative component with significant bits below binary64
// and a second component in another limb. A batch boundary must change
// neither wide state nor HDR curvature in the matching ordinary engine.
TEST(HierarchicalNewton_CpuStages)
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
                                                      {rows.data(), first, -53},
                                                      nullptr);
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

        // The final CPU scan can drop curvature. Compare the MPIR
        // outputs both fresh and across a positive continuation.
        if (!parallel) {
            for (const uint64_t cut : {0u, 13u}) {
                if (cut)
                    ASSERT_EQ(
                        EvaluateFeatureFinderValidationST(c, cut, z, d, TestBits, 0, nullptr, nullptr),
                        cut);
                ASSERT_EQ(
                    EvaluateFeatureFinderValidationST(c, length, z, d, TestBits, cut, nullptr, nullptr),
                    length);
                ASSERT_TRUE(!mpf_cmp(z.re, checkZ.re) && !mpf_cmp(z.im, checkZ.im));
                ASSERT_TRUE(!mpf_cmp(d.re, checkD.re) && !mpf_cmp(d.im, checkD.im));
            }
        }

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
    HpShark::FeatureFinderHierarchicalSession<HpShark::SharkParamsFeatureFinder2> session(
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
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_NttSolve"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
    // Even the one-step suffix and guarded rescan must use the selected
    // product, resuming only from the matching per-engine checkpoint.
    constexpr auto choice = FeatureFinderBackend::HierarchicalGpuNtt;
    constexpr uint32_t bits = 6144 * 32;
    MPIRPrecision precision{bits};
    FeatureFinderHierarchicalState state(bits, choice);
    SetPeriodTwo(state);
    state.Data.innerIteration = 1;
    SetReal(state.Point.Z, -1);
    state.Point.D.Set(1);
    WriteFeatureFinderHierarchicalState(state, FeatureFinderCheckpointSavePolicy::Save);
    HighPrecision x{-1}, y{0}, radius{0.125};
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -3, bits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, choice, true, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    const auto &stats = *feature.GetHierarchicalStats();
    ASSERT_EQ(stats.ResumedAt, 1u);
    ASSERT_EQ(stats.NttSteps, 3u);
    ASSERT_EQ(stats.ValidationSteps, 2u);
    ASSERT_EQ(stats.Updates(), stats.NttSteps);
    ASSERT_TRUE(feature.GetFoundX() == x && feature.GetFoundY() == y);
}

const bool nttSolve =
    TestFramework::RegisterCase("HierarchicalNewton_NttSolve", CheckNttSolve, true, "", false);

// ceil(10^6 log2(10)) + guard, rounded to 64 bits. Keep the period
// short so the test measures capacity and arithmetic, not a long search.
void
CheckMillionDecimalNewton(uint32_t bits)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_MillionDecimal"};
    MPIRPrecision precision{bits};
    HighPrecision x{-1}, y{0}, offset{1}, radius{0.125};
    mpf_div_2exp(offset.backend(), offset.backend(), bits / 2 + 64);
    mpf_add(x.backend(), x.backend(), offset.backend());
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, -3, bits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::HierarchicalGpuNtt,
                                                 true,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_EQ(feature.GetPeriod(), 2u);
    const auto &stats = *feature.GetHierarchicalStats();
    ASSERT_TRUE(stats.NttSteps && stats.MaxBits >= bits);
    ASSERT_TRUE(stats.BoundedValidation || stats.ValidationSteps >= 2);
    // c^2 + c = 0 has only one root in the search disk.
    HighPrecision error{0}, unit{1};
    mpf_add_ui(error.backend(), feature.GetFoundX().backend(), 1);
    mpf_abs(error.backend(), error.backend());
    mpf_div_2exp(unit.backend(), unit.backend(), bits);
    ASSERT_TRUE(mpf_cmp(error.backend(), unit.backend()) <= 0);
    ASSERT_TRUE(!mpf_sgn(feature.GetFoundY().backend()));
}

const bool millionDecimalNewton = TestFramework::RegisterCase(
    "HierarchicalNewton_MillionDecimal", [] { CheckMillionDecimalNewton(3'322'240); }, true, "", false);
// Exercise the largest NTT allocation and the widened derivative table
// explicitly. Long solves at this width are not part of routine testing.
const bool multiMillionNewton =
    TestFramework::RegisterLongGpuCase("HierarchicalNewton_MultiMillionDigits", [] {
        constexpr uint32_t bits = 10'000'000;
        CheckMillionDecimalNewton(bits);
        CheckNewtonTableCapacity(bits, FeatureFinderDerivativeTable::InitialNodes + 1);
    });
const bool gpuDirect =
    TestFramework::RegisterCase("HierarchicalNewton_GpuDirect", CheckGpuDirect, true, "", false);
const bool gpuNtt =
    TestFramework::RegisterCase("HierarchicalNewton_GpuNtt", CheckGpuNtt, true, "", false);

} // namespace

TEST(HierarchicalNewton_ManualSelection)
{
    for (const bool gpu : {false, true}) {
        for (const auto bits : {256u, 512u, 4096u, 8192u, 32'768u, 1'000'000u}) {
            ASSERT_FALSE(
                IsHierarchicalFeatureFinderBackend(SelectFeatureFinderBackend(898'520, bits, gpu, 16)));
            for (const auto &entry : FeatureFinderChoices) {
                if (!IsHierarchicalFeatureFinderBackend(entry.Backend) ||
                    entry.Backend == FeatureFinderBackend::HierarchicalReturnMap)
                    continue;
                const auto engine = FeatureFinderEngineChoice(entry.Backend);
                for (const auto span : {1u, 898'520u})
                    ASSERT_TRUE(SelectFeatureFinderHierarchicalBackend(
                                    entry.Backend, 898'520, span, bits, gpu, 16) == engine);
                ASSERT_TRUE(std::string(FeatureFinderHierarchicalCheckpointFor(entry.Backend)) !=
                            FeatureFinderHierarchicalCheckpointName);
            }
        }
    }
}

TEST(HierarchicalNewton_ProductTeam)
{
    // The solver can use idle CPU lanes sooner while preserving Auto's
    // original selection and both GPU product choices.
    const auto serial = SelectFeatureFinderBackend(452'272, 5184, true, 8);
    ASSERT_TRUE(serial == FeatureFinderBackend::CpuST);
    ASSERT_TRUE(SelectFeatureFinderHierarchicalTeam(serial, 2048, 4096, 8) ==
                FeatureFinderBackend::CpuMT);
    ASSERT_TRUE(SelectFeatureFinderHierarchicalTeam(serial, 2047, 5184, 8) == serial);
    ASSERT_TRUE(SelectFeatureFinderHierarchicalTeam(serial, 2048, 4095, 8) == serial);
    ASSERT_TRUE(SelectFeatureFinderHierarchicalTeam(serial, 2048, 5184, 7) == serial);
    for (const auto backend : {FeatureFinderBackend::GPU,
                               FeatureFinderBackend::GpuDirect,
                               FeatureFinderBackend::GpuNtt,
                               FeatureFinderBackend::CpuMT}) {
        ASSERT_TRUE(SelectFeatureFinderHierarchicalTeam(backend, 452'272, 5184, 8) == backend);
        ASSERT_TRUE(SelectFeatureFinderHierarchicalTeam(backend, 1, 512, 1) == backend);
    }
}

TEST(HierarchicalNewton_ProductTeamResume)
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
                SelectFeatureFinderHierarchicalTeam(FeatureFinderBackend::CpuST, end - first, width, 8);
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
                                                         {rows.data(), length + 1, -53},
                                                         nullptr),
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

// Use the same candidate for a separate, untimed solve. The search disk
// can contain several centers with the same period, so comparing periods
// or residuals alone would not identify a change of root.
void
CheckStudyRoot(const FeatureSummary &feature)
{
    const auto &seed = *feature.GetCandidate();
    MPIRPrecision precision{seed.mpfPrecBits};
    FeatureSummary direct{feature.GetOrigX(), feature.GetOrigY(), feature.GetRadius(), seed.modeFoundBy};
    direct.SetCandidate(std::make_unique<PeriodicPointCandidate>(seed));
    direct.SetNumIterationsAtFind(feature.GetNumIterationsAtFind());
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        direct, FeatureFinderBackend::Auto, false, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ScopedMpirTemporaries<mpf_complex, 3> points(seed.mpfPrecBits);
    auto &[result, reference, initial] = points.Operands();
    mpf_set(result.re, feature.GetFoundX().backend());
    mpf_set(result.im, feature.GetFoundY().backend());
    mpf_set(reference.re, direct.GetFoundX().backend());
    mpf_set(reference.im, direct.GetFoundY().backend());
    mpf_set(initial.re, seed.cX_hp.backend());
    mpf_set(initial.im, seed.cY_hp.backend());
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(result,
                                                             reference,
                                                             initial,
                                                             seed.period,
                                                             seed.mpfPrecBits,
                                                             seed.sqrRadius_hp.backend(),
                                                             nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
}

namespace {

// Reopen a just-completed bounded solve with a fresh destination. The
// completed-file path never performs a correction or reuses a map. It
// tests the very same rounded coordinate with the independent engine.
void
CrossCheckBoundedValidation(const FeatureSummary &accepted, bool gpuAvailable)
{
    const auto &stats = *accepted.GetHierarchicalStats();
    ASSERT_TRUE(stats.BoundedValidation && stats.MainPasses);
    ASSERT_EQ(stats.ValidationPasses, 0u);
    ASSERT_EQ(stats.ValidationSteps, 0u);
    const auto &seed = *accepted.GetCandidate();
    FeatureSummary checked{
        accepted.GetOrigX(), accepted.GetOrigY(), accepted.GetRadius(), seed.modeFoundBy};
    checked.SetCandidate(std::make_unique<PeriodicPointCandidate>(seed));
    checked.SetNumIterationsAtFind(accepted.GetNumIterationsAtFind());
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        checked, stats.Choice, gpuAvailable, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    const auto &scan = *checked.GetHierarchicalStats();
    ASSERT_TRUE(scan.Resumed && !scan.BoundedValidation);
    ASSERT_EQ(scan.MainPasses, 0u);
    ASSERT_EQ(scan.ValidationPasses, 1u);
    ASSERT_EQ(scan.ValidationSteps, seed.period);
    ASSERT_TRUE(scan.CheckedDivisors > 0);
    ASSERT_TRUE(checked.GetFoundX() == accepted.GetFoundX() &&
                checked.GetFoundY() == accepted.GetFoundY());
}

// An opt-in guard replay for the larger real-search studies. The
// guarded pass runs after timing and uses a fresh destination. Each
// solve starts with an empty checkpoint directory.
void
CheckStudyScan(const FeatureSummary &feature, bool gpu)
{
    const auto &stats = *feature.GetHierarchicalStats();
    if (stats.BoundedValidation)
        CrossCheckBoundedValidation(feature, gpu);
    else
        ASSERT_TRUE(stats.ValidationSteps >= feature.GetPeriod());
    ASSERT_TRUE(std::filesystem::remove(FeatureFinderHierarchicalCheckpointFor(stats.Choice)));
}

} // namespace

// Render first, like an interactive user. Include any additional PT or
// LA setup needed by the search. Stop after the application has validated
// the point and recentered, before drawing the destination.
void
CheckFeatureFinderClick(size_t view,
                        const std::string &method,
                        FeatureFinderBackend backend,
                        uint64_t expectedPeriod)
{
    // Keep expensive views opt-in. The center pixel is useful for comparing
    // the deep pair (12,14), an irregular orbit (13) and native NTT (30).
    constexpr size_t clickViews[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  11, 12, 13, 14,
                                     15, 16, 17, 18, 19, 20, 21, 22, 28, 30, 31, 35};
    ASSERT_TRUE(std::ranges::find(clickViews, view) != std::end(clickViews));
    ASSERT_TRUE(TestFramework::CurrentOptions().UseGpu);
    ASSERT_TRUE(method == "PT" || method == "LA" || method == "preview");
    constexpr int side = 1080;
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_Click" + std::to_string(view)};
    Fractal camera{side, side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    camera.View(view, false);
    camera.ResetDimensions(side, side, 1);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    camera.SetOrbitStorage({RefOrbitStorageMode::Uncompressed});
    camera.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    camera.SetFeatureFinderBackend(backend);
    camera.CalcFractal(true);
    ASSERT_EQ(camera.SaveCurrentFractal(L"source.png", true, SaveOverwritePolicy::ReplaceExisting), 0);
    camera.CleanupThreads(true);
    camera.GetRenderPool()->Drain();
    if (method == "preview")
        return;
    // Screen coordinates from the unrefined source images. In particular
    // View 28 targets the small bulb to the right of the large cardioid.
    const auto [defaultX, defaultY] = [view] {
        switch (view) {
            case 13:
                return std::pair{516, 445};
            case 15:
                return std::pair{545, 564};
            case 28:
                return std::pair{617, 565};
            case 31:
                return std::pair{592, 441};
            default:
                return std::pair{side / 2, side / 2};
        }
    }();
    const auto pixel = [expectedPeriod](const char *variable, int fallback) {
        if (!expectedPeriod)
            if (const auto value = Platform::EnvironmentVariable(variable))
                return std::stoi(*value);
        return fallback;
    };
    const int x = pixel("FS_NEWTON_X", defaultX);
    const int y = pixel("FS_NEWTON_Y", defaultY);
    ASSERT_TRUE(x >= 0 && x < side && y >= 0 && y < side);
    camera.ClearAllFoundFeatures();
    if (IsHierarchicalFeatureFinderBackend(backend))
        ASSERT_FALSE(std::filesystem::exists(FeatureFinderHierarchicalCheckpointFor(backend)));
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    const bool replayScan = IsHierarchicalFeatureFinderBackend(backend) &&
                            Platform::EnvironmentVariable("FS_NEWTON_CHECK_SCAN").has_value();
    const auto policy = replayScan ? FeatureFinderCheckpointSavePolicy::Save
                                   : FeatureFinderCheckpointSavePolicy::PreserveExisting;
    const auto start = std::chrono::steady_clock::now();
    camera.TryFindPeriodicPoint(x, y, method == "LA" ? FeatureFinderMode::LA : FeatureFinderMode::PT);
    auto *feature = camera.ChooseClosestFeatureToScreenPoint(x, y);
    const auto found = std::chrono::steady_clock::now();
    ASSERT_TRUE(feature && feature->HasCandidate() && !feature->IsRefined());
    const auto &seed = *feature->GetCandidate();
    if (expectedPeriod)
        ASSERT_EQ(seed.period, expectedPeriod);
    const bool success = camera.ZoomToFoundFeature(x, y, policy);
    const auto finished = std::chrono::steady_clock::now();
    const auto micros = [](auto interval) {
        return std::chrono::duration_cast<std::chrono::microseconds>(interval).count();
    };
    Log::LogLine(__FILE__, __LINE__)
        << "Newton click view=" << view << " search=" << method << " x=" << x << " y=" << y
        << " backend=" << FeatureFinderBackendName(backend) << " period=" << seed.period
        << " bits=" << seed.mpfPrecBits << " searchUs=" << micros(found - start)
        << " refineUs=" << micros(finished - found) << " totalUs=" << micros(finished - start)
        << " success=" << success;
    ASSERT_TRUE(success && feature->IsRefined());
    ASSERT_EQ(feature->GetPeriod(), seed.period);
    if (replayScan)
        CheckStudyScan(*feature, true);
    if (expectedPeriod || Platform::EnvironmentVariable("FS_NEWTON_VERIFY_SEED"))
        CheckStudyRoot(*feature);
}

// The center pixel and the exact preset center are different seeds.
// The click discovers a much longer, non-multiple return. Include the
// real search and verify the result against a separate CPU solve.
void
CheckView5Search()
{
    CheckFeatureFinderClick(5, "PT", FeatureFinderBackend::HierarchicalReturnMap, 108'635);
    CheckFeatureFinderClick(5, "LA", FeatureFinderBackend::HierarchicalReturnMap, 108'635);
}

const bool view5Search =
    TestFramework::RegisterCase("HierarchicalNewton_View5Search", CheckView5Search, true, "", false);

// Opt in to one backend per process so that baseline and candidate executables
// can alternate on exactly the same dyadic seed. Exclude setup and file reads.
// Every solve includes its own final check and sees an empty checkpoint directory.
TEST(HierarchicalNewton_RefinementStudy)
{
    const auto mode = Platform::EnvironmentVariable("FS_NEWTON_BENCHMARK");
    if (!mode)
        return;
    ASSERT_TRUE(*mode == "adaptive" || *mode == "auto");
    auto backend =
        *mode == "adaptive" ? FeatureFinderBackend::HierarchicalReturnMap : FeatureFinderBackend::Auto;
    const bool hierarchical = IsHierarchicalFeatureFinderBackend(backend);
    if (const auto engine = Platform::EnvironmentVariable("FS_NEWTON_ENGINE")) {
        if (*engine == "st")
            backend =
                hierarchical ? FeatureFinderBackend::HierarchicalCpuST : FeatureFinderBackend::CpuST;
        else if (*engine == "mt")
            backend =
                hierarchical ? FeatureFinderBackend::HierarchicalCpuMT : FeatureFinderBackend::CpuMT;
        else if (*engine == "direct")
            backend = hierarchical ? FeatureFinderBackend::HierarchicalGpuDirect
                                   : FeatureFinderBackend::GpuDirect;
        else {
            ASSERT_TRUE(*engine == "ntt");
            backend =
                hierarchical ? FeatureFinderBackend::HierarchicalGpuNtt : FeatureFinderBackend::GpuNtt;
        }
    }
    const auto viewFilter = std::stoul(Platform::EnvironmentVariable("FS_NEWTON_VIEW").value_or("0"));
    if (const auto click = Platform::EnvironmentVariable("FS_NEWTON_CLICK")) {
        CheckFeatureFinderClick(viewFilter, *click, backend, 0);
        return;
    }
    const bool gpu = TestFramework::CurrentOptions().UseGpu;
    const auto input = Platform::EnvironmentVariable("FS_NEWTON_SEED");
    const auto source = input ? std::filesystem::absolute(*input) : std::filesystem::path{};
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_RefinementStudy"};
    const auto solve = [&](FeatureSummary &feature) {
        const auto &candidate = *feature.GetCandidate();
        ASSERT_FALSE(std::filesystem::exists(FeatureFinderHierarchicalCheckpointName));
        ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
        const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
        const bool replayScan =
            hierarchical && Platform::EnvironmentVariable("FS_NEWTON_CHECK_SCAN").has_value();
        const auto policy = replayScan ? FeatureFinderCheckpointSavePolicy::Save
                                       : FeatureFinderCheckpointSavePolicy::PreserveExisting;
        const auto start = std::chrono::steady_clock::now();
        const bool success = finder.RefinePeriodicPoint_HighPrecision(feature, backend, gpu, policy);
        const auto duration = std::chrono::steady_clock::now() - start;
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Newton study backend=" << *mode << " period=" << candidate.period
            << " bits=" << candidate.mpfPrecBits << " gpuAllowed=" << gpu
            << " totalUs=" << std::chrono::duration_cast<std::chrono::microseconds>(duration).count()
            << " success=" << success;
        ASSERT_TRUE(success && feature.IsRefined());
        ASSERT_EQ(feature.GetPeriod(), candidate.period);
        ASSERT_EQ(feature.IsHierarchical(), hierarchical);
        if (const auto &stats = feature.GetHierarchicalStats()) {
            ASSERT_EQ(stats->ResumedAt, 0u);
            ASSERT_TRUE(stats->MainPasses &&
                        (stats->BoundedValidation || stats->ValidationSteps >= candidate.period));
            Log::LogLine(__FILE__, __LINE__)
                << "Newton study steps=" << stats->Updates() << " skipped=" << stats->Skipped
                << " replayed=" << stats->ReplayedSteps << " tables=" << stats->InterpolationJumps
                << " peak_nodes=" << stats->MaxNodes << " divisions=" << stats->TableDivisions;
            if (gpu && candidate.mpfPrecBits == 98'304 &&
                (backend == FeatureFinderBackend::HierarchicalGpuNtt ||
                 backend == FeatureFinderBackend::HierarchicalReturnMap))
                ASSERT_TRUE(stats->NttSteps > 0);
        }
        if (replayScan)
            CheckStudyScan(feature, gpu);
        if (hierarchical && Platform::EnvironmentVariable("FS_NEWTON_VERIFY_SEED"))
            CheckStudyRoot(feature);
    };
    if (input) {
        // The reader verifies the checksum on a private copy. Only the original
        // seed and search parameters survive, never the checkpoint's refined c.
        ASSERT_TRUE(std::filesystem::copy_file(source, FeatureFinderHierarchicalCheckpointName));
        FeatureFinderCheckpointData seed{};
        ASSERT_TRUE(FeatureFinderHierarchical::ReadHierarchicalCheckpoint(
            seed, FeatureFinderBackend::HierarchicalReturnMap));
        ASSERT_TRUE(std::filesystem::remove(FeatureFinderHierarchicalCheckpointName));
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
        return;
    }
    // The same fixtures have independent root checks in the correctness tests.
    const auto preset = [&](size_t view, mp_bitcnt_t bits, uint64_t period, int scale) {
        if (viewFilter && viewFilter != view)
            return;
        // Widen the same dyadic starting point. Do not reparse a closer
        // point or search the full 22-million-iteration View 32.
        const auto [sx, sy] = [&] {
            MPIRPrecision restore{bits};
            return ReturnCenter(view, bits, period);
        }();
        // Compare different accuracy demands at the very same dyadic
        // seed. The first and last coordinates may be extremely close,
        // so reparsing the preset at the new width would bias the study.
        if (const auto width = Platform::EnvironmentVariable("FS_NEWTON_TARGET_BITS")) {
            const auto requested = std::stoull(*width);
            ASSERT_TRUE(requested >= bits && requested <= FractalLimits::MaxPrecisionBits);
            bits = static_cast<mp_bitcnt_t>(requested);
        } else if (view == 32 && Platform::EnvironmentVariable("FS_NEWTON_WIDE")) {
            bits = 98'304;
        }
        MPIRPrecision precision{bits};
        HighPrecision x{0}, y{0};
        mpf_set(x.backend(), sx.backend());
        mpf_set(y.backend(), sy.backend());
        HighPrecision radius{1};
        mpf_div_2exp(radius.backend(), radius.backend(), -scale);
        FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
        feature.SetCandidate(x, y, period, HDRFloat<double>{}, radius * radius, scale, bits);
        solve(feature);
    };
    ASSERT_TRUE(!viewFilter || viewFilter == 5 || viewFilter == 15 || viewFilter == 28 ||
                viewFilter == 32);
    preset(5, TestBits, 16'045, -147);
    preset(15, TestBits, View15TailProbe, -300);
    preset(28, TestBits, 56 * 16'045, -169);
    preset(32, 17'664, 35'452, -16'720);
}

TEST(HierarchicalNewton_View5)
{
    // Here the first 16,045-step return is the root itself. Unlike View 28
    // there is no obligation to amortize a fit over 55 more such blocks.
    // A fresh ordinary solve independently identifies the same least-period root.
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_View5"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
    constexpr uint64_t period = 16'045;
    constexpr int scale = -147;
    MPIRPrecision restore{TestBits};
    const auto [x, y] = ReturnCenter(5, TestBits, period);
    HighPrecision radius{1};
    mpf_div_2exp(radius.backend(), radius.backend(), -scale);
    FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
    feature.SetCandidate(x, y, period, HDRFloat<double>{}, radius * radius, scale, TestBits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(feature,
                                                         FeatureFinderBackend::HierarchicalReturnMap,
                                                         false,
                                                         FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined() && feature.IsHierarchical());
    ASSERT_EQ(feature.GetPeriod(), period);
    const auto &stats = *feature.GetHierarchicalStats();
    CrossCheckBoundedValidation(feature, false);
    ASSERT_EQ(stats.Updates(), stats.CpuSteps);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
    ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
    CheckStudyRoot(feature);
}

TEST(HierarchicalNewton_View28)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_View28"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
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
                                                         FeatureFinderBackend::HierarchicalReturnMap,
                                                         false,
                                                         FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined() && feature.IsHierarchical());
    const auto &stats = *feature.GetHierarchicalStats();
    ASSERT_EQ(stats.GoalBits, bits);
    CrossCheckBoundedValidation(feature, false);
    ASSERT_TRUE(stats.LongestBlock >= block && stats.Jumps > 0);
    ASSERT_EQ(stats.Updates(), stats.CpuSteps);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
    ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
    ASSERT_TRUE(stats.Skipped > period);
    ASSERT_TRUE(stats.ShiftedJumps && stats.HalleySteps);
    // An unshifted first pass can train the moving-parameter polynomial
    // once. Later corrections need neither a new full prefix per visit
    // nor a full expansion of the skipped scalar interiors.
    ASSERT_TRUE(stats.MaxDegree > 5 && stats.PromotedFits > 0);
    ASSERT_TRUE(stats.CpuFitPieces > 1 && stats.JoinProducts > 0);
    ASSERT_EQ(stats.DeviceFitRows, 0u);
    ASSERT_TRUE(stats.ExpandedInteriors < stats.DeferredInteriors);
    ASSERT_TRUE(stats.TrainingSteps <= 2 * block && stats.Skipped >= 4 * period);
    ASSERT_TRUE(stats.CpuSteps - stats.ValidationSteps < period * stats.MainPasses);
    FeatureFinderCheckpointData stored{};
    ASSERT_TRUE(FeatureFinderHierarchical::ReadHierarchicalCheckpoint(
        stored, FeatureFinderBackend::HierarchicalReturnMap));
    ASSERT_TRUE(stored.phase == FeatureFinderCheckpointPhase::Complete && !stored.innerIteration);
    ASSERT_EQ(stored.iteration, stats.HalleySteps + stats.NewtonSteps);
    DeleteFeatureFinderCheckpoint();
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        direct, FeatureFinderBackend::Auto, false, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_FALSE(direct.IsHierarchical());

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

TEST(HierarchicalNewton_NonDivisor)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_NonDivisor"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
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
        feature, FeatureFinderBackend::HierarchicalReturnMap, false, preserve));
    ASSERT_TRUE(feature.IsHierarchical());
    const auto &stats = *feature.GetHierarchicalStats();
    ASSERT_TRUE(stats.BoundedValidation || stats.ValidationSteps >= period);
    ASSERT_EQ(stats.Updates(), stats.CpuSteps);
    ASSERT_EQ(stats.ReplayedSteps, 0u);
    ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
    ASSERT_TRUE(stats.Jumps > 0 && stats.LongestBlock >= block && stats.PeakBytes > 0);
    // This seed can converge in one correction. Cross-parameter use
    // is covered independently by the multi-correction View 28 solve.
    ASSERT_TRUE(stats.Skipped >= 50 * block);
    ASSERT_TRUE(stats.CpuSteps - stats.ValidationSteps < period);
    ASSERT_FALSE(std::filesystem::exists(FeatureFinderHierarchicalCheckpointName));

    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(direct, FeatureFinderBackend::Auto, false, preserve));
    ASSERT_FALSE(direct.IsHierarchical());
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
CheckHierarchicalFeatureFinderView32()
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_View32Prefix"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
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
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(feature,
                                                         FeatureFinderBackend::HierarchicalReturnMap,
                                                         true,
                                                         FeatureFinderCheckpointSavePolicy::Save));
    const auto &stats = *feature.GetHierarchicalStats();
    ASSERT_TRUE(stats.DirectSteps + stats.NttSteps > 0);
    CrossCheckBoundedValidation(feature, true);
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
    ASSERT_TRUE(stats.Levels >= 2);
    ASSERT_TRUE(stats.SharedCoefficientRows > 0);
    // The delayed-amplification block at 17726 advances to 26587.
    // Give credit only for retained jumps and count every real update.
    constexpr uint64_t block = 8861;
    ASSERT_TRUE(stats.Skipped >= block && stats.LongestBlock >= block);
    ASSERT_TRUE(stats.DeviceFitRows && stats.DeviceFitPieces > 1);
    ASSERT_TRUE(stats.FitAnchors && stats.ExpandedInteriors <= stats.DeferredInteriors);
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

    // Reuse the same dyadic seed with a much wider goal. Parsing the
    // center afresh would test a different problem. Asking for only one
    // extra limb per correction used to exhaust the correction budget.
    // Validate again at the wider target before comparing with the
    // independent root above at their common resolution.
    constexpr mp_bitcnt_t wideBits = 98'304;
    MPIRPrecision widePrecision{wideBits};
    HighPrecision wx{0}, wy{0};
    mpf_set(wx.backend(), x.backend());
    mpf_set(wy.backend(), y.backend());
    FeatureSummary wide{wx, wy, radius, FeatureFinderMode::Direct};
    wide.SetCandidate(wx, wy, period, HDRFloat<double>{}, squared, scale, wideBits);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(wide,
                                                         FeatureFinderBackend::HierarchicalReturnMap,
                                                         true,
                                                         FeatureFinderCheckpointSavePolicy::Save));
    const auto &wideStats = *wide.GetHierarchicalStats();
    ASSERT_TRUE(wideStats.MainPasses > 1 && wideStats.MainPasses < 16);
    CrossCheckBoundedValidation(wide, true);
    ASSERT_TRUE(wideStats.NttSteps > 0);
    ASSERT_EQ(wideStats.MaxBits, wideBits + 128);
    mpf_set(candidate.re, wide.GetFoundX().backend());
    mpf_set(candidate.im, wide.GetFoundY().backend());
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(
                    candidate, reference, seed, period, bits, squared.backend(), nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
}

const bool hierarchicalFeatureFinderView32 = TestFramework::RegisterCase(
    "HierarchicalNewton_View32Prefix", CheckHierarchicalFeatureFinderView32, true, "", false);

} // namespace

TEST(HierarchicalNewton_LeastPeriodAndCheckpoint)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_LeastPeriodAndCheckpoint"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
    DeleteFeatureFinderCheckpoint();
    constexpr mp_bitcnt_t bits = 512;
    MPIRPrecision precision{bits};
    const HighPrecision seed{-1}, zero{0}, radius{"0.125"};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::Direct};
    const auto stage = [&](uint64_t period) {
        feature.SetCandidate(seed, zero, period, HDRFloat<double>{}, radius * radius, -3, bits);
        ASSERT_FALSE(feature.IsHierarchical());
    };
    constexpr auto manual = FeatureFinderBackend::HierarchicalReturnMap;
    stage(2);
    // A short period needs no return map. The stored center and the only earlier return are separated.
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, true, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsHierarchical());
    ASSERT_EQ(feature.GetHierarchicalStats()->Jumps, 0u);
    ASSERT_TRUE(feature.GetHierarchicalStats()->BoundedValidation);
    ASSERT_EQ(feature.GetHierarchicalStats()->ValidationSteps, 0u);
    FeatureFinderCheckpointData data{};
    ASSERT_TRUE(FeatureFinderHierarchical::ReadHierarchicalCheckpoint(
        data, FeatureFinderBackend::HierarchicalReturnMap));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(data.innerIteration, 0u);
    ASSERT_TRUE(data.diag.activePrecisionBits > bits);
    stage(2);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsHierarchical());
    ASSERT_EQ(feature.GetHierarchicalStats()->MainPasses, 0u);
    ASSERT_EQ(feature.GetHierarchicalStats()->ValidationSteps, 2u);
    feature.ClearCandidate();
    ASSERT_FALSE(feature.IsHierarchical());
    DeleteFeatureFinderCheckpoint();

    // F4(-1) vanishes but the least period is two. A previous numerical
    // refinement, even a completed file, must not bypass divisor exclusion.
    stage(4);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::CpuST, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsHierarchical());
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(data));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Complete && data.period == 4);
    DeleteFeatureFinderCheckpoint();
    stage(4);
    ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
        feature, manual, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsRefined() || feature.IsHierarchical());
    ASSERT_TRUE(FeatureFinderHierarchical::ReadHierarchicalCheckpoint(
        data, FeatureFinderBackend::HierarchicalReturnMap));
    ASSERT_TRUE(data.phase != FeatureFinderCheckpointPhase::Complete);
    DeleteFeatureFinderCheckpoint();
}

TEST(HierarchicalNewton_Cancellation)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_Cancellation"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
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
                                                 FeatureFinderBackend::HierarchicalReturnMap,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::Save);
    monitor.ResetStopCalculating();
    ASSERT_FALSE(accepted || feature.IsRefined() || feature.IsHierarchical());
    ASSERT_FALSE(std::filesystem::exists(FeatureFinderHierarchicalCheckpointName));
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
}

TEST(HierarchicalNewton_PresentedStatistics)
{
    RenderTests::ScopedDirectory scratch{"HierarchicalNewton_PresentedStatistics"};
    std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
    MPIRPrecision precision{512};
    Fractal camera(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetFeatureFinderBackend(FeatureFinderBackend::HierarchicalReturnMap);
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
    ASSERT_FALSE(snapshot().Facts.LastHierarchicalFeatureFinder.has_value());
    ASSERT_FALSE(polish());
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -3, 512);
    ASSERT_TRUE(polish());
    const auto frame = snapshot();
    ASSERT_TRUE(frame.Facts.LastHierarchicalFeatureFinder.has_value());
    feature.SetCandidate(seed, zero, 4, HDRFloat<double>{}, radius * radius, -3, 512);
    ASSERT_FALSE(polish());
    ASSERT_FALSE(snapshot().Facts.LastHierarchicalFeatureFinder.has_value());
    // Formatting the original frame must not consult the current solver.
    const auto report = Fractal::FormatRenderDetails(frame, false, false);
    ASSERT_TRUE(report.Rendering.contains("Newton fits = "));
    ASSERT_FALSE(report.Reference.contains("Newton fits = "));
    const auto &summary = report.Body;
    ASSERT_TRUE(summary.contains("Last Newton result = Hierarchical,"));
    ASSERT_TRUE(summary.contains("Newton fits = "));
    ASSERT_TRUE(summary.contains("Newton scalar preparation = "));
    ASSERT_TRUE(summary.contains("Newton deferred interiors = "));
    ASSERT_TRUE(summary.contains("period 2, bounded residual and earlier returns, 512-bit target"));
}

} // namespace FractalShark::Tests
