#include "TestFeatureFinder.h"

#include "Tests.h"

#include "BenchmarkTimer.h"
#include "ConsoleLog.h"
#include "DebugChecksumHost.h"
#include "HDRFloat.h"
#include "HighPrecision.h"
#include "HpSharkFloat.h"
#include "HpSharkTestConfig.h"
#include "KernelInvoke.h"
#include "KernelInvokeFeatureFinder.h"
#include "KernelInvokeReferenceCache.h"
#include "KernelInvokeReferenceSetup.h"
#include "MpirOrbitEval.h"
#include "PerfTimingResult.h"
#include "RefOrbitAudit.h"
#include "ReferenceReferenceOrbit2.h"
#include "TestTracker.h"

#include "Arithmetic.h"
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

// Wrapper around shared ST/MT orbit eval for the test benchmark.
namespace HpShark::Tests {

static void
RunMpirOrbitWithD2(mpf_t cR,
                   mpf_t cI,
                   uint64_t period,
                   mpf_t outZR,
                   mpf_t outZI,
                   mpf_t outDzdcR,
                   mpf_t outDzdcI,
                   FractalShark::HDRFloat<double> &d2rOut,
                   FractalShark::HDRFloat<double> &d2iOut,
                   bool useMpirMultithreading)
{
    const mp_bitcnt_t prec = mpf_get_prec(cR);

    FractalShark::mpf_complex c_coord;
    FractalShark::mpf_complex_init(c_coord, prec);
    mpf_set(c_coord.re, cR);
    mpf_set(c_coord.im, cI);

    FractalShark::mpf_complex z_coord, dzdc_deriv;
    FractalShark::mpf_complex_init(z_coord, prec);
    FractalShark::mpf_complex_init(dzdc_deriv, prec);

    if (useMpirMultithreading) {
        EvaluateCriticalOrbitAndDerivsMT(
            c_coord, period, z_coord, dzdc_deriv, d2rOut, d2iOut, prec, prec, 0, nullptr, nullptr);
    } else {
        EvaluateCriticalOrbitAndDerivsST(
            c_coord, period, z_coord, dzdc_deriv, d2rOut, d2iOut, prec, prec, 0, nullptr, nullptr);
    }

    mpf_set(outZR, z_coord.re);
    mpf_set(outZI, z_coord.im);
    mpf_set(outDzdcR, dzdc_deriv.re);
    mpf_set(outDzdcI, dzdc_deriv.im);

    FractalShark::mpf_complex_clear(z_coord);
    FractalShark::mpf_complex_clear(dzdc_deriv);
    FractalShark::mpf_complex_clear(c_coord);
}

// Compute Newton step: step = z / dzdc (complex division via separate reals).
// Returns false if dzdc is zero.
static bool
ComputeNewtonStep(mpf_t zR,
                  mpf_t zI,
                  mpf_t dzdcR,
                  mpf_t dzdcI,
                  mpf_t stepR,
                  mpf_t stepI,
                  mpf_t denom,
                  mpf_t t1,
                  mpf_t t2)
{
    // denom = |dzdc|^2 = dzdcR^2 + dzdcI^2
    mpf_mul(t1, dzdcR, dzdcR);
    mpf_mul(t2, dzdcI, dzdcI);
    mpf_add(denom, t1, t2);
    if (mpf_cmp_ui(denom, 0) == 0)
        return false;

    // stepR = (zR*dzdcR + zI*dzdcI) / denom
    mpf_mul(t1, zR, dzdcR);
    mpf_mul(t2, zI, dzdcI);
    mpf_add(stepR, t1, t2);
    mpf_div(stepR, stepR, denom);

    // stepI = (zI*dzdcR - zR*dzdcI) / denom
    mpf_mul(t1, zI, dzdcR);
    mpf_mul(t2, zR, dzdcI);
    mpf_sub(stepI, t1, t2);
    mpf_div(stepI, stepI, denom);

    return true;
}

// Check Imagina convergence: err = |step|^4 * |d2|^2 / |dzdc|^2.
// Returns the exponent of err for threshold comparison.
static int
ComputeImaginaError(mpf_t stepR,
                    mpf_t stepI,
                    FractalShark::HDRFloat<double> d2r,
                    FractalShark::HDRFloat<double> d2i,
                    FractalShark::HDRFloat<double> dzdcNorm,
                    mpf_t normStep,
                    mpf_t t1,
                    mpf_t t2,
                    FractalShark::HDRFloat<double> &err_out)
{

    mpf_mul(t1, stepR, stepR);
    mpf_mul(t2, stepI, stepI);
    mpf_add(normStep, t1, t2); // |step|^2

    FractalShark::HDRFloat<double> normStep_hdr(normStep);
    HdrReduce(normStep_hdr);
    FractalShark::HDRFloat<double> normStep2 = normStep_hdr.square(); // |step|^4
    HdrReduce(normStep2);

    FractalShark::HDRFloat<double> d2Norm = d2r.square() + d2i.square(); // |d2|^2
    HdrReduce(d2Norm);

    err_out = (normStep2 * d2Norm) / dzdcNorm;
    HdrReduce(err_out);

    return (int)err_out.getExp();
}

template <class SharkFloatParams, Operator referenceOperator>
static bool
RunFeatureFinderTest(TestTracker &Tests,
                     int testBase,
                     const char *testName,
                     mpf_t mpfCReal,
                     mpf_t mpfCImag,
                     uint64_t period,
                     const HpShark::LaunchParams &launchParams,
                     uint64_t iterCountOverride,
                     uint32_t effectiveLimbs,
                     int numRepeats)
{
    static_assert(IsReferenceOrbitOperator<referenceOperator>);

    const auto &testParams = Tests.GetTestParams();

    std::cout << "LaunchParams: " << launchParams.ToString() << std::endl;

    // iterCountOverride > 0: perf-only mode (run exactly that many orbit iterations, no convergence).
    // iterCountOverride == 0: convergence mode (use actual period, run Newton iterations to converge).
    const bool perfOnly = (iterCountOverride > 0);
    if (perfOnly) {
        std::cout << testName << ": PERF-ONLY mode, iterationCount " << iterCountOverride << " (period "
                  << period << "), repeats " << numRepeats << std::endl;
        period = iterCountOverride;
    } else {
        std::cout << testName << ": Convergence mode, period " << period << " iterations";
        if (numRepeats > 1) {
            std::cout << " (NumIters=" << numRepeats << " ignored in convergence mode)";
        }
        std::cout << std::endl;
        numRepeats = 1; // convergence always runs once
    }

    const uint32_t maxNewtonIters = perfOnly ? static_cast<uint32_t>(numRepeats) : 32;
    const int precBits = static_cast<int>(effectiveLimbs * 32u);
    const int targetExp = precBits * 2;

    // Shared temporaries for Newton step computation
    mpf_t stepR, stepI, denom, t1, t2, normStep;
    mpf_init(stepR);
    mpf_init(stepI);
    mpf_init(denom);
    mpf_init(t1);
    mpf_init(t2);
    mpf_init(normStep);

    // ========== Newton refinement setup ==========
    mpf_t cR, cI;
    mpf_init(cR);
    mpf_init(cI);
    mpf_set(cR, mpfCReal);
    mpf_set(cI, mpfCImag);

    mpf_t zR, zI, dzdcR, dzdcI;
    mpf_init(zR);
    mpf_init(zI);
    mpf_init(dzdcR);
    mpf_init(dzdcI);

    auto hpCR = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpCI = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpZR = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpZI = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpDzdcR = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpDzdcI = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    DebugHostCombo<SharkFloatParams> debugHostCombo;

    // MPIR comparison temporaries
    mpf_t mpirZR, mpirZI, mpirDzdcR, mpirDzdcI;
    mpf_init(mpirZR);
    mpf_init(mpirZI);
    mpf_init(mpirDzdcR);
    mpf_init(mpirDzdcI);

    mpf_t difference;
    mpf_init(difference);

    // Tolerance for per-iteration comparison
    const int singleOpMargin = 98;
    int logPeriod = 1;
    {
        uint64_t p = period;
        while (p > 1) {
            p >>= 1;
            ++logPeriod;
        }
    }
    const int toleranceBits = precBits - singleOpMargin * logPeriod;

    mpf_t tolerance, absDiff, absRef, relError;
    mpf_init(tolerance);
    mpf_init(absDiff);
    mpf_init(absRef);
    mpf_init(relError);
    mpf_set_ui(tolerance, 1);
    mpf_div_2exp(tolerance, tolerance, toleranceBits);

    bool cpuVerified = true;
    bool gpuVerified = true;
    uint32_t replayed = 0;
    bool gpuCompletedPeriod = true;
    uint32_t hpConvergedIter = maxNewtonIters;

    // Per-iteration time tracking for summary table
    std::vector<PerfTimingResult> perIterTimings;

    // GPU comparison temporaries
    mpf_t gpuZR, gpuZI, gpuDzdcR, gpuDzdcI;
    mpf_init(gpuZR);
    mpf_init(gpuZI);
    mpf_init(gpuDzdcR);
    mpf_init(gpuDzdcI);

    // MPIR and fused arithmetic round at different points. Near a root,
    // |z| can be as small as the absolute rounding error, so a failed
    // relative comparison needs an independent check of the recurrence.
    const auto compareComponent = [&](const char *backend,
                                      uint32_t iteration,
                                      const char *component,
                                      const mpf_t actual,
                                      const mpf_t reference) {
        mpf_sub(difference, actual, reference);
        mpf_abs(absDiff, difference);
        mpf_abs(absRef, reference);
        const bool relative = mpf_sgn(absRef) != 0;
        if (relative)
            mpf_div(relError, absDiff, absRef);
        const bool agrees = mpf_cmp(relative ? relError : absDiff, tolerance) <= 0;
        if (!agrees) {
            char message[256];
            gmp_snprintf(
                message,
                sizeof(message),
                "%s iter %u %s needs integer replay (MPIR %+.6Fe, diff %+.6Fe, %s tolerance 2^-%d)",
                backend,
                iteration,
                component,
                reference,
                difference,
                relative ? "relative" : "absolute",
                toleranceBits);
            FractalShark::Log::Write(message, __FILE__, __LINE__);
        }
        return agrees;
    };
    const auto compareEndpoint = [&](const char *backend,
                                     uint32_t iteration,
                                     const mpf_t x,
                                     const mpf_t y,
                                     const mpf_t u,
                                     const mpf_t v) {
        bool agrees = compareComponent(backend, iteration, "z.real", x, mpirZR);
        agrees &= compareComponent(backend, iteration, "z.imag", y, mpirZI);
        agrees &= compareComponent(backend, iteration, "dzdc.real", u, mpirDzdcR);
        agrees &= compareComponent(backend, iteration, "dzdc.imag", v, mpirDzdcI);
        return agrees;
    };

    RefOrbitAudit audit(testParams.IsMpirEnabled() ? "mpirNewton" : "gpuNewton",
                        SharkFloatParams::GlobalNumUint32,
                        effectiveLimbs,
                        period);
    // ========== Lockstep Newton refinement ==========
    for (uint32_t it = 0; it < maxNewtonIters; ++it) {
        std::cout << "  " << testName << " Newton iter " << it << std::endl;

        PerfTimingResult iterTiming;
        std::unique_ptr<HpShark::NTT::ReferencePreparedTables<SharkFloatParams>> preparedTables;
        if (testParams.m_TestReferenceImpl || HpShark::TestGpu) {
            hpCR->MpfToHpGpu(cR, InjectNoiseInLowOrder::Disable);
            hpCI->MpfToHpGpu(cI, InjectNoiseInLowOrder::Disable);
            preparedTables = HpShark::NTT::PrepareOrLoadHpSharkReferenceTables<SharkFloatParams>(
                launchParams, *hpCR, *hpCI, effectiveLimbs, testBase, it);
        }

        // The independent MPIR baseline also drives the correction when enabled.
        FractalShark::HDRFloat<double> mpirD2r{}, mpirD2i{};
        if (testParams.IsMpirEnabled()) {
            FractalShark::BenchmarkTimer mpirTimer;
            mpirTimer.StartTimer();
            RunMpirOrbitWithD2(cR,
                               cI,
                               period,
                               mpirZR,
                               mpirZI,
                               mpirDzdcR,
                               mpirDzdcI,
                               mpirD2r,
                               mpirD2i,
                               testParams.UseMpirMultithreading());
            mpirTimer.StopTimer();
            const double mpirMs = static_cast<double>(mpirTimer.GetDeltaInMs());
            iterTiming.hostMs = mpirMs;
            std::cout << "    MPIR inner loop timeMs: " << mpirMs << std::endl;
        }

        // ---- Selected CPU reference inner loop (if TestReferenceImpl) ----
        typename SharkFloatParams::Float hpD2r{}, hpD2i{};
        if (testParams.m_TestReferenceImpl) {
            FractalShark::BenchmarkTimer cpuTimer;
            cpuTimer.StartTimer();
            EvaluateOrbitAndDerivative2<SharkFloatParams>(hpCR.get(),
                                                          hpCI.get(),
                                                          period,
                                                          hpZR.get(),
                                                          hpZI.get(),
                                                          hpDzdcR.get(),
                                                          hpDzdcI.get(),
                                                          &hpD2r,
                                                          &hpD2i,
                                                          effectiveLimbs,
                                                          debugHostCombo,
                                                          preparedTables.get(),
                                                          testParams.m_VerboseMode);
            cpuTimer.StopTimer();
            const double cpuMs = static_cast<double>(cpuTimer.GetDeltaInMs());
            iterTiming.cpuMs = cpuMs;
            constexpr const char *cpuReferenceLabel = "CPU reference";
            std::cout << "    " << cpuReferenceLabel << " inner loop timeMs: " << cpuMs << std::endl;

            hpZR->HpGpuToMpf(zR);
            hpZI->HpGpuToMpf(zI);
            hpDzdcR->HpGpuToMpf(dzdcR);
            hpDzdcI->HpGpuToMpf(dzdcI);
        }

        // ---- Selected GPU reference inner loop (if TestGpu) — same c as MPIR ----
        FractalShark::HDRFloat<double> gpuD2r{}, gpuD2i{};
        if constexpr (HpShark::TestGpu) {
            {
                FractalShark::BenchmarkTimer gpuTimer;
                gpuTimer.StartTimer();
                uint64_t gpuIterationsCompleted = 0;
                gpuIterationsCompleted =
                    HpShark::EvaluateCriticalOrbitAndDerivs_GPU<SharkFloatParams>(cR,
                                                                                  cI,
                                                                                  period,
                                                                                  gpuZR,
                                                                                  gpuZI,
                                                                                  gpuDzdcR,
                                                                                  gpuDzdcI,
                                                                                  gpuD2r,
                                                                                  gpuD2i,
                                                                                  launchParams,
                                                                                  preparedTables.get(),
                                                                                  0,
                                                                                  nullptr,
                                                                                  nullptr,
                                                                                  nullptr);
                gpuTimer.StopTimer();
                const double gpuMs = static_cast<double>(gpuTimer.GetDeltaInMs());
                iterTiming.gpuMs = gpuMs;
                gpuCompletedPeriod &= gpuIterationsCompleted == period;
                constexpr const char *gpuReferenceLabel = "GPU reference";
                std::cout << "    " << gpuReferenceLabel << " inner loop timeMs: " << gpuMs
                          << ", completed " << gpuIterationsCompleted << " of " << period << std::endl;
            }

            // A short evaluation is neither a valid timing sample nor a Newton endpoint.
            if (!gpuCompletedPeriod)
                break;
            audit.Pair("parameter", it, cR, cI);
            audit.Pair("gpuZ", it, gpuZR, gpuZI);
            audit.Pair("gpuD", it, gpuDzdcR, gpuDzdcI);
            if (testParams.IsMpirEnabled()) {
                audit.Pair("hostZ", it, mpirZR, mpirZI);
                audit.Pair("hostD", it, mpirDzdcR, mpirDzdcI);
            }
        }

        if (testParams.IsMpirEnabled()) {
            const bool cpuAgrees =
                !testParams.m_TestReferenceImpl || compareEndpoint("CPU", it, zR, zI, dzdcR, dzdcI);
            const bool gpuAgrees =
                !HpShark::TestGpu || compareEndpoint("GPU", it, gpuZR, gpuZI, gpuDzdcR, gpuDzdcI);
            // Both paths implement the same fused arithmetic. If either
            // disagrees, verify all four components of every participating
            // endpoint against a single exact replay of this seed. Agreement
            // between the two implementations alone cannot pass the test.
            if (!cpuAgrees || !gpuAgrees) {
                const FusedReplay replay(*hpCR, *hpCI, effectiveLimbs, period);
                if (testParams.m_TestReferenceImpl)
                    cpuVerified &= replay.Matches(zR, zI, dzdcR, dzdcI);
                if constexpr (HpShark::TestGpu)
                    gpuVerified &= replay.Matches(gpuZR, gpuZI, gpuDzdcR, gpuDzdcI);
                ++replayed;
            }
        }

        perIterTimings.push_back(iterTiming);
        // A prefix of the critical orbit is a workload, not the requested
        // periodic equation. Every repetition must see the original seed.
        if (perfOnly)
            continue;

        // Newton step + convergence: use best available results (MPIR > GPU)
        // Select source of z/dzdc/d2 for Newton step
        const bool hasSource = testParams.IsMpirEnabled() || HpShark::TestGpu;
        if (hasSource) {
            mpf_t &useZR = testParams.IsMpirEnabled() ? mpirZR : gpuZR;
            mpf_t &useZI = testParams.IsMpirEnabled() ? mpirZI : gpuZI;
            mpf_t &useDzdcR = testParams.IsMpirEnabled() ? mpirDzdcR : gpuDzdcR;
            mpf_t &useDzdcI = testParams.IsMpirEnabled() ? mpirDzdcI : gpuDzdcI;
            const FractalShark::HDRFloat<double> &useD2r = testParams.IsMpirEnabled() ? mpirD2r : gpuD2r;
            const FractalShark::HDRFloat<double> &useD2i = testParams.IsMpirEnabled() ? mpirD2i : gpuD2i;

            FractalShark::HDRFloat<double> slopeReal(useDzdcR), slopeImag(useDzdcI);
            HdrReduce(slopeReal);
            HdrReduce(slopeImag);
            FractalShark::HDRFloat<double> dzdcNorm = slopeReal.square() + slopeImag.square();
            HdrReduce(dzdcNorm);
            if (dzdcNorm.getMantissa() == 0.0) {
                std::cout << "    break: dzdcNorm==0" << std::endl;
                break;
            }

            if (!ComputeNewtonStep(useZR, useZI, useDzdcR, useDzdcI, stepR, stepI, denom, t1, t2)) {
                std::cout << "    break: denom==0" << std::endl;
                break;
            }

            mpf_sub(cR, cR, stepR);
            mpf_sub(cI, cI, stepI);

            FractalShark::HDRFloat<double> err{};
            const int e =
                ComputeImaginaError(stepR, stepI, useD2r, useD2i, dzdcNorm, normStep, t1, t2, err);

            std::cout << "    err=" << err.template ToString<false>() << " err_exp2=" << e
                      << " targetExp2=" << targetExp << std::endl;
            if (-e >= targetExp) {
                hpConvergedIter = it;
                break;
            }
        }
    }

    if (!perfOnly && gpuCompletedPeriod)
        audit.Pair("candidate", hpConvergedIter, cR, cI);
    // Final correction pass using the selected CPU reference.
    if (!perfOnly && gpuCompletedPeriod && testParams.m_TestReferenceImpl) {
        hpCR->MpfToHpGpu(cR, InjectNoiseInLowOrder::Disable);
        hpCI->MpfToHpGpu(cI, InjectNoiseInLowOrder::Disable);
        auto preparedTables = HpShark::NTT::PrepareOrLoadHpSharkReferenceTables<SharkFloatParams>(
            launchParams, *hpCR, *hpCI, effectiveLimbs, testBase, maxNewtonIters);

        typename SharkFloatParams::Float finalD2r{}, finalD2i{};
        EvaluateOrbitAndDerivative2<SharkFloatParams>(hpCR.get(),
                                                      hpCI.get(),
                                                      period,
                                                      hpZR.get(),
                                                      hpZI.get(),
                                                      hpDzdcR.get(),
                                                      hpDzdcI.get(),
                                                      &finalD2r,
                                                      &finalD2i,
                                                      effectiveLimbs,
                                                      debugHostCombo,
                                                      preparedTables.get(),
                                                      testParams.m_VerboseMode);

        hpZR->HpGpuToMpf(zR);
        hpZI->HpGpuToMpf(zI);
        hpDzdcR->HpGpuToMpf(dzdcR);
        hpDzdcI->HpGpuToMpf(dzdcI);

        if (ComputeNewtonStep(zR, zI, dzdcR, dzdcI, stepR, stepI, denom, t1, t2)) {
            mpf_sub(cR, cR, stepR);
            mpf_sub(cI, cI, stepI);
        }
    }

    // ========== Report results ==========
    std::cout << "\n" << testName << " RESULTS:" << std::endl;
    if (!perfOnly && hpConvergedIter < maxNewtonIters)
        std::cout << testName << ": converged after " << hpConvergedIter + 1 << " iterations\n";
    constexpr const char *cpuReferenceLabel = "CPU reference";
    if (testParams.IsMpirEnabled() && testParams.m_TestReferenceImpl)
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << testName << ": CPU reference per-iteration z/dzdc (integer replays=" << replayed << ") "
            << (cpuVerified ? "PASS" : "FAIL");
    if (HpShark::TestGpu && testParams.IsMpirEnabled())
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << testName << ": GPU per-iteration z/dzdc (integer replays=" << replayed << ") "
            << (gpuVerified && gpuCompletedPeriod ? "PASS" : "FAIL");

    // Always print the summary table (internal — no caller table needed)
    if (!perIterTimings.empty() && gpuCompletedPeriod)
        PrintPerfSummaryTable(
            testName, testParams.UseMpirMultithreading(), perIterTimings, "MPIR", cpuReferenceLabel);

    // In perf-only mode, skip convergence test (it's expected not to converge)
    if (!perfOnly) {
        std::string convName = std::string(testName) + "_Convergence";
        if (hpConvergedIter < maxNewtonIters) {
            Tests.MarkSuccess(nullptr, testBase + 0, convName);
        } else {
            Tests.MarkFailed(nullptr, testBase + 0, convName, "did not converge", "maxNewtonIters");
        }
    }

    // Check per-iteration z/dzdc tolerance
    if (testParams.m_TestReferenceImpl && testParams.IsMpirEnabled()) {
        std::string tolName = std::string(testName) + "_CpuPerIterTolerance";
        char tolStr[256];
        gmp_snprintf(tolStr, sizeof(tolStr), "2^-(exponent:%d)", toleranceBits);
        if (cpuVerified) {
            Tests.MarkSuccess(nullptr, testBase + 1, tolName);
        } else {
            Tests.MarkFailed(
                nullptr, testBase + 1, tolName, "CPU endpoint differs from exact fused replay", tolStr);
        }
    }

    if constexpr (HpShark::TestGpu) {
        std::string tolName = std::string(testName) +
                              (testParams.IsMpirEnabled() ? "_GpuPerIterTolerance" : "_GpuCompletion");
        if (!testParams.IsMpirEnabled())
            std::cout << "MPIR tolerance checks skipped (MPIR disabled).\n";
        char tolStr[256];
        gmp_snprintf(tolStr, sizeof(tolStr), "2^-(exponent:%d)", toleranceBits);
        if (gpuCompletedPeriod && gpuVerified) {
            Tests.MarkSuccess(nullptr, testBase + 2, tolName);
        } else {
            const char *message =
                gpuCompletedPeriod
                    ? "GPU endpoint differs from exact fused replay"
                    : "GPU reference implementation did not complete the requested period";
            Tests.MarkFailed(nullptr, testBase + 2, tolName, message, tolStr);
        }
    }

    // Cleanup
    mpf_clear(cR);
    mpf_clear(cI);
    mpf_clear(zR);
    mpf_clear(zI);
    mpf_clear(dzdcR);
    mpf_clear(dzdcI);
    mpf_clear(stepR);
    mpf_clear(stepI);
    mpf_clear(denom);
    mpf_clear(t1);
    mpf_clear(t2);
    mpf_clear(normStep);
    mpf_clear(mpirZR);
    mpf_clear(mpirZI);
    mpf_clear(mpirDzdcR);
    mpf_clear(mpirDzdcI);
    mpf_clear(difference);
    mpf_clear(gpuZR);
    mpf_clear(gpuZI);
    mpf_clear(gpuDzdcR);
    mpf_clear(gpuDzdcI);
    mpf_clear(tolerance);
    mpf_clear(absDiff);
    mpf_clear(absRef);
    mpf_clear(relError);

    return Tests.CheckAllTestsPassed();
}

template <class SharkFloatParams, Operator referenceOperator>
bool
TestFeatureFinderView5(TestTracker &Tests,
                       int testBase,
                       const HpShark::LaunchParams &launchParams,
                       uint64_t iterCountOverride,
                       uint32_t effectiveLimbs,
                       int numRepeats)
{
    const char *cRealStr =
        "-5."
        "48205748070475708458212567546733029376699274622882453824444834594995999680895291"
        "29972505947379718e-01";
    const char *cImagStr =
        "-5."
        "77570838903603842805108982201850558675551728458255317158378952895736909832155423"
        "61901805676878083e-01";

    constexpr uint64_t expectedPeriod = 16045;

    mpf_set_default_prec(HpSharkFloat<SharkFloatParams>::DefaultMpirBits);

    mpf_t mpfCReal, mpfCImag;
    mpf_init(mpfCReal);
    mpf_init(mpfCImag);
    mpf_set_str(mpfCReal, cRealStr, 10);
    mpf_set_str(mpfCImag, cImagStr, 10);

    bool result = RunFeatureFinderTest<SharkFloatParams, referenceOperator>(Tests,
                                                                            testBase,
                                                                            "NR_View5",
                                                                            mpfCReal,
                                                                            mpfCImag,
                                                                            expectedPeriod,
                                                                            launchParams,
                                                                            iterCountOverride,
                                                                            effectiveLimbs,
                                                                            numRepeats);

    mpf_clear(mpfCReal);
    mpf_clear(mpfCImag);
    return result;
}

template <class SharkFloatParams, Operator referenceOperator>
bool
TestFeatureFinderView30(TestTracker &Tests,
                        int testBase,
                        const HpShark::LaunchParams &launchParams,
                        uint64_t iterCountOverride,
                        int numRepeats)
{
#include "LargeCoords30.h"

    constexpr uint64_t expectedPeriod = 669772;

    mpf_set_default_prec(HpSharkFloat<SharkFloatParams>::DefaultMpirBits);

    mpf_t mpfCReal, mpfCImag;
    FractalShark::Hex64StringToMpf_Exact(strXHex, mpfCReal);
    FractalShark::Hex64StringToMpf_Exact(strYHex, mpfCImag);

    bool result =
        RunFeatureFinderTest<SharkFloatParams, referenceOperator>(Tests,
                                                                  testBase,
                                                                  "NR_View30",
                                                                  mpfCReal,
                                                                  mpfCImag,
                                                                  expectedPeriod,
                                                                  launchParams,
                                                                  iterCountOverride,
                                                                  SharkFloatParams::GlobalNumUint32,
                                                                  numRepeats);

    mpf_clear(mpfCReal);
    mpf_clear(mpfCImag);
    return result;
}

template <class SharkFloatParams, Operator referenceOperator>
bool
TestFeatureFinderView32(TestTracker &Tests,
                        int testBase,
                        const HpShark::LaunchParams &launchParams,
                        uint64_t iterCountOverride,
                        int numRepeats)
{
#include "LargeCoords32.h"

    constexpr uint64_t expectedPeriod = 27'209'300;

    mpf_set_default_prec(HpSharkFloat<SharkFloatParams>::DefaultMpirBits);

    mpf_t mpfCReal, mpfCImag;
    mpf_init(mpfCReal);
    mpf_init(mpfCImag);
    mpf_set_str(mpfCReal, strX, 10);
    mpf_set_str(mpfCImag, strY, 10);

    bool result =
        RunFeatureFinderTest<SharkFloatParams, referenceOperator>(Tests,
                                                                  testBase,
                                                                  "NR_View32",
                                                                  mpfCReal,
                                                                  mpfCImag,
                                                                  expectedPeriod,
                                                                  launchParams,
                                                                  iterCountOverride,
                                                                  SharkFloatParams::GlobalNumUint32,
                                                                  numRepeats);

    mpf_clear(mpfCReal);
    mpf_clear(mpfCImag);
    return result;
}

template bool TestFeatureFinderView5<SharkParamsFeatureFinder7, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder1, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder2, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder3, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder4, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder5, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder6, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder8, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder9, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder10, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder11, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView5<SharkParamsFeatureFinder12, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, uint32_t, int);
template bool TestFeatureFinderView30<SharkParamsFeatureFinder7, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, int);
template bool TestFeatureFinderView32<SharkParamsFeatureFinder9, Operator::ReferenceOrbit2>(
    TestTracker &, int, const HpShark::LaunchParams &, uint64_t, int);

} // namespace HpShark::Tests
