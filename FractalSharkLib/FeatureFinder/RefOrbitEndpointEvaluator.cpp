#include "stdafx.h"

#include "FeatureFinder/RefOrbitEndpointEvaluator.h"

#include "AbortMonitor.h"
#include "Exceptions.h"
#include "GpuPrecisionDispatch.h"
#include "MpirOrbitEval.h"

#include "KernelInvoke.h"
#include "KernelInvokeFeatureFinder.h"

#include <chrono>

namespace FractalShark {

uint64_t
EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend backend,
                               const mpf_complex &c,
                               uint64_t period,
                               mpf_complex &z,
                               mpf_complex &dzdc,
                               HDRFloat<double> &d2r,
                               HDRFloat<double> &d2i,
                               mp_bitcnt_t coordPrec,
                               mp_bitcnt_t derivPrec,
                               uint64_t startIter,
                               void (*onProgress)(uint64_t, void *),
                               void *progressCtx)
{
    HpShark::RefinementWorkspace workspace;
    Platform::TaskWorkers workers;
    return EvaluateCriticalOrbitAndDerivs(workers,
                                          workspace,
                                          backend,
                                          c,
                                          period,
                                          z,
                                          dzdc,
                                          d2r,
                                          d2i,
                                          coordPrec,
                                          derivPrec,
                                          startIter,
                                          onProgress,
                                          progressCtx);
}

// A tracked pass exposes the product that actually ran after cooperative
// eligibility checks. Ordinary solves keep the uninstrumented specialization.
template <bool Track>
static uint64_t
RunEndpoint(Platform::TaskWorkers &workers,
            HpShark::RefinementWorkspace &workspace,
            FeatureFinderBackend backend,
            const mpf_complex &c,
            uint64_t period,
            mpf_complex &z,
            mpf_complex &dzdc,
            HDRFloat<double> &d2r,
            HDRFloat<double> &d2i,
            mp_bitcnt_t coordPrec,
            mp_bitcnt_t derivPrec,
            uint64_t startIter,
            void (*onProgress)(uint64_t, void *),
            void *progressCtx,
            FeatureFinderBackend *actual)
{
    uint64_t completed = 0;

    switch (backend) {
        case FeatureFinderBackend::Auto:
        case FeatureFinderBackend::HierarchicalReturnMap:
        case FeatureFinderBackend::HierarchicalCpuST:
        case FeatureFinderBackend::HierarchicalCpuMT:
        case FeatureFinderBackend::HierarchicalGpuDirect:
        case FeatureFinderBackend::HierarchicalGpuNtt:
            // Candidate selection must precede checkpoint loading. Changing
            // CPU/GPU mid-orbit would invalidate the saved arithmetic state.
            throw FractalSharkSeriousException("Unresolved Newton backend");
        case FeatureFinderBackend::GpuNtt:
        case FeatureFinderBackend::GpuDirect:
        case FeatureFinderBackend::GPU: {
            if (static_cast<uint64_t>(coordPrec) > uint64_t{HpShark::MaxSupportedLimbCount} * 32u)
                throw FractalSharkSeriousException("GPU Newton precision exceeds supported storage");
            auto runGpu = [&]<class FeatureFinderParams>() {
                const uint64_t requestedPrecisionLimbs = (static_cast<uint64_t>(coordPrec) + 31u) / 32u;
                const uint32_t effectivePrecisionLimbs = HpShark::GetReferenceEffectivePrecisionLimbs(
                    requestedPrecisionLimbs, FeatureFinderParams::GlobalNumUint32);
                HpShark::LaunchParams launchParams{0, 0};
                launchParams.Refinement = &workspace;
                if (backend == FeatureFinderBackend::GpuNtt)
                    launchParams.Arithmetic = HpShark::OrbitProduct::Transform;
                if (backend == FeatureFinderBackend::GpuDirect)
                    launchParams.Arithmetic = HpShark::OrbitProduct::Complete;
                auto *study = FractalShark::ScopedFeatureFinderStudy::Current();
                HpShark::FeatureFinderPassMeasurements measurements{};
                if (study || Track)
                    launchParams.Measurements = &measurements;
                const auto start =
                    study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                completed = HpShark::EvaluateCriticalOrbitAndDerivs_GPU<FeatureFinderParams>(
                    c.re,
                    c.im,
                    period,
                    z.re,
                    z.im,
                    dzdc.re,
                    dzdc.im,
                    d2r,
                    d2i,
                    launchParams,
                    effectivePrecisionLimbs,
                    startIter,
                    AbortMonitor::GetStopCalculatingGlobal,
                    onProgress,
                    progressCtx);
                if constexpr (Track) {
                    *actual = measurements.Arithmetic == HpShark::OrbitProduct::Complete
                                  ? FeatureFinderBackend::GpuDirect
                                  : FeatureFinderBackend::GpuNtt;
                }
                if (study) {
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    study->Record(measurements,
                                  std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
                                  coordPrec,
                                  FeatureFinderParams::GlobalNumUint32,
                                  effectivePrecisionLimbs,
                                  startIter,
                                  completed,
                                  c,
                                  z,
                                  dzdc,
                                  d2r,
                                  d2i);
                }
            };
            HpShark::DispatchByLimbCount<HpShark::SharkParamsFeatureFinderFamily>(
                HpShark::BitsToSupportedLimbCount(coordPrec), runGpu);
        } break;

        case FeatureFinderBackend::CpuMT:
            completed = EvaluateCriticalOrbitAndDerivsMT(workers,
                                                         c,
                                                         period,
                                                         z,
                                                         dzdc,
                                                         d2r,
                                                         d2i,
                                                         derivPrec,
                                                         coordPrec,
                                                         startIter,
                                                         onProgress,
                                                         progressCtx);
            break;

        case FeatureFinderBackend::CpuST:
            completed = EvaluateCriticalOrbitAndDerivsST(
                c, period, z, dzdc, d2r, d2i, derivPrec, coordPrec, startIter, onProgress, progressCtx);
            break;
    }

    return completed;
}

uint64_t
EvaluateCriticalOrbitAndDerivs(Platform::TaskWorkers &workers,
                               HpShark::RefinementWorkspace &workspace,
                               FeatureFinderBackend backend,
                               const mpf_complex &c,
                               uint64_t period,
                               mpf_complex &z,
                               mpf_complex &dzdc,
                               HDRFloat<double> &d2r,
                               HDRFloat<double> &d2i,
                               mp_bitcnt_t coordPrec,
                               mp_bitcnt_t derivPrec,
                               uint64_t startIter,
                               void (*onProgress)(uint64_t, void *),
                               void *progressCtx)
{
    return RunEndpoint<false>(workers,
                              workspace,
                              backend,
                              c,
                              period,
                              z,
                              dzdc,
                              d2r,
                              d2i,
                              coordPrec,
                              derivPrec,
                              startIter,
                              onProgress,
                              progressCtx,
                              nullptr);
}

uint64_t
EvaluateCriticalOrbitAndDerivsTracked(Platform::TaskWorkers &workers,
                                      HpShark::RefinementWorkspace &workspace,
                                      FeatureFinderBackend backend,
                                      const mpf_complex &c,
                                      uint64_t period,
                                      mpf_complex &z,
                                      mpf_complex &dzdc,
                                      HDRFloat<double> &d2r,
                                      HDRFloat<double> &d2i,
                                      mp_bitcnt_t coordPrec,
                                      mp_bitcnt_t derivPrec,
                                      uint64_t startIter,
                                      void (*onProgress)(uint64_t, void *),
                                      void *progressCtx,
                                      FeatureFinderBackend &actual)
{
    actual = backend;
    return RunEndpoint<true>(workers,
                             workspace,
                             backend,
                             c,
                             period,
                             z,
                             dzdc,
                             d2r,
                             d2i,
                             coordPrec,
                             derivPrec,
                             startIter,
                             onProgress,
                             progressCtx,
                             &actual);
}

} // namespace FractalShark
