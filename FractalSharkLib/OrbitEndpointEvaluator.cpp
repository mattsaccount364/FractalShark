#include "stdafx.h"

#include "OrbitEndpointEvaluator.h"

#include "AbortMonitor.h"
#include "Exceptions.h"
#include "GpuPrecisionDispatch.h"
#include "MpirOrbitEval.h"

#include "KernelInvoke.h"
#include "KernelInvokeNewton.h"

uint64_t
EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend backend,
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
    return EvaluateCriticalOrbitAndDerivs(workspace,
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

uint64_t
EvaluateCriticalOrbitAndDerivs(HpShark::RefinementWorkspace &workspace,
                               NRInnerLoopBackend backend,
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
    uint64_t completed = 0;

    switch (backend) {
        case NRInnerLoopBackend::GPU: {
            if (static_cast<uint64_t>(coordPrec) > uint64_t{MaxSupportedLimbCount} * 32u)
                throw FractalSharkSeriousException("GPU Newton precision exceeds supported storage");
            auto runGpu = [&]<class NRParams>() {
                const uint64_t requestedPrecisionLimbs = (static_cast<uint64_t>(coordPrec) + 31u) / 32u;
                const uint32_t effectivePrecisionLimbs = GetReferenceEffectivePrecisionLimbs(
                    requestedPrecisionLimbs, NRParams::GlobalNumUint32);
                HpShark::LaunchParams launchParams{0, 0};
                launchParams.Refinement = &workspace;
                completed = HpShark::EvaluateCriticalOrbitAndDerivs_GPU<NRParams>(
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
                    progressCtx,
                    64);
            };
            DispatchByLimbCount<SharkParamsNRFamily>(BitsToSupportedLimbCount(coordPrec), runGpu);
        } break;

        case NRInnerLoopBackend::CpuMT:
            completed = EvaluateCriticalOrbitAndDerivsMT(
                c, period, z, dzdc, d2r, d2i, derivPrec, coordPrec, startIter, onProgress, progressCtx);
            break;

        case NRInnerLoopBackend::CpuST:
            completed = EvaluateCriticalOrbitAndDerivsST(
                c, period, z, dzdc, d2r, d2i, derivPrec, coordPrec, startIter, onProgress, progressCtx);
            break;
    }

    return completed;
}
