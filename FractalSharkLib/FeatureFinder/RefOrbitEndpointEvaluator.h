#pragma once

#include "TaskWorkers.h"

// Thin dispatcher that evaluates the critical orbit z=z²+c for `period`
// iterations, computing z + dzdc (MPIR) + d2 (HDRFloat).  Dispatches to
// GPU, CPU multi-threaded, or CPU single-threaded backend.
//
// This consolidates the backend-selection logic that was duplicated in
// FeatureFinder's main NR loop and final correction pass.

#include "FeatureFinder/FeatureFinderMode.h"
#include "HDRFloat.h"
#include "LaunchParams.h"
#include "MpirComplex.h"

#include <cstdint>

namespace FractalShark {

// A synchronous diagnostic sink for the calling thread. The solver retains ownership
// of the values, which can be overwritten as soon as Record returns. No observation
// changes the chunk boundaries, progress callbacks or numerical state.
class ScopedFeatureFinderStudy {
public:
    ScopedFeatureFinderStudy() : m_Previous{s_Current} { s_Current = this; }
    virtual ~ScopedFeatureFinderStudy() { s_Current = m_Previous; }
    ScopedFeatureFinderStudy(const ScopedFeatureFinderStudy &) = delete;
    ScopedFeatureFinderStudy &operator=(const ScopedFeatureFinderStudy &) = delete;

    static ScopedFeatureFinderStudy *
    Current()
    {
        return s_Current;
    }
    virtual void Record(const HpShark::FeatureFinderPassMeasurements &measurements,
                        uint64_t elapsedNs,
                        uint64_t bits,
                        uint32_t storage,
                        uint32_t active,
                        uint64_t start,
                        uint64_t completed,
                        const mpf_complex &parameter,
                        const mpf_complex &value,
                        const mpf_complex &slope,
                        const HDRFloat<double> &curvatureReal,
                        const HDRFloat<double> &curvatureImag) = 0;

private:
    inline static thread_local ScopedFeatureFinderStudy *s_Current{};
    ScopedFeatureFinderStudy *m_Previous;
};

} // namespace FractalShark

// Evaluate the critical orbit z=z²+c (with dzdc and d2 derivatives) for
// `period` iterations using the specified backend.
//
// coordPrec / derivPrec: MPIR bit precision for coordinate and derivative
//                          computations.  coordPrec is also used to select
//                          the GPU SharkParamsNR limb-count.
//
// startIter:  When > 0, z/dzdc/d2 must contain state at that iteration
//             (checkpoint resume).
//
// onProgress / progressCtx: Optional callback invoked periodically with the
//                           current iteration count.
//
// Returns the number of iterations completed (== period if finished,
// < period if aborted).
namespace FractalShark {

uint64_t EvaluateCriticalOrbitAndDerivs(Platform::TaskWorkers &workers,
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
                                        void *progressCtx);

// Returns the executed engine even when automatic GPU selection falls
// back from a complete product to a transform.
uint64_t EvaluateCriticalOrbitAndDerivsTracked(Platform::TaskWorkers &workers,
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
                                               FeatureFinderBackend &actual);

uint64_t EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend backend,
                                        const mpf_complex &c,
                                        uint64_t period,
                                        mpf_complex &z,
                                        mpf_complex &dzdc,
                                        HDRFloat<double> &d2r,
                                        HDRFloat<double> &d2i,
                                        mp_bitcnt_t coordPrec,
                                        mp_bitcnt_t derivPrec,
                                        uint64_t startIter = 0,
                                        void (*onProgress)(uint64_t, void *) = nullptr,
                                        void *progressCtx = nullptr);

} // namespace FractalShark
