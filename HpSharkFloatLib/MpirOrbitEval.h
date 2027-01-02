#pragma once

#include "FeatureFinderObservations.h"
#include "TaskWorkers.h"

// Shared multi-threaded MPIR orbit evaluation with derivatives.
// Used by both FeatureFinder (production) and TestFeatureFinder (test benchmark).

#include "HDRFloat.h"
#include "MpirComplex.h"

#include <atomic>
#include <cstdint>

// Multi-threaded MPIR orbit: z=z^2+c for `period` iterations with dzdc and d2.
// Uses 7 spin-locked worker threads for parallel MPIR multiplies.
// When startIter > 0, z_coord/dzdc_deriv/d2r_hdr/d2i_hdr must contain the
// state at iteration startIter (i.e., restored from a checkpoint).
// onProgress receives the current count at fixed Newton checkpoint boundaries.
// Returns the number of iterations completed (== period if finished,
// < period if aborted via AbortMonitor).
namespace FractalShark {

uint64_t EvaluateCriticalOrbitAndDerivsMT(Platform::TaskWorkers &team,
                                          const mpf_complex &cCoord,
                                          uint64_t period,
                                          mpf_complex &zCoord,
                                          mpf_complex &dzdcDeriv,
                                          HDRFloat<double> &d2rHdr,
                                          HDRFloat<double> &d2iHdr,
                                          mp_bitcnt_t derivPrec,
                                          mp_bitcnt_t coordPrec,
                                          uint64_t startIter,
                                          void (*onProgress)(uint64_t, void *),
                                          void *progressContext);

// Standalone evaluation without a longer-lived refinement owner.
uint64_t EvaluateCriticalOrbitAndDerivsMT(const mpf_complex &cCoord,
                                          uint64_t period,
                                          mpf_complex &zCoord,
                                          mpf_complex &dzdcDeriv,
                                          HDRFloat<double> &d2rHdr,
                                          HDRFloat<double> &d2iHdr,
                                          mp_bitcnt_t derivPrec,
                                          mp_bitcnt_t coordPrec,
                                          uint64_t startIter,
                                          void (*onProgress)(uint64_t, void *),
                                          void *progressContext);

// Single-threaded MPIR orbit: same math as MT but all multiplies sequential.
uint64_t EvaluateCriticalOrbitAndDerivsST(const mpf_complex &cCoord,
                                          uint64_t period,
                                          mpf_complex &zCoord,
                                          mpf_complex &dzdcDeriv,
                                          HDRFloat<double> &d2rHdr,
                                          HDRFloat<double> &d2iHdr,
                                          mp_bitcnt_t derivPrec,
                                          mp_bitcnt_t coordPrec,
                                          uint64_t startIter,
                                          void (*onProgress)(uint64_t, void *),
                                          void *progressContext);

// An acceptance scan at full guarded precision needs the ordinary Z and
// first derivative words, including at a checkpoint or divisor boundary.
uint64_t EvaluateFeatureFinderValidationST(const mpf_complex &parameter,
                                           uint64_t end,
                                           mpf_complex &z,
                                           mpf_complex &slope,
                                           mp_bitcnt_t bits,
                                           uint64_t start,
                                           void (*onProgress)(uint64_t, void *),
                                           void *context);

// Hierarchical consumes one leading-word record after each committed update.
// An optional ST publisher makes completed prefixes immutable for a
// concurrent observer. The returned endpoint includes the unpublished tail.
// The ordinary entry points instantiate the loops with observation removed.
uint64_t EvaluateObservedFeatureFinderOrbit(Platform::TaskWorkers &team,
                                            bool parallel,
                                            const mpf_complex &c,
                                            uint64_t end,
                                            mpf_complex &z,
                                            mpf_complex &d,
                                            HDRFloat<double> &qx,
                                            HDRFloat<double> &qy,
                                            mp_bitcnt_t slopeBits,
                                            mp_bitcnt_t coordBits,
                                            uint64_t start,
                                            HpShark::FeatureFinderWindow window,
                                            std::atomic<uint32_t> *published);

} // namespace FractalShark
