#pragma once

#include "FeatureFinderMode.h"
#include "MpirComplex.h"
#include "TaskWorkers.h"

#include "NewtonCertificate.h"

namespace FractalShark::Newton {

// Certification is separate from estimating a step. The verifier receives
// the original search region and the actual candidate at storage width.
Certificate CheckReturnMapProposal(Platform::TaskWorkers &workers,
                                   const mpf_complex &candidate,
                                   const mpf_complex &seed,
                                   mpf_srcptr radiusSquared,
                                   uint64_t period,
                                   ReturnMapStats &stats);

// A successful proposal is still untrusted. The caller must certify
// the actual destination dyadics before publishing a refined center.
bool ProposeReturnMap(Platform::TaskWorkers &workers,
                      mpf_complex &proposal,
                      const mpf_complex &seed,
                      mpf_srcptr radiusSquared,
                      uint64_t period,
                      mp_bitcnt_t width,
                      mp_bitcnt_t slopeCap,
                      int scaleExp,
                      uint32_t maxIterations,
                      ReturnMapStats &stats);

} // namespace FractalShark::Newton
