#pragma once

#include "MpirComplex.h"
#include <cstdint>

namespace FractalShark::Newton {

// Independent certificates for the test runner. Interactive refinement has
// no dependency on this header. All precisions are absolute bits.
// A successful result certifies a unique root of least period p on the disk
// and bounds both distance and inverse-scaled residual for each candidate.
enum class Certificate { Verified, Inconclusive, Cancelled };
Certificate Verify(const mpf_complex &candidate,
                   const mpf_complex &comparison,
                   uint64_t period,
                   mp_bitcnt_t goal,
                   bool (*cancel)());

// SearchRegion identifies the target throughout the original search.
// RecoveredRoot alone proves local accuracy only. A recovered proposal
// needs a common disk with a fresh reference before it can be published.
enum class Isolation { SearchRegion, RecoveredRoot };
Certificate VerifyRecoveryPair(const mpf_complex &candidate,
                               const mpf_complex &reference,
                               const mpf_complex &seed,
                               uint64_t period,
                               mp_bitcnt_t goal,
                               mpf_srcptr searchRadiusSquared,
                               bool (*cancel)());
Certificate VerifyRefinement(const mpf_complex &candidate,
                             const mpf_complex &seed,
                             uint64_t period,
                             mp_bitcnt_t goal,
                             mpf_srcptr searchRadiusSquared,
                             Isolation isolation,
                             bool (*cancel)());

// A correcting scan can replace the final GPU pass only if its integer
// enclosure proves uniqueness over the original search and certifies
// the actual MPIR destination. Failure and cancellation are transactional.
inline constexpr mp_bitcnt_t CorrectionGuard = 64;
Certificate CorrectAndVerify(mpf_complex &destination,
                             const mpf_complex &seed,
                             uint64_t period,
                             mp_bitcnt_t goal,
                             mpf_srcptr squared,
                             bool (*cancel)());

} // namespace FractalShark::Newton
