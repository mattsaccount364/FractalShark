#pragma once

#include "MpirComplex.h"
#include "TaskWorkers.h"
#include <cstdint>

namespace FractalShark::Newton {

// Independent integer certificates for the manual return-map backend and
// test runner. All precisions are absolute bits.
// A successful result certifies a unique root of least period p on the disk
// and bounds both distance and inverse-scaled residual for each candidate.
enum class Certificate { Verified, Inconclusive, Cancelled };
Certificate Verify(const mpf_complex &candidate,
                   const mpf_complex &comparison,
                   uint64_t period,
                   mp_bitcnt_t goal,
                   bool (*cancel)());

// SearchRegion identifies the target throughout the original search.
// RecoveredRoot proves local accuracy and membership in the search disk.
// Comparing two routes to the same target additionally needs a common disk.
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

// A local certificate for one returned dyadic. A worker, when provided,
// consumes ordered batches of bounds while the caller advances the center.
inline constexpr size_t CheckBatchSize = 128;
Certificate VerifyReturnMap(Platform::TaskWorkers *workers,
                            const mpf_complex &candidate,
                            const mpf_complex &seed,
                            uint64_t period,
                            mp_bitcnt_t goal,
                            mpf_srcptr searchRadiusSquared,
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
