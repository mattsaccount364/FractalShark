#pragma once

#include "MpirComplex.h"
#include <cstdint>

namespace FractalShark::Tests::FeatureFinderCertificate {

// This test oracle checks solver outputs independently of the production
// Newton and Halley acceptance logic. All precisions are absolute bits.
// A successful result certifies a unique root of least period p on the disk
// and bounds both distance and inverse-scaled residual for each candidate.
enum class Certificate { Verified, Inconclusive, Cancelled };
Certificate Verify(const mpf_complex &candidate,
                   const mpf_complex &comparison,
                   uint64_t period,
                   mp_bitcnt_t goal,
                   bool (*cancel)());

// SearchRegion checks uniqueness across the entire search disk.
// RecoveredRoot checks local accuracy only. VerifyRecoveryPair tests
// whether a recovered center and a fresh reference share a root.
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

// Exercise an integer correcting scan in isolation. The test writes the
// MPIR result only after proving uniqueness and accuracy. This experiment
// does not replace validation in the production solver.
inline constexpr mp_bitcnt_t CorrectionGuard = 64;
Certificate CorrectAndVerify(mpf_complex &destination,
                             const mpf_complex &seed,
                             uint64_t period,
                             mp_bitcnt_t goal,
                             mpf_srcptr squared,
                             bool (*cancel)());

} // namespace FractalShark::Tests::FeatureFinderCertificate
