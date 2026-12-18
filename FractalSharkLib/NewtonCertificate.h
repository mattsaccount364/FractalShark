#pragma once

#include "MpirComplex.h"
#include <cstdint>

namespace FractalShark::Newton {

// All precisions are absolute bits. Endpoints may use any iteration method.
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

// The predictor controls the next fresh orbit evaluation only. Acceptance
// always requires the independent check, even after a zero correction.
constexpr uint64_t
FirstPassBits(uint64_t target)
{
    // Smallest supported active window, less four words of headroom.
    constexpr uint64_t floor = 129 * 32 - 128;
    return target < floor ? target : floor;
}

constexpr uint64_t
NextPassBits(uint64_t target, uint64_t active, int64_t stepSquaredExponent)
{
    if (active >= target || stepSquaredExponent >= 0 ||
        stepSquaredExponent <= -static_cast<int64_t>(target))
        return target;
    const uint64_t good = static_cast<uint64_t>(-stepSquaredExponent) / 2;
    const uint64_t prediction = 4 * good + 32;
    // Holding the same inexpensive width for multiple improving passes
    // is essential when the minimum window already exceeds 4*good.
    return prediction < active ? active : (prediction < target ? prediction : target);
}
} // namespace FractalShark::Newton
