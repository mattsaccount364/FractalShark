#pragma once

#include "FractalViewPresets.h"
#include "TestFramework.h"

#include <cmath>
#include <cstdint>
#include <utility>

namespace FractalShark::Tests {

// Both the reference and refinement tests use this close approach.
// It occurs after 57 complete reference blocks, but the Newton fit can
// choose a different block length and must still finish the tail.
inline constexpr uint64_t View15TailProbe = 549'006;

// Use exactly the same center convention for the two independent solvers.
// The caller scopes the change of the MPIR default with MPIRPrecision.
inline std::pair<HighPrecision, HighPrecision>
ReturnCenter(size_t view, mp_bitcnt_t bits, uint64_t count)
{
    const auto box = GetViewPreset(view, count, 0, 0);
    // Preset parsing temporarily selects four million bits. Set the actual
    // test width explicitly, including the parameter and every scratch value.
    HighPrecision::defaultPrecisionInBits(bits);
    std::pair<HighPrecision, HighPrecision> center;
    auto &[cx, cy] = center;
    mpf_add(cx.backend(), box.minX.backend(), box.maxX.backend());
    mpf_div_2exp(cx.backend(), cx.backend(), 1);
    mpf_add(cy.backend(), box.minY.backend(), box.maxY.backend());
    mpf_div_2exp(cy.backend(), cy.backend(), 1);
    ASSERT_EQ(cx.precisionInBits(), bits);
    return center;
}

// The ordinary generator returns a rounded component too. Compare the
// stored words after aligning binades, including a carry into the next
// binade. This regression check supplements the unrounded MPIR oracle.
// A neighboring rounded word alone is not a proof of the spacing bound.
inline bool
SameOrAdjacentRefOrbitWord(double a, int32_t ea, double b, int32_t eb)
{
    if (!a || !b)
        return a == b;
    int shiftA, shiftB;
    const double left = std::frexp(a, &shiftA);
    const double right = std::frexp(b, &shiftB);
    const auto shift = int64_t(ea) + shiftA - int64_t(eb) - shiftB;
    if (std::abs(shift) > 1)
        return false;
    const auto x = std::ldexp(left, shift < 0 ? -1 : 0);
    const auto y = std::ldexp(right, shift > 0 ? -1 : 0);
    return std::nextafter(x, y) == y;
}

} // namespace FractalShark::Tests
