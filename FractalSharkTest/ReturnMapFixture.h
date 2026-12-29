#pragma once

#include "FractalViewPresets.h"
#include "TestFramework.h"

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
} // namespace FractalShark::Tests
