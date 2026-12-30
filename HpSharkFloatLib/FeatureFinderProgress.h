#pragma once

#include <bit>
#include <cstdint>

namespace HpShark {

// Count work since the start (or resume) of this orbit. A CPU step advances
// one iteration, while a GPU chunk advances 1024. Neither case reads a clock.
// The caller publishes terminal and cancelled states separately.
inline constexpr uint64_t FeatureFinderCheckpointIterations = uint64_t{1} << 19;

template <uint64_t IterationsPerUnit>
constexpr bool
FeatureFinderCheckpointDue(uint64_t units)
{
    static_assert(std::has_single_bit(IterationsPerUnit));
    static_assert(IterationsPerUnit <= FeatureFinderCheckpointIterations);
    constexpr uint64_t interval = FeatureFinderCheckpointIterations / IterationsPerUnit;
    static_assert(std::has_single_bit(interval));
    return units != 0 && (units & (interval - 1)) == 0;
}

} // namespace HpShark
