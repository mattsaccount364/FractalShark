#pragma once

#include "HighPrecision.h"
#include "OrbitStorage.h"

namespace FractalShark::OrbitStorage {

// PerturbExtras describes the physical type of one legacy sample. Packed
// orbits use plain published samples at the boundaries and keep their
// payload in independent word streams. Bad and MaxCompression belong to
// scaled arithmetic and interchange respectively, outside runtime storage.
template <Mode Method>
inline constexpr PerturbExtras Layout =
    Method == Mode::LossyRC ? PerturbExtras::SimpleCompression : PerturbExtras::Disable;

// When the backing store is a vector (including one converted for
// paired arithmetic), only the runtime waypoint layout needs replay.
// Packed payloads carry their own method in their block settings.
template <PerturbExtras Extras>
inline constexpr Mode VectorMethod =
    Extras == PerturbExtras::SimpleCompression ? Mode::LossyRC : Mode::Uncompressed;

template <class Function>
decltype(auto)
VisitLayout(Mode method, Function &&function)
{
    return Visit(method, [&]<Mode Method>() -> decltype(auto) {
        return function.template operator()<Layout<Method>>();
    });
}

} // namespace FractalShark::OrbitStorage
