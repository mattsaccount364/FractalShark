#pragma once

#include "HighPrecision.h"
#include "RefOrbit/RefOrbitStorage.h"

namespace FractalShark {

// PerturbExtras describes the physical type of one legacy sample. Packed
// orbits use plain published samples at the boundaries and keep their
// payload in independent word streams. Bad and MaxCompression belong to
// scaled arithmetic and interchange respectively, outside runtime storage.
template <RefOrbitStorageMode Method>
inline constexpr PerturbExtras RefOrbitStorageLayout =
    Method == RefOrbitStorageMode::LossyRC ? PerturbExtras::SimpleCompression : PerturbExtras::Disable;

// When the backing store is a vector (including one converted for
// paired arithmetic), only the runtime waypoint layout needs replay.
// Packed payloads carry their own method in their block settings.
template <PerturbExtras Extras>
inline constexpr RefOrbitStorageMode RefOrbitVectorMethod =
    Extras == PerturbExtras::SimpleCompression ? RefOrbitStorageMode::LossyRC
                                               : RefOrbitStorageMode::Uncompressed;

template <class Function>
decltype(auto)
VisitRefOrbitLayout(RefOrbitStorageMode method, Function &&function)
{
    return VisitRefOrbitStorage(method, [&]<RefOrbitStorageMode Method>() -> decltype(auto) {
        return function.template operator()<RefOrbitStorageLayout<Method>>();
    });
}

} // namespace FractalShark
