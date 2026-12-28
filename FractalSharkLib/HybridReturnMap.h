#pragma once

#include "CertifiedReturnMap.h"
#include "RefOrbitBackendPolicy.h"

namespace FractalShark::ReturnMap {

// The exact policy preserves both ST words. The bounded policy checks the
// rounded renderer sample against an enclosure of the finite ST state.
// Dispatch once outside the orbit loop. Auto never selects either policy.
enum class Accuracy { Exact, Bounded };

template <Accuracy Policy> class HybridEngine {
public:
    static constexpr bool Adaptive = Policy == Accuracy::Bounded;

    HybridEngine(mpf_srcptr cx,
                 mpf_srcptr cy,
                 uint64_t limit,
                 RefOrbitSampleFormat format,
                 const RefOrbitGpuPlan &gpu);
    ~HybridEngine();
    HybridEngine(const HybridEngine &) = delete;
    HybridEngine &operator=(const HybridEngine &) = delete;

    // One-based sequential input. Pointers are borrowed until the next call.
    // A failed attempt is terminal and only its owner may restart publication.
    Reference::Sample Next(uint64_t index);
    RefOrbitReturnMapStats Finish() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

using HybridReference = HybridEngine<Accuracy::Exact>;
using AdaptiveReference = HybridEngine<Accuracy::Bounded>;

} // namespace FractalShark::ReturnMap
