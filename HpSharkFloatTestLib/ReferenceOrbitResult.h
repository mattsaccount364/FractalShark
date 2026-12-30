#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace HpShark {
template <class SharkFloatParams> struct DebugHostCombo;
template <class SharkFloatParams> struct HpSharkFloat;
} // namespace HpShark

namespace HpShark {
enum class PeriodicityResult;
}

namespace HpShark::Tests {

template <class SharkFloatParams> struct FeatureFinderRefinementResult {
    HpSharkFloat<SharkFloatParams> RefinedCReal;
    HpSharkFloat<SharkFloatParams> RefinedCImag;
    uint32_t NewtonIterations;
    bool Converged;
};

template <class SharkFloatParams> struct ReferenceOrbitResult {
    std::vector<typename SharkFloatParams::ReferenceIterT> Orbit;
    uint64_t IterationsExecuted;
    HpShark::PeriodicityResult PeriodResult;
    HpSharkFloat<SharkFloatParams> FinalZReal;
    HpSharkFloat<SharkFloatParams> FinalZImag;
};

} // namespace HpShark::Tests
