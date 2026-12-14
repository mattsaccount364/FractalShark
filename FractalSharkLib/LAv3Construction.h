#pragma once

#include "LAParameters.h"

namespace FractalShark::LAv3 {

// Only the period detection scales change. Keep the renderer settings in
// their original units so switching back to LA v2 never accumulates shifts.
// Both precisions use the same powers of two, row builder and acceptance gates.
inline LAParameters
ConstructionParameters(LAParameters parameters)
{
    constexpr int StageZeroShift = -2 - (-6);
    constexpr int HigherStageShift = -5 - (-3);
    parameters.AdjustStage0PeriodDetectionThreshold2Exponent(StageZeroShift);
    parameters.AdjustPeriodDetectionThreshold2Exponent(HigherStageShift);
    return parameters;
}

} // namespace FractalShark::LAv3
