#pragma once

#include "HpSharkFloat.h"
#include "PerfTimingResult.h"

namespace HpShark::Tests {

class TestTracker;
enum class Operator;

template <class SharkFloatParams, Operator referenceOperator>
bool TestFeatureFinderView5(TestTracker &Tests,
                            int testBase,
                            const HpShark::LaunchParams &launchParams,
                            uint64_t iterCountOverride,
                            uint32_t effectiveLimbs,
                            int numRepeats);

template <class SharkFloatParams, Operator referenceOperator>
bool TestFeatureFinderView30(TestTracker &Tests,
                             int testBase,
                             const HpShark::LaunchParams &launchParams,
                             uint64_t iterCountOverride,
                             int numRepeats);

template <class SharkFloatParams, Operator referenceOperator>
bool TestFeatureFinderView32(TestTracker &Tests,
                             int testBase,
                             const HpShark::LaunchParams &launchParams,
                             uint64_t iterCountOverride,
                             int numRepeats);

} // namespace HpShark::Tests
