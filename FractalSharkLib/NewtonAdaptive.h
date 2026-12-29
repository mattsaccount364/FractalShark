#pragma once

#include "FeatureFinderMode.h"
#include "TaskWorkers.h"

#include <cstdint>

namespace FractalShark {
struct NRCheckpointData;
class FeatureSummary;
struct PeriodicPointCandidate;
} // namespace FractalShark

namespace FractalShark::Newton {

// The checkpoint is private to this solver. Ordinary Newton has no field for
// the uncertainty at a jumped endpoint, so cannot adopt that trajectory.
bool ReadAdaptiveCheckpoint(NRCheckpointData &out, NRInnerLoopBackend choice);

bool RefineAdaptive(Platform::TaskWorkers &workers,
                    FeatureSummary &feature,
                    const PeriodicPointCandidate &candidate,
                    NRInnerLoopBackend choice,
                    bool gpuAvailable,
                    NRCheckpointSavePolicy savePolicy,
                    AdaptiveStats &stats);

} // namespace FractalShark::Newton
