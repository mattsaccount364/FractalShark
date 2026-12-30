#pragma once

#include "FeatureFinder/FeatureFinderCheckpoint.h"
#include "FeatureFinder/FeatureFinderMode.h"

namespace FractalShark {
namespace Platform {
class TaskWorkers;
}

class FeatureSummary;

// Coordinates one adaptive refinement. The caller owns the team. All numeric
// state, including the map history spanning successive corrections, is scoped
// to RefineAdaptiveCandidate. No speculative endpoint survives a cancelled solve.
class FeatureFinderAdaptive {
public:
    FeatureFinderAdaptive(Platform::TaskWorkers &workers,
                          FeatureFinderBackend choice,
                          bool gpuAvailable,
                          FeatureFinderCheckpointSavePolicy savePolicy);

    // Publish the center and statistics together only after an independent
    // full-precision scan, including when resuming a completed checkpoint.
    bool RefineAdaptiveCandidate(FeatureSummary &feature) const;

    // An ordinary checkpoint cannot describe the uncertainty of a skipped
    // endpoint. Inspect only the checkpoint for the requested engine.
    static bool ReadAdaptiveCheckpoint(FeatureFinderCheckpointData &out, FeatureFinderBackend choice);

private:
    Platform::TaskWorkers &m_Workers;
    const FeatureFinderBackend m_Backend;
    const bool m_GpuAvailable;
    const FeatureFinderCheckpointSavePolicy m_SavePolicy;
};

} // namespace FractalShark
