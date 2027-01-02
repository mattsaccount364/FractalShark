#pragma once

#include "FeatureFinder/FeatureFinderCheckpoint.h"
#include "FeatureFinder/FeatureFinderMode.h"

namespace FractalShark {
namespace Platform {
class TaskWorkers;
}

class FeatureSummary;

// Coordinates one hierarchical refinement. The caller owns the team. All numeric
// state, including the map history spanning successive corrections, is scoped
// to RefineHierarchicalCandidate. No speculative endpoint survives a cancelled solve.
class FeatureFinderHierarchical {
public:
    FeatureFinderHierarchical(Platform::TaskWorkers &workers,
                              FeatureFinderBackend choice,
                              bool gpuAvailable,
                              FeatureFinderCheckpointSavePolicy savePolicy);

    // Publish the center and statistics together only after an independent
    // full-precision scan, including when resuming a completed checkpoint.
    bool RefineHierarchicalCandidate(FeatureSummary &feature) const;

    // An ordinary checkpoint cannot describe the uncertainty of a skipped
    // endpoint. Inspect only the checkpoint for the requested engine.
    static bool ReadHierarchicalCheckpoint(FeatureFinderCheckpointData &out,
                                           FeatureFinderBackend choice);

private:
    Platform::TaskWorkers &m_Workers;
    const FeatureFinderBackend m_Backend;
    const bool m_GpuAvailable;
    const FeatureFinderCheckpointSavePolicy m_SavePolicy;
};

} // namespace FractalShark
