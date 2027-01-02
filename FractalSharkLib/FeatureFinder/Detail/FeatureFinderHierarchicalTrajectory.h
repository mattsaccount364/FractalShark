#pragma once

#include "FeatureFinder/Detail/FeatureFinderHierarchicalMaps.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalState.h"

namespace FractalShark {

// Apply the hierarchical CPU crossover after choosing the ordinary engine.
// The available span ends at the next forced stop in a guarded pass.
FeatureFinderBackend SelectFeatureFinderHierarchicalTeam(FeatureFinderBackend selected,
                                                         uint64_t steps,
                                                         uint32_t bits,
                                                         size_t logicalProcessors);

// Re-evaluate Auto at each width. The guarded scan uses the whole
// period for the ordinary crossover and only the span to the next divisor
// for the hierarchical product team. A manual choice bypasses both decisions.
FeatureFinderBackend SelectFeatureFinderHierarchicalBackend(FeatureFinderBackend choice,
                                                            uint64_t period,
                                                            uint64_t steps,
                                                            uint32_t bits,
                                                            bool gpuAvailable,
                                                            size_t logicalProcessors);

// A suffix restore rolls back only logical credit. The hardware totals
// include every step actually performed, including the abandoned work.
struct FeatureFinderBlockCredit {
    uint64_t Skipped{};
    uint64_t Jumps{};
    uint64_t Polynomial{};
    uint64_t Shifted{};
    uint64_t Shortest{};
    uint64_t Longest{};

    void Add(FeatureFinderMapJump jump);
    void Commit(FeatureFinderHierarchicalStats &stats) const;
};

struct FeatureFinderPassWork {
    FeatureFinderBlockCredit Accepted{};
    FeatureFinderBlockCredit Safe{};
    uint64_t HighWater{};
    bool UsedPrevious{};

    void Count(FeatureFinderHierarchicalStats &stats,
               FeatureFinderBackend product,
               uint64_t from,
               uint64_t to);
};

enum class FeatureFinderPassResult { Done, Retry, Cancelled, Rejected };

FeatureFinderPassResult EvaluateFeatureFinderMappedPass(Platform::TaskWorkers &workers,
                                                        bool gpuAvailable,
                                                        FeatureFinderHierarchicalState &state,
                                                        FeatureFinderHierarchicalMaps &maps,
                                                        FeatureFinderHierarchicalStats &stats,
                                                        FeatureFinderPassWork &work,
                                                        FeatureFinderCheckpointSavePolicy policy);

} // namespace FractalShark
