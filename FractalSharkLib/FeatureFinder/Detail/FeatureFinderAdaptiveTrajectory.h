#pragma once

#include "FeatureFinder/Detail/FeatureFinderAdaptiveMaps.h"
#include "FeatureFinder/Detail/FeatureFinderAdaptiveState.h"

namespace FractalShark {

// Apply the adaptive CPU crossover after choosing the ordinary engine.
// The available span ends at the next forced stop in a guarded pass.
FeatureFinderBackend SelectFeatureFinderAdaptiveTeam(FeatureFinderBackend selected,
                                                     uint64_t steps,
                                                     uint32_t bits,
                                                     size_t logicalProcessors);

// Re-evaluate Auto at each width. The guarded scan uses the whole
// period for the ordinary crossover and only the span to the next divisor
// for the adaptive product team. A manual choice bypasses both decisions.
FeatureFinderBackend SelectFeatureFinderAdaptiveBackend(FeatureFinderBackend choice,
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
    void Commit(FeatureFinderAdaptiveStats &stats) const;
};

struct FeatureFinderPassWork {
    FeatureFinderBlockCredit Accepted{};
    FeatureFinderBlockCredit Safe{};
    uint64_t HighWater{};
    bool UsedPrevious{};

    void Count(FeatureFinderAdaptiveStats &stats,
               FeatureFinderBackend product,
               uint64_t from,
               uint64_t to);
};

enum class FeatureFinderPassResult { Done, Retry, Cancelled, Rejected };

FeatureFinderPassResult EvaluateFeatureFinderMappedPass(Platform::TaskWorkers &workers,
                                                        bool gpuAvailable,
                                                        FeatureFinderAdaptiveState &state,
                                                        FeatureFinderAdaptiveMaps &maps,
                                                        FeatureFinderAdaptiveStats &stats,
                                                        FeatureFinderPassWork &work,
                                                        FeatureFinderCheckpointSavePolicy policy);

} // namespace FractalShark
