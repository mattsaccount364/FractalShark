#pragma once

#include "NewtonAdaptiveMaps.h"
#include "NewtonAdaptiveState.h"

namespace FractalShark::Newton {

// Apply the adaptive CPU crossover after choosing the ordinary engine.
// The available span ends at the next forced stop in a guarded pass.
NRInnerLoopBackend SelectAdaptiveTeam(NRInnerLoopBackend selected,
                                      uint64_t steps,
                                      uint32_t bits,
                                      size_t logicalProcessors);

// Re-evaluate Auto at each width. The guarded scan uses the whole
// period for the ordinary crossover and only the span to the next divisor
// for the adaptive product team. A manual choice bypasses both decisions.
NRInnerLoopBackend SelectAdaptiveBackend(NRInnerLoopBackend choice,
                                         uint64_t period,
                                         uint64_t steps,
                                         uint32_t bits,
                                         bool gpuAvailable,
                                         size_t logicalProcessors);

// A suffix restore rolls back only logical credit. The hardware totals
// include every step actually performed, including the abandoned work.
struct BlockCredit {
    uint64_t Skipped{};
    uint64_t Jumps{};
    uint64_t Polynomial{};
    uint64_t Shifted{};
    uint64_t Shortest{};
    uint64_t Longest{};

    void Add(ReturnMap::NewtonJump jump);
    void Commit(AdaptiveStats &stats) const;
};

struct PassWork {
    BlockCredit Accepted{};
    BlockCredit Safe{};
    uint64_t HighWater{};
    bool UsedPrevious{};

    void Count(AdaptiveStats &stats, NRInnerLoopBackend product, uint64_t from, uint64_t to);
};

enum class PassResult { Done, Retry, Cancelled, Rejected };

PassResult EvaluateMapped(Platform::TaskWorkers &workers,
                          bool gpuAvailable,
                          AdaptiveState &state,
                          ReturnMap::NewtonMaps &maps,
                          AdaptiveStats &stats,
                          PassWork &work,
                          NRCheckpointSavePolicy policy);

} // namespace FractalShark::Newton
