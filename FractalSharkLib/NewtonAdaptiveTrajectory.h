#pragma once

#include "NewtonAdaptiveMaps.h"
#include "NewtonAdaptiveState.h"

namespace FractalShark::Newton {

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
