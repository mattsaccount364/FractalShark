#pragma once

#include <cstddef>
#include <cstdint>

namespace FractalShark {

enum class FeatureFinderMode {
    Direct,
    PT,
    LA,

    DirectScan,
    PTScan,
    LAScan
};

// GPU is an internal result of automatic selection, not another menu
// setting. The four manual Adaptive choices only constrain the engine.
enum class NRInnerLoopBackend {
    GPU,
    CpuMT,
    CpuST,
    Auto,
    GpuDirect,
    GpuNtt,
    AdaptiveReturnMap,
    AdaptiveCpuST,
    AdaptiveCpuMT,
    AdaptiveGpuDirect,
    AdaptiveGpuNtt
};

} // namespace FractalShark

namespace FractalShark::Newton {
// This value-only record can be copied to a presented frame. Physical work
// counts every attempt. Skips count only committed main-pass intervals.
// The final unaccelerated scan is included in the hardware totals.
struct AdaptiveStats {
    NRInnerLoopBackend Choice{NRInnerLoopBackend::AdaptiveReturnMap};
    uint64_t Period{};
    uint64_t GoalBits{};
    uint64_t CpuSteps{};
    uint64_t MtSteps{}; // Subset of CpuSteps executed with the product team.
    uint64_t DirectSteps{};
    uint64_t NttSteps{};
    uint64_t ValidationSteps{};
    uint64_t TrainingSteps{};
    uint64_t TrainingProducts{};
    // A shared fit actually replaced a training pass. A promotion
    // computes one spare diagonal, whether or not it is later needed.
    uint64_t SharedFits{};
    uint64_t PromotedFits{};
    uint64_t DegreeUpgrades{};
    uint64_t DeferredFits{};
    uint64_t TableDivisions{};
    uint64_t TableTerms{};
    uint64_t EnvelopeSteps{};
    uint64_t ReplayedSteps{};
    uint64_t ResumedAt{};
    bool Resumed{}; // Also true for a completed file requiring only the guarded scan.
    uint64_t Skipped{};
    uint64_t Jumps{};
    uint64_t PolynomialJumps{};
    uint64_t InterpolationJumps{};
    uint64_t ShiftedJumps{};
    uint64_t ShortestBlock{};
    uint64_t LongestBlock{};
    uint64_t PeakBytes{};
    uint64_t RejectedJumps{};
    uint64_t CheckedDivisors{};
    uint32_t MainPasses{};
    uint32_t ValidationPasses{};
    uint32_t HalleySteps{};
    uint32_t NewtonSteps{};
    uint32_t Restores{};
    uint32_t FreshPasses{};
    uint32_t WidthChanges{};
    uint32_t MinBits{};
    uint32_t MaxBits{};
    uint32_t MaxNodes{};
    uint32_t MaxDegree{};
    uint32_t MaxFitThreads{}; // Includes the caller. Zero when no polynomial was trained.
    uint32_t Levels{};

    uint64_t
    Updates() const
    {
        return CpuSteps + DirectSteps + NttSteps;
    }
};

inline constexpr char AdaptiveCheckpointName[] = "nr_adaptive_checkpoint.bin";

// The filename is policy-specific but the numerical checkpoint layout is
// shared. Switching engines must not silently import a completed solve.
const char *AdaptiveCheckpointFor(NRInnerLoopBackend choice);
const char *BackendName(NRInnerLoopBackend choice);

constexpr bool
IsAdaptive(NRInnerLoopBackend backend)
{
    return backend == NRInnerLoopBackend::AdaptiveReturnMap ||
           backend == NRInnerLoopBackend::AdaptiveCpuST ||
           backend == NRInnerLoopBackend::AdaptiveCpuMT ||
           backend == NRInnerLoopBackend::AdaptiveGpuDirect ||
           backend == NRInnerLoopBackend::AdaptiveGpuNtt;
}

// Remove just the algorithm qualifier. Auto still needs resolution by
// SelectBackend at the scope appropriate to the selected solver.
constexpr NRInnerLoopBackend
EngineChoice(NRInnerLoopBackend backend)
{
    switch (backend) {
        case NRInnerLoopBackend::AdaptiveReturnMap:
            return NRInnerLoopBackend::Auto;
        case NRInnerLoopBackend::AdaptiveCpuST:
            return NRInnerLoopBackend::CpuST;
        case NRInnerLoopBackend::AdaptiveCpuMT:
            return NRInnerLoopBackend::CpuMT;
        case NRInnerLoopBackend::AdaptiveGpuDirect:
            return NRInnerLoopBackend::GpuDirect;
        case NRInnerLoopBackend::AdaptiveGpuNtt:
            return NRInnerLoopBackend::GpuNtt;
        default:
            return backend;
    }
}

constexpr bool
IsGpu(NRInnerLoopBackend backend)
{
    const auto engine = EngineChoice(backend);
    return engine == NRInnerLoopBackend::GPU || engine == NRInnerLoopBackend::GpuDirect ||
           engine == NRInnerLoopBackend::GpuNtt;
}

NRInnerLoopBackend SelectBackend(uint64_t period,
                                 uint64_t bits,
                                 bool gpuAvailable,
                                 size_t logicalProcessors);

} // namespace FractalShark::Newton

namespace FractalShark {

enum class NRCheckpointSavePolicy { Save, PreserveExisting };

} // namespace FractalShark
