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

// GPU chooses the arithmetic per precision pass. Global Auto resolves
// once per candidate, before opening a checkpoint or choosing a slope.
enum class NRInnerLoopBackend { GPU, CpuMT, CpuST, Auto, GpuDirect, GpuNtt, AdaptiveReturnMap };

} // namespace FractalShark

namespace FractalShark::Newton {
// This value-only record can be copied to a presented frame. Physical work
// counts every attempt. Skips count only committed main-pass intervals.
// The final unaccelerated scan is included in the three hardware totals.
struct AdaptiveStats {
    uint64_t Period{};
    uint64_t GoalBits{};
    uint64_t CpuSteps{};
    uint64_t DirectSteps{};
    uint64_t NttSteps{};
    uint64_t ValidationSteps{};
    uint64_t TrainingSteps{};
    uint64_t TrainingProducts{};
    uint64_t TableDivisions{};
    uint64_t TableTerms{};
    uint64_t EnvelopeSteps{};
    uint64_t ReplayedSteps{};
    uint64_t ResumedAt{};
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
    uint32_t Levels{};

    uint64_t
    Updates() const
    {
        return CpuSteps + DirectSteps + NttSteps;
    }
};

inline constexpr char AdaptiveCheckpointName[] = "nr_adaptive_checkpoint.bin";

constexpr bool
IsGpu(NRInnerLoopBackend backend)
{
    return backend == NRInnerLoopBackend::GPU || backend == NRInnerLoopBackend::GpuDirect ||
           backend == NRInnerLoopBackend::GpuNtt;
}

NRInnerLoopBackend SelectBackend(uint64_t period,
                                 uint64_t bits,
                                 bool gpuAvailable,
                                 size_t logicalProcessors);

} // namespace FractalShark::Newton

namespace FractalShark {

enum class NRCheckpointSavePolicy { Save, PreserveExisting };

} // namespace FractalShark
