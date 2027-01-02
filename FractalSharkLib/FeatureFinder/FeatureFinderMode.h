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
// setting. The four manual Hierarchical choices only constrain the engine.
enum class FeatureFinderBackend {
    GPU,
    CpuMT,
    CpuST,
    Auto,
    GpuDirect,
    GpuNtt,
    HierarchicalReturnMap,
    HierarchicalCpuST,
    HierarchicalCpuMT,
    HierarchicalGpuDirect,
    HierarchicalGpuNtt
};

// Record what executed, including a change of GPU product on a later
// pass. The menu and the final precision alone cannot recover that fact.
struct FeatureFinderExecution {
    FeatureFinderBackend Selection{FeatureFinderBackend::Auto};
    FeatureFinderBackend First{FeatureFinderBackend::Auto};
    FeatureFinderBackend Last{FeatureFinderBackend::Auto};
    uint64_t Switches{};

    void
    Observe(FeatureFinderBackend engine)
    {
        if (First == FeatureFinderBackend::Auto)
            First = engine;
        else if (engine != Last)
            ++Switches;
        Last = engine;
    }
};

// This value-only record can be copied to a presented frame. Physical work
// counts every attempt. Skips count only committed main-pass intervals.
// The final unaccelerated scan is included in the hardware totals.
struct FeatureFinderHierarchicalStats {
    FeatureFinderBackend Choice{FeatureFinderBackend::HierarchicalReturnMap};
    FeatureFinderExecution Execution{};
    uint64_t Period{};
    uint64_t GoalBits{};
    uint64_t CpuSteps{};
    uint64_t MtSteps{}; // Subset of CpuSteps executed with the product team.
    uint64_t DirectSteps{};
    uint64_t NttSteps{};
    uint64_t ValidationSteps{};
    bool BoundedValidation{}; // The stored coordinate and every earlier return were bounded.
    uint64_t TrainingSteps{};
    uint64_t TrainingProducts{};
    uint64_t ScalarRows{};            // Fresh high-precision base samples.
    uint64_t SharedScalarRows{};      // Inputs already in the same parameter tape.
    uint64_t SharedCoefficientRows{}; // Updates avoided by extending an earlier prefix.
    uint64_t FitAnchors{};            // Checked samples replacing a scalar update at a piece boundary.
    uint64_t ScalarNanoseconds{};
    uint64_t JoinNanoseconds{};
    uint64_t CpuFitPieces{};
    uint64_t DeviceFitPieces{};
    uint64_t DeviceFitRows{};
    uint64_t DeviceFitJoins{};  // Adjacent pairs composed inside the cooperative grid.
    uint64_t DeviceFitRounds{}; // One grid barrier per reduction round.
    uint64_t JoinProducts{};    // CPU complex products in ordered composition.
    uint64_t FitNanoseconds{};
    uint64_t DeferredInteriors{};
    uint64_t ExpandedInteriors{};
    uint64_t FitFallbacks{};
    // A shared fit actually replaced a training pass. A promotion
    // builds extra diagonals in anticipation of later use.
    uint64_t SharedFits{};
    uint64_t PromotedFits{};
    uint64_t DegreeUpgrades{};
    uint64_t DeferredFits{};
    uint64_t TableDivisions{};
    uint64_t DeferredTables{}; // Rejected before building the divided differences.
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

inline constexpr char FeatureFinderHierarchicalCheckpointName[] = "nr_adaptive_checkpoint.bin";

// The filename is policy-specific but the numerical checkpoint layout is
// shared. Switching engines must not silently import a completed solve.
const char *FeatureFinderHierarchicalCheckpointFor(FeatureFinderBackend choice);
const char *FeatureFinderBackendName(FeatureFinderBackend choice);

constexpr bool
IsHierarchicalFeatureFinderBackend(FeatureFinderBackend backend)
{
    return backend == FeatureFinderBackend::HierarchicalReturnMap ||
           backend == FeatureFinderBackend::HierarchicalCpuST ||
           backend == FeatureFinderBackend::HierarchicalCpuMT ||
           backend == FeatureFinderBackend::HierarchicalGpuDirect ||
           backend == FeatureFinderBackend::HierarchicalGpuNtt;
}

// Remove just the algorithm qualifier. Auto still needs resolution by
// SelectFeatureFinderBackend at the scope appropriate to the selected solver.
constexpr FeatureFinderBackend
FeatureFinderEngineChoice(FeatureFinderBackend backend)
{
    switch (backend) {
        case FeatureFinderBackend::HierarchicalReturnMap:
            return FeatureFinderBackend::Auto;
        case FeatureFinderBackend::HierarchicalCpuST:
            return FeatureFinderBackend::CpuST;
        case FeatureFinderBackend::HierarchicalCpuMT:
            return FeatureFinderBackend::CpuMT;
        case FeatureFinderBackend::HierarchicalGpuDirect:
            return FeatureFinderBackend::GpuDirect;
        case FeatureFinderBackend::HierarchicalGpuNtt:
            return FeatureFinderBackend::GpuNtt;
        default:
            return backend;
    }
}

constexpr bool
IsGpuFeatureFinderBackend(FeatureFinderBackend backend)
{
    const auto engine = FeatureFinderEngineChoice(backend);
    return engine == FeatureFinderBackend::GPU || engine == FeatureFinderBackend::GpuDirect ||
           engine == FeatureFinderBackend::GpuNtt;
}

FeatureFinderBackend SelectFeatureFinderBackend(uint64_t period,
                                                uint64_t bits,
                                                bool gpuAvailable,
                                                size_t logicalProcessors);

enum class FeatureFinderCheckpointSavePolicy { Save, PreserveExisting };

} // namespace FractalShark
