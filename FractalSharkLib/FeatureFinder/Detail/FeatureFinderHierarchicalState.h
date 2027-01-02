#pragma once

#include "FeatureFinder/Detail/FeatureFinderDerivativeMath.h"
#include "FeatureFinder/FeatureFinderHierarchical.h"

#include <cmath>
#include <memory>

namespace FractalShark {

// Each change of parameter invalidates both inner states. The safe state
// precedes the most recent speculative change of width or return jump.
// At index zero neither the CPU nor CUDA may reload any of its components.
inline constexpr uint32_t MaxFeatureFinderHierarchicalCorrections = 32;
inline constexpr uint32_t FeatureFinderHierarchicalGuardBits = 128;

enum class FeatureFinderHierarchicalPass : uint64_t {
    Mapped,     // first attempt, possibly using maps of the previous parameter
    Rebuilt,    // fresh maps at this parameter
    Suffix,     // resume the safe endpoint, full width, no maps
    Ordinary,   // independent full-width correction after a failed bound
    Validation, // independent full-width scan including proper divisors
    Complete    // coordinate only, revalidate on every load
};

struct FeatureFinderHierarchicalState {
    FeatureFinderHierarchicalState(uint32_t bits, FeatureFinderBackend choice)
        : Choice(choice), Full(RoundToMpirLimbBits(bits + FeatureFinderHierarchicalGuardBits)),
          Width(Full), Point(Full), Safe(Full)
    {
        Data.coordBits = bits;
        for (auto *v : {&Data.centerReal,
                        &Data.centerImag,
                        &Data.seedReal,
                        &Data.seedImag,
                        &Data.sqrRadius,
                        &Data.intrinsicRadius})
            v->precisionInBits(bits);
    }

    FeatureFinderCheckpointData Data{};
    const FeatureFinderBackend Choice;
    const uint32_t Full;
    uint32_t Width;
    uint32_t Goal{};
    // Scheduling hint only. A checkpoint does not carry the last correction's
    // forecast. Its first fresh fit uses the ordinary derivative reserve.
    uint32_t SlopeGoal{};
    FeatureFinderHierarchicalPass Pass{FeatureFinderHierarchicalPass::Mapped};
    FeatureFinderJet Point;
    FeatureFinderJet Safe;
    uint64_t SafeIndex{};
    uint64_t CheckedThrough{};
    bool HasSafe{};

    void
    Start(FeatureFinderHierarchicalPass pass)
    {
        Pass = pass;
        Data.innerIteration = 0;
        Point.Zero();
        Safe.Zero();
        HasSafe = false;
        SafeIndex = CheckedThrough = 0;
        Width = Full;
    }

    void
    Mark()
    {
        SafeIndex = Data.innerIteration;
        Safe.Assign(Point);
        HasSafe = true;
    }

    void
    Restore()
    {
        Pass = FeatureFinderHierarchicalPass::Suffix;
        Data.innerIteration = SafeIndex;
        Point.Assign(Safe);
        Width = Full;
        HasSafe = false;
        SafeIndex = 0;
        Safe.Zero();
    }
};

std::unique_ptr<FeatureFinderHierarchicalState> LoadFeatureFinderHierarchicalState(
    FeatureFinderBackend choice);
void WriteFeatureFinderHierarchicalState(const FeatureFinderHierarchicalState &state,
                                         FeatureFinderCheckpointSavePolicy policy);

} // namespace FractalShark
