#pragma once

#include "HDRFloat.h"
#include "HighPrecision.h"

#include <cstdint>
#include <string>

namespace FractalShark {

// Solver-independent description for checkpoint inspection and resuming a
// feature. The ordinary text stream keeps its field labels. The Hierarchical
// binary stream also stores error bounds and a private rollback endpoint.
struct FeatureFinderDiagnostics {
    // Zero in legacy checkpoints. During a pass the precision is immutable.
    uint64_t activePrecisionBits{};
    bool fullPrecisionRecovery{}; // Read only for legacy checkpoint compatibility.
    HDRFloat<double> rho2{};
    HDRFloat<double> err{};
    HDRFloat<double> stepNorm{};
    int targetExp{};
    int normalizedBits{};
    int estimatedRemaining{};
    bool wantHalley{};
    bool valid{};                   // true after first completed NR step populates convergence fields
    double orbitMagnitudeSquared{}; // |z|² at last progress/abort — orbit bounded if ~1-2
    double innerPercent{};          // innerIteration / period * 100
    HDRFloat<double> seedDistanceSquared{}; // |c - cand|² — squared displacement from the Phase B seed
};

enum class FeatureFinderCheckpointPhase { Main, Final, Complete };

const char *FeatureFinderCheckpointPhaseName(FeatureFinderCheckpointPhase phase);

struct FeatureFinderCheckpointData {
    uint64_t period;
    mp_bitcnt_t coordBits;
    int scaleExp2;
    uint32_t iteration;
    FeatureFinderCheckpointPhase phase;
    HighPrecision centerReal, centerImag;
    HighPrecision seedReal, seedImag;
    HighPrecision sqrRadius;
    HighPrecision intrinsicRadius;
    uint64_t numIterationsAtFind;
    uint64_t innerIteration;
    FeatureFinderDiagnostics diag;
};

bool ReadFullFeatureFinderCheckpoint(FeatureFinderCheckpointData &out);
std::string ComputeFeatureFinderCheckpointPreviewZoom(const FeatureFinderDiagnostics &diag,
                                                      const HighPrecision &intrinsicRadius);
void DeleteFeatureFinderCheckpoint();

} // namespace FractalShark
