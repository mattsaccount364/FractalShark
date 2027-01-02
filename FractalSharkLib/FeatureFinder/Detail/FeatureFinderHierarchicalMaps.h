#pragma once

#include "FeatureFinder/Detail/FeatureFinderDerivativeMath.h"
#include "FeatureFinder/FeatureFinderHierarchical.h"

#include <span>

namespace FractalShark {

class FeatureFinderDerivativePolynomial;

// One tape per active fitting parameter. A new parameter family or
// precision invalidates all the MPIR limbs together. The data are
// read-only from submission until the owner joins every piece.
struct FeatureFinderFitWorkspace {
    enum class Execution { Serial, CpuPieces, CudaPieces, Automatic };
    Execution Policy{Execution::Serial};
    // Below this width even the seventh diagonal has short operands.
    static constexpr uint32_t ShortBits = 1024;
    int64_t Domain{}; // log2 radius covering this model and its protected prefixes
    bool UseDevice(uint64_t length, size_t degree, uint32_t bits, bool entranceOnly) const;
    uint32_t HistoryBits{};
    ReturnMapHistory History;
    // Wide GPU fits retain one scalar batch and its right endpoint.
    // History[0] still identifies the parameter and its input disk.
    // A published coefficient checkpoint names the last row of Window
    // when nonempty, and History[FittedLength-1] otherwise.
    ReturnMapHistory Window;
    // A single coefficient checkpoint follows the scalar tape. It can
    // seed a longer fit even when that fit needs fewer diagonals. A fit
    // remains responsible for its own domain and omitted tail.
    uint64_t FittedLength{};
    std::unique_ptr<FeatureFinderDerivativePolynomial> Coefficients;
    bool CanExtend(uint64_t firstBoundary, size_t degree, bool entranceOnly) const;
    // Sparse boundaries from the observed trajectory, recorded with their
    // propagated coordinate disks. These belong to a single parameter.
    ReturnMapScratchRows<uint64_t> AnchorIndices;
    ReturnMapHistory Anchors;
    // When several jumps left gaps wider than a CUDA batch, build a
    // temporary denser index at the current training width. Never mix
    // these replayed disks with observations from the main trajectory.
    ReturnMapScratchRows<uint64_t> CutIndices;
    ReturnMapHistory Cuts;
    // These two bounded staging mappings survive between batches.
    // Their logical contents are overwritten before each submission.
    ReturnMapScratchBuffer<uint8_t> Grids, Digits;
    void Record(uint64_t index, const FeatureFinderComplexDisk &sample);
    void Clear();
    size_t Bytes() const;
};

// The input of a critical block is t = J_s^2. The other variable is
// b = (c-c_base, 1, 0). Evaluating both in the jet algebra differentiates
// the *entire* translated return, including all mixed terms.
class FeatureFinderDerivativePolynomial {
public:
    // Wider fits are normally limited by work well before this ceiling.
    // On short operands two extra diagonals can cover the final correction.
    static constexpr size_t MaxDegree = 7;

    enum class Variables { Entrance, EntranceAndParameter };

    // Increasing, strictly shorter lengths in the same training family.
    // Only the coefficients and their radii are shared. The receiving
    // level supplies its own constant jet, domain and remainder.
    struct Prefix {
        uint64_t Length;
        std::unique_ptr<FeatureFinderDerivativePolynomial> Fit;
    };

    FeatureFinderDerivativePolynomial(uint32_t bits, uint32_t trainingBits, Variables variables);
    ~FeatureFinderDerivativePolynomial();
    // Borrow the solver team only during training. A null team requests the
    // serial arithmetic used for short fits and as a regression oracle.
    bool Train(const FeatureFinderComplexDisk &base,
               uint64_t length,
               size_t degree,
               bool reserveNext,
               std::span<Prefix> prefixes,
               Platform::TaskWorkers *workers,
               FeatureFinderHierarchicalStats &stats);
    bool TrainPieces(const FeatureFinderComplexDisk &base,
                     uint64_t length,
                     size_t degree,
                     bool reserveNext,
                     std::span<Prefix> prefixes,
                     Platform::TaskWorkers &workers,
                     FeatureFinderFitWorkspace &workspace,
                     FeatureFinderHierarchicalStats &stats);
    void Evaluate(const FeatureFinderJet &base,
                  const FeatureFinderJet &t,
                  const FeatureFinderJet &b,
                  size_t degree,
                  FeatureFinderJet &out,
                  FeatureFinderHierarchicalStats &stats);
    size_t Degree() const;
    uint32_t TrainingBits() const;
    bool EntranceOnly() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

// Newton form stores one diagonal of the divided-difference triangle.
// Fixed, distinct dyadic labels have their entrance errors transported
// into the ordinates before fitting.
class FeatureFinderDerivativeTable {
public:
    // Counts include the critical entrance. Reserve indices only. The
    // wide nodes and coefficients are allocated on successful insertion.
    static constexpr size_t InitialNodes = 8;
    // Only an unresolved analytic remainder can open another tier.
    // Unlike a reference fit, the table includes the critical entrance
    // in its count and retains one divided-difference diagonal.
    static constexpr size_t MaxNodes = 128;
    explicit FeatureFinderDerivativeTable(uint32_t bits);
    ~FeatureFinderDerivativeTable();
    bool Append(const FeatureFinderJet &node,
                const FeatureFinderJet &value,
                FeatureFinderHierarchicalStats &stats);
    bool Evaluate(const FeatureFinderJet &input,
                  int64_t scale,
                  int64_t domain,
                  ReturnMapErrorBound mass,
                  FeatureFinderJet &out,
                  FeatureFinderHierarchicalStats &stats);
    size_t Size() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

enum class FeatureFinderJumpKind { None, Polynomial, Interpolation };

// Both exponents are measured in bits. Value is an absolute error goal
// in parameter units, Slope is a relative target for omitted terms.
struct FeatureFinderMapGoal {
    uint32_t Value;
    uint32_t Slope;
};

struct FeatureFinderMapJump {
    uint64_t Length{};
    FeatureFinderJumpKind Kind{};
    bool Shifted{};
};

// One owner per solve. The sparse history belongs to one parameter, the
// polynomial and its original parameter survive a successful outer step.
class FeatureFinderHierarchicalMaps {
public:
    FeatureFinderHierarchicalMaps(uint32_t bits,
                                  uint64_t period,
                                  Platform::TaskWorkers &workers,
                                  bool gpuAvailable,
                                  FeatureFinderHierarchicalStats &stats);
    ~FeatureFinderHierarchicalMaps();
    void Begin(const FeatureFinderComplexDisk &parameter, bool rebuild);
    void Observe(uint64_t index, ReturnMapErrorBound upper, ReturnMapErrorBound lower);
    // For the just-completed parameter and the actual stored displacement.
    // A false result leaves the full independent check mandatory.
    bool CoversCorrection(uint32_t bits,
                          ReturnMapErrorBound displacement,
                          ReturnMapErrorBound linearResidual,
                          int64_t slopeFloor) const;
    // A nonzero spacing requests sparse scalar captures for wide fits.
    uint32_t AnchorSpacing() const;
    void RecordAnchor(uint64_t index, const FeatureFinderComplexDisk &sample);
    // Stop ordinary arithmetic at requested pair endpoints, even if Z
    // there is large. A return may also terminate the batch earlier.
    bool Shifted() const;
    uint64_t Boundary() const;
    FeatureFinderMapJump Try(uint64_t index,
                             const FeatureFinderJet &state,
                             FeatureFinderMapGoal goal,
                             FeatureFinderJet &out);
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark
