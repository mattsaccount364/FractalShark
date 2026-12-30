#pragma once

#include "FeatureFinder/Detail/FeatureFinderDerivativeMath.h"
#include "FeatureFinder/FeatureFinderAdaptive.h"

#include <span>

namespace FractalShark {

// The input of a critical block is t = J_s^2. The other variable is
// b = (c-c_base, 1, 0). Evaluating both in the jet algebra differentiates
// the *entire* translated return, including all mixed terms.
class FeatureFinderDerivativePolynomial {
public:
    static constexpr size_t MaxDegree = 5;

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
               FeatureFinderAdaptiveStats &stats);
    void Evaluate(const FeatureFinderJet &base,
                  const FeatureFinderJet &t,
                  const FeatureFinderJet &b,
                  size_t degree,
                  FeatureFinderJet &out,
                  FeatureFinderAdaptiveStats &stats);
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
    static constexpr size_t MaxNodes = 8;
    explicit FeatureFinderDerivativeTable(uint32_t bits);
    ~FeatureFinderDerivativeTable();
    bool Append(const FeatureFinderJet &node,
                const FeatureFinderJet &value,
                FeatureFinderAdaptiveStats &stats);
    bool Evaluate(const FeatureFinderJet &input,
                  int64_t scale,
                  int64_t domain,
                  ReturnMapErrorBound mass,
                  FeatureFinderJet &out,
                  FeatureFinderAdaptiveStats &stats);
    size_t Size() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

enum class FeatureFinderJumpKind { None, Polynomial, Interpolation };

struct FeatureFinderMapJump {
    uint64_t Length{};
    FeatureFinderJumpKind Kind{};
    bool Shifted{};
};

// One owner per solve. The sparse history belongs to one parameter, the
// polynomial and its original parameter survive a successful outer step.
class FeatureFinderAdaptiveMaps {
public:
    FeatureFinderAdaptiveMaps(uint32_t bits,
                              uint64_t period,
                              Platform::TaskWorkers &workers,
                              FeatureFinderAdaptiveStats &stats);
    ~FeatureFinderAdaptiveMaps();
    void Begin(const FeatureFinderComplexDisk &parameter, bool rebuild);
    void Observe(uint64_t index, ReturnMapErrorBound upper);
    // Stop ordinary arithmetic at requested pair endpoints, even if Z
    // there is large. A return may also terminate the batch earlier.
    bool Shifted() const;
    uint64_t Boundary() const;
    FeatureFinderMapJump Try(uint64_t index,
                             const FeatureFinderJet &state,
                             uint32_t goal,
                             FeatureFinderJet &out);
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark
