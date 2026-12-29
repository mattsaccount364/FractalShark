#pragma once

#include "NewtonAdaptive.h"
#include "NewtonAdaptiveMath.h"

namespace FractalShark::ReturnMap {

// The input of a critical block is t = J_s^2. The other variable is
// b = (c-c_base, 1, 0). Evaluating both in the jet algebra differentiates
// the *entire* translated return, including all mixed terms.
class DifferentialPolynomial {
public:
    static constexpr size_t MaxDegree = 5;

    enum class Variables { Entrance, EntranceAndParameter };

    DifferentialPolynomial(uint32_t bits, uint32_t trainingBits, Variables variables);
    ~DifferentialPolynomial();
    bool Train(const JetDisk &base, uint64_t length, size_t degree, Newton::AdaptiveStats &stats);
    void Evaluate(const Jet &base, const Jet &t, const Jet &b, Jet &out, Newton::AdaptiveStats &stats);
    size_t Degree() const;
    bool EntranceOnly() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

// Newton form stores one diagonal of the divided-difference triangle.
// Fixed, distinct dyadic labels have their entrance errors transported
// into the ordinates before fitting.
class DifferentialTable {
public:
    static constexpr size_t MaxNodes = 8;
    explicit DifferentialTable(uint32_t bits);
    ~DifferentialTable();
    bool Append(const Jet &node, const Jet &value, Newton::AdaptiveStats &stats);
    bool Evaluate(const Jet &input,
                  int64_t scale,
                  int64_t domain,
                  RefOrbitErrorBound mass,
                  Jet &out,
                  Newton::AdaptiveStats &stats);
    size_t Size() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

enum class JumpKind { None, Polynomial, Interpolation };

struct NewtonJump {
    uint64_t Length{};
    JumpKind Kind{};
    bool Shifted{};
};

// One owner per solve. The sparse history belongs to one parameter, the
// polynomial and its original parameter survive a successful outer step.
class NewtonMaps {
public:
    NewtonMaps(uint32_t bits, uint64_t period, Newton::AdaptiveStats &stats);
    ~NewtonMaps();
    void Begin(const JetDisk &parameter, bool rebuild);
    void Observe(uint64_t index, RefOrbitErrorBound upper);
    // Stop ordinary arithmetic at requested pair endpoints, even if Z
    // there is large. A return may also terminate the batch earlier.
    bool Shifted() const;
    uint64_t Boundary() const;
    NewtonJump Try(uint64_t index, const Jet &state, uint32_t goal, Jet &out);
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark::ReturnMap
