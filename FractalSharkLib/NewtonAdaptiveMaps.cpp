#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "NewtonAdaptiveMaps.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

namespace FractalShark::ReturnMap {
namespace {

size_t
DiskBytes(uint32_t bits)
{
    constexpr size_t overhead = 2; // MPIR carry and guard limbs per scalar
    return sizeof(JetDisk) + 2 * sizeof(mp_limb_t) * (WholeLimbs(bits) / GMP_NUMB_BITS + overhead);
}

bool
Stopping(uint64_t index)
{
    return (index & 63) == 0 && AbortMonitor::GetStopCalculatingGlobal();
}

} // namespace

class DifferentialPolynomial::State {
public:
    State(uint32_t bits, uint32_t trainingBits, Variables variables)
        : Bits(bits), TrainingBits(trainingBits), EntranceOnly(variables == Variables::Entrance),
          Math(bits), Parameter(TrainingBits), Z(TrainingBits), Next(TrainingBits), Factor(TrainingBits),
          Term(TrainingBits), SumTerm(TrainingBits), One(TrainingBits), Accumulator(bits), Row(bits),
          ProductJet(bits)
    {
        if (!TrainingBits || TrainingBits > Bits)
            throw FractalSharkSeriousException("Invalid Newton coefficient precision");
        One.Set(1);
    }

    // k is total degree, i is the power of the squared entrance.
    JetDisk &
    Coefficient(size_t k, size_t i)
    {
        return *Terms[k * (k + 1) / 2 + i];
    }

    bool
    Train(const JetDisk &base, uint64_t length, size_t degree, Newton::AdaptiveStats &stats)
    {
        Degree = 0;
        if (!length || !degree || degree > MaxDegree)
            return false;
        for (size_t k = 1; k <= degree; ++k) {
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                auto &value = Terms[k * (k + 1) / 2 + i];
                if (!value)
                    value = std::make_unique<JetDisk>(TrainingBits);
                value->Set(k == 1 ? 1 : 0);
            }
        }
        Parameter.Assign(base);
        Z.Assign(Parameter);
        // D_1 = t+b. D_{j+1}=2Z_j D_j + D_j^2 + b.
        // Train by streaming one scalar prefix at the coefficient width.
        // There is no array of high-precision triples and no derivative
        // replay. The constant at L comes from the original wide visit.
        for (uint64_t j = 1; j < length; ++j) {
            if (Stopping(j) || !Inside(Z.Upper()))
                return false;
            JetMath::Add(Factor, Z, Z);
            // Descending total degree keeps both factors of every product
            // at the old index. Count symmetric off-diagonal entries twice.
            for (size_t k = degree; k > 0; --k) {
                for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                    auto &out = Coefficient(k, i);
                    Math.Multiply(SumTerm, Factor, out);
                    ++stats.TrainingProducts;
                    for (size_t a = 1; 2 * a <= k; ++a) {
                        const auto b = k - a;
                        const auto lo = i > b ? i - b : 0;
                        const auto hi = std::min(a, a == b ? i / 2 : i);
                        for (size_t h = lo; h <= hi; ++h) {
                            Math.Multiply(Term, Coefficient(a, h), Coefficient(b, i - h));
                            ++stats.TrainingProducts;
                            JetMath::Add(out, SumTerm, Term);
                            if (a != b || 2 * h != i)
                                JetMath::Add(SumTerm, out, Term);
                            else
                                SumTerm.Swap(out);
                        }
                    }
                    if (k == 1 && !i)
                        JetMath::Add(out, SumTerm, One);
                    else
                        out.Swap(SumTerm);
                    if (!out.Error.IsFinite())
                        return false;
                }
            }
            Math.Multiply(Next, Z, Z);
            JetMath::Add(Z, Next, Parameter);
            ++stats.TrainingSteps;
            ++stats.TrainingProducts;
        }
        Degree = degree;
        stats.MaxDegree = std::max(stats.MaxDegree, uint32_t(degree));
        return true;
    }

    void
    Evaluate(const Jet &base, const Jet &t, const Jet &b, Jet &out, Newton::AdaptiveStats &stats)
    {
        if (EntranceOnly) {
            // Evaluate just the pure powers of the squared entrance. The
            // old wide jet already includes every pure parameter term at
            // the unchanged parameter. The caller bounds all mixed terms.
            if (!b.Z.Upper().IsZero())
                throw FractalSharkSeriousException("Cannot shift an entrance-only Newton fit");
            Accumulator.Zero();
            for (size_t k = Degree; k > 0; --k) {
                JetMath::Add(Row.Z, Accumulator.Z, Coefficient(k, k));
                Row.D.Assign(Accumulator.D);
                Row.Q.Assign(Accumulator.Q);
                Math.Multiply(Accumulator, Row, t);
                ++stats.TableTerms;
            }
            JetMath::Add(out, base, Accumulator);
            return;
        }
        const auto &constant = base.Z;
        // Horner in b for a fixed power of t, then Horner in t. No division
        // by either input, including at the exact critical point.
        Accumulator.Zero();
        for (size_t k = Degree + 1; k > 0; --k) {
            const size_t i = k - 1;
            Row.Zero();
            for (size_t h = Degree - i + 1; h > 0; --h) {
                const size_t total = i + h - 1;
                Math.Multiply(ProductJet, Row, b);
                JetMath::Add(Row.Z, ProductJet.Z, total ? Coefficient(total, i) : constant);
                Row.D.Assign(ProductJet.D);
                Row.Q.Assign(ProductJet.Q);
                ++stats.TableTerms;
            }
            Math.Multiply(ProductJet, Accumulator, t);
            JetMath::Add(Accumulator, ProductJet, Row);
        }
        out.Assign(Accumulator);
    }

    uint32_t Bits, TrainingBits;
    const bool EntranceOnly;
    size_t Degree{};
    JetMath Math;
    JetDisk Parameter, Z, Next, Factor, Term, SumTerm, One;
    Jet Accumulator, Row, ProductJet;
    std::array<std::unique_ptr<JetDisk>, (MaxDegree + 1) * (MaxDegree + 2) / 2> Terms;
};

DifferentialPolynomial::DifferentialPolynomial(uint32_t bits, uint32_t trainingBits, Variables variables)
    : m_State(std::make_unique<State>(bits, trainingBits, variables))
{
}
DifferentialPolynomial::~DifferentialPolynomial() = default;
bool
DifferentialPolynomial::Train(const JetDisk &base,
                              uint64_t length,
                              size_t degree,
                              Newton::AdaptiveStats &stats)
{
    return m_State->Train(base, length, degree, stats);
}
void
DifferentialPolynomial::Evaluate(
    const Jet &base, const Jet &t, const Jet &b, Jet &out, Newton::AdaptiveStats &stats)
{
    m_State->Evaluate(base, t, b, out, stats);
}
size_t
DifferentialPolynomial::Degree() const
{
    return m_State->Degree;
}
bool
DifferentialPolynomial::EntranceOnly() const
{
    return m_State->EntranceOnly;
}
size_t
DifferentialPolynomial::Bytes() const
{
    const auto degree = m_State->Degree;
    const auto terms = m_State->EntranceOnly ? degree : degree * (degree + 3) / 2;
    return sizeof(State) + (terms + 7) * DiskBytes(m_State->TrainingBits) +
           19 * DiskBytes(m_State->Bits);
}

class DifferentialTable::State {
public:
    explicit State(uint32_t bits)
        : Bits(bits), Math(bits), Coefficient(bits), Numerator(bits), Difference(bits), Quotient(bits),
          ProductJet(bits), Value(bits)
    {
    }

    bool
    Append(const Jet &node, const Jet &value, Newton::AdaptiveStats &stats)
    {
        if (Count >= MaxNodes || !node.Errors().Weight(0).IsZero() || !value.Errors().Finite())
            return false;
        // The Newton coefficient for x_i can be built by successively
        // peeling the previous leading terms off y_i. Commit only after
        // all divisors have passed. A collision leaves the table usable.
        Coefficient.Assign(value);
        for (size_t i = 0; i < Count; ++i) {
            JetMath::Difference(Numerator, Coefficient, *Terms[i]);
            JetMath::Difference(Difference, node, *Nodes[i]);
            ++stats.TableDivisions;
            if (!Math.Divide(Quotient, Numerator, Difference))
                return false;
            Coefficient.Swap(Quotient);
        }
        Nodes[Count] = std::make_unique<Jet>(Bits);
        Terms[Count] = std::make_unique<Jet>(Bits);
        Nodes[Count]->Assign(node);
        if (!Nodes[Count]->Errors().Weight(0).IsZero())
            return false;
        Terms[Count]->Assign(Coefficient);
        ++Count;
        stats.MaxNodes = std::max(stats.MaxNodes, uint32_t(Count));
        return true;
    }

    bool
    Evaluate(const Jet &input,
             int64_t scale,
             int64_t domain,
             RefOrbitErrorBound mass,
             Jet &out,
             Newton::AdaptiveStats &stats)
    {
        if (!Count || !RefOrbitErrorBound::Less(input.Upper().Weight(scale),
                                                RefOrbitErrorBound::PowerOfTwo(domain)))
            return false;
        Value.Zero();
        // Centered analytic remainder M * product ||t-x_i||/(R-||x_i||).
        // The half-domain check supplies a safe power-of-two lower bound.
        for (size_t n = Count; n > 0; --n) {
            const size_t i = n - 1;
            if (!RefOrbitErrorBound::Less(Nodes[i]->Upper().Weight(scale),
                                          RefOrbitErrorBound::PowerOfTwo(domain - 1)))
                return false;
            JetMath::Difference(Difference, input, *Nodes[i]);
            mass = Product(
                mass,
                RefOrbitErrorBound::ScaleByPowerOfTwo(Difference.Upper().Weight(scale), 1 - domain));
            Math.Multiply(ProductJet, Value, Difference);
            JetMath::Add(Value, ProductJet, *Terms[i]);
            ++stats.TableTerms;
        }
        out.Assign(Value);
        out.Charge(mass, scale);
        return out.Errors().Finite();
    }

    uint32_t Bits;
    size_t Count{};
    JetMath Math;
    Jet Coefficient, Numerator, Difference, Quotient, ProductJet, Value;
    std::array<std::unique_ptr<Jet>, MaxNodes> Nodes, Terms;
};

DifferentialTable::DifferentialTable(uint32_t bits) : m_State(std::make_unique<State>(bits)) {}
DifferentialTable::~DifferentialTable() = default;
bool
DifferentialTable::Append(const Jet &node, const Jet &value, Newton::AdaptiveStats &stats)
{
    return m_State->Append(node, value, stats);
}
bool
DifferentialTable::Evaluate(const Jet &input,
                            int64_t scale,
                            int64_t domain,
                            RefOrbitErrorBound mass,
                            Jet &out,
                            Newton::AdaptiveStats &stats)
{
    return m_State->Evaluate(input, scale, domain, mass, out, stats);
}
size_t
DifferentialTable::Size() const
{
    return m_State->Count;
}
size_t
DifferentialTable::Bytes() const
{
    return sizeof(State) + (6 * m_State->Count + 27) * DiskBytes(m_State->Bits);
}

namespace {

// Keep the three digit arrays in file mappings. Slots are allocated
// only for actual endpoints of scheduled pairs and shared by all levels
// interested in that index. A jump across a request leaves no fake row.
class VisitArchive {
public:
    size_t
    Append(const Jet &point)
    {
        const auto id = m_Z.Size();
        m_Z.Append(point.Z.Center, point.Z.Error, point.Z.Center.Norm());
        m_D.Append(point.D.Center, point.D.Error, point.D.Center.Norm());
        m_Q.Append(point.Q.Center, point.Q.Error, point.Q.Center.Norm());
        return id;
    }

    void
    Load(size_t id, Jet &out) const
    {
        out.Z.Error = m_Z.Load(id, out.Z.Center);
        out.D.Error = m_D.Load(id, out.D.Center);
        out.Q.Error = m_Q.Load(id, out.Q.Center);
    }

    size_t
    Bytes() const
    {
        return m_Z.Bytes() + m_D.Bytes() + m_Q.Bytes();
    }
    static constexpr size_t Missing = std::numeric_limits<size_t>::max();

private:
    TemplateHistory m_Z, m_D, m_Q;
};

struct TraversalPair {
    size_t Input, Output;
};

struct PendingVisit {
    uint64_t End;
    size_t Input;
};

struct DifferentialLevel {
    DifferentialLevel(uint64_t length, uint32_t bits, const Jet &endpoint, int64_t exponent)
        : Length(length), Base(bits), Domain(exponent)
    {
        Base.Assign(endpoint);
        ResetVisits();
    }

    void
    ResetVisits()
    {
        // Slot zero always denotes the exact critical point. The rest
        // of the observations belong exclusively to this parameter.
        Schedule[0] = {Length, 0};
        Requested = 1;
        Due = Count = Prepared = 0;
        Table.reset();
    }

    uint64_t Length;
    Jet Base;
    int64_t Domain;
    RefOrbitErrorBound Mass, Sensitivity;
    std::unique_ptr<DifferentialPolynomial> Polynomial;
    size_t AttemptedDegree{}, AttemptedEntranceDegree{};
    // Divided differences are valid only for the parameter, derivative
    // scale and visits used to build them. The Taylor model survives a shift.
    std::unique_ptr<DifferentialTable> Table;
    int64_t Scale{};
    std::array<TraversalPair, DifferentialTable::MaxNodes> Visits{};
    size_t Count{}, Prepared{};
    std::array<PendingVisit, DifferentialTable::MaxNodes> Schedule{};
    size_t Requested{}, Due{};
};

RefOrbitErrorBound
Larger(RefOrbitErrorBound a, RefOrbitErrorBound b)
{
    return RefOrbitErrorBound::Less(a, b) ? b : a;
}

// A power of two close to the largest useful r keeps derivative errors
// in the same units as the input displacement. The explicit domain and
// propagated endpoint checks below remain authoritative.
int64_t
WeightScale(const JetRadii &t, RefOrbitErrorBound shift, int64_t domain)
{
    const auto size = Larger(t.Z, shift);
    const int64_t leading = size.IsZero() ? domain - GMP_NUMB_BITS : size.BinaryExponent();
    auto scale = std::min(domain - 2, leading - 3);
    if (!t.D.IsZero())
        scale = std::min(scale, leading - t.D.BinaryExponent() - 3);
    if (!t.Q.IsZero())
        scale = std::min(scale, (leading - t.Q.BinaryExponent()) / 2 - 3);
    return scale;
}

bool
Adequate(const Jet &value, uint32_t goal)
{
    if (!value.Errors().Finite() || !Inside(value.Z.Upper()))
        return false;
    const auto d = value.D.Center.Norm();
    if (!d.IsFinite())
        return false;
    // Spend error in parameter units. Later growth is charged at each
    // subsequent ordinary step/jump and again at the actual correction.
    const auto scale = Larger(RefOrbitErrorBound::PowerOfTwo(0), d);
    return RefOrbitErrorBound::Less(value.Z.Error,
                                    RefOrbitErrorBound::ScaleByPowerOfTwo(scale, -int64_t(goal))) &&
           RefOrbitErrorBound::Less(value.D.Error, RefOrbitErrorBound::ScaleByPowerOfTwo(scale, -4));
}

} // namespace

class NewtonMaps::State {
public:
    State(uint32_t bits, uint64_t period, Newton::AdaptiveStats &stats)
        : Bits(bits), Period(period), Stats(stats), Math(bits), Parameter(bits), Offset(bits),
          Input(bits), Node(bits), Start(bits), Result(bits), Temporary(bits), Constant(bits)
    {
    }

    void
    Begin(const JetDisk &parameter, bool rebuild)
    {
        Archive = std::make_unique<VisitArchive>();
        if (!Initialized || rebuild) {
            for (auto &level : Levels)
                level.reset();
            Prefix.Clear();
            Gain = RefOrbitErrorBound::PowerOfTwo(1);
            Nonlinear = {};
            Parameter.Assign(parameter);
            Initialized = true;
        }
        Offset.Zero();
        JetMath::Difference(Offset.Z, parameter, Parameter);
        Offset.D.Set(1);
        Shifted = !Offset.Z.Upper().IsZero();
        Start.Zero();
        Archive->Append(Start);
        Boundary = Period;
        for (auto &level : Levels) {
            if (level && !level->Mass.IsZero()) {
                level->ResetVisits();
                Boundary = std::min(Boundary, level->Length);
            }
        }
    }

    void
    Observe(uint64_t index, RefOrbitErrorBound z)
    {
        // Only this parameter can extend its prefix. A positive resume
        // with no prefix merely loses opportunities to train new levels.
        if (Shifted || index != Prefix.Size() + 1 || index > Period / 2)
            return;
        Prefix.Append(z);
        Before = Nonlinear;
        if (!z.IsZero() && z.IsFinite())
            Nonlinear =
                Sum(Nonlinear, RefOrbitErrorBound::ScaleByPowerOfTwo(Gain, -1 - z.BinaryExponent()));
        Gain = Sum(RefOrbitErrorBound::PowerOfTwo(0), Product(Twice(z), Gain));
    }

    bool
    Enclose(DifferentialLevel &level)
    {
        // On ||t||, ||b|| <= R, the mass of the polynomial relative to
        // the old critical orbit starts at 2R. Its recurrence encloses
        // terms of *all* degrees. The second recurrence transports a
        // separate entrance discrepancy at a fixed parameter.
        const auto radius = RefOrbitErrorBound::PowerOfTwo(level.Domain);
        auto variation = Twice(radius);
        auto sensitivity = RefOrbitErrorBound::PowerOfTwo(0);
        for (size_t j = 0; j + 1 < level.Length; ++j) {
            if (Stopping(j))
                return false;
            const auto z = Prefix.Get(j);
            sensitivity = Product(Twice(Sum(z, variation)), sensitivity);
            variation = Sum(Product(Sum(Twice(z), variation), variation), radius);
            ++Stats.EnvelopeSteps;
            if (!Inside(variation) || !sensitivity.IsFinite())
                return false;
        }
        level.Mass = variation;
        level.Sensitivity = sensitivity;
        return true;
    }

    void
    Discover(uint64_t index, const Jet &state)
    {
        if (Shifted || index < MinimumBlock || index != Prefix.Size() || index > Period / 2 ||
            Before.IsZero() || !Before.IsFinite())
            return;
        // A geometrically spaced history keeps the sum of training
        // lengths linear, even if almost every sample is a small return.
        auto &slot = Levels[std::bit_width(index) - 1];
        if (slot)
            return;
        slot = std::make_unique<DifferentialLevel>(index, Bits, state, -Before.BinaryExponent() - 3);
        if (Enclose(*slot))
            ++Stats.Levels;
        // A zero mass marks a checked but unusable length. Do not run
        // another length-sized scan on the very next iteration.
    }

    void
    Mark(uint64_t index, const Jet &state, bool small)
    {
        if (!index)
            return;
        if (small)
            Discover(index, state);
        size_t current = VisitArchive::Missing;
        const auto save = [&] {
            if (current == VisitArchive::Missing)
                current = Archive->Append(state);
            return current;
        };
        Boundary = Period;
        for (auto &slot : Levels) {
            if (!slot || !slot->Mass.IsFinite() || slot->Mass.IsZero())
                continue;
            auto &level = *slot;
            // Requests are in index order. Only a visit at exactly the
            // requested endpoint completes a pair, including a checked
            // endpoint of another jump. Skip holes without looking back.
            while (level.Due < level.Requested && level.Schedule[level.Due].End <= index) {
                const auto visit = level.Schedule[level.Due++];
                if (visit.End == index)
                    level.Visits[level.Count++] = {visit.Input, save()};
            }
            // Test the constant part first. No choice of derivative scale
            // can rescue a label already outside the half-domain. Even a
            // near return on every step stores at most 2*MaxNodes slots
            // per length instead of a wide triple at every small sample.
            if (small && level.Requested < level.Schedule.size() && level.Length <= Period - index &&
                RefOrbitErrorBound::Less(Square(state.Z.Upper()),
                                         RefOrbitErrorBound::PowerOfTwo(level.Domain - 1)))
                level.Schedule[level.Requested++] = {index + level.Length, save()};
            if (level.Due < level.Requested)
                Boundary = std::min(Boundary, level.Schedule[level.Due].End);
        }
        if (small)
            Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
    }

    bool
    Interpolate(DifferentialLevel &level, int64_t scale, Jet &out)
    {
        if (level.Count < 2)
            return false;
        if (!level.Table || level.Scale != scale) {
            level.Table = std::make_unique<DifferentialTable>(Bits);
            level.Scale = scale;
            level.Prepared = 0;
        }
        // A node is an exact dyadic *label*. Move all input uncertainty
        // to its ordinate once, rather than perturbing every denominator.
        while (level.Prepared < level.Count) {
            const auto pair = level.Visits[level.Prepared++];
            Archive->Load(pair.Input, Start);
            Math.Multiply(Node, Start, Start);
            if (!RefOrbitErrorBound::Less(Node.Upper().Weight(scale),
                                          RefOrbitErrorBound::PowerOfTwo(level.Domain - 1)))
                continue;
            Archive->Load(pair.Output, Result);
            Result.Charge(Product(level.Sensitivity, Node.Errors().Weight(scale)), scale);
            Node.SetErrors({});
            level.Table->Append(Node, Result, Stats);
        }
        if (level.Table->Size() < 2)
            return false;
        return level.Table->Evaluate(Input, scale, level.Domain, level.Mass, out, Stats);
    }

    bool
    ShiftPrefix(const DifferentialLevel &level, int64_t scale, RefOrbitErrorBound ratio, Jet &out)
    {
        // A current zero entrance is the important cross-parameter case.
        // Predict (z+d*b+q*b^2/2, d+q*b, q) and charge every discarded term
        // from the same analytic domain, starting with the cubic.
        Constant.Zero();
        Node.Z.Set(1);
        mpf_div_2exp(Node.Z.Center.X, Node.Z.Center.X, 1);
        Math.Multiply(Constant.Z, level.Base.Q, Node.Z);
        Math.Multiply(Temporary, Constant, Offset);
        Constant.Z.Assign(level.Base.D);
        JetMath::Add(Result, Temporary, Constant);
        Math.Multiply(Temporary, Result, Offset);
        Constant.Z.Assign(level.Base.Z);
        JetMath::Add(out, Temporary, Constant);
        out.Charge(Product(level.Mass, Product(Square(ratio), ratio)), scale);
        return out.Errors().Finite();
    }

    bool
    Polynomial(
        DifferentialLevel &level, int64_t scale, RefOrbitErrorBound ratio, uint32_t goal, Jet &out)
    {
        // A large incoming slope can dominate the original critical
        // derivative by thousands of bits. Discount a limb of that gain
        // for planning. Adequate() still tests the actual endpoint.
        const auto incoming = Product(level.Sensitivity, Input.D.Upper());
        const auto forecast = RefOrbitErrorBound::ScaleByPowerOfTwo(incoming, -int64_t(GMP_NUMB_BITS));
        const auto slope =
            Larger(RefOrbitErrorBound::PowerOfTwo(0), Larger(level.Base.D.Upper(), forecast));
        const auto tolerance = RefOrbitErrorBound::ScaleByPowerOfTwo(slope, -int64_t(goal));
        const auto leading = Product(level.Mass, ratio);
        auto tail = leading;
        size_t degree = 0;
        do {
            ++degree;
            tail = Product(tail, ratio);
        } while (degree < DifferentialPolynomial::MaxDegree &&
                 !RefOrbitErrorBound::Less(tail, tolerance));
        if (!RefOrbitErrorBound::Less(tail, tolerance))
            return false;

        // At unchanged c, all pure parameter powers are already in the
        // old endpoint jet. Every omitted mixed monomial contributes
        // at least one factor of each normalized input. Its value is
        // identically zero because b=(0,1,0). Compare the contribution
        // to D, in slope units, with a two-limb relative reserve. The
        // curvature disk separately controls eligibility for Halley.
        const auto parameterRatio =
            RefOrbitErrorBound::ScaleByPowerOfTwo(Offset.Upper().Weight(scale), -level.Domain);
        const auto mixed = Product(leading, parameterRatio);
        const auto derivativeBudget =
            RefOrbitErrorBound::ScaleByPowerOfTwo(slope, scale - 2 * int64_t(GMP_NUMB_BITS));
        // When CPU policy allows a full-width fit, favor a reusable parameter
        // model if the mixed terms are significant at the target scale.
        // Otherwise a second correction would retrain every such level.
        // Above the CPU fitting limit only a reduced fit is economical.
        constexpr int64_t maxFit = HpShark::DirectConvolution::Policy::AutoMinimumBits;
        const bool entranceOnly = !Shifted && RefOrbitErrorBound::Less(mixed, derivativeBudget) &&
                                  (Bits > maxFit || RefOrbitErrorBound::Less(mixed, tolerance));
        if (!level.Polynomial || degree > level.Polynomial->Degree() ||
            (!entranceOnly && level.Polynomial->EntranceOnly())) {
            auto &attempted = entranceOnly ? level.AttemptedEntranceDegree : level.AttemptedDegree;
            if (degree <= attempted)
                return false;
            // A reduced-width scalar reference supplies the coefficients.
            // Cover the leading response, a domain-sized perturbation of
            // that reference and two guard limbs. Skip CPU fitting when
            // it would itself require a GPU-sized working precision.
            const auto useful =
                leading.IsZero() ? 0 : leading.BinaryExponent() - tolerance.BinaryExponent();
            if (useful > maxFit)
                return false;
            const auto needed = useful - std::min<int64_t>(0, level.Domain) +
                                2 * int64_t(GMP_NUMB_BITS) + int64_t(std::bit_width(level.Length));
            const auto budget = std::min<uint32_t>(Bits, maxFit);
            const auto width = entranceOnly
                                   ? std::min(budget,
                                              WholeLimbs(static_cast<uint32_t>(
                                                  std::clamp<int64_t>(needed, GMP_NUMB_BITS, maxFit))))
                                   : budget;
            // Full bivariate fits may be needed for later translates.
            // Their quadratic terms include the true second derivative.
            const size_t requested = entranceOnly ? degree : std::max<size_t>(degree, 2);
            attempted = requested;
            auto model = std::make_unique<DifferentialPolynomial>(
                Bits,
                width,
                entranceOnly ? DifferentialPolynomial::Variables::Entrance
                             : DifferentialPolynomial::Variables::EntranceAndParameter);
            if (!model->Train(Parameter, level.Length, requested, Stats))
                return false;
            if (Platform::EnvironmentVariable("FS_NEWTON_STUDY"))
                Log::LogLine(__FILE__, __LINE__)
                    << "Newton fit length " << level.Length
                    << (entranceOnly ? ", entrance" : ", bivariate") << ", degree " << requested
                    << ", training precision " << width << " bits";
            level.Polynomial = std::move(model);
        }
        while (degree++ < level.Polynomial->Degree())
            tail = Product(tail, ratio);
        level.Polynomial->Evaluate(level.Base, Input, Offset, out, Stats);
        out.Charge(tail, scale);
        if (level.Polynomial->EntranceOnly()) {
            auto radii = out.Errors();
            radii.ChargeDerivatives(mixed, scale);
            out.SetErrors(radii);
        }
        return out.Errors().Finite();
    }

    void
    Extend(uint64_t index, uint64_t length, const Jet &out)
    {
        // A previously skipped interior can support a longer enclosing
        // disk. Transport *bounds* along the original prefix. No high
        // precision jet, derivative or artificial observation is emitted.
        if (Shifted || index != Prefix.Size() || index >= Period / 2)
            return;
        auto variation = Input.Z.Upper();
        for (size_t i = 1; i < length && index + i <= Period / 2; ++i) {
            if (Stopping(i))
                return;
            const auto z = Prefix.Get(i - 1);
            Observe(index + i, Sum(z, variation));
            variation = Product(Sum(Twice(z), variation), variation);
            ++Stats.EnvelopeSteps;
        }
        Observe(index + length, out.Z.Upper());
    }

    NewtonJump
    Try(uint64_t index, const Jet &state, uint32_t goal, Jet &out)
    {
        const bool small =
            !index ||
            (index >= MinimumBlock && !state.Z.Upper().IsZero() &&
             RefOrbitErrorBound::Less(state.Z.Upper(), RefOrbitErrorBound::PowerOfTwo(-MinimumDepth)));
        if (small || index == Boundary)
            Mark(index, state, small);
        if (!small || (!index && !Shifted) || Period - index < MinimumBlock)
            return {};
        Math.Multiply(Input, state, state);
        const auto t = Input.Upper();
        const auto shift = Offset.Z.Upper();
        if (!t.Finite() || !shift.IsFinite())
            return {};
        for (size_t n = Levels.size(); n > 0; --n) {
            auto &entry = Levels[n - 1];
            if (!entry || !entry->Mass.IsFinite() || entry->Mass.IsZero() ||
                entry->Length > Period - index)
                continue;
            auto &level = *entry;
            const auto scale = WeightScale(t, shift, level.Domain);
            const auto radius = Larger(t.Weight(scale), Offset.Upper().Weight(scale));
            const auto ratio = RefOrbitErrorBound::ScaleByPowerOfTwo(radius, -level.Domain);
            if (!RefOrbitErrorBound::Less(ratio, RefOrbitErrorBound::PowerOfTwo(-1)))
                continue;

            auto kind = JumpKind::None;
            if (!index && ShiftPrefix(level, scale, ratio, out) && Adequate(out, goal))
                kind = JumpKind::Polynomial;
            else if (Interpolate(level, scale, out) && Adequate(out, goal))
                kind = JumpKind::Interpolation;
            else if (Polynomial(level, scale, ratio, goal, out) && Adequate(out, goal))
                kind = JumpKind::Polynomial;
            Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
            if (kind != JumpKind::None) {
                Extend(index, level.Length, out);
                Boundary = index + level.Length;
                return {level.Length, kind, Shifted};
            }
            ++Stats.RejectedJumps;
            if (AbortMonitor::GetStopCalculatingGlobal())
                break;
        }
        return {};
    }

    size_t
    Bytes() const
    {
        size_t bytes = Prefix.Bytes() + (Archive ? Archive->Bytes() : 0);
        for (const auto &entry : Levels) {
            if (!entry)
                continue;
            bytes += sizeof(DifferentialLevel) + 3 * DiskBytes(Bits);
            if (entry->Polynomial)
                bytes += entry->Polynomial->Bytes();
            if (entry->Table)
                bytes += entry->Table->Bytes();
        }
        return bytes;
    }

    uint32_t Bits;
    uint64_t Period;
    Newton::AdaptiveStats &Stats;
    JetMath Math;
    JetDisk Parameter;
    Jet Offset, Input, Node, Start, Result, Temporary, Constant;
    std::array<std::unique_ptr<DifferentialLevel>, std::numeric_limits<uint64_t>::digits> Levels;
    ScratchRows<RefOrbitErrorBound> Prefix;
    std::unique_ptr<VisitArchive> Archive;
    RefOrbitErrorBound Gain, Nonlinear, Before;
    uint64_t Boundary{};
    bool Initialized{}, Shifted{};
};

NewtonMaps::NewtonMaps(uint32_t bits, uint64_t period, Newton::AdaptiveStats &stats)
    : m_State(std::make_unique<State>(bits, period, stats))
{
}
NewtonMaps::~NewtonMaps() = default;
void
NewtonMaps::Begin(const JetDisk &parameter, bool rebuild)
{
    m_State->Begin(parameter, rebuild);
}
void
NewtonMaps::Observe(uint64_t index, RefOrbitErrorBound upper)
{
    m_State->Observe(index, upper);
}
bool
NewtonMaps::Shifted() const
{
    return m_State->Shifted;
}
uint64_t
NewtonMaps::Boundary() const
{
    return m_State->Boundary;
}
NewtonJump
NewtonMaps::Try(uint64_t index, const Jet &state, uint32_t goal, Jet &out)
{
    return m_State->Try(index, state, goal, out);
}
size_t
NewtonMaps::Bytes() const
{
    return m_State->Bytes();
}

} // namespace FractalShark::ReturnMap
