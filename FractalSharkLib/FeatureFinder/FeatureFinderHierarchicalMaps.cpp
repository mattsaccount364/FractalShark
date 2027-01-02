#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalMaps.h"
#include "FeatureFinderPolynomialFit.h"
#include "HpSharkFeatureFinderResults.h"
#include "ScopedMpir.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <limits>
#include <optional>
#include <vector>

namespace FractalShark {
namespace {

size_t
DiskBytes(uint32_t bits)
{
    constexpr size_t overhead = 2; // MPIR carry and guard limbs per scalar
    return sizeof(FeatureFinderComplexDisk) +
           2 * sizeof(mp_limb_t) * (RoundToMpirLimbBits(bits) / GMP_NUMB_BITS + overhead);
}

bool
StopFeatureFinderFit(uint64_t index)
{
    return (index & 63) == 0 && AbortMonitor::GetStopCalculatingGlobal();
}

} // namespace

class FeatureFinderDerivativeTable::State {
public:
    explicit State(uint32_t bits)
        : Bits(bits), Math(bits), Coefficient(bits), Numerator(bits), Difference(bits), Quotient(bits),
          ProductJet(bits), Value(bits)
    {
    }

    bool
    Append(const FeatureFinderJet &node,
           const FeatureFinderJet &value,
           FeatureFinderHierarchicalStats &stats)
    {
        if (Count >= MaxNodes || !node.Errors().Weight(0).IsZero() || !value.Errors().Finite())
            return false;
        // The Newton coefficient for x_i can be built by successively
        // peeling the previous leading terms off y_i. Commit only after
        // all divisors have passed. A collision leaves the table usable.
        Coefficient.Assign(value);
        for (size_t i = 0; i < Count; ++i) {
            // Each quotient can involve millions of bits. Cancellation
            // before the commit below leaves the previous diagonal valid.
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
            FeatureFinderDerivativeMath::Difference(Numerator, Coefficient, *Terms[i]);
            FeatureFinderDerivativeMath::Difference(Difference, node, *Nodes[i]);
            ++stats.TableDivisions;
            if (!Math.Divide(Quotient, Numerator, Difference))
                return false;
            Coefficient.Swap(Quotient);
        }
        Nodes[Count] = std::make_unique<FeatureFinderJet>(Bits);
        Terms[Count] = std::make_unique<FeatureFinderJet>(Bits);
        Nodes[Count]->Assign(node);
        if (!Nodes[Count]->Errors().Weight(0).IsZero())
            return false;
        Terms[Count]->Assign(Coefficient);
        ++Count;
        stats.MaxNodes = std::max(stats.MaxNodes, uint32_t(Count));
        return true;
    }

    bool
    Evaluate(const FeatureFinderJet &input,
             int64_t scale,
             int64_t domain,
             ReturnMapErrorBound mass,
             FeatureFinderJet &out,
             FeatureFinderHierarchicalStats &stats)
    {
        if (!Count || !ReturnMapErrorBound::Less(input.Upper().Weight(scale),
                                                 ReturnMapErrorBound::PowerOfTwo(domain)))
            return false;
        Value.Zero();
        FeatureFinderDerivativeBounds remainder{mass, mass, mass};
        // Centered analytic remainder M * product ||t-x_i||/(R-||x_i||).
        // The half-domain check supplies a safe power-of-two lower bound.
        for (size_t n = Count; n > 0; --n) {
            // Poll inside the wide diagonal as well as during insertion.
            // A cancelled partial result never reaches the destination.
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
            const size_t i = n - 1;
            if (!ReturnMapErrorBound::Less(Nodes[i]->Upper().Weight(scale),
                                           ReturnMapErrorBound::PowerOfTwo(domain - 1)))
                return false;
            FeatureFinderDerivativeMath::Difference(Difference, input, *Nodes[i]);
            // The full domain check is common. Bound the value, slope and
            // curvature remainder in their respective quotient algebras.
            const auto distance = Difference.Upper().PrefixWeights(scale);
            const auto advance = [domain](ReturnMapErrorBound previous, ReturnMapErrorBound delta) {
                return ReturnMapErrorBound::Multiply(
                    previous, ReturnMapErrorBound::ScaleByPowerOfTwo(delta, 1 - domain));
            };
            remainder = {advance(remainder.Z, distance.Z),
                         advance(remainder.D, distance.D),
                         advance(remainder.Q, distance.Q)};
            Math.Multiply(ProductJet, Value, Difference);
            FeatureFinderDerivativeMath::Add(Value, ProductJet, *Terms[i]);
            ++stats.TableTerms;
        }
        out.Assign(Value);
        auto errors = out.Errors();
        errors.ChargePrefixes(remainder, scale);
        out.SetErrors(errors);
        return out.Errors().Finite();
    }

    uint32_t Bits;
    size_t Count{};
    FeatureFinderDerivativeMath Math;
    FeatureFinderJet Coefficient, Numerator, Difference, Quotient, ProductJet, Value;
    std::array<std::unique_ptr<FeatureFinderJet>, MaxNodes> Nodes, Terms;
};

FeatureFinderDerivativeTable::FeatureFinderDerivativeTable(uint32_t bits)
    : m_State(std::make_unique<State>(bits))
{
}
FeatureFinderDerivativeTable::~FeatureFinderDerivativeTable() = default;
bool
FeatureFinderDerivativeTable::Append(const FeatureFinderJet &node,
                                     const FeatureFinderJet &value,
                                     FeatureFinderHierarchicalStats &stats)
{
    return m_State->Append(node, value, stats);
}
bool
FeatureFinderDerivativeTable::Evaluate(const FeatureFinderJet &input,
                                       int64_t scale,
                                       int64_t domain,
                                       ReturnMapErrorBound mass,
                                       FeatureFinderJet &out,
                                       FeatureFinderHierarchicalStats &stats)
{
    return m_State->Evaluate(input, scale, domain, mass, out, stats);
}
size_t
FeatureFinderDerivativeTable::Size() const
{
    return m_State->Count;
}
size_t
FeatureFinderDerivativeTable::Bytes() const
{
    return sizeof(State) + (6 * m_State->Count + 27) * DiskBytes(m_State->Bits);
}

namespace {

// The critical entrance is always the exact zero jet. Reserve ID 0
// for it without touching any mapped page. Each other visit owns three
// consecutive rows in a single packed history. All levels referring to
// that visit share its ID. A jump across a request leaves no fake row.
class FeatureFinderVisitArchive {
public:
    static constexpr size_t Critical = 0;
    static constexpr size_t Missing = std::numeric_limits<size_t>::max();

    void
    Clear()
    {
        m_History.Clear();
    }

    size_t
    Append(const FeatureFinderJet &point)
    {
        const auto id = m_History.Size() + 1;
        m_History.Append(point.Z.Center, point.Z.Error, ReturnMapMagnitude(point.Z.Center));
        m_History.Append(point.D.Center, point.D.Error, ReturnMapMagnitude(point.D.Center));
        m_History.Append(point.Q.Center, point.Q.Error, ReturnMapMagnitude(point.Q.Center));
        return id;
    }

    ReturnMapErrorBound
    LabelUpper(size_t id) const
    {
        // Handles are one-based. The value is the first row in the triple.
        return id == Critical ? ReturnMapErrorBound{} : m_History.Upper(id - 1);
    }

    void
    LoadLabel(size_t id, FeatureFinderComplexDisk &label) const
    {
        // Table labels are the stored dyadics. Input uncertainty belongs
        // to the ordinate and is charged when a table is actually tried.
        if (id == Critical)
            label.Set(0);
        else {
            m_History.Load(id - 1, label.Center);
            label.Error = {};
        }
    }

    void
    Load(size_t id, FeatureFinderJet &out) const
    {
        if (id == Critical) {
            out.Zero();
            return;
        }
        out.Z.Error = m_History.Load(id - 1, out.Z.Center);
        out.D.Error = m_History.Load(id, out.D.Center);
        out.Q.Error = m_History.Load(id + 1, out.Q.Center);
    }

    size_t
    Bytes() const
    {
        return m_History.Bytes();
    }

private:
    ReturnMapHistory m_History;
};

struct FeatureFinderTraversalPair {
    size_t Input, Output;
};

struct FeatureFinderPendingVisit {
    uint64_t End;
    size_t Input;
};

// A positive dyadic gap is a *lower* bound on the true magnitude.
// Missing lower bounds never invalidate an otherwise useful map. They
// merely require the independent full-precision scan before publication.
struct FeatureFinderOrbitBracket {
    static constexpr int64_t Missing = std::numeric_limits<int64_t>::min();
    ReturnMapErrorBound Upper;
    int64_t Gap{Missing};

    static FeatureFinderOrbitBracket
    Endpoint(const FeatureFinderComplexDisk &z)
    {
        int64_t gap{};
        const bool separated = FeatureFinderDerivativeMath::Divisor(z, gap);
        return {z.Upper(), separated ? gap : Missing};
    }

    FeatureFinderOrbitBracket
    Translate(ReturnMapErrorBound drift) const
    {
        const bool separated =
            Gap != Missing && ReturnMapErrorBound::Less(drift, ReturnMapErrorBound::PowerOfTwo(Gap - 1));
        return {ReturnMapErrorBound::Add(Upper, drift), separated ? Gap - 1 : Missing};
    }
};

// At row j, G bounds |D_j| and S includes every earlier g_i/(2 L_i),
// where L_i <= |Z_i| <= U_i. The linearized remainder for a parameter
// move of size h is at most 2 G S h^2 and the change in slope at most
// 4 G S h provided 8 S h < 1. See NewtonHierarchicalValidation.lean.
// Advance consumes rows 1 through p-1 only. The final row may be zero.
struct FeatureFinderVariation {
    ReturnMapErrorBound Gain{ReturnMapErrorBound::PowerOfTwo(0)};
    ReturnMapErrorBound Sum{};

    void
    Advance(ReturnMapErrorBound upper, int64_t gap, bool constant)
    {
        Sum = ReturnMapErrorBound::Add(Sum, ReturnMapErrorBound::ScaleByPowerOfTwo(Gain, -1 - gap));
        Gain = ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(upper), Gain);
        if (constant)
            Gain = ReturnMapErrorBound::Add(Gain, ReturnMapErrorBound::PowerOfTwo(0));
    }
};

// The interior maps G to a G + b and S to S + c G + d. Propagate
// (a,c) and (b,d) once while enclosing the training prefix. Every visit
// then pays a constant number of products, even across nested jumps.
struct FeatureFinderBlockVariation {
    FeatureFinderVariation Linear;
    FeatureFinderVariation Constant{{}, {}};
    ReturnMapErrorBound Relative{};
    bool Available{true};

    void
    Append(const FeatureFinderOrbitBracket &sample, ReturnMapErrorBound mass)
    {
        if (!Available || sample.Gap == FeatureFinderOrbitBracket::Missing) {
            Available = false;
            return;
        }
        // At normalized input size rho <= 1/2 the displacement is
        // <= rho * mass (no constant monomial). Check a single maximum
        // against rho on each visit before borrowing the halved gaps.
        const auto relative = ReturnMapErrorBound::ScaleByPowerOfTwo(mass, 1 - sample.Gap);
        if (!relative.IsFinite()) {
            Available = false;
            return;
        }
        if (ReturnMapErrorBound::Less(Relative, relative))
            Relative = relative;
        const auto upper =
            ReturnMapErrorBound::Add(sample.Upper, ReturnMapErrorBound::ScaleByPowerOfTwo(mass, -1));
        Linear.Advance(upper, sample.Gap - 1, false);
        Constant.Advance(upper, sample.Gap - 1, true);
    }

    bool
    Apply(FeatureFinderVariation &bound, ReturnMapErrorBound ratio) const
    {
        if (!Available || !ReturnMapErrorBound::Less(ratio, ReturnMapErrorBound::PowerOfTwo(-1)) ||
            !ReturnMapErrorBound::Less(ReturnMapErrorBound::Multiply(Relative, ratio),
                                       ReturnMapErrorBound::PowerOfTwo(0)))
            return false;
        bound.Sum = ReturnMapErrorBound::Add(
            bound.Sum,
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(Linear.Sum, bound.Gain),
                                     Constant.Sum));
        bound.Gain = ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(Linear.Gain, bound.Gain),
                                              Constant.Gain);
        return bound.Gain.IsFinite() && bound.Sum.IsFinite();
    }
};

struct FeatureFinderMapLevel {
    FeatureFinderMapLevel(uint64_t length,
                          uint32_t bits,
                          const FeatureFinderJet &endpoint,
                          int64_t exponent)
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
        Schedule[0] = {Length, FeatureFinderVisitArchive::Critical};
        VisitLimit = FeatureFinderDerivativeTable::InitialNodes;
        Requested = 1;
        Due = Count = Prepared = 0;
        MaxLabel = {};
        Table.reset();
    }

    uint64_t Length;
    FeatureFinderJet Base;
    int64_t Domain;
    ReturnMapErrorBound Mass, Sensitivity;
    std::optional<FeatureFinderBlockVariation> Variation;
    std::unique_ptr<FeatureFinderDerivativePolynomial> Polynomial;
    // Do not replace an active fit with an unrequested snapshot. The
    // required working width may differ at the shorter block.
    std::unique_ptr<FeatureFinderDerivativePolynomial> Captured;
    uint32_t Deferred{};
    size_t ActiveDegree{};
    size_t AttemptedDegree{}, AttemptedEntranceDegree{};
    // The coefficients and their physical error radii belong to this
    // parameter and these labels. Scale records how the ordinates were
    // enclosed. A change of scale requires fresh domain and remainder
    // checks. Only the Taylor model can survive a parameter shift.
    std::unique_ptr<FeatureFinderDerivativeTable> Table;
    int64_t Scale{};
    std::array<FeatureFinderTraversalPair, FeatureFinderDerivativeTable::MaxNodes> Visits{};
    size_t Count{}, Prepared{};
    ReturnMapErrorBound MaxLabel;
    std::array<FeatureFinderPendingVisit, FeatureFinderDerivativeTable::MaxNodes> Schedule{};
    size_t VisitLimit{}, Requested{}, Due{};
};

// Scalar MPIR products in a two-variable row. A complex square costs
// two real products, a general multiply three. For the quadratic term
// count pairs of distinct rows once, and the upper triangle within a row.
// These counts schedule work only. Error disks decide every acceptance.
constexpr uint32_t
RowPrice(size_t degree)
{
    constexpr uint32_t square = 2;
    constexpr uint32_t general = 3;
    size_t cost = square; // scalar prefix recurrence
    for (size_t k = 1; k <= degree; ++k) {
        cost += general * (k + 1);
        for (size_t a = 1; 2 * a <= k; ++a) {
            const size_t b = k - a;
            if (a == b)
                cost += (a + 1) * square + general * a * (a + 1) / 2;
            else
                cost += general * (a + 1) * (b + 1);
        }
    }
    return static_cast<uint32_t>(cost);
}

// Compare rows*price <= available*credit without overflowing on long
// periods. Only the small remainders need to be multiplied.
constexpr bool
FitsWork(uint64_t rows, uint32_t price, uint64_t available, uint32_t credit)
{
    if (rows / credit != available / price)
        return rows / credit < available / price;
    return (rows % credit) * price <= (available % price) * credit;
}

// The ordinary MPIR step uses three products for Z and four for D.
// This is a work estimate, not a prediction of a device's latency.
constexpr uint32_t OrdinaryPrice = 7;
// The first valid return near a power of two can hide a much deeper
// return before the next power of two. Reserve a slot on each side of
// the midpoint. The number of levels stays logarithmic and the sum
// of their lengths stays linear. Calls are for nonempty blocks only.
constexpr size_t FeatureFinderLevelCount = 2 * std::numeric_limits<uint64_t>::digits;

constexpr size_t
FeatureFinderLevelIndex(uint64_t length)
{
    const auto bit = std::bit_width(length) - 1;
    return 2 * bit + (bit ? ((length >> (bit - 1)) & 1) : 0);
}

static_assert(FeatureFinderLevelIndex(32) == FeatureFinderLevelIndex(47));
static_assert(FeatureFinderLevelIndex(47) + 1 == FeatureFinderLevelIndex(48));
static_assert(FeatureFinderLevelIndex(UINT64_MAX) + 1 == FeatureFinderLevelCount);

static_assert(RowPrice(3) == 54 && RowPrice(4) == 108 && RowPrice(5) == 192 && RowPrice(6) == 320 &&
              RowPrice(7) == 500);

// On short operands a long train of returns often pays for two additional
// diagonals. At high precision more diagonals would raise the width and
// composition cost of every piece. This cap controls proposals only.
constexpr size_t
FitDegreeLimit(uint32_t bits)
{
    constexpr size_t wideDegree = 5;
    return bits <= FeatureFinderFitWorkspace::ShortBits ? FeatureFinderDerivativePolynomial::MaxDegree
                                                        : wideDegree;
}
static_assert(FitsWork(UINT64_MAX, OrdinaryPrice, UINT64_MAX, OrdinaryPrice));

ReturnMapErrorBound
Larger(ReturnMapErrorBound a, ReturnMapErrorBound b)
{
    return ReturnMapErrorBound::Less(a, b) ? b : a;
}

// A power of two close to the largest useful r keeps derivative errors
// in the same units as the input displacement. The explicit domain and
// propagated endpoint checks below remain authoritative.
int64_t
WeightScale(const FeatureFinderDerivativeBounds &t, ReturnMapErrorBound shift, int64_t domain)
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
Adequate(const FeatureFinderJet &value, uint32_t goal)
{
    if (!value.Errors().Finite() || !InsideReturnMapDisk(value.Z.Upper()))
        return false;
    const auto d = ReturnMapMagnitude(value.D.Center);
    if (!d.IsFinite())
        return false;
    // Spend error in parameter units. Later growth is charged at each
    // subsequent ordinary step/jump and again at the actual correction.
    const auto scale = Larger(ReturnMapErrorBound::PowerOfTwo(0), d);
    return ReturnMapErrorBound::Less(value.Z.Error,
                                     ReturnMapErrorBound::ScaleByPowerOfTwo(scale, -int64_t(goal))) &&
           ReturnMapErrorBound::Less(value.D.Error, ReturnMapErrorBound::ScaleByPowerOfTwo(scale, -4));
}

} // namespace

class FeatureFinderHierarchicalMaps::State {
public:
    State(uint32_t bits,
          uint64_t period,
          Platform::TaskWorkers &workers,
          bool gpuAvailable,
          FeatureFinderHierarchicalStats &stats)
        : Bits(bits), Period(period), Workers(workers), Stats(stats), Math(bits), Parameter(bits),
          Offset(bits), Input(bits), Node(bits), Result(bits), Temporary(bits), Constant(bits)
    {
        if (Stats.Choice == FeatureFinderBackend::HierarchicalCpuST)
            Fits.Policy = FeatureFinderFitWorkspace::Execution::Serial;
        else if (gpuAvailable && Stats.Choice != FeatureFinderBackend::HierarchicalCpuMT)
            Fits.Policy = FeatureFinderFitWorkspace::Execution::Automatic;
        else
            Fits.Policy = FeatureFinderFitWorkspace::Execution::CpuPieces;
    }

    void
    Begin(const FeatureFinderComplexDisk &parameter, bool rebuild)
    {
        // Each pass needs its own continuous evidence. In particular a
        // positive checkpoint cannot borrow the preceding parameter's rows.
        Proof = {};
        Covered = 0;
        Continuous = true;
        if (!Initialized || rebuild) {
            for (auto &level : Levels)
                level.reset();
            Prefix.Clear();
            Pending.Clear();
            LogicalPrefix = 0;
            Fits.Clear();
            Gain = ReturnMapErrorBound::PowerOfTwo(1);
            Nonlinear = {};
            Parameter.Assign(parameter);
            Initialized = true;
        }
        Offset.Zero();
        FeatureFinderDerivativeMath::Difference(Offset.Z, parameter, Parameter);
        Offset.D.Set(1);
        // Offset and its derivative disks are invariant until the next
        // parameter. Thousands of visits can consult the same shift.
        OffsetBounds = Offset.Upper();
        Shifted = !OffsetBounds.Z.IsZero();
        Boundary = Period;
        for (auto &level : Levels) {
            if (level && !level->Mass.IsZero()) {
                level->ResetVisits();
                Boundary = std::min(Boundary, level->Length);
            }
        }
        // Tables and schedules can only name this pass's visits. Reuse
        // capacity across parameters after retiring all prior handles.
        Archive.Clear();
    }

    void
    Cover(uint64_t index, FeatureFinderOrbitBracket sample)
    {
        Continuous = Continuous && index == Covered + 1;
        Covered = index;
        if (!Continuous || index == Period)
            return;
        Continuous = sample.Gap != FeatureFinderOrbitBracket::Missing && sample.Upper.IsFinite();
        if (Continuous)
            Proof.Advance(sample.Upper, sample.Gap, true);
    }

    void
    Observe(uint64_t index, FeatureFinderOrbitBracket z)
    {
        Cover(index, z);
        // Only this parameter can extend its prefix. A positive resume
        // with no prefix merely loses opportunities to train new levels.
        if (Shifted || index != LogicalPrefix + 1 || index > Period / 2)
            return;
        ++LogicalPrefix;
        if (Pending.Size())
            Pending.Append({1, {}, z});
        else
            AppendBound(z);
    }

    void
    AppendBound(FeatureFinderOrbitBracket bracket)
    {
        Prefix.Append(bracket);
        const auto z = bracket.Upper;
        Before = Nonlinear;
        if (!z.IsZero() && z.IsFinite())
            Nonlinear = ReturnMapErrorBound::Add(
                Nonlinear, ReturnMapErrorBound::ScaleByPowerOfTwo(Gain, -1 - z.BinaryExponent()));
        Gain =
            ReturnMapErrorBound::Add(ReturnMapErrorBound::PowerOfTwo(0),
                                     ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(z), Gain));
    }

    bool
    Enclose(FeatureFinderMapLevel &level, bool collectValidation)
    {
        // On ||t||, ||b|| <= R, the mass of the polynomial relative to
        // the old critical orbit starts at 2R. Its recurrence encloses
        // terms of *all* degrees. The second recurrence transports a
        // separate entrance discrepancy at a fixed parameter.
        const auto radius = ReturnMapErrorBound::PowerOfTwo(level.Domain);
        auto variation = ReturnMapErrorBound::Twice(radius);
        auto sensitivity = ReturnMapErrorBound::PowerOfTwo(0);
        // The prefix brackets are immutable for the life of this level.
        // A shallow discovery can defer the validation summary until its
        // first useful jump. Replay only the scalar mass recurrence then.
        // Publish a complete summary or none, including on cancellation.
        const bool first = level.Mass.IsZero();
        FeatureFinderBlockVariation summary;
        for (size_t j = 0; j + 1 < level.Length; ++j) {
            if (StopFeatureFinderFit(j))
                return false;
            const auto bracket = Prefix.Get(j);
            const auto z = bracket.Upper;
            if (collectValidation)
                summary.Append(bracket, variation);
            if (first)
                sensitivity = ReturnMapErrorBound::Multiply(
                    ReturnMapErrorBound::Twice(ReturnMapErrorBound::Add(z, variation)), sensitivity);
            variation = ReturnMapErrorBound::Add(
                ReturnMapErrorBound::Multiply(
                    ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), variation), variation),
                radius);
            ++Stats.EnvelopeSteps;
            if (!InsideReturnMapDisk(variation) || !sensitivity.IsFinite())
                return false;
        }
        if (first) {
            level.Mass = variation;
            level.Sensitivity = sensitivity;
        }
        if (collectValidation)
            level.Variation = summary;
        return true;
    }

    void
    Discover(uint64_t index, const FeatureFinderJet &state)
    {
        if (Shifted || index < MinimumReturnMapBlock || index != LogicalPrefix || index > Period / 2)
            return;
        // A geometrically spaced history keeps the sum of training
        // lengths linear, even if almost every sample is a small return.
        auto &slot = Levels[FeatureFinderLevelIndex(index)];
        // A shallow first visit can occupy a bin without ever qualifying
        // for its own half-domain. Allow a deeper visit to claim that
        // still-unused slot. Enclose records a variation bound for every
        // self-admissible visit, even too late in the period to schedule
        // another pair. Keep that level: otherwise every small entrance
        // in the last eligible bin could trigger another full prefix scan.
        if (slot &&
            (slot->Variation || slot->Requested != 1 || slot->Mass.IsZero() || slot->Polynomial ||
             slot->Captured || slot->AttemptedDegree || slot->AttemptedEntranceDegree || Pending.Size()))
            return;
        if (!ExpandPrefix() || Before.IsZero() || !Before.IsFinite())
            return;
        const auto domain = -Before.BinaryExponent() - 3;
        const bool fits = ReturnMapErrorBound::Less(ReturnMapErrorBound::Square(state.Z.Upper()),
                                                    ReturnMapErrorBound::PowerOfTwo(domain - 1));
        if (slot && !fits)
            return;
        slot = std::make_unique<FeatureFinderMapLevel>(index, Bits, state, domain);
        if (Enclose(*slot, fits)) {
            ++Stats.Levels;
            if (Platform::EnvironmentVariable("FS_NEWTON_STUDY"))
                Log::LogLine(__FILE__, __LINE__)
                    << "Newton level " << index << ", domain=" << domain
                    << ", log2 Z=" << state.Z.Upper().Log2() << ", log2 D=" << state.D.Upper().Log2()
                    << ", log2 mass=" << slot->Mass.Log2();
        }
        // A zero mass marks a checked but unusable length. Do not run
        // another length-sized scan on the very next iteration.
    }

    bool
    CanUseVisit(const FeatureFinderMapLevel &level, uint64_t index) const
    {
        // A new pair is complete at index + length. Its earliest use
        // then ends at index + 2*length. Visits expire on the next pass,
        // so forcing a GPU boundary after this cutoff buys nothing.
        // Subtract before dividing to avoid overflow on very long periods.
        return level.Length <= (Period - index) / 2;
    }

    void
    RequestVisit(FeatureFinderMapLevel &level, uint64_t index, size_t &squared)
    {
        // Try squared the entrance once. Share the immutable label across
        // all lengths, even a length that just opened a larger visit tier.
        if (squared == FeatureFinderVisitArchive::Missing)
            squared = Archive.Append(Input);
        level.Schedule[level.Requested++] = {index + level.Length, squared};
    }

    size_t
    Mark(uint64_t index, const FeatureFinderJet &state, bool small)
    {
        if (!index)
            return FeatureFinderVisitArchive::Missing;
        const auto square = small ? ReturnMapErrorBound::Square(state.Z.Upper()) : ReturnMapErrorBound{};
        size_t current = FeatureFinderVisitArchive::Missing;
        size_t squared = FeatureFinderVisitArchive::Missing;
        const auto save = [&] {
            if (current == FeatureFinderVisitArchive::Missing)
                current = Archive.Append(state);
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
                if (visit.End == index) {
                    level.Visits[level.Count++] = {visit.Input, save()};
                    const auto upper = Archive.LabelUpper(visit.Input);
                    if (!upper.IsFinite() || ReturnMapErrorBound::Less(level.MaxLabel, upper))
                        level.MaxLabel = upper;
                }
            }
            // Test the constant part first. No choice of derivative scale
            // can rescue a label already outside the half-domain. Even a
            // near return on every step stores at most 2*MaxNodes slots
            // per length instead of a wide triple at every small sample.
            if (small && level.Requested < level.VisitLimit && CanUseVisit(level, index) &&
                ReturnMapErrorBound::Less(square, ReturnMapErrorBound::PowerOfTwo(level.Domain - 1))) {
                RequestVisit(level, index, squared);
            }
            if (level.Due < level.Requested)
                Boundary = std::min(Boundary, level.Schedule[level.Due].End);
        }
        if (small)
            Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
        return squared;
    }

    bool
    InsufficientValueGain(const FeatureFinderMapLevel &level, int64_t budget)
    {
        // Even when slopes overlap, a separated constant term bounds
        // the gain from a node. Repeat only the two value subtractions
        // of the full forecast, on its exact destination grid. Every
        // derivative term and every radius can only increase that weight.
        // Charge even excluded nodes and give close pairs the full test.
        for (size_t i = 0; i < level.Count; ++i) {
            Archive.LoadLabel(level.Visits[i].Input, Node.Z);
            ReturnMapArithmetic::Subtract(Temporary.Z.Center, Input.Z.Center, Node.Z.Center);
            const auto x = ReturnMapErrorBound::FromMpfLower(Temporary.Z.Center.Real());
            const auto y = ReturnMapErrorBound::FromMpfLower(Temporary.Z.Center.Imag());
            const auto distance = Larger(x, y);
            if (!distance.IsFinite() || distance.IsZero())
                return false;
            const auto gain = std::max<int64_t>(0, level.Domain - 1 - distance.BinaryExponent());
            if (gain > budget)
                return false;
            budget -= gain;
        }
        return true;
    }

    struct TableProposal {
        size_t Prefix{};  // Number of completed visits to examine, including excluded nodes.
        bool NeedsMore{}; // Only a shortage of analytic gain invites more observations.
    };

    TableProposal
    PlanInterpolation(const FeatureFinderMapLevel &level, int64_t scale, uint32_t goal)
    {
        if (level.Count < 2)
            return {0, true};
        // A new weight can change the set of eligible labels. Price
        // their analytic remainder *before* the O(nodes^2) wide divisions.
        // Optimistically keep all helpful factors, ignoring those >= 1.
        // Collisions or rejected ordinates may make the actual table worse.
        auto estimate = level.Mass;
        const auto one = ReturnMapErrorBound::PowerOfTwo(0);
        // On the half disk each order k contributes at most k/2^(k-1)
        // times its majorant divided by R to the parameter derivative.
        // Include sensitivity to the moving entrance, with ample slack.
        // This is a cost filter only. Evaluate and Adequate still check
        // the full, unmodified enclosure on every proposed jump.
        const auto slope =
            ReturnMapErrorBound::Add(ReturnMapErrorBound::ScaleByPowerOfTwo(level.Mass, -level.Domain),
                                     ReturnMapErrorBound::Multiply(level.Sensitivity, Input.D.Upper()));
        constexpr int64_t planningMargin = 8;
        const auto tolerance =
            ReturnMapErrorBound::ScaleByPowerOfTwo(Larger(one, slope), planningMargin - int64_t(goal));

        // Reject an unpromising table without loading any wide nodes.
        // A slope gap alone says nothing about the value remainder.
        // Use the value center instead. If a component reaches 2^(gap+1)
        // and every label is below 2^gap, each distance is at least 2^gap.
        // Thus each clipped factor can buy at most 'saving' bits. Give
        // the estimate even the nodes that the disk test might exclude.
        // Divide the available exponent gap to avoid a count product.
        if (tolerance.IsFinite() && !tolerance.IsZero()) {
            const auto budget = level.Mass.BinaryExponent() - tolerance.BinaryExponent() - 1;
            if (budget >= 0) {
                int64_t gap{};
                if (FeatureFinderDerivativeMath::Divisor(Input.Z, gap) &&
                    ReturnMapErrorBound::Less(level.MaxLabel, ReturnMapErrorBound::PowerOfTwo(gap))) {
                    const auto saving = std::max<int64_t>(0, level.Domain - 1 - gap);
                    if (saving <= budget / static_cast<int64_t>(level.Count))
                        return {0, true};
                }
                if (InsufficientValueGain(level, budget))
                    return {0, true};
            }
        }

        // Forecast amplification of ordinate noise in the constant
        // component too. In the Lagrange form node i has a factor
        // (t-x_j)/(x_i-x_j) for every other node j. Estimate that
        // quotient in binary exponents, without a single wide division.
        struct Forecast {
            size_t Output;
            ReturnMapErrorBound NodeSize, Distance, LabelError;
        };
        std::array<Forecast, FeatureFinderDerivativeTable::MaxNodes> nodes;
        // Keep the small-table path intact. Once additional pairs exist,
        // stop at the first prefix covering the unrelaxed estimate, never
        // dropping coefficients already prepared at this derivative scale.
        const auto target = ReturnMapErrorBound::ScaleByPowerOfTwo(tolerance, -planningMargin);
        const size_t prepared = level.Scale == scale ? level.Prepared : 0;
        size_t prefix = level.Count;
        size_t count = 0;
        for (size_t i = 0; i < level.Count; ++i) {
            Archive.Load(level.Visits[i].Input, Node);
            if (!ReturnMapErrorBound::Less(Node.Upper().Weight(scale),
                                           ReturnMapErrorBound::PowerOfTwo(level.Domain - 1)))
                continue;
            // Use the same transfer as the real insertion below. Ignoring
            // the uncertain input makes a nearly singular interpolant look
            // cheap even when a single ordinate already spends the budget.
            const auto labelError = ReturnMapErrorBound::Multiply(level.Sensitivity, Node.Z.Error);
            Node.SetErrors({});
            FeatureFinderDerivativeMath::Difference(Temporary, Input, Node);
            nodes[count++] = {level.Visits[i].Output, Node.Z.Upper(), Temporary.Z.Upper(), labelError};
            const auto factor =
                ReturnMapErrorBound::ScaleByPowerOfTwo(Temporary.Z.Upper(), 1 - level.Domain);
            if (ReturnMapErrorBound::Less(factor, one))
                estimate = ReturnMapErrorBound::Multiply(estimate, factor);
            if (i + 1 >= FeatureFinderDerivativeTable::InitialNodes && i + 1 >= prepared && count >= 2 &&
                ReturnMapErrorBound::Less(estimate, target)) {
                prefix = i + 1;
                break;
            }
        }
        if (count < 2 || !ReturnMapErrorBound::Less(estimate, tolerance))
            return {0, true};
        for (size_t i = 0; i < count; ++i) {
            Archive.Load(nodes[i].Output, Result);
            auto propagated = ReturnMapErrorBound::Add(Result.Z.Error, nodes[i].LabelError);
            for (size_t j = 0; j < count && !propagated.IsZero(); ++j) {
                if (i == j)
                    continue;
                const auto distance = nodes[j].Distance;
                const auto spacing = Larger(nodes[i].NodeSize, nodes[j].NodeSize);
                if (distance.IsZero() || spacing.IsZero()) {
                    propagated = {};
                    break;
                }
                // Give the denominator its larger exponent plus two
                // bits. This is deliberately optimistic for close nodes.
                propagated = ReturnMapErrorBound::ScaleByPowerOfTwo(
                    propagated, distance.BinaryExponent() - spacing.BinaryExponent() - 2);
            }
            if (!ReturnMapErrorBound::Less(propagated, tolerance))
                return {};
        }
        // A near miss inside the planning slack is still worth trying.
        // If the real jump fails, do not mistake that slack for gain.
        return {prefix, !ReturnMapErrorBound::Less(estimate, target)};
    }

    bool
    Interpolate(
        FeatureFinderMapLevel &level, int64_t scale, size_t prefix, uint32_t goal, FeatureFinderJet &out)
    {
        if (!prefix) {
            if (level.Count >= 2)
                ++Stats.DeferredTables;
            return false;
        }
        const auto accepted = [&] {
            return level.Table->Size() >= 2 &&
                   level.Table->Evaluate(Input, scale, level.Domain, level.Mass, out, Stats) &&
                   Adequate(out, goal);
        };

        // The original label transfer already converted weighted errors
        // back to absolute Z, D and Q radii. At fixed c those coefficients
        // still enclose the same divided differences. When the whole
        // requested prefix was admitted, try a fresh fold before repeating
        // its quadratic divisions. Evaluate rechecks every label and all
        // three remainder products at the new scale. Rebuild on any miss,
        // including old radii too loose for the current goal.
        if (level.Table && level.Scale != scale && level.Prepared == prefix &&
            level.Table->Size() == prefix && accepted())
            return true;
        if (!level.Table || level.Scale != scale) {
            level.Table = std::make_unique<FeatureFinderDerivativeTable>(Bits);
            level.Scale = scale;
            level.Prepared = 0;
        }
        // A node is an exact dyadic *label*. Move all input uncertainty
        // to its ordinate once, rather than perturbing every denominator.
        while (level.Prepared < prefix) {
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
            const auto pair = level.Visits[level.Prepared++];
            Archive.Load(pair.Input, Node);
            if (!ReturnMapErrorBound::Less(Node.Upper().Weight(scale),
                                           ReturnMapErrorBound::PowerOfTwo(level.Domain - 1)))
                continue;
            Archive.Load(pair.Output, Result);
            // The sensitivity was enclosed over the whole weighted disk.
            // Apply it to each prefix of the label error before unweighting.
            // In particular a 24-bit device curvature does not limit Z.
            const auto error = Node.Errors().PrefixWeights(scale);
            auto radii = Result.Errors();
            radii.ChargePrefixes({ReturnMapErrorBound::Multiply(level.Sensitivity, error.Z),
                                  ReturnMapErrorBound::Multiply(level.Sensitivity, error.D),
                                  ReturnMapErrorBound::Multiply(level.Sensitivity, error.Q)},
                                 scale);
            Result.SetErrors(radii);
            Node.SetErrors({});
            level.Table->Append(Node, Result, Stats);
        }
        return accepted();
    }

    bool
    ShiftPrefix(const FeatureFinderMapLevel &level,
                int64_t scale,
                ReturnMapErrorBound ratio,
                FeatureFinderJet &out)
    {
        // A current zero entrance is the important cross-parameter case.
        // Predict (z+d*b+q*b^2/2, d+q*b, q) and charge every discarded term
        // from the same analytic domain, starting with the cubic.
        Constant.Zero();
        Node.Z.Set(1);
        mpf_div_2exp(Node.Z.Center.Real(), Node.Z.Center.Real(), 1);
        Math.Multiply(Constant.Z, level.Base.Q, Node.Z);
        Math.Multiply(Temporary, Constant, Offset);
        Constant.Z.Assign(level.Base.D);
        FeatureFinderDerivativeMath::Add(Result, Temporary, Constant);
        Math.Multiply(Temporary, Result, Offset);
        Constant.Z.Assign(level.Base.Z);
        FeatureFinderDerivativeMath::Add(out, Temporary, Constant);
        out.Charge(
            ReturnMapErrorBound::Multiply(
                level.Mass, ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Square(ratio), ratio)),
            scale);
        return out.Errors().Finite();
    }

    // Materialize a model only if neither the active fit nor a compatible
    // prefix can supply the requested coefficients. The caller has already
    // checked the domain and the tail for the *current* entrance.
    bool
    Prepare(FeatureFinderMapLevel &level,
            size_t requested,
            uint32_t width,
            bool entranceOnly,
            uint32_t goal,
            uint64_t remaining)
    {
        auto &attempted = entranceOnly ? level.AttemptedEntranceDegree : level.AttemptedDegree;
        if (level.Captured && level.Captured->EntranceOnly() == entranceOnly &&
            level.Captured->TrainingBits() >= width && level.Captured->Degree() >= requested) {
            level.Polynomial = std::move(level.Captured);
            level.Deferred = 0;
            ++Stats.SharedFits;
            return true;
        }
        if (requested <= attempted)
            return false;

        // A new high-degree fit can cost more than the entire remaining
        // traversal, especially at a late tail or a shifted long return.
        // Wait for a sufficient suffix or evidence of repeated demand.
        // At most ceil(RowPrice(MaxDegree)/OrdinaryPrice) requests suffice,
        // so the small credit below is bounded even on 64-bit orbits.
        // Reduced-width single-variable fits have a different cost model.
        const auto price = RowPrice(requested);
        // When a parallel fit can share its prefix with other levels, allow
        // the cost of one more traversal. Reusing the longest viable return
        // avoids redoing the gaps between two shorter prefixes on every pass.
        const bool shared = Fits.Policy != FeatureFinderFitWorkspace::Execution::Serial &&
                            std::any_of(Levels.begin(), Levels.end(), [&](const auto &entry) {
                                return entry && entry->Length < level.Length && !entry->Mass.IsZero() &&
                                       !entry->Polynomial && !entry->Captured;
                            });
        // A narrow mixed triangle with enough independent rows can fit on
        // the device in parallel. Allow one eighth of the serial price
        // only when at least four whole applications could still pay for
        // the fixed launch and the unaccelerated scalar replay.
        const bool parallel = !entranceOnly && width <= FeatureFinderFitWorkspace::ShortBits &&
                              remaining / level.Length >= 4 &&
                              Fits.UseDevice(level.Length, requested, width, false);
        // A translated critical prefix can be used immediately at Z0.
        // If even the square of the parameter displacement is larger
        // than one target unit, budget a second passage for this device
        // fit. It can repay both its own prefix and its shorter snapshots
        // on the next correction. This forecast can only schedule work.
        const bool translated =
            shared && Shifted && remaining == Period && !entranceOnly &&
            !ReturnMapErrorBound::Less(ReturnMapErrorBound::Square(OffsetBounds.Z),
                                       ReturnMapErrorBound::PowerOfTwo(-int64_t(goal))) &&
            Fits.UseDevice(level.Length, requested, width, false);
        const auto credit = parallel     ? 8 * OrdinaryPrice
                            : translated ? 4 * OrdinaryPrice
                            : shared     ? 2 * OrdinaryPrice
                                         : OrdinaryPrice;
        if (!entranceOnly && !FitsWork(level.Length - 1, price, remaining, credit) &&
            !FitsWork(level.Length - 1, price, level.Length, OrdinaryPrice * (1 + level.Deferred))) {
            ++level.Deferred;
            ++Stats.DeferredFits;
            if (level.Deferred == 1 && Platform::EnvironmentVariable("FS_NEWTON_STUDY"))
                Log::LogLine(__FILE__, __LINE__)
                    << "Newton deferred length " << level.Length << ", order " << requested
                    << ", remaining " << remaining << ", credit " << credit;
            return false;
        }

        // Levels are in increasing binary intervals. Capture only actual
        // return lengths in this family, never a per-iteration jet array.
        std::vector<FeatureFinderDerivativePolynomial::Prefix> prefixes;
        Fits.Domain = level.Domain;
        for (const auto &entry : Levels) {
            if (!entry || entry->Mass.IsZero() || !entry->Mass.IsFinite())
                continue;
            if (entry->Length >= level.Length)
                break;
            if (entry->Polynomial || entry->Captured)
                continue;
            prefixes.push_back({entry->Length, nullptr});
            Fits.Domain = std::max(Fits.Domain, entry->Domain);
        }
        bool reserveNext = false;
        if (!entranceOnly && !prefixes.empty() && requested < FitDegreeLimit(Bits)) {
            // One extra diagonal is worthwhile only if it costs no more
            // than a separate higher-order fit at the longest shorter
            // prefix, and there is enough work left to recover the cost.
            const auto higher = RowPrice(requested + 1);
            const auto extra = higher - price;
            reserveNext = FitsWork(level.Length - 1, extra, prefixes.back().Length - 1, higher) &&
                          FitsWork(level.Length - 1, extra, remaining - level.Length, OrdinaryPrice);
        }
        if (attempted || (level.Polynomial && level.Polynomial->Degree() < requested) ||
            (level.Captured && level.Captured->Degree() < requested))
            ++Stats.DegreeUpgrades;
        attempted = requested;
        const bool study = Platform::EnvironmentVariable("FS_NEWTON_STUDY").has_value();
        const auto start = std::chrono::steady_clock::now();
        // An already popular block can amortize the entire triangle. Build
        // the remaining diagonals once instead of rescanning the same tape
        // each time a correction requests a few more bits.
        const auto cap = FitDegreeLimit(Bits);
        // Count one future traversal only if this goal still leaves a
        // whole limb of refinement outstanding. Never promote a one-pass
        // high-accuracy fit just because the remaining suffix is long.
        const bool repeated =
            !entranceOnly && requested < cap &&
            goal < Bits - std::min<uint32_t>(Bits, 2 * GMP_NUMB_BITS) &&
            FitsWork(
                level.Length - 1, RowPrice(cap), remaining, parallel ? 2 * credit : 2 * OrdinaryPrice);
        // For an entrance model the k-th diagonal needs at most 1+k/2
        // complex products per row. Buy one guard diagonal if there is
        // enough flight left to use the block repeatedly.
        const bool spare =
            entranceOnly && requested < cap &&
            FitsWork(level.Length, static_cast<uint32_t>(1 + (requested + 1) / 2), remaining, 1);
        const size_t trainDegree = repeated ? cap : requested + size_t(spare);
        // A new length may have a lower precision bid. Retain the
        // previous grid only when training the wider suffix costs no
        // more digit pairs than starting over at the proposed width.
        // Changing the grid never permits dropping an error charge.
        const auto firstStop = prefixes.empty() ? level.Length : prefixes.front().Length;
        if (Fits.HistoryBits > width &&
            Fits.CanExtend(firstStop, trainDegree + (!repeated && reserveNext), entranceOnly)) {
            const auto rowPrice = [](uint32_t bits) {
                // The largest supported fit has fewer than 2^16 limbs.
                static_assert(HpShark::FeatureFinderFitDigit::WideBits / GMP_NUMB_BITS < 65'536);
                const uint32_t limbs = bits / GMP_NUMB_BITS;
                return limbs * limbs;
            };
            if (FitsWork(level.Length - Fits.FittedLength,
                         rowPrice(Fits.HistoryBits),
                         level.Length - 1,
                         rowPrice(width)))
                width = Fits.HistoryBits;
        }
        auto model = std::make_unique<FeatureFinderDerivativePolynomial>(
            Bits,
            width,
            entranceOnly ? FeatureFinderDerivativePolynomial::Variables::Entrance
                         : FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter);
        const bool trained = model->TrainPieces(Parameter,
                                                level.Length,
                                                trainDegree,
                                                !repeated && reserveNext,
                                                prefixes,
                                                Workers,
                                                Fits,
                                                Stats);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        Stats.FitNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        if (study) {
            Log::LogLine(__FILE__, __LINE__)
                << "Newton fit length " << level.Length << (entranceOnly ? ", entrance" : ", bivariate")
                << ", degree " << model->Degree() << " (requested " << requested
                << "), training precision " << width << " bits, fit us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                << ", success=" << trained << ", remaining=" << remaining
                << ", CUDA rows=" << Stats.DeviceFitRows << ", serial base=" << Stats.ScalarRows
                << ", shared base=" << Stats.SharedScalarRows
                << ", reused coefficient rows=" << Stats.SharedCoefficientRows
                << ", CPU join products=" << Stats.JoinProducts
                << ", CUDA joins=" << Stats.DeviceFitJoins << ", grid rounds=" << Stats.DeviceFitRounds
                << ", anchors=" << Stats.FitAnchors << ", base us=" << Stats.ScalarNanoseconds / 1000
                << ", CPU join us=" << Stats.JoinNanoseconds / 1000 << ", domain=" << level.Domain
                << ", log2 mass=" << level.Mass.Log2();
        }
        if (!trained)
            return false;
        for (auto &prefix : prefixes)
            Levels[FeatureFinderLevelIndex(prefix.Length)]->Captured = std::move(prefix.Fit);
        Stats.PromotedFits += model->Degree() > requested;
        level.Polynomial = std::move(model);
        level.Captured.reset();
        level.Deferred = 0;
        return true;
    }

    enum class FitPolicy { ReuseOnly, AllowTraining };

    bool
    Polynomial(FeatureFinderMapLevel &level,
               int64_t scale,
               ReturnMapErrorBound ratio,
               FeatureFinderMapGoal demand,
               uint64_t remaining,
               FitPolicy policy,
               FeatureFinderJet &out)
    {
        const auto goal = demand.Value;
        // A large incoming slope can dominate the original critical
        // derivative by thousands of bits. Discount a limb of that gain
        // for planning. Adequate() still tests the actual endpoint.
        const auto incoming = ReturnMapErrorBound::Multiply(level.Sensitivity, Input.D.Upper());
        const auto forecast = ReturnMapErrorBound::ScaleByPowerOfTwo(incoming, -int64_t(GMP_NUMB_BITS));
        const auto slope =
            Larger(ReturnMapErrorBound::PowerOfTwo(0), Larger(level.Base.D.Upper(), forecast));
        const auto tolerance = ReturnMapErrorBound::ScaleByPowerOfTwo(slope, -int64_t(goal));
        const auto leading = ReturnMapErrorBound::Multiply(level.Mass, ratio);
        auto tail = leading;
        size_t degree = 0;
        do {
            ++degree;
            tail = ReturnMapErrorBound::Multiply(tail, ratio);
        } while (degree < FitDegreeLimit(Bits) && !ReturnMapErrorBound::Less(tail, tolerance));
        if (!ReturnMapErrorBound::Less(tail, tolerance))
            return false;

        // At unchanged c, all pure parameter powers are already in the
        // old endpoint jet. Every omitted mixed monomial contributes
        // at least one factor of each normalized input. Its value is
        // identically zero because b=(0,1,0). Compare the contribution
        // to D against both the minimum two-limb reserve and the
        // upcoming correction's relative slope demand. The curvature
        // disk separately controls eligibility for Halley.
        const auto parameterRatio =
            ReturnMapErrorBound::ScaleByPowerOfTwo(OffsetBounds.Weight(scale), -level.Domain);
        const auto mixed = ReturnMapErrorBound::Multiply(leading, parameterRatio);
        const auto slopeBits = std::max<int64_t>(2 * GMP_NUMB_BITS, demand.Slope);
        const auto derivativeBudget = ReturnMapErrorBound::ScaleByPowerOfTwo(slope, scale - slopeBits);
        // When CPU policy allows a full-width fit, favor a reusable parameter
        // model if the mixed terms are significant at the target scale.
        // Otherwise a second correction would retrain every such level.
        // Above the CPU fitting limit only a reduced fit is economical.
        constexpr int64_t maxFit = HpShark::DirectConvolution::Policy::AutoMinimumBits;
        const bool entranceOnly = !Shifted && ReturnMapErrorBound::Less(mixed, derivativeBudget) &&
                                  (Bits > maxFit || ReturnMapErrorBound::Less(mixed, tolerance));
        if (!level.Polynomial || degree > level.Polynomial->Degree() ||
            (!entranceOnly && level.Polynomial->EntranceOnly())) {
            // The early probe must never charge the same demand twice.
            // Price upgrades only after checking all compatible warm maps.
            if (policy == FitPolicy::ReuseOnly)
                return false;
            // Changing the fit cannot sharpen its constant term. A cheap
            // first pass may have left the old base too uncertain for the
            // next goal. On a half disk, k/2^(k-1) <= 1 bounds the pure
            // parameter slope by mass / radius. Add the entrance response
            // and give the prediction a factor of two of slack. Declining a
            // new fit here still permits a fresh prefix at this parameter.
            if (Shifted) {
                const auto parameterSlope =
                    ReturnMapErrorBound::ScaleByPowerOfTwo(level.Mass, -level.Domain);
                const auto optimistic = Larger(ReturnMapErrorBound::PowerOfTwo(0),
                                               ReturnMapErrorBound::Add(parameterSlope, incoming));
                const auto allowance =
                    ReturnMapErrorBound::ScaleByPowerOfTwo(optimistic, 1 - int64_t(goal));
                if (!ReturnMapErrorBound::Less(level.Base.Z.Error, allowance))
                    return false;
            }
            // A reduced-width scalar reference supplies the coefficients.
            // Cover the leading response, a domain-sized perturbation of
            // that reference and two guard limbs. Only a pure entrance
            // model on a GPU gets the wider column budget.
            const auto useful =
                leading.IsZero() ? 0 : leading.BinaryExponent() - tolerance.BinaryExponent();
            const auto needed = useful - std::min<int64_t>(0, level.Domain) +
                                2 * int64_t(GMP_NUMB_BITS) + int64_t(std::bit_width(level.Length));
            // A small entrance can make the coefficients cheap while
            // reconstructing the scalar prefix still needs the full
            // domain reserve. Compare the complete request to the grid.
            const bool wide =
                needed > maxFit && entranceOnly &&
                Fits.Policy == FeatureFinderFitWorkspace::Execution::Automatic &&
                degree <= HpShark::FeatureFinderFitDigit::WideDegree &&
                Fits.UseDevice(level.Length, degree, HpShark::FeatureFinderFitDigit::WideBits, true) &&
                remaining / level.Length >= degree + 1;
            const int64_t gridLimit = wide ? HpShark::FeatureFinderFitDigit::WideBits : maxFit;
            if (useful > gridLimit)
                return false;
            const auto budget = std::min<uint32_t>(Bits, static_cast<uint32_t>(gridLimit));
            const auto width =
                entranceOnly ? std::min(budget,
                                        RoundToMpirLimbBits(static_cast<uint32_t>(
                                            std::clamp<int64_t>(needed, GMP_NUMB_BITS, gridLimit))))
                             : budget;
            // Full bivariate fits may be needed for later translates.
            // Their quadratic terms include the true second derivative.
            const size_t requested = entranceOnly ? degree : std::max<size_t>(degree, 2);
            if (!Prepare(level, requested, width, entranceOnly, goal, remaining))
                return false;
            level.ActiveDegree = level.Polynomial->Degree();
        }
        // Use every paid-for diagonal. Throwing away an accurate term can
        // force another whole correction at the next parameter.
        level.ActiveDegree = std::max(level.ActiveDegree, degree);
        while (degree < level.ActiveDegree) {
            ++degree;
            tail = ReturnMapErrorBound::Multiply(tail, ratio);
        }
        level.Polynomial->Evaluate(level.Base, Input, Offset, degree, out, Stats);
        out.Charge(tail, scale);
        if (level.Polynomial->EntranceOnly()) {
            auto radii = out.Errors();
            radii.ChargeDerivatives(mixed, scale);
            out.SetErrors(radii);
        }
        return out.Errors().Finite();
    }

    // A skipped block needs no interior derivative evaluations. Remember
    // the actual squared entrance and accepted endpoint separately for
    // each visit. A single ordinary row after a gap uses the same journal.
    void
    Extend(uint64_t index,
           FeatureFinderMapLevel &level,
           ReturnMapErrorBound ratio,
           const FeatureFinderJet &out)
    {
        const auto length = level.Length;
        const auto endpoint = FeatureFinderOrbitBracket::Endpoint(out.Z);
        Continuous = Continuous && index == Covered && (level.Variation || Enclose(level, true)) &&
                     level.Variation->Apply(Proof, ratio);
        Covered = index + length - 1;
        Cover(index + length, endpoint);
        if (Shifted || index != LogicalPrefix || index >= Period / 2)
            return;
        LogicalPrefix += length;
        // No new length can be discovered after the halfway point.
        if (LogicalPrefix > Period / 2)
            return;
        Pending.Append({length, Input.Z.Upper(), endpoint});
        Stats.DeferredInteriors += length - 1;
    }

    bool
    ExpandPrefix()
    {
        // Expand in order only when an unoccupied geometric level needs
        // the enclosing disk. Each source lies strictly before its use,
        // even when an earlier jump supplied the source itself.
        for (size_t j = 0; j < Pending.Size(); ++j) {
            const auto block = Pending.Get(j);
            auto variation = block.Entrance;
            for (uint64_t i = 1; i < block.Length; ++i) {
                if (StopFeatureFinderFit(i))
                    return false;
                const auto bracket = Prefix.Get(i - 1);
                const auto z = bracket.Upper;
                AppendBound(bracket.Translate(variation));
                variation = ReturnMapErrorBound::Multiply(
                    ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), variation), variation);
                ++Stats.EnvelopeSteps;
                ++Stats.ExpandedInteriors;
            }
            AppendBound(block.Endpoint);
        }
        Pending.Clear();
        return Prefix.Size() == LogicalPrefix;
    }

    FeatureFinderMapJump
    Try(uint64_t index,
        const FeatureFinderJet &state,
        FeatureFinderMapGoal demand,
        FeatureFinderJet &out)
    {
        const auto goal = demand.Value;
        const auto magnitude = state.Z.Upper();
        const bool small =
            !index || (index >= MinimumReturnMapBlock && !magnitude.IsZero() &&
                       ReturnMapErrorBound::Less(
                           magnitude, ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth)));
        if (!small || (!index && !Shifted) || Period - index < MinimumReturnMapBlock) {
            if (index == Boundary)
                Mark(index, state, small);
            return {};
        }
        Math.Multiply(Input, state, state);
        const auto t = Input.Upper();
        const auto shift = OffsetBounds.Z;
        if (!t.Finite() || !shift.IsFinite()) {
            Mark(index, state, small);
            return {};
        }
        // The weighted jet norm is a sum of nonnegative terms. If either
        // constant already misses the open half-domain, changing the
        // derivative weight cannot help. Check this before forming D and
        // Q contributions at every length. Discovery, pending endpoints
        // and sample recording still see the visit, even on a miss.
        const auto constant = Larger(t.Z, shift);
        const auto outside = [constant](const FeatureFinderMapLevel &level) {
            return !constant.IsZero() && constant.BinaryExponent() >= level.Domain - 1;
        };
        // Before discovering a longer prefix or pricing a new fit, try
        // a map that has already paid for its coefficients. This matters
        // most on translated passes where a whole-period-sized fit might
        // save only a handful of cheap evaluations of an existing map.
        // After half a period no new prefix is eligible. A usable
        // polynomial is then cheaper than building another divided-
        // difference table even on the original unshifted trajectory.
        if (Shifted || Pending.Size() || index > Period / 2) {
            for (size_t n = Levels.size(); n > 0; --n) {
                auto &entry = Levels[n - 1];
                if (!entry || !entry->Polynomial || entry->Length > Period - index || outside(*entry))
                    continue;
                const auto scale = WeightScale(t, shift, entry->Domain);
                const auto ratio = ReturnMapErrorBound::ScaleByPowerOfTwo(
                    Larger(t.Weight(scale), OffsetBounds.Weight(scale)), -entry->Domain);
                if (!ReturnMapErrorBound::Less(ratio, ReturnMapErrorBound::PowerOfTwo(-1)))
                    continue;
                if (Polynomial(
                        *entry, scale, ratio, demand, Period - index, FitPolicy::ReuseOnly, out) &&
                    Adequate(out, goal)) {
                    Mark(index, state, true);
                    Extend(index, *entry, ratio, out);
                    Boundary = index + entry->Length;
                    return {entry->Length, FeatureFinderJumpKind::Polynomial, Shifted};
                }
                if (AbortMonitor::GetStopCalculatingGlobal())
                    return {};
            }
        }
        Discover(index, state);
        auto squared = Mark(index, state, true);
        for (size_t n = Levels.size(); n > 0; --n) {
            auto &entry = Levels[n - 1];
            if (!entry || !entry->Mass.IsFinite() || entry->Mass.IsZero() ||
                entry->Length > Period - index || outside(*entry))
                continue;
            auto &level = *entry;
            const auto scale = WeightScale(t, shift, level.Domain);
            const auto radius = Larger(t.Weight(scale), OffsetBounds.Weight(scale));
            const auto ratio = ReturnMapErrorBound::ScaleByPowerOfTwo(radius, -level.Domain);
            if (!ReturnMapErrorBound::Less(ratio, ReturnMapErrorBound::PowerOfTwo(-1)))
                continue;

            auto kind = FeatureFinderJumpKind::None;
            if (!index && ShiftPrefix(level, scale, ratio, out) && Adequate(out, goal))
                kind = FeatureFinderJumpKind::Polynomial;
            TableProposal proposal;
            if (kind == FeatureFinderJumpKind::None) {
                proposal = PlanInterpolation(level, scale, goal);
                if (Interpolate(level, scale, proposal.Prefix, goal, out))
                    kind = FeatureFinderJumpKind::Interpolation;
            }
            if (AbortMonitor::GetStopCalculatingGlobal())
                break;
            if (kind == FeatureFinderJumpKind::None &&
                Polynomial(level, scale, ratio, demand, Period - index, FitPolicy::AllowTraining, out) &&
                Adequate(out, goal))
                kind = FeatureFinderJumpKind::Polynomial;
            Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
            if (kind != FeatureFinderJumpKind::None) {
                Extend(index, level, ratio, out);
                Boundary = index + level.Length;
                return {level.Length, kind, Shifted};
            }
            ++Stats.RejectedJumps;
            if (AbortMonitor::GetStopCalculatingGlobal())
                break;
            // A scheduled endpoint can split an ordinary GPU batch. Keep
            // the original schedule until all requests have retired (also
            // those crossed by other jumps), a useful entrance still lacks
            // gain, and no polynomial paid for the jump. A noisy ordinate
            // alone never justifies widening the table. The half-domain
            // test above covers this new request.
            if (index && proposal.NeedsMore && CanUseVisit(level, index) &&
                level.Due == level.VisitLimit &&
                level.VisitLimit < FeatureFinderDerivativeTable::MaxNodes) {
                level.VisitLimit =
                    std::min(2 * level.VisitLimit, FeatureFinderDerivativeTable::MaxNodes);
                RequestVisit(level, index, squared);
                Boundary = std::min(Boundary, index + level.Length);
                Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
                if (Platform::EnvironmentVariable("FS_NEWTON_STUDY"))
                    Log::LogLine(__FILE__, __LINE__)
                        << "Newton interpolation length=" << level.Length
                        << ", completed=" << level.Count << ", visit limit=" << level.VisitLimit;
            }
        }
        return {};
    }

    size_t
    Bytes() const
    {
        size_t bytes = Prefix.Bytes() + Pending.Bytes() + Fits.Bytes() + Archive.Bytes();
        for (const auto &entry : Levels) {
            if (!entry)
                continue;
            bytes += sizeof(FeatureFinderMapLevel) + 3 * DiskBytes(Bits);
            if (entry->Polynomial)
                bytes += entry->Polynomial->Bytes();
            if (entry->Captured)
                bytes += entry->Captured->Bytes();
            if (entry->Table)
                bytes += entry->Table->Bytes();
        }
        return bytes;
    }

    uint32_t Bits;
    uint64_t Period;
    Platform::TaskWorkers &Workers;
    FeatureFinderHierarchicalStats &Stats;
    FeatureFinderDerivativeMath Math;
    FeatureFinderComplexDisk Parameter;
    FeatureFinderJet Offset, Input, Node, Result, Temporary, Constant;
    FeatureFinderDerivativeBounds OffsetBounds;
    std::array<std::unique_ptr<FeatureFinderMapLevel>, FeatureFinderLevelCount> Levels;
    struct DeferredBlock {
        uint64_t Length;
        ReturnMapErrorBound Entrance;
        FeatureFinderOrbitBracket Endpoint;
    };
    uint64_t LogicalPrefix{};
    ReturnMapScratchRows<DeferredBlock> Pending;
    FeatureFinderFitWorkspace Fits;
    ReturnMapScratchRows<FeatureFinderOrbitBracket> Prefix;
    FeatureFinderVariation Proof;
    uint64_t Covered{};
    bool Continuous{};
    FeatureFinderVisitArchive Archive;
    ReturnMapErrorBound Gain, Nonlinear, Before;
    uint64_t Boundary{};
    bool Initialized{}, Shifted{};
};

FeatureFinderHierarchicalMaps::FeatureFinderHierarchicalMaps(uint32_t bits,
                                                             uint64_t period,
                                                             Platform::TaskWorkers &workers,
                                                             bool gpuAvailable,
                                                             FeatureFinderHierarchicalStats &stats)
    : m_State(std::make_unique<State>(bits, period, workers, gpuAvailable, stats))
{
}
FeatureFinderHierarchicalMaps::~FeatureFinderHierarchicalMaps() = default;
void
FeatureFinderHierarchicalMaps::Begin(const FeatureFinderComplexDisk &parameter, bool rebuild)
{
    m_State->Begin(parameter, rebuild);
}
void
FeatureFinderHierarchicalMaps::Observe(uint64_t index,
                                       ReturnMapErrorBound upper,
                                       ReturnMapErrorBound lower)
{
    const bool gap = lower.IsFinite() && !lower.IsZero();
    m_State->Observe(index, {upper, gap ? lower.BinaryExponent() : FeatureFinderOrbitBracket::Missing});
}

bool
FeatureFinderHierarchicalMaps::CoversCorrection(uint32_t bits,
                                                ReturnMapErrorBound displacement,
                                                ReturnMapErrorBound linearResidual,
                                                int64_t slopeFloor) const
{
    const auto &s = *m_State;
    if (!s.Continuous || s.Covered != s.Period)
        return false;
    const auto &proof = s.Proof;
    if (!proof.Gain.IsFinite() || !proof.Sum.IsFinite() || !displacement.IsFinite() ||
        !linearResidual.IsFinite())
        return false;
    const auto unit = ReturnMapErrorBound::PowerOfTwo(-int64_t(bits));
    // The same test pays for the derivative expansion and proves
    // |Z_j(new)| > unit * |D_j(new)| for every 0 < j < p, including
    // every proper divisor hidden inside a polynomial or table jump.
    const auto radius = ReturnMapErrorBound::Add(displacement, unit);
    const auto charge = ReturnMapErrorBound::Multiply(proof.Sum, radius);
    if (Platform::EnvironmentVariable("FS_NEWTON_STUDY"))
        Log::LogLine(__FILE__, __LINE__)
            << "Newton final variation log2 G=" << proof.Gain.Log2() << " S=" << proof.Sum.Log2()
            << " h=" << displacement.Log2() << " bill=" << charge.Log2()
            << " linear=" << linearResidual.Log2() << " lower=" << slopeFloor;
    if (!ReturnMapErrorBound::Less(charge, ReturnMapErrorBound::PowerOfTwo(-3)))
        return false;
    // Cover the entire closed ball of radius u = 2^-bits around the
    // stored coordinate, even for a zero step. With R = h + u, the
    // slope differs from the old one by at most V = 4 G S R on this
    // ball. V R pays for the center remainder 2 G S h^2 and V u.
    // This makes the frozen-inverse Newton map a contraction into the
    // ball. The gap test above rules out every smaller period there.
    // A missed bound requests a full scan, never an unverified result.
    const auto variation =
        ReturnMapErrorBound::ScaleByPowerOfTwo(ReturnMapErrorBound::Multiply(proof.Gain, charge), 2);
    const auto total =
        ReturnMapErrorBound::Add(linearResidual, ReturnMapErrorBound::Multiply(variation, radius));
    const auto limit = ReturnMapErrorBound::PowerOfTwo(slopeFloor - int64_t(bits));
    return ReturnMapErrorBound::Less(total, limit);
}
uint32_t
FeatureFinderHierarchicalMaps::AnchorSpacing() const
{
    // Take the endpoint of a normal observation batch at no extra
    // recurrence cost. Only the widest fits justify more frequent
    // transfers from the live session. Shifted passes cannot contribute
    // anchors at the original parameter.
    const auto &s = *m_State;
    if (s.Shifted || s.LogicalPrefix >= s.Period / 2 ||
        s.Fits.Policy == FeatureFinderFitWorkspace::Execution::Serial)
        return 0;
    constexpr uint32_t wide = 8192;
    constexpr uint32_t batch =
        HpShark::HpSharkFeatureFinderResults<HpShark::SharkParamsFeatureFinder1>::ChunkIterations;
    return s.Bits >= wide ? batch / 4 : batch;
}

void
FeatureFinderHierarchicalMaps::RecordAnchor(uint64_t index, const FeatureFinderComplexDisk &sample)
{
    if (index && index == m_State->LogicalPrefix && AnchorSpacing())
        m_State->Fits.Record(index, sample);
}
bool
FeatureFinderHierarchicalMaps::Shifted() const
{
    return m_State->Shifted;
}
uint64_t
FeatureFinderHierarchicalMaps::Boundary() const
{
    return m_State->Boundary;
}
FeatureFinderMapJump
FeatureFinderHierarchicalMaps::Try(uint64_t index,
                                   const FeatureFinderJet &state,
                                   FeatureFinderMapGoal goal,
                                   FeatureFinderJet &out)
{
    RecordAnchor(index, state.Z);
    return m_State->Try(index, state, goal, out);
}
size_t
FeatureFinderHierarchicalMaps::Bytes() const
{
    return m_State->Bytes();
}

} // namespace FractalShark
