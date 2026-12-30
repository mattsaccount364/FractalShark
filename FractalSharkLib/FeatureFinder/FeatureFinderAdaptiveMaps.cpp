#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderAdaptiveMaps.h"
#include "ScopedMpir.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <immintrin.h>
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

class FeatureFinderDerivativePolynomial::State {
public:
    State(uint32_t bits, uint32_t trainingBits, Variables variables)
        : Bits(bits), TrainingBits(trainingBits), EntranceOnly(variables == Variables::Entrance),
          Math(bits), Parameter(TrainingBits), Z(TrainingBits), Next(TrainingBits), Factor(TrainingBits),
          One(TrainingBits), Accumulator(bits), Row(bits), ProductJet(bits)
    {
        if (!TrainingBits || TrainingBits > Bits)
            throw FractalSharkSeriousException("Invalid Newton coefficient precision");
        One.Set(1);
    }

    // k is total degree, i is the power of the squared entrance.
    FeatureFinderComplexDisk &
    Coefficient(size_t k, size_t i)
    {
        return *Terms[k * (k + 1) / 2 + i];
    }

    // A degree-k response is attenuated by the kth power of the
    // normalized input. Budget one sixth of the useful width per power
    // since the first omitted term at maximum degree has power six.
    // Entrance-only planning already discounts the leading power.
    // Keep the same schedule for every length and requested degree, so
    // a spare diagonal cannot alter an existing coefficient. This is a
    // cost proposal only. JetMath charges clipping and rounding, and
    // the actual disks still have to pass the endpoint and step checks.
    uint32_t
    CoefficientBits(size_t k) const
    {
        constexpr uint32_t guard = 2 * GMP_NUMB_BITS;
        const auto useful = TrainingBits - std::min(TrainingBits, guard);
        // On short MPIR operands the extra clipping and error bookkeeping
        // can dominate. Require at least a guard's worth of savings per
        // power before switching away from the common grid.
        if (useful / (MaxDegree + 1) < guard)
            return TrainingBits;
        const auto powers = k - (EntranceOnly ? 1 : 0);
        const auto saved = static_cast<uint32_t>(powers * useful / (MaxDegree + 1));
        return std::min(TrainingBits, RoundToMpirLimbBits(TrainingBits - saved));
    }

    using Triangle =
        std::array<std::unique_ptr<FeatureFinderComplexDisk>, (MaxDegree + 1) * (MaxDegree + 2) / 2>;

    struct Job {
        size_t K, I;
        uint64_t Weight;
    };

    // Each lane owns the complete sum for each of its monomials. Assigning
    // individual products instead would change the order of rounded sums.
    // All MPIR storage, including the scratch that swaps into a triangle,
    // is allocated and destroyed on the caller's thread.
    struct alignas(64) Lane {
        explicit Lane(uint32_t bits) : Math(bits), Term(bits), Sum(bits) {}
        std::atomic<uint64_t> Done{};
        size_t Failure{};
        uint64_t Products{};
        uint64_t Weight{};
        std::vector<Job> Jobs;
        FeatureFinderDerivativeMath Math;
        FeatureFinderComplexDisk Term, Sum;
    };

    // There are (i+1)*(k-i+1)-2 nonconstant ordered decompositions of
    // t^i b^(k-i). Pair symmetric products. An odd count leaves one square.
    // Weight the real products by limb pairs, just for load balancing.
    static uint64_t
    ProductWeight(uint32_t bits, size_t products)
    {
        const uint64_t limbs = RoundToMpirLimbBits(bits) / GMP_NUMB_BITS;
        return products * limbs * limbs;
    }

    static uint32_t
    ThreadCount(uint64_t length, size_t degree, bool entranceOnly)
    {
        // Short prefixes and small triangles cannot amortize a worker
        // handoff per iteration. Cap the team at the size of the existing
        // seven-product Newton group plus its caller. Reserve a minimum
        // of two jobs per lane on the dense triangle. A univariate fit
        // has at most five, generally much wider, coefficients.
        constexpr uint64_t minimumRows = 512;
        constexpr uint32_t maxThreads = 8;
        if (length <= minimumRows || degree <= 2)
            return 1;
        const auto useful = entranceOnly ? degree + 1 : (degree * (degree + 3) / 2 + 1) / 2;
        return std::max(
            1u,
            std::min({Platform::LogicalProcessorCount(), maxThreads, static_cast<uint32_t>(useful)}));
    }

    void
    Advance(Lane &lane, Triangle &destination, size_t degree)
    {
        lane.Failure = MaxDegree + 1;
        lane.Products = 0;
        for (const auto &[k, i, weight] : lane.Jobs) {
            if (k > degree)
                continue;
            auto &out = *destination[k * (k + 1) / 2 + i];
            auto &sum = lane.Sum;
            auto &term = lane.Term;
            sum.Center.SetWorkingBits(out.Center.Bits());
            term.Center.SetWorkingBits(out.Center.Bits());
            lane.Math.Multiply(sum, Factor, Coefficient(k, i));
            ++lane.Products;
            for (size_t a = 1; 2 * a <= k; ++a) {
                const auto b = k - a;
                const auto lo = i > b ? i - b : 0;
                const auto hi = std::min(a, a == b ? i / 2 : i);
                for (size_t h = lo; h <= hi; ++h) {
                    lane.Math.Multiply(term, Coefficient(a, h), Coefficient(b, i - h));
                    ++lane.Products;
                    FeatureFinderDerivativeMath::Add(out, sum, term);
                    if (a != b || 2 * h != i)
                        FeatureFinderDerivativeMath::Add(sum, out, term);
                    else
                        sum.Swap(out);
                }
            }
            if (k == 1 && !i)
                FeatureFinderDerivativeMath::Add(out, sum, One);
            else
                out.Swap(sum);
            if (!out.Error.IsFinite())
                lane.Failure = std::min(lane.Failure, k);
        }
    }

    // Dividing the triangle once per fit avoids per-row task submission
    // and a shared work queue. Lane zero also computes the next scalar Z.
    void
    AssignJobs(std::span<std::unique_ptr<Lane>> lanes, size_t degree, Triangle &staged)
    {
        std::vector<Job> jobs;
        for (size_t k = degree; k > 0; --k) {
            const auto bits = CoefficientBits(k);
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                const auto index = k * (k + 1) / 2 + i;
                auto &value = Terms[index];
                if (!value)
                    value = std::make_unique<FeatureFinderComplexDisk>(TrainingBits);
                value->Center.SetWorkingBits(bits);
                value->Set(k == 1 ? 1 : 0);
                if (lanes.size() > 1) {
                    staged[index] = std::make_unique<FeatureFinderComplexDisk>(TrainingBits);
                    staged[index]->Center.SetWorkingBits(bits);
                }
                const auto pairs = (i + 1) * (k - i + 1) - 2;
                const auto products = 3 + 3 * (pairs / 2) + 2 * (pairs % 2);
                jobs.push_back({k, i, ProductWeight(bits, products)});
            }
        }
        if (lanes.size() == 1) {
            // In place, decreasing degree preserves the previous inputs.
            lanes.front()->Jobs = std::move(jobs);
            return;
        }
        lanes.front()->Weight = ProductWeight(TrainingBits, 2);
        std::stable_sort(
            jobs.begin(), jobs.end(), [](const Job &a, const Job &b) { return a.Weight > b.Weight; });
        for (auto job : jobs) {
            auto &target =
                **std::min_element(lanes.begin(), lanes.end(), [](const auto &a, const auto &b) {
                    return a->Weight < b->Weight;
                });
            target.Weight += job.Weight;
            target.Jobs.push_back(job);
        }
    }

    // A snapshot owns its MPIR words. Scratch accumulators, including
    // the scalar recurrence Z, never escape the advancing trainer.
    std::unique_ptr<FeatureFinderDerivativePolynomial>
    Snapshot(size_t degree)
    {
        auto fit = std::make_unique<FeatureFinderDerivativePolynomial>(
            Bits, TrainingBits, EntranceOnly ? Variables::Entrance : Variables::EntranceAndParameter);
        auto &target = *fit->m_State;
        for (size_t k = 1; k <= degree; ++k) {
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                auto &term = target.Terms[k * (k + 1) / 2 + i];
                term = std::make_unique<FeatureFinderComplexDisk>(TrainingBits);
                term->Center.SetWorkingBits(CoefficientBits(k));
                term->Assign(Coefficient(k, i));
            }
        }
        target.Degree = degree;
        return fit;
    }

    bool
    Train(const FeatureFinderComplexDisk &base,
          uint64_t length,
          size_t required,
          bool reserveNext,
          std::span<Prefix> prefixes,
          Platform::TaskWorkers *workers,
          FeatureFinderAdaptiveStats &stats)
    {
        Degree = 0;
        if (!length || !required || required > MaxDegree || (reserveNext && required == MaxDegree))
            return false;
        uint64_t previous = 1;
        for (const auto &prefix : prefixes) {
            if (prefix.Length <= previous || prefix.Length >= length || prefix.Fit)
                return false;
            previous = prefix.Length;
        }
        size_t degree = required + reserveNext;
        const auto count = workers ? ThreadCount(length, degree, EntranceOnly) : 1u;
        stats.MaxFitThreads = std::max(stats.MaxFitThreads, count);
        std::vector<std::unique_ptr<Lane>> lanes;
        for (size_t n = 0; n < count; ++n)
            lanes.push_back(std::make_unique<Lane>(TrainingBits));
        Triangle staged;
        AssignJobs(lanes, degree, staged);
        Parameter.Assign(base);
        Z.Assign(Parameter);
        // One batch holds the same workers for the entire fit. Release the
        // immutable triangle and 2Z once per row. Acquire each completion
        // before swapping triangles, taking snapshots or changing degree.
        // The stop sentinel cannot equal j, which is strictly below length.
        constexpr auto stop = std::numeric_limits<uint64_t>::max();
        alignas(64) std::atomic<uint64_t> published{};
        std::optional<Platform::TaskWorkers::Batch> batch;
        if (count > 1) {
            batch.emplace(
                *workers,
                count - 1,
                [&](size_t index) {
                    MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                    auto &lane = *lanes[index + 1];
                    uint64_t seen = 0;
                    for (;;) {
                        const auto row = published.load(std::memory_order_acquire);
                        if (row == stop)
                            return;
                        if (row == seen) {
                            _mm_pause();
                            continue;
                        }
                        Advance(lane, staged, degree);
                        seen = row;
                        lane.Done.store(row, std::memory_order_release);
                    }
                },
                [&] { published.store(stop, std::memory_order_release); });
        }
        // Fitting does not advance the Newton iteration counter. Limit
        // logging by elapsed time, independently of checkpoint cadence.
        constexpr auto progressInterval = std::chrono::seconds{1};
        constexpr uint64_t pollRows = 64;
        auto nextProgress = std::chrono::steady_clock::now() + progressInterval;
        // D_1 = t+b. D_{j+1}=2Z_j D_j + D_j^2 + b.
        // Train by streaming one scalar prefix at the coefficient width.
        // There is no array of high-precision triples and no derivative
        // replay. The constant at L comes from the original wide visit.
        for (uint64_t j = 1; j < length; ++j) {
            if (StopFeatureFinderFit(j) || !InsideReturnMapDisk(Z.Upper()))
                return false;
            if (j % pollRows == 0 && std::chrono::steady_clock::now() >= nextProgress) {
                Log::LogLine(__FILE__, __LINE__)
                    << "Adaptive Newton fitting block " << length << ", degree " << degree << ", "
                    << TrainingBits << " bits, " << count << " thread(s), " << (j - 1) << " / "
                    << (length - 1) << " coefficient updates";
                nextProgress = std::chrono::steady_clock::now() + progressInterval;
            }
            FeatureFinderDerivativeMath::Add(Factor, Z, Z);
            if (batch)
                published.store(j, std::memory_order_release);
            Advance(*lanes.front(), batch ? staged : Terms, degree);
            Math.Multiply(Next, Z, Z);
            FeatureFinderDerivativeMath::Add(Z, Next, Parameter);
            ++stats.TrainingProducts;
            auto failed = MaxDegree + 1;
            for (size_t n = 0; n < count; ++n) {
                const auto &lane = *lanes[n];
                while (n && lane.Done.load(std::memory_order_acquire) != j) {
                    if (batch->Failed())
                        batch->Wait();
                    _mm_pause();
                }
                stats.TrainingProducts += lane.Products;
                failed = std::min(failed, lane.Failure);
            }
            if (failed <= required)
                return false;
            // A bad spare diagonal cannot invalidate lower degrees. Its
            // jobs are omitted from every subsequent row of this fit.
            if (failed <= degree)
                degree = required;
            if (batch)
                Terms.swap(staged);
            ++stats.TrainingSteps;
            if (!prefixes.empty() && prefixes.front().Length == j + 1) {
                prefixes.front().Fit = Snapshot(degree);
                prefixes = prefixes.subspan(1);
            }
        }
        if (batch)
            batch->Wait();
        Degree = degree;
        stats.MaxDegree = std::max(stats.MaxDegree, uint32_t(degree));
        return true;
    }

    void
    Evaluate(const FeatureFinderJet &base,
             const FeatureFinderJet &t,
             const FeatureFinderJet &b,
             size_t degree,
             FeatureFinderJet &out,
             FeatureFinderAdaptiveStats &stats)
    {
        if (!degree || degree > Degree)
            throw FractalSharkSeriousException("Invalid Newton polynomial evaluation degree");
        if (EntranceOnly) {
            // Evaluate just the pure powers of the squared entrance. The
            // old wide jet already includes every pure parameter term at
            // the unchanged parameter. The caller bounds all mixed terms.
            if (!b.Z.Upper().IsZero())
                throw FractalSharkSeriousException("Cannot shift an entrance-only Newton fit");
            Accumulator.Zero();
            for (size_t k = degree; k > 0; --k) {
                FeatureFinderDerivativeMath::Add(Row.Z, Accumulator.Z, Coefficient(k, k));
                Row.D.Assign(Accumulator.D);
                Row.Q.Assign(Accumulator.Q);
                Math.Multiply(Accumulator, Row, t);
                ++stats.TableTerms;
            }
            FeatureFinderDerivativeMath::Add(out, base, Accumulator);
            return;
        }
        const auto &constant = base.Z;
        // Horner in b for a fixed power of t, then Horner in t. No division
        // by either input, including at the exact critical point.
        Accumulator.Zero();
        for (size_t k = degree + 1; k > 0; --k) {
            const size_t i = k - 1;
            Row.Zero();
            for (size_t h = degree - i + 1; h > 0; --h) {
                const size_t total = i + h - 1;
                Math.Multiply(ProductJet, Row, b);
                FeatureFinderDerivativeMath::Add(
                    Row.Z, ProductJet.Z, total ? Coefficient(total, i) : constant);
                Row.D.Assign(ProductJet.D);
                Row.Q.Assign(ProductJet.Q);
                ++stats.TableTerms;
            }
            Math.Multiply(ProductJet, Accumulator, t);
            FeatureFinderDerivativeMath::Add(Accumulator, ProductJet, Row);
        }
        out.Assign(Accumulator);
    }

    uint32_t Bits, TrainingBits;
    const bool EntranceOnly;
    size_t Degree{};
    FeatureFinderDerivativeMath Math;
    FeatureFinderComplexDisk Parameter, Z, Next, Factor, One;
    FeatureFinderJet Accumulator, Row, ProductJet;
    Triangle Terms;
};

FeatureFinderDerivativePolynomial::FeatureFinderDerivativePolynomial(uint32_t bits,
                                                                     uint32_t trainingBits,
                                                                     Variables variables)
    : m_State(std::make_unique<State>(bits, trainingBits, variables))
{
}
FeatureFinderDerivativePolynomial::~FeatureFinderDerivativePolynomial() = default;
bool
FeatureFinderDerivativePolynomial::Train(const FeatureFinderComplexDisk &base,
                                         uint64_t length,
                                         size_t degree,
                                         bool reserveNext,
                                         std::span<Prefix> prefixes,
                                         Platform::TaskWorkers *workers,
                                         FeatureFinderAdaptiveStats &stats)
{
    return m_State->Train(base, length, degree, reserveNext, prefixes, workers, stats);
}
void
FeatureFinderDerivativePolynomial::Evaluate(const FeatureFinderJet &base,
                                            const FeatureFinderJet &t,
                                            const FeatureFinderJet &b,
                                            size_t degree,
                                            FeatureFinderJet &out,
                                            FeatureFinderAdaptiveStats &stats)
{
    m_State->Evaluate(base, t, b, degree, out, stats);
}
uint32_t
FeatureFinderDerivativePolynomial::TrainingBits() const
{
    return m_State->TrainingBits;
}
size_t
FeatureFinderDerivativePolynomial::Degree() const
{
    return m_State->Degree;
}
bool
FeatureFinderDerivativePolynomial::EntranceOnly() const
{
    return m_State->EntranceOnly;
}
size_t
FeatureFinderDerivativePolynomial::Bytes() const
{
    const auto degree = m_State->Degree;
    const auto terms = m_State->EntranceOnly ? degree : degree * (degree + 3) / 2;
    return sizeof(State) + (terms + 5) * DiskBytes(m_State->TrainingBits) +
           19 * DiskBytes(m_State->Bits);
}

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
           FeatureFinderAdaptiveStats &stats)
    {
        if (Count >= MaxNodes || !node.Errors().Weight(0).IsZero() || !value.Errors().Finite())
            return false;
        // The Newton coefficient for x_i can be built by successively
        // peeling the previous leading terms off y_i. Commit only after
        // all divisors have passed. A collision leaves the table usable.
        Coefficient.Assign(value);
        for (size_t i = 0; i < Count; ++i) {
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
             FeatureFinderAdaptiveStats &stats)
    {
        if (!Count || !ReturnMapErrorBound::Less(input.Upper().Weight(scale),
                                                 ReturnMapErrorBound::PowerOfTwo(domain)))
            return false;
        Value.Zero();
        // Centered analytic remainder M * product ||t-x_i||/(R-||x_i||).
        // The half-domain check supplies a safe power-of-two lower bound.
        for (size_t n = Count; n > 0; --n) {
            const size_t i = n - 1;
            if (!ReturnMapErrorBound::Less(Nodes[i]->Upper().Weight(scale),
                                           ReturnMapErrorBound::PowerOfTwo(domain - 1)))
                return false;
            FeatureFinderDerivativeMath::Difference(Difference, input, *Nodes[i]);
            mass = ReturnMapErrorBound::Multiply(
                mass,
                ReturnMapErrorBound::ScaleByPowerOfTwo(Difference.Upper().Weight(scale), 1 - domain));
            Math.Multiply(ProductJet, Value, Difference);
            FeatureFinderDerivativeMath::Add(Value, ProductJet, *Terms[i]);
            ++stats.TableTerms;
        }
        out.Assign(Value);
        out.Charge(mass, scale);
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
                                     FeatureFinderAdaptiveStats &stats)
{
    return m_State->Append(node, value, stats);
}
bool
FeatureFinderDerivativeTable::Evaluate(const FeatureFinderJet &input,
                                       int64_t scale,
                                       int64_t domain,
                                       ReturnMapErrorBound mass,
                                       FeatureFinderJet &out,
                                       FeatureFinderAdaptiveStats &stats)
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

// Keep the three digit arrays in file mappings. Slots are allocated
// only for actual endpoints of scheduled pairs and shared by all levels
// interested in that index. A jump across a request leaves no fake row.
class FeatureFinderVisitArchive {
public:
    size_t
    Append(const FeatureFinderJet &point)
    {
        const auto id = m_Z.Size();
        m_Z.Append(point.Z.Center, point.Z.Error, ReturnMapMagnitude(point.Z.Center));
        m_D.Append(point.D.Center, point.D.Error, ReturnMapMagnitude(point.D.Center));
        m_Q.Append(point.Q.Center, point.Q.Error, ReturnMapMagnitude(point.Q.Center));
        return id;
    }

    void
    Load(size_t id, FeatureFinderJet &out) const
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
    ReturnMapHistory m_Z, m_D, m_Q;
};

struct FeatureFinderTraversalPair {
    size_t Input, Output;
};

struct FeatureFinderPendingVisit {
    uint64_t End;
    size_t Input;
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
        Schedule[0] = {Length, 0};
        Requested = 1;
        Due = Count = Prepared = 0;
        Table.reset();
    }

    uint64_t Length;
    FeatureFinderJet Base;
    int64_t Domain;
    ReturnMapErrorBound Mass, Sensitivity;
    std::unique_ptr<FeatureFinderDerivativePolynomial> Polynomial;
    // Do not replace an active fit with an unrequested snapshot. The
    // required working width may differ at the shorter block.
    std::unique_ptr<FeatureFinderDerivativePolynomial> Captured;
    uint32_t Deferred{};
    size_t ActiveDegree{};
    size_t AttemptedDegree{}, AttemptedEntranceDegree{};
    // Divided differences are valid only for the parameter, derivative
    // scale and visits used to build them. The Taylor model survives a shift.
    std::unique_ptr<FeatureFinderDerivativeTable> Table;
    int64_t Scale{};
    std::array<FeatureFinderTraversalPair, FeatureFinderDerivativeTable::MaxNodes> Visits{};
    size_t Count{}, Prepared{};
    std::array<FeatureFinderPendingVisit, FeatureFinderDerivativeTable::MaxNodes> Schedule{};
    size_t Requested{}, Due{};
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
static_assert(RowPrice(3) == 54 && RowPrice(4) == 108 && RowPrice(5) == 192);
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

class FeatureFinderAdaptiveMaps::State {
public:
    State(uint32_t bits,
          uint64_t period,
          Platform::TaskWorkers &workers,
          FeatureFinderAdaptiveStats &stats)
        : Bits(bits), Period(period), Workers(workers), Stats(stats), Math(bits), Parameter(bits),
          Offset(bits), Input(bits), Node(bits), Start(bits), Result(bits), Temporary(bits),
          Constant(bits)
    {
    }

    void
    Begin(const FeatureFinderComplexDisk &parameter, bool rebuild)
    {
        Archive = std::make_unique<FeatureFinderVisitArchive>();
        if (!Initialized || rebuild) {
            for (auto &level : Levels)
                level.reset();
            Prefix.Clear();
            Gain = ReturnMapErrorBound::PowerOfTwo(1);
            Nonlinear = {};
            Parameter.Assign(parameter);
            Initialized = true;
        }
        Offset.Zero();
        FeatureFinderDerivativeMath::Difference(Offset.Z, parameter, Parameter);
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
    Observe(uint64_t index, ReturnMapErrorBound z)
    {
        // Only this parameter can extend its prefix. A positive resume
        // with no prefix merely loses opportunities to train new levels.
        if (Shifted || index != Prefix.Size() + 1 || index > Period / 2)
            return;
        Prefix.Append(z);
        Before = Nonlinear;
        if (!z.IsZero() && z.IsFinite())
            Nonlinear = ReturnMapErrorBound::Add(
                Nonlinear, ReturnMapErrorBound::ScaleByPowerOfTwo(Gain, -1 - z.BinaryExponent()));
        Gain =
            ReturnMapErrorBound::Add(ReturnMapErrorBound::PowerOfTwo(0),
                                     ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(z), Gain));
    }

    bool
    Enclose(FeatureFinderMapLevel &level)
    {
        // On ||t||, ||b|| <= R, the mass of the polynomial relative to
        // the old critical orbit starts at 2R. Its recurrence encloses
        // terms of *all* degrees. The second recurrence transports a
        // separate entrance discrepancy at a fixed parameter.
        const auto radius = ReturnMapErrorBound::PowerOfTwo(level.Domain);
        auto variation = ReturnMapErrorBound::Twice(radius);
        auto sensitivity = ReturnMapErrorBound::PowerOfTwo(0);
        for (size_t j = 0; j + 1 < level.Length; ++j) {
            if (StopFeatureFinderFit(j))
                return false;
            const auto z = Prefix.Get(j);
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
        level.Mass = variation;
        level.Sensitivity = sensitivity;
        return true;
    }

    void
    Discover(uint64_t index, const FeatureFinderJet &state)
    {
        if (Shifted || index < MinimumReturnMapBlock || index != Prefix.Size() || index > Period / 2 ||
            Before.IsZero() || !Before.IsFinite())
            return;
        // A geometrically spaced history keeps the sum of training
        // lengths linear, even if almost every sample is a small return.
        auto &slot = Levels[std::bit_width(index) - 1];
        if (slot)
            return;
        slot = std::make_unique<FeatureFinderMapLevel>(index, Bits, state, -Before.BinaryExponent() - 3);
        if (Enclose(*slot))
            ++Stats.Levels;
        // A zero mass marks a checked but unusable length. Do not run
        // another length-sized scan on the very next iteration.
    }

    void
    Mark(uint64_t index, const FeatureFinderJet &state, bool small)
    {
        if (!index)
            return;
        if (small)
            Discover(index, state);
        size_t current = FeatureFinderVisitArchive::Missing;
        const auto save = [&] {
            if (current == FeatureFinderVisitArchive::Missing)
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
                ReturnMapErrorBound::Less(ReturnMapErrorBound::Square(state.Z.Upper()),
                                          ReturnMapErrorBound::PowerOfTwo(level.Domain - 1)))
                level.Schedule[level.Requested++] = {index + level.Length, save()};
            if (level.Due < level.Requested)
                Boundary = std::min(Boundary, level.Schedule[level.Due].End);
        }
        if (small)
            Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
    }

    bool
    Interpolate(FeatureFinderMapLevel &level, int64_t scale, FeatureFinderJet &out)
    {
        if (level.Count < 2)
            return false;
        if (!level.Table || level.Scale != scale) {
            level.Table = std::make_unique<FeatureFinderDerivativeTable>(Bits);
            level.Scale = scale;
            level.Prepared = 0;
        }
        // A node is an exact dyadic *label*. Move all input uncertainty
        // to its ordinate once, rather than perturbing every denominator.
        while (level.Prepared < level.Count) {
            const auto pair = level.Visits[level.Prepared++];
            Archive->Load(pair.Input, Start);
            Math.Multiply(Node, Start, Start);
            if (!ReturnMapErrorBound::Less(Node.Upper().Weight(scale),
                                           ReturnMapErrorBound::PowerOfTwo(level.Domain - 1)))
                continue;
            Archive->Load(pair.Output, Result);
            Result.Charge(ReturnMapErrorBound::Multiply(level.Sensitivity, Node.Errors().Weight(scale)),
                          scale);
            Node.SetErrors({});
            level.Table->Append(Node, Result, Stats);
        }
        if (level.Table->Size() < 2)
            return false;
        return level.Table->Evaluate(Input, scale, level.Domain, level.Mass, out, Stats);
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
            uint64_t remaining)
    {
        auto &attempted = entranceOnly ? level.AttemptedEntranceDegree : level.AttemptedDegree;
        if (level.Captured && level.Captured->EntranceOnly() == entranceOnly &&
            level.Captured->TrainingBits() == width && level.Captured->Degree() >= requested) {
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
        if (!entranceOnly && !FitsWork(level.Length - 1, price, remaining, OrdinaryPrice) &&
            !FitsWork(level.Length - 1, price, level.Length, OrdinaryPrice * (1 + level.Deferred))) {
            ++level.Deferred;
            ++Stats.DeferredFits;
            return false;
        }

        // Levels are in increasing binary intervals. Capture only actual
        // return lengths in this family, never a per-iteration jet array.
        std::vector<FeatureFinderDerivativePolynomial::Prefix> prefixes;
        for (const auto &entry : Levels) {
            if (!entry || entry->Mass.IsZero() || !entry->Mass.IsFinite())
                continue;
            if (entry->Length >= level.Length)
                break;
            if (entry->Polynomial || entry->Captured)
                continue;
            prefixes.push_back({entry->Length, nullptr});
        }
        bool reserveNext = false;
        if (!entranceOnly && !prefixes.empty() &&
            requested < FeatureFinderDerivativePolynomial::MaxDegree) {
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
        auto model = std::make_unique<FeatureFinderDerivativePolynomial>(
            Bits,
            width,
            entranceOnly ? FeatureFinderDerivativePolynomial::Variables::Entrance
                         : FeatureFinderDerivativePolynomial::Variables::EntranceAndParameter);
        const bool study = Platform::EnvironmentVariable("FS_NEWTON_STUDY").has_value();
        const auto start = std::chrono::steady_clock::now();
        // ST is the serial control for both training and recurrence.
        // Other modes still train short or narrow fits on the caller.
        auto *fitWorkers = Stats.Choice == FeatureFinderBackend::AdaptiveCpuST ? nullptr : &Workers;
        const bool trained =
            model->Train(Parameter, level.Length, requested, reserveNext, prefixes, fitWorkers, Stats);
        if (study) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            Log::LogLine(__FILE__, __LINE__)
                << "Newton fit length " << level.Length << (entranceOnly ? ", entrance" : ", bivariate")
                << ", degree " << model->Degree() << " (requested " << requested
                << "), training precision " << width << " bits, fit us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                << ", success=" << trained << ", remaining=" << remaining;
        }
        if (!trained)
            return false;
        for (auto &prefix : prefixes)
            Levels[std::bit_width(prefix.Length) - 1]->Captured = std::move(prefix.Fit);
        Stats.PromotedFits += model->Degree() > requested;
        level.Polynomial = std::move(model);
        level.Captured.reset();
        level.Deferred = 0;
        return true;
    }

    bool
    Polynomial(FeatureFinderMapLevel &level,
               int64_t scale,
               ReturnMapErrorBound ratio,
               uint32_t goal,
               uint64_t remaining,
               FeatureFinderJet &out)
    {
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
        } while (degree < FeatureFinderDerivativePolynomial::MaxDegree &&
                 !ReturnMapErrorBound::Less(tail, tolerance));
        if (!ReturnMapErrorBound::Less(tail, tolerance))
            return false;

        // At unchanged c, all pure parameter powers are already in the
        // old endpoint jet. Every omitted mixed monomial contributes
        // at least one factor of each normalized input. Its value is
        // identically zero because b=(0,1,0). Compare the contribution
        // to D, in slope units, with a two-limb relative reserve. The
        // curvature disk separately controls eligibility for Halley.
        const auto parameterRatio =
            ReturnMapErrorBound::ScaleByPowerOfTwo(Offset.Upper().Weight(scale), -level.Domain);
        const auto mixed = ReturnMapErrorBound::Multiply(leading, parameterRatio);
        const auto derivativeBudget =
            ReturnMapErrorBound::ScaleByPowerOfTwo(slope, scale - 2 * int64_t(GMP_NUMB_BITS));
        // When CPU policy allows a full-width fit, favor a reusable parameter
        // model if the mixed terms are significant at the target scale.
        // Otherwise a second correction would retrain every such level.
        // Above the CPU fitting limit only a reduced fit is economical.
        constexpr int64_t maxFit = HpShark::DirectConvolution::Policy::AutoMinimumBits;
        const bool entranceOnly = !Shifted && ReturnMapErrorBound::Less(mixed, derivativeBudget) &&
                                  (Bits > maxFit || ReturnMapErrorBound::Less(mixed, tolerance));
        if (!level.Polynomial || degree > level.Polynomial->Degree() ||
            (!entranceOnly && level.Polynomial->EntranceOnly())) {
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
                                              RoundToMpirLimbBits(static_cast<uint32_t>(
                                                  std::clamp<int64_t>(needed, GMP_NUMB_BITS, maxFit))))
                                   : budget;
            // Full bivariate fits may be needed for later translates.
            // Their quadratic terms include the true second derivative.
            const size_t requested = entranceOnly ? degree : std::max<size_t>(degree, 2);
            if (!Prepare(level, requested, width, entranceOnly, remaining))
                return false;
            level.ActiveDegree = requested;
        }
        // Activate the spare diagonal only on demand. Reuse that accuracy
        // on later visits too. Discarding already requested terms here can
        // leave the next correction just short of the final tolerance.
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

    void
    Extend(uint64_t index, uint64_t length, const FeatureFinderJet &out)
    {
        // A previously skipped interior can support a longer enclosing
        // disk. Transport *bounds* along the original prefix. No high
        // precision jet, derivative or artificial observation is emitted.
        if (Shifted || index != Prefix.Size() || index >= Period / 2)
            return;
        auto variation = Input.Z.Upper();
        for (size_t i = 1; i < length && index + i <= Period / 2; ++i) {
            if (StopFeatureFinderFit(i))
                return;
            const auto z = Prefix.Get(i - 1);
            Observe(index + i, ReturnMapErrorBound::Add(z, variation));
            variation = ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), variation), variation);
            ++Stats.EnvelopeSteps;
        }
        Observe(index + length, out.Z.Upper());
    }

    FeatureFinderMapJump
    Try(uint64_t index, const FeatureFinderJet &state, uint32_t goal, FeatureFinderJet &out)
    {
        const bool small =
            !index || (index >= MinimumReturnMapBlock && !state.Z.Upper().IsZero() &&
                       ReturnMapErrorBound::Less(
                           state.Z.Upper(), ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth)));
        if (small || index == Boundary)
            Mark(index, state, small);
        if (!small || (!index && !Shifted) || Period - index < MinimumReturnMapBlock)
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
            const auto ratio = ReturnMapErrorBound::ScaleByPowerOfTwo(radius, -level.Domain);
            if (!ReturnMapErrorBound::Less(ratio, ReturnMapErrorBound::PowerOfTwo(-1)))
                continue;

            auto kind = FeatureFinderJumpKind::None;
            if (!index && ShiftPrefix(level, scale, ratio, out) && Adequate(out, goal))
                kind = FeatureFinderJumpKind::Polynomial;
            else if (Interpolate(level, scale, out) && Adequate(out, goal))
                kind = FeatureFinderJumpKind::Interpolation;
            else if (Polynomial(level, scale, ratio, goal, Period - index, out) && Adequate(out, goal))
                kind = FeatureFinderJumpKind::Polynomial;
            Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Bytes());
            if (kind != FeatureFinderJumpKind::None) {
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
    FeatureFinderAdaptiveStats &Stats;
    FeatureFinderDerivativeMath Math;
    FeatureFinderComplexDisk Parameter;
    FeatureFinderJet Offset, Input, Node, Start, Result, Temporary, Constant;
    std::array<std::unique_ptr<FeatureFinderMapLevel>, std::numeric_limits<uint64_t>::digits> Levels;
    ReturnMapScratchRows<ReturnMapErrorBound> Prefix;
    std::unique_ptr<FeatureFinderVisitArchive> Archive;
    ReturnMapErrorBound Gain, Nonlinear, Before;
    uint64_t Boundary{};
    bool Initialized{}, Shifted{};
};

FeatureFinderAdaptiveMaps::FeatureFinderAdaptiveMaps(uint32_t bits,
                                                     uint64_t period,
                                                     Platform::TaskWorkers &workers,
                                                     FeatureFinderAdaptiveStats &stats)
    : m_State(std::make_unique<State>(bits, period, workers, stats))
{
}
FeatureFinderAdaptiveMaps::~FeatureFinderAdaptiveMaps() = default;
void
FeatureFinderAdaptiveMaps::Begin(const FeatureFinderComplexDisk &parameter, bool rebuild)
{
    m_State->Begin(parameter, rebuild);
}
void
FeatureFinderAdaptiveMaps::Observe(uint64_t index, ReturnMapErrorBound upper)
{
    m_State->Observe(index, upper);
}
bool
FeatureFinderAdaptiveMaps::Shifted() const
{
    return m_State->Shifted;
}
uint64_t
FeatureFinderAdaptiveMaps::Boundary() const
{
    return m_State->Boundary;
}
FeatureFinderMapJump
FeatureFinderAdaptiveMaps::Try(uint64_t index,
                               const FeatureFinderJet &state,
                               uint32_t goal,
                               FeatureFinderJet &out)
{
    return m_State->Try(index, state, goal, out);
}
size_t
FeatureFinderAdaptiveMaps::Bytes() const
{
    return m_State->Bytes();
}

} // namespace FractalShark
