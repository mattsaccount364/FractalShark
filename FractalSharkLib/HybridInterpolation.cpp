#include "stdafx.h"
#include "HybridInterpolation.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace FractalShark::ReturnMap {

InterpolationDisk::InterpolationDisk(int64_t scale, RefOrbitErrorBound noise)
    : Scale(scale), Noise(noise), Variation(Sum(RefOrbitErrorBound::PowerOfTwo(scale), Twice(noise))),
      Sensitivity(RefOrbitErrorBound::PowerOfTwo(0)), Floor(noise)
{
}

bool
InterpolationDisk::Advance(RefOrbitErrorBound upper)
{
    // H is the finite reference at this row. If F = H + D, the next
    // difference is (2H+D)D plus local noise. The positive coefficient
    // norm at R=2^Scale obeys this same inequality. Two noise allowances
    // also enclose a second finite trajectory started inside the disk.
    const auto bound = Sum(upper, Variation);
    if (!Inside(bound))
        return false;
    const auto factor = Twice(bound);
    Sensitivity = Product(factor, Sensitivity);
    Floor = Sum(Product(factor, Floor), Noise);
    Variation = Sum(Product(Sum(Twice(upper), Variation), Variation), Twice(Noise));
    return Sensitivity.IsFinite() && Floor.IsFinite() && Variation.IsFinite();
}

RefOrbitErrorBound
InterpolationDisk::Transport(RefOrbitErrorBound input) const
{
    return Sum(Product(Sensitivity, input), Floor);
}

bool
InterpolationDisk::Contains(RefOrbitErrorBound input) const
{
    return RefOrbitErrorBound::Less(input, RefOrbitErrorBound::PowerOfTwo(Scale - 1));
}

namespace {

// A product has one rounding term per multiply and one inherited
// uncertainty per operand. Keeping the center separate lets a quotient
// be proposed by MPIR and certified by multiplication alone.
struct Enclosed {
    Pair Value;
    RefOrbitErrorBound Error;

    explicit Enclosed(uint32_t bits) : Value(bits) {}

    void
    Difference(const Pair &a, const Pair &b)
    {
        Error = Arithmetic::Subtract(Value, a, b);
    }

    void
    Multiply(Arithmetic &math, const Enclosed &a, const Enclosed &b)
    {
        const auto rounding = math.Multiply(Value, a.Value, b.Value);
        const auto left = Product(Sum(a.Value.Norm(), a.Error), b.Error);
        const auto right = Product(b.Value.Norm(), a.Error);
        Error = Sum(rounding, Sum(left, right));
    }

    void
    Swap(Enclosed &other)
    {
        Value.Swap(other.Value);
        std::swap(Error, other.Error);
    }
};

class InterpolationMath {
public:
    explicit InterpolationMath(uint32_t bits)
        : m_Math(bits), m_Num(bits), m_Den(bits), m_Delta(bits), m_Temp(bits), m_Quotient(bits),
          m_Product(bits), m_Residual(bits), m_Add(bits)
    {
    }

    bool
    Term(std::span<const ReturnObservation> data,
         size_t i,
         const Pair &target,
         Pair &sum,
         RefOrbitErrorBound &error)
    {
        // y0 + sum_i (yi-y0) L_i(t). Subtracting the common constant
        // first avoids multiplying a large shared offset by noisy weights.
        m_Num.Difference(*data[i].Value, *data.front().Value);
        m_Num.Error = Sum(m_Num.Error, Sum(data[i].Radius, data.front().Radius));
        mpf_set_ui(m_Den.Value.X, 1);
        mpf_set_ui(m_Den.Value.Y, 0);
        m_Den.Error = {};
        for (size_t j = 0; j < data.size(); ++j) {
            if (i == j)
                continue;
            m_Delta.Difference(target, *data[j].Node);
            m_Temp.Multiply(m_Math, m_Num, m_Delta);
            m_Num.Swap(m_Temp);
            m_Delta.Difference(*data[i].Node, *data[j].Node);
            m_Temp.Multiply(m_Math, m_Den, m_Delta);
            m_Den.Swap(m_Temp);
        }
        const auto dx = RefOrbitErrorBound::FromMpfLower(m_Den.Value.X);
        const auto dy = RefOrbitErrorBound::FromMpfLower(m_Den.Value.Y);
        const auto lower = RefOrbitErrorBound::Less(dx, dy) ? dy : dx;
        if (!lower.IsFinite() || lower.IsZero())
            return false;
        const auto shift = lower.BinaryExponent() - 1;
        if (!RefOrbitErrorBound::Less(m_Den.Error, RefOrbitErrorBound::PowerOfTwo(shift)))
            return false;

        // Form an untrusted complex quotient. Its verified error is
        // |N-Dq| / |D|, with |D| >= 2^shift from the test above. In
        // particular a repeated or unresolved input cannot be divided by.
        const auto &d = m_Den.Value;
        const auto &n = m_Num.Value;
        auto a = m_Temp.Value.X;
        auto b = m_Temp.Value.Y;
        auto norm = m_Delta.Value.X;
        mpf_mul(a, d.X, d.X);
        mpf_mul(b, d.Y, d.Y);
        mpf_add(norm, a, b);
        if (!mpf_sgn(norm))
            return false;
        mpf_mul(a, n.X, d.X);
        mpf_mul(b, n.Y, d.Y);
        mpf_add(a, a, b);
        mpf_div(m_Quotient.X, a, norm);
        mpf_mul(a, n.Y, d.X);
        mpf_mul(b, n.X, d.Y);
        mpf_sub(a, a, b);
        mpf_div(m_Quotient.Y, a, norm);

        const auto multiply = m_Math.Multiply(m_Product, d, m_Quotient);
        const auto subtract = Arithmetic::Subtract(m_Residual, n, m_Product);
        const auto residual = Sum(m_Residual.Norm(), Sum(multiply, subtract));
        const auto inherited = Sum(m_Num.Error, Product(m_Den.Error, m_Quotient.Norm()));
        const auto quotient = RefOrbitErrorBound::ScaleByPowerOfTwo(Sum(residual, inherited), -shift);
        const auto rounding = Arithmetic::Add(m_Add, sum, m_Quotient);
        sum.Swap(m_Add);
        error = Sum(error, Sum(quotient, rounding));
        return error.IsFinite();
    }

private:
    Arithmetic m_Math;
    Enclosed m_Num, m_Den, m_Delta, m_Temp;
    Pair m_Quotient, m_Product, m_Residual, m_Add;
};

} // namespace

bool
InterpolateEndpoint(const InterpolationDisk &disk,
                    std::span<const ReturnObservation> observations,
                    const Pair &target,
                    Pair &out,
                    RefOrbitErrorBound &error)
{
    if (observations.empty() || observations.size() > SparseReturns::MaxNodes + 1 ||
        !disk.Contains(target.Norm()) || !observations.front().Node->Norm().IsZero())
        return false;

    // Successive synthetic divisions by (t-t_i) increase the coefficient
    // norm on radius R by at most 2/R when |t_i| <= R/2. The remaining
    // polynomial is multiplied by every (target-t_i). This remainder is
    // independent of the conditioning of the calculated Lagrange weights.
    auto remainder = disk.Variation;
    Pair gap(out.Bits());
    for (const auto &observation : observations) {
        if (!disk.Contains(observation.Node->Norm()) || !observation.Radius.IsFinite())
            return false;
        const auto rounding = Arithmetic::Subtract(gap, target, *observation.Node);
        const auto ratio =
            RefOrbitErrorBound::ScaleByPowerOfTwo(Sum(gap.Norm(), rounding), 1 - disk.Scale);
        remainder = Product(remainder, ratio);
    }
    error = Sum(remainder, observations.front().Radius);
    InterpolationMath math(out.Bits());
    // Keep the destination at the evaluation width even when the original
    // GPU sample came from a smaller grid.
    const auto &base = *observations.front().Value;
    error = Sum(error,
                Sum(RefOrbitPrecisionSchedule::CopyError(base.X, out.X),
                    RefOrbitPrecisionSchedule::CopyError(base.Y, out.Y)));
    mpf_set(out.X, base.X);
    mpf_set(out.Y, base.Y);
    for (size_t i = 1; i < observations.size(); ++i)
        if (!math.Term(observations, i, target, out, error))
            return false;
    return error.IsFinite();
}

namespace {

struct ReturnAnchor {
    uint64_t Index;
    RefOrbitErrorBound SquareBound;
    RefOrbitErrorBound InputError;
    RefOrbitErrorBound OutputError;
};

struct Traversal {
    size_t Input;
    size_t Output;
};

// One immutable base per length scale. Build its interior certificate
// only once, after enough observations are available to propose a jump.
struct ReturnLength {
    uint64_t Length;
    size_t Base;
    InterpolationDisk Disk;
    ScratchRows<Traversal> Pairs;
    bool Checked{};
    bool Usable{};

    ReturnLength(uint64_t length, size_t base, int64_t scale, RefOrbitErrorBound noise)
        : Length(length), Base(base), Disk(scale, noise)
    {
    }
};

constexpr size_t MaxCandidates = SparseReturns::MaxNodes * 2;
constexpr size_t NoAnchor = std::numeric_limits<size_t>::max();

// The ordering score and all the logarithms below are untrusted. A small
// number of closest nodes are compared using the actual wide differences,
// since near-identical low precision words can hide huge weight growth.
struct Candidate {
    Traversal Source;
    double Distance;
    double Magnitude;
    double Error;
    std::array<double, MaxCandidates> Gaps{};
};

double
LogDistance(const Pair &left, const Pair &right, Pair &scratch)
{
    Arithmetic::Subtract(scratch, left, right);
    const auto d = scratch.Norm();
    return d.IsZero() ? -std::numeric_limits<double>::infinity() : d.Log2();
}

// A normal published coordinate is at most one spacing from ST. Allow
// the larger spacing across a binade and reserve 1/32 of a spacing on
// this side for the entire interior perturbation.
int64_t
Quantum(double value, int32_t exponent, int digits)
{
    return int64_t(std::ilogb(std::abs(value))) + exponent + 1 - digits;
}

RefOrbitErrorBound
Margin(const OrbitStorage::Blocks::Sample &word, int digits)
{
    const auto x = Quantum(word.X, word.Ex, digits);
    const auto y = Quantum(word.Y, word.Ey, digits);
    return RefOrbitErrorBound::PowerOfTwo(std::min(x, y) - 5);
}

} // namespace

class SparseReturns::State {
public:
    State(uint32_t full,
          uint32_t storageBits,
          RefOrbitSampleFormat format,
          RefOrbitReturnMapStats &stats)
        : m_Full(full), m_Format(format), m_Stats(stats),
          m_Digits(format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32
                       ? std::numeric_limits<float>::digits
                       : std::numeric_limits<double>::digits),
          m_Noise(StepNoise(full)), m_ValueBits(std::max(full, storageBits) + GMP_NUMB_BITS),
          m_Wide(m_ValueBits), m_Input(full + GMP_NUMB_BITS), m_Output(full + GMP_NUMB_BITS),
          m_Scratch(full + GMP_NUMB_BITS), m_Delta(full + GMP_NUMB_BITS), m_Math(full + GMP_NUMB_BITS)
    {
    }

    RefOrbitErrorBound
    Upper(const OrbitStorage::Blocks::Sample &word) const
    {
        const auto upper = [&](double value, int32_t exponent) {
            const auto quantum = Quantum(value, exponent, m_Digits);
            return Sum(RefOrbitErrorBound::FromProjection(value, exponent),
                       RefOrbitErrorBound::PowerOfTwo(quantum + 1));
        };
        return RefOrbitErrorBound::Norm(upper(word.X, word.Ex), upper(word.Y, word.Ey));
    }

    // Once a row has no proven spare margin, retain only shorter maps.
    // The 5/8-ULP fast comparison already supplies more than this margin.
    void
    Reserve(uint64_t index,
            const Pair &center,
            RefOrbitErrorBound x,
            RefOrbitErrorBound y,
            const OrbitStorage::Blocks::Sample &word)
    {
        if (index >= m_PrefixLimit)
            return;
        RefOrbitReturnMapStats probe;
        const auto extra = word.X && word.Y ? Margin(word, m_Digits) : RefOrbitErrorBound{};
        if (!word.X || !word.Y || !m_Gate.Accept(center.X, m_Format, Sum(x, extra), probe) ||
            !m_Gate.Accept(center.Y, m_Format, Sum(y, extra), probe))
            m_PrefixLimit = index;
    }

    size_t
    Find(uint64_t index) const
    {
        size_t lo = 0;
        size_t hi = m_Anchors.Size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (m_Anchors.Get(mid).Index < index)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo < m_Anchors.Size() && m_Anchors.Get(lo).Index == index ? lo : NoAnchor;
    }

    void
    Save(uint64_t index, const Pair &point, RefOrbitErrorBound error, std::optional<int64_t> recordScale)
    {
        if (index < MinimumLength)
            return;
        const auto slot = std::bit_width(index) - 1;
        const bool newLength = recordScale && index <= m_PrefixLimit && !m_Lengths[slot];
        const auto norm = point.Norm();
        const auto bound = Square(Sum(norm, error));
        bool useInput = false;
        const auto id = m_Anchors.Size();
        bool needed = newLength;
        for (auto &entry : m_Lengths) {
            if (!entry || entry->Length >= index || (entry->Checked && !entry->Usable))
                continue;
            useInput |= entry->Disk.Contains(bound);
            const auto from = Find(index - entry->Length);
            if (from != NoAnchor && entry->Disk.Contains(m_Anchors.Get(from).SquareBound)) {
                entry->Pairs.Append({from, id});
                needed = true;
            }
        }
        if (!needed && !useInput)
            return;

        // These dyadic squares are fixed nodes. Do not allow uncertainty
        // in them to leak into a denominator. Transport it once to y_i.
        const auto rounding = m_Math.Multiply(m_Input, point, point);
        const auto inputError = Sum(rounding, Product(Sum(Twice(norm), error), error));
        const auto nodeBound = Sum(m_Input.Norm(), inputError);
        m_Anchors.Append({index, nodeBound, inputError, error});
        m_Values.Append(point, error, norm);
        m_Nodes.Append(m_Input, inputError, nodeBound);
        ++m_Stats.SparseAnchors;
        if (newLength) {
            // L estimates the nonlinearity. Leave two coordinate
            // significands plus an accumulation guard in the proposed
            // disk. Enclose() checks every interior before it can be used.
            const int64_t scale = -*recordScale - 2 * m_Digits - int64_t(std::bit_width(index));
            m_Lengths[slot] = std::make_unique<ReturnLength>(index, id, scale, m_Noise);
        }
    }

    bool
    Enclose(ReturnLength &entry, const ProjectionPrefix &prefix, bool &cancelled)
    {
        if (entry.Checked)
            return entry.Usable;
        entry.Checked = true;
        if (entry.Length > m_PrefixLimit || entry.Length > prefix.Size())
            return false;
        auto &disk = entry.Disk;
        for (size_t j = 0; j + 1 < entry.Length; ++j) {
            if ((j & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                AbortMonitor::GetStopCalculatingGlobal()) {
                cancelled = true;
                return false;
            }
            const auto word = prefix.Get(j);
            if (!word.X || !word.Y ||
                !RefOrbitErrorBound::Less(disk.Variation, Margin(word, m_Digits)) ||
                !disk.Advance(Upper(word)))
                return false;
        }
        entry.Usable = true;
        return true;
    }

    size_t
    Candidates(const ReturnLength &entry, std::array<Candidate, MaxCandidates> &pool)
    {
        size_t count = 0;
        // A level can be revisited often. Bound the search by keeping
        // its earliest (most accurate) pairs plus the recent ones.
        const size_t size = entry.Pairs.Size();
        constexpr size_t history = 4 * MaxCandidates;
        for (size_t k = 0; k < size; ++k) {
            if (size > history && k == history / 2)
                k = size - history / 2;
            const auto pair = entry.Pairs.Get(k);
            const auto seed = m_Anchors.Get(pair.Input);
            const auto result = m_Anchors.Get(pair.Output);
            const auto radius = Sum(entry.Disk.Transport(seed.InputError), result.OutputError);
            if (!radius.IsFinite() || !entry.Disk.Contains(seed.SquareBound))
                continue;
            m_Nodes.Load(pair.Input, m_Scratch);
            const auto distance = LogDistance(m_Input, m_Scratch, m_Delta);
            if (!std::isfinite(distance))
                continue;
            Candidate next{pair, distance, m_Scratch.Norm().Log2(), radius.Log2()};
            if (!std::isfinite(next.Magnitude) || !std::isfinite(next.Error))
                continue;
            size_t pos = count;
            while (pos && pool[pos - 1].Distance > distance) {
                if (pos < MaxCandidates)
                    pool[pos] = pool[pos - 1];
                --pos;
            }
            if (pos < MaxCandidates) {
                pool[pos] = next;
                count = std::min(count + 1, MaxCandidates);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            m_Nodes.Load(pool[i].Source.Input, m_Scratch);
            for (size_t j = 0; j < i; ++j) {
                m_Nodes.Load(pool[j].Source.Input, m_Wide);
                const auto gap = LogDistance(m_Scratch, m_Wide, m_Delta);
                pool[i].Gaps[j] = pool[j].Gaps[i] = gap;
            }
        }
        return count;
    }

    // Balance analytic remainder against data amplification. Scoring
    // uses log magnitudes only to avoid expensive doomed MPIR trials.
    // The final decision always uses directed arithmetic.
    size_t
    Select(const ReturnLength &entry, RefOrbitErrorBound budget, std::array<Traversal, MaxNodes> &chosen)
    {
        std::array<Candidate, MaxCandidates> pool{};
        const size_t count = Candidates(entry, pool);
        std::array<size_t, MaxNodes> order{};
        const auto &disk = entry.Disk;
        const auto target = m_Input.Norm().Log2();
        const auto limit = budget.Log2();
        const auto base = Sum(m_Anchors.Get(entry.Base).OutputError, disk.Floor).Log2();
        if (!std::isfinite(limit) || !std::isfinite(target) || base >= limit)
            return 0;

        for (size_t n = 0; n < std::min(count, MaxNodes); ++n) {
            size_t best = NoAnchor;
            double cost = std::numeric_limits<double>::infinity();
            for (size_t next = 0; next < count; ++next) {
                if (std::find(order.begin(), order.begin() + n, next) != order.begin() + n)
                    continue;
                order[n] = next;
                auto rem = disk.Variation.Log2() + target + 1 - disk.Scale;
                double data = base;
                for (size_t i = 0; i <= n; ++i) {
                    const auto &node = pool[order[i]];
                    rem += node.Distance + 1 - disk.Scale;
                    auto weight = target - node.Magnitude;
                    for (size_t j = 0; j <= n; ++j)
                        if (i != j)
                            weight += pool[order[j]].Distance - node.Gaps[order[j]];
                    data = std::max(data, weight + std::max(node.Error, base));
                }
                const double estimate = std::max(rem, data);
                if (estimate < cost) {
                    cost = estimate;
                    best = next;
                }
            }
            if (best == NoAnchor)
                return 0;
            order[n] = best;
            chosen[n] = pool[best].Source;
            // Leave a whole arithmetic limb for accumulation, the
            // denominator lower bounds and the estimator's rounding.
            if (cost + GMP_NUMB_BITS < limit)
                return n + 1;
        }
        return 0;
    }

    bool
    Evaluate(const ReturnLength &entry, const ReturnAnchor &target, RefOrbitErrorBound gain)
    {
        const auto &disk = entry.Disk;
        // Charge the new approximation separately from propagated
        // uncertainty. Do not lose hundreds of thousands of future bits
        // merely because this one projected endpoint would round safely.
        const auto budget = Product(m_Noise, Product(gain, disk.Sensitivity));
        if (!budget.IsFinite() || budget.IsZero())
            return false;

        std::array<Traversal, MaxNodes> selected{};
        const size_t count = Select(entry, budget, selected);
        if (!count)
            return false;
        std::array<ReturnObservation, MaxNodes + 1> data{};
        std::array<std::optional<Pair>, MaxNodes + 1> values;
        std::array<std::optional<Pair>, MaxNodes + 1> nodes;
        const auto load = [&](size_t i, size_t from, size_t to) {
            auto &y = values[i].emplace(m_ValueBits);
            auto &x = nodes[i].emplace(m_Full + GMP_NUMB_BITS);
            const auto measured = m_Values.Load(to, y);
            const auto seed = i ? m_Nodes.Load(from, x) : RefOrbitErrorBound{};
            data[i] = {&x, &y, Sum(measured, disk.Transport(seed))};
        };
        load(0, 0, entry.Base);
        for (size_t i = 0; i < count; ++i)
            load(i + 1, selected[i].Input, selected[i].Output);

        Pair proposed(m_Full + GMP_NUMB_BITS);
        RefOrbitErrorBound added;
        if (!InterpolateEndpoint(disk, {data.data(), count + 1}, m_Input, proposed, added) ||
            !RefOrbitErrorBound::Less(added, budget))
            return false;
        const auto error = Sum(added, disk.Transport(target.InputError));
        RefOrbitReturnMapStats check;
        if (!Inside(Sum(proposed.Norm(), error)) || !m_Gate.Accept(proposed.X, m_Format, error, check) ||
            !m_Gate.Accept(proposed.Y, m_Format, error, check))
            return false;
        m_Stats.MinimumHeadroom = std::min(m_Stats.MinimumHeadroom, check.MinimumHeadroom);
        m_Output.Swap(proposed);
        m_OutputError = error;
        Log::LogLine(__FILE__, __LINE__)
            << "Adaptive interpolation Z" << target.Index << " -> Z" << target.Index + entry.Length
            << " length=" << entry.Length << " observations=" << count + 1
            << " remaining_bits=" << budget.Log2() - added.Log2();
        return true;
    }

    size_t
    Try(uint64_t index,
        uint64_t remaining,
        const ProjectionPrefix &prefix,
        RefOrbitErrorBound gain,
        bool &cancelled)
    {
        if (!m_Anchors.Size() || remaining < MinimumLength)
            return 0;
        const auto last = m_Anchors.Size() - 1;
        const auto target = m_Anchors.Get(last);
        if (target.Index != index)
            return 0;
        for (size_t slot = m_Lengths.size(); slot > 0; --slot) {
            const auto &entry = m_Lengths[slot - 1];
            if (!entry || entry->Length > remaining || !entry->Pairs.Size() ||
                !entry->Disk.Contains(target.SquareBound))
                continue;
            ++m_Stats.InterpolationAttempts;
            if (Enclose(*entry, prefix, cancelled) && Evaluate(*entry, target, gain)) {
                // Existing lengths refer to the original verified tape.
                // No later trial may silently use a skipped interior as
                // if it were an independently measured wide state.
                m_PrefixLimit = std::min(m_PrefixLimit, index);
                return entry->Length;
            }
            ++m_Stats.InterpolationRejected;
            if (cancelled)
                break;
        }
        return 0;
    }

    uint32_t m_Full;
    RefOrbitSampleFormat m_Format;
    RefOrbitReturnMapStats &m_Stats;
    int m_Digits;
    RefOrbitErrorBound m_Noise;
    uint32_t m_ValueBits;
    Pair m_Wide, m_Input, m_Output, m_Scratch, m_Delta;
    Arithmetic m_Math;
    SampleEnvelope m_Gate;
    RefOrbitErrorBound m_OutputError;
    uint64_t m_PrefixLimit{std::numeric_limits<uint64_t>::max()};
    ScratchRows<ReturnAnchor> m_Anchors;
    TemplateHistory m_Nodes, m_Values;
    std::array<std::unique_ptr<ReturnLength>, std::numeric_limits<uint64_t>::digits> m_Lengths;
};

SparseReturns::SparseReturns(uint32_t full,
                             uint32_t storageBits,
                             RefOrbitSampleFormat format,
                             RefOrbitReturnMapStats &stats)
    : m_State(std::make_unique<State>(full, storageBits, format, stats))
{
}

SparseReturns::~SparseReturns() = default;

Pair &
SparseReturns::Anchor()
{
    return m_State->m_Wide;
}

void
SparseReturns::CheckMargin(uint64_t index,
                           const Pair &center,
                           RefOrbitErrorBound x,
                           RefOrbitErrorBound y,
                           const OrbitStorage::Blocks::Sample &word)
{
    m_State->Reserve(index, center, x, y, word);
}

void
SparseReturns::Record(uint64_t index,
                      const Pair &point,
                      RefOrbitErrorBound error,
                      std::optional<int64_t> recordScale)
{
    m_State->Save(index, point, error, recordScale);
}

size_t
SparseReturns::Prepare(uint64_t index,
                       uint64_t remaining,
                       const ProjectionPrefix &prefix,
                       RefOrbitErrorBound gain,
                       bool &cancelled)
{
    return m_State->Try(index, remaining, prefix, gain, cancelled);
}

RefOrbitErrorBound
SparseReturns::InteriorUpper(const OrbitStorage::Blocks::Sample &word) const
{
    return m_State->Upper(word);
}

const Pair &
SparseReturns::Endpoint() const
{
    return m_State->m_Output;
}

RefOrbitErrorBound
SparseReturns::EndpointError() const
{
    return m_State->m_OutputError;
}

size_t
SparseReturns::Bytes() const
{
    size_t bytes = m_State->m_Anchors.Bytes() + m_State->m_Values.Bytes() + m_State->m_Nodes.Bytes();
    for (const auto &entry : m_State->m_Lengths)
        if (entry)
            bytes += entry->Pairs.Bytes();
    return bytes;
}

} // namespace FractalShark::ReturnMap
