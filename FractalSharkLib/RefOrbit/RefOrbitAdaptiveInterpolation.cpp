#include "stdafx.h"
#include "RefOrbit/RefOrbitAdaptiveInterpolation.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "RefOrbit/RefOrbitAdaptiveTrajectory.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <utility>

namespace FractalShark {

RefOrbitInterpolationDisk::RefOrbitInterpolationDisk(int64_t scale, ReturnMapErrorBound noise)
    : Scale(scale), Noise(noise),
      Variation(ReturnMapErrorBound::Add(ReturnMapErrorBound::PowerOfTwo(scale),
                                         ReturnMapErrorBound::Twice(noise))),
      Sensitivity(ReturnMapErrorBound::PowerOfTwo(0)), Floor(noise)
{
}

bool
RefOrbitInterpolationDisk::Advance(ReturnMapErrorBound upper)
{
    // H is the finite reference at this row. If F = H + D, the next
    // difference is (2H+D)D plus local noise. The positive coefficient
    // norm at R=2^Scale obeys this same inequality. Two noise allowances
    // also enclose a second finite trajectory started inside the disk.
    const auto bound = ReturnMapErrorBound::Add(upper, Variation);
    if (!InsideReturnMapDisk(bound))
        return false;
    const auto factor = ReturnMapErrorBound::Twice(bound);
    Sensitivity = ReturnMapErrorBound::Multiply(factor, Sensitivity);
    Floor = ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(factor, Floor), Noise);
    Variation = ReturnMapErrorBound::Add(
        ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(upper), Variation), Variation),
        ReturnMapErrorBound::Twice(Noise));
    return Sensitivity.IsFinite() && Floor.IsFinite() && Variation.IsFinite();
}

ReturnMapErrorBound
RefOrbitInterpolationDisk::Transport(ReturnMapErrorBound input) const
{
    return ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(Sensitivity, input), Floor);
}

bool
RefOrbitInterpolationDisk::Contains(ReturnMapErrorBound input) const
{
    return ReturnMapErrorBound::Less(input, ReturnMapErrorBound::PowerOfTwo(Scale - 1));
}

namespace {

// A product has one rounding term per multiply and one inherited
// uncertainty per operand. Keeping the center separate lets a quotient
// be proposed by MPIR and certified by multiplication alone.
struct Enclosed {
    ScopedMpirComplex Value;
    ReturnMapErrorBound Error;

    explicit Enclosed(uint32_t bits) : Value(bits) {}

    void
    Difference(const ScopedMpirComplex &a, const ScopedMpirComplex &b)
    {
        Error = ReturnMapArithmetic::Subtract(Value, a, b);
    }

    void
    Multiply(ReturnMapArithmetic &math, const Enclosed &a, const Enclosed &b)
    {
        const auto rounding = math.Multiply(Value, a.Value, b.Value);
        const auto left = ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapMagnitude(a.Value), a.Error), b.Error);
        const auto right = ReturnMapErrorBound::Multiply(ReturnMapMagnitude(b.Value), a.Error);
        Error = ReturnMapErrorBound::Add(rounding, ReturnMapErrorBound::Add(left, right));
    }

    void
    Swap(Enclosed &other)
    {
        Value.Swap(other.Value);
        std::swap(Error, other.Error);
    }

    bool
    Accumulate(const Enclosed &term, ScopedMpirComplex &scratch)
    {
        const auto rounding = ReturnMapArithmetic::Add(scratch, Value, term.Value);
        Value.Swap(scratch);
        Error = ReturnMapErrorBound::Add(Error, ReturnMapErrorBound::Add(term.Error, rounding));
        return Error.IsFinite();
    }
};

class RefOrbitInterpolationMath {
public:
    explicit RefOrbitInterpolationMath(uint32_t bits)
        : m_Math(bits), m_Num(bits), m_Den(bits), m_Delta(bits), m_Temp(bits), m_Product(bits),
          m_Residual(bits)
    {
    }

    bool
    Term(std::span<const RefOrbitReturnObservation> data,
         size_t i,
         const ScopedMpirComplex &target,
         Enclosed &term)
    {
        // y0 + sum_i (yi-y0) L_i(t). Subtracting the common constant
        // first avoids multiplying a large shared offset by noisy weights.
        m_Num.Difference(*data[i].Value, *data.front().Value);
        m_Num.Error = ReturnMapErrorBound::Add(
            m_Num.Error, ReturnMapErrorBound::Add(data[i].Radius, data.front().Radius));
        mpf_set_ui(m_Den.Value.Real(), 1);
        mpf_set_ui(m_Den.Value.Imag(), 0);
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
        const auto dx = ReturnMapErrorBound::FromMpfLower(m_Den.Value.Real());
        const auto dy = ReturnMapErrorBound::FromMpfLower(m_Den.Value.Imag());
        const auto lower = ReturnMapErrorBound::Less(dx, dy) ? dy : dx;
        if (!lower.IsFinite() || lower.IsZero())
            return false;
        const auto shift = lower.BinaryExponent() - 1;
        if (!ReturnMapErrorBound::Less(m_Den.Error, ReturnMapErrorBound::PowerOfTwo(shift)))
            return false;

        // Form an untrusted complex quotient. Its verified error is
        // |N-Dq| / |D|, with |D| >= 2^shift from the test above. In
        // particular a repeated or unresolved input cannot be divided by.
        const auto &d = m_Den.Value;
        const auto &n = m_Num.Value;
        auto a = m_Temp.Value.Real();
        auto b = m_Temp.Value.Imag();
        auto norm = m_Delta.Value.Real();
        mpf_mul(a, d.Real(), d.Real());
        mpf_mul(b, d.Imag(), d.Imag());
        mpf_add(norm, a, b);
        if (!mpf_sgn(norm))
            return false;
        mpf_mul(a, n.Real(), d.Real());
        mpf_mul(b, n.Imag(), d.Imag());
        mpf_add(a, a, b);
        mpf_div(term.Value.Real(), a, norm);
        mpf_mul(a, n.Imag(), d.Real());
        mpf_mul(b, n.Real(), d.Imag());
        mpf_sub(a, a, b);
        mpf_div(term.Value.Imag(), a, norm);

        const auto multiply = m_Math.Multiply(m_Product, d, term.Value);
        const auto subtract = ReturnMapArithmetic::Subtract(m_Residual, n, m_Product);
        const auto residual = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_Residual),
                                                       ReturnMapErrorBound::Add(multiply, subtract));
        const auto inherited = ReturnMapErrorBound::Add(
            m_Num.Error, ReturnMapErrorBound::Multiply(m_Den.Error, ReturnMapMagnitude(term.Value)));
        term.Error = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Add(residual, inherited), -shift);
        return term.Error.IsFinite();
    }

private:
    ReturnMapArithmetic m_Math;
    Enclosed m_Num, m_Den, m_Delta, m_Temp;
    ScopedMpirComplex m_Product, m_Residual;
};

// Each nonzero node owns one independently checked quotient. The caller owns
// its MPIR allocation, so no result borrows storage from a worker's TLS arena.
// Keep concurrent publications on separate cache lines.
enum class RefOrbitTermState { Pending, Ready, Rejected, Cancelled };
struct alignas(64) RefOrbitTermSlot {
    std::optional<Enclosed> Term;
    std::atomic<RefOrbitTermState> State{RefOrbitTermState::Pending};
};

RefOrbitInterpolationResult
AccumulateRefOrbitTerms(std::span<const RefOrbitReturnObservation> observations,
                        const ScopedMpirComplex &target,
                        Enclosed &sum,
                        ScopedMpirComplex &scratch,
                        Platform::TaskWorkers *workers)
{
    const auto count = static_cast<uint32_t>(observations.size() - 1);
    const auto threads =
        workers && count > 1 ? std::clamp(Platform::LogicalProcessorCount(), 1u, count) : 1u;
    const auto bits = sum.Value.Bits();
    // Preserve the streaming, single-scratch calculation for ST and for
    // short trials. It also provides the order oracle for the threaded path.
    if (threads == 1) {
        RefOrbitInterpolationMath math(bits);
        Enclosed term(bits);
        for (size_t i = 1; i < observations.size(); ++i) {
            const bool valid = math.Term(observations, i, target, term);
            if (AbortMonitor::GetStopCalculatingGlobal())
                return {false, true, threads};
            if (!valid || !sum.Accumulate(term, scratch))
                return {false, false, threads};
        }
        return {true, false, threads};
    }

    std::array<RefOrbitTermSlot, RefOrbitSparseReturns::MaxNodes> slots;
    for (size_t i = 0; i < count; ++i)
        slots[i].Term.emplace(bits);

    // All factors are immutable. Use the original factor order even when
    // several terms share a lane. A failed lane publishes its first failed
    // index before returning, so the ordered reader never waits on a hole.
    const auto evaluate = [&](size_t lane) {
        RefOrbitInterpolationMath math(bits);
        for (size_t i = lane; i < count; i += threads) {
            auto &slot = slots[i];
            if (AbortMonitor::GetStopCalculatingGlobal()) {
                slot.State.store(RefOrbitTermState::Cancelled, std::memory_order_release);
                return;
            }
            const bool valid = math.Term(observations, i + 1, target, *slot.Term);
            slot.State.store(valid ? RefOrbitTermState::Ready : RefOrbitTermState::Rejected,
                             std::memory_order_release);
            if (!valid)
                return;
        }
    };

    // Borrow threads for this endpoint alone. Completed workers can park
    // immediately, including during the subsequent copy of a long interior.
    Platform::TaskWorkers::Batch batch(
        *workers,
        threads - 1,
        [&](size_t index) {
            MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
            evaluate(index + 1);
        },
        nullptr);
    evaluate(0);

    // Rounding both the MPIR sum and the outward radius is order sensitive.
    // Consume by observation index regardless of the order of completion.
    RefOrbitInterpolationResult result{true, false, threads};
    for (size_t i = 0; i < count; ++i) {
        auto &slot = slots[i];
        RefOrbitTermState state;
        while ((state = slot.State.load(std::memory_order_acquire)) == RefOrbitTermState::Pending) {
            if (batch.Failed())
                batch.Wait();
            _mm_pause();
        }
        if (state != RefOrbitTermState::Ready) {
            result.Accepted = false;
            result.Cancelled = state == RefOrbitTermState::Cancelled;
            break;
        }
        if (!sum.Accumulate(*slot.Term, scratch)) {
            result.Accepted = false;
            break;
        }
    }
    batch.Wait();
    if (AbortMonitor::GetStopCalculatingGlobal())
        return {false, true, threads};
    return result;
}

} // namespace

RefOrbitInterpolationResult
InterpolateRefOrbitEndpoint(const RefOrbitInterpolationDisk &disk,
                            std::span<const RefOrbitReturnObservation> observations,
                            const ScopedMpirComplex &target,
                            ScopedMpirComplex &out,
                            ReturnMapErrorBound &error,
                            Platform::TaskWorkers *workers)
{
    if (AbortMonitor::GetStopCalculatingGlobal())
        return {.Cancelled = true};
    if (observations.empty() || observations.size() > RefOrbitSparseReturns::MaxNodes + 1 ||
        !disk.Contains(ReturnMapMagnitude(target)) ||
        !ReturnMapMagnitude(*observations.front().Node).IsZero())
        return {};

    // Successive synthetic divisions by (t-t_i) increase the coefficient
    // norm on radius R by at most 2/R when |t_i| <= R/2. The remaining
    // polynomial is multiplied by every (target-t_i). This remainder is
    // independent of the conditioning of the calculated Lagrange weights.
    auto remainder = disk.Variation;
    ScopedMpirComplex scratch(out.Bits());
    for (const auto &observation : observations) {
        if (!disk.Contains(ReturnMapMagnitude(*observation.Node)) || !observation.Radius.IsFinite())
            return {};
        const auto rounding = ReturnMapArithmetic::Subtract(scratch, target, *observation.Node);
        const auto ratio = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Add(ReturnMapMagnitude(scratch), rounding), 1 - disk.Scale);
        remainder = ReturnMapErrorBound::Multiply(remainder, ratio);
    }
    Enclosed sum(out.Bits());
    sum.Error = ReturnMapErrorBound::Add(remainder, observations.front().Radius);
    // Keep the destination at the evaluation width even when the original
    // GPU sample came from a smaller grid.
    const auto &base = *observations.front().Value;
    sum.Error = ReturnMapErrorBound::Add(
        sum.Error,
        ReturnMapErrorBound::Add(ReturnMapErrorBound::CopyError(base.Real(), sum.Value.Real()),
                                 ReturnMapErrorBound::CopyError(base.Imag(), sum.Value.Imag())));
    if (!sum.Error.IsFinite())
        return {};
    mpf_set(sum.Value.Real(), base.Real());
    mpf_set(sum.Value.Imag(), base.Imag());
    const auto result = AccumulateRefOrbitTerms(observations, target, sum, scratch, workers);
    if (result.Accepted) {
        out.Swap(sum.Value);
        error = sum.Error;
    }
    return result;
}

namespace {

struct RefOrbitReturnAnchor {
    uint64_t Index;
    ReturnMapErrorBound SquareBound;
    ReturnMapErrorBound InputError;
    ReturnMapErrorBound OutputError;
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
    RefOrbitInterpolationDisk Disk;
    ReturnMapScratchRows<Traversal> Pairs;
    bool Checked{};
    bool Usable{};

    ReturnLength(uint64_t length, size_t base, int64_t scale, ReturnMapErrorBound noise)
        : Length(length), Base(base), Disk(scale, noise)
    {
    }
};

constexpr size_t MaxCandidates = RefOrbitSparseReturns::MaxNodes * 2;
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
LogDistance(const ScopedMpirComplex &left, const ScopedMpirComplex &right, ScopedMpirComplex &scratch)
{
    ReturnMapArithmetic::Subtract(scratch, left, right);
    const auto d = ReturnMapMagnitude(scratch);
    return d.IsZero() ? -std::numeric_limits<double>::infinity() : d.Log2();
}

// A normal published coordinate is at most one spacing from ST. Allow
// the larger spacing across a binade and reserve 1/32 of a spacing on
// this side for the entire interior perturbation.
int64_t
ProjectionQuantum(const HDRFloat<double> &value, int digits)
{
    return int64_t(std::ilogb(std::abs(value.getMantissa()))) + value.getExp() + 1 - digits;
}

ReturnMapErrorBound
Margin(const RefOrbitSampleWords &word, int digits)
{
    const auto x = ProjectionQuantum(word.Real(), digits);
    const auto y = ProjectionQuantum(word.Imag(), digits);
    return ReturnMapErrorBound::PowerOfTwo(std::min(x, y) - 5);
}

} // namespace

class RefOrbitSparseReturns::State {
public:
    State(uint32_t full,
          uint32_t storageBits,
          RefOrbitSampleFormat format,
          RefOrbitReturnMapStats &stats,
          RefOrbitAdaptiveTrajectory *trajectory)
        : m_Full(full), m_Format(format), m_Stats(stats), m_Trajectory(trajectory),
          m_Digits(format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32
                       ? std::numeric_limits<float>::digits
                       : std::numeric_limits<double>::digits),
          m_Noise(ReturnMapStepNoise(full)), m_ValueBits(std::max(full, storageBits) + GMP_NUMB_BITS),
          m_Wide(m_ValueBits), m_Input(full + GMP_NUMB_BITS), m_Output(full + GMP_NUMB_BITS),
          m_Scratch(full + GMP_NUMB_BITS), m_Delta(full + GMP_NUMB_BITS), m_Math(full + GMP_NUMB_BITS)
    {
    }

    ReturnMapErrorBound
    Upper(const RefOrbitSampleWords &word) const
    {
        const auto upper = [&](const HDRFloat<double> &value) {
            const auto quantum = ProjectionQuantum(value, m_Digits);
            return ReturnMapErrorBound::Add(ReturnMapErrorBound::FromProjection(value),
                                            ReturnMapErrorBound::PowerOfTwo(quantum + 1));
        };
        return ReturnMapErrorBound::Norm(upper(word.Real()), upper(word.Imag()));
    }

    // Once a row has no proven spare margin, retain only shorter maps.
    // The 5/8-ULP fast comparison already supplies more than this margin.
    void
    Reserve(uint64_t index,
            const ScopedMpirComplex &center,
            ReturnMapErrorBound x,
            ReturnMapErrorBound y,
            const RefOrbitSampleWords &word)
    {
        if (index >= m_PrefixLimit)
            return;
        RefOrbitReturnMapStats probe;
        const auto extra = word.X && word.Y ? Margin(word, m_Digits) : ReturnMapErrorBound{};
        if (!word.X || !word.Y ||
            !m_Gate.Accept(center.Real(), m_Format, ReturnMapErrorBound::Add(x, extra), probe) ||
            !m_Gate.Accept(center.Imag(), m_Format, ReturnMapErrorBound::Add(y, extra), probe))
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
    Save(uint64_t index,
         const ScopedMpirComplex &point,
         ReturnMapErrorBound error,
         std::optional<int64_t> recordScale)
    {
        if (index < MinimumLength)
            return;
        const auto slot = std::bit_width(index) - 1;
        const bool newLength = recordScale && index <= m_PrefixLimit && !m_Lengths[slot];
        const auto norm = ReturnMapMagnitude(point);
        const auto bound = ReturnMapErrorBound::Square(ReturnMapErrorBound::Add(norm, error));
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
        const auto inputError = ReturnMapErrorBound::Add(
            rounding,
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(norm), error), error));
        const auto nodeBound = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_Input), inputError);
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
    Enclose(ReturnLength &entry, const RefOrbitProjectionPrefix &prefix, bool &cancelled)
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
                !ReturnMapErrorBound::Less(disk.Variation, Margin(word, m_Digits)) ||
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
            const auto radius =
                ReturnMapErrorBound::Add(entry.Disk.Transport(seed.InputError), result.OutputError);
            if (!radius.IsFinite() || !entry.Disk.Contains(seed.SquareBound))
                continue;
            m_Nodes.Load(pair.Input, m_Scratch);
            const auto distance = LogDistance(m_Input, m_Scratch, m_Delta);
            if (!std::isfinite(distance))
                continue;
            Candidate next{pair, distance, ReturnMapMagnitude(m_Scratch).Log2(), radius.Log2()};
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
    Select(const ReturnLength &entry,
           ReturnMapErrorBound budget,
           std::array<Traversal, MaxNodes> &chosen)
    {
        std::array<Candidate, MaxCandidates> pool{};
        const size_t count = Candidates(entry, pool);
        std::array<size_t, MaxNodes> order{};
        const auto &disk = entry.Disk;
        const auto target = ReturnMapMagnitude(m_Input).Log2();
        const auto limit = budget.Log2();
        const auto base =
            ReturnMapErrorBound::Add(m_Anchors.Get(entry.Base).OutputError, disk.Floor).Log2();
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
    Evaluate(const ReturnLength &entry,
             const RefOrbitReturnAnchor &target,
             ReturnMapErrorBound gain,
             bool &cancelled)
    {
        const auto &disk = entry.Disk;
        // Charge the new approximation separately from propagated
        // uncertainty. Do not lose hundreds of thousands of future bits
        // merely because this one projected endpoint would round safely.
        const auto budget = ReturnMapErrorBound::Multiply(
            m_Noise, ReturnMapErrorBound::Multiply(gain, disk.Sensitivity));
        if (!budget.IsFinite() || budget.IsZero())
            return false;

        std::array<Traversal, MaxNodes> selected{};
        const size_t count = Select(entry, budget, selected);
        if (!count)
            return false;
        std::array<RefOrbitReturnObservation, MaxNodes + 1> data{};
        std::array<std::optional<ScopedMpirComplex>, MaxNodes + 1> values;
        std::array<std::optional<ScopedMpirComplex>, MaxNodes + 1> nodes;
        const auto load = [&](size_t i, size_t from, size_t to) {
            auto &y = values[i].emplace(m_ValueBits);
            auto &x = nodes[i].emplace(m_Full + GMP_NUMB_BITS);
            const auto measured = m_Values.Load(to, y);
            const auto seed = i ? m_Nodes.Load(from, x) : ReturnMapErrorBound{};
            data[i] = {&x, &y, ReturnMapErrorBound::Add(measured, disk.Transport(seed))};
        };
        load(0, 0, entry.Base);
        for (size_t i = 0; i < count; ++i)
            load(i + 1, selected[i].Input, selected[i].Output);

        ScopedMpirComplex proposed(m_Full + GMP_NUMB_BITS);
        ReturnMapErrorBound added;
        // Most proposals fail before any wide quotients are needed. Keep
        // the MT3 square jobs live until a multi-term evaluation is certain.
        const auto start = std::chrono::steady_clock::now();
        auto *workers = count > 1 && m_Trajectory ? m_Trajectory->BorrowInterpolationWorkers() : nullptr;
        const auto result = InterpolateRefOrbitEndpoint(
            disk, {data.data(), count + 1}, m_Input, proposed, added, workers);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        m_Stats.InterpolationNanoseconds +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        ++m_Stats.InterpolationEvaluations;
        m_Stats.MaxInterpolationThreads = std::max(m_Stats.MaxInterpolationThreads, result.Threads);
        m_Stats.Parallel |= result.Threads > 1;
        if (result.Cancelled) {
            cancelled = true;
            return false;
        }
        if (!result.Accepted || !ReturnMapErrorBound::Less(added, budget))
            return false;
        const auto error = ReturnMapErrorBound::Add(added, disk.Transport(target.InputError));
        RefOrbitReturnMapStats check;
        if (!InsideReturnMapDisk(ReturnMapErrorBound::Add(ReturnMapMagnitude(proposed), error)) ||
            !m_Gate.Accept(proposed.Real(), m_Format, error, check) ||
            !m_Gate.Accept(proposed.Imag(), m_Format, error, check))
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
        const RefOrbitProjectionPrefix &prefix,
        ReturnMapErrorBound gain,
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
            if (Enclose(*entry, prefix, cancelled) && Evaluate(*entry, target, gain, cancelled)) {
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
    RefOrbitAdaptiveTrajectory
        *m_Trajectory; // Borrowed from the generator, outlives the sparse history.
    int m_Digits;
    ReturnMapErrorBound m_Noise;
    uint32_t m_ValueBits;
    ScopedMpirComplex m_Wide, m_Input, m_Output, m_Scratch, m_Delta;
    ReturnMapArithmetic m_Math;
    RefOrbitSampleEnvelope m_Gate;
    ReturnMapErrorBound m_OutputError;
    uint64_t m_PrefixLimit{std::numeric_limits<uint64_t>::max()};
    ReturnMapScratchRows<RefOrbitReturnAnchor> m_Anchors;
    ReturnMapHistory m_Nodes, m_Values;
    std::array<std::unique_ptr<ReturnLength>, std::numeric_limits<uint64_t>::digits> m_Lengths;
};

RefOrbitSparseReturns::RefOrbitSparseReturns(uint32_t full,
                                             uint32_t storageBits,
                                             RefOrbitSampleFormat format,
                                             RefOrbitReturnMapStats &stats,
                                             RefOrbitAdaptiveTrajectory *trajectory)
    : m_State(std::make_unique<State>(full, storageBits, format, stats, trajectory))
{
}

RefOrbitSparseReturns::~RefOrbitSparseReturns() = default;

ScopedMpirComplex &
RefOrbitSparseReturns::Anchor()
{
    return m_State->m_Wide;
}

void
RefOrbitSparseReturns::CheckMargin(uint64_t index,
                                   const ScopedMpirComplex &center,
                                   ReturnMapErrorBound x,
                                   ReturnMapErrorBound y,
                                   const RefOrbitSampleWords &word)
{
    m_State->Reserve(index, center, x, y, word);
}

void
RefOrbitSparseReturns::Record(uint64_t index,
                              const ScopedMpirComplex &point,
                              ReturnMapErrorBound error,
                              std::optional<int64_t> recordScale)
{
    m_State->Save(index, point, error, recordScale);
}

size_t
RefOrbitSparseReturns::Prepare(uint64_t index,
                               uint64_t remaining,
                               const RefOrbitProjectionPrefix &prefix,
                               ReturnMapErrorBound gain,
                               bool &cancelled)
{
    return m_State->Try(index, remaining, prefix, gain, cancelled);
}

ReturnMapErrorBound
RefOrbitSparseReturns::InteriorUpper(const RefOrbitSampleWords &word) const
{
    return m_State->Upper(word);
}

const ScopedMpirComplex &
RefOrbitSparseReturns::Endpoint() const
{
    return m_State->m_Output;
}

ReturnMapErrorBound
RefOrbitSparseReturns::EndpointError() const
{
    return m_State->m_OutputError;
}

size_t
RefOrbitSparseReturns::Bytes() const
{
    size_t bytes = m_State->m_Anchors.Bytes() + m_State->m_Values.Bytes() + m_State->m_Nodes.Bytes();
    for (const auto &entry : m_State->m_Lengths)
        if (entry)
            bytes += entry->Pairs.Bytes();
    return bytes;
}

} // namespace FractalShark
